"""Run many Gemini agent investigations at once through Google's Batch API (half price, slower).

The agent loop in agent.py makes one generateContent call per turn. `BatchClient` stands in for the HTTP client:
each investigation runs in its own thread, and when every running investigation is waiting on its next model
turn, their requests go to Google as one batch job (models/{model}:batchGenerateContent, inline requests). The
job is polled until it ends (usually a minute or two) and each thread gets its own answer back, so the loop, the
tools and the logging are the same as a live run. Turn N of every investigation shares one batch.

Spend is capped: before a batch is sent, its cost is estimated as 1.4x the average request of the previous batch
(later turns carry more context, so they cost more); if the total
would pass the budget, those requests are refused and their investigations stop with an error.

`agent_backtest` uses it to run the agent on past alerts in a test database (`retire --db ... agent-backtest`):
the brief as it is now ("new") and/or the brief as it was before 2026-12-18 ("old"), each saved as its own model
in `decisions`, so `retire --db ... backtest` scores them side by side.
"""
from __future__ import annotations

import json
import logging
import threading
import time

import httpx
import pandas as pd

from . import agent, briefing, db, llmlog, providers, regime
from .config import Settings

log = logging.getLogger(__name__)

PRICE_FACTOR = 0.5            # Google: batch requests cost half the interactive price
FIRST_GUESS_USD = 0.015       # cost of one request before any has come back (a Neon first turn at batch price is ~$0.008)
UNPRICED_USD = 0.04           # a request whose model has no price in config llm_pricing
GROWTH = 1.4                  # next turn's request vs the average of the last batch (the dearest overstated it
                              # 2x on 2026-12-18 and stopped 39 runs that would have fit)


class _Response:
    """Enough of an httpx.Response for providers.gemini_generate."""

    def __init__(self, status_code: int, data=None, text: str = ""):
        self.status_code, self._data, self.text = status_code, data, text or json.dumps(data or {})

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.text[:300]}")


class BatchClient:
    """A stand-in for httpx: generateContent posts are pooled into Batch API jobs. Thread-safe."""

    price_factor = PRICE_FACTOR

    def __init__(self, budget_usd: float, *, poll_seconds: float = 15, max_wait_seconds: float = 3 * 3600,
                 http=httpx):
        self.budget, self.poll, self.max_wait, self.http = budget_usd, poll_seconds, max_wait_seconds, http
        self.cv = threading.Condition()
        self.active = 0
        self.pending: list[tuple[str, dict, dict]] = []    # (model, body, slot)
        self.spent = 0.0
        self.dearest = FIRST_GUESS_USD
        self.batches: list[dict] = []

    # -- worker side --------------------------------------------------------------------------------------
    def start(self) -> None:
        with self.cv:
            self.active += 1

    def finish(self) -> None:
        with self.cv:
            self.active -= 1
            self.cv.notify_all()

    def post(self, url: str, json=None, headers=None, timeout=None):  # noqa: A002  (httpx's signature)
        if ":generateContent" not in url:
            return self.http.post(url, json=json, headers=headers, timeout=timeout)
        model = url.rsplit("/models/", 1)[1].split(":")[0]
        slot: dict = {}
        with self.cv:
            self.pending.append((model, json, slot))
            self.cv.notify_all()
            while "resp" not in slot:
                self.cv.wait()
        return slot["resp"]

    # -- coordinator side ---------------------------------------------------------------------------------
    def run(self, jobs: list) -> list:
        """Run callables (each one investigation) in threads; returns their results (or exceptions) in order."""
        out: list = [None] * len(jobs)

        def work(i, fn):
            try:
                out[i] = fn(self)
            except Exception as exc:  # noqa: BLE001
                log.warning("investigation %s failed: %s", i, exc)
                out[i] = exc
            finally:
                self.finish()

        threads = []
        for i, fn in enumerate(jobs):
            self.start()
            t = threading.Thread(target=work, args=(i, fn), daemon=True)
            t.start()
            threads.append(t)
        while True:
            with self.cv:
                # Wait until every live investigation is waiting on the model (none is still running tools).
                while self.active and len(self.pending) < self.active:
                    self.cv.wait(timeout=1)
                if not self.active and not self.pending:
                    break
                batch, self.pending = self.pending, []
            self._send(batch)
        for t in threads:
            t.join()
        return out

    def _resolve(self, slot: dict, resp: _Response) -> None:
        with self.cv:
            slot["resp"] = resp
            self.cv.notify_all()

    def _send(self, batch: list) -> None:
        estimate = self.dearest * len(batch)
        if self.spent + estimate > self.budget:
            log.warning("budget: $%.2f spent, this batch of %s would add about $%.2f; stopping those runs",
                        self.spent, len(batch), estimate)
            for _, _, slot in batch:
                self._resolve(slot, _Response(402, text=f"batch budget ${self.budget:.2f} reached"))
            return
        model = batch[0][0]
        if any(m != model for m, _, _ in batch):
            raise RuntimeError("one batch, one model")
        body = {"batch": {"model": f"models/{model}", "displayName": f"retire-agent-{int(time.time())}",
                          "inputConfig": {"requests": {"requests": [
                              {"request": b, "metadata": {"key": str(i)}} for i, (_, b, _) in enumerate(batch)]}}}}
        url = f"{providers.GEMINI_URL}/models/{model}:batchGenerateContent"
        try:
            r = self.http.post(url, json=body, headers=providers.headers("gemini"), timeout=120)
            r.raise_for_status()
            name = r.json()["name"]
            log.info("batch %s: %s requests", name, len(batch))
            t0 = time.monotonic()
            while True:
                time.sleep(self.poll)
                try:
                    g = self.http.get(f"{providers.GEMINI_URL}/{name}", headers=providers.headers("gemini"),
                                      timeout=60)
                except httpx.TransportError as exc:   # the job runs on at Google: a dropped connection isn't fatal
                    log.info("poll %s: %s; trying again", name, exc)
                    continue
                if g.status_code >= 500:
                    continue
                g.raise_for_status()
                g = g.json()
                if g.get("done"):
                    break
                if time.monotonic() - t0 > self.max_wait:
                    self.http.post(f"{providers.GEMINI_URL}/{name}:cancel", headers=providers.headers("gemini"))
                    raise RuntimeError(f"batch {name} still not done after {self.max_wait / 3600:.1f} h; cancelled")
            if g.get("error"):
                raise RuntimeError(f"batch {name} failed: {g['error']}")
            items = (((g.get("response") or {}).get("inlinedResponses") or {}).get("inlinedResponses") or [])
            self.batches.append({"name": name, "requests": len(batch), "seconds": round(time.monotonic() - t0)})
        except Exception as exc:  # noqa: BLE001  (the whole batch failed: each run sees a server error)
            log.warning("batch failed: %s", exc)
            for _, _, slot in batch:
                self._resolve(slot, _Response(503, text=str(exc)))
            return
        costs = []
        by_key = {str((it.get("metadata") or {}).get("key")): it for it in items}
        for i, (_, _, slot) in enumerate(batch):
            it = by_key.get(str(i)) or (items[i] if i < len(items) else {})
            if it.get("response"):
                usd = self._cost(model, it["response"])
                self.spent += usd
                costs.append(usd)
                self._resolve(slot, _Response(200, it["response"]))
            else:
                self._resolve(slot, _Response(500, text=json.dumps(it.get("error") or "no response in batch")))
        if costs:
            self.dearest = sum(costs) / len(costs) * GROWTH
        log.info("batch spend so far $%.3f of $%.2f", self.spent, self.budget)

    @staticmethod
    def _cost(model: str, data: dict) -> float:
        p = llmlog.PRICING.get(model) or llmlog.PRICING.get(f"google/{model}") or {}
        if not p:
            return UNPRICED_USD
        u = data.get("usageMetadata") or {}
        cached = u.get("cachedContentTokenCount") or 0
        out = (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0)
        usd = (((u.get("promptTokenCount") or 0) - cached) * p["input"] + out * p["output"]
               + cached * p.get("cache_read", p["input"] * 0.25)) / 1_000_000
        return usd * PRICE_FACTOR


# ------------------------------------------------------------------------------------------------ backtest

def _old_alert_brief(c: dict, reasons: list[str], prior_line: str | None = None, context: str | None = None) -> str:
    """The alert brief as it was before 2026-12-18 (commit 4aaaec3): the escalation reason, no context block."""
    return ("ESCALATED ALERT\nWhy it was escalated: " + "; ".join(reasons) + "\n\n" + agent.decide.render_prompt(c)
            .replace("Decide: SELL the whole position now, or HOLD it.", "")
            + agent.momentum_line(c)
            + (f"\n{prior_line}\n" if prior_line else "")
            + "\nLook into it, then call submit_answer: SELL, TRIM or HOLD, with a plan.")


_NEW_INTRO = "A holding made an unusual move (or fixed rules flagged a risk) and it may need a decision."
_OLD_INTRO = "A local model and fixed rules have escalated something to you because it may need a decision."


def seed_regime(settings: Settings, closes: pd.DataFrame) -> int:
    """Write one `regime` run per past month into the test database, dated the first day of the next month,
    so the brief's regime line shows what the monthly email would have said then. T-bills: the config
    fallback rate (no ^IRX history stored). Returns how many months were written."""
    c = regime.cfg(settings)
    spy = closes[c["market"]].dropna()
    n = 0
    with db.connect() as conn:
        if conn.execute("SELECT 1 FROM runs WHERE kind = 'regime' LIMIT 1").fetchone():
            return 0
        for me in regime.month_end_closes(spy).index:
            votes = regime.regime_votes(spy, me, c["rf_fallback"], c["sma_months"])
            if votes.get("return_12m") is None:
                continue
            r = {"month": f"{me:%Y-%m}", "exposure": regime.exposure(votes, c["floor"]), **votes}
            seen = (me + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%dT00:00:00+00:00")
            conn.execute("INSERT INTO runs(kind, slot, status, detail, created_at) VALUES ('regime', ?, 'ok', ?, ?)",
                         (r["month"], json.dumps({"regime": r}), seen))
            n += 1
    return n


def agent_backtest(settings: Settings, alert_ids: list[int], closes: pd.DataFrame, *, arm: str,
                   budget_usd: float, reasons: list[str] | None = None) -> dict:
    """Run the agent (config `agent`, Gemini only) on past alerts through the Batch API, as model
    `neon_agent_<arm>`. arm "old" is the brief before 2026-12-18 (the system prompt is today's, with the old opening line); any other name (e.g. "new", "active")
    runs the prompt and brief as they are now, under that label."""
    if agent.cfg(settings).get("provider") != "gemini":
        raise RuntimeError("the batch backtest needs agent.provider gemini")
    if not arm.replace("_", "").isalnum():
        raise ValueError("arm: letters, digits and _ only")
    reasons = reasons or [briefing.EVERY_ALERT]
    settings.raw["agent"] = dict(settings.raw.get("agent") or {}) | {"label": f"neon_agent_{arm}"}
    settings.raw["tracing"] = dict(settings.raw.get("tracing") or {}) | {"enabled": False}
    with db.connect() as conn:
        alerts = [db.get_alert(conn, i) for i in alert_ids]
        done = {i for i in alert_ids if f"neon_agent_{arm}" in db.decisions_for(conn, i)}
    alerts = [a for a in alerts if a is not None and a["id"] not in done]

    def job(a):
        return lambda client: agent.review_alert(settings, a, closes, reasons, mode="backfill", client=client)

    client = BatchClient(budget_usd)
    saved = (agent.alert_brief, agent.base_prompt)
    if arm == "old":
        agent.alert_brief = _old_alert_brief
        agent.base_prompt = lambda p=None: saved[1](p).replace(_NEW_INTRO, _OLD_INTRO)
    try:
        results = client.run([job(a) for a in alerts])
    finally:
        agent.alert_brief, agent.base_prompt = saved
    rows = []
    for a, r in zip(alerts, results):
        if isinstance(r, Exception):
            rows.append({"alert": a["id"], "ticker": a["ticker"], "error": str(r)[:200]})
        else:
            rows.append({"alert": a["id"], "ticker": a["ticker"], "decision": r["answer"].decision,
                         "p_lower": r["answer"].p_lower, "turns": r["turns"], "plan_id": r["plan_id"]})
    return {"arm": arm, "skipped_already_done": sorted(done), "spent_usd": round(client.spent, 3),
            "batches": client.batches, "runs": rows}
