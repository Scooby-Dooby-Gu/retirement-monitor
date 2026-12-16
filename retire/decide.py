"""Ask outside models for a SELL or HOLD call on each big-move alert, and log the answers.

Three models, three providers (keys in .env):
  opus         Anthropic Claude Opus 5.5         ANTHROPIC_API_KEY
  gemini_neon  Google Gemini 4 Neon              GEMINI_API_KEY
  jev          TypeSafe Jev 1.14 via OpenRouter  OPENROUTER_API_KEY  (decision model: returns a choice and
               probabilities, no written reasoning)

Every model sees the same facts: the move, the news the triage step found, the position, and risk
figures computed from prices *before* the alert day (no look-ahead). Buying more is not an option.
Results go to the `decisions` table; the backtest (backtest.py) scores them against later prices.

This module never raises into the alert job: each model call is isolated and failures are logged
as rows with `error` set.
"""
from __future__ import annotations

import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Literal

import httpx
import pandas as pd
from pydantic import BaseModel, Field

from . import analytics, db, llmlog, owners, playbook
from .config import Settings, env
from .momentum import momentum_call  # the free rule shown next to Opus (provider "rule")
from .portfolio import combined_holdings

log = logging.getLogger(__name__)

DEFAULT_MODELS = {
    # Traditional momentum signal, no model: SELL when the alert is a drop AND the price is below its
    # 50-day average (trend already down). Free, instant, shown next to Opus in every alert email.
    "momentum": {"provider": "rule", "model": "drop_below_50d"},
    "opus": {"provider": "anthropic", "model": "claude-opus-5-5", "effort": "high"},
    "gemini_neon": {"provider": "gemini", "model": "gemini-4-neon"},
    "jev": {"provider": "openrouter_decisions", "model": "typesafe/jev-1.14"},
    # Prompt v2 variants for comparison runs (live: false = not asked on live alerts).
    "opus_v2": {"provider": "anthropic", "model": "claude-opus-5-5", "effort": "high", "prompt": "v2", "live": False},
    "gemini_neon_v2": {"provider": "gemini", "model": "gemini-4-neon", "prompt": "v2", "live": False},
    "jev_v2": {"provider": "openrouter_decisions", "model": "typesafe/jev-1.14", "prompt": "v2", "live": False},
}
KEY_FOR = {"anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY", "openrouter_decisions": "OPENROUTER_API_KEY", "openrouter_chat": "OPENROUTER_API_KEY"}
HORIZON_DAYS = 20


class Decision(BaseModel):
    decision: Literal["SELL", "HOLD"]
    p_sell: float = Field(description="Your probability (0 to 1) that selling the whole position now turns out "
                                      "better than holding over the next 20 trading days.")
    reasoning: str = Field(description="3 to 6 plain sentences explaining the call.")


SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["SELL", "HOLD"]},
        "p_sell": {"type": "number", "description": Decision.model_fields["p_sell"].description},
        "reasoning": {"type": "string", "description": Decision.model_fields["reasoning"].description},
    },
    "required": ["decision", "p_sell", "reasoning"],
    "additionalProperties": False,
}

SYSTEM = f"""You are a risk manager for {owners.portfolio()}. {owners.facts()} {owners.tradeoff()}

One of their holdings just made an unusually large move that is not explained by its sector. \
Decide whether to reduce risk by SELLING the entire position at the current price, or to HOLD it. \
Buying more is not an option.

Judge the next {HORIZON_DAYS} trading days (about one month): SELL is right if the stock will be lower \
then than it is now, HOLD is right otherwise. Weigh what the news means for the business, whether the move \
looks like an overreaction or the start of a trend, the stock's own volatility, and how much of the \
portfolio is at stake.

Use only the facts given and what was knowable on the alert date; do not use knowledge of later events. \
Be decisive and calibrated: p_sell is your probability that SELL is the better call, so p_sell >= 0.5 \
should go with SELL and p_sell < 0.5 with HOLD."""


class DecisionV2(BaseModel):
    reasoning: str
    p_lower: float
    p_lag_market: float
    decision: Literal["SELL", "HOLD"]


SCHEMA_V2 = {
    "type": "object",
    "properties": {
        # Reasoning first, so the probabilities are written after the model has worked through the evidence.
        "reasoning": {"type": "string", "description": "4 to 8 plain sentences. Start with the base rate you "
                      "used, then say how the news and the market backdrop move you away from it."},
        "p_lower": {"type": "number", "description": "Probability (0 to 1) that the stock closes LOWER than the "
                    "current price 20 trading days from now."},
        "p_lag_market": {"type": "number", "description": "Probability (0 to 1) that the stock does WORSE than "
                         "the S&P 500 (SPY) over the next 20 trading days."},
        "decision": {"type": "string", "enum": ["SELL", "HOLD"],
                     "description": "SELL if p_lower >= 0.5, otherwise HOLD."},
    },
    "required": ["reasoning", "p_lower", "p_lag_market", "decision"],
    "additionalProperties": False,
}

SYSTEM_V2 = f"""You estimate short-term risk for {owners.portfolio()}. {owners.facts()}

One holding just made an unusually large move compared \
with its sector. The couple will either SELL the whole position at the current price or HOLD it. Buying more \
is not an option.

Give two probabilities for the next {HORIZON_DAYS} trading days:
- p_lower: the stock closes below the current price. This is the risk-off question and decides the call: \
SELL if p_lower >= 0.5, HOLD otherwise.
- p_lag_market: the stock does worse than the S&P 500. This separates company risk from market risk.

How to estimate them:
1. Start from the base rates in the data: how often this stock, and the portfolio's other holdings, were \
lower or lagged the S&P 500 {HORIZON_DAYS} days after past moves of the same direction, and how often this \
stock is lower over any {HORIZON_DAYS}-day stretch. Small samples (under about 8 cases) deserve less weight.
2. Adjust for the market backdrop. A falling or volatile market drags most stocks down whatever their news; \
this mainly moves p_lower.
3. Adjust for the company news: does it change expected earnings or cash flow, or is it noise? Is the move \
likely already fully priced in? This mainly moves p_lag_market.

After large one-day moves, both continuation and reversal are common; neither is the default. Give your \
honest probabilities: far from 0.5 when the evidence is strong, near 0.5 when it is not. Use only the data \
provided and what was knowable on the alert date, not knowledge of later events."""


def _f(x: float, nd: int = 1, suffix: str = "") -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.{nd}f}{suffix}"


def build_context(settings: Settings, alert, closes: pd.DataFrame) -> dict:
    """Facts for the prompt, using only data available at the alert."""
    t, d = alert["ticker"], alert["date"]
    bench = settings.benchmark(t)
    stats = analytics.stats_before(closes, t, bench, d)
    price = stats["prev_close"] * (1 + alert["raw_pct"] / 100)
    h = combined_holdings(settings)[t]
    value = h["qty"] * price
    # Portfolio value at the alert price, using the previous close for the other holdings.
    prev = closes.sort_index().loc[:pd.Timestamp(d) - pd.Timedelta(days=1)].ffill().iloc[-1]
    total = sum(x["qty"] * (price if k == t else float(prev[k])) for k, x in combined_holdings(settings).items())
    total += sum(settings.cash.values())
    hist = closes.sort_index().loc[:pd.Timestamp(d) - pd.Timedelta(days=1), t].dropna()
    ma50 = float(hist.tail(50).mean()) if len(hist) >= 50 else float("nan")
    tri = json.loads(alert["triage"]) if alert["triage"] else {}
    llm = (tri or {}).get("llm") or {}
    created = pd.Timestamp(alert["created_at"]).tz_convert(settings.tz)
    return {
        "alert_id": alert["id"], "ticker": t, "name": settings.name(t), "date": d,
        "time_et": created.strftime("%H:%M"), "sector_etf": bench,
        "raw_pct": alert["raw_pct"], "abnormal_pct": alert["abnormal_pct"], "z": alert["z"],
        "price": price, "qty": h["qty"], "value": value, "cost_basis": h["cost_basis"],
        # Historical test cases (evalset) leave this out: today's cost basis says nothing about a past date.
        "unrealized_pct": ((value / h["cost_basis"] - 1) * 100 if h["cost_basis"] and not tri.get("historical")
                           else float("nan")),
        "weight_pct": value / total * 100 if total else float("nan"),
        "stats": stats, "ma50": ma50,
        "news_headline": llm.get("headline"), "news_summary": llm.get("summary"),
        "catalyst": llm.get("catalyst_type"), "news_confidence": llm.get("confidence"),
        "sources": [s.get("title") for s in ((tri or {}).get("items") or (tri or {}).get("sources") or [])][:12],
        "market": analytics.market_backdrop(closes, bench, d),
        "base_rates": analytics.base_rates(closes, settings, t, d, 1 if alert["raw_pct"] > 0 else -1, HORIZON_DAYS),
    }


def _cost(c: dict) -> str:
    u = c["unrealized_pct"]
    return "" if u is None or (isinstance(u, float) and math.isnan(u)) else f", {u:+.1f}% versus cost"


def render_prompt(c: dict) -> str:
    s = c["stats"]
    direction = "up" if c["raw_pct"] > 0 else "down"
    src = "\n".join(f"- {x}" for x in c["sources"]) or "- (none found)"
    return f"""Alert date: {c['date']} at {c['time_et']} US Eastern.

Stock: {c['name']} ({c['ticker']}), sector benchmark {c['sector_etf']}.
Move today: {direction} {abs(c['raw_pct']):.1f}% to about ${c['price']:.2f}. About {c['abnormal_pct']:+.1f}% \
of that is not explained by the sector ({abs(c['z']):.1f}x the stock's typical daily variation).

What the news says (summarised by a local model from the headlines below):
Catalyst: {c['catalyst'] or 'unknown'} (confidence {c['news_confidence'] or 'n/a'})
Headline: {c['news_headline'] or 'n/a'}
Summary: {c['news_summary'] or 'n/a'}
Headlines:
{src}

Recent price behaviour before today:
5-day {_f(s['chg_5d_pct'], suffix='%')}, 20-day {_f(s['chg_20d_pct'], suffix='%')}, \
60-day {_f(s['chg_60d_pct'], suffix='%')}, 1-year {_f(s['chg_250d_pct'], suffix='%')}; \
{_f(s['drawdown_from_52w_high_pct'], suffix='%')} from its 52-week high.
Risk (1 year of daily data): annualised volatility {s['vol_ann_pct']:.0f}%, beta to S&P 500 \
{s['beta_spy']:.2f}, beta to sector {s['beta_sector']:.2f}, 1-day 95% VaR {s['var95_1d_pct']:.1f}%, \
expected shortfall {s['cvar95_1d_pct']:.1f}%.

Position (both accounts): {c['qty']:.0f} shares worth about ${c['value']:,.0f}, \
{c['weight_pct']:.1f}% of the portfolio{_cost(c)}.

Decide: SELL the whole position now, or HOLD it."""


def _r(x, nd=1):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def facts_v2(c: dict) -> dict:
    """The same facts as the v2 prose prompt, as a structured object (Jev's preferred input)."""
    s, m = c["stats"], c["market"]
    return {
        "alert": {"date": c["date"], "time_et": c["time_et"], "stock": f"{c['name']} ({c['ticker']})",
                  "move_today_pct": _r(c["raw_pct"]), "move_not_explained_by_sector_pct": _r(c["abnormal_pct"]),
                  "move_size_vs_typical_day": _r(abs(c["z"])), "price_now": _r(c["price"], 2)},
        "news": {"catalyst": c["catalyst"], "headline": c["news_headline"], "summary": c["news_summary"],
                 "headlines": c["sources"]} if (c["news_headline"] or c["sources"]) else "no news available",
        "base_rates": c["base_rates"],
        "market_backdrop": {k: (_r(v) if not isinstance(v, str) else v) for k, v in m.items()},
        "stock_before_today": {"chg_5d_pct": _r(s["chg_5d_pct"]), "chg_20d_pct": _r(s["chg_20d_pct"]),
                               "chg_60d_pct": _r(s["chg_60d_pct"]), "chg_1y_pct": _r(s["chg_250d_pct"]),
                               "from_52w_high_pct": _r(s["drawdown_from_52w_high_pct"]),
                               "volatility_ann_pct": _r(s["vol_ann_pct"], 0), "beta_spy": _r(s["beta_spy"], 2),
                               "beta_sector": _r(s["beta_sector"], 2), "var95_1d_pct": _r(s["var95_1d_pct"])},
        "position": {"shares": c["qty"], "value_usd": round(c["value"]), "share_of_portfolio_pct": _r(c["weight_pct"]),
                     "gain_vs_cost_pct": _r(c["unrealized_pct"])},
    }


def render_prompt_v2(c: dict) -> str:
    return ("Data for this alert (percentages are percent; base_rates use only outcomes known before the "
            "alert date):\n\n" + json.dumps(facts_v2(c), indent=1) +
            f"\n\nEstimate p_lower and p_lag_market for the next {HORIZON_DAYS} trading days and make the call.")


def build_request(c: dict, version: str, brief: bool = False) -> dict:
    """The request for one prompt version. brief=True adds the research brief (playbook.for_decisions) to the
    system prompt (and to Jev's state) and tags the version, e.g. v1+b1, so the scoreboard keeps them apart."""
    req = _build_request(c, version)
    if brief:
        text = playbook.for_decisions()
        req["system"] = req["system"] + "\n\n" + text
        if isinstance(req["jev_state"], str):
            req["jev_state"] = req["jev_state"] + "\n\n" + text
        else:
            req["jev_state"] = dict(req["jev_state"], research_brief=text)
        req["base_version"], req["version"] = version, f"{version}+{playbook.BRIEF_VERSION}"
    return req


def _build_request(c: dict, version: str) -> dict:
    if version == "v1":
        return {"ctx": c, "version": "v1", "system": SYSTEM, "user": render_prompt(c), "schema": SCHEMA, "parse": Decision,
                "jev_state": SYSTEM + "\n\n" + render_prompt(c),
                "jev_instructions": f"Should the couple sell the whole position now, or hold it, judged over the "
                                    f"next {HORIZON_DAYS} trading days? Buying more is not allowed.",
                "jev_criteria": {
                    "SELL": "The stock is likely to be lower in a month; exiting now reduces risk.",
                    "HOLD": "The stock is likely to be flat or higher in a month; selling now would lock in a worse price."}}
    return {"ctx": c, "version": "v2", "system": SYSTEM_V2, "user": render_prompt_v2(c), "schema": SCHEMA_V2, "parse": DecisionV2,
            "jev_state": facts_v2(c),
            "jev_instructions": f"Twenty trading days after this alert, where will the stock close compared with "
                                f"price_now? Use base_rates as the starting point, then the market backdrop and news.",
            "jev_criteria": {"SELL": "Below price_now.", "HOLD": "At or above price_now."},
            "jev_lag": True}


# --------------------------------------------------------------------------------------------
# Providers. Each returns (dict with decision, p_sell, p_lag_market, reasoning; model_id; raw_json).
# --------------------------------------------------------------------------------------------

def _norm(d: BaseModel) -> dict:
    p = getattr(d, "p_lower", None)
    p = d.p_sell if p is None else p
    return {"decision": d.decision, "p_sell": p, "p_lag_market": getattr(d, "p_lag_market", None),
            "reasoning": d.reasoning}


def _call_anthropic(cfg: dict, req: dict, timeout: float):
    import anthropic  # imported here so the rest of the app runs without the package

    client = anthropic.Anthropic(api_key=env("ANTHROPIC_API_KEY"), timeout=timeout)
    body = dict(model=cfg["model"], max_tokens=16000, system=req["system"],
                thinking={"type": "adaptive"},
                output_config={"effort": cfg.get("effort", "high"), "format": {"type": "json_schema", "schema": req["schema"]}},
                messages=[{"role": "user", "content": req["user"]}])
    with llmlog.call("anthropic", cfg["model"], "decision", system=req["system"], prompt=req["user"], request=body,
                     settings={"effort": cfg.get("effort", "high"), "max_tokens": 16000, "thinking": "adaptive",
                               "prompt": req["version"]}) as lc:
        resp = client.messages.create(**body)
        lc.anthropic(resp)
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"model declined: {getattr(resp, 'stop_details', None)}")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return _norm(req["parse"].model_validate_json(text)), resp.model, resp.model_dump_json()


def _call_gemini(cfg: dict, req: dict, timeout: float):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{cfg['model']}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": req["system"]}]},
        "contents": [{"role": "user", "parts": [{"text": req["user"]}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": req["schema"]},
    }
    if cfg.get("effort"):        # Gemini 4: thinkingLevel low | medium | high
        body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": cfg["effort"]}
    if cfg.get("max_tokens"):    # thinking + answer
        body["generationConfig"]["maxOutputTokens"] = int(cfg["max_tokens"])
    headers = {"x-goog-api-key": env("GEMINI_API_KEY")}
    logged = dict(system=req["system"], prompt=req["user"],
                  settings={"prompt": req["version"], "effort": cfg.get("effort"), "max_tokens": cfg.get("max_tokens")})

    def attempt():
        with llmlog.call("gemini", cfg["model"], "decision", request=body, **logged) as lc:
            resp = httpx.post(url, json=body, headers=headers, timeout=timeout)
            lc.http(resp)
            if resp.status_code == 400 and "responseJsonSchema" in resp.text:
                lc.fail("400: responseJsonSchema not supported; retrying with the schema in the prompt")
                return None
            resp.raise_for_status()
            data = resp.json()
            lc.gemini(data)
            return _parse_gemini(cfg, req, data)

    out = attempt()
    if out is None:
        # Older API surface: put the schema in the prompt instead; validation below still enforces it.
        body["generationConfig"].pop("responseJsonSchema")
        body["contents"][0]["parts"][0]["text"] += "\n\nRespond with JSON matching: " + json.dumps(req["schema"])
        out = attempt()
        if out is None:
            raise RuntimeError("Gemini rejected the JSON schema twice")
    return out


def _parse_gemini(cfg: dict, req: dict, data: dict):
    cand = (data.get("candidates") or [{}])[0]
    parts = cand.get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text:
        raise RuntimeError(f"empty response (finishReason={cand.get('finishReason')})")
    start, end = text.find("{"), text.rfind("}")
    return (_norm(req["parse"].model_validate_json(text[start:end + 1])), data.get("modelVersion", cfg["model"]),
            json.dumps(data))


def _call_openrouter_decisions(cfg: dict, req: dict, timeout: float):
    """Jev is a decision model on OpenRouter's Decisions API: typed choice + probabilities, no prose."""
    questions = {"action": {"type": "choice", "instructions": req["jev_instructions"], "criteria": req["jev_criteria"]}}
    if req.get("jev_lag"):
        questions["vs_market"] = {
            "type": "choice",
            "instructions": f"Over the next {HORIZON_DAYS} trading days, will this stock do better or worse than "
                            f"the S&P 500?",
            "criteria": {"WORSE": "The stock's return is below the S&P 500's.",
                         "BETTER": "The stock's return is equal to or above the S&P 500's."}}
    body = {"model": cfg["model"], "state": req["jev_state"], "questions": questions}
    with llmlog.call("openrouter_decisions", cfg["model"], "decision", prompt=req["jev_state"], request=body,
                     settings={"prompt": req["version"]}) as lc:
        resp = httpx.post("https://openrouter.ai/api/alpha/decisions", json=body, timeout=timeout,
                          headers={"Authorization": f"Bearer {env('OPENROUTER_API_KEY')}"})
        lc.http(resp)
        resp.raise_for_status()
        data = resp.json()
        lc.openrouter_decisions(data)
        return _parse_jev(cfg, data)


def _parse_jev(cfg: dict, data: dict):
    answers = data.get("answers", data)
    a = answers.get("action") or {}
    if a.get("type") == "refusal" or "choice" not in a:
        raise RuntimeError(f"no choice returned: {json.dumps(a)[:300]}")
    probs = a.get("probabilities") or {}
    p_sell = float(probs.get("SELL", 1.0 if a["choice"] == "SELL" else 0.0))
    lag = answers.get("vs_market") or {}
    p_lag = (lag.get("probabilities") or {}).get("WORSE")
    reasoning = (f"Jev returns no written reasoning. Probabilities: SELL {p_sell:.2f}, "
                 f"HOLD {float(probs.get('HOLD', 1 - p_sell)):.2f}; confidence {a.get('confidence', 'n/a')}."
                 + (f" Worse than S&P 500: {float(p_lag):.2f}." if p_lag is not None else ""))
    return ({"decision": a["choice"], "p_sell": p_sell, "p_lag_market": float(p_lag) if p_lag is not None else None,
             "reasoning": reasoning}, data.get("model", cfg["model"]), json.dumps(data))


def _call_openrouter_chat(cfg: dict, req: dict, timeout: float):
    """Any chat model on OpenRouter (e.g. openai/gpt-6.3-astra), same prompt and JSON schema as Opus."""
    # Thinking: either an effort level, or (reasoning_max_tokens) a hard token budget; OpenRouter takes one.
    reasoning = ({"max_tokens": int(cfg["reasoning_max_tokens"])} if cfg.get("reasoning_max_tokens")
                 else {"effort": cfg.get("effort", "high")})
    max_tokens = int(cfg.get("max_tokens", 16000))   # thinking + answer; keep room for the JSON after thinking
    body = {"model": cfg["model"], "max_tokens": max_tokens,
            "reasoning": reasoning,
            "usage": {"include": True},
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "decision", "strict": True, "schema": req["schema"]}},
            "messages": [{"role": "system", "content": req["system"]},
                         {"role": "user", "content": req["user"]}]}
    with llmlog.call("openrouter_chat", cfg["model"], "decision", system=req["system"], prompt=req["user"],
                     request=body, settings={**reasoning, "max_tokens": max_tokens,
                                             "prompt": req["version"]}) as lc:
        r = httpx.post("https://openrouter.ai/api/v1/chat/completions", timeout=timeout,
                       headers={"Authorization": f"Bearer {env('OPENROUTER_API_KEY')}"}, json=body)
        lc.http(r)
        r.raise_for_status()
        data = r.json()
        lc.openai_chat(data)
        text = data["choices"][0]["message"]["content"] or ""
        return _norm(req["parse"].model_validate_json(text)), data.get("model", cfg["model"]), json.dumps(data)


PROVIDERS = {"anthropic": _call_anthropic, "gemini": _call_gemini, "openrouter_decisions": _call_openrouter_decisions,
             "openrouter_chat": _call_openrouter_chat}


def model_configs(settings: Settings) -> dict[str, dict]:
    return (settings.raw.get("decisions") or {}).get("models") or DEFAULT_MODELS


def ask_one(label: str, cfg: dict, req: dict | str, timeout: float = 120) -> dict:
    """Call one model. Never raises; returns a row for the decisions table."""
    if cfg["provider"] == "rule":
        try:
            return {"model": label, "model_id": f"rule:{cfg['model']}", "prompt": "", "seconds": 0.0,
                    **momentum_call(req["ctx"])}
        except Exception as exc:  # noqa: BLE001
            return {"model": label, "model_id": f"rule:{cfg['model']}", "error": f"{type(exc).__name__}: {exc}"}
    if isinstance(req, str):
        req = {"version": "v1", "system": SYSTEM, "user": req, "schema": SCHEMA, "parse": Decision,
               "jev_state": SYSTEM + "\n\n" + req, "jev_instructions": "", "jev_criteria": {"SELL": "", "HOLD": ""}}
    prompt = (json.dumps(req["jev_state"]) if cfg["provider"] == "openrouter_decisions" and req.get("base_version", req["version"]) != "v1"
              else req["user"])
    row = {"model": label, "model_id": cfg["model"], "prompt": f"[{req['version']}]\n{prompt}"}
    key = KEY_FOR[cfg["provider"]]
    if not env(key):
        return row | {"error": f"{key} is not set in .env"}
    t0 = time.monotonic()
    try:
        with llmlog.context(ref=label):
            dec, model_id, raw = PROVIDERS[cfg["provider"]](cfg, req, timeout)

        def clip(x):
            return None if x is None else min(max(float(x), 0.0), 1.0)

        p = clip(dec["p_sell"])
        # The call must agree with the probability; the probability wins if a model contradicts itself.
        decision = "SELL" if p >= 0.5 else "HOLD"
        row |= {"decision": decision, "p_sell": p, "p_lag_market": clip(dec.get("p_lag_market")),
                "reasoning": dec["reasoning"].strip(), "model_id": model_id, "raw": raw}
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, httpx.HTTPStatusError):
            msg += f" | {exc.response.text[:300]}"
        log.error("decision from %s failed: %s", label, msg)
        row["error"] = msg[:1000]
    row["seconds"] = round(time.monotonic() - t0, 1)
    return row


def decide_alert(settings: Settings, alert_id: int, closes: pd.DataFrame, *, mode: str,
                 models: list[str] | None = None, redo: bool = False) -> list[dict]:
    """Ask each model (in parallel) about one alert and save the answers. Skips models already answered."""
    cfgs = model_configs(settings)
    labels = models or [m for m, c in cfgs.items() if c.get("live", True)]
    unknown = [m for m in labels if m not in cfgs]
    if unknown:
        raise ValueError(f"unknown models {unknown}; configured: {sorted(cfgs)}")
    with db.connect() as conn:
        alert = db.get_alert(conn, alert_id)
        done = db.decisions_for(conn, alert_id)
    if alert is None:
        raise ValueError(f"no alert {alert_id}")
    todo = [m for m in labels if redo or m not in done or done[m]["decision"] is None]
    if not todo:
        return []
    with llmlog.context(purpose="decision", alert_id=alert_id, ticker=alert["ticker"], mode=mode):
        rows = _ask(settings, build_context(settings, alert, closes), todo)
    save_rows(alert_id, rows, mode)
    return rows


def _ask(settings: Settings, ctx: dict, labels: list[str]) -> list[dict]:
    cfgs = model_configs(settings)
    timeout = float((settings.raw.get("decisions") or {}).get("timeout_seconds", 120))
    brief = bool((settings.raw.get("decisions") or {}).get("brief", True))   # research brief in every prompt
    # Each worker runs in a copy of this context, so its logged calls keep the alert and run labels.
    with ThreadPoolExecutor(max_workers=max(len(labels), 1)) as pool:
        return list(pool.map(lambda m, lc: lc.run(ask_one, m, cfgs[m], build_request(ctx, cfgs[m].get("prompt", "v1"), brief),
                                                  timeout),
                             labels, [llmlog.snapshot() for _ in labels]))


def save_rows(alert_id: int, rows: list[dict], mode: str) -> None:
    with db.connect() as conn:
        for r in rows:
            db.save_decision(conn, r | {"alert_id": alert_id, "mode": mode})
    from . import usage  # tokens and cost of the Opus calls, from their saved responses
    try:
        usage.sync_decisions()
    except Exception:  # noqa: BLE001
        log.exception("usage sync failed")


DISPLAY = {"neon_or": "Gemini 4 Neon (via OpenRouter)", "astra": "GPT-6.3 Astra (via OpenRouter)", "momentum": "Momentum rule (drop + below 50-day average)", "opus": "Claude Opus 5.5", "gemini_neon": "Gemini 4 Neon", "jev": "Jev (via OpenRouter)"}


def for_email(settings: Settings, move, triage_result: dict, closes: pd.DataFrame) -> list[dict]:
    """Ask the live models before the alert email is sent, so their calls can go in it. Never raises.

    Returns rows for the decisions table (saved by the caller once the alert has an id), each with a
    `display` name for the email.
    """
    try:
        t = triage_result.get("llm")
        alert = {"id": None, "ticker": move.ticker, "date": move.date, "raw_pct": move.raw_pct,
                 "abnormal_pct": move.abnormal_pct, "z": move.z, "created_at": db.now_iso(),
                 "triage": json.dumps({"llm": t, "sources": triage_result.get("sources", []),
                                       "items": triage_result.get("items", [])})}
        labels = [m for m, c in model_configs(settings).items() if c.get("live", True)]
        with llmlog.context(purpose="decision", ticker=move.ticker, mode="live"):
            rows = _ask(settings, build_context(settings, alert, closes), labels)
        for r in rows:
            r["display"] = model_configs(settings)[r["model"]].get("display") or DISPLAY.get(r["model"], r["model"])
        return rows
    except Exception:  # noqa: BLE001
        log.exception("model decisions for the %s email failed", move.ticker)
        return []


def in_email(settings: Settings) -> bool:
    return enabled(settings) and bool((settings.raw.get("decisions") or {}).get("in_email"))


def decide_live(settings: Settings, alert_id: int, closes: pd.DataFrame) -> None:
    """Hook for the alert job. Logs only; never raises."""
    try:
        rows = decide_alert(settings, alert_id, closes, mode="live")
        log.info("decisions for alert %s: %s", alert_id,
                 {r["model"]: r.get("decision") or r.get("error") for r in rows})
    except Exception:  # noqa: BLE001
        log.exception("decisions for alert %s failed", alert_id)


def enabled(settings: Settings) -> bool:
    return bool((settings.raw.get("decisions") or {}).get("enabled"))


def describe(row) -> str:
    when = datetime.fromisoformat(row["created_at"]).strftime("%Y-%m-%d")
    if row["decision"] is None:
        return f"  {row['model']:12} ERROR  {row['error']}"
    lag = f"  p_lag_spy {row['p_lag_market']:.2f}" if row["p_lag_market"] is not None else ""
    return (f"  {row['model']:12} {row['decision']:4}  p_lower {row['p_sell']:.2f}{lag}  ({row['mode']}, {when})\n"
            f"               {row['reasoning']}")
