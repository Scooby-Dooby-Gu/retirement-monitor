"""The two jobs: intraday swing check and monthly recap."""
from __future__ import annotations

import json
import logging
from datetime import date, datetime

from . import db, decide, detector, market, notify, portfolio, recap, triage
from .config import Settings

log = logging.getLogger(__name__)


def run_check(settings: Settings, *, dry_run: bool = False, force: list[str] | None = None,
              ignore_closed: bool = False) -> dict:
    """Detect news-driven swings and email an alert for each. Returns a summary for logging."""
    force = [t.upper() for t in (force or [])]
    closes = market.fetch_closes(settings.all_symbols, period="2y")
    today = datetime.now(settings.tz).date()
    last_bar = closes.index[-1].date()
    if last_bar != today and not (ignore_closed or force):
        return {"status": "market_closed", "last_bar": str(last_bar)}

    snap = portfolio.snapshot(settings, closes)
    positions = {h["ticker"]: h for h in snap["holdings"]}
    summary = {"status": "ok", "as_of": snap["as_of"], "moves": [], "alerts": [], "errors": []}

    for ticker in settings.tickers:
        try:
            _check_one(settings, ticker, closes, positions, snap, summary, force, dry_run)
        except Exception as e:  # noqa: BLE001
            # One bad ticker (data glitch, template error) must not cost the alerts for the others.
            log.exception("check for %s failed", ticker)
            summary["errors"].append(f"{ticker}: {type(e).__name__}: {e}")
    if summary["errors"]:
        summary["status"] = "partial"  # not counted as done, so the slot is retried on the next tick
    return summary


def _check_one(settings: Settings, ticker: str, closes, positions: dict, snap: dict, summary: dict,
               force: list[str], dry_run: bool) -> None:
    d = settings.detector
    move = detector.analyze(
        closes, ticker, settings.benchmark(ticker),
        z_threshold=d["z_threshold"], min_abs_move_pct=d["min_abs_move_pct"],
        beta_lookback_days=d["beta_lookback_days"], vol_lookback_days=d["vol_lookback_days"],
    )
    if move is None:
        return
    summary["moves"].append(move.to_dict())
    if not (move.flagged or ticker in force):
        return

    with db.connect() as conn:
        prev = db.last_alert(conn, move.date, ticker)
    if prev and ticker not in force:
        grew = abs(move.raw_pct) >= abs(prev["raw_pct"]) + d["realert_extra_pct"]
        same_dir = (move.raw_pct > 0) == (prev["raw_pct"] > 0)
        if not (grew and same_dir):
            log.info("%s already alerted today at %+.1f%%", ticker, prev["raw_pct"])
            return

    result = triage.triage(move, settings.name(ticker), settings.llm, settings.triage)
    suppressed = triage.should_suppress(result, settings.triage)
    t = result.get("llm")
    calls = []
    if not suppressed:
        # Outside models' SELL/HOLD calls, shown in the email (config decisions.in_email). Never raises.
        if decide.in_email(settings):
            calls = decide.for_email(settings, move, result, closes)
        subject = f"{ticker} {move.raw_pct:+.1f}% today" + (f": {t['headline']}" if t else "")
        html = notify.render("alert.html", move=move, name=settings.name(ticker), t=t,
                             sources=result.get("sources", []), position=positions[ticker], snap=snap,
                             calls=calls)
        # deliver() queues the email for retry instead of raising, so the alert is always logged below
        # and the next check doesn't send a duplicate.
        where = notify.deliver(subject, html, kind=f"alert-{ticker}", dry_run=dry_run)
    else:
        where = "suppressed (sector/macro move)"
    if not dry_run:
        with db.connect() as conn:
            alert_id = db.save_alert(conn, move.date, ticker, move.raw_pct, move.abnormal_pct, move.z,
                                     sent=not suppressed, triage={"llm": t, "error": result.get("error"),
                                                                  "sources": result.get("sources", []),
                                                                  # every headline, for the decision models
                                                                  "items": result.get("items", [])})
        if calls:
            decide.save_rows(alert_id, calls, "live")
        elif decide.enabled(settings):
            # Not in the email (or suppressed): ask after the alert is logged, log only. Never raises.
            decide.decide_live(settings, alert_id, closes)
    summary["alerts"].append({"ticker": ticker, "raw_pct": move.raw_pct, "z": move.z, "result": where})


def previous_month(today: date) -> tuple[int, int]:
    return (today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1)


def run_recap(settings: Settings, year: int, month: int, *, dry_run: bool = False) -> dict:
    closes = market.fetch_closes(settings.all_symbols, period="2y")
    stats = portfolio.recap_stats(settings, closes, year, month)
    start, end = f"{year}-{month:02d}-01", f"{year}-{month:02d}-31"
    with db.connect() as conn:
        rows = db.alerts_between(conn, start, end)
    alerts = []
    for r in rows:
        if not r["sent"]:
            continue
        t = (json.loads(r["triage"]) or {}).get("llm") if r["triage"] else None
        alerts.append({"date": r["date"], "ticker": r["ticker"], "raw_pct": r["raw_pct"],
                       "headline": t["headline"] if t else None})

    narrative, error = recap.write_narrative(stats, alerts, settings.llm)
    html = notify.render("recap.html", s=stats, n=narrative, alerts=alerts)
    where = notify.deliver(recap.subject(stats), html, kind=f"recap-{year}-{month:02d}", dry_run=dry_run)
    return {"status": "ok", "month": f"{year}-{month:02d}", "narrative": narrative is not None,
            "llm_error": error, "result": where}


def send_failure(settings: Settings, kind: str, error: str) -> None:
    """At most one failure email per day, so a broken setup doesn't flood your inbox."""
    today = datetime.now(settings.tz).strftime("%Y-%m-%d")
    with db.connect() as conn:
        if db.any_run(conn, "failure_email", today):
            return
        db.record_run(conn, "failure_email", today, "ok", kind)
    html = notify.render("failure.html", kind=kind, error=error[-3000:], when=today)
    try:
        notify.send("Retirement monitor: needs attention", html, kind="failure")
    except Exception:  # noqa: BLE001
        log.exception("could not send failure email")
