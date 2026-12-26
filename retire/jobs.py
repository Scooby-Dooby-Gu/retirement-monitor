"""The two jobs: intraday swing check and monthly recap."""
from __future__ import annotations

import json
import logging
from datetime import date, datetime

from . import db, decide, detector, escalate, market, news_prior, notify, portfolio, recap, triage
from .config import Settings

log = logging.getLogger(__name__)


def run_check(settings: Settings, *, dry_run: bool = False, force: list[str] | None = None,
              ignore_closed: bool = False) -> dict:
    """Detect news-driven swings and email an alert for each. Returns a summary for logging."""
    force = [t.upper() for t in (force or [])]
    closes = market.fetch_closes(settings.all_symbols, period="2y")
    stale = closes.attrs.get("from_cache") or []
    if stale and not dry_run:
        # Yahoo and Massive both failed for these: their prices stop at the last ones we saved, so they
        # can't alert. At most one such email a day (send_failure).
        send_failure(settings, "prices", "Yahoo and Massive had no recent prices for " + ", ".join(stale)
                     + ". The monitor is using the last prices it saved for them, so moves in these can't "
                       "trigger alerts until a source comes back. Everything else is checked as normal.")
    today = datetime.now(settings.tz).date()
    last_bar = closes.index[-1].date()
    if last_bar != today and not (ignore_closed or force):
        if not market.nyse_open(today):
            return {"status": "market_closed", "last_bar": str(last_bar)}
        # A trading day (all checks run after the 9:30 open) with no price for today means the data
        # sources are down or behind. "partial" keeps the slot open for the next tick, and the error
        # triggers a failure email, instead of quietly recording a holiday.
        return {"status": "partial", "last_bar": str(last_bar),
                "errors": [f"no prices for today ({today}) yet; latest is {last_bar}. Yahoo and Finnhub "
                           "may be down or late, so no alerts were checked."]}

    snap = portfolio.snapshot(settings, closes)
    positions = {h["ticker"]: h for h in snap["holdings"]}
    summary = {"status": "ok", "as_of": snap["as_of"], "moves": [], "alerts": [], "errors": []}
    if stale:
        summary["stale_prices"] = stale

    for ticker in settings.tickers:
        try:
            _check_one(settings, ticker, closes, positions, snap, summary, force, dry_run)
        except Exception as e:  # noqa: BLE001
            # One bad ticker (data glitch, template error) must not cost the alerts for the others.
            log.exception("check for %s failed", ticker)
            summary["errors"].append(f"{ticker}: {type(e).__name__}: {e}")
    if summary["errors"]:
        summary["status"] = "partial"  # not counted as done, so the slot is retried on the next tick
    # Last, once every email is out: the news reads as traces, if Phoenix is running. Never raises.
    from . import tracing
    for read in summary.pop("news_reads", []):
        tracing.export_news(settings, **read)
    return summary


def _already_alerted(raw_pct: float, earlier: list, big_move_pct: float | None) -> bool:
    """One alert on a fall and one on a rise per stock per day. `earlier`: today's alert rows on this stock. One that was
    held back counts too, so it isn't read again at every check, until the move is big enough to be always emailed."""
    return any((a["raw_pct"] < 0) == (raw_pct < 0) and (a["sent"] or not detector.is_big(raw_pct, big_move_pct))
               for a in earlier)


def _check_one(settings: Settings, ticker: str, closes, positions: dict, snap: dict, summary: dict,
               force: list[str], dry_run: bool) -> None:
    d = settings.detector
    move = detector.analyze(
        closes, ticker, settings.benchmark(ticker),
        z_threshold=d["z_threshold"], min_abs_move_pct=d["min_abs_move_pct"],
        beta_lookback_days=d["beta_lookback_days"], vol_lookback_days=d["vol_lookback_days"],
        big_move_pct=d.get("big_move_pct"),
    )
    if move is None:
        return
    summary["moves"].append(move.to_dict())
    if not (move.flagged or ticker in force):
        return

    with db.connect() as conn:
        earlier = db.alerts_on(conn, move.date, ticker)
    if ticker not in force and _already_alerted(move.raw_pct, earlier, d.get("big_move_pct")):
        log.info("%s already alerted today at %s", ticker, ", ".join(f"{a['raw_pct']:+.1f}%" for a in earlier))
        return

    result = triage.triage(move, settings.name(ticker), settings.llm, settings.triage, closes=closes)
    read = {"move": move, "name": settings.name(ticker), "result": result, "alert_id": None, "held_back": None,
            "label": "dry run" if dry_run else None}
    summary.setdefault("news_reads", []).append(read)      # run_check traces these at the end and drops them
    suppressed = triage.should_suppress(result, settings, move)
    read["held_back"] = suppressed
    t = result.get("llm")
    calls = []
    # Tier 2 -> 3: fixed rules decide whether Opus takes a closer look (after this email goes out).
    reasons = [] if suppressed else escalate.alert_reasons(settings, move, result, positions[ticker])
    if not suppressed:
        # Outside models' SELL/HOLD calls, shown in the email (config decisions.in_email). Never raises.
        if decide.in_email(settings):
            calls = decide.for_email(settings, move, result, closes)
        subject = f"{ticker} {move.raw_pct:+.1f}% today" + (f": {t['headline']}" if t else "")
        html = notify.render("alert.html", move=move, name=settings.name(ticker), t=t,
                             sources=result.get("sources", []), position=positions[ticker], snap=snap,
                             sector_news=triage.called_sector_news(result, settings.triage), big_move_pct=d.get("big_move_pct"),
                             calls=calls, escalation=reasons, agent_name=_agent_name(settings))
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
                                                                  "items": result.get("items", []),
                                                                  # what the news agent opened, for the risk agent
                                                                  "articles": result.get("articles", {}),
                                                                  # its calls in the model-call log
                                                                  "run_ref": result.get("run_ref"),
                                                                  "agent_error": result.get("agent_error")})
            read["alert_id"] = alert_id
            try:   # news vs no-news base rate, scored by the learning loop like a model (never blocks the alert)
                news_prior.record(conn, alert_id, move.raw_pct, {"llm": t})
            except Exception:  # noqa: BLE001
                log.exception("news_prior for alert %s failed", alert_id)
        if calls:
            decide.save_rows(alert_id, calls, "live")
        elif decide.enabled(settings):
            # Not in the email (or suppressed): ask after the alert is logged, log only. Never raises.
            decide.decide_live(settings, alert_id, closes)
        if not suppressed:
            where_opus = escalate_alert(settings, alert_id, reasons, closes)
            if where_opus:
                summary.setdefault("escalations", []).append({"ticker": ticker, "result": where_opus})
    elif reasons:
        summary.setdefault("escalations", []).append({"ticker": ticker, "result": "dry run, would escalate: "
                                                      + "; ".join(reasons)})
    summary["alerts"].append({"ticker": ticker, "raw_pct": move.raw_pct, "z": move.z, "result": where})


def _agent_name(settings, short=False) -> str:
    from . import agent   # imported late: agent imports this module's neighbours
    return agent.names(settings)[1 if short else 0]


def escalate_alert(settings: Settings, alert_id: int, reasons: list[str], closes, *, dry_run: bool = False,
                   mode: str = "live", force: bool = False) -> str | None:
    """Run the Opus investigation for an escalated alert and email its plan. Never raises.

    Returns what happened (for the run log), or None when the alert wasn't escalated.
    """
    from . import agent

    with db.connect() as conn:
        if not reasons:
            db.save_escalation(conn, "alert", alert_id, [], "not_escalated")
            return None
        alert = db.get_alert(conn, alert_id)
    block = None if force else escalate.budget_block(settings)
    if block:
        with db.connect() as conn:
            db.save_escalation(conn, "alert", alert_id, reasons, "skipped", block)
        log.warning("not escalating alert %s: %s", alert_id, block)
        return f"skipped: {block}"
    try:
        out = agent.review_alert(settings, alert, closes, reasons, mode=mode)
    except Exception as exc:  # noqa: BLE001
        log.exception("Opus review of alert %s failed", alert_id)
        with db.connect() as conn:
            db.save_escalation(conn, "alert", alert_id, reasons, "failed", f"{type(exc).__name__}: {exc}"[:1000])
        return f"failed: {type(exc).__name__}: {exc}"[:300]
    with db.connect() as conn:
        db.save_escalation(conn, "alert", alert_id, reasons, "ran", "", out["plan_id"])
        p = agent.plan_for_email(settings, db.get_plan(conn, out["plan_id"]))
    a = out["answer"]
    title = f"{alert['ticker']}: {agent.names(settings)[1]} proposes {a.decision}"
    from . import approvals
    try:
        code = approvals.code_for_email(settings, out["plan_id"])
    except Exception:  # noqa: BLE001  (never cost the plan email)
        log.exception("approval code for plan %s failed", out["plan_id"])
        code = None
    html = notify.render("plan.html", p=p, title=title, when=alert["date"], approve_code=code)
    where = notify.deliver(f"{title} (plan #{out['plan_id']}, needs your OK)", html,
                           kind=f"plan-{out['plan_id']}", dry_run=dry_run)
    log.info("Agent plan %s for alert %s: %s, $%.2f, %s", out["plan_id"], alert_id, a.decision, out["cost_usd"], where)
    return f"plan #{out['plan_id']} {a.decision} (${out['cost_usd']:.2f}): {where}"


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
    from . import trades, usage
    usage_line = usage.summary_line(days=None, month=f"{year}-{month:02d}")
    try:   # real trades and every plan on paper, as of month end (never blocks the recap)
        trades.paper_backfill(settings.tz, closes)
        trades.mark(closes)
        acted = trades.by_plan(trades.report(settings, closes, as_of=stats["end_date"], kind="real"))
        paper = trades.by_plan(trades.report(settings, closes, as_of=stats["end_date"], kind="paper"))
    except Exception:  # noqa: BLE001
        log.exception("trades for the recap failed")
        acted, paper = [], []
    html = notify.render("recap.html", s=stats, n=narrative, alerts=alerts, usage_line=usage_line,
                         acted=acted, paper=paper, paper_score=trades.scorecard(paper), horizons=trades.HORIZONS)
    where = notify.deliver(recap.subject(stats), html, kind=f"recap-{year}-{month:02d}", dry_run=dry_run)
    return {"status": "ok", "month": f"{year}-{month:02d}", "narrative": narrative is not None,
            "llm_error": error, "result": where}


def run_weekly(settings: Settings, *, dry_run: bool = False, closes=None, client=None) -> dict:
    """Weekly whole-portfolio review: code computes risk, Gemma explains it, Opus drafts a plan if a limit is crossed."""
    from . import agent, review, usage

    closes = closes if closes is not None else market.fetch_closes(settings.all_symbols, period="2y")
    r = review.compute(settings, closes)
    note, error = review.write_note(r, settings.llm)
    plan, skipped = None, None
    if r["reasons"]:
        skipped = escalate.budget_block(settings)
        if dry_run and client is None:
            skipped = "dry run"
        if not skipped:
            try:
                out = agent.review_portfolio(settings, r, closes, r["reasons"], client=client)
                with db.connect() as conn:
                    db.save_escalation(conn, "weekly", None, r["reasons"], "ran", "", out["plan_id"])
                    plan = agent.plan_for_email(settings, db.get_plan(conn, out["plan_id"]))
            except Exception as exc:  # noqa: BLE001
                log.exception("Opus weekly review failed")
                skipped = f"it failed ({type(exc).__name__})"
                with db.connect() as conn:
                    db.save_escalation(conn, "weekly", None, r["reasons"], "failed", str(exc)[:1000])
        elif not dry_run:
            with db.connect() as conn:
                db.save_escalation(conn, "weekly", None, r["reasons"], "skipped", skipped)
    with db.connect() as conn:
        pending = len(db.list_plans(conn, "pending"))
    from .escalate import cfg as esc_cfg, sector_weights
    html = notify.render("review.html", r=r, note=note, p_plan=plan, skipped=skipped, pending=pending,
                         usage_line=usage.summary_line(days=7), sectors=sector_weights(settings, r["risk"]),
                         limits=esc_cfg(settings), agent_name=_agent_name(settings))
    status = "limit crossed" if r["reasons"] else ("some risk figures missing" if r.get("missing") else "within limits")
    subject = f"Weekly risk review: {status}" + \
        (f", {_agent_name(settings, short=True)} proposes {plan['decision']}" if plan else "")
    where = notify.deliver(subject, html, kind=f"weekly-{r['facts']['as_of']}", dry_run=dry_run)
    return {"status": "ok", "as_of": r["facts"]["as_of"], "reasons": r["reasons"], "flags": r["flags"],
            "llm_error": error, "plan": plan["id"] if plan else None, "skipped": skipped, "result": where}


def run_learn(settings: Settings, closes=None) -> dict:
    """Daily: score past calls at 5 and 20 trading days; Opus writes lessons on its scored calls."""
    from . import learn

    closes = closes if closes is not None else market.fetch_closes(settings.all_symbols, period="2y")
    out = learn.run(settings, closes)
    # learn.run never raises; turn its "error" into the errors list the scheduler checks, so a failed
    # day is retried and reported instead of being recorded as done.
    errors = [f"learning loop: {out['error']}"] if out.get("error") else []
    try:   # paper-track any plan that has no paper trades yet, then freeze each trade's 5/20/60-day value
        from . import trades
        out["paper_trades"] = len(trades.paper_backfill(settings.tz, closes))
        out["trade_marks"] = trades.mark(closes)
    except Exception as exc:  # noqa: BLE001
        log.exception("trade marks failed")
        errors.append(f"trade marks: {exc}")
    return {"status": "partial" if errors else "ok", "errors": errors} | out


def send_failure(settings: Settings, kind: str, error: str) -> None:
    """At most one failure email per job kind per day, so a broken setup doesn't flood your inbox.

    Goes through deliver(), so if email itself is down the message waits in the outbox and is
    retried every tick; the day is marked done only once it was sent or safely queued."""
    today = datetime.now(settings.tz).strftime("%Y-%m-%d")
    slot = f"{today}:{kind}"
    with db.connect() as conn:
        if db.run_done(conn, "failure_email", slot):
            return
    html = notify.render("failure.html", kind=kind, error=error[-3000:], when=today)
    try:
        where = notify.deliver("Retirement monitor: needs attention", html, kind="failure")
    except Exception as exc:  # noqa: BLE001  (e.g. the database itself is broken): try again next tick
        log.exception("could not send or queue failure email")
        where = f"failed: {type(exc).__name__}"
    with db.connect() as conn:
        db.record_run(conn, "failure_email", slot, "error" if where.startswith("failed") else "ok", where[:500])
