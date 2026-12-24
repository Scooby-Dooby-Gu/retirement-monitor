"""What `retire tick` runs, and when. launchd calls tick every 15 minutes; tick catches up after the Mac sleeps.

Every scheduled job is a row in JOBS: a kind, the slots it is due for at `now`, and what to run. A slot names one
occurrence (a check time on a day, a day, an ISO week, a month). The `runs` table records each attempt, and a slot
is finished once an attempt has a *done* status:

    (no row) ──run──▶ ok             done
                 ├──▶ market_closed  done  (a holiday or no fresh prices: nothing to do)
                 ├──▶ partial        not done: some tickers or emails failed; retried on the next tick
                 └──▶ error          not done: the job raised; a failure email goes out; retried on the next tick

A slot that never reaches a done status is retried on every tick while it is still due (a check slot stays due
for CHECK_WINDOW after its time; a day, week or month slot until that period ends). Failure emails are capped at
one per kind per hour (jobs.send_failure).

Emails that failed to send are a separate state machine, the outbox (notify.py), flushed at the start of each tick.
All stored statuses and their allowed changes: states.py.
"""
from __future__ import annotations

import json
import logging
import traceback
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Callable

from . import db, jobs, notify, snapshots
from .config import Settings, load_settings
from .states import RunStatus

log = logging.getLogger(__name__)

CHECK_WINDOW = timedelta(hours=4)   # a missed check time is still run this long afterwards
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


@dataclass(frozen=True)
class Job:
    kind: str                                            # the runs table's `kind`
    due: Callable[[Settings, datetime], list[str]]       # slots that are due at `now` (finished or not)
    run: Callable[[Settings, datetime], dict]            # returns a summary with "status" (a RunStatus value)


# ------------------------------------------------------------------------------------------------ due rules

def _leadwatch_module():
    try:
        from .lead import watch
    except ImportError:            # the watcher is optional (git-ignored on some machines)
        return None
    return watch


def _leadwatch_due(settings: Settings, now: datetime) -> list[str]:
    watch = _leadwatch_module()
    slot = watch.due_slot(settings, now) if watch else None
    return [slot] if slot else []


def _check_due(settings: Settings, now: datetime) -> list[str]:
    if now.weekday() >= 5:
        return []
    out = []
    for hhmm in settings.schedule["check_times"]:
        at = datetime.combine(now.date(), time.fromisoformat(hhmm), settings.tz)
        if at <= now <= at + CHECK_WINDOW:
            out.append(f"{now:%Y-%m-%d}T{hhmm}")
    return out


def _daily_after(enabled: Callable[[Settings], bool], at: Callable[[Settings], str]):
    """Due once a weekday, from `at` (HH:MM, local) to midnight."""
    def due(settings: Settings, now: datetime) -> list[str]:
        ok = now.weekday() < 5 and enabled(settings) and now.time() >= time.fromisoformat(at(settings))
        return [f"{now:%Y-%m-%d}"] if ok else []
    return due


def _learning(settings: Settings) -> dict:
    return settings.raw.get("learning") or {}


def _regime_cfg(settings: Settings) -> dict:
    from . import regime
    return regime.cfg(settings)


def _weekly_due(settings: Settings, now: datetime) -> list[str]:
    wk = settings.raw.get("weekly_review") or {}
    if not wk.get("enabled", True):
        return []
    day = WEEKDAYS.index(wk.get("day", "fri")[:3].lower())
    at = time.fromisoformat(wk.get("time", "17:00"))
    if now.weekday() > day or (now.weekday() == day and now.time() >= at):
        iso = now.isocalendar()
        return [f"{iso.year}-W{iso.week:02d}"]
    return []


def _lessons_cfg(settings: Settings) -> dict:
    d = {"enabled": False, "time": "09:00"}
    return d | ((settings.raw.get("learning") or {}).get("rounds") or {})


def _lessons_due(settings: Settings, now: datetime) -> list[str]:
    """The lessons round: from the first Saturday of the month at learning.rounds.time, until the month ends.
    Off unless learning.rounds.enabled (it spends money: about $5 to $8 a round, capped by budget_usd)."""
    cfg = _lessons_cfg(settings)
    if not cfg["enabled"]:
        return []
    first_sat = 1 + (5 - now.replace(day=1).weekday()) % 7
    if now.day > first_sat or (now.day == first_sat and now.time() >= time.fromisoformat(cfg["time"])):
        return [now.strftime("%Y-%m")]
    return []


def _run_lessons(settings: Settings, now: datetime) -> dict:
    from research.dspy_neon import lesson_round
    return lesson_round.monthly(settings)


def _recap_slot(now: datetime) -> str:
    y, m = jobs.previous_month(now.date())
    return f"{y}-{m:02d}"


def _recap_due(settings: Settings, now: datetime) -> list[str]:
    sched = settings.schedule
    if now.day >= sched["recap_day"] and now.time() >= time.fromisoformat(sched["recap_time"]):
        return [_recap_slot(now)]
    return []


def _run_recap(settings: Settings, now: datetime) -> dict:
    y, m = jobs.previous_month(now.date())
    return jobs.run_recap(settings, y, m)


def _breadth_cfg(settings: Settings) -> dict:
    from . import breadth
    return breadth.cfg(settings)


def _run_breadth(settings: Settings, now: datetime) -> dict:
    """Nightly own breadth build (retire/breadth_build.py); catches up any days missed while the Mac slept."""
    from . import breadth_build
    return breadth_build.update(settings, today=now.date())


def _run_risk_score(settings: Settings, now: datetime) -> dict:
    from . import risk_score
    return risk_score.run(settings, today=now.date())


def _run_regime(settings: Settings, now: datetime) -> dict:
    from . import regime
    return regime.run(settings)


def _run_snapshot(settings: Settings, now: datetime) -> dict:
    """Reads portfolio.yaml again: earlier jobs in this tick can take minutes, and a fill may have been entered."""
    taken_at = db.now_iso()
    return snapshots.run(load_settings(), now, taken_at)


JOBS: list[Job] = [
    Job("leadwatch", _leadwatch_due, lambda s, now: _leadwatch_module().run(s)),
    Job("check", _check_due, lambda s, now: jobs.run_check(s)),
    Job("snapshot", snapshots.due, _run_snapshot),
    Job("learn", _daily_after(lambda s: _learning(s).get("enabled", True), lambda s: _learning(s).get("time", "16:45")),
        lambda s, now: jobs.run_learn(s)),
    Job("trend", _daily_after(lambda s: _regime_cfg(s)["enabled"], lambda s: _regime_cfg(s)["time"]), _run_regime),
    Job("breadth", _daily_after(lambda s: _breadth_cfg(s)["enabled"] and _breadth_cfg(s)["primary"] == "own",
                                lambda s: _breadth_cfg(s)["build_time"]), lambda s, now: _run_breadth(s, now)),
    Job("risk_score", _daily_after(lambda s: _breadth_cfg(s)["alert"], lambda s: _breadth_cfg(s)["build_time"]),
        _run_risk_score),
    Job("weekly", _weekly_due, lambda s, now: jobs.run_weekly(s)),
    Job("recap", _recap_due, _run_recap),
    Job("lessons", _lessons_due, _run_lessons),
]


# ------------------------------------------------------------------------------------------------ the tick

def pending(settings: Settings, now: datetime, jobs_: list[Job] | None = None) -> list[tuple[Job, list[str]]]:
    """(job, unfinished due slots) for every job with work to do at `now`, in JOBS order."""
    out = []
    for job in jobs_ or JOBS:
        slots = job.due(settings, now)
        if slots:
            with db.connect() as conn:
                slots = [s for s in slots if not db.run_done(conn, job.kind, s)]
        if slots:
            out.append((job, slots))
    return out


def tick(settings: Settings, now: datetime | None = None) -> None:
    """Run whatever is due. Each job's slots are recorded together: one check run covers every missed check time."""
    now = now or datetime.now(settings.tz)
    flush_outbox(settings)
    for job, slots in pending(settings, now):
        guarded(settings, job.kind, slots, lambda job=job: job.run(settings, now))


def flush_outbox(settings: Settings) -> None:
    """Resend emails that failed earlier. Runs on every tick, outside the check/recap windows."""
    try:
        result = notify.flush_outbox()
    except Exception:  # noqa: BLE001
        log.exception("outbox flush failed")
        return
    if result["sent"] or result["gave_up"]:
        log.info("outbox: %s", result)
    if result["gave_up"]:
        jobs.send_failure(settings, "outbox", "Gave up resending after 7 days:\n" + "\n".join(result["gave_up"]))


def guarded(settings: Settings, kind: str, slots: list[str], fn) -> RunStatus:
    """Run one job, never raising. Records its status for each slot and emails any problems."""
    try:
        summary = fn()
        try:
            status = RunStatus(summary.get("status", "ok"))
        except ValueError:   # an unknown status isn't done, so the slot is retried, as before
            log.warning("%s returned unknown status %r; treating it as partial", kind, summary.get("status"))
            status = RunStatus.PARTIAL
        detail = json.dumps({k: v for k, v in summary.items() if k != "moves"}, default=str)
        log.info("%s %s -> %s", kind, slots, detail)
        problems = list(summary.get("errors", []))
        problems += [f"{a['ticker']}: {a['result']}" for a in summary.get("alerts", [])
                     if str(a.get("result", "")).startswith("queued")]
        if str(summary.get("result", "")).startswith("queued"):
            problems.append(f"recap: {summary['result']}")
        if problems:
            jobs.send_failure(settings, kind, "Some emails or tickers had problems (queued emails are retried "
                              "every 15 minutes):\n" + "\n".join(problems))
    except Exception:  # noqa: BLE001
        status, detail = RunStatus.ERROR, traceback.format_exc()
        log.error("%s failed:\n%s", kind, detail)
        jobs.send_failure(settings, kind, detail)
    with db.connect() as conn:
        for slot in slots:
            db.record_run(conn, kind, slot, status.value, detail[:4000])
    return status
