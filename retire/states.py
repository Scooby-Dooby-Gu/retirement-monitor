"""Every stored status in the app, and the only ways each one may change.

Stored state machines (a status column; db.py checks each change against TRANSITIONS):

  runs.status (one row per attempt at a scheduled slot; see scheduler.py)
      (none) ─▶ ok | market_closed          the slot is done
      (none) ─▶ partial | error             not done: retried on the next tick while the slot is still due

  outbox.status (an email that couldn't be sent at once; notify.py)
      pending ─▶ pending                    another failed retry (attempts + 1)
      pending ─▶ sent                       a retry worked
      pending ─▶ gave_up                    still failing after 7 days; a failure email says so

  plans.status (an agent's proposal; nothing is ever traded by the app)
      pending ─▶ approved | rejected        `retire plans approve|reject N`, or `retire trades add --plan N`
      approved ◀─▶ rejected                 the owner changed their mind (the note and decided_at are updated)

  escalations.status (one row per alert or weekly review; a record, never changed after it is written)
      not_escalated | skipped (budget or daily cap) | ran | failed

  lead_messages.alerted (each Discord post the watcher stored)
      new ─▶ emailed                        sent in a watcher email
      new ─▶ held_back                      judged chatter; in suppressed.jsonl and the evening digest

  lesson_rules.status (a gated lesson for the Neon agent; lessons.py, research/dspy_neon/lesson_round.py)
      candidate ─▶ live | rejected | waiting    passed the gate | failed it | too few matching cases
      waiting ─▶ live | rejected | waiting      re-tried in a later round once more cases match
      live ─▶ live | retired                    re-checked each round; two fails, or pushed out of a full set

Derived state machines (no status column; the rule lives in the code named):

  decisions row per (alert, model), db.save_decision
      none ─▶ failed | answered; failed ─▶ answered. An answer is replaced only by another answer (a redo; its
      scores and lesson are dropped), and a live answer only by another live one: a backfill made with hindsight
      or a failed redo can't replace the record of what the model said at the time.
  re-alert, jobs._check_one: a second alert for a ticker on the same day only when the move grew by
      detector.realert_extra_pct in the same direction.
  buy-back, regime.buyback_signals: a momentum SELL arms it; the first close above the 50-day average after the
      sell fires it once (runs kind "buyback", slot per alert); it disarms after regime.buyback_days.
  market regime, regime.run: the exposure (100 / 75 / 50%) is the detail of the last ok "regime" run; each month
      it is recomputed, and an email always goes out, saying CHANGED with share counts when the level moved.
  lead channel seeding, lead.watch: a channel's first read only stores what is there (no email).
"""
from __future__ import annotations

from enum import Enum, IntEnum


class InvalidTransition(ValueError):
    pass


class RunStatus(str, Enum):
    OK = "ok"
    MARKET_CLOSED = "market_closed"
    PARTIAL = "partial"
    ERROR = "error"


RUN_DONE = (RunStatus.OK, RunStatus.MARKET_CLOSED)


class EmailStatus(str, Enum):
    PENDING = "pending"
    SENT = "sent"
    GAVE_UP = "gave_up"


class PlanStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class EscalationStatus(str, Enum):
    NOT_ESCALATED = "not_escalated"
    SKIPPED = "skipped"
    RAN = "ran"
    FAILED = "failed"


class LeadPost(IntEnum):
    NEW = 0
    EMAILED = 1
    HELD_BACK = 2


class LessonStatus(str, Enum):
    CANDIDATE = "candidate"
    WAITING = "waiting"
    LIVE = "live"
    REJECTED = "rejected"
    RETIRED = "retired"


TRANSITIONS: dict[type, dict] = {
    LessonStatus: {LessonStatus.CANDIDATE: {LessonStatus.LIVE, LessonStatus.REJECTED, LessonStatus.WAITING},
                   LessonStatus.WAITING: {LessonStatus.LIVE, LessonStatus.REJECTED, LessonStatus.WAITING},
                   LessonStatus.LIVE: {LessonStatus.LIVE, LessonStatus.RETIRED}},
    EmailStatus: {EmailStatus.PENDING: {EmailStatus.PENDING, EmailStatus.SENT, EmailStatus.GAVE_UP}},
    PlanStatus: {PlanStatus.PENDING: {PlanStatus.APPROVED, PlanStatus.REJECTED},
                 PlanStatus.APPROVED: {PlanStatus.APPROVED, PlanStatus.REJECTED},
                 PlanStatus.REJECTED: {PlanStatus.REJECTED, PlanStatus.APPROVED}},
    LeadPost: {LeadPost.NEW: {LeadPost.EMAILED, LeadPost.HELD_BACK}},
}


def check(kind: type, old, new):
    """Return `new` as a `kind` member if old -> new is allowed; raise InvalidTransition otherwise."""
    try:
        old_s, new_s = kind(old), kind(new)
    except ValueError as exc:
        raise InvalidTransition(f"{kind.__name__}: {exc}") from None
    if new_s not in TRANSITIONS[kind].get(old_s, set()):
        raise InvalidTransition(f"{kind.__name__}: {old_s.name.lower()} -> {new_s.name.lower()} is not allowed")
    return new_s
