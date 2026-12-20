"""A per-alert risk score in [0, 1], with feedback in words, for the optimiser; and the set-level risk scorecard.

The agent is a risk manager (owner, 2026-12-19), so the score is about losses avoided and protection that cost
too much, not about returns or hit rate. On one alert, over the next 20 trading days:

  big drop (while held, the stock fell BIG_DROP_PCT or more below the alert price):
      score = f, the share of the position sold (selling at the alert price avoids that part of the fall)
  otherwise start at 1 and subtract
      false alarm      the call sold part f and the stock then rose r%:  FALSE_ALARM_MAX x f x min(1, r / FULL_COST_PCT)
      sale on noise    the call sold part f and the stock never fell NOISE_PCT below the alert price: NOISE_SALE x f
                       (on top of any false-alarm cost: "selling on noise is not" an acceptable cost, per the prompt)
      unprotected dip  the part kept fell NOISE_PCT..BIG_DROP_PCT below the alert price:
                       DIP_MAX x (1 - f) x (dd - NOISE_PCT) / (BIG_DROP_PCT - NOISE_PCT)
  and, where a holding or sector limit was already broken, selling this holding would fix it, and the call
  leaves it broken: CAP_MISS. (A sector over its limit that no sale of this one holding can fix costs nothing.)

So a missed big drop costs 1, a full sale ahead of a strong rebound costs at most FALSE_ALARM_MAX (0.5): a deep
loss counts for more than a missed rebound, as the agent's prompt says.

The fall is measured from the alert price, not peak to trough as the scorecard's dd_hold_pct is: a sale at the
alert price can only avoid losses below that price, and peak-to-trough counts a stock that rose 30% and gave back
15% as a big drop, which made "always SELL" the best scorer on the dev set (0.78 vs 0.56 for always HOLD). These weights are a choice, not a finding;
the `baselines` command shows how always-HOLD, always-SELL and the momentum rule score under them, so they can be
set before any optimiser runs. GEPA averages the per-alert scores; set_scorecard gives the backtest's own risk
scorecard (retire/backtest.py) for the same calls, which is what a prompt should finally be judged on.
"""
from __future__ import annotations

from retire import backtest

BIG_DROP_PCT = backtest.BIG_DROP_PCT    # 15: the scorecard's "big drop"
NOISE_PCT = 5.0                         # drawdowns smaller than this are ordinary noise
FULL_COST_PCT = 10.0                    # a sale before a rise this large costs the full false-alarm penalty
FALSE_ALARM_MAX = 0.5
DIP_MAX = 0.3
NOISE_SALE = 0.15
CAP_MISS = 0.2


def score(row: dict) -> tuple[float, str]:
    """(score, feedback) for one backtest-shaped row (cases.row_for or backtest.evaluate at horizon 20)."""
    f = float(row.get("sell_fraction") or 0.0)
    dd, r = row["loss_below_alert_pct"], row["fwd_return_pct"]
    did = "held all of it" if f == 0 else ("sold all of it" if f >= 1 else f"sold {100 * f:.0f}% of it")
    facts = (f"The call was {row['decision']} ({did}). Over the next 20 trading days the stock went "
             f"{r:+.1f}% and was {dd:.1f}% below the alert price at its worst.")
    notes = []
    if dd >= BIG_DROP_PCT:
        s = f
        notes.append(f"This was a big drop (>= {BIG_DROP_PCT:.0f}% below the alert price), the loss the agent exists "
                     "to limit. " + ("The call avoided all of it." if s >= 0.999 else
                                     f"The call avoided {100 * s:.0f}% of it."))
    else:
        s = 1.0
        if f > 0 and r > 0:
            pen = FALSE_ALARM_MAX * f * min(1.0, r / FULL_COST_PCT)
            s -= pen
            notes.append(f"No big drop followed and the stock rose: a false alarm costing {pen:.2f} "
                         "(protection that turned out unnecessary is acceptable when the risk was real; "
                         "selling on noise is not).")
        if f > 0 and dd < NOISE_PCT:
            pen = NOISE_SALE * f
            s -= pen
            notes.append(f"The stock never fell {NOISE_PCT:.0f}% below the alert price, so the sale protected against "
                         f"nothing: a sale on noise, cost {pen:.2f}.")
        if f < 1 and dd > NOISE_PCT:
            pen = DIP_MAX * (1 - f) * min(1.0, (dd - NOISE_PCT) / (BIG_DROP_PCT - NOISE_PCT))
            s -= pen
            notes.append(f"The part kept fell {dd:.1f}% below the alert price, short of a big drop: cost {pen:.2f}.")
        if not notes:
            notes.append("No big drop followed and nothing was sold needlessly: right call for a risk manager.")
    if row.get("cap_breached") and row.get("cap_fixable", True) and not (row.get("cap_fixed") and f > 0):
        s -= CAP_MISS
        notes.append(f"A holding or sector limit was already broken ({row.get('weight_pct')}% of the portfolio, "
                     f"sector {row.get('sector_pct')}%) and the call left it broken: cost {CAP_MISS}.")
    s = max(0.0, min(1.0, s))
    return round(s, 4), f"Score {s:.2f}. {facts} " + " ".join(notes)


def mean_score(rows: list[dict]) -> float:
    return sum(score(r)[0] for r in rows) / len(rows) if rows else float("nan")


def set_scorecard(rows: list[dict], models: list[str] | None = None) -> list[dict]:
    """The backtest's risk scorecard (big-drop protection, false-alarm cost, drawdown, tail, concentration)."""
    return backtest.risk_scorecard(rows, rows[0]["horizon"] if rows else 20, models)
