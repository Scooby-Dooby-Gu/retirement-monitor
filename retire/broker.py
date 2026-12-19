"""Orders at the broker for approved plans: one gate, fixed guards, an audit row for every attempt.

Off by default (config `broker.enabled: false`). The agent never reaches this module: it has no order tool and
only writes plans. An order goes out only through `place_order` (the gate), which `retire plans approve` calls
after you have seen a preview and typed the total share count.

Two profiles. 'approved' (you confirmed it): integrity checks only (a sell no bigger than the position, a usable
bid/ask, LIMIT DAY, no second order for a plan step, the broker's preview); policy limits (spread, price move,
size, plan age, buying power) are shown as warnings for you to weigh. 'autonomous' (no human): not built; the
limits in config `broker.autonomous` are enforced by `autonomous_limits`, and it is refused while
`broker.autonomous.enabled` is false.

Modes (config `broker.mode`):
- fake: a FakeBroker built from portfolio.yaml and the last closes; nothing leaves this Mac.
- preview: the real broker previews each order; nothing is sent.
- live: the real broker receives the order.

The real broker (SchwabBroker) is a stub until a Schwab developer app is set up; it raises NotConfigured.

Every plan step names its account, so one approved plan gives one order per account (the accounts mirror each
other at different sizes; the sizing already gave each its own share count). Fills are written to the trades
table as kind 'real', next to the plan's paper rows.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, time, timedelta, timezone
from typing import Protocol

from . import db, trades
from .config import Settings
from .market import nyse_open

log = logging.getLogger(__name__)

DEFAULTS = {"enabled": False, "mode": "fake", "accounts": "all", "sell_limit": "bid", "order_type": "LIMIT",
            "duration": "DAY",
            # Orders you approve: policy limits are not enforced, only shown as warnings next to the order.
            "approved": {"warn_spread_pct": 0.5, "warn_price_move_pct": 3.0, "warn_order_dollars": 25000.0,
                         "warn_plan_age_minutes": 30},
            # Autonomous orders: NOT BUILT. No code path sends one; `autonomous_limits` is what it must pass.
            "autonomous": {"enabled": False, "max_fraction_per_order": 1.0, "max_dollars_per_day": 25000.0,
                           "sells_only": True, "max_spread_pct": 0.5, "max_price_move_pct": 3.0}}
PROFILES = ("approved", "autonomous")
MODES = ("fake", "preview", "live")
ACTIVE = ("sending", "working", "partial", "filled", "unknown")   # an order in one of these blocks another
SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (       -- orders sent to the broker (fake or real) for approved plans
    id          INTEGER PRIMARY KEY,
    created_at  TEXT NOT NULL,
    mode        TEXT NOT NULL,             -- fake | live
    plan_id     INTEGER NOT NULL REFERENCES plans(id),
    account     TEXT NOT NULL,
    ticker      TEXT NOT NULL,
    side        TEXT NOT NULL,             -- sell | buy
    shares      INTEGER NOT NULL,
    order_type  TEXT NOT NULL,
    duration    TEXT NOT NULL,
    limit_price REAL,
    status      TEXT NOT NULL,             -- sending | working | partial | filled | canceled | rejected | unknown
    broker_id   TEXT,
    filled      INTEGER NOT NULL DEFAULT 0,
    avg_price   REAL,
    trade_id    INTEGER REFERENCES trades(id),
    detail      TEXT,
    updated_at  TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS orders_one_per_step ON orders(plan_id, account, ticker)
    WHERE status IN ('sending', 'working', 'partial', 'filled', 'unknown');
CREATE TABLE IF NOT EXISTS order_audit (  -- every attempt through the gate, allowed or refused, with its checks
    id           INTEGER PRIMARY KEY,
    created_at   TEXT NOT NULL,
    mode         TEXT NOT NULL,
    plan_id      INTEGER,
    account      TEXT,
    ticker       TEXT,
    shares       REAL,
    limit_price  REAL,
    outcome      TEXT NOT NULL,            -- refused | checked | previewed | sent | error
    failed_check TEXT,
    checks       TEXT NOT NULL,            -- JSON list of {check, ok, detail}
    order_id     INTEGER
);
"""


def cfg(settings: Settings | None) -> dict:
    user = ((settings.raw if settings else {}) or {}).get("broker") or {}
    out = DEFAULTS | user
    for k in PROFILES:
        out[k] = DEFAULTS[k] | (user.get(k) or {})
    return out


def ensure_schema(conn) -> None:
    conn.executescript(SCHEMA)


class NotConfigured(RuntimeError):
    pass


class BrokerError(RuntimeError):
    pass


@dataclass
class Order:
    plan_id: int
    account: str
    ticker: str
    side: str
    shares: int
    order_type: str
    duration: str
    limit_price: float | None


class Broker(Protocol):
    def positions(self, account: str) -> dict[str, float]: ...
    def quote(self, ticker: str) -> dict: ...                # {bid, ask, last, mid}
    def preview_order(self, order: Order) -> dict: ...
    def place_order(self, order: Order) -> str: ...
    def order_status(self, broker_id: str) -> dict: ...      # {status, filled, avg_price}
    def cancel(self, broker_id: str) -> None: ...
    def cash(self, account: str) -> float | None: ...         # buying power, None if unknown


@dataclass
class FakeBroker:
    """In-memory broker for tests and mode 'fake'. Quotes are a last price with a spread of `spread_pct` around
    it (or explicit {bid, ask, last} dicts). Fills a limit sell at once when the bid is at or above the limit."""
    holdings: dict[str, dict[str, float]]
    quotes: dict[str, float | dict]
    spread_pct: float = 0.1
    fail_place: Exception | None = None
    cash_by_account: dict[str, float] = field(default_factory=dict)
    fill: bool = True
    sent: list[Order] = field(default_factory=list)
    _orders: dict[str, dict] = field(default_factory=dict)

    def positions(self, account):
        if account not in self.holdings:
            raise BrokerError(f"unknown account {account}")
        return dict(self.holdings[account])

    def quote(self, ticker):
        if ticker not in self.quotes:
            raise BrokerError(f"no quote for {ticker}")
        q = self.quotes[ticker]
        if isinstance(q, dict):
            bid, ask, last = q.get("bid"), q.get("ask"), q.get("last")
        else:
            last = float(q)
            half = last * self.spread_pct / 200
            bid, ask = round(last - half, 2), round(last + half, 2)
        mid = (bid + ask) / 2 if bid and ask else None
        return {"bid": bid, "ask": ask, "last": last, "mid": mid}

    def preview_order(self, order):
        est = order.shares * (order.limit_price or self.quote(order.ticker)["mid"])
        return {"accepted": True, "estimated_proceeds": round(est, 2), "warnings": []}

    def place_order(self, order):
        if self.fail_place:
            raise self.fail_place
        self.sent.append(order)
        oid = f"FAKE-{len(self.sent)}"
        q = self.quote(order.ticker)
        done = self.fill and (order.limit_price is None or q["bid"] >= order.limit_price)
        self._orders[oid] = {"status": "filled" if done else "working", "filled": order.shares if done else 0,
                             "avg_price": max(order.limit_price or 0, q["bid"]) if done else None}
        if done:
            self.holdings[order.account][order.ticker] -= order.shares
        return oid

    def order_status(self, broker_id):
        return dict(self._orders[broker_id])

    def cancel(self, broker_id):
        self._orders[broker_id]["status"] = "canceled"

    def cash(self, account):
        return self.cash_by_account.get(account)


class SchwabBroker:
    """Schwab Trader API (via the community schwab-py library: client.get_accounts, get_quote,
    preview_order, place_order, get_order, cancel_order). Not built yet: needs a Schwab developer app, whose key
    and secret the owner adds to .env, and a one-time browser sign-in for the token file."""

    def __init__(self, settings: Settings):
        raise NotConfigured("the Schwab adapter is not set up yet (needs a Schwab developer app); "
                            "use broker.mode: fake")


def fake_from_settings(settings: Settings, closes=None) -> FakeBroker:
    """Positions from portfolio.yaml and the last closes (from the price cache if none given)."""
    holdings: dict[str, dict[str, float]] = {}
    for p in settings.positions:
        holdings.setdefault(p.account, {})[p.ticker] = p.qty
    if closes is None:
        from . import market
        closes = market.fetch_closes(sorted({p.ticker for p in settings.positions}), period="1mo")
    quotes: dict = {t: float(closes[t].dropna().iloc[-1]) for t in closes.columns if closes[t].notna().any()}
    return FakeBroker(holdings, quotes, cash_by_account=dict(settings.cash))


def get_broker(settings: Settings, closes=None) -> Broker:
    mode = cfg(settings)["mode"]
    if mode == "fake":
        return fake_from_settings(settings, closes)
    if mode in ("preview", "live"):
        return SchwabBroker(settings)
    raise ValueError(f"broker.mode must be one of {', '.join(MODES)}")


# ------------------------------------------------------------------------------------------------ the gate

def _now() -> datetime:
    return datetime.now(timezone.utc)


def _market_open(now: datetime, tz) -> bool:
    local = now.astimezone(tz)
    return nyse_open(local.date()) and time(9, 30) <= local.time() < time(16, 0)


def limit_price(side: str, bid: float, ask: float, how: str = "bid") -> float:
    """Sell: max(bid, mid - k * spread), k = 0.5 for 'bid' (the bid itself) and 0 for 'mid'. A buy mirrors it."""
    mid, spread = (bid + ask) / 2, ask - bid
    k = {"bid": 0.5, "mid": 0.0}[how]
    if side == "sell":
        return round(max(bid, mid - k * spread), 2)
    return round(min(ask, mid + k * spread), 2)


def plan_steps(plan_row, account: str | None = None) -> list[dict]:
    steps = trades._steps(plan_row, strict=False)
    return [s for s in steps if account is None or s["account"] == account]


def _allowed_accounts(c: dict, settings: Settings) -> set[str]:
    known = {p.account for p in settings.positions} | set(settings.cash)
    a = c["accounts"]
    return known if a == "all" else set(a) & known


def _sent_today(conn, account: str, now: datetime, tz) -> float:
    day = now.astimezone(tz).date()
    total = 0.0
    for r in conn.execute("SELECT created_at, shares, limit_price FROM orders WHERE account = ? AND status IN "
                          "('sending','working','partial','filled','unknown')", (account,)):
        if datetime.fromisoformat(r["created_at"]).astimezone(tz).date() == day:
            total += r["shares"] * (r["limit_price"] or 0)
    return total


def _audit(conn, mode, order: Order | None, plan_id, account, outcome, checks, order_id=None) -> None:
    failed = next((c["check"] for c in checks if not c["ok"]), None)
    conn.execute("INSERT INTO order_audit(created_at, mode, plan_id, account, ticker, shares, limit_price, outcome,"
                 " failed_check, checks, order_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                 (db.now_iso(), mode, plan_id, account, order.ticker if order else None,
                  order.shares if order else None, order.limit_price if order else None, outcome, failed,
                  json.dumps(checks), order_id))


def autonomous_limits(c: dict, *, side: str, shares: int, held: float, dollars: float, used_today: float,
                      spread_pct: float, move_pct: float | None) -> list[dict]:
    """Policy limits for AUTONOMOUS orders (no human confirmation). NOT WIRED: nothing sends autonomous orders
    yet; when that path is built it must refuse any order for which this returns a failed check. Returns the
    checks in order, each {check, ok, detail}."""
    a = c["autonomous"]
    cap = math.floor(held * float(a["max_fraction_per_order"]))
    return [
        {"check": "sells_only", "ok": side == "sell" or not a["sells_only"], "detail": f"{side} orders are not allowed"},
        {"check": "spread", "ok": spread_pct <= float(a["max_spread_pct"]),
         "detail": f"{spread_pct:.2f}% spread (limit {a['max_spread_pct']}%)"},
        {"check": "per_order_cap", "ok": side != "sell" or shares <= cap,
         "detail": f"{shares} shares is over {float(a['max_fraction_per_order']):.0%} of the {held:g} held ({cap})"},
        {"check": "per_day_cap", "ok": used_today + dollars <= float(a["max_dollars_per_day"]),
         "detail": f"${dollars:,.0f} plus ${used_today:,.0f} already today is over the "
                   f"${float(a['max_dollars_per_day']):,.0f} daily cap"},
        {"check": "price_move", "ok": move_pct is not None and move_pct <= float(a["max_price_move_pct"]),
         "detail": "no price from when the plan was proposed" if move_pct is None else
                   f"{move_pct:.1f}% from the plan's price (limit {a['max_price_move_pct']}%)"},
    ]


def place_order(conn, settings: Settings, broker: Broker, plan_id: int, account: str, *, confirmed: bool,
                send: bool = True, now: datetime | None = None, closes=None, profile: str = "approved",
                shares: dict[str, int] | None = None) -> list[dict]:
    """The only way an order reaches a broker. For each step of the plan in `account`, run the checks in a fixed
    order and stop at the first that fails.

    Integrity checks always apply: enabled, owner confirmation, the plan exists and is approved, the account is
    allowed, a usable bid/ask, LIMIT DAY, whole shares, no existing order for this plan step, a sell no larger
    than the live position, the broker's preview accepted.
    Policy limits depend on the profile. 'approved' (you typed the confirmation): none enforced; each is shown
    as a warning beside the order. 'autonomous': `autonomous_limits` enforced, and refused outright while
    broker.autonomous.enabled is false (it is; no code path uses this profile yet).
    `shares` ({ticker: n}) sends n shares instead of the plan's count: n may be smaller, never larger; a ticker
    missing from it, or 0, is skipped (no result). None sends every step at the plan's count.
    With send=False (and in mode 'preview') it stops after the broker's preview. Returns one result per step:
    {ticker, outcome, failed_check, checks, warnings, order, preview, order_id}."""
    ensure_schema(conn)
    c = cfg(settings)
    now = now or _now()
    mode = c["mode"]
    checks: list[dict] = []

    def ok(name, passed, detail=""):
        checks.append({"check": name, "ok": bool(passed), "detail": detail})
        return bool(passed)

    def refuse(order=None):
        _audit(conn, mode, order, plan_id, account, "refused", checks)
        failed = checks[-1]
        log.warning("order refused: plan %s %s: %s (%s)", plan_id, account, failed["check"], failed["detail"])
        return {"ticker": order.ticker if order else None, "outcome": "refused", "failed_check": failed["check"],
                "detail": failed["detail"], "checks": list(checks), "warnings": [],
                "order": asdict(order) if order else None}

    # Plan-level integrity checks
    if not ok("enabled", c["enabled"], "broker.enabled is false in config.yaml"):
        return [refuse()]
    if not ok("mode", mode in MODES, f"unknown mode {mode!r}"):
        return [refuse()]
    if not ok("profile", profile in PROFILES, f"unknown profile {profile!r}"):
        return [refuse()]
    if profile == "autonomous" and not ok("autonomous_enabled", c["autonomous"]["enabled"],
                                          "autonomous orders are not enabled"):
        return [refuse()]
    if profile == "approved" and not ok("owner_confirmed", confirmed, "the owner has not confirmed the preview"):
        return [refuse()]
    plan = db.get_plan(conn, plan_id)
    if not ok("plan_exists", plan is not None, f"no plan #{plan_id}"):
        return [refuse()]
    if not ok("plan_approved", plan["status"] == "approved", f"plan #{plan_id} is {plan['status']}"):
        return [refuse()]
    if not ok("account_allowed", account in _allowed_accounts(c, settings), f"account {account} is not allowed"):
        return [refuse()]
    steps = plan_steps(plan, account)
    if not ok("plan_has_steps", bool(steps), f"plan #{plan_id} has no sell/buy step with shares for {account}"):
        return [refuse()]
    base = list(checks)
    w = c["approved"]
    created = datetime.fromisoformat(plan["created_at"])
    created = created if created.tzinfo else created.replace(tzinfo=timezone.utc)
    age_min = (now - created).total_seconds() / 60
    market_open = _market_open(now, settings.tz)

    results = []
    for s in steps:
        checks[:] = list(base)
        warnings: list[str] = []
        qty = int(s["shares"])
        if shares is not None:
            want = int(shares.get(s["ticker"]) or 0)
            if want == 0:
                continue
            if not ok("shares_within_plan", 0 < want <= qty,
                      f"{want} shares asked but the plan has {qty} for {s['ticker']} in {account}"):
                results.append(refuse(Order(plan_id, account, s["ticker"], s["action"], want,
                                            str(c["order_type"]).upper(), str(c["duration"]).upper(), None)))
                continue
            qty = want
        try:
            quote = broker.quote(s["ticker"])
            held = broker.positions(account).get(s["ticker"], 0.0)
        except Exception as exc:  # noqa: BLE001
            ok("broker_reachable", False, f"{type(exc).__name__}: {exc}")
            results.append(refuse())
            continue
        side = s["action"]
        bid, ask, mid = quote.get("bid"), quote.get("ask"), quote.get("mid")
        if not ok("bid_ask_present", bool(bid) and bool(ask) and bid > 0 and ask >= bid,
                  f"no usable bid/ask for {s['ticker']} (bid {bid}, ask {ask}): pre-market, a halt, or no quote"):
            results.append(refuse(Order(plan_id, account, s["ticker"], side, qty,
                                        str(c["order_type"]).upper(), str(c["duration"]).upper(), None)))
            continue
        spread_pct = (ask - bid) / mid * 100
        limit = limit_price(side, bid, ask, c["sell_limit"])
        order = Order(plan_id, account, s["ticker"], side, qty, str(c["order_type"]).upper(),
                      str(c["duration"]).upper(), limit if str(c["order_type"]).upper() == "LIMIT" else None)
        if not ok("limit_day_order", order.order_type == "LIMIT" and order.duration == "DAY"
                  and order.limit_price and order.limit_price > 0,
                  f"only LIMIT DAY orders are allowed, got {order.order_type} {order.duration}"):
            results.append(refuse(order))
            continue
        if not ok("whole_shares", s["shares"] > 0 and float(s["shares"]).is_integer(),
                  f"{s['shares']} is not a positive whole number of shares"):
            results.append(refuse(order))
            continue
        dup = conn.execute("SELECT id, status FROM orders WHERE plan_id = ? AND account = ? AND ticker = ? AND "
                           "status IN ('sending','working','partial','filled','unknown')",
                           (plan_id, account, order.ticker)).fetchone()
        if not ok("no_existing_order", dup is None,
                  f"order #{dup['id']} is already {dup['status']} for this plan step" if dup else ""):
            results.append(refuse(order))
            continue
        if not ok("position_covers", side != "sell" or order.shares <= held,
                  f"selling {order.shares} but the account holds {held:g}"):
            results.append(refuse(order))
            continue
        dollars = order.shares * order.limit_price
        ref = trades.proposal_price(plan, s["ticker"], closes, trades.plan_date(plan, settings.tz))
        move = abs(mid / ref - 1) * 100 if ref else None
        if profile == "autonomous":
            if mode == "live" and not ok("market_open", market_open, "the market is closed"):
                results.append(refuse(order))
                continue
            lim = autonomous_limits(c, side=side, shares=order.shares, held=held, dollars=dollars,
                                    used_today=_sent_today(conn, account, now, settings.tz), spread_pct=spread_pct,
                                    move_pct=move)
            bad = next((x for x in lim if not x["ok"]), None)
            checks.extend(x for x in lim if x["ok"])
            if bad:
                checks.append(bad)
                results.append(refuse(order))
                continue
        else:
            if spread_pct > float(w["warn_spread_pct"]):
                warnings.append(f"wide spread: bid {bid:.2f} / ask {ask:.2f} is {spread_pct:.2f}%")
            if move is None:
                warnings.append("no price from when the plan was proposed")
            elif move > float(w["warn_price_move_pct"]):
                warnings.append(f"price moved {move:.1f}% since the plan ({ref:.2f} -> mid {mid:.2f})")
            if dollars > float(w["warn_order_dollars"]):
                warnings.append(f"large order: ${dollars:,.0f}")
            if age_min > float(w["warn_plan_age_minutes"]):
                warnings.append(f"plan is {_age(age_min)} old")
            if not market_open and mode == "live":
                warnings.append("market closed: a DAY order waits for the next session")
            if side == "buy":
                try:
                    cash = broker.cash(account)
                except Exception:  # noqa: BLE001
                    cash = None
                if cash is None:
                    warnings.append("buy: buying power unknown")
                elif dollars > cash:
                    warnings.append(f"buy: ${dollars:,.0f} is more than the ${cash:,.0f} buying power")
        try:
            preview = broker.preview_order(order)
        except Exception as exc:  # noqa: BLE001
            ok("broker_preview", False, f"{type(exc).__name__}: {exc}")
            results.append(refuse(order))
            continue
        if not ok("broker_preview", preview.get("accepted", False), "; ".join(preview.get("warnings") or [])
                  or "the broker did not accept the preview"):
            results.append(refuse(order))
            continue
        warnings += [f"broker: {x}" for x in preview.get("warnings") or []]
        if warnings:
            checks.append({"check": "warnings_shown", "ok": True, "detail": "; ".join(warnings)})
        res = {"ticker": order.ticker, "order": asdict(order), "preview": preview, "checks": list(checks),
               "warnings": warnings, "failed_check": None}
        if not send or mode == "preview":
            _audit(conn, mode, order, plan_id, account, "previewed" if mode == "preview" else "checked", checks)
            results.append(res | {"outcome": "previewed" if mode == "preview" else "checked"})
            continue
        results.append(res | _send(conn, mode, broker, order, plan, checks, settings, now))
    return results


def _age(minutes: float) -> str:
    if minutes < 120:
        return f"{minutes:.0f} minutes"
    if minutes < 48 * 60:
        return f"{minutes / 60:.0f} hours"
    return f"{minutes / 1440:.0f} days"


def _send(conn, mode, broker: Broker, order: Order, plan, checks, settings, now: datetime) -> dict:
    """Record the order as 'sending' before the call (so a crash or retry can't send it twice), then send."""
    cur = conn.execute(
        "INSERT INTO orders(created_at, mode, plan_id, account, ticker, side, shares, order_type, duration,"
        " limit_price, status, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?, 'sending', ?)",
        (now.isoformat(timespec="seconds"), mode, order.plan_id, order.account, order.ticker, order.side, order.shares, order.order_type,
         order.duration, order.limit_price, db.now_iso()))
    oid = cur.lastrowid
    conn.commit()
    try:
        broker_id = broker.place_order(order)
    except Exception as exc:  # noqa: BLE001
        # We can't tell whether the broker received it: block a resend until someone checks at the broker.
        detail = f"{type(exc).__name__}: {exc}; check the broker before trying again"
        conn.execute("UPDATE orders SET status = 'unknown', detail = ?, updated_at = ? WHERE id = ?",
                     (detail, db.now_iso(), oid))
        _audit(conn, mode, order, order.plan_id, order.account, "error", checks, oid)
        log.error("order #%s: %s", oid, detail)
        return {"outcome": "error", "order_id": oid, "detail": detail}
    conn.execute("UPDATE orders SET status = 'working', broker_id = ?, updated_at = ? WHERE id = ?",
                 (broker_id, db.now_iso(), oid))
    _audit(conn, mode, order, order.plan_id, order.account, "sent", checks, oid)
    status = sync_one(conn, broker, oid, settings)
    return {"outcome": "sent", "order_id": oid, "broker_id": broker_id, "status": status}


def sync_one(conn, broker: Broker, order_id: int, settings: Settings) -> str:
    """Update one order from the broker; a new fill is written to trades (kind 'real')."""
    o = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
    if not o["broker_id"] or o["status"] not in ("working", "partial"):
        return o["status"]
    st = broker.order_status(o["broker_id"])
    status, filled = st["status"], int(st.get("filled") or 0)
    trade_id = o["trade_id"]
    if status == "filled" and not trade_id and filled:
        day = datetime.now(settings.tz).strftime("%Y-%m-%d")
        trade_id = trades.add(conn, date=day, account=o["account"], ticker=o["ticker"], action=o["side"],
                              shares=filled, price=float(st["avg_price"]), plan_id=o["plan_id"],
                              note=f"broker order #{o['id']} ({o['mode']})", kind="real")
    conn.execute("UPDATE orders SET status = ?, filled = ?, avg_price = ?, trade_id = ?, updated_at = ? WHERE id = ?",
                 (status, filled, st.get("avg_price"), trade_id, db.now_iso(), order_id))
    return status


def sync(conn, broker: Broker, settings: Settings) -> list[tuple[int, str]]:
    ensure_schema(conn)
    rows = conn.execute("SELECT id FROM orders WHERE status IN ('working','partial')").fetchall()
    return [(r["id"], sync_one(conn, broker, r["id"], settings)) for r in rows]


def accounts_in_plan(plan_row) -> list[str]:
    return sorted({s["account"] for s in plan_steps(plan_row)})
