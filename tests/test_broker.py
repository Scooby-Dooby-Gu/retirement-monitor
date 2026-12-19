"""The order gate (retire/broker.py) against a FakeBroker: every guard refuses what it should, nothing else sends."""
import inspect
import json
from datetime import datetime, timedelta, timezone

import pytest

from retire import agent, broker, db
from retire.config import Position, Settings

NOW = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)      # Monday 10:00 Eastern, market open


def settings(**over):
    raw = {"schedule": {"timezone": "America/New_York"},
           "broker": {"enabled": True, "mode": "fake"} | over}
    pos = [Position("acct_a", "A", "XYZ", 100, 50), Position("acct_b", "B", "XYZ", 40, 50)]
    return Settings(raw=raw, positions=pos, cash={"acct_a": 0, "acct_b": 0})


def fake(quote=100.0, **kw):
    return broker.FakeBroker({"acct_a": {"XYZ": 100}, "acct_b": {"XYZ": 40}}, {"XYZ": quote}, **kw)


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    with db.connect() as c:
        yield c


def plan(conn, steps=None, price=100.0, status="approved", approved_at=NOW - timedelta(minutes=5)):
    steps = steps or [{"ticker": "XYZ", "action": "TRIM", "shares": 30, "account": "a"},
                      {"ticker": "XYZ", "action": "TRIM", "shares": 12, "account": "b"}]
    body = {"accounts": {"a": "acct_a", "b": "acct_b"}, "sizing": {"XYZ": {"price": price}},
            "plan": {"steps": steps, "summary": "trim"}}
    pid = db.save_plan(conn, "alert", None, "XYZ", "TRIM", 0.6, body, [])
    conn.execute("UPDATE plans SET status = ?, decided_at = ? WHERE id = ?", (status, approved_at.isoformat(), pid))
    return pid


def go(conn, s, brk, pid, acct="acct_a", **kw):
    kw.setdefault("confirmed", True)
    return broker.place_order(conn, s, brk, pid, acct, now=NOW, **kw)


def refused(res, check):
    assert res[0]["outcome"] == "refused" and res[0]["failed_check"] == check, res[0]


def test_both_accounts_send_their_own_share_counts_and_record_fills(conn):
    s, brk = settings(), fake()
    pid = plan(conn)
    a, b = go(conn, s, brk, pid, "acct_a"), go(conn, s, brk, pid, "acct_b")
    assert a[0]["outcome"] == b[0]["outcome"] == "sent" and a[0]["status"] == "filled"
    assert [(o.account, o.shares, o.order_type, o.duration, o.side) for o in brk.sent] == \
        [("acct_a", 30, "LIMIT", "DAY", "sell"), ("acct_b", 12, "LIMIT", "DAY", "sell")]
    real = conn.execute("SELECT account, shares, kind FROM trades WHERE plan_id = ? ORDER BY id", (pid,)).fetchall()
    assert [tuple(r) for r in real] == [("acct_a", 30, "real"), ("acct_b", 12, "real")]
    audit = conn.execute("SELECT outcome FROM order_audit").fetchall()
    assert [r[0] for r in audit] == ["sent", "sent"]


def test_limit_is_bid_or_mid():
    assert broker.limit_price("sell", 99.9, 100.1) == 99.9
    assert broker.limit_price("sell", 99.9, 100.1, "mid") == 100.0
    assert broker.limit_price("buy", 99.9, 100.1) == 100.1


def test_limit_from_bid_and_mid_in_the_order(conn):
    brk = fake(quote={"bid": 99.9, "ask": 100.1, "last": 100.0})
    pid = plan(conn)
    r = go(conn, settings(), brk, pid, send=False)
    assert r[0]["outcome"] == "checked" and r[0]["order"]["limit_price"] == 99.9 and not brk.sent
    r = go(conn, settings(sell_limit="mid"), brk, pid, "acct_b", send=False)
    assert r[0]["order"]["limit_price"] == 100.0


def test_kill_switch(conn):
    refused(go(conn, settings(enabled=False), fake(), plan(conn)), "enabled")


def test_not_confirmed(conn):
    refused(go(conn, settings(), fake(), plan(conn), confirmed=False), "owner_confirmed")


def test_unapproved_plan(conn):
    refused(go(conn, settings(), fake(), plan(conn, status="pending")), "plan_approved")


# --- orders you approve: policy limits only warn --------------------------------------------------------------

def test_approved_passes_wide_spread_big_move_large_order_and_old_plan_with_warnings(conn):
    brk = broker.FakeBroker({"acct_a": {"XYZ": 1000}}, {"XYZ": {"bid": 104.0, "ask": 106.0, "last": 105.0}})
    pid = plan(conn, steps=[{"ticker": "XYZ", "action": "SELL", "shares": 1000, "account": "a"}], price=100.0)
    conn.execute("UPDATE plans SET created_at = ? WHERE id = ?", ((NOW - timedelta(days=2)).isoformat(), pid))
    r = go(conn, settings(), brk, pid)[0]
    assert r["outcome"] == "sent" and r["status"] == "filled" and brk.sent[0].shares == 1000   # a full exit
    text = " | ".join(r["warnings"])
    assert "wide spread" in text and "price moved 5.0%" in text and "large order: $104,000" in text
    assert "plan is 2 days old" in text
    audit = json.loads(conn.execute("SELECT checks FROM order_audit").fetchone()[0])
    assert audit[-1]["check"] == "warnings_shown"


def test_approved_has_no_daily_cap_or_approval_ttl(conn):
    brk = broker.FakeBroker({"acct_a": {"XYZ": 1000}}, {"XYZ": 100.0})
    for n in (300, 300):
        pid = plan(conn, steps=[{"ticker": "XYZ", "action": "SELL", "shares": n, "account": "a"}],
                   approved_at=NOW - timedelta(hours=3))
        assert go(conn, settings(), brk, pid)[0]["outcome"] == "sent"
    assert sum(o.shares for o in brk.sent) == 600                          # about $60,000 in one day


def test_approved_buy_allowed_with_buying_power_warning(conn):
    brk = fake()
    brk.cash_by_account = {"acct_a": 1000.0}
    pid = plan(conn, steps=[{"ticker": "XYZ", "action": "BUY", "shares": 20, "account": "a"}])
    r = go(conn, settings(), brk, pid)[0]
    assert r["outcome"] == "sent" and brk.sent[0].side == "buy"
    assert any("more than the $1,000 buying power" in x for x in r["warnings"])


def test_oversell(conn):
    pid = plan(conn, steps=[{"ticker": "XYZ", "action": "SELL", "shares": 101, "account": "a"}])
    refused(go(conn, settings(), fake(), pid), "position_covers")


def test_market_or_gtc_order_refused(conn):
    refused(go(conn, settings(order_type="MARKET"), fake(), plan(conn)), "limit_day_order")
    refused(go(conn, settings(duration="GTC"), fake(), plan(conn)), "limit_day_order")


def test_missing_bid_refused(conn):
    refused(go(conn, settings(), fake(quote={"bid": 0, "ask": 100.1, "last": 100.0}), plan(conn)), "bid_ask_present")
    refused(go(conn, settings(), fake(quote={"bid": None, "ask": None, "last": 100.0}), plan(conn)), "bid_ask_present")


def test_double_submit(conn):
    s, brk = settings(), fake()
    pid = plan(conn)
    assert go(conn, s, brk, pid)[0]["outcome"] == "sent"
    refused(go(conn, s, brk, pid), "no_existing_order")
    assert len(brk.sent) == 1


def test_broker_error_mid_order_blocks_a_resend(conn):
    s = settings()
    pid = plan(conn)
    r = go(conn, s, fake(fail_place=TimeoutError("no reply")), pid)
    assert r[0]["outcome"] == "error" and "check the broker" in r[0]["detail"]
    assert conn.execute("SELECT status FROM orders").fetchone()[0] == "unknown"
    refused(go(conn, s, fake(), pid), "no_existing_order")               # can't tell if it went: never resend


def test_one_account_passes_the_other_fails(conn):
    s = settings()
    brk = broker.FakeBroker({"acct_a": {"XYZ": 100}, "acct_b": {"XYZ": 10}}, {"XYZ": 100.0})
    pid = plan(conn)                                                       # b wants 12 but holds 10
    assert go(conn, s, brk, pid, "acct_a")[0]["outcome"] == "sent"
    refused(go(conn, s, brk, pid, "acct_b"), "position_covers")
    assert [o.account for o in brk.sent] == ["acct_a"]


def test_account_not_allowed(conn):
    refused(go(conn, settings(accounts=["acct_b"]), fake(), plan(conn)), "account_allowed")


def test_every_attempt_is_audited_with_its_checks(conn):
    go(conn, settings(), fake(), plan(conn, steps=[{"ticker": "XYZ", "action": "SELL", "shares": 500, "account": "a"}]))
    a = conn.execute("SELECT outcome, failed_check, checks FROM order_audit").fetchone()
    checks = json.loads(a["checks"])
    assert a["outcome"] == "refused" and a["failed_check"] == "position_covers"
    assert [c["check"] for c in checks if c["ok"]][:3] == ["enabled", "mode", "profile"]


# --- autonomous orders: not wired; the limits are enforced -----------------------------------------------------

def auto(conn, s, brk, pid, acct="acct_a", now=NOW):
    return broker.place_order(conn, s, brk, pid, acct, confirmed=False, now=now, profile="autonomous")


def auto_on(**lim):
    return settings(autonomous={"enabled": True} | lim)


def test_autonomous_is_off_by_default(conn):
    refused(auto(conn, settings(), fake(), plan(conn)), "autonomous_enabled")
    assert broker.cfg(settings())["autonomous"]["enabled"] is False


def test_autonomous_limits_refuse_as_before(conn):
    refused(auto(conn, auto_on(), fake(quote=105.0), plan(conn, price=100.0)), "price_move")
    refused(auto(conn, auto_on(), fake(quote={"bid": 99.0, "ask": 101.0, "last": 100.0}), plan(conn)), "spread")
    refused(auto(conn, auto_on(), fake(), plan(conn, steps=[{"ticker": "XYZ", "action": "BUY", "shares": 5,
                                                              "account": "a"}])), "sells_only")
    refused(auto(conn, auto_on(max_fraction_per_order=0.5), fake(),
                 plan(conn, steps=[{"ticker": "XYZ", "action": "SELL", "shares": 60, "account": "a"}])), "per_order_cap")
    closed = datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc)            # Saturday
    refused(auto(conn, settings(mode="live", autonomous={"enabled": True}), fake(), plan(conn), now=closed),
            "market_open")


def test_autonomous_daily_cap_is_25000_per_account(conn):
    s = auto_on()
    assert broker.cfg(s)["autonomous"]["max_dollars_per_day"] == 25000
    brk = broker.FakeBroker({"acct_a": {"XYZ": 1000}}, {"XYZ": 100.0})
    one = plan(conn, steps=[{"ticker": "XYZ", "action": "SELL", "shares": 240, "account": "a"}])
    assert auto(conn, s, brk, one)[0]["outcome"] == "sent"
    two = plan(conn, steps=[{"ticker": "XYZ", "action": "SELL", "shares": 20, "account": "a"}])
    refused(auto(conn, s, brk, two), "per_day_cap")                         # $23,976 + $1,998 > $25,000


def test_autonomous_limits_function():
    c = broker.cfg(settings())
    ok = broker.autonomous_limits(c, side="sell", shares=100, held=100, dollars=10000, used_today=0,
                                  spread_pct=0.2, move_pct=1.0)
    assert all(x["ok"] for x in ok)                                         # a full exit is within the limits
    bad = {x["check"] for x in broker.autonomous_limits(c, side="buy", shares=5, held=0, dollars=30000,
                                                        used_today=0, spread_pct=0.9, move_pct=4.0) if not x["ok"]}
    assert bad == {"sells_only", "spread", "per_day_cap", "price_move"}


def test_schwab_is_a_stub():
    with pytest.raises(broker.NotConfigured):
        broker.get_broker(settings(mode="live"))


def test_no_agent_tool_can_reach_the_broker():
    names = {t["name"] for t in agent.TOOLS}
    assert not {n for n in names if any(w in n for w in ("order", "broker", "trade", "execute"))}
    src = inspect.getsource(agent)
    assert "broker" not in src and "place_order" not in src
    assert not any("broker" in n or "order" in n for n in dir(agent.Toolbox))


def test_approve_command_asks_shares_per_account(conn, monkeypatch, capsys):
    from retire import cli
    s = settings()
    brk = fake()
    monkeypatch.setattr(broker, "get_broker", lambda st, closes=None: brk)
    monkeypatch.setattr(broker, "_now", lambda: NOW)
    pid = plan(conn)
    prompts = []
    answers = iter(["99"])                                                   # more than the plan's
    cli._approve_orders(s, conn, pid, ask=lambda p: prompts.append(p) or next(answers))
    assert not brk.sent and "Not confirmed" in capsys.readouterr().out
    answers = iter(["", ""])                                                 # skip both
    cli._approve_orders(s, conn, pid, ask=lambda p: next(answers))
    assert not brk.sent and "Not confirmed" in capsys.readouterr().out
    answers = iter(["20", "0"])                                              # fewer in one, skip the other
    cli._approve_orders(s, conn, pid, ask=lambda p: next(answers))
    out = capsys.readouterr().out
    assert [o.shares for o in brk.sent] == [20] and "SKIPPED" in out and "up to" in prompts[0]
    answers = iter(["12"])                                                   # later: the skipped one only
    cli._approve_orders(s, conn, pid, ask=lambda p: next(answers))
    assert [o.shares for o in brk.sent] == [20, 12]


def test_only_the_approve_command_calls_the_gate():
    """No scheduled job, email or agent path can send an order: place_order is called only from cli.py's
    interactive approve flow, after the typed confirmation."""
    from pathlib import Path
    root = Path(broker.__file__).parent
    callers = sorted(p.name for p in root.glob("*.py") if p.name != "broker.py" and "place_order(" in p.read_text())
    assert callers == ["approvals.py", "cli.py"]
    assert "autonomous" not in (root / "cli.py").read_text()               # no autonomous path is wired
    from retire import cli
    src = inspect.getsource(cli._approve_orders)
    assert src.index("ask(") < src.index("confirmed=True, shares=")   # the send comes after the typed counts
