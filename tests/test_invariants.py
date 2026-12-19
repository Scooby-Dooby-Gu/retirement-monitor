"""Property-based invariants (Hypothesis): rules that must hold for ANY input, not just the hand-picked ones.

Covers sizing (retire/sizing.py), the order gate (retire/broker.py), email approvals (retire/approvals.py), the
market regime (retire/regime.py) and portfolio math (retire/portfolio.py). Tests only; no app code is changed.

The gate is tested two ways: one-shot (random plans, quotes and positions straight into place_order) and stateful
(a RuleBasedStateMachine that plays random APPROVE / SEND / STOP / duplicate / clock / position-change sequences
through approvals.check against a FakeBroker and checks the safety rules after every step).
"""
from __future__ import annotations

import base64
import itertools
import json
import math
import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, event, given, note, settings as hsettings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from retire import approvals, broker, db, notify, portfolio, regime, sizing
from retire.config import Position, Settings

FAST = hsettings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow,
                                                                       HealthCheck.function_scoped_fixture])
SLOW = hsettings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow,
                                                                      HealthCheck.function_scoped_fixture])
RULE_METHODS = ("cap_to_limit", "sector_cap", "risk_budget", "inverse_volatility", "inverse_volatility_fast",
                "inverse_volatility_downside", "var_limit", "vol_spike", "tolerance_band")
TICKERS = ["AAA", "BBB", "CCC", "DDD"]
SECTORS = ["XLK", "XLY"]


# ================================================================================================ helpers

def make_settings(holdings: dict[str, dict[str, float]], cash: dict[str, float], extra: dict | None = None,
                  sectors: dict[str, str] | None = None) -> Settings:
    """holdings: {account: {ticker: qty}}."""
    owners = {a: f"Owner{chr(65 + i)}" for i, a in enumerate(sorted(set(holdings) | set(cash)))}
    pos = [Position(a, owners[a], t, q, q * 50.0) for a, h in holdings.items() for t, q in h.items()]
    raw = {"schedule": {"timezone": "America/New_York"},
           "securities": {t: {"benchmark": s} for t, s in (sectors or {}).items()}} | (extra or {})
    return Settings(raw=raw, positions=pos, cash={a: cash.get(a, 0.0) for a in owners})


def closes_from_returns(rets: dict[str, list[float]], start=100.0) -> pd.DataFrame:
    n = len(next(iter(rets.values())))
    idx = pd.bdate_range("2025-01-02", periods=n + 1)
    return pd.DataFrame({t: start * np.cumprod([1.0] + [1 + r for r in rs]) for t, rs in rets.items()}, index=idx)


returns_list = st.lists(st.floats(-0.08, 0.08, allow_nan=False), min_size=60, max_size=60)


@st.composite
def books(draw, n_tickers=(1, 4), min_qty=0):
    """A random two-account book with 60 days of prices for each holding."""
    k = draw(st.integers(*n_tickers))
    ticks = TICKERS[:k]
    accts = draw(st.sampled_from([["acct_a"], ["acct_a", "acct_b"]]))
    holdings = {a: {t: draw(st.integers(min_qty, 400)) for t in ticks} for a in accts}
    assume(all(sum(h[t] for h in holdings.values()) > 0 for t in ticks))   # combined_holdings keeps qty 0 rows
    cash = {a: draw(st.floats(0, 50_000, allow_nan=False)) for a in accts}
    sectors = {t: draw(st.sampled_from(SECTORS)) for t in ticks}
    rets = {t: draw(returns_list) for t in ticks}
    return holdings, cash, sectors, closes_from_returns(rets)


# ================================================================================================ sizing

@FAST
@given(books(), st.data())
def test_sizing_shares_are_whole_within_holding_and_split_exactly(b, data):
    holdings, cash, sectors, closes = b
    target = data.draw(st.sampled_from(sorted(closes.columns)))
    extra = {"sizing": {"target_weights": {target: data.draw(st.floats(1, 60))}}}
    s = make_settings(holdings, cash, extra, sectors)
    out = sizing.candidates(s, closes, target)
    held = sum(h.get(target, 0) for h in holdings.values())
    for name, m in out["methods"].items():
        n = m["shares_to_sell"]
        if n is None:
            assert m["feasible"] is False and m["by_account"] == {}, (name, m)
            continue
        assert isinstance(n, int) and 0 <= n <= held, (name, n, held)
        assert sum(m["by_account"].values()) == n, (name, m)
        for acct, k in m["by_account"].items():
            assert 0 < k <= holdings[acct][target], (name, acct, k)


def _rule_methods_after_bad_price(b, data, bad):
    holdings, cash, sectors, closes = b
    target = data.draw(st.sampled_from(sorted(closes.columns)))
    s = make_settings(holdings, cash, None, sectors)
    out = sizing.candidates(s, closes, target, prices={target: bad})
    return out["shares_held"], {n: out["methods"][n] for n in RULE_METHODS if n in out["methods"]}


@FAST
@given(books(n_tickers=(2, 4), min_qty=1), st.data())
def test_sizing_zero_price_never_means_a_full_exit(b, data):
    """A 0 price (the holding is worth nothing) in a book with other holdings: no rule-based method sells it all.
    (A book whose only holding is priced 0 is degenerate: it divides by zero; not tested.)"""
    held, methods = _rule_methods_after_bad_price(b, data, 0.0)
    for name, m in methods.items():
        assert m["shares_to_sell"] is None or m["shares_to_sell"] < held, (name, m)


def test_vol_spike_uses_one_price_source():
    """Regression (found by Hypothesis, 2026-12-19): three flat holdings, CCC jumps 6.25% on the last day, and the
    override prices CCC at 0 (worth nothing). Recent vol and VaR used to come from the raw price history while the
    weights used the override, so vol_spike sold all of CCC to 'fix' a risk the book doesn't have."""
    rets = {t: [0.0] * 60 for t in ("AAA", "BBB", "CCC")}
    rets["CCC"][-1] = 0.0625
    s = make_settings({"acct_a": {"AAA": 1, "BBB": 1, "CCC": 1}}, {"acct_a": 0.0}, None,
                      {"AAA": "XLK", "BBB": "XLK", "CCC": "XLK"})
    m = sizing.candidates(s, closes_from_returns(rets), "CCC", prices={"CCC": 0.0})["methods"]["vol_spike"]
    assert m["shares_to_sell"] is None or m["shares_to_sell"] < 1, m


@FAST
@given(books(), st.data(), st.sampled_from([float("nan"), float("inf")]))
def test_sizing_nan_price_gives_no_trade(b, data, bad):
    """A NaN or infinite price: every rule-based method is infeasible (no trade), never 'sell it all', no crash."""
    _, methods = _rule_methods_after_bad_price(b, data, bad)
    for name, m in methods.items():
        assert m["shares_to_sell"] is None and m["feasible"] is False, (name, m)


@FAST
@given(books(n_tickers=(2, 4), min_qty=1), st.data(), st.floats(1.05, 4.0))
def test_sizing_more_volatility_never_means_a_smaller_inverse_vol_trim(b, data, k):
    """Scale one holding's daily returns by k > 1 (its volatility goes up k times, the same last price): its
    inverse-volatility trims never shrink."""
    holdings, cash, sectors, closes = b
    target = data.draw(st.sampled_from(sorted(closes.columns)))
    s = make_settings(holdings, cash, None, sectors)
    last = {t: float(closes[t].iloc[-1]) for t in closes.columns}
    rets = closes.pct_change().iloc[1:]
    hot = rets.copy()
    hot[target] = hot[target] * k
    assume((hot[target] > -0.95).all())
    calm_c = closes_from_returns({t: list(rets[t]) for t in rets.columns})
    hot_c = closes_from_returns({t: list(hot[t]) for t in hot.columns})
    calm = sizing.candidates(s, calm_c, target, prices=last)["methods"]
    hotm = sizing.candidates(s, hot_c, target, prices=last)["methods"]
    for name in ("inverse_volatility", "inverse_volatility_fast", "inverse_volatility_downside"):
        a, z = calm[name]["shares_to_sell"], hotm[name]["shares_to_sell"]
        if a is None or z is None:
            continue
        assert z >= a, (name, "calm", a, "hot", z, k)


@FAST
@given(st.dictionaries(st.sampled_from(["a", "b", "c"]), st.integers(0, 500), min_size=1), st.data())
def test_split_is_exact_and_never_over_an_account(held, data):
    total = sum(held.values())
    assume(total > 0)
    shares = data.draw(st.integers(0, total))
    b = sizing.Book.__new__(sizing.Book)
    b.by_account = {"T": held}
    out = b.split("T", shares)
    assert sum(out.values()) == shares
    assert all(0 < n <= held[a] for a, n in out.items())


@FAST
@given(books(), st.data())
def test_weight_after_a_sale_never_rises_and_value_is_conserved(b, data):
    """The binary search in Book.shares_for assumes weight falls as you sell; check it, and that selling at the
    current price leaves the total (holdings + cash) unchanged."""
    holdings, cash, sectors, closes = b
    target = data.draw(st.sampled_from(sorted(closes.columns)))
    s = make_settings(holdings, cash, None, sectors)
    bk = sizing.Book(s, closes)
    qty = int(bk.qty[target])
    cuts = sorted(data.draw(st.lists(st.integers(0, qty), min_size=2, max_size=5)))
    ws = [bk.metrics(target, c)["weight_pct"] for c in cuts]
    for w0, w1 in itertools.pairwise(ws):
        assert w1 <= w0 + 1e-9, (cuts, ws)
    total0 = sum(bk.qty[t] * bk.price[t] for t in bk.tickers) + bk.cash
    c = cuts[-1]
    total1 = sum((bk.qty[t] - (c if t == target else 0)) * bk.price[t] for t in bk.tickers) + bk.cash + c * bk.price[target]
    assert math.isclose(total0, total1, rel_tol=1e-12, abs_tol=1e-6)


def test_split_of_an_empty_holding_is_empty():
    b = sizing.Book.__new__(sizing.Book)
    b.by_account = {"T": {"acct_a": 0}}
    assert b.split("T", 0) == {}


# ================================================================================================ portfolio math

@FAST
@given(books(), st.data())
def test_snapshot_weights_plus_cash_are_100_and_a_sale_undone_is_the_same_book(b, data):
    holdings, cash, sectors, closes = b
    s = make_settings(holdings, cash, None, sectors)
    snap = portfolio.snapshot(s, closes)
    total = snap["total_value"]
    assume(total > 0)
    cash_pct = sum(s.cash.values()) / total * 100
    assert math.isclose(sum(r["weight"] for r in snap["holdings"]) + cash_pct, 100, abs_tol=1e-6)
    assert math.isclose(sum(a["value"] for a in snap["accounts"].values()), total, rel_tol=1e-12)

    # sell n shares of one position at the last close, proceeds to cash; then buy them back
    i = data.draw(st.integers(0, len(s.positions) - 1))
    p = s.positions[i]
    n = data.draw(st.integers(0, int(p.qty)))
    px = float(closes[p.ticker].iloc[-1])
    sold = Settings(raw=s.raw, positions=[Position(q.account, q.owner, q.ticker, q.qty - n, q.cost_basis) if j == i
                                          else q for j, q in enumerate(s.positions)],
                    cash=s.cash | {p.account: s.cash[p.account] + n * px})
    after = portfolio.snapshot(sold, closes)
    assert math.isclose(after["total_value"], total, rel_tol=1e-9)
    assert math.isclose(after["accounts"][p.account]["value"], snap["accounts"][p.account]["value"], rel_tol=1e-9)
    undone = Settings(raw=s.raw, positions=s.positions, cash=dict(s.cash))
    assert portfolio.snapshot(undone, closes) == snap


# ================================================================================================ regime

@FAST
@given(st.lists(st.floats(-0.05, 0.05, allow_nan=False), min_size=30, max_size=400), st.floats(-0.02, 0.10),
       st.integers(1, 12))
def test_regime_exposure_is_only_100_75_or_50(rets, tbill, sma_months):
    px = closes_from_returns({"SPY": rets})["SPY"]
    v = regime.regime_votes(px, px.index[-1], tbill, sma_months)
    assert regime.exposure(v) in (1.0, 0.75, 0.5)


@FAST
@given(st.sampled_from([None, 0, 1]), st.sampled_from([None, 0, 1]))
def test_exposure_table(a, b):
    assert regime.exposure({"abs_momentum": a, "above_sma": b}) in (1.0, 0.75, 0.5)


@FAST
@given(books(), st.sampled_from([0.5, 0.75, 1.0, 4 / 3, 1.5, 2.0]), st.data())
def test_regime_scaling_never_sells_more_than_held(b, ratio, data):
    holdings, cash, sectors, closes = b
    s = make_settings(holdings, cash, None, sectors)
    prices = {t: data.draw(st.one_of(st.just(float(closes[t].iloc[-1])), st.just(float("nan")), st.just(0.0)))
              for t in closes.columns}
    for r in regime.scale_shares(s, prices, ratio):
        assert isinstance(r["delta"], int) and r["delta"] != 0
        assert abs(r["delta"]) <= r["qty"] * abs(ratio - 1) + 1e-9
        if r["delta"] < 0:
            assert -r["delta"] <= r["qty"]
        assert not math.isnan(r["price"]) and r["price"] > 0


# ================================================================================================ email parsing

def _mail(text: str, *, sender="owner@example.com", auth="dkim=pass header.i=@example.com", mid=None,
          extra_headers=()) -> EmailMessage:
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = sender, "owner@example.com", "Re: plan #1"
    m["Message-ID"] = mid or f"<{abs(hash((text, sender, auth)))}@phone>"
    for h in extra_headers:
        m["Authentication-Results"] = h
    if auth:
        m["Authentication-Results"] = f"mx.google.com; {auth}"
    m.set_content(text)
    return m


@FAST
@given(st.text(max_size=300))
def test_command_parser_never_crashes(text):
    try:
        cmd = approvals.command(_mail(text))
    except (ValueError, TypeError):   # EmailMessage itself refuses some control characters in set_content
        return
    if cmd is not None:
        verb, pid, rest = cmd
        assert verb in ("APPROVE", "SEND", "STOP") and isinstance(pid, int) and pid >= 0


ORDERS = [{"label": "S", "shares": 19}, {"label": "V", "shares": 27}]
token = st.one_of(st.from_regex(r"[A-Za-z]{1,3}[:=]?\d{1,4}", fullmatch=True), st.text(max_size=8))


@FAST
@given(st.lists(token, max_size=6))
def test_count_parser_only_accepts_known_labels_within_the_preview(tokens):
    try:
        counts = approvals.parse_counts(tokens, ORDERS)
    except approvals.Rejected:
        return
    shown = {o["label"]: o["shares"] for o in ORDERS}
    assert set(counts) <= set(shown) and any(counts.values())
    assert all(0 <= n <= shown[lab] for lab, n in counts.items())
    assert len(counts) == len(tokens)          # every token was used, none silently dropped


@FAST
@given(st.text(max_size=60), st.lists(st.text(max_size=120), max_size=3),
       st.sampled_from([True, False, "always", "if_present", "off"]))
def test_sender_check_never_crashes(sender, headers, mode):
    m = EmailMessage()
    try:
        m["From"] = sender
        for h in headers:
            m["Authentication-Results"] = h
    except (ValueError, TypeError):
        return
    ok, reason, trusted = approvals.sender_ok(m, ["owner@example.com"], mode)
    assert ok == trusted and (ok or reason)


# ================================================================================================ gate, one shot

NOW = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)      # Monday 10:00 Eastern


def _plan(conn, steps, status="approved"):
    body = {"accounts": {"a": "acct_a", "b": "acct_b"}, "sizing": {"XYZ": {"price": 100.0}},
            "plan": {"steps": steps, "summary": "trim"}}
    pid = db.save_plan(conn, "alert", None, "XYZ", "TRIM", 0.6, body, [])
    conn.execute("UPDATE plans SET status = ?, decided_at = ? WHERE id = ?", (status, NOW.isoformat(), pid))
    return pid


share_counts = st.one_of(st.integers(-5, 200), st.floats(-5, 200, allow_nan=False).map(lambda x: round(x, 1)))
quote = st.one_of(st.floats(0.01, 1000, allow_nan=False),
                  st.fixed_dictionaries({"bid": st.one_of(st.none(), st.floats(-1, 1000), st.just(float("nan"))),
                                         "ask": st.one_of(st.none(), st.floats(-1, 1000), st.just(float("nan"))),
                                         "last": st.floats(0.01, 1000)}))


@SLOW
@given(st.lists(st.fixed_dictionaries({"ticker": st.just("XYZ"),
                                       "action": st.sampled_from(["TRIM", "SELL", "HOLD", "trim"]),
                                       "shares": share_counts, "account": st.sampled_from(["a", "b", "z"])}),
                min_size=1, max_size=3),
       st.integers(0, 150), st.integers(0, 60), quote, st.booleans(), st.booleans(),
       st.one_of(st.none(), st.dictionaries(st.just("XYZ"), st.integers(-3, 200))))
def test_gate_only_sends_whole_limit_day_sells_within_plan_and_position(tmp_path_factory, steps, held_a, held_b, q,
                                                                        confirmed, enabled, override):
    d = tmp_path_factory.mktemp("gate")
    db.DB_PATH = d / "t.db"
    s = make_settings({"acct_a": {"XYZ": 100}, "acct_b": {"XYZ": 40}}, {},
                      {"broker": {"enabled": enabled, "mode": "fake"}})
    brk = broker.FakeBroker({"acct_a": {"XYZ": held_a}, "acct_b": {"XYZ": held_b}}, {"XYZ": q})
    start = {a: dict(h) for a, h in brk.holdings.items()}
    with db.connect() as conn:
        pid = _plan(conn, steps)
        for acct in ("acct_a", "acct_b"):
            try:
                res = broker.place_order(conn, s, brk, pid, acct, confirmed=confirmed, now=NOW, shares=override)
            except Exception as exc:  # noqa: BLE001
                pytest.fail(f"place_order raised {exc!r} (should refuse, not crash)")
            plan_shares: dict[str, float] = {}
            for st_ in broker.plan_steps(db.get_plan(conn, pid), acct):
                plan_shares[st_["ticker"]] = max(plan_shares.get(st_["ticker"], 0), st_["shares"])
            for r in res:
                if r["outcome"] != "sent":
                    continue
                o = r["order"]
                assert enabled and confirmed
                assert o["order_type"] == "LIMIT" and o["duration"] == "DAY" and o["limit_price"] > 0
                assert isinstance(o["shares"], int) and o["shares"] > 0
                assert o["shares"] <= start[acct]["XYZ"], (o, start)
                assert o["shares"] <= plan_shares[o["ticker"]]
                if override is not None:
                    assert o["shares"] == override["XYZ"]
    for a, h in brk.holdings.items():
        assert all(v >= 0 for v in h.values()), brk.holdings


# ================================================================================================ gate, stateful

SECRET = base64.b32encode(b"12345678901234567890").decode()
OWNER = "owner@example.com"
PLAN_SHARES = {"acct_a": 30, "acct_b": 12}


class ApprovalFlow(RuleBasedStateMachine):
    """Random sequences of owner replies, clock jumps, fills and outside position changes against one plan.

    A model tracks what must be true for an order to go out: the reply is a SEND, a preview from an accepted APPROVE
    is open and younger than its TTL, the APPROVE code was right and under 24 hours old, and the authenticator code
    matches a time step (now +/- 30 s) that no accepted SEND used before."""

    def __init__(self):
        super().__init__()
        self.dir = Path(tempfile.mkdtemp())
        self._saved = (db.DB_PATH, approvals.env, notify.recipients)
        db.DB_PATH = self.dir / "t.db"
        vals = {"EMAIL_TO": OWNER, "APPROVAL_TOTP_SECRET": SECRET}
        approvals.env = lambda k, d="": vals.get(k, d)
        notify.recipients = lambda: [OWNER]
        self.s = make_settings({"acct_a": {"XYZ": 100}, "acct_b": {"XYZ": 40}}, {},
                               {"broker": {"enabled": True, "mode": "fake"}, "approvals": {"email_enabled": True}})
        # owners: acct_a -> OwnerA, acct_b -> OwnerB, so the labels are both "O": the module falls back to A/B
        self.brk = broker.FakeBroker({"acct_a": {"XYZ": 100}, "acct_b": {"XYZ": 40}}, {"XYZ": 100.0})
        self.clock = datetime.now(timezone.utc).replace(microsecond=0)
        self.code_born = self.clock
        with db.connect() as conn:
            body = {"accounts": {"a": "acct_a", "b": "acct_b"}, "sizing": {"XYZ": {"price": 100.0}},
                    "plan": {"steps": [{"ticker": "XYZ", "action": "TRIM", "shares": 30, "account": "a"},
                                       {"ticker": "XYZ", "action": "TRIM", "shares": 12, "account": "b"}],
                             "summary": "trim"}}
            self.pid = db.save_plan(conn, "alert", None, "XYZ", "TRIM", 0.6, body, [])
            self.code = approvals.new_code(conn, self.pid)
        self.ids = itertools.count()
        self.inbox: list[EmailMessage] = []
        self.preview: dict | None = None        # {"at": datetime, "labels": {label: shares}} while open
        self.used_steps: set[int] = set()
        self.labels: dict[str, str] = {}        # label -> account, from the last preview
        self.emails = []

    def teardown(self):
        db.DB_PATH, approvals.env, notify.recipients = self._saved
        shutil.rmtree(self.dir, ignore_errors=True)

    # ------------------------------------------------------------------ plumbing
    def deliver(self, text: str, mid: str | None = None):
        m = _mail(text + "\n\nOn Mon the monitor wrote:\n> SEND 1 A99 B99 000000\n", sender=OWNER,
                  auth="dkim=pass header.i=@example.com", mid=mid or f"<m{next(self.ids)}@phone>")
        self.inbox.append(m)
        before = len(self.brk.sent)
        held = {a: dict(h) for a, h in self.brk.holdings.items()}
        out = approvals.check(self.s, fetch=lambda s, since: [m], get_broker=lambda s: self.brk, now=self.clock,
                              totp_now=self.clock.timestamp(), force=True,
                              send_email=lambda *a, **k: self.emails.append(a))
        new = self.brk.sent[before:]
        for o in new:
            assert o.order_type == "LIMIT" and o.duration == "DAY" and o.limit_price and o.limit_price > 0
            assert isinstance(o.shares, int) and 0 < o.shares <= held[o.account][o.ticker], (o, held)
        return out, new

    def step_now(self) -> int:
        return int(self.clock.timestamp() // 30)

    # ------------------------------------------------------------------ rules
    @rule(right=st.booleans(), lower=st.booleans())
    def approve(self, right, lower):
        code = self.code if right else "WRONG2"
        out, new = self.deliver(f"APPROVE {self.pid} {code.lower() if lower else code}")
        assert not new, "APPROVE must never send"
        acc = out["accepted"]
        event("APPROVE accepted" if acc else "APPROVE rejected")
        if acc:
            assert right and self.clock - self.code_born <= timedelta(hours=24)
            self.preview = None          # an accepted APPROVE closes any older preview...
            if acc[0]["orders"]:          # ...and opens a new one when something can be sent
                with db.connect() as conn:
                    pv = conn.execute("SELECT * FROM approval_previews WHERE plan_id = ? ORDER BY id DESC LIMIT 1",
                                      (self.pid,)).fetchone()
                orders = json.loads(pv["orders"])
                self.preview = {"at": self.clock, "labels": {o["label"]: o["shares"] for o in orders}}
                self.labels = {o["label"]: o["account"] for o in orders}
                assert all(o["shares"] <= PLAN_SHARES[o["account"]] for o in orders)

    @rule(counts=st.lists(st.tuples(st.sampled_from(["A", "B", "C", "S"]), st.integers(0, 60)), max_size=3),
          offset=st.sampled_from([-3, -1, 0, 0, 0, 1, 3, None]), garbage=st.booleans())
    def send_anything(self, counts, offset, garbage):
        self.send(counts, offset, garbage)

    @rule(data=st.data(), offset=st.sampled_from([-1, 0, 0, 0, 1]))
    def send_plausible(self, data, offset):
        """Counts as the owner would type them from the latest preview (often valid, sometimes over)."""
        shown = (self.preview or {}).get("labels") or {"A": 30, "B": 12}
        counts = [(lab, data.draw(st.integers(0, shown[lab] + 2))) for lab in shown if data.draw(st.booleans()) or len(shown) == 1]
        self.send(counts, offset, False)

    def send(self, counts, offset, garbage):
        step = self.step_now() + (offset or 0)
        code = approvals.totp_at(SECRET, step) if offset is not None else "123456"
        toks = " ".join(f"{lab}{n}" for lab, n in counts) + (" please" if garbage else "")
        out, new = self.deliver(f"SEND {self.pid} {toks} {code}")
        if out["accepted"]:
            pv = self.preview
            assert pv is not None, "SEND accepted without an open preview"
            assert self.clock - pv["at"] <= timedelta(minutes=15), "SEND accepted on an expired preview"
            assert offset is not None and abs(offset) <= 1, f"TOTP offset {offset} accepted"
            assert step not in self.used_steps, "a TOTP time step was accepted twice"
            assert not garbage
            asked = {}
            for lab, n in counts:
                assert lab in pv["labels"] and lab not in asked and n <= pv["labels"][lab]
                asked[lab] = n
            assert any(asked.values())
            for o in new:
                lab = next(k for k, a in self.labels.items() if a == o.account)
                assert o.shares <= asked.get(lab, 0), (o, asked)
            self.used_steps.add(step)
            self.preview = None          # a preview sends once
            event(f"SEND accepted, {len(new)} order(s) out")
        else:
            assert not new, "a rejected SEND still sent an order"
            if self.preview and self.clock - self.preview["at"] > timedelta(minutes=15):
                self.preview = None

    @rule()
    def stop(self):
        out, new = self.deliver(f"STOP {self.pid}")
        assert not new
        if out["accepted"]:
            self.preview = None

    @precondition(lambda self: self.inbox)
    @rule(data=st.data())
    def duplicate(self, data):
        """The same email read again (same Message-ID) is never acted on twice."""
        m = data.draw(st.sampled_from(self.inbox))
        before = (len(self.brk.sent), len(self.emails))
        out = approvals.check(self.s, fetch=lambda s, since: [m], get_broker=lambda s: self.brk, now=self.clock,
                              totp_now=self.clock.timestamp(), force=True,
                              send_email=lambda *a, **k: self.emails.append(a))
        assert not out["accepted"] and not out["rejected"]
        assert (len(self.brk.sent), len(self.emails)) == before

    @rule(minutes=st.sampled_from([0.5, 1, 7, 16, 60, 60 * 25]))
    def tick(self, minutes):
        self.clock += timedelta(minutes=minutes)

    @rule(fill=st.booleans())
    def set_fill(self, fill):
        self.brk.fill = fill

    @rule(acct=st.sampled_from(["acct_a", "acct_b"]), n=st.integers(0, 120))
    def owner_sells_outside(self, acct, n):
        """The position shrinks at the broker without us (sold by hand)."""
        h = self.brk.holdings[acct]
        h["XYZ"] = max(0, h["XYZ"] - n)

    # ------------------------------------------------------------------ invariants
    @invariant()
    def never_negative_shares(self):
        for h in self.brk.holdings.values():
            assert all(v >= 0 for v in h.values()), self.brk.holdings

    @invariant()
    def at_most_one_live_order_per_step(self):
        with db.connect() as conn:
            broker.ensure_schema(conn)
            rows = conn.execute("SELECT account, ticker, COUNT(*) n FROM orders WHERE status IN "
                                "('sending','working','partial','filled','unknown') GROUP BY account, ticker"
                                ).fetchall()
        assert all(r["n"] <= 1 for r in rows), [dict(r) for r in rows]

    @invariant()
    def fills_never_exceed_the_plan(self):
        filled = {"acct_a": 0, "acct_b": 0}
        for oid, o in self.brk._orders.items():
            if o["status"] == "filled":
                acct = self.brk.sent[int(oid.split("-")[1]) - 1].account
                filled[acct] += o["filled"]
        assert all(filled[a] <= PLAN_SHARES[a] for a in filled), filled


ApprovalFlow.TestCase.settings = hsettings(max_examples=300, stateful_step_count=30, deadline=None,
                                           suppress_health_check=[HealthCheck.too_slow])
TestApprovalFlow = ApprovalFlow.TestCase
