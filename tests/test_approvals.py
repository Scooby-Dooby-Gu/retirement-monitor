"""Email approvals (retire/approvals.py) with fake inbox messages and the FakeBroker."""
import base64
import json
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

import pytest

from retire import approvals, broker, db
from retire.config import Position, Settings

NOW = datetime.now(timezone.utc).replace(microsecond=0)
OWNER = "owner@example.com"
SECRET = base64.b32encode(b"12345678901234567890").decode()


def settings(**over):
    raw = {"schedule": {"timezone": "America/New_York"}, "broker": {"enabled": True, "mode": "fake"},
           "approvals": {"email_enabled": True} | over}
    pos = [Position("acct_a", "A", "XYZ", 100, 50), Position("acct_b", "B", "XYZ", 40, 50)]
    return Settings(raw=raw, positions=pos, cash={"acct_a": 0, "acct_b": 0})


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    vals = {"EMAIL_TO": OWNER, "APPROVAL_TOTP_SECRET": SECRET}
    monkeypatch.setattr(approvals, "env", lambda k, d="": vals.get(k, d))
    monkeypatch.setattr(approvals.notify, "recipients", lambda: [OWNER])
    return vals


def plan(conn):
    body = {"accounts": {"a": "acct_a", "b": "acct_b"}, "sizing": {"XYZ": {"price": 100.0}},
            "plan": {"steps": [{"ticker": "XYZ", "action": "TRIM", "shares": 30, "account": "a"},
                               {"ticker": "XYZ", "action": "TRIM", "shares": 12, "account": "b"}], "summary": "trim"}}
    pid = db.save_plan(conn, "alert", None, "XYZ", "TRIM", 0.6, body, [])
    conn.execute("UPDATE plans SET created_at = ? WHERE id = ?", ((NOW - timedelta(minutes=10)).isoformat(), pid))
    return pid


def mail(text, sender=OWNER, auth="dkim=pass header.i=@example.com; spf=pass smtp.mailfrom=example.com",
         mid=None, ours=False):
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = sender, OWNER, "Re: XYZ: Neon proposes TRIM (plan #1, needs your OK)"
    m["Message-ID"] = mid or f"<{abs(hash((text, sender, auth)))}@phone>"
    if auth:
        m["Authentication-Results"] = f"mx.google.com; {auth}"
    if ours:
        m["X-Retire-Monitor"] = "1"
    m.set_content(text + "\n\nOn Mon, Dec 21, 2026 the monitor wrote:\n> APPROVE 1 SHOULDNOTMATTER\n")
    return m


class Run:
    """Holds the fake broker and the emails the module sent."""
    def __init__(self, s=None):
        self.s = s or settings()
        self.brk = broker.FakeBroker({"acct_a": {"XYZ": 100}, "acct_b": {"XYZ": 40}}, {"XYZ": 100.0})
        self.sent = []

    def __call__(self, msgs, now=NOW, totp_now=None):
        return approvals.check(self.s, fetch=lambda s, since: msgs, get_broker=lambda s: self.brk, now=now,
                               totp_now=totp_now or NOW.timestamp(),
                               send_email=lambda st, subj, body, kind, headers=None: self.sent.append((subj, body, headers)))


def code_now(t=NOW):
    return approvals.totp_at(SECRET, int(t.timestamp() // 30))


def setup_plan():
    with db.connect() as conn:
        pid = plan(conn)
        code = approvals.new_code(conn, pid)
    return pid, code


def test_totp_matches_rfc_6238():
    assert approvals.totp_at(SECRET, 59 // 30, digits=8) == "94287082"
    assert approvals.totp_at(SECRET, 1111111109 // 30, digits=8) == "07081804"


def test_happy_path_approve_preview_send(env):
    pid, code = setup_plan()
    run = Run()
    out = run([mail(f"APPROVE {pid} {code.lower()}")])
    assert out["accepted"][0]["total"] == 42 and not run.brk.sent
    subj, body, hdrs = run.sent[-1]
    assert subj == "Re: XYZ: Neon proposes TRIM (plan #1, needs your OK)" and f"SEND {pid} A30 B12" in body
    assert hdrs["In-Reply-To"].endswith("@phone>") and hdrs["References"] == hdrs["In-Reply-To"]
    out = run([mail(f"SEND {pid} A30 B12 {code_now()}")], now=NOW + timedelta(minutes=3))
    assert out["accepted"][0]["sent"] == 2
    assert [(o.account, o.shares) for o in run.brk.sent] == [("acct_a", 30), ("acct_b", 12)]
    assert "2 orders sent" in run.sent[-1][1] or "SENT acct_a" in run.sent[-1][1]
    assert run.sent[-1][0].startswith("Re: ")
    with db.connect() as conn:
        outcomes = [r[0] for r in conn.execute("SELECT outcome FROM order_audit WHERE mode = 'email'")]
        assert outcomes == ["email_accepted", "email_accepted"]
        assert conn.execute("SELECT status FROM plans WHERE id = ?", (pid,)).fetchone()[0] == "approved"


def test_wrong_sender_and_spoof_get_no_reply(env):
    pid, code = setup_plan()
    run = Run()
    out = run([mail(f"APPROVE {pid} {code}", sender="someone@evil.test")])
    assert out["rejected"][0]["reason"].startswith("sender") and not run.sent
    out = run([mail(f"APPROVE {pid} {code}", auth="dkim=fail; spf=fail smtp.mailfrom=evil.test")])
    assert "dkim" in out["rejected"][0]["reason"] and not run.sent


def test_our_own_email_is_never_a_command(env):
    pid, code = setup_plan()
    out = Run()([mail(f"APPROVE {pid} {code}", ours=True)])
    assert out["rejected"][0]["reason"] == "one of the monitor's own emails"


def test_wrong_and_reused_code(env):
    pid, code = setup_plan()
    run = Run()
    out = run([mail(f"APPROVE {pid} ZZZZZZ")])
    assert out["rejected"][0]["reason"] == "wrong approval code"
    assert "was not accepted: wrong approval code" in run.sent[-1][1]   # the owner's own reply: told why
    assert run.sent[-1][0].startswith("Re: ")
    run([mail(f"APPROVE {pid} {code}", mid="<a1@phone>")])
    run([mail(f"SEND {pid} A30 B12 {code_now()}", mid="<s1@phone>")])
    out = run([mail(f"APPROVE {pid} {code}", mid="<a2@phone>")])
    assert out["rejected"][0]["reason"] == "this approval code was already used: every order of the plan was sent"


def test_expired_code(env):
    pid, code = setup_plan()
    out = Run()([mail(f"APPROVE {pid} {code}")], now=datetime.now(timezone.utc) + timedelta(hours=25))
    assert "older than 24 hours" in out["rejected"][0]["reason"]


def test_warnings_are_at_the_top_of_the_preview(env):
    pid, code = setup_plan()
    run = Run()
    run.brk.quotes["XYZ"] = {"bid": 104.0, "ask": 106.0, "last": 105.0}
    run([mail(f"APPROVE {pid} {code}")])
    body = run.sent[-1][1]
    assert body.index("⚠ A XYZ: wide spread") < body.index("<table") and "price moved 5.0%" in body


def test_expired_preview(env):
    pid, code = setup_plan()
    run = Run()
    run([mail(f"APPROVE {pid} {code}")])
    later = NOW + timedelta(minutes=16)
    out = run([mail(f"SEND {pid} A30 B12 {code_now(later)}")], now=later, totp_now=later.timestamp())
    assert "older than 15 minutes" in out["rejected"][0]["reason"] and not run.brk.sent


def test_count_over_the_preview_is_refused(env):
    pid, code = setup_plan()
    run = Run()
    run([mail(f"APPROVE {pid} {code}")])
    out = run([mail(f"SEND {pid} A31 B12 {code_now()}")])
    assert out["rejected"][0]["reason"] == "A asked 31 but the preview was 30; reply APPROVE for a new preview"
    assert not run.brk.sent


def test_old_total_format_unknown_and_duplicate_labels(env):
    pid, code = setup_plan()
    run = Run()
    run([mail(f"APPROVE {pid} {code}")])
    out = run([mail(f"SEND {pid} 42 {code_now()}", mid="<t1@x>")])
    assert "give shares per account, like A30 B12" in out["rejected"][0]["reason"]
    out = run([mail(f"SEND {pid} A30 Z12 {code_now()}", mid="<t2@x>")])
    assert out["rejected"][0]["reason"].startswith("unknown account label Z")
    out = run([mail(f"SEND {pid} A30 a5 {code_now()}", mid="<t3@x>")])
    assert out["rejected"][0]["reason"] == "A is given twice"
    out = run([mail(f"SEND {pid} A0 B0 {code_now()}", mid="<t4@x>")])
    assert "nothing was sent" in out["rejected"][0]["reason"] and not run.brk.sent


def test_reduced_count_and_any_order(env):
    pid, code = setup_plan()
    run = Run()
    run([mail(f"APPROVE {pid} {code}")])
    out = run([mail(f"SEND {pid} b5 A20 {code_now()}")])
    assert out["accepted"][0]["sent"] == 2
    assert [(o.account, o.shares) for o in run.brk.sent] == [("acct_a", 20), ("acct_b", 5)]


def test_skip_one_account_then_send_it_later(env):
    pid, code = setup_plan()
    run = Run()
    run([mail(f"APPROVE {pid} {code}", mid="<a1@x>")])
    out = run([mail(f"SEND {pid} A30 {code_now()}", mid="<s1@x>")])         # B left out
    assert [(o.account, o.shares) for o in run.brk.sent] == [("acct_a", 30)]
    assert any(x.startswith("SKIPPED B") for x in out["accepted"][0]["lines"])
    assert "Not sent yet: acct_b XYZ" in run.sent[-1][1]
    later = NOW + timedelta(minutes=40)
    out = run([mail(f"APPROVE {pid} {code}", mid="<a2@x>")], now=later)    # same code: only B is left
    assert out["accepted"][0]["reply"] == f"SEND {pid} B12"
    out = run([mail(f"SEND {pid} B12 {code_now(later)}", mid="<s2@x>")], now=later, totp_now=later.timestamp())
    assert [(o.account, o.shares) for o in run.brk.sent] == [("acct_a", 30), ("acct_b", 12)]
    out = run([mail(f"APPROVE {pid} {code}", mid="<a3@x>")], now=later)    # all sent: code is spent
    assert "already used" in out["rejected"][0]["reason"]


def test_labels_use_owner_initials_and_tickers():
    s = Settings(raw={}, positions=[Position("x1", "Sam", "T", 1, 1), Position("x2", "Val", "T", 1, 1)], cash={})
    one = [{"account": "x1", "ticker": "TEAM"}, {"account": "x2", "ticker": "TEAM"}]
    assert approvals.labels(s, one) == {("x1", "TEAM"): "S", ("x2", "TEAM"): "V"}
    two = one + [{"account": "x1", "ticker": "BRK.B"}]
    assert approvals.labels(s, two)[("x1", "BRK.B")] == "SBRKB"
    s2 = Settings(raw={}, positions=[Position("x1", "Sam", "T", 1, 1), Position("x2", "Sue", "T", 1, 1)], cash={})
    assert set(approvals.labels(s2, one).values()) == {"A", "B"}


def test_wrong_and_reused_totp(env):
    pid, code = setup_plan()
    run = Run()
    run([mail(f"APPROVE {pid} {code}")])
    out = run([mail(f"SEND {pid} A30 B12 000000")])
    assert "authenticator code" in out["rejected"][0]["reason"]
    good = code_now()
    with db.connect() as conn:                                  # the code was already used once
        assert approvals.totp_verify(conn, SECRET, good, NOW.timestamp())
    out = run([mail(f"SEND {pid} A30 B12 {good}", mid="<s2@phone>")])
    assert "authenticator code" in out["rejected"][0]["reason"] and not run.brk.sent


def test_duplicate_send(env):
    pid, code = setup_plan()
    run = Run()
    run([mail(f"APPROVE {pid} {code}")])
    run([mail(f"SEND {pid} A30 B12 {code_now()}")])
    nxt = NOW + timedelta(seconds=30)
    out = run([mail(f"SEND {pid} A30 B12 {code_now(nxt)}", mid="<s3@phone>")], now=nxt, totp_now=nxt.timestamp())
    assert out["rejected"][0]["reason"] == "the preview is sent" and len(run.brk.sent) == 2


def test_same_message_read_twice_is_acted_on_once(env):
    pid, code = setup_plan()
    run = Run()
    m = mail(f"APPROVE {pid} {code}")
    run([m])
    out = run([m])
    assert out["accepted"] == [] and out["rejected"] == []


def test_stop_closes_the_preview_and_cancels_open_orders(env):
    pid, code = setup_plan()
    run = Run()
    run.brk.fill = False                                         # orders stay working
    run([mail(f"APPROVE {pid} {code}")])
    run([mail(f"SEND {pid} A30 B12 {code_now()}")])
    out = run([mail(f"STOP {pid}")])
    assert len(out["accepted"][0]["canceled"]) == 2
    with db.connect() as conn:
        assert {r[0] for r in conn.execute("SELECT status FROM orders")} == {"canceled"}


def test_stop_before_send(env):
    pid, code = setup_plan()
    run = Run()
    run([mail(f"APPROVE {pid} {code}")])
    run([mail(f"STOP {pid}")])
    out = run([mail(f"SEND {pid} A30 B12 {code_now()}")])
    assert out["rejected"][0]["reason"] == "the preview is stopped" and not run.brk.sent


def test_off_by_default_and_quoted_text_ignored(env):
    assert approvals.check(settings(email_enabled=False))["skipped"] == "email approvals are off"
    m = EmailMessage()
    m.set_content("\nOn Mon the monitor wrote:\n> APPROVE 1 ABCDEF\n")
    assert approvals.command(m) is None
    m = EmailMessage()
    m.set_content("  send #7 42 123456  \n")
    assert approvals.command(m) == ("SEND", 7, ["42", "123456"])


def test_setup_writes_secret_without_printing(tmp_path, capsys):
    envf = tmp_path / ".env"
    envf.write_text("SMTP_USER=x\n")
    path = approvals.setup(env_path=envf, out_dir=tmp_path)
    assert "APPROVAL_TOTP_SECRET=" in envf.read_text() and "SMTP_USER=x" in envf.read_text()
    assert path.exists() and oct(path.stat().st_mode)[-3:] == "600" and capsys.readouterr().out == ""
    with pytest.raises(RuntimeError):
        approvals.setup(env_path=envf, out_dir=tmp_path)


def test_re_approve_after_preview_expiry_gives_a_fresh_preview(env):
    pid, code = setup_plan()
    run = Run()
    run([mail(f"APPROVE {pid} {code}", mid="<a1@phone>")])
    assert f"Reply <code>APPROVE {pid} {code}</code> again" in run.sent[-1][1]
    later = NOW + timedelta(minutes=20)
    out = run([mail(f"SEND {pid} A30 B12 {code_now(later)}", mid="<s1@phone>")], now=later, totp_now=later.timestamp())
    assert "older than 15 minutes" in out["rejected"][0]["reason"]
    out = run([mail(f"APPROVE {pid} {code}", mid="<a2@phone>")], now=later)     # same code, still under 24 h
    assert out["accepted"][0]["total"] == 42
    with db.connect() as conn:
        rows = [tuple(r) for r in conn.execute("SELECT id, status FROM approval_previews ORDER BY id")]
    assert [st for _, st in rows] == ["expired", "open"]                        # only the newest can be sent
    nxt = later + timedelta(seconds=60)
    out = run([mail(f"SEND {pid} A30 B12 {code_now(nxt)}", mid="<s2@phone>")], now=nxt, totp_now=nxt.timestamp())
    assert out["accepted"][0]["sent"] == 2


def test_a_new_approve_closes_the_older_open_preview(env):
    pid, code = setup_plan()
    run = Run()
    run([mail(f"APPROVE {pid} {code}", mid="<a1@phone>")])
    run([mail(f"APPROVE {pid} {code}", mid="<a2@phone>")])
    with db.connect() as conn:
        assert [r[0] for r in conn.execute("SELECT status FROM approval_previews ORDER BY id")] == ["expired", "open"]
    out = run([mail(f"SEND {pid} A30 B12 {code_now()}", mid="<s1@phone>")])
    assert out["accepted"][0]["sent"] == 2 and len(run.brk.sent) == 2


def test_approve_after_every_order_exists_is_refused(env):
    pid, code = setup_plan()
    run = Run()
    with db.connect() as conn:
        for acct, n in (("acct_a", 30), ("acct_b", 12)):
            conn.execute("INSERT INTO orders(created_at, mode, plan_id, account, ticker, side, shares, order_type, "
                         "duration, limit_price, status) VALUES (?, 'fake', ?, ?, 'XYZ', 'sell', ?, 'LIMIT', "
                         "'DAY', 100, 'filled')", (db.now_iso(), pid, acct, n))
    out = run([mail(f"APPROVE {pid} {code}")])
    assert out["rejected"][0]["reason"] == "every order of this plan was already sent"


def test_require_auth_if_present(env):
    pid, code = setup_plan()
    run = Run(settings(require_auth="if_present"))
    out = run([mail(f"APPROVE {pid} {code}", auth="dkim=fail header.i=@example.com; spf=fail", mid="<f1@x>")])
    assert "authentication failed" in out["rejected"][0]["reason"]
    out = run([mail(f"APPROVE {pid} {code}", auth="spf=neutral smtp.mailfrom=evil.test", mid="<f2@x>")])
    assert "no dkim=pass" in out["rejected"][0]["reason"]
    out = run([mail(f"APPROVE {pid} {code}", auth=None, mid="<self@x>")])      # self-to-self: no header
    assert out["accepted"][0]["total"] == 42
    out = Run(settings(require_auth="always"))([mail(f"APPROVE {pid} {code}", auth=None, mid="<self2@x>")])
    assert "no dkim=pass" in out["rejected"][0]["reason"]


def test_only_the_topmost_auth_header_counts(env):
    pid, code = setup_plan()
    m = mail(f"APPROVE {pid} {code}", auth="dkim=fail header.i=@example.com; spf=fail")
    m["Authentication-Results"] = "forged; dkim=pass header.i=@example.com"      # sender's own, below Gmail's
    out = Run()([m])
    assert "authentication failed" in out["rejected"][0]["reason"]
