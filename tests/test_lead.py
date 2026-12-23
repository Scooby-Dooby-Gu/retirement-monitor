"""The lead trader's book and Discord watcher: storage, author fill-in, seeding, share deltas, the email, recency (no browser)."""
import pytest

from retire import config, db, notify
from retire import lead
from retire.lead import book, context, parse, readers
from retire.lead import watch as leadwatch


WATCH = {"display_name": "Lead", "authors": ["Lead"], "history_authors": ["Old Account"], "list_channels": ["portfolio"]}


@pytest.fixture(autouse=True)
def no_local_watch_yaml(monkeypatch):
    """Tests never read this Mac's data/lead/watch.yaml."""
    monkeypatch.setattr(lead, "watch_yaml", lambda: dict(WATCH))
    monkeypatch.setattr(context, "watch_yaml", lambda: dict(WATCH))


@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(notify, "OUT_DIR", tmp_path)
    # A small made-up book so tests don't depend on data/lead/book.yaml
    (tmp_path / "book.yaml").write_text("as_of: 2026-12-01\nbaskets:\n  phase3: {weight: 6, entry: 2026-03-24, "
                                        "names: [CCC, DDD, EEE]}\nnames: {AAA: 5, BBB: -10}\nrestricted: [FFF]\n")
    monkeypatch.setattr(book, "BOOK_PATH", tmp_path / "book.yaml")
    monkeypatch.setattr(context, "TRADE_LOG", tmp_path / "no_log.csv")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)   # never call Jev for real from tests
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(readers, "extract_gemma", lambda settings, msgs: None)   # no local model in tests
    monkeypatch.setattr(leadwatch, "SUPPRESSED_LOG", tmp_path / "suppressed.jsonl")
    monkeypatch.setenv("EMAIL_MODE", "file")                                         # never send real email
    return tmp_path


def _settings(**fw):
    raw = {"leadwatch": {"enabled": True, "extract_with_opus": False, **fw}, "securities": {},
           "schedule": {"timezone": "America/New_York"}}
    pos = [config.Position("owner_a", "Owner A", "AAA", 10, 1000), config.Position("owner_b", "Owner B", "AAA", 20, 2000)]
    return config.Settings(raw=raw, positions=pos, cash={"owner_a": 9000.0, "owner_b": 8000.0})


def _msg(i, author, text="", imgs=()):
    return {"id": str(1000 + i), "time": f"2026-12-11T15:{i:02d}:00.000Z", "author": author, "text": text,
            "imgs": list(imgs), "img_data": []}


def test_grouped_messages_inherit_author(tmpdb):
    new = leadwatch._store("t", [_msg(1, "Lead", "a"), _msg(2, None, "b"), _msg(3, "Bob", "c")])
    assert [m["author"] for m in new] == ["Lead", "Lead", "Bob"]
    # a later read that starts mid-group takes the author from the stored message before it
    new = leadwatch._store("t", [_msg(4, None, "d")])
    assert new[0]["author"] == "Bob"
    assert leadwatch._store("t", [_msg(4, None, "d")]) == []  # already seen


def test_deltas_from_stated_weights(tmpdb):
    s = _settings()
    moves = [{"ticker": "AAA", "action": "add", "instrument": "stock", "weight_from_pct": 5, "weight_to_pct": 10, "note": ""},
             {"ticker": "FFF", "action": "buy", "instrument": "stock", "weight_from_pct": None, "weight_to_pct": 1, "note": ""},
             {"ticker": "BBB", "action": "short", "instrument": "etf", "weight_from_pct": None, "weight_to_pct": -10, "note": ""},
             {"ticker": "ZZZH7", "action": "add", "instrument": "future", "weight_from_pct": None, "weight_to_pct": 300, "note": ""}]
    rows = leadwatch.deltas(s, moves, {"AAA": 100.0, "FFF": 10.0, "BBB": 80.0})
    owner_a = next(r for r in rows if r["ticker"] == "AAA" and r["account"] == "owner_a")
    # Owner A: 9000 cash + 10 x 100 = 10,000 NAV; 10% = 1,000 = 10 shares, holds 10 -> 0
    assert (owner_a["target"], owner_a["delta"]) == (10, 0)
    owner_b = next(r for r in rows if r["ticker"] == "AAA" and r["account"] == "owner_b")
    assert (owner_b["target"], owner_b["delta"]) == (10, -10)   # 8000 + 2000 = 10,000 NAV
    assert all(r["delta"] is None for r in rows if r["ticker"] in ("FFF", "BBB", "ZZZH7"))


def test_first_run_seeds_then_alerts_on_new_lead_posts(tmpdb, monkeypatch):
    s = _settings()
    pages = {"chat": [_msg(1, "Lead", "old post")]}
    monkeypatch.setattr(leadwatch, "read_channels", lambda settings: pages)
    monkeypatch.setattr(leadwatch.market, "latest_prices", lambda t: {"AAA": 100.0})
    first = leadwatch.run(s, dry_run=True)
    assert first["from_lead"] == 0 and first["emailed"] is None
    pages["chat"] = [_msg(1, "Lead", "old post"), _msg(2, None, "Adding AAA"), _msg(3, "Bob", "nice")]
    second = leadwatch.run(s, dry_run=True)
    assert second["from_lead"] == 1 and "written to" in second["emailed"]
    html = next(tmpdb.glob("*leadwatch.html")).read_text()
    assert "Adding AAA" in html and "nice" not in html


def test_due_slot_window_and_step():
    from datetime import datetime
    s = _settings(hours=["06:00", "22:00"], every_minutes=15)
    tz = s.tz
    assert leadwatch.due_slot(s, datetime(2026, 12, 12, 9, 37, tzinfo=tz)) == "2026-12-12T09:30"
    assert leadwatch.due_slot(s, datetime(2026, 12, 12, 23, 0, tzinfo=tz)) is None
    assert leadwatch.due_slot(_settings(enabled=False), datetime(2026, 12, 12, 9, 37, tzinfo=tz)) is None
    # every_minutes has a default (a comment once swallowed it, so a watch.yaml without it crashed every tick)
    assert lead.cfg(_settings())["every_minutes"] == 15


def test_context_puts_newest_actions_first_with_ages(tmpdb, tmp_path, monkeypatch):
    from datetime import datetime, timezone
    log = tmp_path / "log.csv"
    log.write_text("date,instrument,action,detail\n2026-10-01,BBB,Buy,old view\n2026-12-08,BBB,Sell short,-5%\n")
    monkeypatch.setattr(context, "TRADE_LOG", log)
    monkeypatch.setattr(context, "CONTEXT", tmp_path / "none.md")
    s = _settings()
    txt = context.context_text(s, now=datetime(2026, 12, 12, tzinfo=timezone.utc))
    assert "2026-12-08 (4 days ago)" in txt and "old view" not in txt   # older than 60 days drops off the list
    assert "override older views" in txt


def test_book_splits_baskets_and_skips_names_you_kept(tmpdb):
    b = book.load()
    assert b["weights"]["CCC"] == pytest.approx(2.0) and b["weights"]["AAA"] == 5 and "FFF" in b["restricted"]
    s = _settings()
    rows = book.book_deltas(s, {"AAA": 100.0, "CCC": 100.0, "DDD": 100.0, "EEE": 100.0, "BBB": 80.0}, b)
    aaa = next(r for r in rows if r["ticker"] == "AAA" and r["account"] == "owner_a")
    assert (aaa["target"], aaa["delta"]) == (5, -5)          # 5% of $10,000 = 5 shares; holds 10
    assert next(r for r in rows if r["ticker"] == "BBB")["why"].startswith("short")


def test_chatter_is_logged_not_emailed(tmpdb, monkeypatch):
    import json
    s = _settings(classifier="opus")
    monkeypatch.setattr(leadwatch, "SUPPRESSED_LOG", tmpdb / "suppressed.jsonl")
    pages = {"chat": [_msg(1, "Lead", "old post")]}
    monkeypatch.setattr(leadwatch, "read_channels", lambda settings: pages)
    monkeypatch.setattr(leadwatch.market, "latest_prices", lambda t: {})
    leadwatch.run(s)  # seed
    chatter = {"category": "chatter", "category_reason": "A greeting.", "view_changes": [], "is_portfolio_change": False,
               "summary": "Says good morning.", "full_list": False, "moves": []}
    monkeypatch.setattr(readers, "extract", lambda settings, msgs: chatter)
    pages["chat"].append(_msg(2, "Lead", "Good morning"))
    out = leadwatch.run(s)
    assert out["category"] == "chatter" and out["emailed"].startswith("suppressed")
    assert not list(tmpdb.glob("*leadwatch.html"))
    rec = json.loads((tmpdb / "suppressed.jsonl").read_text())
    assert rec["posts"][0]["text"] == "Good morning"
    with db.connect() as conn:
        assert conn.execute("SELECT alerted FROM lead_messages WHERE id='1002'").fetchone()[0] == 2
    # a view change goes out, with the reason in the email
    view = dict(chatter, category="view_change", category_reason="Turns bullish.",
                view_changes=[{"subject": "S&P 500", "before": "cautious (Dec 1)", "now": "out of the storm"}])
    monkeypatch.setattr(readers, "extract", lambda settings, msgs: view)
    pages["chat"].append(_msg(3, "Lead", "Might be out of the storm"))
    out = leadwatch.run(s, dry_run=True)
    html = next(tmpdb.glob("*leadwatch.html")).read_text()
    assert out["category"] == "view_change" and "out of the storm" in html and "cautious (Dec 1)" in html


def test_worth_email_rules():
    base = {"category": "chatter", "moves": [], "is_portfolio_change": False}
    assert leadwatch.worth_email(None, {}) == "unread"                       # Opus failed: email anyway
    assert leadwatch.worth_email(base, {}) == "chatter"
    assert leadwatch.worth_email(dict(base, moves=[{"ticker": "X"}]), {}) == "trade"   # a move always counts
    assert leadwatch.worth_email(base, {"email_chatter": True}) == "chatter_emailed"


def test_history_blocks_by_month_and_no_future(tmpdb, monkeypatch):
    import json
    from datetime import datetime, timezone
    h = tmpdb / "hist.json"
    h.write_text(json.dumps([
        {"id": "1", "time": "2026-07-01T10:00:00Z", "author": "Old Account", "text": "old account post", "imgs": []},
        {"id": "2", "time": "2026-08-02T10:00:00Z", "author": None, "text": "grouped", "imgs": ["u"]},
        {"id": "3", "time": "2026-08-03T10:00:00Z", "author": "Bob", "text": "not him", "imgs": []},
        {"id": "4", "time": "2026-09-01T10:00:00Z", "author": "Lead", "text": "future", "imgs": []}]))
    monkeypatch.setattr(context, "HISTORY", h)
    blocks = context.history_blocks(datetime(2026, 8, 20, tzinfo=timezone.utc))
    assert len(blocks) == 2 and "old account post" in blocks[0] and "grouped [1 image]" in blocks[1]
    assert "not him" not in "".join(blocks) and "future" not in "".join(blocks)


def test_jev_route_suppresses_chatter_and_sends_trades_to_opus(tmpdb, monkeypatch):
    s = _settings(classifier="jev")
    monkeypatch.setattr(leadwatch, "SUPPRESSED_LOG", tmpdb / "suppressed.jsonl")
    pages = {"chat": [_msg(1, "Lead", "old post")]}
    monkeypatch.setattr(leadwatch, "read_channels", lambda settings: pages)
    monkeypatch.setattr(leadwatch.market, "latest_prices", lambda t: {"AAA": 100.0})
    leadwatch.run(s)  # seed
    calls, jev_calls = [], []
    monkeypatch.setattr(readers, "extract", lambda settings, msgs: 1 / 0)   # Opus isn't used on this route
    monkeypatch.setattr(readers, "extract_gemma", lambda settings, msgs: calls.append(1) or {
        "summary": "Bought AAA.", "full_list": False, "is_portfolio_change": True, "read_by": "gemma",
        "moves": [{"ticker": "AAA", "action": "buy", "instrument": "stock", "weight_from_pct": 0,
                   "weight_to_pct": 5, "note": ""}]})
    jev = {"category": "chatter", "probabilities": {"trade": 0.05, "view_change": 0.15, "chatter": 0.8}}
    monkeypatch.setattr(readers, "classify_jev", lambda settings, msgs: jev_calls.append(1) or jev)
    pages["chat"].append(_msg(2, "Lead", "lol"))
    out = leadwatch.run(s)
    assert out["category"] == "chatter" and "chatter 80%" in out["emailed"] and calls == []
    # trade wording: always emailed, Jev not asked, Gemma reads the weights, Python does the shares
    pages["chat"].append(_msg(3, "Lead", "Bought AAA @ 100 (5% weight)"))
    out = leadwatch.run(s, dry_run=True)
    assert out["category"] == "trade" and calls == [1] and jev_calls == [1] and "written to" in out["emailed"]
    html = next(tmpdb.glob("*leadwatch.html")).read_text()
    assert "Python rule" in html and "AAA" in html and " sh" in html
    # Jev down: email anyway
    monkeypatch.setattr(readers, "classify_jev", lambda settings, msgs: None)
    pages["chat"].append(_msg(4, "Lead", "hmm"))
    assert leadwatch.run(s, dry_run=True)["category"] == "unread"


def test_trade_rule_on_trade_wording():
    t = lambda text, ch="chat": parse.looks_like_trade([{"channel": ch, "text": text}], ["portfolio"])
    assert t("Raised GGG to 8% weight") and t("Paid 1.2 for the 4100/4150 call spread")
    assert t("Stop at entry on the bbb short") and t("Risked 15 bps on the 4200/4210 call @ 3.1")
    assert t("New list", "portfolio")
    assert t("Out of HHH") and not t("quiet day, nothing to add here") and not t("Might be out of the storm")


def test_jev_verdict_threshold():
    j = {"probabilities": {"trade": 0.1, "view_change": 0.45, "chatter": 0.45}}
    assert readers.jev_verdict(j, {"chatter_threshold": 0.5}) == "view_change"
    assert readers.jev_verdict(j, {"chatter_threshold": 0.4}) == "chatter"
    assert readers.jev_verdict(None, {}) == "unread"


@pytest.mark.parametrize("text,ticker,action,want", [
    ("Bought JJJ @ 50.5 (3% weight)", "JJJ", "buy", 3),
    ("Selling BBB short -5% @40.10 (tgt 37)\nKKK short -3% @61.20", "KKK", "short", -3),
    ("Doubling BBB short", "BBB", "add", None),                 # no stated weight: no share count
    ("Raised GGG to 8% weight", "GGG", "add", 8),
    ("LLL 2% @120, MMM 2% @33.50, NNN 3% @ 75", "NNN", "buy", 3),
    ("Sold PPP in full, done with it", "PPP", "sell", 0),
    ("Covered half here @ 15", "QQQ", "cover", None),
    ("may put on RRR", "RRR", "buy", None),
])
def test_weight_comes_from_the_text(text, ticker, action, want):
    assert parse.stated_weight(text, ticker, action) == want


def test_model_weights_are_replaced_and_invented_tickers_dropped(tmpdb):
    ex = {"summary": "", "full_list": False, "moves": [
        {"ticker": "LLL", "action": "add", "instrument": "stock", "weight_from_pct": 2, "weight_to_pct": 4, "note": ""},
        {"ticker": "SSS", "action": "short", "instrument": "stock", "weight_from_pct": 0, "weight_to_pct": -25, "note": ""}]}
    out = parse.apply_stated_weights([{"channel": "chat", "text": "Bought LLL 2% @120"}], ex)
    assert [(m["ticker"], m["weight_to_pct"]) for m in out["moves"]] == [("LLL", 2.0)]


def test_port_update_list_is_read_by_code(tmpdb):
    txt = "New list\n\nZZZH7 (notional = 100%)\n\nBasket 9%\nAAA 7%\nFFF 1%\nTTT 4%\n\nQQQ 11/20 500c 0.4%"
    moves = {m["ticker"]: m for m in parse.list_moves(txt)}
    assert moves["AAA"]["action"] == "add" and moves["AAA"]["weight_to_pct"] == 7     # book has AAA 5
    assert moves["TTT"]["action"] == "buy" and moves["BBB"]["action"] == "cover"       # BBB -10 not listed
    assert "ZZZH7" not in moves and "QQQ" not in moves


def test_new_short_is_labelled_short(tmpdb):
    ex = {"moves": [{"ticker": "BBB", "action": "trim", "instrument": "etf", "weight_from_pct": -10,
                     "weight_to_pct": -5, "note": ""}]}
    out = parse.apply_stated_weights([{"channel": "t", "text": "Selling BBB short here @ 40.10 -5% weight"}], ex)
    assert (out["moves"][0]["action"], out["moves"][0]["weight_to_pct"]) == ("short", -5.0)


def test_evening_digest_lists_held_back_posts_once(tmpdb, monkeypatch):
    import json
    from datetime import datetime
    s = _settings()
    log = tmpdb / "suppressed.jsonl"
    monkeypatch.setattr(leadwatch, "SUPPRESSED_LOG", log)
    log.write_text(json.dumps({"logged_at": "2026-12-17T15:00:00+00:00", "reason": "chatter 90%.", "summary": None,
                               "posts": [{"id": "1", "channel": "t", "time": "2026-12-17T15:00:00Z",
                                          "text": "quiet day, nothing to add here", "images": []}]}) + "\n")
    tz = s.tz
    assert leadwatch.maybe_digest(s, now=datetime(2026, 12, 17, 20, 0, tzinfo=tz)) is None      # before 21:45 ET
    out = leadwatch.maybe_digest(s, now=datetime(2026, 12, 17, 21, 45, tzinfo=tz))
    assert "written to" in out
    html = next(tmpdb.glob("*leadwatch_digest*.html")).read_text()
    assert "quiet day, nothing to add here" in html and "1 post held back" in html
    assert leadwatch.maybe_digest(s, now=datetime(2026, 12, 17, 22, 0, tzinfo=tz)) is None      # once a day


def test_jev_state_and_classify_build_the_state_for_real(tmpdb, monkeypatch):
    """jev_state and classify_jev run unpatched (only the HTTP call is faked): the new posts reach Jev's state."""
    import httpx
    monkeypatch.setattr(context, "HISTORY", tmpdb / "no_history.json")
    s = _settings(classifier="jev")
    msgs = [dict(_msg(1, "Lead", "Trimmed AAA"), channel="chat"), dict(_msg(2, "Lead", "lol"), channel="chat")]
    state = readers.jev_state(s, msgs, notes=False)
    assert "NEW POSTS to sort:" in state and "Trimmed AAA" in state and "lol" in state
    assert state.index("NEW POSTS") < state.index("Trimmed AAA") < state.index("lol")
    sent = {}

    class Resp:
        status_code, text, headers = 200, "{}", {}
        def raise_for_status(self): pass
        def json(self): return {"answers": {"category": {"choice": "trade", "probabilities": {"trade": 0.9}}}}

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(httpx, "post", lambda url, json, **kw: sent.update(json) or Resp())
    readers.classify_jev(s, msgs, notes=False)
    assert "Trimmed AAA" in sent["state"]


# ---- replies and unnamed trades: a reply about an option, with no ticker in it, was once emailed as a trim of a stock
# the model picked from the trader's holdings
CUT = "Selling part of this to get my money back, the order only partly filled"


def _gemma(monkeypatch, ticker, summary, action="trim"):
    """Run the real extract_gemma with a faked model answer; returns the prompts it was sent."""
    from types import SimpleNamespace
    from retire import llm
    sent = []

    def fake(cfg_llm, system, prompt, model, purpose=None):
        sent.append((system, prompt))
        d = {"summary": summary, "full_list": False, "moves": [
            {"ticker": ticker, "action": action, "instrument": "stock", "weight_from_pct": 2, "weight_to_pct": 1, "note": ""}]}
        return SimpleNamespace(model_dump=lambda: d), {}

    monkeypatch.setattr(llm, "structured", fake)
    return sent


REAL_GEMMA = readers.extract_gemma


def _run_cut(tmpdb, monkeypatch, reply_to=None):
    monkeypatch.setattr(readers, "extract_gemma", REAL_GEMMA)
    monkeypatch.setattr(context, "HISTORY", tmpdb / "none.json")
    subjects = []
    monkeypatch.setattr(notify, "deliver", lambda subject, html, **kw: subjects.append((subject, html)) or "sent")
    pages = {"chat": [_msg(1, "Lead", "Small position in the 4100c, 10 bps")]}
    monkeypatch.setattr(leadwatch, "read_channels", lambda settings: pages)
    monkeypatch.setattr(leadwatch.market, "latest_prices", lambda t: {"AAA": 100.0})
    s = _settings()
    s.raw["llm"] = {"model": "fake"}
    leadwatch.run(s)
    pages["chat"].append(dict(_msg(2, "Lead", CUT), reply_to=reply_to))
    leadwatch.run(s)
    return subjects[-1]


def test_invented_ticker_never_reaches_the_subject_or_body(tmpdb, monkeypatch):
    sent = _gemma(monkeypatch, "AAA", "Lead is trimming AAA by half.")
    subject, html = _run_cut(tmpdb, monkeypatch)
    assert subject.startswith("Lead: Ticker unclear: Selling part of this") and "AAA" not in subject + html
    assert "doesn't say which name" in html and "Commentary" not in html
    assert "Small position in the 4100c" in sent[0][1] and "AAA 5%" not in sent[0][0]   # his recent posts in, weights out


def test_ticker_from_recent_posts_is_only_a_maybe(tmpdb, monkeypatch):
    _gemma(monkeypatch, "4100c", "Lead is halving the 4100c.")
    subject, html = _run_cut(tmpdb, monkeypatch)
    assert subject.startswith("Lead: Ticker unclear (maybe 4100C)") and "a guess" in html


def test_reply_names_the_trade_and_is_shown(tmpdb, monkeypatch):
    sent = _gemma(monkeypatch, "SPX 4100C", "Lead is halving the 4100 calls.", action="sell")
    # the preview is cut short; the stored message is used instead
    subject, html = _run_cut(tmpdb, monkeypatch, {"id": "1001", "author": "Lead", "text": "Small position..."})
    assert subject == "Lead: SPX 4100C" and "In reply to Lead" in html and "unclear" not in html
    assert "in reply to Lead's own earlier message" in sent[0][1] and sent[0][1].count("Small position in the 4100c") == 2
    with db.connect() as conn:
        assert "4100c" in conn.execute("SELECT reply_to FROM lead_messages WHERE id='1002'").fetchone()[0]


def test_name_from_a_reply_gets_no_share_count(tmpdb):
    ex = {"summary": "Sold half of AAA.", "moves": [{"ticker": "AAA", "action": "sell", "instrument": "stock",
                                                     "weight_from_pct": 5, "weight_to_pct": 0, "note": ""}]}
    msg = {"channel": "chat", "text": "Sold half", "reply_to": {"author": "Bob", "text": "still in AAA 5%?"}}
    out = parse.apply_stated_weights([msg], ex, known={"AAA"})
    assert out["moves"][0]["weight_to_pct"] is None and out["summary"] == "Sold half of AAA."
    assert all(r["delta"] is None for r in leadwatch.deltas(_settings(), out["moves"], {"AAA": 100.0}))
    assert "another member's message" in readers.reply_line(_settings(), msg) and "Bob" not in readers.reply_line(_settings(), msg)


def test_old_table_gains_the_reply_column(tmpdb):
    with db.connect() as conn:
        conn.executescript(leadwatch.SCHEMA_SQL.replace(", reply_to TEXT ", "-- "))
        assert "reply_to" not in {r["name"] for r in conn.execute("PRAGMA table_info(lead_messages)")}
        leadwatch.ensure_schema(conn)
        leadwatch.ensure_schema(conn)
        assert "reply_to" in {r["name"] for r in conn.execute("PRAGMA table_info(lead_messages)")}
