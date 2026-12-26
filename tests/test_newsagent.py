"""The news agent (newsagent.py), its article reader (articles.py) and what the risk agent gets from them."""
import json
from datetime import datetime
from types import SimpleNamespace as NS

import httpx
import pandas as pd
import pytest

from retire import agent, articles, llm, news, newsagent, notify, providers, triage
from retire.articles import Article
from retire.detector import Move

HOSTED = {"model": "qwen/qwen4-35b-a3b", "effort": "low"}
MOVE = Move("SNDK", "SMH", "2026-12-18", 87.96, -8.9, 0.5, 1.6, -6.6, -1.7, True)
NOW = datetime(2026, 12, 18, 11, 20, tzinfo=newsagent.ET)
CUT = "Wells Fargo cut its SanDisk price target to $100 from $163 on Thursday, keeping an Equal Weight rating."
MICRON = "Micron warned late Thursday that weak consumer demand is hitting NAND harder than DRAM."
ITEMS = [news.Item("headline", "Wells Fargo cuts SanDisk target to $100 from $163", "TIKR", "2026-12-18T14:24:00+00:00", "https://a/0"),
         news.Item("headline", "SanDisk plunges after Micron warning", "Yahoo", "2026-12-18T15:43:00+00:00", "https://a/1"),
         news.Item("headline", "Chip stocks mixed", "CNBC", "2026-12-17T22:00:00+00:00", "https://a/2")]
PAGES = {"https://a/0": Article("full", "https://a/0", "t", "2026-12-18T14:24:00Z", "Intro. " + CUT),
         "https://a/1": Article("full", "https://a/1", "t", "2026-12-18T15:43:00Z", MICRON + " Shares of SanDisk fell sharply on Friday."),
         "https://a/2": Article("blocked", "https://a/2", note="HTTP 403")}
CLOSES = pd.DataFrame({"SNDK": [82.25, 92.01, 96.55, 87.96], "SMH": [408.5, 431.1, 467.0, 469.4]},
                      index=pd.to_datetime(["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]))
OLD = {"event": "Wells Fargo cut its price target to $100 from $163, rating unchanged", "role": "background", "points_to": "unclear", "item": 0,
       "quote": CUT, "event_date": "2026-12-17", "after_close": False, "date_words": "on Thursday", "why_now": None}
NEW = {"event": "Micron warned about weak memory demand", "role": "possible", "points_to": "industry_worse", "item": 1, "quote": MICRON,
       "event_date": "2026-12-17", "after_close": True, "date_words": "late Thursday", "close_words": MICRON, "why_now": None}
GOOD = {"catalyst_type": "macro_or_sector", "company_specific": False, "confidence": "high",
        "headline": "Micron warning hits memory stocks", "summary": "Micron warned about weak demand after the close.",
        "causes": [OLD, NEW], "event_tags": ["sector_or_macro"], "explains_move": True}


class HTTP:
    """Plays back tool calls: each turn is a list of (tool, arguments)."""

    def __init__(self, *turns):
        self.turns, self.sent = list(turns), []

    def post(self, url, json=None, **kw):
        self.sent.append(json)
        t = self.turns.pop(0)
        if isinstance(t, Exception):
            raise t
        calls = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": dumps(a)}} for i, (n, a) in enumerate(t)]
        data = {"model": HOSTED["model"], "choices": [{"message": {"content": "", "tool_calls": calls}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "cost": 0.0002}}
        return NS(status_code=200, text="", json=lambda: data, raise_for_status=lambda: None)

    def tool_results(self):
        return [json.loads(m["content"]) for m in self.sent[-1]["messages"] if m["role"] == "tool"]


dumps = json.dumps
OPEN = [("read_article", {"item": 0}), ("read_article", {"item": 1})]


def _run(*turns, **cfg):
    http = HTTP(*turns)
    t, desk = newsagent.run(MOVE, "SanDisk", ITEMS, HOSTED, cfg, closes=CLOSES, now=NOW, reader=PAGES.__getitem__, http=http)
    return t, desk, http


def test_reads_then_answers_with_dated_causes():
    t, desk, http = _run(OPEN, [("price_on_day", {"day": "2026-12-17"})], [("submit_news", GOOD)])
    first, second = t["causes"]
    assert first["event"].startswith("Micron") and first["timing"] == "new" and first["reaction_day"] == "2026-12-18"
    assert second["timing"] == "time unknown" and second["reaction"] == {"stock_pct": 4.9, "sector_pct": 8.3}
    assert t["source_ids"] == [1, 0] and t["basis"] == "articles" and t["meta"]["turns"] == 3
    user = http.sent[0]["messages"][1]["content"]
    assert "Friday 2026-12-18 11:20" in user and "Fri 2026-12-18 09:24 ET" in user     # publish times, in Eastern
    assert user.index("Chip stocks mixed") < user.index("Wells Fargo cuts")             # oldest first, not ranked
    assert http.sent[0]["provider"]["data_collection"] == "deny" and "couple" not in dumps(http.sent)
    assert {"day": "Thu 2026-12-17", "sector_etf": "SMH", "stock_pct": 4.9, "sector_pct": 8.3} in http.tool_results()


@pytest.mark.parametrize("change, says", [
    ({"causes": [OLD | {"event_date": "2026-12-18"}, NEW]}, "is a Friday, not a Thursday"),
    ({"causes": [OLD | {"date_words": "on Tuesday"}, NEW]}, "date_words"),
    ({"causes": [OLD | {"quote": "Wells Fargo said the stock is a sell for everyone."}, NEW]}, "quote isn't in item"),
    ({"causes": [OLD | {"event": "Wells Fargo cut its target to $90"}, NEW]}, "figures ['90']"),
    ({"causes": [NEW, OLD | {"item": 2}]}, "hadn't opened item 2"),
    ({"event_tags": ["downgrade"]}, "rating changed"),
    ({"causes": [OLD]}, 'role "possible"'),
    ({"summary": "It fell 9%."}, "must not contain"),
])
def test_a_bad_answer_goes_back(change, says):
    t, desk, http = _run(OPEN, [("submit_news", GOOD | change)], [("submit_news", GOOD)])
    assert says in t["meta"]["fixes"][0] and says in http.tool_results()[-1]["error"]


FELL = "Shares of SanDisk fell sharply on Friday."


@pytest.mark.parametrize("change, says", [
    ({"after_close": True}, "close_words isn't a sentence"),                             # a guess about the time
    ({"after_close": True, "close_words": MICRON}, "doesn't say that this event"),       # the time of another event
    ({"after_close": True, "close_words": CUT}, "doesn't say that this event"),
    ({"after_close": True, "close_words": "publish time"}, "wasn't published after 16:00"),
])
def test_claims_about_timing_and_the_move_need_proof(change, says):
    cut = OLD | {"role": "possible"} | change
    t, _, _ = _run(OPEN, [("submit_news", GOOD | {"causes": [NEW, cut]})], [("submit_news", GOOD)])
    assert says in t["meta"]["fixes"][0]


def test_older_news_stays_in_as_a_possible_explanation():
    t, _, _ = _run(OPEN, [("submit_news", GOOD | {"causes": [NEW, OLD | {"role": "possible"}]})])
    cut = t["causes"][1]
    assert t["meta"]["fixes"] == [] and (cut["timing"], cut["tied"]) == ("time unknown", False)
    assert cut["reaction"] == {"stock_pct": 4.9, "sector_pct": 8.3}
    assert "THE DAY BEFORE, TIME NOT KNOWN (possible explanation): Wells Fargo" in newsagent.causes_text(t["causes"])


def test_a_link_to_the_move_must_come_from_a_recent_article(monkeypatch):
    tie = "SanDisk shares slid as investors digested the Wells Fargo cut."
    ans = GOOD | {"causes": [OLD | {"role": "possible", "why_now": tie}]}
    page = lambda day: Article("full", "https://a/1", "t", f"2026-12-{day}T15:43:00Z", MICRON + " " + tie)   # noqa: E731
    monkeypatch.setitem(PAGES, "https://a/1", page(18))
    assert _run(OPEN, [("submit_news", ans)])[0]["causes"][0]["tied"] is True
    monkeypatch.setitem(PAGES, "https://a/1", page(17))
    t, _, _ = _run(OPEN, [("submit_news", ans)])                       # an unproven link is dropped, the event stays
    assert t["causes"][0]["tied"] is False and t["causes"][0]["why_now"] is None and t["meta"]["fixes"] == []


def test_a_quote_may_differ_by_a_footnote_or_a_word_but_not_a_figure():
    text = "Intro here. Citi expects NAND prices to fall 8%[3] sequentially next quarter. Another line."
    assert newsagent.find_quote("Citi expects NAND prices to fall 8% sequentially next quarter.", text)
    fixed = newsagent.find_quote("Citi expects the NAND prices to fall 8% sequentially next quarter.", text)
    assert fixed == "Citi expects NAND prices to fall 8%[3] sequentially next quarter."      # stored as the page has it
    assert newsagent.find_quote("Citi expects NAND prices to fall 9% sequentially next quarter.", text) is None
    assert newsagent.find_quote("Citi says SanDisk is in serious trouble and will miss.", text) is None


def test_code_finds_the_proof_that_news_came_after_the_close(monkeypatch):
    line = "That worry reaches Micron Technology (MU), which reported record results after the Dec. 17 close, and Dell."
    monkeypatch.setitem(PAGES, "https://a/0", Article("full", "https://a/0", "t", "2026-12-18T14:24:00Z", CUT + " " + line))
    ans = GOOD | {"causes": [NEW | {"close_words": "Micron said it on a call."}, OLD | {"after_close": True}]}
    t, _, _ = _run(OPEN, *[[("submit_news", ans)]] * 3)
    assert t["causes"][0]["timing"] == "new" and t["causes"][0]["close_words"] in (line, MICRON)
    assert t["causes"][1]["timing"] == "time unknown"         # nothing says when the target cut came out


def test_an_event_without_a_date_is_not_called_new():
    c = NEW | {"event_date": "2026-12-18", "date_words": "publish time", "after_close": False, "close_words": None}
    t, _, _ = _run(OPEN, [("submit_news", GOOD | {"causes": [c]})])
    assert t["causes"][0]["timing"] == "undated" and "EVENT DATE NOT GIVEN" in newsagent.causes_text(t["causes"])


def test_one_bad_detail_does_not_cost_the_answer():
    bad = GOOD | {"causes": [NEW | {"quote": "Shares of SanDisk fell sharply on Friday.",
           "event": "Chip demand weakened", "date_words": "publish time", "close_words": "SanDisk was told so."}, OLD | {"quote": "This sentence is made up entirely."}]}
    t, _, _ = _run(OPEN, *[[("submit_news", bad)]] * 3)
    assert len(t["causes"]) == 1 and t["causes"][0]["timing"] == "time unknown" and len(t["meta"]["fixes"]) == 2
    assert "either that day's move or today's" in newsagent.causes_text(t["causes"])


@pytest.mark.parametrize("words, late", [
    ("reported record results after the Dec. 17 close", True), ("reported after Thursday's closing bell", True),
    ("fell about 6% after hours", True), ("cut its target on Dec. 17", False), ("closed its factory", False)])
def test_what_counts_as_after_the_close(words, late):
    assert bool(newsagent.LATE_RX.search(words)) is late


def test_a_vague_date_is_marked_and_gets_no_price():
    c = OLD | {"event": "An analyst warned about memory prices", "quote": "Earlier this month, a bank warned on prices.",
               "event_date": "2026-12-01", "date_words": "Earlier this month"}
    page = Article("full", "https://a/0", "t", "2026-12-18T14:24:00Z", c["quote"])
    t, _ = newsagent.run(MOVE, "SanDisk", ITEMS, HOSTED, {}, closes=CLOSES, now=NOW,
                         reader=(PAGES | {"https://a/0": page}).__getitem__,
                         http=HTTP(OPEN, [("submit_news", GOOD | {"causes": [NEW, c]})]))
    assert t["causes"][1]["date_basis"] == "approximate" and t["causes"][1]["reaction"] is None


def test_an_unopened_source_comes_back_with_its_text():
    t, desk, http = _run([("read_article", {"item": 1})], [("submit_news", GOOD)], [("submit_news", GOOD)])
    sent = http.tool_results()[-1]
    assert "hadn't opened item 0" in sent["error"] and CUT in sent["articles"][0]["article_text"]


def test_no_clear_news_needs_a_look_first():
    none = GOOD | {"catalyst_type": "no_clear_news", "causes": [], "event_tags": ["no_news"], "explains_move": False}
    t, desk, _ = _run([("submit_news", none)], OPEN, [("submit_news", none)])
    assert "open 2 more" in t["meta"]["fixes"][0] and t["causes"] == [] and set(desk.read) == {0, 1}


def test_a_locked_article_counts_as_headline_only():
    c = {"event": "Chip stocks were mixed", "role": "possible", "points_to": "unclear", "item": 2, "quote": "Chip stocks mixed",
         "event_date": "2026-12-17", "after_close": True, "close_words": "publish time", "date_words": "publish time",
         "why_now": None}
    t, _, http = _run([("read_article", {"item": 2})], [("submit_news", GOOD | {"causes": [c]})])
    assert t["basis"] == "headlines" and t["causes"][0]["basis"] == "headline only"
    assert t["causes"][0]["date_basis"] == "publish time" and "can't be read" in http.tool_results()[0]["note"]


def test_the_article_limit_and_the_turn_limit():
    _, desk, http = _run(OPEN, [("read_article", {"item": 2})], [("submit_news", GOOD)], max_articles=2)
    assert "the limit" in http.tool_results()[-1]["error"] and len(desk.read) == 2
    bad = GOOD | {"summary": "Down 9%."}
    with pytest.raises(llm.LLMError, match="no valid answer"):
        _run(OPEN, *[[("submit_news", bad)]] * 8)


def test_falls_back_to_headlines_when_the_agent_fails(monkeypatch):
    monkeypatch.setattr(news, "gather", lambda *a, **k: ITEMS)
    monkeypatch.setattr(providers, "has_key", lambda p: True)
    monkeypatch.setattr(providers, "httpx", HTTP(TimeoutError("slow")))
    simple = {k: v for k, v in GOOD.items() if k != "causes"} | {"source_ids": [1]}
    monkeypatch.setattr(llm, "hosted", lambda *a, **k: (triage.Triage(**simple), {"model": "q"}))
    r = triage.triage(MOVE, "SanDisk", {"model": "gemma"}, {"news_lookback_days": 3, "max_headlines": 2, "hosted": HOSTED,
                                                             "agent": {"enabled": True}})
    assert r["llm"]["basis"] == "headlines" and r["error"] is None and len(r["items"]) == 2 and "articles" not in r


def test_the_email_shows_dates_and_what_was_only_a_headline():
    t, _, _ = _run(OPEN, [("submit_news", GOOD)])
    t["causes"][1]["basis"] = "headline only"
    html = notify.render("alert.html", move=MOVE, name="SanDisk", t=t, sources=[], calls=[], escalation=[],
                         position={"day_change": -1, "value": 100, "weight": 1}, snap={"total_value": 1, "day_change": -1})
    assert "What may explain it, and when it happened" in html and "The day before, time not known, background only" in html and "2026-12-17" in html
    assert "the article couldn't be opened" in html.replace("&#39;", "'")


# ---------------------------------------------------------------- the risk agent

def test_the_brief_gets_dated_causes_and_numbered_headlines():
    t, _, _ = _run(OPEN, [("submit_news", GOOD)])
    titles = [i.title for i in ITEMS]
    c = {"causes": t["causes"], "sources": titles, "items": [i.to_dict() for i in ITEMS]}
    text = "Headlines:\n" + "\n".join(f"- {x}" for x in titles) + "\n\nRecent price"
    out = agent.news_block(c, text)
    assert "THE DAY BEFORE, TIME NOT KNOWN (background): Wells Fargo" in out and "that day the stock moved +4.9%" in out
    assert "[1] Fri 2026-12-18 10:43 ET: SanDisk plunges" in out and "- Chip stocks mixed" not in out
    assert agent.news_block(c | {"causes": []}, text) == text


def _box(articles_on=True, **kw):
    s = NS(raw={"agent": {"articles": articles_on}}, positions=[], tickers=[], owners={})
    return agent.Toolbox(s, CLOSES, **kw)


def test_the_risk_agent_reuses_what_was_read_and_has_a_limit(monkeypatch):
    fetched = []
    monkeypatch.setattr(articles, "read", lambda url, **k: fetched.append(url) or PAGES["https://a/1"])
    items = [i.to_dict() for i in ITEMS] + [{"title": f"x{n}", "url": f"https://b/{n}"} for n in range(5)]
    box = _box(brief_items=items, read={"0": PAGES["https://a/0"].to_dict()})
    assert CUT in box.read_article(0)["article_text"] and not fetched
    box.read_article(1), box.read_article(1), box.read_article(3), box.read_article(4)
    assert fetched == ["https://a/1", "https://b/0", "https://b/1"]
    assert box.run("read_article", {"article_id": 5})[1]            # an error: over the limit
    assert box._id("new", "https://c/9") == {"article_id": len(items)}


def test_a_past_alert_never_opens_todays_page(monkeypatch):
    monkeypatch.setattr(articles, "read", lambda *a, **k: pytest.fail("went online"))
    box = _box(alert_items=[i.to_dict() for i in ITEMS])
    assert "wasn't saved" in box.read_article(1)["note"]


def test_the_tool_is_only_there_when_switched_on():
    assert "read_article" not in agent.tool_names({}) and agent.tool_names({"articles": True})[-1] == "submit_answer"
    assert "read_article" in agent.system_prompt({"articles": True, "brief": "none"})
    assert "read_article" not in agent.system_prompt({"brief": "none"})
    assert agent.prompt_version({}) == "risk-1" and agent.prompt_version({"articles": True}) == "risk-1+articles"


# ---------------------------------------------------------------- the article reader

PAGE = ('<html><head><title>SanDisk news</title><script type="application/ld+json">{"datePublished":"2026-12-17T16:03:00Z"%s}'
        '</script></head><body><nav>Menu Sign in</nav><article><h1>SanDisk news</h1>' +
        "".join(f"<p>Paragraph {n}: analysts discussed SanDisk and the price of memory chips at some length.</p>" for n in range(14))
        + "</article></body></html>")


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture
def public(monkeypatch):
    monkeypatch.setattr(articles.socket, "getaddrinfo", lambda h, p: [(0, 0, 0, "", ("93.184.216.34", 0))])


def test_reads_an_article_after_a_redirect(public):
    def handler(r):
        if r.url.path == "/go":
            return httpx.Response(302, headers={"location": "https://site.com/story"})
        return httpx.Response(200, html=PAGE % "")
    a = articles.read("https://feed.com/go", browser=False, client=_client(handler))
    assert a.status == "full" and a.url == "https://site.com/story" and a.published == "2026-12-17T16:03:00Z"
    assert "Paragraph 13" in a.text and "Menu" not in a.text


@pytest.mark.parametrize("response, status", [
    (httpx.Response(403), "blocked"), (httpx.Response(404), "failed"),
    (httpx.Response(200, html=PAGE % ',"isAccessibleForFree":false'), "partial"),
    (httpx.Response(200, html="<html><body><p>Are you a robot?</p></body></html>"), "blocked"),
])
def test_says_when_a_page_is_locked(public, response, status):
    a = articles.read("https://site.com/x", browser=False, client=_client(lambda r: response))
    assert a.status == status and a.note


def test_a_refusal_is_not_retried_in_the_browser(public, monkeypatch):
    monkeypatch.setattr(articles, "_browse", lambda *a: pytest.fail("opened a browser"))
    assert articles.read("https://site.com/x", client=_client(lambda r: httpx.Response(403))).status == "blocked"


@pytest.mark.parametrize("url", ["http://127.0.0.1/x", "http://10.0.0.5/", "file:///etc/passwd", ""])
def test_only_opens_public_pages(url):
    assert articles.read(url).status == "failed"


def test_an_sec_filing_brings_its_press_release(public):
    def handler(r):
        if r.url.path.endswith("index.json"):
            return httpx.Response(200, json={"directory": {"item": [{"name": "main.htm"}, {"name": "q4-ex991.htm"}]}})
        body = PAGE % "" if "ex99" in r.url.path else "<html><body><p>Item 2.02 Results of Operations.</p></body></html>"
        return httpx.Response(200, html=body)
    a = articles.read("https://www.sec.gov/Archives/edgar/data/1/2/main.htm", browser=False, client=_client(handler))
    assert a.status == "full" and a.text.startswith("PRESS RELEASE") and "Paragraph 3" in a.text
