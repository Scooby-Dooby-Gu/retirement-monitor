"""Shared test setup. Every test runs against a temporary database, email folder and model-call log, so no test
can write to data/retire.db or data/llm_log, whatever it forgets to patch."""
import pytest

from retire import briefing, db, llmlog, notify, peers, tracing


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(llmlog, "LOG_DIR", tmp_path / "llm_log")
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "isolated.db")
    monkeypatch.setattr(notify, "OUT_DIR", tmp_path / "outbox")
    llmlog.configure({})
    monkeypatch.setattr(tracing, "_up", lambda *a, **k: False)   # never send test runs to a local Phoenix
    monkeypatch.setattr(briefing, "_earnings", lambda *a, **k: None)   # no network, no private data/lead in tests
    monkeypatch.setattr(briefing, "_lead", lambda *a, **k: None)
    monkeypatch.setattr(peers, "brief_lines", lambda *a, **k: None)   # no Finnhub or local model calls
    monkeypatch.setattr(peers, "CACHE_PATH", tmp_path / "peers_cache.json")


@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    """The temporary database, under its usual name in these tests."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(notify, "OUT_DIR", tmp_path)
    return tmp_path
