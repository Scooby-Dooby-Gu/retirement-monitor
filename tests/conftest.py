"""Shared test setup: model calls made in tests are logged to a temp folder, never to data/llm_log."""
import pytest

from retire import llmlog


@pytest.fixture(autouse=True)
def _llm_log_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(llmlog, "LOG_DIR", tmp_path / "llm_log")
