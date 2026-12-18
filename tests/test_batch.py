"""batch.BatchClient: investigations waiting on the model share one Batch API job per round; the budget stops them."""
from retire import batch, llmlog


class FakeGoogle:
    """Answers batchGenerateContent at once; the job is done on the first poll."""

    def __init__(self):
        self.jobs, self.sizes = {}, []

    class R:
        def __init__(self, data, code=200):
            self.status_code, self._d, self.text = code, data, ""

        def json(self):
            return self._d

        def raise_for_status(self):
            pass

    def post(self, url, json=None, headers=None, timeout=None):
        reqs = json["batch"]["inputConfig"]["requests"]["requests"]
        self.sizes.append(len(reqs))
        name = f"batches/{len(self.jobs)}"
        items = [{"metadata": r["metadata"], "response": {
            "candidates": [{"content": {"parts": [{"text": r["request"]["contents"][-1]["parts"][0]["text"] + "!"}]}}],
            "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100}}} for r in reqs]
        self.jobs[name] = {"done": True, "response": {"inlinedResponses": {"inlinedResponses": items[::-1]}}}
        return self.R({"name": name})

    def get(self, url, headers=None, timeout=None):
        return self.R(self.jobs[url.split("/v1beta/")[1]])


def _job(word, turns):
    def run(client):
        out = []
        for i in range(turns):
            body = {"contents": [{"role": "user", "parts": [{"text": f"{word}{i}"}]}]}
            r = client.post("https://x/v1beta/models/gemini-4-neon:generateContent", json=body)
            r.raise_for_status()
            out.append(r.json()["candidates"][0]["content"]["parts"][0]["text"])
        return out
    return run


def test_rounds_share_a_batch_and_answers_go_back_to_the_right_run(monkeypatch):
    monkeypatch.setitem(llmlog.PRICING, "gemini-4-neon", {"input": 3.0, "output": 15.0})
    g = FakeGoogle()
    c = batch.BatchClient(5.0, poll_seconds=0, http=g)
    res = c.run([_job("a", 2), _job("b", 3), _job("c", 1)])
    assert res == [["a0!", "a1!"], ["b0!", "b1!", "b2!"], ["c0!"]]
    assert g.sizes == [3, 2, 1]                      # one job per round; finished runs drop out
    assert abs(c.spent - 6 * (1000 * 3 + 100 * 15) / 1e6 * 0.5) < 1e-9   # half price


def test_budget_stops_runs_before_sending(monkeypatch):
    monkeypatch.setitem(llmlog.PRICING, "gemini-4-neon", {"input": 3.0, "output": 15.0})
    g = FakeGoogle()
    c = batch.BatchClient(0.02, poll_seconds=0, http=g)   # first guess $0.015 a request: 2 requests won't fit
    res = c.run([_job("a", 1), _job("b", 1)])
    assert g.sizes == []
    assert all(isinstance(r, RuntimeError) and "402" in str(r) for r in res)


def test_old_arm_swaps_the_intro_back():
    import retire.agent as agent
    assert batch._NEW_INTRO in agent.base_prompt()   # if this fails, the old-brief arm no longer reverts the intro
