"""The cache makes runs resumable and the analysis reproducible without a server."""

from review_vs_resolve.client import Cache, Settings, request_body, request_key, run_requests


def jobs(n: int) -> list[tuple[dict, dict]]:
    settings = Settings("test-model")
    return [
        (request_body(settings, [{"role": "user", "content": f"q{i}"}], seed=i), {"i": i})
        for i in range(n)
    ]


def test_request_key_depends_on_every_part_of_the_request():
    body = jobs(1)[0][0]
    assert request_key(body) == request_key(dict(reversed(list(body.items()))))
    assert request_key(body) != request_key({**body, "seed": body["seed"] + 1})
    assert request_key(body) != request_key({**body, "temperature": 0.0})


def test_cached_requests_are_not_sent_again(tmp_path):
    calls = []

    def complete(body):
        calls.append(body["seed"])
        return {"content": f"a{body['seed']}", "finish_reason": "stop", "usage": {}}

    cache = Cache(tmp_path / "t.jsonl")
    first = run_requests(jobs(10), complete, cache)
    assert sorted(calls) == list(range(10))
    assert [r["response"]["content"] for r in first] == [f"a{i}" for i in range(10)]
    again = run_requests(jobs(12), complete, Cache(tmp_path / "t.jsonl"))
    assert sorted(calls) == [*range(10), 10, 11]
    assert [r["meta"]["i"] for r in again] == list(range(12))
    assert all("messages" not in r["request"] for r in again)
    assert again[3]["request"]["reasoning_effort"] == "none"


def test_without_a_completion_nothing_is_sent(tmp_path):
    def complete(body):
        return {"content": "ok", "finish_reason": "stop", "usage": {}}

    run_requests(jobs(3), complete, Cache(tmp_path / "t.jsonl"))
    records = run_requests(jobs(5), None, Cache(tmp_path / "t.jsonl"))
    assert [r is None for r in records] == [False, False, False, True, True]
    assert len(Cache(tmp_path / "t.jsonl").records) == 3


def test_failed_requests_are_left_out_and_retried_on_the_next_run(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    fail = {3}

    def complete(body):
        if body["seed"] in fail:
            raise TimeoutError("server busy")
        return {"content": "ok", "finish_reason": "stop", "usage": {}}

    cache = Cache(tmp_path / "t.jsonl")
    records = run_requests(jobs(5), complete, cache)
    assert records[3] is None and all(r is not None for i, r in enumerate(records) if i != 3)
    fail.clear()
    assert all(run_requests(jobs(5), complete, Cache(tmp_path / "t.jsonl")))
