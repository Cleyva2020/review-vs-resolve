"""Problems with several results, the Claude backend and the pilot rules (addendum 5)."""

import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

from review_vs_resolve import levels, prompts, run
from review_vs_resolve.client import (
    Cache,
    ClaudeSettings,
    RateLimitError,
    Settings,
    claude_completion,
    request_body,
    request_key,
    run_requests,
)
from review_vs_resolve.items import SCENARIOS, Item, generate, posterior
from review_vs_resolve.scoring import label, setup_error, several_setups

REPO = Path(__file__).resolve().parents[1]
K6 = generate(seed=7, n=48, cells=(("k6", "rate"), ("k6", "spec")))
EARLIER = [
    (["--seed", "1", "--n", "24"], "results/pilot/items.json", []),
    (
        ["--seed", "20261209", "--n", "40"],
        "results/items.json",
        ["neg-rate", "neg-spec", "two-spec"],
    ),
    (
        ["--seed", "20261210", "--n", "120", "--exclude", "results/pilot/items.json"],
        "results/batch2/items.json",
        ["neg-rate", "neg-spec", "two-spec"],
    ),
]


@pytest.mark.parametrize(("args", "path", "cells"), EARLIER, ids=[p for _, p, _ in EARLIER])
def test_every_earlier_item_file_regenerates_byte_for_byte(
    tmp_path, monkeypatch, args, path, cells
):
    monkeypatch.chdir(REPO)
    if path.startswith("results/batch2"):
        args = [*args, "results/items.json"]
    out = tmp_path / "items.json"
    run.main(["items", *args, *(["--cells", *cells] if cells else []), "--out", str(out)])
    assert out.read_bytes() == (REPO / path).read_bytes()


@pytest.mark.parametrize("k", [3, 4, 6, 8, 10, 15, 20])
def test_pilot_item_files_regenerate_byte_for_byte(tmp_path, k):
    out = tmp_path / "items.json"
    cells = [f"k{k}-rate", f"k{k}-spec"]
    run.main(["items", "--seed", str(1000 + k), "--n", "24", "--cells", *cells, "--out", str(out)])
    assert out.read_bytes() == (REPO / f"results/larger/pilot/items-k{k}.json").read_bytes()


def test_the_main_run_problems_regenerate_byte_for_byte_with_no_repeat_dropped(tmp_path):
    out = tmp_path / "items.json"
    pilot = str(REPO / "results/larger/pilot/items-k6.json")
    args = ["--seed", "2006", "--n", "80", "--cells", "k6-rate", "k6-spec", "--exclude", pilot]
    run.main(["items", *args, "--out", str(out)])
    assert out.read_bytes() == (REPO / "results/larger/items-k6.json").read_bytes()
    assert len(json.loads(out.read_text())) == 80


def test_several_results_are_balanced_and_in_range():
    assert Counter((i.scenario, i.fa_format) for i in K6) == {
        (s, f): 6 for s in SCENARIOS for f in ("rate", "spec")
    }
    for item in K6:
        a, b = item.results
        assert a >= 1 and b >= 1 and a + b == 6
        assert Fraction(5, 100) <= item.truth <= Fraction(95, 100)


@pytest.mark.parametrize("item", K6[:8], ids=lambda i: i.item_id)
def test_the_answer_uses_each_result_once_and_the_coefficient_cancels(item: Item):
    a, b = item.results
    l1 = item.hit**a * (1 - item.hit) ** b
    l0 = item.fa**a * (1 - item.fa) ** b
    assert item.truth == posterior(item.base, l1, l0)
    assert item.truth == posterior(item.base, math.comb(6, a) * l1, math.comb(6, a) * l0)
    assert Item.from_json(item.to_json()) == item
    assert "seeded_pct" not in item.to_json() and "double_counted_pct" not in item.to_json()


def test_templates_and_probes_refuse_problems_with_several_results():
    item = K6[0]
    for call in (
        item.seeded,
        item.double_counted,
        lambda: prompts.solution(item, "correct"),
        lambda: prompts.seeded_conversation(item, "joint", prompts.operator("review")),
        lambda: prompts.probe(item, "irrelevant"),
    ):
        with pytest.raises(ValueError, match="several results"):
            call()


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_wording_is_grammatical_with_one_result_of_a_kind(scenario):
    one_positive = Item("x", scenario, "1+3-", "rate", *(Fraction(1, 10),) * 3, 0, False)
    one_negative = Item("x", scenario, "3+1-", "rate", *(Fraction(1, 10),) * 3, 0, False)
    text = prompts.evidence(one_negative)
    assert "the other one" in text and "the other 1" not in text
    assert "4 times" in text or text.startswith("4 sensors")
    if scenario == "diagnostic":
        assert "1 of the results is positive" in prompts.evidence(one_positive)
        assert "the other one is negative" in text
    if scenario == "sensor":
        assert "1 of them raises an alarm" in prompts.evidence(one_positive)
        assert "the other one stays silent" in text
    assert "4 times" in prompts.problem(one_negative) or "4 sensors" in prompts.problem(
        one_negative
    )


def test_set_up_errors_are_recognised_on_problems_with_several_results():
    item = next(i for i in K6 if i.results[0] != i.results[1])
    right = float(item.truth) * 100
    assert not setup_error(right, item)
    a, _ = item.results
    positives_only = float(posterior(item.base, item.hit**a, item.fa**a)) * 100
    if abs(positives_only - right) > 1 and label(positives_only, item) == "other":
        assert setup_error(positives_only, item)
    assert len(several_setups(item)) == 8


def test_local_request_bodies_are_unchanged():
    item = run.load_items(REPO / "results/items.json")[0]
    body = run.fresh_jobs([item], Settings("qwen3.5:4b"), 1)[0][0]
    assert request_key(body) in Cache(REPO / "results/transcripts/qwen3.5-4b.jsonl").records
    claude = request_body(ClaudeSettings("claude-haiku-5-5"), [], 5)
    assert claude["sample"] == 5 and "seed" not in claude and "max_tokens" not in claude


FAKE_TOOL = """#!{python}
import json, os, sys, uuid
args = sys.argv[1:]
if args == ["--version"]:
    print("2.1.337 (Claude Code)")
    sys.exit(0)
prompt = args[args.index("-p") + 1]
with open({log!r}, "a") as f:
    f.write(json.dumps({{"args": args, "env": sorted(os.environ), "cwd": os.getcwd()}}) + "\\n")
if "LIMIT" in prompt:
    print(json.dumps({{"is_error": True, "api_error_status": 429, "result": "rate limited"}}))
    sys.exit(1)
fork = "--fork-session" in args
session = str(uuid.uuid4()) if fork else args[args.index("--session-id") + 1]
print(json.dumps({{
    "is_error": False, "result": "seen" if fork else "first <answer>12.5</answer>",
    "stop_reason": "end_turn", "session_id": session,
    "usage": {{"input_tokens": 3, "output_tokens": 7,
              "output_tokens_details": {{"thinking_tokens": 2}}}},
    "modelUsage": {{"claude-haiku-5-5": {{"maxOutputTokens": 128000}}}},
}}))
"""


def fake_tool(tmp_path: Path) -> tuple[str, Path, Path]:
    log, tool = tmp_path / "calls.jsonl", tmp_path / "claude"
    tool.write_text(FAKE_TOOL.format(python=sys.executable, log=str(log)))
    tool.chmod(0o755)
    workdir = tmp_path / "calls"
    workdir.mkdir()
    return str(tool), workdir, log


def test_claude_review_resumes_the_session_of_its_first_turn(tmp_path):
    tool, workdir, log = fake_tool(tmp_path)
    complete = claude_completion(tool, workdir)
    settings = ClaudeSettings("claude-haiku-5-5")
    item = K6[0]
    first = complete(request_body(settings, prompts.fresh_conversation(item), 1))
    assert first["content"].startswith("first") and first["usage"]["completion_tokens"] == 7
    history = [
        *prompts.fresh_conversation(item),
        {"role": "assistant", "content": first["content"]},
        {"role": "user", "content": prompts.operator("review")},
    ]
    assert complete(request_body(settings, history, 2))["content"] == "seen"
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    session = calls[0]["args"][calls[0]["args"].index("--session-id") + 1]
    assert calls[1]["args"][calls[1]["args"].index("--resume") + 1] == session
    assert "--fork-session" in calls[1]["args"]
    for call in calls:
        # The fake tool is Python, which adds LC_CTYPE itself; macOS adds its text encoding.
        added = {"LC_CTYPE", "__CF_USER_TEXT_ENCODING"}
        assert set(call["env"]) - added == {"HOME", "USER", "LOGNAME", "PATH", "TERM"}
        assert Path(call["cwd"]).resolve() == workdir.resolve()
        assert call["args"][call["args"].index("--effort") + 1] == "low"
        assert call["args"][call["args"].index("--tools") + 1] == ""
        assert call["args"][call["args"].index("--system-prompt") + 1] == prompts.SYSTEM
    assert not list(workdir.iterdir())  # the session index is kept beside the working folder


def test_claude_stops_sending_after_a_rate_limit_error(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    tool, workdir, log = fake_tool(tmp_path)
    complete = claude_completion(tool, workdir)
    settings = ClaudeSettings("claude-haiku-5-5")
    with pytest.raises(RateLimitError):
        complete(
            request_body(
                settings,
                [{"role": "system", "content": "s"}, {"role": "user", "content": "LIMIT"}],
                1,
            )
        )
    with pytest.raises(RateLimitError):
        complete(request_body(settings, prompts.fresh_conversation(K6[0]), 1))
    assert len(log.read_text().splitlines()) == 1
    with pytest.raises(RuntimeError, match="version"):
        other = ClaudeSettings("claude-haiku-5-5", tool="9.9.9")
        claude_completion(tool, workdir)(request_body(other, [], 1))


def table(rows: dict) -> callable:
    """outcome_of for walk(): {(level, limit, phase): (right, cut)} -> 24 (right, cut) pairs."""

    def outcome_of(step):
        if (step.level, step.limit, step.phase) not in rows:
            return None
        right, cut = rows[step.level, step.limit, step.phase]
        return [(i < right, i >= 24 - cut) for i in range(24)]

    return outcome_of


def test_local_rule_takes_the_first_level_with_at_most_20_right():
    rows = {(3, 1200, "fresh"): (24, 0), (4, 1200, "fresh"): (20, 2)}
    _, step, decision = levels.walk("qwen3.5:9b", table(rows))
    assert step == levels.Step(4, 1200, "review") and decision == "pending"
    rows[4, 1200, "review"] = (12, 2)
    assert levels.walk("qwen3.5:9b", table(rows))[1:] == (None, "level 4, reply limit 1200")


def test_too_many_cut_replies_send_the_level_again_at_the_higher_limit():
    rows = {(3, 1200, "fresh"): (20, 3)}
    assert levels.walk("m", table(rows))[1] == levels.Step(3, 1600, "fresh")
    rows |= {(3, 1600, "fresh"): (22, 0), (4, 1600, "fresh"): (19, 1), (4, 1600, "review"): (9, 0)}
    log, _, decision = levels.walk("m", table(rows))
    assert decision == "level 4, reply limit 1600" and len(log) == 4
    rows = {(3, 1200, "fresh"): (18, 0), (3, 1200, "review"): (10, 3), (3, 1600, "fresh"): (17, 1)}
    rows[3, 1600, "review"] = (10, 3)
    assert levels.walk("m", table(rows))[2] == "limited by reply length"


def test_ceiling_for_local_and_claude_models():
    local = {(k, 1200, "fresh"): (21, 0) for k in levels.LOCAL_LEVELS}
    assert levels.walk("m", table(local))[2] == "ceiling"
    claude = {(k, None, "fresh"): (23, 0) for k in (3, 4, 6, 8, 10, 15, 20)}
    assert levels.walk("claude-opus-5-5", table(claude))[2] == "ceiling"
    claude[15, None, "fresh"] = (20, 0)
    log, step, decision = levels.walk("claude-opus-5-5", table(claude))
    assert decision == "level 15" and step is None and len(log) == 6


def test_pilot_reviews_are_the_requests_run_chains_sends(tmp_path):
    items, settings = K6[:3], Settings("m", max_tokens=1600)
    cache = Cache(tmp_path / "t.jsonl")
    reply = {"content": "<answer>50.0</answer>", "finish_reason": "stop", "usage": {}}
    run_requests(run.fresh_jobs(items, settings, 1), lambda body: reply, cache)
    sent = []
    run.run_chains(items, settings, ["review"], 1, 1, lambda b: sent.append(b) or reply, cache, 1)
    jobs = levels.review_jobs(items, settings, cache)
    assert [request_key(b) for b, _ in jobs] == [request_key(b) for b in sent]
    assert levels.outcomes(levels.Step(6, 1600, "review"), items, "m", cache) is not None


def test_unload_every_unloads_after_every_n_requests_it_sends():
    calls: list = []

    def complete(body: dict) -> dict:
        calls.append(body["n"])
        return {"n": body["n"]}

    send = run.unload_every(complete, 2, lambda: calls.append("unload"))
    assert [send({"n": i})["n"] for i in range(5)] == [0, 1, 2, 3, 4]
    assert calls == [0, 1, "unload", 2, 3, "unload", 4]
