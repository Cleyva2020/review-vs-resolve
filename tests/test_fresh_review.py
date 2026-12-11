"""Addendum 8's two tests: the requests are built from the committed second batch and test 1
exactly as registered, the contrasts and the reading rule give what hand-made replies call for,
and the report shows the section only once its replies exist."""

from pathlib import Path

import numpy as np

from review_vs_resolve import prompts, weak_review
from review_vs_resolve.client import Cache, request_key, seed_for
from review_vs_resolve.fresh_review_analysis import (
    contrasts,
    first_difference,
    fresh_review,
    reading,
    shares,
    verdict,
)
from review_vs_resolve.fresh_review_report import section
from review_vs_resolve.run import transcript_path
from review_vs_resolve.simulate import simulated_completion
from review_vs_resolve.weak_review import MODEL, groups, start_problems, wrong_starts
from review_vs_resolve.weak_review_analysis import Reply
from review_vs_resolve.weak_review_analysis import weak_review as weak_analysis
from test_weak_review import fake_results, planted

BATCH = Path("results/batch2")


def test_the_fresh_attempts_are_the_fresh_request_with_and_without_the_system_message():
    problems, plan = start_problems(wrong_starts(BATCH)), groups("fresh", BATCH)
    assert len(problems) == 32 and [len(g) for g in plan] == [8] * 32
    old = {seed_for(p.item_id, c) for p in problems for c in range(6)}
    for item, jobs in zip(problems, plan, strict=True):
        sent, arms = prompts.fresh_conversation(item), {"with": [], "without": []}
        for body, meta in jobs:
            arms[meta["arm"]].append(body)
            assert body["max_tokens"] == 3000
            assert body["seed"] == seed_for(item.item_id, "fresh", meta["sample"])
            assert body["seed"] not in old  # new draws, not the second batch's
        assert all(b["messages"] == sent for b in arms["with"])
        assert all(b["messages"] == sent[1:] for b in arms["without"])
        assert [b["seed"] for b in arms["with"]] == [b["seed"] for b in arms["without"]]


def test_the_replay_sends_again_exactly_what_the_second_batch_and_test_1_sent():
    plan = groups("replay", BATCH)
    second = Cache(transcript_path(BATCH, MODEL)).records
    test1 = Cache(transcript_path(BATCH / "no-system", MODEL)).records
    assert [len(g) for g in plan] == [3] * 35
    for (i, _), (ii, _), (iii, _) in plan:
        assert request_key(i) in second and i["max_tokens"] == 1200
        meta = test1[request_key(iii)]["meta"]
        assert (meta["arm"], meta["sample"]) == ("with", 0)
        assert ii == {**iii, "max_tokens": 1200} and iii["max_tokens"] == 3000
        assert i["messages"] == iii["messages"]
    assert len({request_key(b) for g in plan for b, _ in g}) == 105


def replies(item: str, chain: int, arm: str, right: str, cut: str = "") -> list[Reply]:
    """Hand-made replies: right and cut are strings of 1s and 0s, one per seed index."""
    cut = cut or "0" * len(right)
    return [
        Reply(item, chain, arm, s, None, r == "1", c == "1", 100, 50)
        for s, (r, c) in enumerate(zip(right, cut, strict=True))
    ]


def arms(item: str, chain: int, with_: str, without: str, cut: tuple = ("", "")) -> dict:
    return {
        "with": replies(item, chain, "with", with_, cut[0]),
        "without": replies(item, chain, "without", without, cut[1]),
    }


def hand_made(cut_a: str = "", cut_c: str = "") -> tuple[dict, dict, list[str]]:
    """Three problems; problem a has two conversations."""
    convs = {
        ("a", 0): arms("a", 0, "1000", "1110", (cut_a, "")),
        ("a", 1): arms("a", 1, "1100", "1111"),
        ("b", 0): arms("b", 0, "0000", "1100"),
        ("c", 0): arms("c", 0, "1111", "1111"),
    }
    fresh = {
        "a": arms("a", 0, "1100", "1110"),
        "b": arms("b", 0, "1000", "1100"),
        "c": arms("c", 0, "1110", "1111", ("", cut_c)),
    }
    return convs, fresh, ["a", "b", "c"]


def test_each_problem_enters_once_with_its_two_conversations_averaged():
    convs, fresh, ids = hand_made()
    sh = shares(convs, fresh, ids)
    assert list(sh["review with"]) == [0.375, 0.0, 1.0]
    assert list(sh["review without"]) == [0.875, 0.5, 1.0]
    d = contrasts(sh)
    assert list(d["p15"]) == [0.25, 0.25, -0.25]
    assert list(d["p16"]) == [-0.125, -0.25, 0.25]
    assert list(d["p17"]) == [0.125, 0.0, 0.0]


def test_cut_off_replies_left_out_average_each_conversation_and_drop_empty_arms():
    convs, fresh, ids = hand_made(cut_a="1000", cut_c="1111")
    sh = shares(convs, fresh, ids, drop_cut=True)
    assert sh["review with"][0] == 0.25  # (0 of 3 + 2 of 4) / 2, not 2 of 7
    assert np.isnan(sh["fresh without"][2])
    d = contrasts(sh)
    assert np.isnan(d["p15"][2]) and np.isnan(d["p17"][2]) and not np.isnan(d["p16"][2])


def test_each_prediction_is_decided_by_where_its_interval_lies_against_zero():
    assert verdict([0.1, 0.02, 0.2], 1) == "confirmed"
    assert verdict([-0.1, -0.2, -0.01], 1) == "refuted"
    assert verdict([0.0, -0.1, 0.1], 1) == "inconclusive"
    assert verdict([-0.1, -0.2, -0.01], -1) == "confirmed"
    assert verdict([0.1, 0.02, 0.2], -1) == "refuted"
    assert verdict([0.0, 0.0, 0.0], -1) == "inconclusive"


def test_replies_differ_where_their_first_character_differs():
    assert first_difference("abc", "abc") is None
    assert first_difference("abc", "abd") == 2
    assert first_difference("abc", "abcdef") == 3
    assert first_difference("abc", "abcdef", shorter=True) is None
    assert first_difference("abx", "abcdef", shorter=True) == 2


def parts(i: int, right: int, limit: int, sessions: int) -> dict:
    """Replay parts with i, limit (ii against iii) and sessions (iii) replies of 35 agreeing."""

    def p(same: int, r: int = 20) -> dict:
        return {"replies": 35, "same": same, "first_difference": [], "right": r, "stored_right": 12}

    return {"i": p(i, right), "ii": p(0), "ii_vs_iii": p(limit), "iii": p(sessions)}


def test_the_reading_rule_as_registered():
    ok = reading(parts(35, 12, 35, 35), 35, 35)
    assert ok["second_batch"] == "reproduced" and ok["decide"] and ok["pool"] and ok["need"] == 32
    other = reading(parts(31, 17, 35, 35), 35, 35)
    assert other["second_batch"] == "not reproduced" and other["decide"] and not other["pool"]
    assert reading(parts(31, 16, 35, 35), 35, 35)["second_batch"] == "same outcome"
    limit = reading(parts(32, 12, 31, 32), 35, 35)
    assert not limit["limit_same"] and limit["decide"] and not limit["pool"]
    assert not reading(parts(35, 12, 35, 31), 35, 35)["decide"]
    assert reading(parts(35, 12, 35, 35), 34, 35) == {
        "complete": False,
        "decide": False,
        "pool": False,
    }


def send(monkeypatch, tmp: Path, items, truths, test: str, every: int, unloads: list) -> None:
    """Run the command line with --send against the simulated model instead of a server."""
    monkeypatch.setattr(
        weak_review, "http_completion", lambda url: simulated_completion(items, truths)
    )
    monkeypatch.setattr(weak_review, "record_model_info", lambda *a: None)
    monkeypatch.setattr(weak_review, "ollama_unload", lambda url, model: unloads.append(model))
    batch = str(tmp / "batch2")
    weak_review.main([test, "--batch", batch, "--send", "--unload-every", str(every)])


def test_a_replay_that_reproduces_lets_p15_to_p17_be_decided(tmp_path, monkeypatch):
    truths_of = lambda items: planted(items, p=0.6, fix_other=0.1, fix_slip=0.9)  # noqa: E731
    results, items = fake_results(tmp_path, truths_of)
    truths, unloads = truths_of(items), []
    send(monkeypatch, results, items, truths, "no-system", 2, [])
    assert fresh_review(results) is None and section({}) == ""
    send(monkeypatch, results, items, truths, "replay", 1, unloads)
    send(monkeypatch, results, items, truths, "fresh", 2, [])
    assert len(unloads) == sum(map(len, groups("replay", results / "batch2")))
    s = fresh_review(results)
    r, t = s["replay"], s["two_by_two"]
    n = r["conversations"][0]
    assert n == r["conversations"][1] > 20
    assert all(p["same"] == n for p in r["parts"].values())
    assert r["reading"]["decide"] and r["reading"]["pool"] and "pooled_with" in s
    assert t["problems"][0] == t["problems"][1]
    assert t["p15"]["value"] == [0.0, 0.0, 0.0]  # the simulation ignores the system message
    assert t["p16"]["verdict"] == "confirmed" and t["p17"]["verdict"] == "refuted"
    text = section({"fresh_review": s, "weak_review": weak_analysis(results)})
    for line in ("P15: inconclusive", "P16: confirmed", "P17: refuted", "five seed sets"):
        assert line in text
    assert "not decided" not in text and "not reproduced" not in text


def test_a_replay_that_differs_leaves_p15_to_p17_not_decided(tmp_path, monkeypatch):
    truths_of = lambda items: planted(items, p=0.6, fix_other=0.1, fix_slip=0.9)  # noqa: E731
    results, items = fake_results(tmp_path, truths_of, n=40)
    send(monkeypatch, results, items, truths_of(items), "no-system", 2, [])
    other = planted(items, p=0.6, fix_other=0.9, fix_slip=0.9)  # another "session"
    send(monkeypatch, results, items, other, "replay", 1, [])
    send(monkeypatch, results, items, other, "fresh", 2, [])
    s = fresh_review(results)
    rule = s["replay"]["reading"]
    assert rule["complete"] and not rule["decide"] and rule["second_batch"] != "reproduced"
    assert all(s["two_by_two"][p]["verdict"] == "not decided" for p in ("p15", "p16", "p17"))
    assert "pooled_with" not in s
    text = section({"fresh_review": s, "weak_review": weak_analysis(results)})
    assert text.index("P15 to P17 are not decided") < text.index("### Test 4")
    assert "Within test 3" in text and "P16:" not in text


def test_counting_the_new_tests_sends_nothing(tmp_path, capsys):
    results, _ = fake_results(tmp_path, lambda items: planted(items, 0.6, 0.1, 0.9), n=20)
    for test in ("fresh", "replay"):
        weak_review.main([test, "--batch", str(results / "batch2")])
        assert "nothing was sent" in capsys.readouterr().out
        assert not (results / "batch2" / test).exists()
