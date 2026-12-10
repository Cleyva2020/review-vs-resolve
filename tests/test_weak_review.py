"""Addendum 6's two tests: the requests are built from the committed second batch exactly as
registered, and the analysis recovers what a simulated model was planted with."""

import json
from fractions import Fraction
from pathlib import Path

import pytest

from review_vs_resolve import prompts, weak_review
from review_vs_resolve.client import Cache, Settings, request_key, run_requests, seed_for
from review_vs_resolve.items import SEEDED_WRONG, Item, generate, misread, posterior
from review_vs_resolve.prompts import num
from review_vs_resolve.run import fresh_jobs, run_chains, transcript_path
from review_vs_resolve.scoring import parse_answer
from review_vs_resolve.simulate import Truth, simulated_completion
from review_vs_resolve.weak_review import (
    MODEL,
    Start,
    carries,
    groups,
    kind_problems,
    review_messages,
    wrong_starts,
)
from review_vs_resolve.weak_review_analysis import (
    own_kind,
    p14_verdict,
)
from review_vs_resolve.weak_review_analysis import (
    weak_review as analyse,
)
from review_vs_resolve.weak_review_report import section

BATCH = Path("results/batch2")
CELLS = (("neg", "rate"), ("neg", "spec"), ("two", "spec"))


def test_the_misread_problem_reads_the_not_h_rate_as_the_opposite_results_rate():
    for item in generate(seed=41, n=24):
        b, h, fa, wrong = item.base, item.hit, item.fa, misread(item)
        expected = {
            "pos": posterior(b, h, 1 - fa),
            "neg": posterior(b, 1 - h, fa),
            "two": posterior(b, h * h, (1 - fa) ** 2),
        }[item.evidence]
        assert wrong.truth == expected
        assert misread(wrong) == item
    several = generate(seed=42, n=2, cells=(("k6", "rate"),))[0]
    with pytest.raises(ValueError):
        misread(several)


def test_the_misread_solution_states_the_misreading_and_computes_correctly_from_it():
    for item in generate(seed=43, n=12, cells=CELLS):
        text, right = prompts.misread_solution(item), prompts.solution(item, "correct")
        assert text.splitlines()[:3] == right.splitlines()[:3]
        stated = num(1 - item.fa) if item.fa_format == "spec" else num(item.fa)
        if item.fa_format == "spec":
            assert f"P(+ | not H) = {stated}." in text
        else:
            assert f"P(- | not H) = {stated}, so P(+ | not H) = 1 - {stated} =" in text
        assert parse_answer(text) == round(float(misread(item).truth) * 100, 1)


def test_the_second_batch_gives_35_conversations_whose_requests_rebuild_exactly():
    starts = wrong_starts(BATCH)
    assert len(starts) == 35 and len({s.item.item_id for s in starts}) == 32
    plan = groups("no-system", BATCH)
    assert [len(g) for g in plan] == [8] * 35
    for start, jobs in zip(starts, plan, strict=True):
        sent = review_messages(start.item, start.first)
        arms = {meta["arm"]: [] for _, meta in jobs}
        for body, meta in jobs:
            arms[meta["arm"]].append(body)
            assert body["max_tokens"] == 3000
            assert body["seed"] == seed_for(
                start.item.item_id, "no-system", start.chain, meta["sample"]
            )
        assert all(b["messages"] == sent for b in arms["with"])
        assert all(b["messages"] == sent[1:] for b in arms["without"])
        assert sent[0]["role"] == "system" and sent[1]["role"] == "user"
        assert [b["seed"] for b in arms["with"]] == [b["seed"] for b in arms["without"]]


def test_the_error_kind_test_shows_its_solutions_as_the_first_batch_showed_its_own():
    starts = wrong_starts(BATCH)
    problems, plan = kind_problems(starts), groups("error-kind", BATCH)
    assert len(problems) == 32 and [len(g) for g in plan] == [8] * 32
    for jobs in plan:
        for state in ("own-kind", "slip"):
            assert [m["sample"] for _, m in jobs if m["state"] == state] == [0, 1, 2, 3]
    for item, jobs in zip(problems, plan, strict=True):
        assert abs(misread(item).truth - item.truth) >= Fraction(3, 100)
        for body, meta in jobs:
            state, s = meta["state"], meta["sample"]
            assert body["max_tokens"] == 1200
            assert body["seed"] == seed_for(item.item_id, state, "review", s)
            if state == "slip":
                review = prompts.operator("review")
                assert body["messages"] == prompts.seeded_conversation(item, "slip", review)
            else:
                assert body["messages"][2]["content"] == prompts.misread_solution(item)
    mine = [s for s in starts if own_kind(parse_answer(s.first), s.item)]
    assert len(mine) == 19 and len({s.item.item_id for s in mine}) == 17
    assert sum(item.slip_product > 1 for item in problems) == 8  # slips with P(E) above 1


def test_a_problem_whose_seeded_answer_is_too_close_to_the_right_one_is_not_sent():
    item = Item(
        "close", "sensor", "neg", "rate", Fraction(1, 100), Fraction(9, 10), Fraction(45, 100),
        20, True,
    )  # fmt: skip
    assert abs(misread(item).truth - item.truth) < Fraction(3, 100)
    assert not carries(item)
    assert kind_problems([Start(item, 0, "<answer>1.0</answer>")]) == []


def planted(items: list[Item], p: float, fix_other: float, fix_slip: float) -> dict:
    """Fresh attempts right with probability p; a review of a wrong answer right with fix_slip
    after the planted slip and fix_other after anything else (the model's own wrong answers and
    the misread solution); a wrong answer not fixed is handed back."""
    fix = {
        (op, kind): fix_slip if kind == "slip" else fix_other
        for op in prompts.OPERATORS
        for kind in (*SEEDED_WRONG, "other")
    }
    return {i.item_id: Truth(p, dict.fromkeys(prompts.OPERATORS, 0.95), fix) for i in items}


def fake_results(tmp: Path, truths_of, n: int = 60) -> tuple[Path, list[Item]]:
    """A second batch of a simulated model under tmp/batch2: six fresh attempts and one review
    round after the first two, on n problems."""
    items = generate(seed=44, n=n, cells=CELLS)
    batch = tmp / "batch2"
    batch.mkdir(parents=True)
    (batch / "items.json").write_text(json.dumps([i.to_json() for i in items]))
    complete, cache = (
        simulated_completion(items, truths_of(items)),
        Cache(transcript_path(batch, MODEL)),
    )
    run_requests(fresh_jobs(items, Settings(MODEL), 6), complete, cache)
    run_chains(items, Settings(MODEL), ["review"], 2, 1, complete, cache, workers=1)
    return tmp, items


def send(monkeypatch, tmp: Path, items, truths, test: str, unloads: list) -> None:
    """Run the command line with --send against the simulated model instead of a server."""
    monkeypatch.setattr(
        weak_review, "http_completion", lambda url: simulated_completion(items, truths)
    )
    monkeypatch.setattr(weak_review, "record_model_info", lambda *a: None)
    monkeypatch.setattr(weak_review, "ollama_unload", lambda url, model: unloads.append(model))
    weak_review.main([test, "--batch", str(tmp / "batch2"), "--send", "--unload-every", "2"])


def test_both_tests_recover_a_planted_weak_review_on_a_simulated_model(tmp_path, monkeypatch):
    truths_of = lambda items: planted(items, p=0.6, fix_other=0.1, fix_slip=0.9)  # noqa: E731
    results, items = fake_results(tmp_path, truths_of)
    unloads: list[str] = []
    for test in ("no-system", "error-kind"):
        send(monkeypatch, results, items, truths_of(items), test, unloads)
    plan = sum(len(g) for t in ("no-system", "error-kind") for g in groups(t, results / "batch2"))
    assert len(unloads) == plan // 2
    s = analyse(results)
    a, b = s["no_system"], s["error_kind"]
    assert a["conversations"][0] == a["conversations"][1] > 20
    assert a["p12"]["verdict"] == "confirmed" and a["p13"]["verdict"] == "confirmed"
    assert a["difference"] == [0.0, 0.0, 0.0]  # same seeds, and the simulation ignores the system
    assert (
        a["arms"]["with"]["replies"] == a["arms"]["without"]["replies"] == 4 * a["conversations"][0]
    )
    assert b["problems"][0] == b["problems"][1] and b["p14"]["verdict"] == "confirmed"
    assert b["p14"]["gap"] > 0.5 and b["p14"]["g"][2] < 0.5
    assert 0 < b["slip_in_range"]["problems"] < b["problems"][0]
    text = section({"weak_review": s})
    for verdict in ("P12: confirmed", "P13: confirmed", "P14: confirmed"):
        assert verdict in text


def test_a_planted_error_fixed_as_rarely_as_the_models_own_leaves_p14_untestable(
    tmp_path, monkeypatch
):
    truths_of = lambda items: planted(items, p=0.6, fix_other=0.2, fix_slip=0.2)  # noqa: E731
    results, items = fake_results(tmp_path, truths_of, n=30)
    send(monkeypatch, results, items, truths_of(items), "error-kind", [])
    assert analyse(results)["error_kind"]["p14"]["verdict"] == "untestable"


def test_p14_is_decided_by_where_the_interval_lies_against_one_half():
    assert p14_verdict(0.2, [0.0, -0.3, 0.3]) == "untestable"
    assert p14_verdict(0.5, [0.1, -0.2, 0.45]) == "confirmed"
    assert p14_verdict(0.5, [0.8, 0.55, 1.1]) == "refuted"
    assert p14_verdict(0.5, [0.4, 0.1, 0.7]) == "inconclusive"
    assert p14_verdict(float("nan"), [0.4, 0.1, 0.7]) == "not tested"


def test_a_test_without_complete_conversations_reports_only_its_count(tmp_path, monkeypatch):
    truths_of = lambda items: planted(items, p=0.6, fix_other=0.1, fix_slip=0.9)  # noqa: E731
    results, items = fake_results(tmp_path, truths_of, n=20)
    first = groups("no-system", results / "batch2")[0][:4]  # the `with` replies of one conversation
    cache = Cache(transcript_path(results / "batch2" / "no-system", MODEL))
    run_requests(first, simulated_completion(items, truths_of(items)), cache)
    s = analyse(results)["no_system"]
    assert s["conversations"][0] == 0 and "p12" not in s
    assert "0 of" in section({"weak_review": {"no_system": s}})


def test_counting_what_is_missing_sends_nothing_and_writes_nothing(tmp_path, capsys):
    results, _ = fake_results(tmp_path, lambda items: planted(items, 0.6, 0.1, 0.9), n=20)
    weak_review.main(["error-kind", "--batch", str(results / "batch2")])
    assert "nothing was sent" in capsys.readouterr().out
    assert not (results / "batch2" / "error-kind").exists()
    plan = groups("error-kind", results / "batch2")
    assert all(request_key(body) for jobs in plan for body, _ in jobs)
