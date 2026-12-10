"""The second-batch analysis (P8) on a simulated model: it finds a planted review deficit, leaves
out problems without all eight replies, and rejects equal rates no more often than nominal."""

import random

import numpy as np
import pytest

from review_vs_resolve import analysis, prompts
from review_vs_resolve.client import Cache, Settings, run_requests
from review_vs_resolve.items import SEEDED_WRONG, generate
from review_vs_resolve.run import fresh_jobs, run_chains, transcript_path
from review_vs_resolve.second_batch import after_runs, analyse, cut_off, review_fates, section
from review_vs_resolve.simulate import Truth, simulated_completion
from review_vs_resolve.summary import exact_test
from review_vs_resolve.tables import fmt_p, p_is
from review_vs_resolve.verdicts import p8_verdict
from test_costs import ITEMS, two_problems

SETTINGS = Settings("sim")
NULL_BATCHES = 200


def planted(items, gap: float, seed: int) -> dict[str, Truth]:
    """Fresh attempts right with probability p, review after a wrong answer with p - gap."""
    rng = random.Random(seed)
    truths = {}
    for item in items:
        p = rng.uniform(0.3, 0.95)
        kinds = (*SEEDED_WRONG, "other")
        fix = {(op, k): max(0.0, p - gap) for op in prompts.OPERATORS for k in kinds}
        truths[item.item_id] = Truth(p, dict.fromkeys(prompts.OPERATORS, p), fix, unparseable=0.02)
    return truths


def batch(tmp, items, truths, offset: int = 0, chained: int | None = None):
    """The addendum-4 protocol: six fresh attempts, then a review round after the first two (on
    the first `chained` problems only, as if the run had stopped). `offset` shifts every seed,
    for independent batches of the same problems."""
    simulated = simulated_completion(items, truths)
    cache = Cache(transcript_path(tmp, SETTINGS.model))

    def complete(body: dict) -> dict:
        return simulated({**body, "seed": body["seed"] + offset})

    run_requests(fresh_jobs(items, SETTINGS, 6), complete, cache)
    run_chains(items[:chained], SETTINGS, ["review"], 2, 1, complete, cache, workers=1)
    by_id = {i.item_id: i for i in items}
    return analysis.load_trials(tmp, by_id), by_id


def test_a_planted_review_deficit_is_found_and_incomplete_problems_are_left_out(tmp_path):
    items = generate(seed=21, n=80)
    truths = planted(items, gap=0.35, seed=1)
    earlier = generate(seed=22, n=20)
    first = batch(tmp_path / "first", earlier, planted(earlier, gap=0.35, seed=2))
    second = batch(tmp_path / "second", items, truths, chained=70)

    s = analyse(first, second, model="sim") | after_runs(first, second, model="sim")

    assert (s["problems"], s["complete"]) == (80, 70)
    assert s["p8"]["verdict"] == "confirmed"
    assert s["p8"]["right"][0] < s["p8"]["expected"]
    pooled = s["pooled"]["own_fix_vs_new"]
    assert pooled["problems"] > s["p8"]["problems"]
    # The planted difference, weighted by each problem's wrong first answers, is recovered.
    wrong = {i.item_id: 0 for i in items[:70]}
    for t in second[0]:
        if t.phase == "fresh" and t.sample < 2 and t.item in wrong:
            wrong[t.item] += not t.right
    gap = sum(w * -min(truths[i].p, 0.35) * 0.98 for i, w in wrong.items()) / sum(wrong.values())
    assert s["difference"][1] <= gap <= s["difference"][2]
    report = section({"second_batch": s})
    assert "**P8: confirmed.**" in report and "| both batches (descriptive) |" in report
    assert "0.000" not in report and "\nBoth batches, by wording (descriptive):" in report
    assert "| a `review` round | 140 |" in report and "| first answer, then ask again;" in report
    assert "### What a call costs" not in section({"second_batch": analyse(first, second, "sim")})


def test_equal_rates_are_not_rejected_more_often_than_the_nominal_rate(tmp_path):
    items = generate(seed=23, n=40)
    truths = planted(items, gap=0.0, seed=3)
    rejected = 0
    for r in range(NULL_BATCHES):
        s = analyse(([], {}), batch(tmp_path / str(r), items, truths, offset=1_000_003 * r), "sim")
        rejected += s["p8"]["p"] < 0.05
    # At most 5% in expectation; the bound adds three binomial standard deviations.
    assert rejected <= 0.05 * NULL_BATCHES + 3 * (NULL_BATCHES * 0.05 * 0.95) ** 0.5


@pytest.mark.parametrize(
    ("right", "expected", "p", "verdict"),
    [(3, 6.5, 0.01, "confirmed"), (3, 6.5, 0.2, "inconclusive"), (7, 6.5, 0.01, "refuted")],
)
def test_p8_verdict_needs_both_the_direction_and_p(right, expected, p, verdict):
    assert p8_verdict({"right": [right, 10], "expected": expected, "p": p}) == verdict
    assert p8_verdict({"right": [0, 0], "expected": 0.0, "p": 1.0}) == "not tested"


@pytest.mark.parametrize(
    ("p", "cell", "prose"),
    [
        (0.0, "< 0.001", "p < 0.001"),
        (0.0009, "< 0.001", "p < 0.001"),
        (0.001, "0.001", "p = 0.001"),
        (0.0501, "0.050", "p = 0.050"),
        (0.12, "0.12", "p = 0.12"),
    ],
)
def test_a_p_value_is_never_printed_as_zero(p, cell, prose):
    assert (fmt_p(p), p_is(p)) == (cell, prose)


def test_cut_off_replies_are_counted_by_kind():
    def trial(phase, sample, right, cut, op=""):
        outcome = "right" if right else "wrong"
        return analysis.Trial(
            "m", phase, "i", "", op, sample, int(phase == "chain"), None, outcome, outcome, cut
        )

    trials = [
        trial("fresh", 0, False, False),
        trial("fresh", 1, True, False),
        trial("fresh", 2, False, True),
        trial("chain", 0, False, True, "review"),
        trial("chain", 1, False, True, "review"),
    ]
    assert cut_off(trials, "m") == {"fresh": 1, "review_after_wrong": 1, "review_after_right": 1}


def test_sign_flip_p_is_one_at_zero_and_near_exact_for_ten_equal_gains():
    assert analysis.sign_flip_test(np.zeros(5)) == 1.0
    assert analysis.sign_flip_test(np.ones(10)) == pytest.approx(2 / 1024, abs=0.002)


def test_exact_test_counts_the_other_outcomes_on_shared_problems_only():
    out = exact_test({"a": [True, False]}, {"a": [True, True, False], "b": [True]})
    assert out["other_right"] == [2, 3]


@pytest.mark.parametrize(
    ("k", "n", "p"), [(0, 4, 2 / 16), (2, 4, 1.0), (0, 0, 1.0), (12, 18, 0.2379)]
)
def test_binomial_test_is_twice_the_smaller_tail(k, n, p):
    assert analysis.binomial_test(k, n) == pytest.approx(p, abs=1e-4)


def test_review_fates_and_the_comparisons_added_after_the_runs():
    trials = two_problems()
    # a: right first answer kept; wrong first answer (50) handed back as 50, cut off. b: two
    # wrong first answers, both fixed.
    assert review_fates(trials, "m") == {
        "right": {"kept": 1, "changed": 0, "no_answer": 0},
        "wrong": {"fixed": 2, "repeated": 1, "other_wrong": 0, "no_answer": 0},
    }
    s = after_runs(([], {}), (trials, ITEMS), model="m")
    assert s["fixed_broken"] == [2, 0, 0.5]
    assert s["review_minus_new"][0] == 0.375  # (0.5 - 0.75 + 1 - 0) / 2
    assert s["p8_without_cut_reviews"]["right"] == [2, 2]
    by_wording = s["own_fix_vs_new_by_wording"]
    assert (by_wording["passes_over"]["right"], by_wording["other"]["right"]) == ([0, 1], [2, 2])
    assert s["first_batch_tokens"] is None
