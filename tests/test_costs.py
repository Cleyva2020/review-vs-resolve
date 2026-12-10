"""Costs per call and ways to spend calls on one problem, on two hand-made problems whose
answer is 10%."""

from types import SimpleNamespace

import numpy as np
import pytest

from review_vs_resolve import analysis
from review_vs_resolve.costs import agreement, call_costs, first_batch_tokens, spending

# Problem a is worded "correctly passes over"; b is not.
ITEMS = {
    "a": SimpleNamespace(item_id="a", truth=0.1, scenario="assay", fa_format="spec"),
    "b": SimpleNamespace(item_id="b", truth=0.1, scenario="clinic", fa_format="rate"),
}


def call(phase, item, sample, value, read, written, seconds, cut=False, rnd=0):
    """A scored reply to a problem whose answer is 10%, with its usage."""
    right = "right" if value == 10 else "wrong"
    op = "review" if phase == "chain" else ""
    return analysis.Trial(
        "m", phase, item, "", op, sample, rnd, value, right, right, cut, written, read, seconds
    )


def two_problems() -> list[analysis.Trial]:
    """Problem a: fresh attempts right except 1 and 5 (both 50), one review right. Problem b:
    every fresh attempt wrong, both reviews right. One review is cut off."""
    a = [10, 50, 10, 10, 10, 50]
    return [
        *(call("fresh", "a", s, v, 100, 200, 1.0) for s, v in enumerate(a)),
        *(call("fresh", "b", s, 50, 100, 200, 1.0) for s in range(6)),
        call("chain", "a", 0, 10, 400, 300, 2.0, rnd=1),
        call("chain", "a", 1, 50, 400, 300, 2.0, cut=True, rnd=1),
        *(call("chain", "b", c, 10, 400, 300, 2.0, rnd=1) for c in range(2)),
    ]


def test_call_costs_are_means_per_call_and_missing_usage_is_nan():
    trials = two_problems()
    assert call_costs(trials, "m", phase="chain", round=1) == {
        "calls": 4,
        "read": 400.0,
        "written": 300.0,
        "seconds": 2.0,
        "cut": 1,
    }
    assert call_costs(trials, "m", phase="seeded") is None
    bare = call_costs([call("fresh", "a", 0, 10, None, None, None)], "m", phase="fresh")
    assert np.isnan(bare["read"]) and np.isnan(bare["seconds"])


def test_spending_sums_costs_and_pairs_votes_over_problems():
    s = spending(two_problems(), ITEMS, ["a", "b"], "m")
    w = s["ways"]
    # Per problem (a, b): first (0.5, 0), review (0.5, 1), new (0.75, 0), vote of the six: 16
    # of 20 triples hold two right answers and the other 4 two agreeing wrong ones (0.8, 0).
    assert [w[k]["right"][0] for k in ("first", "review", "new", "vote")] == [
        0.25,
        0.75,
        0.375,
        0.4,
    ]
    assert (w["review"]["calls"], w["review"]["read"], w["review"]["written"]) == (2, 500, 500)
    assert (w["new"]["calls"], w["new"]["read"], w["new"]["written"]) == (2, 200, 400)
    # Asking a third time: on a, 16 of 30 ordered pairs disagree (2.533 calls), on b none (2).
    assert w["ask"]["calls"] == pytest.approx(2.2667)
    assert (w["ask"]["read"], w["ask"]["written"], w["ask"]["right"][0]) == (226.67, 453.34, 0.4)
    assert (w["vote"]["calls"], w["vote"]["read"], w["vote"]["written"]) == (3, 300, 600)
    # A vote of the four new attempts is right on a (1.0) and wrong on b.
    diffs = {k: v["difference"][0] for k, v in s["paired"].items()}
    assert diffs == pytest.approx(
        {
            "vote_vs_review": -0.35,
            "vote_new_vs_review": -0.25,
            "vote_vs_new": 0.025,
            "vote_new_vs_new": 0.125,
        }
    )


def test_first_batch_tokens_need_both_review_rounds():
    trials = [
        call("fresh", "a", 0, 10, 100, 200, 1.0),
        call("chain", "a", 0, 10, 400, 300, 2.0, rnd=1),
    ]
    assert first_batch_tokens(trials, "m") is None
    trials.append(call("chain", "a", 0, 10, 600, 300, 2.0, rnd=2))
    assert first_batch_tokens(trials, "m") == {
        "read": {"review": 1100.0, "vote": 300.0},
        "written": {"review": 800.0, "vote": 600.0},
    }


def test_agreement_counts_ordered_pairs_within_each_problem():
    # a: 12 right-right and 2 wrong-wrong agreeing pairs of 30; b: all 30 agree, all wrong.
    assert agreement(two_problems(), ["a", "b"], "m") == {
        "agree": round((14 / 30 + 1) / 2, 4),
        "agreed_right": [12, 44],
    }
