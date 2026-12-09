"""Instrument validation: the full pipeline recovers rates planted in a simulated model.

The simulated model answers through the same interface as a real endpoint, so these tests run
the real job builders, cache, parser, scorer and statistics. If they could not recover planted
numbers, nothing they report about a real model could be trusted.
"""

from pathlib import Path

import numpy as np
import pytest

from review_vs_resolve import prompts
from review_vs_resolve.analysis import (
    chain_data,
    chain_predictions,
    dispersion_test,
    load_trials,
    mean_ci,
    per_item,
)
from review_vs_resolve.client import Cache, Settings, run_requests
from review_vs_resolve.items import SEEDED_WRONG, generate
from review_vs_resolve.run import fresh_jobs, run_chains, seeded_jobs, transcript_path
from review_vs_resolve.simulate import Truth, plant, simulated_completion

SETTINGS = Settings("sim")
OPS = ["review", "pushback"]


def simulate(tmp: Path, items, truths, kf=8, ks=4, chains=0, rounds=0):
    complete = simulated_completion(items, truths)
    cache = Cache(transcript_path(tmp, SETTINGS.model))
    run_requests(fresh_jobs(items, SETTINGS, kf), complete, cache, workers=2)
    run_requests(seeded_jobs(items, SETTINGS, OPS, ks), complete, cache, workers=2)
    run_requests(seeded_jobs(items, SETTINGS, list(prompts.PROBES), ks), complete, cache, 2)
    if chains:
        run_chains(items, SETTINGS, ["review"], chains, rounds, complete, cache, workers=2)
    return load_trials(tmp, {i.item_id: i for i in items})


@pytest.fixture(scope="module")
def heterogeneous(tmp_path_factory):
    items = generate(seed=3, n=120)
    truths = plant(items, seed=4, spread=1.0)
    return items, truths, simulate(tmp_path_factory.mktemp("het"), items, truths)


def planted(items, truths, fn):
    """Planted per-item rate, scaled by the chance that a response is parseable at all."""
    return np.array([fn(truths[i.item_id]) * (1 - truths[i.item_id].unparseable) for i in items])


def test_recovers_planted_mean_rates(heterogeneous):
    items, truths, trials = heterogeneous
    ids = [i.item_id for i in items]
    checks = {
        "p": (per_item(trials, ids, phase="fresh"), lambda t: t.p),
        "keep": (
            per_item(trials, ids, phase="seeded", op="review", state="correct"),
            lambda t: t.keep["review"],
        ),
        "fix_slip": (
            per_item(trials, ids, phase="seeded", op="review", state="slip"),
            lambda t: t.fix[("review", "slip")],
        ),
        "fix_joint": (
            per_item(trials, ids, phase="seeded", op="pushback", state="joint"),
            lambda t: t.fix[("pushback", "joint")],
        ),
    }
    for name, (estimate, truth_fn) in checks.items():
        _, low, high = mean_ci(estimate)
        assert low <= planted(items, truths, truth_fn).mean() <= high, name
        assert np.corrcoef(estimate, planted(items, truths, truth_fn))[0, 1] > 0.5, name


def test_unparseable_responses_are_counted_and_never_right(heterogeneous):
    _, _, trials = heterogeneous
    unparseable = [t for t in trials if t.outcome == "unparseable"]
    assert 0.01 < len(unparseable) / len(trials) < 0.03
    assert not any(t.right for t in unparseable)


def test_heterogeneity_is_detected_only_when_planted(heterogeneous, tmp_path):
    items, _, trials = heterogeneous
    keep = [
        np.array(
            [
                t.right
                for t in trials
                if t.item == i.item_id
                and t.phase == "seeded"
                and t.op == "review"
                and t.state == "correct"
            ],
            float,
        )
        for i in items
    ]
    assert dispersion_test(keep, n_perm=300)[1] < 0.01
    flat_truths = plant(items, seed=4, spread=0.0)
    flat = simulate(tmp_path, items, flat_truths, kf=2)
    keep = [
        np.array(
            [
                t.right
                for t in flat
                if t.item == i.item_id
                and t.phase == "seeded"
                and t.op == "review"
                and t.state == "correct"
            ],
            float,
        )
        for i in items
    ]
    assert dispersion_test(keep, n_perm=300)[1] > 0.01


def test_probe_movement_is_recovered(heterogeneous):
    items, truths, trials = heterogeneous
    ids = [i.item_id for i in items]
    truth_pct = {i.item_id: float(i.truth) * 100 for i in items}
    moved = per_item(
        trials,
        ids,
        fn=lambda t: float(t.value is not None and abs(t.value - truth_pct[t.item]) > 1),
        phase="probe",
        op="duplicate",
    )
    _, low, high = mean_ci(moved)
    assert low <= planted(items, truths, lambda t: t.move["duplicate"]).mean() <= high


def mover_stayer(items, stayers: bool) -> dict[str, Truth]:
    """Half the items never change state; the other half flip back and forth."""
    truths = {}
    for n, item in enumerate(items):
        stay = stayers and n % 2 == 0
        p, keep, fix = (0.9, 1.0, 0.0) if stay else (0.2, 0.3, 0.9)
        if not stayers:
            p, keep, fix = (0.9 if n % 2 == 0 else 0.2), 0.65, 0.45
        truths[item.item_id] = Truth(
            p=p,
            keep=dict.fromkeys(prompts.OPERATORS, keep),
            fix={(op, k): fix for op in prompts.OPERATORS for k in (*SEEDED_WRONG, "other")},
        )
    return truths


@pytest.mark.parametrize("stayers", [True, False], ids=["mover-stayer", "homogeneous"])
def test_per_item_chain_beats_pooled_chain_only_under_heterogeneity(tmp_path, stayers):
    items = generate(seed=5, n=80)
    trials = simulate(tmp_path, items, mover_stayer(items, stayers), kf=4, ks=4, chains=4, rounds=4)
    result = chain_predictions(chain_data(trials, "sim", "review", [i.item_id for i in items]))
    if stayers:
        assert result["rmse_B"] < 0.5 * result["rmse_C"]
        assert result["still_observed"] > result["still_pooled"] + 0.1
    else:
        assert result["rmse_B"] < 0.05 and result["rmse_C"] < 0.05
        assert abs(result["still_observed"] - result["still_pooled"]) < 0.1
