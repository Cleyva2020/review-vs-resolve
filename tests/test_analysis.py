"""Known answers for the statistics: chain algebra, shrinkage, noise tests, voting."""

import numpy as np
import pytest

from review_vs_resolve.analysis import (
    chain_curve,
    dispersion_test,
    logit_shift,
    majority_of_three,
    mean_ci,
    net_effect,
    shrink,
    split_half,
    unbiased_square,
)


def test_chain_converges_to_its_fixed_point_at_rate_keep_minus_fix():
    keep, fix = 0.9, 0.3
    curve = chain_curve(0.2, keep, fix, rounds=40)
    fixed_point = fix / (fix + 1 - keep)
    assert curve[-1] == pytest.approx(fixed_point)
    gaps = curve - fixed_point
    assert np.allclose(gaps[1:6] / gaps[:5], keep - fix)


def test_per_item_chains_average_differently_from_the_pooled_chain():
    # Half the items never change state (keep=1, fix=0), half flip often: a mover-stayer mix.
    start = np.array([0.9, 0.9, 0.2, 0.2])
    keep, fix = np.array([1.0, 1.0, 0.3, 0.3]), np.array([0.0, 0.0, 0.9, 0.9])
    mixed = chain_curve(start, keep, fix, rounds=3).mean(1)
    pooled = chain_curve(start.mean(), keep.mean(), fix.mean(), rounds=3)
    assert mixed[0] == pooled[0]
    assert abs(mixed[1] - pooled[1]) > 0.2


def test_unbiased_square_removes_the_small_sample_bias():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 4000)
    matrix = (rng.random((4000, 4)) < p[:, None]).astype(float)
    matrix[0, 0] = np.nan  # a missing sample shrinks that row's K, not its estimate's mean
    plug_in = np.nanmean(matrix, axis=1) ** 2
    assert np.mean(plug_in) - np.mean(p**2) > 0.03
    assert abs(np.nanmean(unbiased_square(matrix)) - np.mean(p**2)) < 0.01
    assert np.isnan(unbiased_square(np.array([[1.0, np.nan]])))[0]


def test_net_effect_is_zero_on_the_diagonal_and_splits_into_two_sides():
    p = np.linspace(0.05, 0.95, 7)
    assert np.allclose(net_effect(p, p, p)["net"], 0)
    keep, fix = np.full(7, 0.9), np.full(7, 0.2)
    parts = net_effect(p, keep, fix)
    assert np.allclose(parts["net"], parts["keep_side"] + parts["fix_side"])


def test_shrinkage_pools_noise_and_keeps_real_differences():
    rng = np.random.default_rng(0)
    n = np.full(200, 4.0)
    same = rng.binomial(4, 0.6, 200).astype(float)
    assert np.ptp(shrink(same, n)) < 0.2 * np.ptp(same / n)  # noise is mostly pooled away
    split = np.where(np.arange(200) < 100, rng.binomial(4, 0.05, 200), rng.binomial(4, 0.95, 200))
    estimates = shrink(split.astype(float), n)
    assert estimates[:100].mean() < 0.25 and estimates[100:].mean() > 0.75


def test_dispersion_test_is_calibrated_under_the_binomial_null():
    rng = np.random.default_rng(1)
    pvalues = [
        dispersion_test([rng.binomial(1, 0.7, 4) for _ in range(60)], n_perm=200, seed=s)[1]
        for s in range(40)
    ]
    assert 0.02 <= np.mean(np.array(pvalues) < 0.05) <= 0.15  # about 5% false alarms
    rates = rng.uniform(0, 1, 60)
    real = [rng.binomial(1, r, 4) for r in rates]
    assert dispersion_test(real, n_perm=200)[1] < 0.01


def test_split_half_reliability_extremes():
    always = np.repeat([[1.0], [0.0]], 20, axis=0) * np.ones((40, 8))
    assert split_half(always) == pytest.approx(1.0)


def test_mean_ci_covers_the_mean():
    values = np.random.default_rng(2).normal(0.3, 0.1, 100)
    point, low, high = mean_ci(values)
    assert low < point < high and low < 0.3 < high


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([10.0, 10.0, 10.0], 1.0),
        ([50.0, 60.0, 70.0], 0.0),
        ([10.0, 50.0, 50.4], 0.0),  # the two wrong answers agree and outvote the right one
        ([10.0, 50.0, 70.0], 1 / 3),  # three-way tie, broken at random
        ([10.0, 10.5, None], 1.0),
        ([10.0, 50.0, 60.0, 10.0], 2 / 3),  # four triples: two with two right, two ties
    ],
)
def test_majority_of_three(values, expected):
    assert majority_of_three(values, truth_pct=10.0) == pytest.approx(expected)


def test_logit_shift_is_zero_for_the_right_answer():
    assert logit_shift(26.9, 26.9) == pytest.approx(0)
    assert logit_shift(60.0, 26.9) > 0 > logit_shift(10.0, 26.9)
    assert np.isnan(logit_shift(None, 26.9))
