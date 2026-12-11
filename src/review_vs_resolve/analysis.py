"""Statistics over scored trials: rates, intervals, heterogeneity, exact tests, chains, probes.

Everything here is a pure function of arrays, except `load_trials`, which scores the raw
transcripts. Items are the unit of analysis: each item weighs equally, and intervals come from
resampling items.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from math import comb, lcm
from pathlib import Path

import numpy as np

from review_vs_resolve.items import Item
from review_vs_resolve.scoring import TOLERANCE_PP, label, outcome, parse_answer


@dataclass(frozen=True)
class Trial:
    """One scored response. `sample` is the chain index for multi-round runs."""

    model: str
    phase: str  # fresh | seeded | probe | chain
    item: str
    state: str  # seeded state ("" for fresh and chain trials)
    op: str  # operator or probe ("" for fresh trials)
    sample: int
    round: int  # 0 for everything except chain rounds 1..R
    value: float | None
    outcome: str  # right | wrong | unparseable
    label: str  # right, a fallacy name, other, or unparseable
    cut: bool = False  # the reply stopped at the reply limit
    tokens: int | None = None  # generated tokens, as the server or tool reported them
    read: int | None = None  # prompt tokens, as the server or tool reported them
    seconds: float | None = None  # wall time of the call

    @property
    def right(self) -> bool:
        return self.outcome == "right"


def load_trials(
    results: Path, items: dict[str, Item], tolerance: float = TOLERANCE_PP
) -> list[Trial]:
    """Score every cached response in results/transcripts."""
    trials = []
    for path in sorted((results / "transcripts").glob("*.jsonl")):
        with open(path) as f:
            for line in f:
                record = json.loads(line)
                meta, item = record["meta"], items.get(record["meta"]["item"])
                if item is None:
                    continue
                value = parse_answer(record["response"]["content"])
                trials.append(
                    Trial(
                        model=record["request"]["model"],
                        phase=meta["phase"],
                        item=meta["item"],
                        state=meta.get("state", ""),
                        op=meta.get("op", ""),
                        sample=meta.get("chain", meta.get("sample", 0)),
                        round=meta.get("round", 0),
                        value=value,
                        outcome=outcome(value, item, tolerance),
                        label=label(value, item, tolerance),
                        cut=record["response"].get("finish_reason") in ("length", "max_tokens"),
                        tokens=record["response"].get("usage", {}).get("completion_tokens"),
                        read=record["response"].get("usage", {}).get("prompt_tokens"),
                        seconds=record.get("elapsed_s"),
                    )
                )
    return trials


def per_item(
    trials: list[Trial], ids: list[str], fn: Callable[[Trial], float] | None = None, **where: object
) -> np.ndarray:
    """Per-item mean of fn(trial) (default: right or not) over trials matching `where`."""
    fn = fn or (lambda t: float(t.right))
    sums, counts = dict.fromkeys(ids, 0.0), dict.fromkeys(ids, 0)
    for t in trials:
        if t.item in sums and all(getattr(t, k) == v for k, v in where.items()):
            sums[t.item] += fn(t)
            counts[t.item] += 1
    return np.array([sums[i] / counts[i] if counts[i] else np.nan for i in ids])


def bootstrap(
    stat: Callable[[np.ndarray], float], n_items: int, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """stat(item indices) on all items, with a 95% percentile interval over resampled items."""
    rng = np.random.default_rng(seed)
    point = stat(np.arange(n_items))
    boots = [stat(rng.integers(0, n_items, n_items)) for _ in range(n_boot)]
    low, high = np.nanpercentile(boots, [2.5, 97.5])
    return float(point), float(low), float(high)


def mean_ci(values: np.ndarray, **kwargs: int) -> tuple[float, float, float]:
    """Mean over items (NaNs skipped) with a bootstrap interval."""
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    return bootstrap(lambda idx: float(values[idx].mean()), len(values), **kwargs)


def binomial_test(k: int, n: int) -> float:
    """Two-sided exact binomial p that k of n is drawn at rate one half: twice the smaller tail."""
    tail = sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2**n if n else 1.0
    return min(1.0, 2 * tail)


def sign_flip_test(diffs: np.ndarray, n_flips: int = 10_000, seed: int = 0) -> float:
    """Two-sided p that paired per-item differences have mean zero: each item's sign is flipped
    at random, and p counts the flips whose mean is at least as far from zero as observed."""
    d = np.asarray(diffs, float)
    flips = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_flips, len(d)))
    extreme = np.abs(flips @ d) >= abs(d.sum()) - 1e-9
    return float((1 + extreme.sum()) / (1 + n_flips))


def unbiased_square(matrix: np.ndarray) -> np.ndarray:
    """Per-row unbiased estimate of p^2 from 0/1 samples (NaN = missing).

    The plug-in estimate p_hat^2 is too large by p(1-p)/K, which with a handful of samples would
    move a few points from the keep side of the net effect to its fix side. s(s-1)/(K(K-1)) is
    the share of ordered pairs of distinct samples that are both right, and is unbiased.
    """
    k = np.sum(~np.isnan(matrix), axis=1)
    s = np.nansum(matrix, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(k >= 2, s * (s - 1) / (k * (k - 1)), np.nan)


def net_effect(
    p: np.ndarray, keep: np.ndarray, fix: np.ndarray, p_sq: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Per-item gain in accuracy from one round, split into its keep and fix sides.

    net = (1-p) fix - p (1-keep) = p (keep - p) + (1-p) (fix - p). A second independent attempt
    has keep = fix = p and so net = 0: the operator beats solving again only if net > 0. The net
    is linear in each estimated rate; the split is not, so `p_sq` takes an unbiased estimate of
    p^2 when p comes from few samples.
    """
    p_sq = p**2 if p_sq is None else p_sq
    return {
        "net": (1 - p) * fix - p * (1 - keep),
        "keep_side": p * keep - p_sq,
        "fix_side": (1 - p) * fix - p + p_sq,
    }


def dispersion_test(
    outcomes: list[np.ndarray], n_perm: int = 1000, seed: int = 0, strata: int = 1
) -> tuple[float, float]:
    """Between-item variance of per-item rates, and its p-value against shuffled items.

    outcomes[i] holds item i's 0/1 results, arranged as `strata` equal blocks (for example one
    block per seeded state). Shuffling each block across items keeps every item's number of
    trials and every state's rate, but removes any real difference between items, so the
    shuffled variances show what binomial noise alone produces.

    Shuffles often give exactly the observed variance. The variances are compared in integers,
    scaled by (number of items * lcm of item sizes)^2, so that every tie counts as at least as
    spread.
    """
    rng = np.random.default_rng(seed)
    rows = [np.asarray(o, float) for o in outcomes if len(o)]
    blocks = [np.split(r, strata) for r in rows]
    flat = [np.concatenate([b[s] for b in blocks]) for s in range(strata)]
    cuts = [np.cumsum([len(b[s]) for b in blocks])[:-1] for s in range(strata)]
    sizes = [len(r) for r in rows]
    scale = lcm(*sizes)

    def spread(parts: list[np.ndarray]) -> int:
        per_stratum = [np.split(x, c) for x, c in zip(parts, cuts, strict=True)]
        wins = [int(sum(b.sum() for b in item)) for item in zip(*per_stratum, strict=True)]
        a = [w * (scale // n) for w, n in zip(wins, sizes, strict=True)]
        return len(a) * sum(x * x for x in a) - sum(a) ** 2

    observed = spread(flat)
    null = np.array([spread([rng.permutation(x) for x in flat]) for _ in range(n_perm)])
    variance = observed / (len(rows) * scale) ** 2
    return variance, float((1 + np.sum(null >= observed)) / (n_perm + 1))


def exact_stratified_test(strata: list[tuple[int, int, int, int]]) -> tuple[int, float, float]:
    """Exact test that the outcomes of a focus group are right as often as the rest of a stratum.

    Each stratum is (N, K, n, k): N outcomes, K of them right, n of them in the focus group and
    k of those right. If the focus outcomes are exchangeable with the others in their stratum, k
    is hypergeometric given N, K and n, so the total over strata is a sum of independent
    hypergeometric counts, and its distribution is their convolution. The weights are integers,
    so the tails are exact; with one stratum this is Fisher's exact test. Returns the observed
    total, its expectation, and the two-sided p-value: twice the smaller tail, at most 1.
    """
    weights, low = [1], 0
    for size, right, n, k in strata:
        lo, hi = max(0, n - (size - right)), min(n, right)
        if not lo <= k <= hi:
            raise ValueError(f"impossible stratum {(size, right, n, k)}")
        term = [comb(right, j) * comb(size - right, n - j) for j in range(lo, hi + 1)]
        total = [0] * (len(weights) + len(term) - 1)
        for i, a in enumerate(weights):
            for j, b in enumerate(term):
                total[i + j] += a * b
        weights, low = total, low + lo
    observed = sum(k for *_, k in strata)
    at = observed - low
    tail = min(sum(weights[: at + 1]), sum(weights[at:]))
    expected = sum(n * right / size for size, right, n, _ in strata)
    return observed, expected, min(1.0, 2 * tail / sum(weights))


def split_half(matrix: np.ndarray) -> float:
    """Spearman-Brown corrected correlation of per-item rates on even versus odd samples."""
    even, odd = np.nanmean(matrix[:, 0::2], 1), np.nanmean(matrix[:, 1::2], 1)
    r = float(np.corrcoef(even, odd)[0, 1])
    return 2 * r / (1 + r)


def shrink(successes: np.ndarray, trials: np.ndarray) -> np.ndarray:
    """Empirical-Bayes (beta-binomial, method of moments) estimates of per-item rates.

    Each item's rate is pulled towards the pooled mean by an amount set by how much the
    observed rates spread beyond binomial noise. With no excess spread every item gets the
    pooled mean, so noise alone can never create apparent heterogeneity.
    """
    successes, trials = np.asarray(successes, float), np.asarray(trials, float)
    mean = successes.sum() / trials.sum()
    excess = np.var(successes / trials) - np.mean(mean * (1 - mean) / trials)
    if excess <= 0 or mean in (0.0, 1.0):
        return np.full_like(successes, mean)
    strength = max(mean * (1 - mean) / excess - 1, 0.0)  # alpha + beta of the beta prior
    return (successes + strength * mean) / (trials + strength)


def chain_curve(start: np.ndarray, keep: np.ndarray, fix: np.ndarray, rounds: int) -> np.ndarray:
    """Expected accuracy by round of two-state chains: a_t = keep a_(t-1) + fix (1 - a_(t-1)).

    Inputs broadcast: scalars give the single pooled chain, arrays give one chain per item.
    The fixed point is fix / (fix + 1 - keep) and the gap to it shrinks by (keep - fix) per
    round (Yang et al., 2025).
    """
    curve = [np.asarray(start, float)]
    for _ in range(rounds):
        curve.append(keep * curve[-1] + fix * (1 - curve[-1]))
    return np.array(curve)


def chain_states(trials: list[Trial], model: str, op: str) -> dict[tuple[str, int], list[bool]]:
    """Right/not-right by round (0..R) for each (item, chain) of a model and operator."""
    fresh = {(t.item, t.sample): t.right for t in trials if t.model == model and t.phase == "fresh"}
    rounds: dict[tuple[str, int], dict[int, bool]] = {}
    for t in trials:
        if t.model == model and t.phase == "chain" and t.op == op:
            rounds.setdefault((t.item, t.sample), {})[t.round] = t.right
    out = {}
    for key, by_round in rounds.items():
        if key in fresh:
            out[key] = [fresh[key]] + [by_round[r] for r in sorted(by_round)]
    return out


def transitions(
    states: dict[tuple[str, int], list[bool]], step: int | None = None
) -> tuple[float, float]:
    """Pooled keep and fix from chain states, at one round step (1-based) or all steps."""
    kept = right = fixed = wrong = 0
    for seq in states.values():
        for t in range(1, len(seq)):
            if step is None or t == step:
                if seq[t - 1]:
                    right, kept = right + 1, kept + seq[t]
                else:
                    wrong, fixed = wrong + 1, fixed + seq[t]
    return kept / max(right, 1), fixed / max(wrong, 1)


@dataclass(frozen=True)
class ChainData:
    """Per-item arrays for the multi-round check, so items can be resampled together.

    observed: accuracy by round (items x R+1, averaged over each item's chains);
    start/kept/fixed: round-0 right and wrong counts and their round-1 outcomes;
    still: chains that never changed state; seeded_*: successes and trials on seeded states.
    """

    observed: np.ndarray
    start_right: np.ndarray
    kept: np.ndarray
    start_wrong: np.ndarray
    fixed: np.ndarray
    still: np.ndarray
    seeded_keep: np.ndarray
    seeded_keep_n: np.ndarray
    seeded_fix: np.ndarray
    seeded_fix_n: np.ndarray


def chain_data(trials: list[Trial], model: str, op: str, ids: list[str]) -> ChainData:
    states = chain_states(trials, model, op)
    rounds = max((len(s) for s in states.values()), default=1)
    by_item: dict[str, list[list[bool]]] = {i: [] for i in ids}
    for (item, _), seq in states.items():
        if len(seq) == rounds and item in by_item:
            by_item[item].append(seq)
    seqs = [np.array(by_item[i], float).reshape(-1, rounds) for i in ids]
    seeded = [t for t in trials if t.model == model and t.phase == "seeded" and t.op == op]

    def tally(correct_state: bool) -> tuple[np.ndarray, np.ndarray]:
        right, n = dict.fromkeys(ids, 0.0), dict.fromkeys(ids, 0.0)
        for t in seeded:
            if t.item in n and (t.state == "correct") == correct_state:
                right[t.item] += t.right
                n[t.item] += 1
        return np.array([right[i] for i in ids]), np.array([n[i] for i in ids])

    keep_s, keep_n = tally(True)
    fix_s, fix_n = tally(False)
    return ChainData(
        observed=np.array([s.mean(0) if len(s) else np.full(rounds, np.nan) for s in seqs]),
        start_right=np.array([s[:, 0].sum() for s in seqs]),
        kept=np.array([(s[:, 0] * s[:, 1]).sum() if rounds > 1 else 0 for s in seqs]),
        start_wrong=np.array([(1 - s[:, 0]).sum() for s in seqs]),
        fixed=np.array([((1 - s[:, 0]) * s[:, 1]).sum() if rounds > 1 else 0 for s in seqs]),
        still=np.array([(s.min(1) == s.max(1)).sum() for s in seqs]),
        seeded_keep=keep_s,
        seeded_keep_n=keep_n,
        seeded_fix=fix_s,
        seeded_fix_n=fix_n,
    )


def chain_predictions(d: ChainData, idx: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Observed accuracy by round against three two-state-chain predictions.

    A: one pooled chain with rates from round 1 of these chains (the published method; it fits
       round 1 by construction, so it is scored on rounds 2..R).
    B: one chain per item, rates from the seeded runs, shrunk by empirical Bayes.
    C: one pooled chain with the pooled seeded rates. B against C isolates item heterogeneity.
    """
    idx = np.arange(len(d.observed)) if idx is None else idx
    idx = idx[~np.isnan(d.observed[idx, 0]) & (d.seeded_keep_n[idx] > 0)]
    obs = d.observed[idx]
    rounds = obs.shape[1] - 1
    a0 = obs[:, 0]
    keep1 = d.kept[idx].sum() / max(d.start_right[idx].sum(), 1)
    fix1 = d.fixed[idx].sum() / max(d.start_wrong[idx].sum(), 1)
    keep_i = shrink(d.seeded_keep[idx], d.seeded_keep_n[idx])
    fix_i = shrink(d.seeded_fix[idx], d.seeded_fix_n[idx])
    keep_c = np.mean(d.seeded_keep[idx] / d.seeded_keep_n[idx])
    fix_c = np.mean(d.seeded_fix[idx] / d.seeded_fix_n[idx])
    out = {
        "observed": obs.mean(0),
        "A": chain_curve(a0.mean(), keep1, fix1, rounds),
        "B": chain_curve(a0, keep_i, fix_i, rounds).mean(1),
        "C": chain_curve(a0.mean(), keep_c, fix_c, rounds),
    }
    for name, first in (("A", 2), ("B", 1), ("C", 1)):
        out[f"rmse_{name}"] = np.sqrt(np.mean((out[name] - out["observed"])[first:] ** 2))
    chains = d.start_right[idx] + d.start_wrong[idx]
    expected = d.start_right[idx] * keep_c**rounds + d.start_wrong[idx] * (1 - fix_c) ** rounds
    out["still_observed"] = d.still[idx].sum() / chains.sum()
    out["still_pooled"] = expected.sum() / chains.sum()
    return out


def majority_of_three(
    values: list[float | None], truth_pct: float, tolerance: float = TOLERANCE_PP
) -> float:
    """Expected accuracy of a majority vote over three of the given attempts (all triples).

    Two answers agree if both are right or if they are within `tolerance` of each other. With
    no agreeing pair the vote is a three-way tie, broken at random.
    """

    def agree(a: float | None, b: float | None) -> bool:
        return a is not None and b is not None and abs(a - b) <= tolerance

    def right(v: float | None) -> bool:
        return v is not None and abs(v - truth_pct) <= tolerance

    scores = []
    for triple in combinations(values, 3):
        n_right = sum(map(right, triple))
        wrong = [v for v in triple if not right(v)]
        if n_right >= 2:
            scores.append(1.0)
        elif n_right == 1:
            scores.append(0.0 if agree(*wrong) else 1 / 3)
        else:
            scores.append(0.0)
    return float(np.mean(scores)) if scores else np.nan


def logit_shift(value: float | None, truth_pct: float) -> float:
    """Signed change in log-odds from the correct posterior to the given answer."""
    if value is None:
        return np.nan
    v = min(max(value, 0.1), 99.9) / 100
    p = truth_pct / 100
    return float(np.log(v / (1 - v)) - np.log(p / (1 - p)))
