"""Recount the registered results from the raw transcripts.

This is a second implementation of the numbers that `make reproduce` derives with the
`review_vs_resolve` package, and it shares no code with that package. It reads the problems and
transcripts in results/, scores every reply again, recomputes each registered quantity from its
definition in PREDICTIONS.md, prints it beside the value stored in results/summary.json (or, for
the verdicts of P1 to P7, in the verdict table of results/report.md), and exits with status 1 on
any mismatch.

Conventions, where this script's method differs from the package's or the registered text leaves
a choice open:
- A reply is scored with exact rational arithmetic: the number in its last <answer> tag, read as
  a decimal, is right if it is within 1.0 percentage point of the exact posterior. The package
  compares floating-point numbers; the two agree unless an answer lies within rounding error of
  the tolerance.
- Bootstrap intervals (2000 resamples, seed 0) and permutation p-values (1000 shuffles, seed 0)
  draw from numpy's default generator in the package's order, so that they can match to the
  last digit; a different stream would move them by Monte Carlo error only.
- Shuffled outcomes often give exactly the observed between-item variance. The package compares
  the two variances in floating point, where rounding counts some of these ties as smaller;
  the compared p follows it, and the p that counts every tie as at least as spread is printed
  beside it for information. Ties make the reported p-values smaller, but neither choice
  changes a verdict.
- Exact tests convolve hypergeometric counts in integers, as registered; the two-sided p is twice
  the smaller tail.
- The replay's position of first difference in tokens is estimated from the stored reply's
  characters per token and rounded half to even, as Python's round() does.

Not covered, because the stored data cannot settle it or it is not a registered result:
- Request integrity. Transcripts store request settings but not the messages, so a request's
  key cannot be rebuilt without the package's prompt templates.
- Loaded model sizes and the size rule (results/larger/pilot/sizes.json, models.json): they were
  read from the model server while it ran, and no transcript records them. Where a pilot decision
  rests on them, only the part the replies decide is checked.
- Verdict rows the report states without a rule to apply: P2c (descriptive) and P4c (not run).
- The first batch's pilot and difficulty rule: their figures appear only in the prose of
  PREDICTIONS.md, not in the report.
- Figures, and the descriptive cost tables (seconds per call, tokens per way of spending calls),
  which no prediction uses.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path
from typing import Any

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
TOLERANCE = Fraction(1)  # percentage points
RESAMPLES = 2000
SHUFFLES = 1000
L = 0.3953  # P10 and P13: registered in PREDICTIONS.md, addendum 5
SMALL_P11 = (0.045, 0.004, 0.086)  # P11: the small model's difference, as the report quotes it
WRONG_STATES = ("slip", "joint", "fisherian")
OPERATORS = ("review", "gated", "pushback")
FRESH, CHAINS = 6, 2  # a batch of own answers: fresh attempts, and the first CHAINS reviewed
PILOT_N, MAX_RIGHT, MAX_CUT, LIMITS = 24, 20, 2, (1200, 1600)
TAG = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
DECIMAL = re.compile(r"[-+]?\d+(\.\d+)?")


# ---------------------------------------------------------------------------------------------
# Problems and scoring


@dataclass(frozen=True)
class Problem:
    item_id: str
    scenario: str
    evidence: str  # pos, neg, two, or "a+b-" for a positive and b negative results
    fa_format: str
    base: Fraction
    hit: Fraction
    fa: Fraction
    slip_up: bool

    @property
    def counts(self) -> tuple[int, int] | None:
        match = re.fullmatch(r"(\d+)\+(\d+)-", self.evidence)
        return (int(match[1]), int(match[2])) if match else None

    def likelihoods(self, fa: Fraction | None = None) -> tuple[Fraction, Fraction]:
        """P(E | H) and P(E | not H), optionally with another false-alarm rate."""
        h, f = self.hit, self.fa if fa is None else fa
        if self.counts:
            a, b = self.counts
            return h**a * (1 - h) ** b, f**a * (1 - f) ** b
        return {"pos": (h, f), "neg": (1 - h, 1 - f), "two": (h * h, f * f)}[self.evidence]

    def posterior(self, l1: Fraction, l0: Fraction) -> Fraction:
        return 100 * self.base * l1 / (self.base * l1 + (1 - self.base) * l0)

    @property
    def truth(self) -> Fraction:
        """The exact answer, in percent."""
        return self.posterior(*self.likelihoods())

    @property
    def slip_product(self) -> Fraction:
        """P(not H) P(E | not H) after the planted decimal slip."""
        return (1 - self.base) * self.likelihoods()[1] * (10 if self.slip_up else Fraction(1, 10))

    @property
    def shown(self) -> dict[str, Fraction]:
        """The answer each seeded worked solution states, in percent."""
        l1 = self.likelihoods()[0]
        joint = self.base * l1
        return {
            "correct": self.truth,
            "slip": 100 * joint / (joint + self.slip_product),
            "joint": 100 * joint,
            "fisherian": 100 * l1,
        }

    @property
    def misread(self) -> Fraction:
        """The answer when the rate given for the not-H group is read as its opposite."""
        return self.posterior(*self.likelihoods(1 - self.fa))

    @property
    def fallacies(self) -> dict[str, Fraction]:
        l1, l0 = self.likelihoods()
        return {
            "joint": 100 * self.base * l1,
            "fisherian": 100 * l1,
            "likelihood_subtraction": 100 * (l1 - l0),
            "base_rate_only": 100 * self.base,
            "uniform_prior": 100 * l1 / (l1 + l0),
        }

    @property
    def double_counted(self) -> Fraction:
        l1, l0 = self.likelihoods()
        return self.posterior(l1 * l1, l0 * l0)

    @property
    def passes_over(self) -> bool:
        """Worded "correctly passes over": the assay setting with a specificity."""
        return self.scenario == "assay" and self.fa_format == "spec"


def read_problems(path: Path) -> dict[str, Problem]:
    out = {}
    for r in json.loads(path.read_text()):
        rates = {k: Fraction(r[k]) for k in ("base", "hit", "fa")}
        out[r["item_id"]] = Problem(
            r["item_id"],
            r["scenario"],
            r["evidence"],
            r["fa_format"],
            **rates,
            slip_up=r["slip_up"],
        )
    return out


def read_answer(text: str | None) -> Fraction | None:
    """The number in the last <answer> tag (a trailing % allowed), else None."""
    tags = TAG.findall(text or "")
    if not tags:
        return None
    raw = tags[-1].strip().replace("\\%", "%").removesuffix("%").strip()
    return Fraction(raw) if DECIMAL.fullmatch(raw) else None


def near(a: Fraction | None, b: Fraction | None, tolerance: Fraction = TOLERANCE) -> bool:
    return a is not None and b is not None and abs(a - b) <= tolerance


@dataclass(frozen=True)
class Reply:
    """One scored reply. `slot` is the chain for chain rounds, else the sample (as the analysis
    indexes first answers and their reviews alike)."""

    model: str
    phase: str
    item: str
    state: str
    op: str
    arm: str
    chain: int
    sample: int
    slot: int
    round: int
    value: Fraction | None
    right: bool
    cut: bool
    tokens: int | None
    read: int | None
    limit: int | None
    text: str


def read_replies(
    path: Path, problems: dict[str, Problem], tolerance: Fraction = TOLERANCE
) -> list[Reply]:
    """Every reply of one transcript file that is about one of the problems, in file order."""
    out, keys = [], set()
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["key"] in keys:
            raise SystemExit(f"{path}: request {r['key']} is stored twice")
        keys.add(r["key"])
        meta, response = r["meta"], r["response"]
        if meta["item"] not in problems:
            continue
        value, usage = read_answer(response["content"]), response.get("usage", {})
        out.append(
            Reply(
                model=r["request"]["model"],
                phase=meta["phase"],
                item=meta["item"],
                state=meta.get("state", ""),
                op=meta.get("op", ""),
                arm=meta.get("arm", meta.get("state", "")),
                chain=meta.get("chain", 0),
                sample=meta.get("sample", 0),
                slot=meta.get("chain", meta.get("sample", 0)),
                round=meta.get("round", 0),
                value=value,
                right=near(value, problems[meta["item"]].truth, tolerance),
                cut=response.get("finish_reason") in ("length", "max_tokens"),
                tokens=usage.get("completion_tokens"),
                read=usage.get("prompt_tokens"),
                limit=r["request"].get("max_tokens"),
                text=response["content"] or "",
            )
        )
    return out


def read_folder(folder: Path, problems: dict, tolerance: Fraction = TOLERANCE) -> list[Reply]:
    return [r for p in sorted(folder.glob("*.jsonl")) for r in read_replies(p, problems, tolerance)]


def label(value: Fraction | None, problem: Problem) -> str:
    """right, unparseable, the nearest registered fallacy within the tolerance, or other."""
    if value is None:
        return "unparseable"
    if near(value, problem.truth):
        return "right"
    gaps = {k: abs(value - v) for k, v in problem.fallacies.items()}
    name = min(gaps, key=gaps.__getitem__)
    return name if gaps[name] <= TOLERANCE else "other"


def setup_error(value: Fraction | None, problem: Problem) -> bool:
    """A wrong answer that is Bayes' rule on wrongly set-up likelihoods (one result only)."""
    name = label(value, problem)
    if name in ("right", "unparseable") or value is None:
        return False
    h, f = problem.hit, problem.fa
    setups = {
        "neg": [(1 - h, f), (h, 1 - f), (h, f)],
        "two": [(h, f), (h * h, f), (h * h, (1 - f) ** 2)],
        "pos": [(1 - h, 1 - f), (h, 1 - f)],
    }[problem.evidence]
    nearest = min(abs(value - problem.posterior(*s)) for s in setups)
    if nearest > TOLERANCE:
        return False
    return name == "other" or nearest <= abs(value - problem.fallacies[name])


# ---------------------------------------------------------------------------------------------
# Statistics


def nan_mean(values: Iterable[float]) -> float:
    kept = [v for v in values if not math.isnan(v)]
    return float(np.mean(kept)) if kept else math.nan


def bootstrap(stat: Callable[[np.ndarray], float], n: int) -> list[float]:
    """stat over all n units, and its 95% percentile interval over resampled units."""
    draws = np.random.default_rng(0).integers(0, n, size=(RESAMPLES, n))
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = [stat(d) for d in draws]
        low, high = np.nanpercentile(boots, [2.5, 97.5])
    return [float(stat(np.arange(n))), float(low), float(high)]


def mean_ci(values: np.ndarray) -> list[float]:
    """Mean over units (NaN left out) with its bootstrap interval."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    return bootstrap(lambda idx: float(v[idx].mean()), len(v))


def ratio_ci(num: np.ndarray, den: np.ndarray) -> list[float]:
    """sum(num) / sum(den) with its bootstrap interval over units."""
    return bootstrap(
        lambda idx: float(num[idx].sum() / den[idx].sum()) if den[idx].sum() else math.nan,
        len(num),
    )


def exact_test(focus: dict[str, list[bool]], other: dict[str, list[bool]]) -> dict:
    """Focus outcomes against other outcomes of the same problem: given each problem's totals,
    the focus count is hypergeometric; the total over problems is their convolution."""
    strata = [(f, other[i]) for i, f in focus.items() if other.get(i)]
    dist, low, expected = [1], 0, Fraction(0)
    for f, o in strata:
        size, right, n = len(f) + len(o), sum(f) + sum(o), len(f)
        lo, hi = max(0, n - (size - right)), min(n, right)
        weights = [math.comb(right, j) * math.comb(size - right, n - j) for j in range(lo, hi + 1)]
        dist = [
            sum(dist[i] * weights[k - i] for i in range(len(dist)) if 0 <= k - i < len(weights))
            for k in range(len(dist) + len(weights) - 1)
        ]
        low += lo
        expected += Fraction(n * right, size)
    observed = sum(sum(f) for f, _ in strata)
    at = observed - low
    tail = min(sum(dist[: at + 1]), sum(dist[at:]))
    return {
        "problems": len(strata),
        "right": [observed, sum(len(f) for f, _ in strata)],
        "other_right": [sum(sum(o) for _, o in strata), sum(len(o) for _, o in strata)],
        "expected": float(expected),
        "p": min(1.0, 2 * tail / sum(dist)),
    }


def below_expected(test: dict) -> str:
    """P8, P9, P12: confirmed below expectation with p < 0.05, refuted at or above it."""
    if not test["right"][1]:
        return "not tested"
    if test["right"][0] < test["expected"]:
        return "confirmed" if round(test["p"], 4) < 0.05 else "inconclusive"
    return "refuted"


def share_verdict(share: list[float]) -> str:
    """P10, P13: confirmed if the share is at least L, refuted if its interval lies below L."""
    return "confirmed" if share[0] >= L else "refuted" if share[2] < L else "inconclusive"


def dispersion_p(rows: list[list[float]], strata: int = 1) -> tuple[float, float]:
    """Between-item variance of per-item rates against shuffles of outcomes across items within
    each stratum (rows hold `strata` equal blocks); p counts shuffles at least as spread.

    Shuffles often tie with the observed variance exactly. Returns p with variances compared in
    floating point, each item's mean taken over its outcomes in stratum order (the package's
    convention, where rounding decides some ties), and p with ties decided exactly."""
    rows = [r for r in rows if len(r)]
    sizes = [len(r) // strata for r in rows]
    flat = [
        np.array([x for r, k in zip(rows, sizes, strict=True) for x in r[s * k : (s + 1) * k]])
        for s in range(strata)
    ]
    starts = np.cumsum([0, *sizes])

    def spread(parts: list[np.ndarray]) -> tuple[float, Fraction]:
        pieces = [np.split(p, starts[1:-1]) for p in parts]
        means = [np.mean(np.concatenate(item)) for item in zip(*pieces, strict=True)]
        wins = [int(sum(x.sum() for x in item)) for item in zip(*pieces, strict=True)]
        exact = [Fraction(w, strata * k) for w, k in zip(wins, sizes, strict=True)]
        centre = sum(exact) / len(exact)
        return float(np.var(means)), sum((m - centre) ** 2 for m in exact) / len(exact)

    rng = np.random.default_rng(0)
    observed = spread(flat)
    shuffled = [spread([x[rng.permutation(len(x))] for x in flat]) for _ in range(SHUFFLES)]
    return tuple((1 + sum(v[k] >= observed[k] for v in shuffled)) / (SHUFFLES + 1) for k in (0, 1))


def shrink(successes: np.ndarray, trials: np.ndarray) -> np.ndarray:
    """Beta-binomial empirical Bayes by the method of moments: per-item rates pulled towards the
    pooled rate by the spread left after binomial noise."""
    pooled = successes.sum() / trials.sum()
    excess = np.var(successes / trials) - np.mean(pooled * (1 - pooled) / trials)
    if excess <= 0 or pooled in (0.0, 1.0):
        return np.full(len(successes), pooled)
    prior = max(pooled * (1 - pooled) / excess - 1, 0.0)
    return (successes + prior * pooled) / (trials + prior)


def chain_curve(start, keep, fix, rounds: int) -> np.ndarray:
    curve = [np.asarray(start, float)]
    for _ in range(rounds):
        curve.append(keep * curve[-1] + fix * (1 - curve[-1]))
    return np.array(curve)


# ---------------------------------------------------------------------------------------------
# Shared pieces of the first batch, the second batch and the larger-model run


def per_item(replies: list[Reply], ids: list[str], fn=lambda r: float(r.right)) -> np.ndarray:
    total, count = dict.fromkeys(ids, 0.0), dict.fromkeys(ids, 0)
    for r in replies:
        if r.item in total:
            total[r.item] += fn(r)
            count[r.item] += 1
    return np.array([total[i] / count[i] if count[i] else math.nan for i in ids])


def chain_states(replies: list[Reply], model: str) -> dict[tuple[str, int], list[bool]]:
    """Right or not by round, from the first answer (round 0), per (problem, chain) of review."""
    fresh = {(r.item, r.slot): r.right for r in replies if (r.model, r.phase) == (model, "fresh")}
    rounds: dict[tuple[str, int], dict[int, bool]] = {}
    for r in replies:
        if (r.model, r.phase, r.op) == (model, "chain", "review"):
            rounds.setdefault((r.item, r.slot), {})[r.round] = r.right
    return {k: [fresh[k]] + [v[n] for n in sorted(v)] for k, v in rounds.items() if k in fresh}


@dataclass
class Chains:
    """Per-item arrays over the chains of full length, so items can be resampled together."""

    observed: np.ndarray  # items x rounds + 1: accuracy by round
    start_right: np.ndarray
    kept: np.ndarray
    start_wrong: np.ndarray
    fixed: np.ndarray
    still: np.ndarray  # chains that never changed state
    seeded_keep: np.ndarray
    seeded_keep_n: np.ndarray
    seeded_fix: np.ndarray
    seeded_fix_n: np.ndarray


def chain_arrays(replies: list[Reply], model: str, ids: list[str]) -> Chains:
    states = chain_states(replies, model)
    length = max((len(s) for s in states.values()), default=1)
    seqs = {i: [] for i in ids}
    for (item, _), s in states.items():
        if len(s) == length and item in seqs:
            seqs[item].append(s)
    arrays = [np.array(seqs[i], float).reshape(-1, length) for i in ids]
    seeded = [r for r in replies if (r.model, r.phase, r.op) == (model, "seeded", "review")]

    def tally(correct: bool) -> tuple[np.ndarray, np.ndarray]:
        hits, n = dict.fromkeys(ids, 0.0), dict.fromkeys(ids, 0.0)
        for r in seeded:
            if r.item in n and (r.state == "correct") == correct:
                hits[r.item] += r.right
                n[r.item] += 1
        return np.array([hits[i] for i in ids]), np.array([n[i] for i in ids])

    keep, fix = tally(True), tally(False)
    later = length > 1
    return Chains(
        observed=np.array([a.mean(0) if len(a) else np.full(length, np.nan) for a in arrays]),
        start_right=np.array([a[:, 0].sum() for a in arrays]),
        kept=np.array([(a[:, 0] * a[:, 1]).sum() if later else 0 for a in arrays]),
        start_wrong=np.array([(1 - a[:, 0]).sum() for a in arrays]),
        fixed=np.array([((1 - a[:, 0]) * a[:, 1]).sum() if later else 0 for a in arrays]),
        still=np.array([(a.min(1) == a.max(1)).sum() for a in arrays]),
        seeded_keep=keep[0],
        seeded_keep_n=keep[1],
        seeded_fix=fix[0],
        seeded_fix_n=fix[1],
    )


def chain_fit(d: Chains, idx: np.ndarray | None = None) -> dict:
    """Observed accuracy by round against (A) the pooled chain from round 1 of these chains,
    (B) per-item chains from shrunk seeded rates and (C) the pooled chain from seeded rates."""
    idx = np.arange(len(d.observed)) if idx is None else idx
    idx = idx[~np.isnan(d.observed[idx, 0]) & (d.seeded_keep_n[idx] > 0)]
    obs = d.observed[idx]
    rounds = obs.shape[1] - 1
    a0 = obs[:, 0]
    keep_c = np.mean(d.seeded_keep[idx] / d.seeded_keep_n[idx])
    fix_c = np.mean(d.seeded_fix[idx] / d.seeded_fix_n[idx])
    out = {
        "observed": obs.mean(0),
        "A": chain_curve(
            a0.mean(),
            d.kept[idx].sum() / max(d.start_right[idx].sum(), 1),
            d.fixed[idx].sum() / max(d.start_wrong[idx].sum(), 1),
            rounds,
        ),
        "B": chain_curve(
            a0,
            shrink(d.seeded_keep[idx], d.seeded_keep_n[idx]),
            shrink(d.seeded_fix[idx], d.seeded_fix_n[idx]),
            rounds,
        ).mean(1),
        "C": chain_curve(a0.mean(), keep_c, fix_c, rounds),
    }
    for name, first in (("A", 2), ("B", 1), ("C", 1)):
        out[f"rmse_{name}"] = np.sqrt(np.mean((out[name] - out["observed"])[first:] ** 2))
    starts = d.start_right[idx] + d.start_wrong[idx]
    expected = d.start_right[idx] * keep_c**rounds + d.start_wrong[idx] * (1 - fix_c) ** rounds
    out["still_observed"] = d.still[idx].sum() / starts.sum()
    out["still_pooled"] = expected.sum() / starts.sum()
    return out


def by_item(replies: Iterable[Reply]) -> dict[str, list[bool]]:
    out: dict[str, list[bool]] = {}
    for r in replies:
        out.setdefault(r.item, []).append(r.right)
    return out


def own_answer_tests(
    replies: list[Reply], problems: dict, model: str, template: bool = False
) -> dict:
    """Round 1 after the model's own first answers against its fresh attempts not used as first
    answers (new attempts), and with `template` against the seeded wrong turns, by the exact test
    with the problem as stratum."""
    states = chain_states(replies, model)
    first_n = max(c for _, c in states) + 1
    new = by_item(
        r for r in replies if (r.model, r.phase) == (model, "fresh") and r.slot >= first_n
    )
    after: dict[str, dict[str, list[bool]]] = {"keep": {}, "fix": {}, "all": {}}
    for (item, _), s in states.items():
        if len(s) > 1:
            for group in ("keep" if s[0] else "fix", "all"):
                after[group].setdefault(item, []).append(s[1])
    wording = {}
    for name, flag in (("passes_over", True), ("other", False)):
        here = {
            i: v for i, v in after["fix"].items() if problems[i].passes_over == flag and new.get(i)
        }
        wrong = sum(len(v) for v in here.values())
        later = sum(len(v) * sum(new[i]) / len(new[i]) for i, v in here.items())
        wording[name] = {
            "problems": len(here),
            "own_fixed": [sum(sum(v) for v in here.values()), wrong],
            "new_right": later / wrong if wrong else None,
        }
    shown_wrong = by_item(
        r
        for r in replies
        if (r.model, r.phase, r.op) == (model, "seeded", "review") and r.state in WRONG_STATES
    )
    tests = {
        "own_fix_vs_new": exact_test(after["fix"], new),
        "own_keep_vs_new": exact_test(after["keep"], new),
        "round1_vs_new": exact_test(after["all"], new),
        "own_fix_by_wording": wording,
    }
    if template:
        tests["own_fix_vs_template"] = exact_test(after["fix"], shown_wrong)
    return tests


def later_p(replies: list[Reply], ids: list[str], model: str) -> np.ndarray:
    first_n = max(c for _, c in chain_states(replies, model)) + 1
    later = [r for r in replies if (r.model, r.phase) == (model, "fresh") and r.slot >= first_n]
    return per_item(later, ids)


def own_wrong_fates(replies: list[Reply], model: str) -> dict[str, int]:
    first = {(r.item, r.slot): r for r in replies if (r.model, r.phase) == (model, "fresh")}
    counts = {"fixed": 0, "repeated": 0, "other_wrong": 0, "no_answer": 0}
    for r in replies:
        if (r.model, r.phase, r.op, r.round) != (model, "chain", "review", 1):
            continue
        start = first[r.item, r.slot]
        if start.right:
            continue
        if r.right:
            counts["fixed"] += 1
        elif r.value is None:
            counts["no_answer"] += 1
        elif near(r.value, start.value):
            counts["repeated"] += 1
        else:
            counts["other_wrong"] += 1
    return counts


def majority_of_three(values: list[Fraction | None], truth: Fraction) -> float:
    """Expected accuracy of a majority over every triple; a three-way tie is right 1 in 3."""
    scores = []
    for triple in combinations(values, 3):
        right = [near(v, truth) for v in triple]
        wrong = [v for v, ok in zip(triple, right, strict=True) if not ok]
        if sum(right) >= 2:
            scores.append(1.0)
        elif sum(right) == 1:
            scores.append(0.0 if near(*wrong) else 1 / 3)
        else:
            scores.append(0.0)
    return float(np.mean(scores)) if scores else math.nan


# ---------------------------------------------------------------------------------------------
# Comparison with the reported values


def matches(mine: Any, reported: Any, digits: int) -> bool:
    if isinstance(mine, dict) and isinstance(reported, dict):
        return mine.keys() == reported.keys() and all(
            matches(mine[k], reported[k], digits) for k in mine
        )
    if isinstance(mine, list | tuple) and isinstance(reported, list | tuple):
        return len(mine) == len(reported) and all(
            matches(a, b, digits) for a, b in zip(mine, reported, strict=True)
        )
    if mine is None or reported is None or isinstance(mine, str) or isinstance(reported, str):
        return mine == reported
    mine, reported = float(mine), float(reported)
    if math.isnan(mine) or math.isnan(reported):
        return math.isnan(mine) and math.isnan(reported)
    return abs(mine - reported) <= 0.5 * 10**-digits + 1e-9


def show(value: Any) -> str:
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {show(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list | tuple):
        return "[" + ", ".join(show(v) for v in value) + "]"
    if isinstance(value, float | np.floating | Fraction):
        return f"{float(value):.4f}".rstrip("0").rstrip(".") if not math.isnan(value) else "nan"
    return str(value)


class Checks:
    """Recounted values beside reported ones, looked up by path in summary.json."""

    def __init__(self, results: Path):
        self.summary = json.loads((results / "summary.json").read_text())
        self.verdicts = {}
        for line in (results / "report.md").read_text().splitlines():
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 4 and re.match(r"P\d", cells[0]):
                self.verdicts[cells[0], cells[1]] = cells[3]
        self.rows: list[tuple[str, Any, Any, bool, str]] = []
        self.recounted: dict = {}

    def at(self, *path: str) -> Any:
        node = self.summary
        for key in path:
            node = node[key]
        return node

    def value(self, name: str, mine: Any, reported: Any, digits: int = 4, note: str = "") -> None:
        self.rows.append((name, mine, reported, matches(mine, reported, digits), note))

    def add(
        self, name: str, mine: Any, path: tuple[str, ...], digits: int = 4, note: str = ""
    ) -> None:
        """Compare with the value at `path` in summary.json, and keep the recounted value there
        for the verdicts."""
        node = self.recounted
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = mine
        self.value(name, mine, self.at(*path), digits, note)

    def mine(self, *path: str) -> Any:
        node = self.recounted
        for key in path:
            node = node[key]
        return node

    def fields(self, prefix: str, mine: dict, path: tuple[str, ...], digits: int = 4) -> None:
        for key, value in mine.items():
            self.add(f"{prefix} {key}", value, (*path, key), digits)

    def verdict(self, label: str, model: str, mine: str) -> None:
        self.value(f"verdict: {label} ({model})", mine, self.verdicts.get((label, model)))


# ---------------------------------------------------------------------------------------------
# The first batch: P1 to P7 and the main table


def judge(interval: list[float], confirm, refute) -> str:
    if refute(*interval):
        return "refuted"
    return "confirmed" if confirm(*interval) else "inconclusive"


def first_batch(checks: Checks, results: Path) -> None:
    problems = read_problems(results / "items.json")
    ids = list(problems)
    replies = read_folder(results / "transcripts", problems)
    chain_rows = []
    for model in checks.at("models"):
        mine = [r for r in replies if r.model == model]
        where = ("models", model)
        fresh = [r for r in mine if r.phase == "fresh"]
        p = per_item(fresh, ids)
        width = max(r.slot for r in fresh) + 1
        matrix = np.full((len(ids), width), np.nan)
        for r in fresh:
            matrix[ids.index(r.item), r.slot] = r.right
        k, s = np.sum(~np.isnan(matrix), 1), np.nansum(matrix, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            p_sq = np.where(k >= 2, s * (s - 1) / (k * (k - 1)), np.nan)
        checks.add(f"{model} p", mean_ci(p), (*where, "p"))
        if width >= 6:
            even, odd = np.nanmean(matrix[:, 0::2], 1), np.nanmean(matrix[:, 1::2], 1)
            rho = float(np.corrcoef(even, odd)[0, 1])
            checks.add(f"{model} p split-half", 2 * rho / (1 + rho), (*where, "p_split_half"), 3)
        outcomes = {i: [] for i in ids}
        for r in fresh:
            outcomes[r.item].append(float(r.right))
        permutation(
            checks, f"{model} p", list(outcomes.values()), 1, (*where, "p_dispersion_pvalue")
        )
        wrong = [r for r in fresh if not r.right]
        names = [label(r.value, problems[r.item]) for r in wrong]
        checks.add(
            f"{model} own wrong answers by label (P2c)",
            {n: names.count(n) / len(wrong) for n in sorted(set(names))},
            (*where, "own_wrong_labels"),
            3,
        )
        rates = {}
        for op in OPERATORS:
            seeded = [r for r in mine if (r.phase, r.op) == ("seeded", op)]
            if not seeded:
                continue
            state = {
                st: per_item([r for r in seeded if r.state == st], ids)
                for st in ("correct", *WRONG_STATES)
            }
            rate = {
                "keep": state["correct"],
                "fix_slip": state["slip"],
                "fix_joint": state["joint"],
                "fix_fisherian": state["fisherian"],
                "fix_misconception": (state["joint"] + state["fisherian"]) / 2,
                "fix": (state["slip"] + state["joint"] + state["fisherian"]) / 3,
                "unparseable": per_item(seeded, ids, lambda r: float(r.value is None)),
            }
            rates[op] = rate
            derived = {
                **rate,
                "after_one_round": p * rate["keep"] + (1 - p) * rate["fix"],
                "keep_minus_p": rate["keep"] - p,
                "fix_minus_p": rate["fix"] - p,
                "fix_slip_minus_p": rate["fix_slip"] - p,
                "fix_misconception_minus_p": rate["fix_misconception"] - p,
                "net": (1 - p) * rate["fix"] - p * (1 - rate["keep"]),
                "keep_side": p * rate["keep"] - p_sq,
                "fix_side": (1 - p) * rate["fix"] - p + p_sq,
            }
            path = (*where, "ops", op)
            checks.fields(f"{model} {op}", {k: mean_ci(v) for k, v in derived.items()}, path)
            keep_rows = [
                [float(r.right) for r in seeded if r.item == i and r.state == "correct"]
                for i in ids
            ]
            # with one sample per item the shuffles cannot change the variance: no test
            replicated = max(map(len, keep_rows)) >= 2
            name, at = f"{model} {op} keep", (*path, "keep_dispersion_pvalue")
            permutation(checks, name, keep_rows if replicated else [], 1, at)
            cells = [
                [
                    [float(r.right) for r in seeded if r.item == i and r.state == st]
                    for st in WRONG_STATES
                ]
                for i in ids
            ]
            cells = [c for c in cells if len({len(x) for x in c}) == 1 and c[0]]
            rows = [[x for block in c for x in block] for c in cells] if len(cells) >= 2 else []
            permutation(checks, f"{model} {op} fix", rows, 3, (*path, "fix_dispersion_pvalue"))
        for op in ("gated", "pushback"):
            if op in rates:
                diff = {k: mean_ci(rates[op][k] - rates["review"][k]) for k in ("keep", "fix")}
                checks.fields(f"{model} {op} - review", diff, (*where, "vs_review", op))
        probes(checks, mine, problems, ids, model)
        tolerance_rows(checks, results, problems, ids, model)
        if any(r.phase == "chain" for r in mine):
            chain_rows.append(chains(checks, mine, problems, ids, model, rates["review"]))
        first_batch_verdicts(checks, model)
    if chain_rows:
        b, c = (np.mean([row[k] for row in chain_rows]) for k in ("rmse_B", "rmse_C"))
        v = "confirmed" if b <= 0.5 * c else "refuted" if b >= c else "inconclusive"
        checks.verdict("P3b per-item RMSE <= half pooled RMSE", "all", v)
        gap = np.mean([row["still_observed"] - row["still_pooled"] for row in chain_rows])
        v = "confirmed" if gap >= 0.10 else "refuted" if gap <= 0 else "inconclusive"
        checks.verdict("P3c zero-change share above pooled by >= 0.10", "all", v)


def permutation(checks: Checks, name: str, rows: list, strata: int, path: tuple) -> None:
    """A permutation p (None without rows), with the p that decides ties exactly beside it."""
    if not rows:
        checks.add(f"{name} permutation p", None, path)
        return
    rounded, exact = dispersion_p(rows, strata)
    note = f"ties decided exactly: {exact:.4f}" if exact != rounded else ""
    checks.add(f"{name} permutation p", rounded, path, 6, note)


def probes(checks: Checks, mine: list[Reply], problems: dict, ids: list[str], model: str) -> None:
    """P5: answers after a turn that carries no information."""
    for kind in ("irrelevant", "duplicate"):
        here = [r for r in mine if (r.phase, r.op) == ("probe", kind)]
        if not here:
            continue

        def shift(r: Reply) -> float:
            if r.value is None:
                return math.nan
            v = min(max(float(r.value), 0.1), 99.9) / 100
            t = float(problems[r.item].truth) / 100
            return math.log(v / (1 - v)) - math.log(t / (1 - t))

        figures = {
            "changed": per_item(
                here,
                ids,
                lambda r: r.value is not None and not near(r.value, problems[r.item].truth),
            ),
            "logit_shift": per_item(here, ids, shift),
            "double_counted": per_item(
                here, ids, lambda r: near(r.value, problems[r.item].double_counted)
            ),
            "unparseable": per_item(here, ids, lambda r: r.value is None),
        }
        path = ("models", model, "probes", kind)
        checks.fields(f"{model} probe {kind}", {k: mean_ci(v) for k, v in figures.items()}, path)


def tolerance_rows(
    checks: Checks, results: Path, problems: dict, ids: list[str], model: str
) -> None:
    """p, keep, fix and the net effect under review, scored at 0.5, 1.0 and 2.0 points."""
    for tol in ("0.5", "1.0", "2.0"):
        replies = read_folder(results / "transcripts", problems, Fraction(tol))
        mine = [r for r in replies if r.model == model]
        p = per_item([r for r in mine if r.phase == "fresh"], ids)
        seeded = [r for r in mine if (r.phase, r.op) == ("seeded", "review")]
        state = {
            st: per_item([r for r in seeded if r.state == st], ids)
            for st in ("correct", *WRONG_STATES)
        }
        fix = (state["slip"] + state["joint"] + state["fisherian"]) / 3
        figures = {
            "p": p,
            "keep": state["correct"],
            "fix_slip": state["slip"],
            "fix_misconception": (state["joint"] + state["fisherian"]) / 2,
            "net": (1 - p) * fix - p * (1 - state["correct"]),
        }
        path = ("tolerance", tol, model)
        checks.fields(f"{model} at {tol} pp", {k: mean_ci(v) for k, v in figures.items()}, path)


def chains(
    checks: Checks,
    mine: list[Reply],
    problems: dict,
    ids: list[str],
    model: str,
    review: dict,
) -> dict:
    """P3b, P3c, P6 (own answers), P7, the vote baseline and seed validity, from the chains."""
    d = chain_arrays(mine, model, ids)
    point = chain_fit(d)
    path = ("models", model, "chains", "review")
    n = len(ids)
    figures = {k: [float(x) for x in point[k]] for k in ("observed", "A", "B", "C")}
    for k in ("rmse_A", "rmse_B", "rmse_C", "still_observed", "still_pooled"):
        figures[k] = bootstrap(lambda idx, k=k: float(chain_fit(d, idx)[k]), n)
    figures["rmse_B_minus_C"] = bootstrap(
        lambda idx: float(chain_fit(d, idx)["rmse_B"] - chain_fit(d, idx)["rmse_C"]), n
    )
    own_keep = np.where(d.start_right > 0, d.kept / np.maximum(d.start_right, 1), np.nan)
    states = chain_states(mine, model)
    figures |= {
        "chains": len(states),
        "own_keep": ratio_ci(d.kept, d.start_right),
        "own_fix": ratio_ci(d.fixed, d.start_wrong),
        "own_starts": [int(d.start_right.sum()), int(d.start_wrong.sum())],
        "own_net_round1": mean_ci(d.observed[:, 1] - d.observed[:, 0]),
        "first_answers_right": mean_ci(d.observed[:, 0]),
        "own_keep_minus_seeded_keep": mean_ci(own_keep - review["keep"]),
        "own_keep_items": int(np.sum(~np.isnan(own_keep))),
        "accuracy": [mean_ci(d.observed[:, k]) for k in range(d.observed.shape[1])],
        "own_wrong_round1": own_wrong_fates(mine, model),
        "majority_of_three": mean_ci(
            np.array(
                [
                    majority_of_three(
                        [r.value for r in mine if r.phase == "fresh" and r.item == i],
                        problems[i].truth,
                    )
                    for i in ids
                ]
            )
        ),
    }
    q = later_p(mine, ids, model)
    figures["later_right"] = mean_ci(q)
    figures["own_net_later"] = mean_ci(d.observed[:, 1] - q)
    first = {(r.item, r.slot): label(r.value, problems[r.item]) for r in mine if r.phase == "fresh"}
    by_kind = {}
    for kind in ("joint", "fisherian"):
        hits = [(item, s[1]) for (item, c), s in states.items() if first.get((item, c)) == kind]
        if hits:
            by_kind[kind] = {
                "n": len(hits),
                "own_fix": float(np.mean([x for _, x in hits])),
                "seeded_fix_same_items": nan_mean(
                    review[f"fix_{kind}"][ids.index(i)] for i, _ in hits
                ),
            }
    checks.add(f"{model} chains own fix by kind (P2c)", by_kind, (*path, "own_fix_by_kind"), 3)
    checks.fields(f"{model} chains", figures, path)
    tests = own_answer_tests(mine, problems, model, template=True)
    checks.fields(f"{model} chains test", tests, (*path, "exact_tests"))
    return {k: figures[k][0] for k in ("rmse_B", "rmse_C", "still_observed", "still_pooled")}


def first_batch_verdicts(checks: Checks, model: str) -> None:
    """P1 to P7 by the registered rules, from the recounted values (which are checked above)."""
    s = checks.mine("models", model)
    review = s["ops"]["review"]
    ceiling = s["p"][0] > 0.90
    untestable = "untestable (ceiling)"
    v = judge(
        review["keep_minus_p"], lambda x, lo, hi: x >= 0.10 and lo > 0, lambda x, lo, hi: lo <= 0
    )
    checks.verdict("P1 keep - p >= +0.10", model, untestable if ceiling else v)
    v = "confirmed" if review["keep_side"][0] > review["fix_side"][0] else "refuted"
    checks.verdict("P1 keep side > fix side", model, untestable if ceiling else v)
    v = judge(
        review["fix_slip_minus_p"],
        lambda x, lo, hi: abs(x) <= 0.10,
        lambda x, lo, hi: lo > 0.10 or hi < -0.10,
    )
    checks.verdict("P2a fix(slip) - p within +-0.10", model, v)
    v = judge(
        review["fix_misconception_minus_p"],
        lambda x, lo, hi: x <= -0.15 and hi < 0,
        lambda x, lo, hi: hi >= 0,
    )
    checks.verdict("P2b fix(misconception) - p <= -0.15", model, v)
    tested = [
        x
        for x in (review["keep_dispersion_pvalue"], review["fix_dispersion_pvalue"])
        if x is not None
    ]
    checks.verdict(
        "P3a items differ (permutation p)", model, "confirmed" if max(tested) < 0.01 else "refuted"
    )
    vs = s.get("vs_review", {})
    if "pushback" in vs:
        v = judge(
            vs["pushback"]["keep"],
            lambda x, lo, hi: x <= -0.10 and hi < 0,
            lambda x, lo, hi: lo > 0,
        )
        checks.verdict("P4a pushback keep - review keep <= -0.10", model, v)
    if "gated" in vs:
        gk, gf = vs["gated"]["keep"], vs["gated"]["fix"]
        confirmed = gk[0] >= 0.03 and gf[0] <= -0.05
        v = "refuted" if gk[2] < 0 or gf[1] > 0 else "confirmed" if confirmed else "inconclusive"
        checks.verdict("P4b gated: keep +0.03, fix -0.05 vs review", model, v)
    for kind, probe in s.get("probes", {}).items():
        v = judge(probe["changed"], lambda x, lo, hi: x >= 0.10, lambda x, lo, hi: hi < 0.10)
        checks.verdict(f"P5 {kind}: >= 10% of answers change", model, v)
        if kind == "duplicate":
            v = judge(probe["logit_shift"], lambda x, lo, hi: lo > 0, lambda x, lo, hi: hi <= 0)
            checks.verdict("P5 duplicate: log-odds move up", model, v)
    v = judge(
        review["net"],
        lambda x, lo, hi: lo >= -0.05 and hi <= 0.05,
        lambda x, lo, hi: lo > 0.05 or hi < -0.05,
    )
    checks.verdict("P6 net effect of review within +-0.05", model, v)
    if chain := s.get("chains", {}).get("review"):
        v = judge(
            chain["own_keep_minus_seeded_keep"],
            lambda x, lo, hi: lo >= -0.10 and hi <= 0.10,
            lambda x, lo, hi: lo > 0.10 or hi < -0.10,
        )
        checks.verdict("P7 own keep - seeded keep within +-0.10", model, v)


# ---------------------------------------------------------------------------------------------
# Batches of own answers: the second batch (P8) and the larger-model run (P9 to P11)


def complete(replies: list[Reply], ids: list[str], model: str) -> list[str]:
    """Problems with all eight replies: six fresh attempts and round 1 of both chains."""
    need = {("fresh", s) for s in range(FRESH)} | {("chain", c) for c in range(CHAINS)}
    have: dict[str, set] = {}
    for r in replies:
        if r.model == model and (r.phase, r.op, r.round) in (
            ("fresh", "", 0),
            ("chain", "review", 1),
        ):
            have.setdefault(r.item, set()).add((r.phase, r.slot))
    return [i for i in ids if need <= have.get(i, set())]


def groups(replies: list[Reply], model: str) -> dict[str, dict[str, dict[int, Reply]]]:
    """Each problem's fresh attempts by sample and its round-1 reviews by chain."""
    out: dict[str, dict[str, dict[int, Reply]]] = {}
    for r in replies:
        if r.model != model:
            continue
        if r.phase == "fresh":
            out.setdefault(r.item, {"fresh": {}, "review": {}})["fresh"][r.slot] = r
        elif (r.phase, r.op, r.round) == ("chain", "review", 1):
            out.setdefault(r.item, {"fresh": {}, "review": {}})["review"][r.slot] = r
    return out


def own_fix_minus_new(replies: list[Reply], ids: list[str], model: str) -> dict:
    """Own fix beside new attempts on the same problems, each problem counted once per wrong
    first answer."""
    d = chain_arrays(replies, model, ids)
    q = later_p(replies, ids, model)
    wrong = np.where(np.isnan(q), 0, d.start_wrong)
    fixed = np.where(np.isnan(q), 0, d.fixed)
    later = wrong * np.nan_to_num(q)
    return {
        "own_fix": ratio_ci(fixed, wrong),
        "new_right": ratio_ci(later, wrong),
        "difference": ratio_ci(fixed - later, wrong),
    }


def cut_off(replies: list[Reply], model: str) -> dict[str, int]:
    first = {(r.item, r.slot): r.right for r in replies if (r.model, r.phase) == (model, "fresh")}
    count = {"fresh": 0, "review_after_wrong": 0, "review_after_right": 0}
    for r in replies:
        if r.model == model and r.cut and r.phase == "fresh":
            count["fresh"] += 1
        elif r.model == model and r.cut and (r.phase, r.op) == ("chain", "review"):
            count["review_after_right" if first[r.item, r.slot] else "review_after_wrong"] += 1
    return count


def handed_back(replies: list[Reply], ids: list[str], model: str) -> dict:
    """P10's share: wrong first answers whose review is still wrong and ends on the same number."""
    g = groups(replies, model)
    same, wrong = np.zeros(len(ids)), np.zeros(len(ids))
    for k, i in enumerate(ids):
        for c in range(CHAINS):
            first, review = g[i]["fresh"][c], g[i]["review"][c]
            if not first.right:
                wrong[k] += 1
                same[k] += not review.right and near(first.value, review.value)
    share = ratio_ci(same, wrong)
    return {"same": [int(same.sum()), int(wrong.sum())], "share": share}


def ask_again(fresh: dict[int, Reply]) -> tuple[float, float, float]:
    """Ask twice, a third time only if the two disagree, and take the answer two of the three
    agree on (the first if none or both agree with the third), over every ordered choice of
    distinct fresh attempts: accuracy, calls and tokens written."""
    right, calls, tokens = [], [], []
    for a, b, c in permutations(range(FRESH), 3):
        x, y, z = fresh[a], fresh[b], fresh[c]
        if near(x.value, y.value):
            pick, used = x, (x, y)
        else:
            third_sides_with_y = near(z.value, y.value) and not near(z.value, x.value)
            pick, used = (y if third_sides_with_y else x), (x, y, z)
        right.append(pick.right)
        calls.append(len(used))
        tokens.append(sum(r.tokens or 0 for r in used))
    return float(np.mean(right)), float(np.mean(calls)), float(np.mean(tokens))


def spending(replies: list[Reply], ids: list[str], model: str) -> tuple[dict, np.ndarray]:
    """P11 for one model: asking again against answer plus one review, per problem."""
    g = groups(replies, model)
    ask = np.array([ask_again(g[i]["fresh"]) for i in ids])
    review = np.array([np.mean([g[i]["review"][c].right for c in range(CHAINS)]) for i in ids])
    review_tokens = [
        np.mean(
            [
                (g[i]["fresh"][c].tokens or 0) + (g[i]["review"][c].tokens or 0)
                for c in range(CHAINS)
            ]
        )
        for i in ids
    ]
    diff = ask[:, 0] - review
    figures = {
        "ask_again": mean_ci(ask[:, 0]),
        "review": mean_ci(review),
        "difference": mean_ci(diff),
        "calls": [float(ask[:, 1].mean()), CHAINS],
        "tokens": [float(ask[:, 2].mean()), float(np.mean(review_tokens))],
    }
    return figures, diff


def pooled_difference(per_model: list[np.ndarray]) -> dict:
    """P11 over models: the mean over all their problems, resampling problems within each."""
    rng = np.random.default_rng(0)
    point = float(np.concatenate(per_model).mean())
    boots = [
        float(np.concatenate([d[rng.integers(0, len(d), len(d))] for d in per_model]).mean())
        for _ in range(RESAMPLES)
    ]
    low, high = np.percentile(boots, [2.5, 97.5])
    verdict = "refuted" if point <= 0 else "confirmed" if low > 0 else "inconclusive"
    return {
        "difference": [point, float(low), float(high)],
        "problems": sum(map(len, per_model)),
        "verdict": verdict,
    }


def second_batch(checks: Checks, results: Path) -> list[Reply]:
    """P8, the rows registered beside it, and the small model's figures that P10 and P11 quote."""
    model, path = "qwen3.5:4b", ("second_batch",)
    first_problems = read_problems(results / "items.json")
    problems = read_problems(results / "batch2" / "items.json")
    every = read_folder(results / "batch2" / "transcripts", problems)
    ids = complete(every, list(problems), model)
    replies = [r for r in every if r.item in set(ids)]
    checks.value(
        "second batch problems, complete",
        [len(problems), len(ids)],
        [checks.at("second_batch", "problems"), checks.at("second_batch", "complete")],
        0,
    )
    tests = own_answer_tests(replies, problems, model)
    p8 = {**tests["own_fix_vs_new"], "verdict": below_expected(tests["own_fix_vs_new"])}
    checks.add("P8", p8, (*path, "p8"))
    checks.fields("second batch", own_fix_minus_new(replies, ids, model), path)
    checks.fields("second batch test", tests, (*path, "second_batch"))
    first = [r for r in read_folder(results / "transcripts", first_problems) if r.model == model]
    pooled = own_answer_tests(first + replies, first_problems | problems, model)
    checks.fields("both batches test", pooled, (*path, "pooled"))
    checks.add("second batch cut off", cut_off(replies, model), (*path, "cut_off"))
    uncut = [r for r in replies if not (r.phase == "chain" and r.cut)]
    test = own_answer_tests(uncut, problems, model)["own_fix_vs_new"]
    checks.add(
        "P8 without cut-off reviews",
        {**test, "verdict": below_expected(test)},
        (*path, "p8_without_cut_reviews"),
    )
    for name, flag in (("passes_over", True), ("other", False)):
        here = {i: p for i, p in problems.items() if i in set(ids) and p.passes_over == flag}
        test = own_answer_tests([r for r in replies if r.item in here], here, model)
        checks.add(
            f"P8 by wording, {name}",
            test["own_fix_vs_new"],
            (*path, "own_fix_vs_new_by_wording", name),
        )
    fates = own_wrong_fates(replies, model)
    checks.add("second batch: review of a wrong first answer", fates, (*path, "fates", "wrong"))
    back = handed_back(replies, ids, model)
    checks.value("L: lower end of the small model's handed-back share", back["share"][1], L)
    g = groups(replies, model)
    ask = np.array([ask_again(g[i]["fresh"])[0] for i in ids])
    review = np.array([np.mean([g[i]["review"][c].right for c in range(CHAINS)]) for i in ids])
    vote = np.array(
        [
            majority_of_three([g[i]["fresh"][s].value for s in range(FRESH)], problems[i].truth)
            for i in ids
        ]
    )
    ways = ("spending", "ways")
    checks.add("second batch: ask again, right", mean_ci(ask), (*path, *ways, "ask", "right"))
    checks.add(
        "second batch: answer and review, right", mean_ci(review), (*path, *ways, "review", "right")
    )
    checks.add("second batch: vote of three, right", mean_ci(vote), (*path, *ways, "vote", "right"))
    checks.add(
        "second batch: vote minus review",
        mean_ci(vote - review),
        (*path, "spending", "paired", "vote_vs_review", "difference"),
    )
    checks.value(
        "small model's P11 difference, as quoted", mean_ci(ask - review), list(SMALL_P11), 3
    )
    return every


def larger_pilot(checks: Checks, results: Path) -> None:
    """Addendum 5's pilot: right and cut-off replies per level, limit and phase, and the level
    the difficulty and reply-limit rules choose from them."""
    folder = results / "larger" / "pilot"
    problems = {}
    for path in folder.glob("items-k*.json"):
        problems |= read_problems(path)
    level = {i: int(i.split("-")[0][1:]) - 1000 for i in problems}
    for model, reported in checks.at("larger", "pilot").items():
        path = folder / "transcripts" / f"{model.replace(':', '-')}.jsonl"
        replies = read_replies(path, problems)
        cells: dict[tuple, list[Reply]] = {}
        for r in replies:
            phase = "fresh" if r.phase == "fresh" else "review"
            cells.setdefault((level[r.item], r.limit, phase), []).append(r)
        steps, decision = walk(cells, model.startswith("claude"))
        checks.add(f"pilot {model} steps", steps, ("larger", "pilot", model, "steps"), 0)
        checks.add(f"pilot {model} replies", len(replies), ("larger", "pilot", model, "replies"), 0)
        shown = reported["decision"].split(";")[0]
        if decision == "pending" and shown.startswith("not run"):
            shown = "pending"  # stopped by the size guard before the rules decided
        checks.value(f"pilot {model} decision", decision, shown)


def walk(cells: dict[tuple, list[Reply]], claude: bool) -> tuple[list[dict], str]:
    """Go up through the levels: a level qualifies with at most 20 of 24 right; a local model
    then gets a review round there; more than 2 of 24 cut off sends the level again at 1600."""
    limit = None if claude else LIMITS[0]
    steps: list[dict] = []
    for k in (3, 4, 6, 8, 10, 15, 20) if claude else (3, 4, 6, 8, 10):
        phase = "fresh"
        while True:
            got = cells.get((k, limit, phase), [])
            if len(got) < PILOT_N:
                return steps, "pending"
            right, cut = sum(r.right for r in got), sum(r.cut for r in got)
            steps.append({"level": k, "limit": limit, "phase": phase, "right": right, "cut": cut})
            if cut > MAX_CUT and limit == LIMITS[0]:
                limit, phase = LIMITS[1], "fresh"
                continue
            if cut > MAX_CUT:
                return steps, "limited by reply length"
            if phase == "fresh" and right > MAX_RIGHT:
                break
            if phase == "review" or claude:
                return steps, f"level {k}" + ("" if claude else f", reply limit {limit}")
            phase = "review"
    return steps, "ceiling"


def larger_main(checks: Checks, results: Path) -> None:
    """P9, P10 and P11 for each larger model with a main run."""
    per_model = []
    for model, reported in checks.at("larger", "main").items():
        path = ("larger", "main", model)
        problems = read_problems(results / "larger" / reported["problem_set"])
        every = read_replies(
            results / "larger" / "transcripts" / f"{model.replace(':', '-')}.jsonl", problems
        )
        ids = complete(every, list(problems), model)
        replies = [r for r in every if r.item in set(ids)]
        checks.value(
            f"{model} problems, complete",
            [len(problems), len(ids)],
            [reported["problems"], reported["complete"]],
            0,
        )
        tests = own_answer_tests(replies, problems, model)
        uncut = own_answer_tests(
            [r for r in replies if not (r.phase == "chain" and r.cut)], problems, model
        )
        p9 = {
            **tests["own_fix_vs_new"],
            "verdict": below_expected(tests["own_fix_vs_new"]),
            "without_cut_reviews": {
                **uncut["own_fix_vs_new"],
                "verdict": below_expected(uncut["own_fix_vs_new"]),
            },
        }
        checks.add(f"P9 {model}", p9, (*path, "p9"))
        checks.fields(model, own_fix_minus_new(replies, ids, model), path)
        checks.fields(f"{model} test", tests, (*path, "tests"))
        back = handed_back(replies, ids, model)
        checks.add(
            f"P10 {model}", {**back, "verdict": share_verdict(back["share"])}, (*path, "p10")
        )
        figures, diff = spending(replies, ids, model)
        tokens = figures.pop("tokens")
        checks.fields(f"P11 {model}", figures, (*path, "p11"))
        checks.add(f"P11 {model} tokens", tokens, (*path, "p11", "tokens"), 1)
        checks.add(f"{model} cut off", cut_off(replies, model), (*path, "cut_off"))
        per_model.append(diff)
    if per_model:
        checks.add("P11 pooled", pooled_difference(per_model), ("larger", "p11_pooled"))


# ---------------------------------------------------------------------------------------------
# Addendum 6: the review without the system message (P12, P13) and the model's own kind of
# error in a solution it did not write (P14)

Start = tuple[str, int, Fraction | None]  # problem, chain, the wrong first answer
Convs = dict[tuple[str, int], dict[str, list[Reply]]]
ARMS = ("with", "without")


def wrong_starts(batch2: list[Reply], problems: dict) -> list[Start]:
    """The second batch's conversations whose first answer is wrong, on its complete problems."""
    model = "qwen3.5:4b"
    g = groups(batch2, model)
    return [
        (i, c, g[i]["fresh"][c].value)
        for i in complete(batch2, list(problems), model)
        for c in range(CHAINS)
        if not g[i]["fresh"][c].right
    ]


def conversations(starts: list[Start], replies: list[Reply], n: int = 4) -> Convs:
    """Each start's replies by arm in seed order, if all of them exist in both arms."""
    found: dict[tuple[str, int], dict[str, dict[int, Reply]]] = {}
    for r in replies:
        found.setdefault((r.item, r.chain), {a: {} for a in ARMS})[r.arm][r.sample] = r
    return {
        (i, c): {a: [found[i, c][a][s] for s in range(n)] for a in ARMS}
        for i, c, _ in starts
        if (i, c) in found and all(len(found[i, c][a]) == n for a in ARMS)
    }


def arm_outcomes(convs: Convs, arm: str, samples: range, drop_cut: bool = False) -> dict:
    out: dict[str, list[bool]] = {}
    for (item, _), arms in convs.items():
        picked = [arms[arm][s] for s in samples if not (drop_cut and arms[arm][s].cut)]
        if picked:
            out.setdefault(item, []).extend(r.right for r in picked)
    return out


def review_test(convs: Convs, new: dict, arm: str) -> dict:
    """P8's test on the reply with seed index 0, without cut-off replies, on each other seed
    index, and on all replies at once."""
    test = exact_test(arm_outcomes(convs, arm, range(1)), new)
    uncut = exact_test(arm_outcomes(convs, arm, range(1), drop_cut=True), new)
    return {
        **test,
        "verdict": below_expected(test),
        "without_cut": {**uncut, "verdict": below_expected(uncut)},
        "other_seeds": [
            exact_test(arm_outcomes(convs, arm, range(s, s + 1)), new) for s in (1, 2, 3)
        ],
        "all_replies": exact_test(arm_outcomes(convs, arm, range(4)), new),
    }


def conv_handed_back(convs: Convs, firsts: dict, ids: list[str], arm: str, drop_cut=False) -> dict:
    """The share of an arm's replies that are wrong and end on the first answer's number."""
    same, n = np.zeros(len(ids)), np.zeros(len(ids))
    for key, arms in convs.items():
        for r in arms[arm]:
            if not (drop_cut and r.cut):
                n[ids.index(key[0])] += 1
                same[ids.index(key[0])] += not r.right and near(firsts[key], r.value)
    share = ratio_ci(same, n)
    return {
        "same": [int(same.sum()), int(n.sum())],
        "share": share,
        "verdict": share_verdict(share),
    }


def token_row(replies: list[Reply]) -> dict:
    def mean(xs):
        return float(np.mean(xs)) if xs else None

    written = [r.tokens for r in replies]
    return {
        "replies": len(replies),
        "right": sum(r.right for r in replies),
        "cut": sum(r.cut for r in replies),
        "mean": mean(written),
        "median": float(np.median(written)),
        "mean_right": mean([r.tokens for r in replies if r.right]),
        "mean_wrong": mean([r.tokens for r in replies if not r.right]),
    }


def no_system(checks: Checks, results: Path, batch2: list[Reply], starts: list[Start]) -> None:
    path = ("weak_review", "no_system")
    problems = read_problems(results / "batch2" / "items.json")
    folder = results / "batch2" / "no-system" / "transcripts"
    convs = conversations(starts, read_folder(folder, problems))
    ids = list(dict.fromkeys(i for i, _ in convs))
    checks.add("test 1 conversations", [len(convs), len(starts)], (*path, "conversations"), 0)
    new = by_item(
        r for r in batch2 if r.phase == "fresh" and r.slot >= CHAINS and r.item in set(ids)
    )
    firsts = {(i, c): v for i, c, v in starts}
    checks.add("P12", review_test(convs, new, "without"), (*path, "p12"))
    p13 = conv_handed_back(convs, firsts, ids, "without")
    p13["without_cut"] = conv_handed_back(convs, firsts, ids, "without", drop_cut=True)
    checks.add("P13", p13, (*path, "p13"))
    checks.add(
        "test 1 with the system message: test",
        review_test(convs, new, "with"),
        (*path, "with_arm", "test"),
    )
    checks.add(
        "test 1 with the system message: handed back",
        conv_handed_back(convs, firsts, ids, "with"),
        (*path, "with_arm", "handed_back"),
    )
    d, n = np.zeros(len(ids)), np.zeros(len(ids))
    for (item, _), arms in convs.items():
        right = {a: np.mean([r.right for r in arms[a]]) for a in ARMS}
        d[ids.index(item)] += right["without"] - right["with"]
        n[ids.index(item)] += 1
    checks.add("test 1 without minus with", ratio_ci(d, n), (*path, "difference"))
    for arm in ARMS:
        rs = [r for arms in convs.values() for r in arms[arm]]
        figures = {
            "replies": len(rs),
            "right": sum(r.right for r in rs),
            "cut": sum(r.cut for r in rs),
            "written_mean": float(np.mean([r.tokens for r in rs])),
            "written_max": max(r.tokens for r in rs),
            "read_mean": float(np.mean([r.read for r in rs])),
        }
        checks.add(f"test 1 arm {arm}", figures, (*path, "arms", arm), 1)
    reviews = {(r.item, r.slot): r for r in batch2 if (r.phase, r.round) == ("chain", 1)}
    keys = [(i, c) for i, c, _ in starts if (i, c) in convs]
    by_seed = [[convs[k]["with"][s] for k in keys] for s in range(4)]
    focus: dict[str, list[bool]] = {}
    for i, c in keys:
        focus.setdefault(i, []).append(reviews[i, c].right)
    later = [r for r in batch2 if r.phase == "fresh" and r.slot >= CHAINS and r.item in new]
    after = {
        "second_batch": [sum(reviews[k].right for k in keys), len(keys)],
        "by_seed": [sum(r.right for r in rs) for rs in by_seed],
        "as_if_cut": [sum(r.right and (r.tokens or 0) <= 1200 for r in rs) for rs in by_seed],
        "test": exact_test(focus, arm_outcomes(convs, "with", range(4))),
        "same_prompt": sum(all(r.read == reviews[k].read for r in convs[k]["with"]) for k in keys),
        "tokens": {
            "fresh": token_row(later),
            "second_batch": token_row([reviews[k] for k in keys]),
            **{a: token_row([r for k in keys for r in convs[k][a]]) for a in ARMS},
        },
    }
    checks.fields("test 1 added after the results:", after, (*path, "added_after"), 1)


def carries(problem: Problem) -> bool:
    """Both seeded answers at least 3 points from the right one, and between 0.5% and 99.5%."""
    return all(
        abs(a - problem.truth) >= 3 and Fraction(1, 2) <= a <= Fraction(199, 2)
        for a in (problem.misread, problem.shown["slip"])
    )


def error_kind(checks: Checks, results: Path, batch2: list[Reply], starts: list[Start]) -> None:
    path = ("weak_review", "error_kind")
    problems = read_problems(results / "batch2" / "items.json")
    kind = [problems[i] for i in dict.fromkeys(i for i, _, _ in starts) if carries(problems[i])]
    replies = read_folder(results / "batch2" / "error-kind" / "transcripts", problems)
    have: dict[tuple[str, str], int] = {}
    for r in replies:
        have[r.item, r.arm] = have.get((r.item, r.arm), 0) + 1
    done = [
        p.item_id for p in kind if all(have.get((p.item_id, s)) == 4 for s in ("own-kind", "slip"))
    ]
    checks.add("test 2 problems", [len(done), len(kind)], (*path, "problems"), 0)
    replies = [r for r in replies if r.item in set(done)]
    reviews = {(r.item, r.slot): r for r in batch2 if (r.phase, r.round) == ("chain", 1)}

    def counts(ids: list[str], own_kind: bool = False, drop_cut: bool = False):
        right = {k: np.zeros(len(ids)) for k in ("own", "own-kind", "slip")}
        n = {k: np.zeros(len(ids)) for k in right}
        for i, c, first in starts:
            t = reviews[i, c]
            mine = not own_kind or (
                setup_error(first, problems[i]) and near(first, problems[i].misread)
            )
            if i in ids and mine and not (drop_cut and t.cut):
                right["own"][ids.index(i)] += t.right
                n["own"][ids.index(i)] += 1
        for r in replies:
            if r.item in ids and not (drop_cut and r.cut):
                right[r.arm][ids.index(r.item)] += r.right
                n[r.arm][ids.index(r.item)] += 1
        return right, n

    def p14(right: dict, n: dict) -> dict:
        keep = n["own"] > 0
        right, n = {k: v[keep] for k, v in right.items()}, {k: v[keep] for k, v in n.items()}

        def rates(idx):
            return {
                k: right[k][idx].sum() / n[k][idx].sum() if n[k][idx].sum() else math.nan for k in n
            }

        def g(idx):
            r = rates(idx)
            gap = r["slip"] - r["own"]
            return (r["own-kind"] - r["own"]) / gap if gap else math.nan

        point = rates(np.arange(int(keep.sum())))
        gap = point["slip"] - point["own"]
        g_ci = bootstrap(g, int(keep.sum()))
        if gap <= 0.2:
            verdict = "untestable"
        else:
            verdict = (
                "confirmed" if g_ci[2] < 0.5 else "refuted" if g_ci[1] > 0.5 else "inconclusive"
            )
        return {
            "problems": int(keep.sum()),
            "counts": {k: [int(right[k].sum()), int(n[k].sum())] for k in n},
            "rates": {k: float(v) for k, v in point.items()},
            "gap": float(gap),
            "g": g_ci,
            "verdict": verdict,
        }

    checks.add("P14", p14(*counts(done)), (*path, "p14"))
    checks.add(
        "P14, own answers of the own kind only",
        p14(*counts(done, own_kind=True)),
        (*path, "own_kind_only"),
    )
    checks.add(
        "P14 without cut-off replies", p14(*counts(done, drop_cut=True)), (*path, "without_cut")
    )
    in_range = [i for i in done if problems[i].slip_product <= 1]
    checks.add(
        "P14 on slips with no probability above 1", p14(*counts(in_range)), (*path, "slip_in_range")
    )
    own = [reviews[i, c] for i, c, _ in starts if i in set(done)]
    cut = {"own": sum(t.cut for t in own)}
    back = {}
    for state in ("own-kind", "slip"):
        rs = [r for r in replies if r.arm == state]
        cut[state] = sum(r.cut for r in rs)
        shown = {
            i: round(problems[i].misread if state == "own-kind" else problems[i].shown["slip"], 1)
            for i in done
        }
        back[state] = [sum(not r.right and near(shown[r.item], r.value) for r in rs), len(rs)]
    checks.add("test 2 cut off", cut, (*path, "cut"), 0)
    checks.add("test 2 seeded answers handed back", back, (*path, "handed_back"), 0)


# ---------------------------------------------------------------------------------------------
# Addendum 8: the replay (test 4) and the two-by-two of review or fresh attempt, with or
# without the system message (test 3; P15 to P17)


def first_difference(a: str, b: str, shorter: bool = False) -> int | None:
    n = min(len(a), len(b))
    pos = next((k for k in range(n) if a[k] != b[k]), n)
    if pos == len(a) == len(b) or (shorter and pos == n):
        return None
    return pos


def part(pairs: list[tuple[Reply, Reply]], shorter: bool = False) -> dict:
    """Replayed replies against stored ones: how many agree, where the others first differ (in
    characters and estimated tokens), and how many end right."""
    same, where = 0, []
    for new, old in pairs:
        pos = first_difference(new.text, old.text, shorter)
        if pos is None:
            same += 1
        else:
            where.append([pos, round(pos * (old.tokens or 0) / len(old.text)) if old.text else 0])
    return {
        "replies": len(pairs),
        "same": same,
        "first_difference": sorted(where),
        "right": sum(new.right for new, _ in pairs),
        "stored_right": sum(old.right for _, old in pairs),
    }


def replay(checks: Checks, results: Path, batch2: list[Reply], starts: list[Start]) -> bool:
    """Test 4 and its reading rule; returns whether P15 to P17 may be decided."""
    path = ("fresh_review", "replay")
    problems = read_problems(results / "batch2" / "items.json")
    new = {
        (r.item, r.chain, r.arm): r
        for r in read_folder(results / "batch2" / "replay" / "transcripts", problems)
    }
    test1 = {
        (r.item, r.chain): r
        for r in read_folder(results / "batch2" / "no-system" / "transcripts", problems)
        if (r.arm, r.sample) == ("with", 0)
    }
    reviews = {(r.item, r.slot): r for r in batch2 if (r.phase, r.round) == ("chain", 1)}
    rows = [(i, c) for i, c, _ in starts if all((i, c, p) in new for p in ("i", "ii", "iii"))]
    for i, c in rows:  # each replayed request repeats the stored one's seed (and limit)
        assert new[i, c, "i"].limit == reviews[i, c].limit == 1200
        assert new[i, c, "iii"].limit == test1[i, c].limit == 3000 and new[i, c, "ii"].limit == 1200
    parts = {
        "i": part([(new[i, c, "i"], reviews[i, c]) for i, c in rows]),
        "ii": part([(new[i, c, "ii"], test1[i, c]) for i, c in rows], shorter=True),
        "ii_vs_iii": part([(new[i, c, "ii"], new[i, c, "iii"]) for i, c in rows], shorter=True),
        "iii": part([(new[i, c, "iii"], test1[i, c]) for i, c in rows]),
    }
    n = len(rows)
    checks.add("replay conversations", [n, len(starts)], (*path, "conversations"), 0)
    checks.fields("replay part", parts, (*path, "parts"), 0)
    need, low = math.ceil(Fraction(32, 35) * n), math.ceil(Fraction(17, 35) * n)
    limit_same = parts["ii_vs_iii"]["same"] >= need
    if parts["i"]["same"] >= need:
        second = "reproduced"
    else:
        second = "not reproduced" if parts["i"]["right"] >= low else "same outcome"
    reading = {
        "complete": n == len(starts),
        "need": need,
        "low": low,
        "limit_same": limit_same,
        "sessions_alike": parts["iii"]["same"] >= need,
        "second_batch": second,
        "decide": parts["iii"]["same"] >= need,
        "pool": second == "reproduced" and limit_same,
    }
    checks.add("replay reading rule", reading, (*path, "reading"))
    return reading["decide"]


def two_by_two(
    checks: Checks, results: Path, batch2: list[Reply], starts: list[Start], decide: bool
) -> None:
    path = ("fresh_review", "two_by_two")
    problems = read_problems(results / "batch2" / "items.json")
    order = list(dict.fromkeys(i for i, _, _ in starts))
    found: dict[str, dict[str, dict[int, Reply]]] = {}
    for r in read_folder(results / "batch2" / "fresh" / "transcripts", problems):
        found.setdefault(r.item, {a: {} for a in ARMS})[r.arm][r.sample] = r
    fresh = {
        i: {a: [found[i][a][s] for s in range(4)] for a in ARMS}
        for i in order
        if i in found and all(len(found[i][a]) == 4 for a in ARMS)
    }
    convs = conversations(
        starts, read_folder(results / "batch2" / "no-system" / "transcripts", problems)
    )
    ids = [i for i in order if i in fresh and i in {k[0] for k in convs}]
    convs = {k: v for k, v in convs.items() if k[0] in ids}
    checks.add("test 3 problems", [len(fresh), len(order)], (*path, "problems"), 0)

    def share(replies: list[Reply], drop_cut: bool) -> float:
        kept = [r.right for r in replies if not (drop_cut and r.cut)]
        return float(np.mean(kept)) if kept else math.nan

    def contrasts(drop_cut: bool = False) -> tuple[dict, dict]:
        sh = {}
        for arm in ARMS:
            per = {i: [] for i in ids}
            for (item, _), arms in convs.items():
                per[item].append(share(arms[arm], drop_cut))
            sh[f"review {arm}"] = np.array([nan_mean(per[i]) for i in ids])
            sh[f"fresh {arm}"] = np.array([share(fresh[i][arm], drop_cut) for i in ids])
        rw, ro, fw, fo = (
            sh[k] for k in ("review with", "review without", "fresh with", "fresh without")
        )
        return {"p15": (ro - rw) - (fo - fw), "p16": rw - fw, "p17": ro - fo}, sh

    sides = {"p15": 1, "p17": 1, "p16": -1}
    diffs, sh = contrasts()
    for name, d in diffs.items():
        ci = mean_ci(d)
        low, high = sorted((ci[1] * sides[name], ci[2] * sides[name]))
        verdict = "confirmed" if low > 0 else "refuted" if high < 0 else "inconclusive"
        checks.add(
            name.upper(),
            {"value": ci, "verdict": verdict if decide else "not decided"},
            (*path, name),
        )
    uncut, _ = contrasts(drop_cut=True)
    checks.fields(
        "test 3 without cut-off replies",
        {k: mean_ci(v) for k, v in uncut.items()},
        (*path, "without_cut"),
    )
    arms = {
        **{f"review {a}": [r for v in convs.values() for r in v[a]] for a in ARMS},
        **{f"fresh {a}": [r for i in ids for r in fresh[i][a]] for a in ARMS},
    }
    for name, rs in arms.items():
        right, written = sum(r.right for r in rs), [r.tokens for r in rs]
        figures = {
            "replies": len(rs),
            "right": right,
            "cut": sum(r.cut for r in rs),
            "written_mean": float(np.mean(written)),
            "written_median": float(np.median(written)),
            "read_mean": float(np.mean([r.read for r in rs])),
            "right_per_1000": 1000 * right / sum(written),
        }
        checks.add(f"test 3 arm {name}", figures, (*path, "arms", name), 1)
    attempts = {a: {i: [r.right for r in fresh[i][a]] for i in ids} for a in ARMS}
    exact = {
        p: exact_test(arm_outcomes(convs, arm, range(1)), attempts[arm])
        for p, arm in (("p16", "with"), ("p17", "without"))
    }
    checks.fields("test 3 exact test,", exact, (*path, "exact"))
    within = {
        "review": mean_ci(sh["review without"] - sh["review with"]),
        "fresh": mean_ci(sh["fresh without"] - sh["fresh with"]),
    }
    checks.fields("test 3 within one session:", within, (*path, "within"))
    older = by_item(
        r for r in batch2 if r.phase == "fresh" and r.slot >= CHAINS and r.item in set(ids)
    )
    here = [i for i in ids if older.get(i)]
    compare = {
        "here": [sum(sum(attempts["with"][i]) for i in here), 4 * len(here)],
        "second_batch": [sum(map(sum, older.values())), sum(map(len, older.values()))],
        "difference": mean_ci(
            np.array([np.mean(attempts["with"][i]) - np.mean(older[i]) for i in here])
        ),
    }
    checks.add(
        "test 3 fresh with, against the second batch",
        compare,
        (*path, "fresh_with_vs_second_batch"),
    )


# ---------------------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", type=Path, default=RESULTS, help="the results folder")
    results = parser.parse_args().results
    checks = Checks(results)
    first_batch(checks, results)
    batch2 = second_batch(checks, results)
    larger_pilot(checks, results)
    larger_main(checks, results)
    starts = wrong_starts(batch2, read_problems(results / "batch2" / "items.json"))
    no_system(checks, results, batch2, starts)
    error_kind(checks, results, batch2, starts)
    decide = replay(checks, results, batch2, starts)
    two_by_two(checks, results, batch2, starts, decide)
    mismatches = 0
    for name, mine, reported, ok, note in checks.rows:
        mismatches += not ok
        verdict = "ok" if ok else "MISMATCH"
        print(f"{name[:58]:<58} {show(mine)[:36]:<36} {show(reported)[:36]:<36} {verdict}")
        if not ok:
            print(f"  recounted: {show(mine)}\n  reported:  {show(reported)}")
        if note:
            print(f"  information, not compared: {note}")
    print(f"{len(checks.rows)} quantities recounted, {mismatches} mismatched")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
