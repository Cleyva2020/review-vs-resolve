"""A batch of own answers: problems that each get 6 fresh attempts and one `review` round after
fresh attempts 0 and 1 (PREDICTIONS.md, addenda 4 and 5). The second batch of qwen3.5:4b is one
such batch, and so is each larger model's main run. Everything here is a function of one
model's scored trials on one set of problems.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from review_vs_resolve import analysis as stats
from review_vs_resolve.scoring import TOLERANCE_PP, setup_error
from review_vs_resolve.summary import exact_tests, later_fresh_p, ratio_ci
from review_vs_resolve.verdicts import p8_verdict

OP = "review"
FRESH, CHAINS = 6, 2  # fresh attempts per problem; the first CHAINS of them start a chain
L = 0.3953  # P10: lower end of the small model's 95% interval (addendum 5)


def complete_problems(trials: list[stats.Trial], ids: list[str], model: str) -> list[str]:
    """The problems with all eight replies: six fresh attempts and round 1 of both chains."""
    need = {("fresh", s) for s in range(FRESH)} | {("chain", c) for c in range(CHAINS)}
    have: dict[str, set] = {}
    for t in trials:
        if t.model == model and (t.phase, t.op, t.round) in (("fresh", "", 0), ("chain", OP, 1)):
            have.setdefault(t.item, set()).add((t.phase, t.sample))
    return [i for i in ids if need <= have.get(i, set())]


def same_problem_tests(trials: list[stats.Trial], items: dict, model: str) -> dict:
    """The rows of exact_tests() that need no template turns."""
    tests = exact_tests(trials, items, model, OP, stats.chain_states(trials, model, OP))
    return {k: v for k, v in tests.items() if k != "own_fix_vs_template"}


def own_fix_minus_new(trials: list[stats.Trial], ids: list[str], model: str) -> dict:
    """Own fix beside new attempts on the same problems, each problem counted once per wrong
    first answer, with 95% bootstrap intervals over problems."""
    data = stats.chain_data(trials, model, OP, ids)
    q = later_fresh_p(trials, ids, model, stats.chain_states(trials, model, OP))
    wrong = np.where(np.isnan(q), 0, data.start_wrong)
    fixed = np.where(np.isnan(q), 0, data.fixed)
    later = wrong * np.nan_to_num(q)
    rates = {"own_fix": fixed, "new_right": later, "difference": fixed - later}
    return {k: ratio_ci(v, wrong) for k, v in rates.items()}


def cut_off(trials: list[stats.Trial], model: str) -> dict[str, int]:
    """Replies that stopped at the reply limit, by kind: a count of the data, not a test."""
    first = {(t.item, t.sample): t.right for t in trials if t.model == model and t.phase == "fresh"}
    count = {"fresh": 0, "review_after_wrong": 0, "review_after_right": 0}
    for t in trials:
        if t.model == model and t.cut and t.phase == "fresh":
            count["fresh"] += 1
        elif t.model == model and t.cut and (t.phase, t.op) == ("chain", OP):
            count["review_after_right" if first[t.item, t.sample] else "review_after_wrong"] += 1
    return count


def p9(trials: list[stats.Trial], items: dict, model: str) -> dict:
    """P9: P8's exact test on this batch, and again with cut-off review replies left out (a
    sensitivity check)."""
    test = same_problem_tests(trials, items, model)["own_fix_vs_new"]
    uncut = [t for t in trials if not (t.phase == "chain" and t.cut)]
    again = same_problem_tests(uncut, items, model)["own_fix_vs_new"]
    return {
        **test,
        "verdict": p8_verdict(test),
        "without_cut_reviews": {**again, "verdict": p8_verdict(again)},
    }


def by_problem(trials: list[stats.Trial], model: str) -> dict[str, dict]:
    """Each problem's fresh attempts by sample and its round-1 review replies by chain."""
    out: dict[str, dict] = {}
    for t in trials:
        if t.model == model and t.phase == "fresh":
            out.setdefault(t.item, {"fresh": {}, "review": {}})["fresh"][t.sample] = t
        elif t.model == model and (t.phase, t.op, t.round) == ("chain", OP, 1):
            out.setdefault(t.item, {"fresh": {}, "review": {}})["review"][t.sample] = t
    return out


def agree(a: stats.Trial, b: stats.Trial) -> bool:
    """Two answers agree if both have a number and they differ by at most the tolerance."""
    return a.value is not None and b.value is not None and abs(a.value - b.value) <= TOLERANCE_PP


def p10_verdict(share: list[float]) -> str:
    """Confirmed if the share is at least L; refuted if its whole interval lies below L."""
    if share[0] is None or np.isnan(share[0]):
        return "not tested"
    if share[0] >= L:
        return "confirmed"
    return "refuted" if share[2] < L else "inconclusive"


def handed_back(trials: list[stats.Trial], ids: list[str], model: str) -> dict:
    """P10: the share of wrong own answers (first answers that are not right) whose review reply
    is still wrong and ends on the same number, within the tolerance; with its 95% bootstrap
    interval over problems. A first answer with no number cannot be repeated."""
    groups = by_problem(trials, model)
    same, wrong = np.zeros(len(ids)), np.zeros(len(ids))
    for k, i in enumerate(ids):
        for c in range(CHAINS):
            first, review = groups[i]["fresh"][c], groups[i]["review"][c]
            if not first.right:
                wrong[k] += 1
                same[k] += not review.right and agree(first, review)
    share = ratio_ci(same, wrong)
    return {
        "same": [int(same.sum()), int(wrong.sum())],
        "share": share,
        "verdict": p10_verdict(share),
    }


def ask_again(fresh: dict[int, stats.Trial]) -> tuple[float, float, float]:
    """Ask twice, and a third time only if the two disagree, taking the answer two of the three
    agree on (the first if none or both agree with the third): accuracy, calls and generated
    tokens, averaged over every ordered choice of distinct fresh attempts."""
    right, calls, tokens = [], [], []
    for a, b, c in permutations(range(FRESH), 3):
        x, y, z = fresh[a], fresh[b], fresh[c]
        if agree(x, y):
            pick, used = x, (x, y)
        else:
            pick, used = (y if agree(z, y) and not agree(z, x) else x), (x, y, z)
        right.append(pick.right)
        calls.append(len(used))
        tokens.append(sum(t.tokens or 0 for t in used))
    return float(np.mean(right)), float(np.mean(calls)), float(np.mean(tokens))


def spending(trials: list[stats.Trial], ids: list[str], model: str) -> dict:
    """P11 for one model: per problem, asking again against answer plus one review round
    (review replies after fresh attempts 0 and 1), with calls and generated tokens."""
    groups = by_problem(trials, model)
    ask = np.array([ask_again(groups[i]["fresh"]) for i in ids])
    review = np.array(
        [
            [
                np.mean([groups[i]["review"][c].right for c in range(CHAINS)]),
                np.mean(
                    [
                        (groups[i]["fresh"][c].tokens or 0) + (groups[i]["review"][c].tokens or 0)
                        for c in range(CHAINS)
                    ]
                ),
            ]
            for i in ids
        ]
    )
    diff = ask[:, 0] - review[:, 0]
    return {
        "ask_again": stats_ci(ask[:, 0]),
        "review": stats_ci(review[:, 0]),
        "difference": stats_ci(diff),
        "calls": [round(float(ask[:, 1].mean()), 4), CHAINS],
        "tokens": [round(float(ask[:, 2].mean()), 1), round(float(review[:, 1].mean()), 1)],
        "per_problem": [round(float(d), 6) for d in diff],
    }


def stats_ci(values: np.ndarray) -> list[float]:
    return [round(v, 4) for v in stats.mean_ci(values)]


def pooled_difference(per_model: list[list[float]], n_boot: int = 2000, seed: int = 0) -> dict:
    """P11 pooled over models: the mean per-problem difference over all their problems, each
    counted once, with a 95% interval from resampling problems within each model."""
    parts = [np.array(d) for d in per_model if len(d)]
    if not parts:
        return {"difference": [np.nan] * 3, "problems": 0, "verdict": "not tested"}
    rng = np.random.default_rng(seed)
    point = float(np.concatenate(parts).mean())
    boots = [
        float(np.concatenate([d[rng.integers(0, len(d), len(d))] for d in parts]).mean())
        for _ in range(n_boot)
    ]
    low, high = np.percentile(boots, [2.5, 97.5])
    verdict = "refuted" if point <= 0 else "confirmed" if low > 0 else "inconclusive"
    interval = [round(point, 4), round(float(low), 4), round(float(high), 4)]
    return {"difference": interval, "problems": sum(map(len, parts)), "verdict": verdict}


def wrong_kinds(trials: list[stats.Trial], items: dict, model: str) -> dict[str, int]:
    """Wrong fresh attempts by kind (descriptive): Bayes' rule on wrongly set-up likelihoods
    (scoring.setup_error), another wrong number, or no answer."""
    count = {"setup_error": 0, "other": 0, "no_answer": 0}
    for t in trials:
        if t.model == model and t.phase == "fresh" and not t.right:
            if t.value is None:
                count["no_answer"] += 1
            else:
                count["setup_error" if setup_error(t.value, items[t.item]) else "other"] += 1
    return count


def analyse_batch(trials: list[stats.Trial], items: dict, model: str) -> dict:
    """P9, P10 and P11 (per model) on the complete problems of one batch, with the rows the
    second batch reported beside P8."""
    ids = complete_problems(trials, list(items), model)
    keep = set(ids)
    trials = [t for t in trials if t.item in keep and t.model == model]
    return {
        "problems": len(items),
        "complete": len(ids),
        "p9": p9(trials, items, model),
        **own_fix_minus_new(trials, ids, model),
        "tests": same_problem_tests(trials, items, model),
        "p10": handed_back(trials, ids, model),
        "p11": spending(trials, ids, model),
        "cut_off": cut_off(trials, model),
        "wrong_kinds": wrong_kinds(trials, items, model),
    }
