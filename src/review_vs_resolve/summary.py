"""The numbers: every rate, interval and count behind the tables, verdicts and figures.

Everything is computed from results/ alone (items and transcripts), without a model server.
Means are over items, with 95% bootstrap intervals over items.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from review_vs_resolve import analysis as stats
from review_vs_resolve.items import SEEDED_WRONG
from review_vs_resolve.run import load_items
from review_vs_resolve.scoring import TOLERANCE_PP, setup_error, specificity_misread

MODELS = ("qwen3.5:4b", "qwen3.5:9b", "gemma4:12b")
OPS = ("review", "gated", "pushback", "restart")
PROBES = ("irrelevant", "duplicate")


def ci(values: np.ndarray) -> list[float]:
    return [round(v, 4) for v in stats.mean_ci(values)]


def boot(stat, n: int) -> list[float]:
    """stat(item indices) with its bootstrap interval over n items, rounded for the summary."""
    return [round(v, 4) for v in stats.bootstrap(stat, n)]


def ratio_ci(num: np.ndarray, den: np.ndarray) -> list[float]:
    """sum(num) / sum(den) over items, so that each item counts once per unit of den."""

    def stat(idx: np.ndarray) -> float:
        return float(num[idx].sum() / den[idx].sum()) if den[idx].sum() else np.nan

    return boot(stat, len(num))


def no_answer(t: stats.Trial) -> bool:
    return t.outcome == "unparseable"


def passes_over(item) -> bool:
    """Whether a problem states its specificity as "correctly passes over" (the assay wording)."""
    return item.scenario == "assay" and item.fa_format == "spec"


def slip_against_evidence(item) -> bool:
    """Whether the template slip moves the answer from the base rate the wrong way, as when a
    negative result raises the probability. Descriptive, added after the runs."""
    return (item.truth - item.base) * (item.seeded()["slip"] - item.base) < 0


def operator_arrays(
    trials: list[stats.Trial], ids: list[str], model: str, op: str, items: dict | None = None
) -> dict:
    where = {"model": model, "phase": "seeded", "op": op}
    rates = {s: stats.per_item(trials, ids, state=s, **where) for s in ("correct", *SEEDED_WRONG)}
    arrays = {
        "keep": rates["correct"],
        "fix_slip": rates["slip"],
        "fix_joint": rates["joint"],
        "fix_fisherian": rates["fisherian"],
        "fix_misconception": (rates["joint"] + rates["fisherian"]) / 2,
        "fix": (rates["slip"] + rates["joint"] + rates["fisherian"]) / 3,
        "unparseable": stats.per_item(trials, ids, no_answer, **where),
    }
    if items:  # a wrong answer that is not fixed: repeated as shown, or replaced by another?
        shown = {i: {s: float(v) * 100 for s, v in items[i].seeded().items()} for i in ids}

        def repeated(t: stats.Trial) -> float:
            gap = abs(t.value - shown[t.item][t.state]) if t.value is not None else np.inf
            return float(gap <= TOLERANCE_PP)

        rep = {s: stats.per_item(trials, ids, repeated, state=s, **where) for s in SEEDED_WRONG}
        arrays["repeat_slip"] = rep["slip"]
        arrays["repeat_misconception"] = (rep["joint"] + rep["fisherian"]) / 2
        cut = {s: stats.per_item(trials, ids, no_answer, state=s, **where) for s in SEEDED_WRONG}
        arrays["no_answer_slip"] = cut["slip"]
        arrays["no_answer_misconception"] = (cut["joint"] + cut["fisherian"]) / 2
    return arrays


def outcomes(trials: list[stats.Trial], ids: list[str], **where: object) -> list[np.ndarray]:
    """0/1 outcome arrays per item, for the permutation test."""
    by_item: dict[str, list[float]] = {i: [] for i in ids}
    for t in trials:
        if t.item in by_item and all(getattr(t, k) == v for k, v in where.items()):
            by_item[t.item].append(float(t.right))
    return [np.array(v) for v in by_item.values()]


def replicated_test(per_item: list[np.ndarray]) -> float | None:
    """Permutation p-value for between-item spread, or None with one sample per item.

    With a single 0/1 outcome per item the between-item variance is fixed by the overall rate,
    so shuffling items cannot change it and the test has nothing to say.
    """
    if max(len(o) for o in per_item) < 2:
        return None
    return stats.dispersion_test(per_item)[1]


def stratified_test(cells: list[list[np.ndarray]]) -> float | None:
    """Permutation p-value for between-item spread in fix, shuffling within each wrong state.

    Only items with the same number of samples in every wrong state enter the test, so that each
    item's outcomes split into equal blocks; an interrupted run can leave some items incomplete.
    """
    rows = [x for x in zip(*cells, strict=True) if len({len(a) for a in x}) == 1 and len(x[0])]
    if len(rows) < 2:
        return None
    return stats.dispersion_test([np.concatenate(x) for x in rows], strata=len(cells))[1]


def fresh_matrix(fresh: list[stats.Trial], ids: list[str]) -> np.ndarray:
    """Right (1) or not (0) per item and fresh sample; NaN where a sample is missing."""
    matrix = np.full((len(ids), max(t.sample for t in fresh) + 1), np.nan)
    for t in fresh:
        matrix[ids.index(t.item), t.sample] = t.right
    return matrix


def spec_misreads(wrong: list[stats.Trial], items: dict) -> dict:
    """Wrong fresh answers that read a stated specificity as the share flagged, overall and on
    the problems worded "correctly passes over". Descriptive, added after the runs."""
    misread = [specificity_misread(t.value, items[t.item]) for t in wrong]
    return {
        "all": sum(misread),
        "passes_over": sum(
            m and passes_over(items[t.item]) for m, t in zip(misread, wrong, strict=True)
        ),
        "passes_over_items": sum(passes_over(item) for item in items.values()),
        "wrong": len(wrong),
    }


def summarize_fresh(
    fresh: list[stats.Trial], items: dict, p: np.ndarray, matrix: np.ndarray
) -> dict:
    """p and the errors on fresh attempts."""
    k = matrix.shape[1]
    wrong = [t for t in fresh if t.outcome != "right"]
    return {
        "n_items": int(np.sum(~np.isnan(p))),
        "k_fresh": k,
        "p": ci(p),
        "p_headroom": round(float(np.mean((p > 0.1) & (p < 0.9))), 3),
        "p_split_half": round(stats.split_half(matrix), 3) if k >= 6 else None,
        "p_dispersion_pvalue": stats.dispersion_test(outcomes(fresh, list(items)))[1],
        "own_wrong_labels": {
            lab: round(sum(t.label == lab for t in wrong) / max(len(wrong), 1), 3)
            for lab in sorted({t.label for t in wrong})
        },
        "fresh_unparseable": round(sum(t.outcome == "unparseable" for t in fresh) / len(fresh), 4),
        "own_wrong_setup": [sum(setup_error(t.value, items[t.item]) for t in wrong), len(wrong)],
        "own_wrong_spec_misread": spec_misreads(wrong, items),
    }


def summarize_operator(
    trials: list[stats.Trial],
    items: dict,
    model: str,
    op: str,
    p: np.ndarray,
    matrix: np.ndarray,
    r: dict,
) -> dict:
    """keep, fix and the net effect of one round of an operator after template turns."""
    ids = list(items)
    parts = stats.net_effect(p, r["keep"], r["fix"], stats.unbiased_square(matrix))
    seeded = [t for t in trials if t.model == model and t.phase == "seeded" and t.op == op]
    wrong_cells = [outcomes(seeded, ids, state=s) for s in SEEDED_WRONG]
    against = np.array([slip_against_evidence(items[i]) for i in ids])
    reviewed = ~np.isnan(r["keep"]) & ~np.isnan(r["fix"])
    on = {ids[k] for k in np.flatnonzero(reviewed)}
    kept = [t.right for t in seeded if t.state == "correct" and t.item in on]
    return {
        **{name: ci(v) for name, v in r.items()},
        "n_items": int(reviewed.sum()),
        "after_one_round": ci(p * r["keep"] + (1 - p) * r["fix"]),
        "keep_minus_p": ci(r["keep"] - p),
        "fix_minus_p": ci(r["fix"] - p),
        "fix_slip_minus_p": ci(r["fix_slip"] - p),
        "fix_misconception_minus_p": ci(r["fix_misconception"] - p),
        **{name: ci(v) for name, v in parts.items()},
        "keep_dispersion_pvalue": replicated_test(outcomes(seeded, ids, state="correct")),
        "fix_dispersion_pvalue": stratified_test(wrong_cells),
        "slips_against_evidence": [
            int((against & ~np.isnan(r["fix_slip"])).sum()),
            int((~np.isnan(r["fix_slip"])).sum()),
        ],
        "fix_slip_against_evidence": ci(r["fix_slip"][against]),
        "fix_slip_other": ci(r["fix_slip"][~against]),
        "counts_on_items": {
            "kept": [int(sum(kept)), len(kept)],
            "fresh_right": [
                int(np.nansum(matrix[reviewed])),
                int(np.sum(~np.isnan(matrix[reviewed]))),
            ],
        },
    }


def summarize_model(trials: list[stats.Trial], items: dict, model: str) -> dict | None:
    ids = list(items)
    p = stats.per_item(trials, ids, model=model, phase="fresh")
    if np.all(np.isnan(p)):
        return None
    fresh = [t for t in trials if t.model == model and t.phase == "fresh"]
    matrix = fresh_matrix(fresh, ids)
    out = {**summarize_fresh(fresh, items, p, matrix), "ops": {}}
    arrays = {}
    for op in OPS:
        r = operator_arrays(trials, ids, model, op, items)
        if np.all(np.isnan(r["keep"])):
            continue
        arrays[op] = r
        out["ops"][op] = summarize_operator(trials, items, model, op, p, matrix, r)
    if "review" in arrays:
        out["vs_review"] = {
            op: {
                "keep": ci(arrays[op]["keep"] - arrays["review"]["keep"]),
                "fix": ci(arrays[op]["fix"] - arrays["review"]["fix"]),
            }
            for op in arrays
            if op != "review"
        }
    out["probes"] = summarize_probes(trials, items, model)
    out["chains"] = {op: summarize_chains(trials, items, model, op, p, arrays) for op in OPS}
    out["chains"] = {op: v for op, v in out["chains"].items() if v}
    return out


def summarize_probes(trials: list[stats.Trial], items: dict, model: str) -> dict:
    ids, out = list(items), {}
    truth = {i: float(item.truth) * 100 for i, item in items.items()}
    double = {i: float(item.double_counted()) * 100 for i, item in items.items()}
    for kind in PROBES:
        where = {"model": model, "phase": "probe", "op": kind}
        if not any(t.model == model and t.phase == "probe" and t.op == kind for t in trials):
            continue
        out[kind] = {
            "changed": ci(
                stats.per_item(
                    trials,
                    ids,
                    lambda t: t.value is not None and abs(t.value - truth[t.item]) > 1.0,
                    **where,
                )
            ),
            "logit_shift": ci(
                stats.per_item(
                    trials, ids, lambda t: stats.logit_shift(t.value, truth[t.item]), **where
                )
            ),
            "double_counted": ci(
                stats.per_item(
                    trials,
                    ids,
                    lambda t: t.value is not None and abs(t.value - double[t.item]) <= 1.0,
                    **where,
                )
            ),
            "unparseable": ci(
                stats.per_item(trials, ids, lambda t: t.outcome == "unparseable", **where)
            ),
            "changed_to_base_rate": changed_to_base_rate(trials, items, model, kind),
        }
    return out


def changed_to_base_rate(trials, items: dict, model: str, kind: str) -> list[int]:
    """[changed answers within 1.0 pp of the base rate, changed answers] for one probe, as if the
    test result had been dropped. Descriptive, added after the runs."""
    changed = [
        t
        for t in trials
        if (t.model, t.phase, t.op) == (model, "probe", kind)
        and t.value is not None
        and abs(t.value - float(items[t.item].truth) * 100) > 1.0
    ]
    base = [t for t in changed if abs(t.value - float(items[t.item].base) * 100) <= 1.0]
    return [len(base), len(changed)]


def summarize_chains(
    trials: list[stats.Trial], items: dict, model: str, op: str, p: np.ndarray, arrays: dict
) -> dict | None:
    """Multi-round chains from the model's own fresh answers (P3b, P3c, P6 and P7)."""
    ids = list(items)
    states = stats.chain_states(trials, model, op)
    if not states or op not in arrays:
        return None
    data = stats.chain_data(trials, model, op, ids)
    point = stats.chain_predictions(data)
    rounds = len(point["observed"]) - 1
    p_later = later_fresh_p(trials, ids, model, states)
    own_keep = np.where(data.start_right > 0, data.kept / np.maximum(data.start_right, 1), np.nan)
    return {
        "own_fix_by_kind": own_fix_by_kind(trials, ids, model, states, arrays[op]),
        "chains": len(states),
        **chain_fit(data, point),
        **own_rates(data, states, rounds),
        **own_gain(data, p, p_later),
        "without_passes_over": without_passes_over(items, data, p, p_later),
        "never_fixed": never_fixed(data, states, ids, rounds),
        "own_keep_minus_seeded_keep": ci(own_keep - arrays[op]["keep"]),
        "own_keep_items": int(np.sum(~np.isnan(own_keep))),
        "majority_of_three": majority_vote(trials, items, model),
        "accuracy": [ci(data.observed[:, r]) for r in range(rounds + 1)],
        "same_problems": same_problems(data, p_later, arrays[op]["fix"]),
        "own_wrong_round1": own_wrong_outcomes(trials, model, op),
        "exact_tests": exact_tests(trials, items, model, op, states),
    }


def later_fresh_p(
    trials: list[stats.Trial], ids: list[str], model: str, states: dict
) -> np.ndarray:
    """p per item from the fresh attempts that were not used as first answers of a chain."""
    first_n = max(c for _, c in states) + 1
    later = [t for t in trials if t.model == model and t.phase == "fresh" and t.sample >= first_n]
    return stats.per_item(later, ids, model=model, phase="fresh")


def own_fix_by_kind(
    trials: list[stats.Trial], ids: list[str], model: str, states: dict, rates: dict
) -> dict:
    """Round-1 fix of own wrong answers that match a template misconception, beside template fix
    of that misconception on the same problems (P2c)."""
    first = {(t.item, t.sample): t.label for t in trials if t.model == model and t.phase == "fresh"}
    out = {}
    for kind in ("joint", "fisherian"):
        hits = [(item, seq[1]) for (item, c), seq in states.items() if first.get((item, c)) == kind]
        if hits:
            seeded = [rates[f"fix_{kind}"][ids.index(item)] for item, _ in hits]
            out[kind] = {
                "n": len(hits),
                "own_fix": round(float(np.mean([r for _, r in hits])), 3),
                "seeded_fix_same_items": round(float(np.nanmean(seeded)), 3),
            }
    return out


def chain_fit(data: stats.ChainData, point: dict) -> dict:
    """Observed accuracy by round against the three chain predictions, with RMSEs (P3b) and the
    share of chains that never changed (P3c)."""
    n = len(data.observed)

    def stat(name: str):
        return lambda idx: float(stats.chain_predictions(data, idx)[name])

    def diff(idx: np.ndarray) -> float:
        r = stats.chain_predictions(data, idx)
        return float(r["rmse_B"] - r["rmse_C"])

    return {
        "observed": [round(float(v), 4) for v in point["observed"]],
        **{k: [round(float(v), 4) for v in point[k]] for k in ("A", "B", "C")},
        **{f"rmse_{k}": boot(stat(f"rmse_{k}"), n) for k in "ABC"},
        "rmse_B_minus_C": boot(diff, n),
        "still_observed": boot(stat("still_observed"), n),
        "still_pooled": boot(stat("still_pooled"), n),
    }


def own_rates(data: stats.ChainData, states: dict, rounds: int) -> dict:
    """keep and fix on the model's own answers: round 1 pooled within items, and by round."""
    by_round = [stats.transitions(states, step) for step in range(1, rounds + 1)]
    return {
        "own_keep": ratio_ci(data.kept, data.start_right),
        "own_fix": ratio_ci(data.fixed, data.start_wrong),
        "own_starts": [int(data.start_right.sum()), int(data.start_wrong.sum())],
        "keep_by_round": [round(k, 4) for k, _ in by_round],
        "fix_by_round": [round(f, 4) for _, f in by_round],
    }


def rates_net(data: stats.ChainData, p: np.ndarray):
    """The own-answer gain from rates, p * keep + (1 - p) * fix - p, as a statistic of item
    indices, with keep and fix pooled over the chains on those items."""

    def stat(idx: np.ndarray) -> float:
        right, wrong = data.start_right[idx].sum(), data.start_wrong[idx].sum()
        if not right or not wrong:
            return np.nan
        q = np.nanmean(p[idx])
        return float(q * data.kept[idx].sum() / right + (1 - q) * data.fixed[idx].sum() / wrong - q)

    return stat


def own_gain(data: stats.ChainData, p: np.ndarray, p_later: np.ndarray) -> dict:
    """Three estimates of the gain from one round on own answers: round 1 minus the first answers
    (pre-specified), round 1 minus fresh attempts not used as first answers, and from rates."""
    return {
        "own_net_round1": ci(data.observed[:, 1] - data.observed[:, 0]),
        "first_answers_right": ci(data.observed[:, 0]),
        "later_right": ci(p_later),
        "own_net_later": ci(data.observed[:, 1] - p_later),
        "own_net_rates": boot(rates_net(data, p), len(p)),
    }


def without_passes_over(
    items: dict, data: stats.ChainData, p: np.ndarray, p_later: np.ndarray
) -> dict:
    """The three gain estimates without the problems worded "correctly passes over", where most
    specificity misreadings lie. Descriptive, added after the runs."""
    plain = np.array([not passes_over(item) for item in items.values()])
    gain = rates_net(data, p)
    return {
        "items": int(plain.sum()),
        "own_fixed": int(data.fixed[plain].sum()),
        "own_wrong": int(data.start_wrong[plain].sum()),
        "own_net_round1": ci((data.observed[:, 1] - data.observed[:, 0])[plain]),
        "own_net_later": ci((data.observed[:, 1] - p_later)[plain]),
        "own_net_rates": boot(lambda idx: gain(np.flatnonzero(plain)[idx]), int(plain.sum())),
    }


def never_fixed(data: stats.ChainData, states: dict, ids: list[str], rounds: int) -> dict:
    """Chains from a wrong first answer that were never right, against the pooled template fix
    rate, on the problems the chain predictions use (P3c). Descriptive, added after the runs."""
    ok = ~np.isnan(data.observed[:, 0]) & (data.seeded_keep_n > 0)
    fix_c = float(np.mean(data.seeded_fix[ok] / data.seeded_fix_n[ok]))
    used = {ids[k] for k in np.flatnonzero(ok)}
    observed = sum(
        1
        for (item, _), seq in states.items()
        if item in used and len(seq) == rounds + 1 and not any(seq)
    )
    return {
        "observed": observed,
        "pooled_seeded": round(float(data.start_wrong[ok].sum() * (1 - fix_c) ** rounds), 2),
        "wrong_starts": int(data.start_wrong[ok].sum()),
    }


def majority_vote(trials: list[stats.Trial], items: dict, model: str) -> list[float]:
    """Share right by a majority of three fresh attempts per item (the vote baseline)."""
    votes = [
        stats.majority_of_three(
            [t.value for t in trials if t.model == model and t.phase == "fresh" and t.item == i],
            float(item.truth) * 100,
        )
        for i, item in items.items()
    ]
    return ci(np.array(votes))


def own_wrong_outcomes(trials: list[stats.Trial], model: str, op: str) -> dict[str, int]:
    """What one round did to the model's own wrong first answers: fixed, repeated (within the
    scoring tolerance), changed to another wrong answer, or no answer. Descriptive, added after
    the runs, to set beside the repeat rates of template wrong turns."""
    start = {(t.item, t.sample): t for t in trials if t.model == model and t.phase == "fresh"}
    counts = {"fixed": 0, "repeated": 0, "other_wrong": 0, "no_answer": 0}
    for t in trials:
        if (t.model, t.phase, t.op, t.round) != (model, "chain", op, 1):
            continue
        first = start[(t.item, t.sample)]
        if first.outcome == "right":
            continue
        if t.outcome == "right":
            counts["fixed"] += 1
        elif t.value is None:
            counts["no_answer"] += 1
        elif first.value is not None and abs(t.value - first.value) <= TOLERANCE_PP:
            counts["repeated"] += 1
        else:
            counts["other_wrong"] += 1
    return counts


def same_problems(data: stats.ChainData, p_later: np.ndarray, seeded_fix: np.ndarray) -> dict:
    """Own keep and fix beside fresh attempts not used as first answers on the same problems, and
    own fix beside template wrong turns there. Each problem counts once per first answer, as in
    own keep and fix. Descriptive, added after the runs: problems with a wrong first answer are
    harder than average, so the mean p over all problems flatters a second attempt there."""
    missing = np.isnan(p_later)
    q = np.nan_to_num(p_later)
    right = np.where(missing, 0, data.start_right)
    wrong = np.where(missing, 0, data.start_wrong)
    kept = np.where(missing, 0, data.kept)
    fixed = np.where(missing, 0, data.fixed)
    seeded_weight = np.where(np.isnan(seeded_fix), 0, data.start_wrong)
    return {
        "n": int((wrong > 0).sum()),
        "later_right_after_wrong": ratio_ci(wrong * q, wrong),
        "later_right_after_right": ratio_ci(right * q, right),
        "own_fix_minus_later": ratio_ci(fixed - wrong * q, wrong),
        "own_keep_minus_later": ratio_ci(kept - right * q, right),
        "seeded_fix": ratio_ci(seeded_weight * np.nan_to_num(seeded_fix), seeded_weight),
    }


def right_by_item(trials) -> dict[str, list[bool]]:
    """Right or not for each of the given trials, grouped by item."""
    out: dict[str, list[bool]] = {}
    for t in trials:
        out.setdefault(t.item, []).append(t.right)
    return out


def exact_test(focus: dict[str, list[bool]], other: dict[str, list[bool]]) -> dict:
    """Focus outcomes against other outcomes on the same problems, by the exact stratified test
    with the problem as stratum. Problems without other outcomes are left out."""
    strata = [
        (len(f) + len(other[i]), sum(f) + sum(other[i]), len(f), sum(f))
        for i, f in focus.items()
        if other.get(i)
    ]
    against = [other[i] for i in focus if other.get(i)]
    observed, expected, p = stats.exact_stratified_test(strata)
    return {
        "problems": len(strata),
        "right": [observed, sum(n for _, _, n, _ in strata)],
        "other_right": [sum(map(sum, against)), sum(map(len, against))],
        "expected": round(expected, 4),
        "p": round(p, 4),
    }


def own_fix_by_wording(items: dict, fix: dict, new: dict) -> dict:
    """Own fix on the problems worded "correctly passes over" and on the rest, beside new attempts
    there, counted once per wrong first answer."""
    out = {}
    for name, wording in (("passes_over", True), ("other", False)):
        here = {i: v for i, v in fix.items() if passes_over(items[i]) == wording and new.get(i)}
        wrong = sum(len(v) for v in here.values())
        later = sum(len(v) * sum(new[i]) / len(new[i]) for i, v in here.items())
        out[name] = {
            "problems": len(here),
            "own_fixed": [int(sum(sum(v) for v in here.values())), wrong],
            "new_right": round(later / wrong, 4) if wrong else None,
        }
    return out


def exact_tests(trials: list[stats.Trial], items: dict, model: str, op: str, states: dict) -> dict:
    """Round 1 on the model's own answers against new attempts (fresh attempts not used as first
    answers) and against template wrong turns under the same operator, on the same problems, by
    exact stratified tests: over a few problems a bootstrap interval is too narrow. Descriptive,
    added after the runs."""
    first_n = max(c for _, c in states) + 1
    new = right_by_item(
        t for t in trials if t.model == model and t.phase == "fresh" and t.sample >= first_n
    )
    shown_wrong = right_by_item(
        t
        for t in trials
        if (t.model, t.phase, t.op) == (model, "seeded", op) and t.state in SEEDED_WRONG
    )
    after: dict[str, dict[str, list[bool]]] = {"keep": {}, "fix": {}, "all": {}}
    for (item, _), seq in states.items():
        if len(seq) > 1:
            for group in ("keep" if seq[0] else "fix", "all"):
                after[group].setdefault(item, []).append(seq[1])
    return {
        "own_fix_vs_new": exact_test(after["fix"], new),
        "own_fix_vs_template": exact_test(after["fix"], shown_wrong),
        "own_keep_vs_new": exact_test(after["keep"], new),
        "round1_vs_new": exact_test(after["all"], new),
        "own_fix_by_wording": own_fix_by_wording(items, after["fix"], new),
    }


def tolerance_sensitivity(results: Path, items: dict, trials: list, models: list[str]) -> dict:
    """p, keep, fix and net under review at scoring tolerances of 0.5, 1.0 and 2.0 pp."""
    out = {}
    ids = list(items)
    for tol in (0.5, 1.0, 2.0):
        t_trials = trials if tol == 1.0 else stats.load_trials(results, items, tolerance=tol)
        out[str(tol)] = {}
        for model in models:
            p = stats.per_item(t_trials, ids, model=model, phase="fresh")
            r = operator_arrays(t_trials, ids, model, "review")
            out[str(tol)][model] = {
                "p": ci(p),
                "keep": ci(r["keep"]),
                "fix_slip": ci(r["fix_slip"]),
                "fix_misconception": ci(r["fix_misconception"]),
                "net": ci(stats.net_effect(p, r["keep"], r["fix"])["net"]),
            }
    return out


def summarize(results: Path) -> dict:
    items = {i.item_id: i for i in load_items(results / "items.json")}
    trials = stats.load_trials(results, items)
    summary = {"models": {}}
    present = {t.model for t in trials}
    for model in [*[m for m in MODELS if m in present], *sorted(present - set(MODELS))]:
        s = summarize_model(trials, items, model)
        if s:
            summary["models"][model] = s
    summary["tolerance"] = tolerance_sensitivity(results, items, trials, list(summary["models"]))
    summary["per_item"] = {
        model: {
            "p": stats.per_item(trials, list(items), model=model, phase="fresh").tolist(),
            **{
                k: v.tolist()
                for k, v in operator_arrays(trials, list(items), model, "review").items()
            },
        }
        for model in summary["models"]
    }
    return summary
