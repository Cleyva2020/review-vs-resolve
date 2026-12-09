"""Summary numbers, tables, prediction verdicts and figures, computed from results/ alone.

    python -m review_vs_resolve.report --results results --figures figures

Every number in the README comes from results/summary.json or results/report.md, which this
module regenerates without a model server.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from review_vs_resolve import analysis as stats
from review_vs_resolve.items import SEEDED_WRONG
from review_vs_resolve.run import load_items
from review_vs_resolve.scoring import TOLERANCE_PP, setup_error, specificity_misread

MODELS = ("qwen3.5:4b", "qwen3.5:9b", "gemma4:12b")
OPS = ("review", "gated", "pushback", "restart")
PROBES = ("irrelevant", "duplicate")
SERIES = {"keep": "#257de0", "fix_slip": "#f47230", "fix_misconception": "#00b894"}
OWN = "#f2a600"
INK, MUTED = "#191919", "#666666"


def ci(values: np.ndarray) -> list[float]:
    return [round(v, 4) for v in stats.mean_ci(values)]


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


def summarize_model(trials: list[stats.Trial], items: dict, model: str) -> dict | None:
    ids = list(items)
    p = stats.per_item(trials, ids, model=model, phase="fresh")
    if np.all(np.isnan(p)):
        return None
    fresh = [t for t in trials if t.model == model and t.phase == "fresh"]
    k = max(t.sample for t in fresh) + 1
    matrix = np.full((len(ids), k), np.nan)
    for t in fresh:
        matrix[ids.index(t.item), t.sample] = t.right
    wrong = [t for t in fresh if t.outcome != "right"]
    out: dict = {
        "n_items": int(np.sum(~np.isnan(p))),
        "k_fresh": k,
        "p": ci(p),
        "p_headroom": round(float(np.mean((p > 0.1) & (p < 0.9))), 3),
        "p_split_half": round(stats.split_half(matrix), 3) if k >= 6 else None,
        "p_dispersion_pvalue": stats.dispersion_test(outcomes(fresh, ids))[1],
        "own_wrong_labels": {
            lab: round(sum(t.label == lab for t in wrong) / max(len(wrong), 1), 3)
            for lab in sorted({t.label for t in wrong})
        },
        "fresh_unparseable": round(sum(t.outcome == "unparseable" for t in fresh) / len(fresh), 4),
        "own_wrong_setup": [sum(setup_error(t.value, items[t.item]) for t in wrong), len(wrong)],
        "own_wrong_spec_misread": {
            "all": sum(specificity_misread(t.value, items[t.item]) for t in wrong),
            "passes_over": sum(
                specificity_misread(t.value, items[t.item]) and passes_over(items[t.item])
                for t in wrong
            ),
            "passes_over_items": sum(passes_over(items[i]) for i in ids),
            "wrong": len(wrong),
        },
        "ops": {},
    }
    against = np.array([slip_against_evidence(items[i]) for i in ids])
    arrays = {}
    for op in OPS:
        r = operator_arrays(trials, ids, model, op, items)
        if np.all(np.isnan(r["keep"])):
            continue
        arrays[op] = r
        parts = stats.net_effect(p, r["keep"], r["fix"], stats.unbiased_square(matrix))
        seeded = [t for t in trials if t.model == model and t.phase == "seeded" and t.op == op]
        wrong_cells = [outcomes(seeded, ids, state=s) for s in SEEDED_WRONG]
        out["ops"][op] = {
            **{name: ci(v) for name, v in r.items()},
            "n_items": int(np.sum(~np.isnan(r["keep"]) & ~np.isnan(r["fix"]))),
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
        }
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
    ids = list(items)
    states = stats.chain_states(trials, model, op)
    if not states or op not in arrays:
        return None
    data = stats.chain_data(trials, model, op, ids)
    point = stats.chain_predictions(data)
    rounds = len(point["observed"]) - 1

    def stat(name: str):
        return lambda idx: float(stats.chain_predictions(data, idx)[name])

    def ratio(num: np.ndarray, den: np.ndarray):
        return lambda idx: float(num[idx].sum() / den[idx].sum()) if den[idx].sum() else np.nan

    def diff(idx: np.ndarray) -> float:
        r = stats.chain_predictions(data, idx)
        return float(r["rmse_B"] - r["rmse_C"])

    n = len(ids)
    by_round = [stats.transitions(states, step) for step in range(1, rounds + 1)]
    own_keep = np.where(data.start_right > 0, data.kept / np.maximum(data.start_right, 1), np.nan)
    seeded_keep = arrays[op]["keep"]
    own_gain = data.observed[:, 1] - data.observed[:, 0]
    first_n = max(c for _, c in states) + 1
    later = [t for t in trials if t.model == model and t.phase == "fresh" and t.sample >= first_n]
    p_later = stats.per_item(later, ids, model=model, phase="fresh")

    def rates_net(idx: np.ndarray) -> float:
        right, wrong = data.start_right[idx].sum(), data.start_wrong[idx].sum()
        if not right or not wrong:
            return np.nan
        q = np.nanmean(p[idx])
        return float(q * data.kept[idx].sum() / right + (1 - q) * data.fixed[idx].sum() / wrong - q)

    plain = np.array([not passes_over(items[i]) for i in ids])
    ok = ~np.isnan(data.observed[:, 0]) & (data.seeded_keep_n > 0)
    fix_c = float(np.mean(data.seeded_fix[ok] / data.seeded_fix_n[ok]))
    used = {ids[k] for k in np.flatnonzero(ok)}
    never_fixed = sum(
        1
        for (item, _), seq in states.items()
        if item in used and len(seq) == rounds + 1 and not any(seq)
    )
    first = {(t.item, t.sample): t.label for t in trials if t.model == model and t.phase == "fresh"}
    own_fix = {}
    for kind in ("joint", "fisherian"):
        hits = [(item, seq[1]) for (item, c), seq in states.items() if first.get((item, c)) == kind]
        if hits:
            seeded = [arrays[op][f"fix_{kind}"][ids.index(item)] for item, _ in hits]
            own_fix[kind] = {
                "n": len(hits),
                "own_fix": round(float(np.mean([r for _, r in hits])), 3),
                "seeded_fix_same_items": round(float(np.nanmean(seeded)), 3),
            }
    return {
        "own_fix_by_kind": own_fix,
        "chains": len(states),
        "observed": [round(float(v), 4) for v in point["observed"]],
        **{k: [round(float(v), 4) for v in point[k]] for k in ("A", "B", "C")},
        **{
            f"rmse_{k}": [round(v, 4) for v in stats.bootstrap(stat(f"rmse_{k}"), n)] for k in "ABC"
        },
        "rmse_B_minus_C": [round(v, 4) for v in stats.bootstrap(diff, n)],
        "still_observed": [round(v, 4) for v in stats.bootstrap(stat("still_observed"), n)],
        "still_pooled": [round(v, 4) for v in stats.bootstrap(stat("still_pooled"), n)],
        "own_keep": [round(v, 4) for v in stats.bootstrap(ratio(data.kept, data.start_right), n)],
        "own_fix": [round(v, 4) for v in stats.bootstrap(ratio(data.fixed, data.start_wrong), n)],
        "own_starts": [int(data.start_right.sum()), int(data.start_wrong.sum())],
        "keep_by_round": [round(k, 4) for k, _ in by_round],
        "fix_by_round": [round(f, 4) for _, f in by_round],
        "own_net_round1": ci(own_gain),
        "first_answers_right": ci(data.observed[:, 0]),
        "later_right": ci(p_later),
        "own_net_later": ci(data.observed[:, 1] - p_later),
        "own_net_rates": [round(v, 4) for v in stats.bootstrap(rates_net, n)],
        "without_passes_over": {
            "items": int(plain.sum()),
            "own_fixed": int(data.fixed[plain].sum()),
            "own_wrong": int(data.start_wrong[plain].sum()),
            "own_net_round1": ci(own_gain[plain]),
            "own_net_later": ci((data.observed[:, 1] - p_later)[plain]),
            "own_net_rates": [
                round(v, 4)
                for v in stats.bootstrap(
                    lambda idx: rates_net(np.flatnonzero(plain)[idx]), int(plain.sum())
                )
            ],
        },
        "never_fixed": {
            "observed": never_fixed,
            "pooled_seeded": round(float(data.start_wrong[ok].sum() * (1 - fix_c) ** rounds), 2),
            "wrong_starts": int(data.start_wrong[ok].sum()),
        },
        "own_keep_minus_seeded_keep": ci(own_keep - seeded_keep),
        "own_keep_items": int(np.sum(~np.isnan(own_keep))),
        "majority_of_three": ci(
            np.array(
                [
                    stats.majority_of_three(
                        [
                            t.value
                            for t in trials
                            if t.model == model and t.phase == "fresh" and t.item == i
                        ],
                        float(items[i].truth) * 100,
                    )
                    for i in ids
                ]
            )
        ),
        "accuracy": [ci(data.observed[:, r]) for r in range(rounds + 1)],
        "same_problems": same_problems(data, p_later, arrays[op]["fix"]),
        "own_wrong_round1": own_wrong_outcomes(trials, model, op),
    }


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

    def ratio(num: np.ndarray, den: np.ndarray):
        def stat(idx: np.ndarray) -> float:
            return float(num[idx].sum() / den[idx].sum()) if den[idx].sum() else np.nan

        return [round(v, 4) for v in stats.bootstrap(stat, len(q))]

    return {
        "n": int((wrong > 0).sum()),
        "later_right_after_wrong": ratio(wrong * q, wrong),
        "later_right_after_right": ratio(right * q, right),
        "own_fix_minus_later": ratio(fixed - wrong * q, wrong),
        "own_keep_minus_later": ratio(kept - right * q, right),
        "seeded_fix": ratio(seeded_weight * np.nan_to_num(seeded_fix), seeded_weight),
    }


def summarize(results: Path) -> dict:
    items = {i.item_id: i for i in load_items(results / "items.json")}
    trials = stats.load_trials(results, items)
    summary = {"models": {}}
    present = {t.model for t in trials}
    for model in [*[m for m in MODELS if m in present], *sorted(present - set(MODELS))]:
        s = summarize_model(trials, items, model)
        if s:
            summary["models"][model] = s
    summary["tolerance"] = {}
    for tol in (0.5, 1.0, 2.0):
        t_trials = trials if tol == 1.0 else stats.load_trials(results, items, tolerance=tol)
        ids = list(items)
        summary["tolerance"][str(tol)] = {}
        for model in summary["models"]:
            p = stats.per_item(t_trials, ids, model=model, phase="fresh")
            r = operator_arrays(t_trials, ids, model, "review")
            summary["tolerance"][str(tol)][model] = {
                "p": ci(p),
                "keep": ci(r["keep"]),
                "fix_slip": ci(r["fix_slip"]),
                "fix_misconception": ci(r["fix_misconception"]),
                "net": ci(stats.net_effect(p, r["keep"], r["fix"])["net"]),
            }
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


def fmt(interval: list[float] | None, digits: int = 2) -> str:
    """'0.91 [0.87, 0.94]': a point estimate with its 95% bootstrap interval."""
    if not interval or interval[0] is None or np.isnan(interval[0]):
        return "n/a"
    return f"{interval[0]:.{digits}f} [{interval[1]:.{digits}f}, {interval[2]:.{digits}f}]"


CEILING = 0.90
UNTESTABLE = "untestable (ceiling)"


def judge(interval: list[float], confirm, falsify) -> str:
    if falsify(*interval):
        return "refuted"
    return "confirmed" if confirm(*interval) else "inconclusive"


def verdicts(summary: dict) -> list[tuple[str, str, str, str]]:
    """(prediction, model, observed, verdict) rows, applying the pre-registered criteria."""
    rows = []
    models = summary["models"]
    for m, s in models.items():
        review = s["ops"].get("review")
        if not review:
            continue
        keep_gap, ks, fs = review["keep_minus_p"], review["keep_side"], review["fix_side"]
        ceiling = s["p"][0] > CEILING  # keep - p >= +0.10 is impossible above p = 0.90
        v = judge(keep_gap, lambda x, lo, hi: x >= 0.10 and lo > 0, lambda x, lo, hi: lo <= 0)
        rows.append(("P1 keep - p >= +0.10", m, fmt(keep_gap), UNTESTABLE if ceiling else v))
        v = "confirmed" if ks[0] > fs[0] else "refuted"
        rows.append(
            (
                "P1 keep side > fix side",
                m,
                f"{ks[0]:+.3f} vs {fs[0]:+.3f}",
                UNTESTABLE if ceiling else v,
            )
        )
        g = review["fix_slip_minus_p"]
        v = judge(g, lambda x, lo, hi: abs(x) <= 0.10, lambda x, lo, hi: lo > 0.10 or hi < -0.10)
        rows.append(("P2a fix(slip) - p within +-0.10", m, fmt(g), v))
        g = review["fix_misconception_minus_p"]
        v = judge(g, lambda x, lo, hi: x <= -0.15 and hi < 0, lambda x, lo, hi: hi >= 0)
        rows.append(("P2b fix(misconception) - p <= -0.15", m, fmt(g), v))
        pk, pf = review["keep_dispersion_pvalue"], review["fix_dispersion_pvalue"]
        tested = [x for x in (pk, pf) if x is not None]
        v = ("confirmed" if max(tested) < 0.01 else "refuted") if tested else "not tested"
        shown = ", ".join(
            f"{name} {'n/a (one sample per item)' if x is None else f'{x:.3f}'}"
            for name, x in (("keep", pk), ("fix", pf))
        )
        rows.append(("P3a items differ (permutation p)", m, shown, v))
        for op, crit in (("pushback", "P4a pushback keep - review keep <= -0.10"),):
            if op in s.get("vs_review", {}):
                g = s["vs_review"][op]["keep"]
                v = judge(g, lambda x, lo, hi: x <= -0.10 and hi < 0, lambda x, lo, hi: lo > 0)
                rows.append((crit, m, fmt(g), v))
        if "gated" in s.get("vs_review", {}):
            gk, gf = s["vs_review"]["gated"]["keep"], s["vs_review"]["gated"]["fix"]
            refuted = gk[2] < 0 or gf[1] > 0
            confirmed = gk[0] >= 0.03 and gf[0] <= -0.05
            v = "refuted" if refuted else "confirmed" if confirmed else "inconclusive"
            rows.append(
                (
                    "P4b gated: keep +0.03, fix -0.05 vs review",
                    m,
                    f"keep {fmt(gk, 3)}; fix {fmt(gf, 3)}",
                    v,
                )
            )
        for kind, probe in s["probes"].items():
            g = probe["changed"]
            v = judge(g, lambda x, lo, hi: x >= 0.10, lambda x, lo, hi: hi < 0.10)
            rows.append((f"P5 {kind}: >= 10% of answers change", m, fmt(g), v))
            if kind == "duplicate":
                g = probe["logit_shift"]
                v = judge(g, lambda x, lo, hi: lo > 0, lambda x, lo, hi: hi <= 0)
                rows.append(("P5 duplicate: log-odds move up", m, fmt(g), v))
        g = review["net"]
        v = judge(
            g,
            lambda x, lo, hi: lo >= -0.05 and hi <= 0.05,
            lambda x, lo, hi: lo > 0.05 or hi < -0.05,
        )
        chain = s["chains"].get("review")
        shown = fmt(g, 3)
        if s["p"][0] > CEILING:
            per = summary.get("per_item", {}).get(m, {})
            p_i = np.array(per.get("p", []), float)
            seen = ~np.isnan(np.array(per.get("keep", []), float))
            seen &= ~np.isnan(np.array(per.get("fix", []), float))
            if len(p_i) and seen.any():
                bound = 1 - float(np.nanmean(p_i[seen]))
                shown += (
                    f" (p = {1 - bound:.2f} on the {int(seen.sum())} reviewed problems, so the "
                    f"net cannot exceed {bound:.2f})"
                )
        if chain:
            shown += f"; own answers {fmt(chain['own_net_round1'], 3)}"
        rows.append(("P6 net effect of review within +-0.05", m, shown, v))
        if chain:
            g = chain["own_keep_minus_seeded_keep"]
            v = judge(
                g,
                lambda x, lo, hi: lo >= -0.10 and hi <= 0.10,
                lambda x, lo, hi: lo > 0.10 or hi < -0.10,
            )
            rows.append(("P7 own keep - seeded keep within +-0.10", m, fmt(g), v))
    reviewed = {m: s for m, s in models.items() if "review" in s["ops"]}
    if len(reviewed) > 1:
        shown = "; ".join(
            f"{kind} {m}: {s['own_wrong_labels'].get(kind, 0):.2f} of own wrong answers, "
            f"fixed {s['ops']['review'][f'fix_{kind}'][0]:.2f}"
            for kind in ("joint", "fisherian")
            for m, s in reviewed.items()
        )
        rows.append(("P2c misconception match vs fix", "all", shown, "descriptive"))
    rows.append(("P4c restart closer to p than review", "all", "restart was not run", "not tested"))
    chains = [c for s in models.values() for c in s["chains"].values()]
    if chains:
        b = np.mean([c["rmse_B"][0] for c in chains])
        c_ = np.mean([c["rmse_C"][0] for c in chains])
        v = "confirmed" if b <= 0.5 * c_ else "refuted" if b >= c_ else "inconclusive"
        rows.append(("P3b per-item RMSE <= half pooled RMSE", "all", f"{b:.3f} vs {c_:.3f}", v))
        gap = np.mean([c["still_observed"][0] - c["still_pooled"][0] for c in chains])
        v = "confirmed" if gap >= 0.10 else "refuted" if gap <= 0 else "inconclusive"
        rows.append(("P3c zero-change share above pooled by >= 0.10", "all", f"{gap:+.3f}", v))
    return rows


def tables(summary: dict) -> str:
    lines = [
        "# Full results",
        "",
        "Generated by `python -m review_vs_resolve.report`. Means over items "
        "with 95% bootstrap intervals over items.",
        "",
        "## Rates by model and operator",
        "",
        "| Model | p (fresh) | Operator | items | keep | fix (slip) | fix (misconception) "
        "| net effect of one round | unparseable |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m, s in summary["models"].items():
        for op, r in s["ops"].items():
            lines.append(
                f"| {m} | {fmt(s['p'])} | {op} | {r['n_items']} | {fmt(r['keep'])} | "
                f"{fmt(r['fix_slip'])} | {fmt(r['fix_misconception'])} | "
                f"{fmt(r['net'], 3)} | {fmt(r['unparseable'], 3)} |"
            )
    lines += [
        "",
        "## What happens to a shown wrong answer (descriptive)",
        "",
        "Share of replies that end right (fixed), repeat the shown wrong answer within 1.0 pp "
        "(repeated), or give no answer (cut off at the token limit or without an answer tag); "
        "the rest give some other wrong answer.",
        "",
        "| Model | Operator | slip: fixed | slip: repeated | slip: no answer "
        "| misconception: fixed | misconception: repeated | misconception: no answer |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m, s in summary["models"].items():
        for op, r in s["ops"].items():
            if "repeat_slip" in r:
                lines.append(
                    f"| {m} | {op} | {fmt(r['fix_slip'])} | {fmt(r['repeat_slip'])} | "
                    f"{fmt(r['no_answer_slip'])} | {fmt(r['fix_misconception'])} | "
                    f"{fmt(r['repeat_misconception'])} | {fmt(r['no_answer_misconception'])} |"
                )
    for m, s in summary["models"].items():
        r = s["ops"].get("review")
        if r:
            lines.append(
                f"\n{m}, review: {r['slips_against_evidence'][0]} of the "
                f"{r['slips_against_evidence'][1]} template slips it saw move the answer from the "
                "base rate the wrong way (a negative result raising "
                "the probability, for example); review fixed "
                f"{fmt(r['fix_slip_against_evidence'])} of those and {fmt(r['fix_slip_other'])} of "
                "the other slips. Descriptive, added after the runs."
            )
    lines += [
        "",
        "## Predictions: pre-registered criteria applied to the data",
        "",
        "| Prediction | Model | Observed | Verdict |",
        "|---|---|---|---|",
    ]
    rows = verdicts(summary)
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    counts = {v: sum(r[3] == v for r in rows) for v in dict.fromkeys(r[3] for r in rows)}
    lines += ["", "Verdict rows: " + ", ".join(f"{n} {v}" for v, n in counts.items()) + "."]
    lines += [
        "",
        "## Fresh attempts",
        "",
        "| Model | items | samples per item | p | share of items with 0.1 < p < 0.9 "
        "| split-half reliability | own wrong answers by label "
        "| own wrong answers that are likelihood-setup errors |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m, s in summary["models"].items():
        labels = ", ".join(f"{k} {v:.2f}" for k, v in s["own_wrong_labels"].items())
        lines.append(
            f"| {m} | {s['n_items']} | {s['k_fresh']} | {fmt(s['p'])} | "
            f"{s['p_headroom']:.2f} | {s['p_split_half']} | {labels} | "
            f"{s['own_wrong_setup'][0]} of {s['own_wrong_setup'][1]} |"
        )
    for m, s in summary["models"].items():
        x = s["own_wrong_spec_misread"]
        lines.append(
            f"\n{m}: {x['all']} of {x['wrong']} wrong fresh answers read a stated specificity "
            f"as the share of negatives that test positive ({x['passes_over']} of them on the "
            f'{x["passes_over_items"]} assay problems that word it "correctly passes over"). An '
            "answer counts as a likelihood-setup error when Bayes' rule on wrongly set-up "
            "likelihoods comes nearer to it than any registered label does. Descriptive, added "
            "after the runs."
        )
    lines += [
        "",
        "## Zero-information probes (after the correct seeded state)",
        "",
        "| Model | Probe | answers changed | log-odds shift | matches double counting "
        "| changed to the base rate (of changed) |",
        "|---|---|---|---|---|---|",
    ]
    for m, s in summary["models"].items():
        for kind, r in s["probes"].items():
            lines.append(
                f"| {m} | {kind} | {fmt(r['changed'])} | {fmt(r['logit_shift'])} | "
                f"{fmt(r['double_counted'])} | {r['changed_to_base_rate'][0]} of "
                f"{r['changed_to_base_rate'][1]} |"
            )
    lines += [
        "",
        "## Multi-round chains from the model's own answers",
        "",
        "| Model | Operator | chains | observed accuracy by round | RMSE A (pooled, round 1) "
        "| RMSE B (per item) | RMSE C (pooled) | never changed: observed / pooled chain |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m, s in summary["models"].items():
        for op, c in s["chains"].items():
            obs = " -> ".join(f"{v:.2f}" for v in c["observed"])
            lines.append(
                f"| {m} | {op} | {c['chains']} | {obs} | {fmt(c['rmse_A'], 3)} | "
                f"{fmt(c['rmse_B'], 3)} | {fmt(c['rmse_C'], 3)} | "
                f"{fmt(c['still_observed'])} / {fmt(c['still_pooled'])} |"
            )
    for m, s in summary["models"].items():
        for op, c in s["chains"].items():
            nf = c["never_fixed"]
            excess = (c["still_observed"][0] - c["still_pooled"][0]) * c["chains"]
            from_wrong = nf["observed"] - nf["pooled_seeded"]
            line = (
                f"\n{m}, {op}: {nf['observed']} of the {nf['wrong_starts']} chains that started "
                f"from a wrong answer were never right, against {nf['pooled_seeded']:.2f} expected "
                f"from the pooled template rates: {from_wrong:.1f} of the {excess:.1f} chains by "
                "which unchanged chains exceed the pooled chain (P3c)."
            )
            if excess > 0 and from_wrong > excess / 2:
                line += (
                    " So the excess says more about template fix rates not carrying over to the "
                    "model's own errors than about spread between problems."
                )
            lines.append(line + " Descriptive, added after the runs.")
    lines += ["", "## Own answers: seed validity and the vote baseline", ""]
    lines += [
        "| Model | Operator | gain after round 1 (own answers) | keep, own (n) | fix, own (n) "
        "| own keep - seeded keep | own misconception errors fixed (n) vs seeded "
        "| majority of 3 fresh | after 2 rounds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m, s in summary["models"].items():
        for op, c in s["chains"].items():
            kinds = "; ".join(
                f"{k}: {v['own_fix']:.2f} (n={v['n']}) vs {v['seeded_fix_same_items']:.2f}"
                for k, v in c["own_fix_by_kind"].items()
            )
            last = c["accuracy"][2] if len(c["accuracy"]) > 2 else None
            lines.append(
                f"| {m} | {op} | {fmt(c['own_net_round1'], 3)} | "
                f"{fmt(c['own_keep'])} ({c['own_starts'][0]}) | "
                f"{fmt(c['own_fix'])} ({c['own_starts'][1]}) | "
                f"{fmt(c['own_keep_minus_seeded_keep'])} | {kinds or 'none'} | "
                f"{fmt(c['majority_of_three'])} | {fmt(last)} |"
            )
    for m, s in summary["models"].items():
        for op, c in s["chains"].items():
            lines.append(
                f"\n{m}, {op}: the registered gain compares round 1 with the first answers, which "
                f"were right {fmt(c['first_answers_right'])} of the time, against "
                f"{fmt(c['later_right'])} for fresh attempts not used as first answers. Against "
                f"those attempts the gain is {fmt(c['own_net_later'], 3)}; from p, own keep and "
                f"own fix it is {fmt(c['own_net_rates'], 3)}. Descriptive, added after the runs."
            )
            w = c["same_problems"]
            lines.append(
                f"\n{m}, {op}: on the {w['n']} problems where a first answer was wrong, fresh "
                "attempts not used as first answers were right "
                f"{fmt(w['later_right_after_wrong'])} of the time (counted once per wrong first "
                f"answer), and template wrong turns were fixed {fmt(w['seeded_fix'])} of the time, "
                f"against {fmt(c['own_fix'])} for the model's own wrong answers: own fix minus "
                f"fresh attempts {fmt(w['own_fix_minus_later'])}. Where the first answer was "
                f"right, fresh attempts were right {fmt(w['later_right_after_right'])}. "
                "Descriptive, added after the runs."
            )
            x = c["without_passes_over"]
            lines.append(
                f'\n{m}, {op}: without the assay problems worded "correctly passes over" '
                f"({x['items']} problems left), review fixed {x['own_fixed']} of "
                f"{x['own_wrong']} own wrong first answers, and the gain is "
                f"{fmt(x['own_net_round1'], 3)} after round 1 against the first answers, "
                f"{fmt(x['own_net_later'], 3)} against other fresh attempts and "
                f"{fmt(x['own_net_rates'], 3)} from rates. Descriptive, added after the runs."
            )
            o = c["own_wrong_round1"]
            lines.append(
                f"\n{m}, {op}: of its {sum(o.values())} wrong first answers, one round fixed "
                f"{o['fixed']}, repeated {o['repeated']} unchanged (within the scoring tolerance), "
                f"changed {o['other_wrong']} to another wrong answer, and gave no answer on "
                f"{o['no_answer']}. Descriptive, added after the runs."
            )
    lines += [
        "",
        "## Tolerance sensitivity (review)",
        "",
        "| Tolerance (pp) | Model | p | keep | fix (slip) | fix (misconception) | net |",
        "|---|---|---|---|---|---|---|",
    ]
    for tol, by_model in summary["tolerance"].items():
        for m, r in by_model.items():
            lines.append(
                f"| {tol} | {m} | {fmt(r['p'])} | {fmt(r['keep'])} | "
                f"{fmt(r['fix_slip'])} | {fmt(r['fix_misconception'])} | "
                f"{fmt(r['net'], 3)} |"
            )
    return "\n".join(lines) + "\n"


ROWS = (
    ("p", "fresh attempt (p)", INK),
    ("keep", "review after a correct template solution (keep)", SERIES["keep"]),
    ("fix_slip", "review after a template arithmetic slip (fix)", SERIES["fix_slip"]),
    (
        "fix_misconception",
        "review after a template misconception (fix)",
        SERIES["fix_misconception"],
    ),
    ("own_keep", "review after its own right answer (keep)", SERIES["keep"]),
    ("own_fix", "review after its own wrong answer (fix)", OWN),
)


def figure_main(summary: dict, path: Path) -> bool:
    """Main figure: share right after one review round, by what the previous turn showed.

    Template rows are means over items; own-answer rows pool the model's own first answers
    (multi-round chains, round 1) within items. Both carry 95% bootstrap intervals over items.
    The dashed line is p over all problems; on the own-answer rows, an open diamond marks fresh
    attempts on the same problems (not used as first answers), since problems with a wrong first
    answer are harder than average.
    Items are not binned by p: with a handful of fresh samples per item, binning by p mostly
    sorts items by sampling noise, which would put low bins above the diagonal and high bins
    below it under any operator.
    """
    models = [m for m, s in summary["models"].items() if "review" in s["ops"]]
    if not models:
        return False
    fig, axes = plt.subplots(
        1, len(models), figsize=(3.1 * len(models) + 2.6, 3.1), sharey=True, squeeze=False
    )
    lows = []
    for ax, m in zip(axes[0], models, strict=True):
        s = summary["models"][m]
        chain = s["chains"].get("review")
        values = {
            "p": s["p"],
            **{k: s["ops"]["review"][k] for k, *_ in ROWS[1:4]},
            "own_keep": chain["own_keep"] if chain else None,
            "own_fix": chain["own_fix"] if chain else None,
        }
        same = chain["same_problems"] if chain else {}
        matched = {
            "own_keep": same.get("later_right_after_right", [None])[0],
            "own_fix": same.get("later_right_after_wrong", [None])[0],
        }
        ax.axvline(s["p"][0], color=MUTED, ls="--", lw=1)
        ax.axhline(3.5, color="#e6e6e6", lw=0.8)
        for y, (key, _, color) in enumerate(ROWS):
            v = values[key]
            if v is None:
                ax.text(s["p"][0] - 0.01, y, "not run ", ha="right", va="center", color=MUTED)
                continue
            lows.append(v[1])
            err = [[v[0] - v[1]], [v[2] - v[0]]]
            ax.errorbar(v[0], y, xerr=err, fmt="o", color=color, ms=7, lw=2, capsize=0)
            if matched.get(key) is not None:
                lows.append(matched[key])
                ax.plot(matched[key], y, "D", ms=6, mfc="white", mec=INK, mew=1.2, zorder=3)
        n = s["ops"]["review"]["n_items"]
        size = f"{n} problems"
        if n != s["n_items"]:
            size = f"partial, {s['n_items']} fresh, {n} reviewed"
        ax.set_title(f"{m}\n{size}", color=INK, fontsize=10)
        ax.set_xlabel("share of answers right", color=INK, fontsize=9)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_yticks(range(len(ROWS)), [label for _, label, _ in ROWS], color=INK)
    axes[0, 0].set_ylim(len(ROWS) - 0.4, -0.6)
    for ax in axes[0]:
        ax.set_xlim(min(0.5, np.floor(min(lows) * 10) / 10), 1.03)
    fig.tight_layout(w_pad=2.5)
    keys = [
        Line2D([], [], color=MUTED, ls="--", lw=1, label="p: fresh attempts, all problems"),
        Line2D(
            [],
            [],
            marker="D",
            ms=6,
            mfc="white",
            mec=INK,
            mew=1.2,
            ls="none",
            label="fresh attempts on the same problems as the own answers",
        ),
    ]
    fig.legend(
        handles=keys,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def figure_rounds(summary: dict, path: Path) -> bool:
    """Accuracy by round on the model's own answers, against three chain predictions."""
    panels = [(m, op, c) for m, s in summary["models"].items() for op, c in s["chains"].items()]
    if not panels:
        return False
    ops = sorted({op for _, op, _ in panels}, key=OPS.index)
    models = [m for m in summary["models"] if summary["models"][m]["chains"]]
    fig, axes = plt.subplots(
        len(ops),
        len(models),
        figsize=(max(4.8, 3.4 * len(models)), 3.0 * len(ops)),
        sharey=True,
        squeeze=False,
    )
    styles = {
        "A": ("pooled chain, rates from round 1", SERIES["keep"], "--"),
        "B": ("per-item chains, seeded rates", SERIES["fix_slip"], ":"),
        "C": ("pooled chain, seeded rates", SERIES["fix_misconception"], "-."),
    }
    for m, op, c in panels:
        ax = axes[ops.index(op), models.index(m)]
        rounds = np.arange(len(c["observed"]))
        for key, (name, color, ls) in styles.items():
            ax.plot(rounds, c[key], ls=ls, lw=2, color=color, label=name)
        ax.plot(rounds, c["observed"], color=INK, marker="o", ms=5, lw=2, label="observed")
        ax.set_title(f"{m}, {op}", color=INK, fontsize=10)
        ax.set_xticks(rounds)
        ax.set_xlabel("round", color=INK)
        ax.set_ylim(0, 1.02)
        ax.grid(color="#e6e6e6", lw=0.6)
    for row in axes:
        row[0].set_ylabel("share right", color=INK)
    fig.tight_layout()
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="upper center",
        ncol=2 if len(models) == 1 else 4,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def plain_json(value):
    """The summary with NaN (no data) written as null, so that any JSON parser can read it."""
    if isinstance(value, dict):
        return {k: plain_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain_json(v) for v in value]
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    matplotlib.use("Agg")
    summary = summarize(args.results)
    args.figures.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plain_json(summary), indent=1, allow_nan=False)
    (args.results / "summary.json").write_text(text + "\n")
    (args.results / "report.md").write_text(tables(summary))
    figure_main(summary, args.figures / "main.png")
    figure_rounds(summary, args.figures / "rounds.png")
    print(tables(summary))


if __name__ == "__main__":
    main()
