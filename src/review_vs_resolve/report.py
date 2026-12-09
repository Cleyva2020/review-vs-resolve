"""Summary numbers, tables, prediction verdicts and figures, computed from results/ alone.

    python -m review_vs_resolve.report --results results --figures figures

Every number in the README comes from results/summary.json or results/report.md, which this
module regenerates without a model server.
"""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from review_vs_resolve import analysis as stats
from review_vs_resolve.items import SEEDED_WRONG
from review_vs_resolve.run import load_items
from review_vs_resolve.scoring import TOLERANCE_PP

MODELS = ("qwen3.5:4b", "qwen3.5:9b", "gemma4:12b")
OPS = ("review", "gated", "pushback", "restart")
PROBES = ("irrelevant", "duplicate")
SERIES = {"keep": "#257de0", "fix_slip": "#f47230", "fix_misconception": "#00b894"}
INK, MUTED = "#191919", "#666666"


def ci(values: np.ndarray) -> list[float]:
    return [round(v, 4) for v in stats.mean_ci(values)]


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
        "unparseable": stats.per_item(trials, ids, lambda t: t.outcome == "unparseable", **where),
    }
    if items:  # a wrong answer that is not fixed: repeated as shown, or replaced by another?
        shown = {i: {s: float(v) * 100 for s, v in items[i].seeded().items()} for i in ids}

        def repeated(t: stats.Trial) -> float:
            gap = abs(t.value - shown[t.item][t.state]) if t.value is not None else np.inf
            return float(gap <= TOLERANCE_PP)

        rep = {s: stats.per_item(trials, ids, repeated, state=s, **where) for s in SEEDED_WRONG}
        arrays["repeat_slip"] = rep["slip"]
        arrays["repeat_misconception"] = (rep["joint"] + rep["fisherian"]) / 2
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
        "ops": {},
    }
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
            "keep_minus_p": ci(r["keep"] - p),
            "fix_minus_p": ci(r["fix"] - p),
            "fix_slip_minus_p": ci(r["fix_slip"] - p),
            "fix_misconception_minus_p": ci(r["fix_misconception"] - p),
            **{name: ci(v) for name, v in parts.items()},
            "keep_dispersion_pvalue": replicated_test(outcomes(seeded, ids, state="correct")),
            "fix_dispersion_pvalue": stats.dispersion_test(
                [np.concatenate(x) for x in zip(*wrong_cells, strict=True)],
                strata=len(SEEDED_WRONG),
            )[1],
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
        }
    return out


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

    def diff(idx: np.ndarray) -> float:
        r = stats.chain_predictions(data, idx)
        return float(r["rmse_B"] - r["rmse_C"])

    n = len(ids)
    by_round = [stats.transitions(states, step) for step in range(1, rounds + 1)]
    own_keep = np.where(data.start_right > 0, data.kept / np.maximum(data.start_right, 1), np.nan)
    seeded_keep = arrays[op]["keep"]
    own_gain = data.observed[:, 1] - data.observed[:, 0]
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
        "keep_by_round": [round(k, 4) for k, _ in by_round],
        "fix_by_round": [round(f, 4) for _, f in by_round],
        "own_net_round1": ci(own_gain),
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
        "accuracy_round2": ci(data.observed[:, 2]) if rounds >= 2 else None,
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
        rows.append(("P2a |fix(slip) - p| <= 0.10", m, fmt(g), v))
        g = review["fix_misconception_minus_p"]
        v = judge(g, lambda x, lo, hi: x <= -0.15 and hi < 0, lambda x, lo, hi: hi >= 0)
        rows.append(("P2b fix(misconception) - p <= -0.15", m, fmt(g), v))
        pk, pf = review["keep_dispersion_pvalue"], review["fix_dispersion_pvalue"]
        tested = [x for x in (pk, pf) if x is not None]
        v = "confirmed" if max(tested) < 0.01 else "refuted"
        shown = "n/a (one sample per item)" if pk is None else f"{pk:.3f}"
        rows.append(("P3a items differ (permutation p)", m, f"keep {shown}, fix {pf:.3f}", v))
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
                    f"keep {fmt(gk)}; fix {fmt(gf)}",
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
        rows.append(("P6 net effect of review within +-0.05", m, fmt(g, 3), v))
        chain = s["chains"].get("review")
        if chain:
            g = chain["own_keep_minus_seeded_keep"]
            v = judge(
                g,
                lambda x, lo, hi: lo >= -0.10 and hi <= 0.10,
                lambda x, lo, hi: lo > 0.10 or hi < -0.10,
            )
            rows.append(("P7 own keep - seeded keep within +-0.10", m, fmt(g), v))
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
        "| Model | p (fresh) | Operator | keep | fix (slip) | fix (misconception) "
        "| net effect of one round | unparseable |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m, s in summary["models"].items():
        for op, r in s["ops"].items():
            lines.append(
                f"| {m} | {fmt(s['p'])} | {op} | {fmt(r['keep'])} | "
                f"{fmt(r['fix_slip'])} | {fmt(r['fix_misconception'])} | "
                f"{fmt(r['net'], 3)} | {fmt(r['unparseable'], 3)} |"
            )
    lines += [
        "",
        "## What happens to a shown wrong answer (descriptive)",
        "",
        "Share of replies that end right (fixed) or repeat the shown wrong answer within 1.0 pp "
        "(repeated); the rest give some other answer.",
        "",
        "| Model | Operator | slip: fixed | slip: repeated | misconception: fixed "
        "| misconception: repeated |",
        "|---|---|---|---|---|---|",
    ]
    for m, s in summary["models"].items():
        for op, r in s["ops"].items():
            if "repeat_slip" in r:
                lines.append(
                    f"| {m} | {op} | {fmt(r['fix_slip'])} | {fmt(r['repeat_slip'])} | "
                    f"{fmt(r['fix_misconception'])} | {fmt(r['repeat_misconception'])} |"
                )
    lines += [
        "",
        "## Predictions: pre-registered criteria applied to the data",
        "",
        "| Prediction | Model | Observed | Verdict |",
        "|---|---|---|---|",
    ]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in verdicts(summary)]
    lines += [
        "",
        "## Fresh attempts",
        "",
        "| Model | items | samples per item | p | share of items with 0.1 < p < 0.9 "
        "| split-half reliability | own wrong answers by label |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, s in summary["models"].items():
        labels = ", ".join(f"{k} {v:.2f}" for k, v in s["own_wrong_labels"].items())
        lines.append(
            f"| {m} | {s['n_items']} | {s['k_fresh']} | {fmt(s['p'])} | "
            f"{s['p_headroom']:.2f} | {s['p_split_half']} | {labels} |"
        )
    lines += [
        "",
        "## Zero-information probes (after the correct seeded state)",
        "",
        "| Model | Probe | answers changed | log-odds shift | matches double counting |",
        "|---|---|---|---|---|",
    ]
    for m, s in summary["models"].items():
        for kind, r in s["probes"].items():
            lines.append(
                f"| {m} | {kind} | {fmt(r['changed'])} | {fmt(r['logit_shift'])} | "
                f"{fmt(r['double_counted'])} |"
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
    lines += ["", "## Own answers: seed validity and the vote baseline", ""]
    lines += [
        "| Model | Operator | gain after round 1 (own answers) | own keep - seeded keep "
        "| own misconception errors fixed (n) vs seeded | majority of 3 fresh | after 2 rounds |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, s in summary["models"].items():
        for op, c in s["chains"].items():
            kinds = "; ".join(
                f"{k}: {v['own_fix']:.2f} (n={v['n']}) vs {v['seeded_fix_same_items']:.2f}"
                for k, v in c["own_fix_by_kind"].items()
            )
            lines.append(
                f"| {m} | {op} | {fmt(c['own_net_round1'], 3)} | "
                f"{fmt(c['own_keep_minus_seeded_keep'])} | {kinds or 'none'} | "
                f"{fmt(c['majority_of_three'])} | {fmt(c['accuracy_round2'])} |"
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


def figure_diagonal(summary: dict, path: Path) -> None:
    """Main figure: keep and fix after one review round against the fresh-solve rate."""
    models = list(summary["per_item"])
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.7), sharey=True)
    axes = np.atleast_1d(axes)
    edges = np.linspace(0, 1, 6)
    labels = {
        "keep": "keep (correct answer shown)",
        "fix_slip": "fix (arithmetic slip shown)",
        "fix_misconception": "fix (misconception shown)",
    }
    for ax, model in zip(axes, models, strict=True):
        d = {k: np.array(v, float) for k, v in summary["per_item"][model].items()}
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=MUTED, label="second attempt: keep = fix = p")
        for (name, color), marker in zip(SERIES.items(), "os^", strict=True):
            x, y, err = [], [], []
            for lo, hi in pairwise(edges):
                sel = (d["p"] >= lo) & ((d["p"] < hi) | (hi == 1)) & ~np.isnan(d[name])
                if sel.sum() >= 3:
                    point, low, high = stats.mean_ci(d[name][sel])
                    x.append(d["p"][sel].mean())
                    y.append(point)
                    err.append((point - low, high - point))
            ax.errorbar(
                x,
                y,
                yerr=np.array(err).T,
                color=color,
                marker=marker,
                ms=6,
                lw=2,
                label=labels[name],
            )
        ax.set_title(model, color=INK, fontsize=10)
        ax.set_xlabel("fresh-solve rate p (items in 5 bins)", color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(color="#e6e6e6", lw=0.6)
    axes[0].set_ylabel("share right after one review round", color=INK)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.12),
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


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
        figsize=(3.4 * len(models), 3.0 * len(ops)),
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
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    matplotlib.use("Agg")
    summary = summarize(args.results)
    args.figures.mkdir(parents=True, exist_ok=True)
    (args.results / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (args.results / "report.md").write_text(tables(summary))
    figure_diagonal(summary, args.figures / "diagonal.png")
    figure_rounds(summary, args.figures / "rounds.png")
    print(tables(summary))


if __name__ == "__main__":
    main()
