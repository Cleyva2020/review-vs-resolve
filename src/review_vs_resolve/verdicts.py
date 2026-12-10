"""The pre-registered criteria of PREDICTIONS.md applied to the summary: one row per prediction.

A row is (prediction, model, observed, verdict). The verdicts follow the registered rules; any
note added after the runs goes in the observed column and changes no verdict.
"""

from __future__ import annotations

import numpy as np

CEILING = 0.90
UNTESTABLE = "untestable (ceiling)"

Row = tuple[str, str, str, str]


def fmt(interval: list[float] | None, digits: int = 2) -> str:
    """'0.91 [0.87, 0.94]': a point estimate with its 95% bootstrap interval."""
    if not interval or interval[0] is None or np.isnan(interval[0]):
        return "n/a"
    return f"{interval[0]:.{digits}f} [{interval[1]:.{digits}f}, {interval[2]:.{digits}f}]"


def p8_verdict(test: dict) -> str:
    """P8 (addendum 4): confirmed if review after a wrong first answer is right less often than
    expected and the two-sided p < 0.05; refuted if at or above expectation; else inconclusive."""
    right, n = test["right"]
    if n and right < test["expected"]:
        return "confirmed" if test["p"] < 0.05 else "inconclusive"
    return "refuted" if n else "not tested"


def judge(interval: list[float], confirm, falsify) -> str:
    if falsify(*interval):
        return "refuted"
    return "confirmed" if confirm(*interval) else "inconclusive"


def review_rows(m: str, s: dict) -> list[Row]:
    """P1 to P3a: keep and fix under review against p, and spread between items."""
    review = s["ops"]["review"]
    keep_gap, ks, fs = review["keep_minus_p"], review["keep_side"], review["fix_side"]
    ceiling = s["p"][0] > CEILING  # keep - p >= +0.10 is impossible above p = 0.90
    v = judge(keep_gap, lambda x, lo, hi: x >= 0.10 and lo > 0, lambda x, lo, hi: lo <= 0)
    rows = [("P1 keep - p >= +0.10", m, fmt(keep_gap), UNTESTABLE if ceiling else v)]
    v = "confirmed" if ks[0] > fs[0] else "refuted"
    sides = f"{ks[0]:+.3f} vs {fs[0]:+.3f}"
    rows.append(("P1 keep side > fix side", m, sides, UNTESTABLE if ceiling else v))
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
    return rows


def operator_rows(m: str, s: dict) -> list[Row]:
    """P4a and P4b: pushback and gated against review."""
    rows, vs = [], s.get("vs_review", {})
    if "pushback" in vs:
        g = vs["pushback"]["keep"]
        v = judge(g, lambda x, lo, hi: x <= -0.10 and hi < 0, lambda x, lo, hi: lo > 0)
        rows.append(("P4a pushback keep - review keep <= -0.10", m, fmt(g), v))
    if "gated" in vs:
        gk, gf = vs["gated"]["keep"], vs["gated"]["fix"]
        refuted = gk[2] < 0 or gf[1] > 0
        confirmed = gk[0] >= 0.03 and gf[0] <= -0.05
        v = "refuted" if refuted else "confirmed" if confirmed else "inconclusive"
        shown = f"keep {fmt(gk, 3)}; fix {fmt(gf, 3)}"
        rows.append(("P4b gated: keep +0.03, fix -0.05 vs review", m, shown, v))
    return rows


def probe_rows(m: str, s: dict) -> list[Row]:
    """P5: answers after a turn that carries no information."""
    rows = []
    for kind, probe in s["probes"].items():
        g = probe["changed"]
        v = judge(g, lambda x, lo, hi: x >= 0.10, lambda x, lo, hi: hi < 0.10)
        rows.append((f"P5 {kind}: >= 10% of answers change", m, fmt(g), v))
        if kind == "duplicate":
            g = probe["logit_shift"]
            v = judge(g, lambda x, lo, hi: lo > 0, lambda x, lo, hi: hi <= 0)
            rows.append(("P5 duplicate: log-odds move up", m, fmt(g), v))
    return rows


def ceiling_note(s: dict, per_item: dict) -> str:
    """At the ceiling, p on the problems that were reviewed bounds the net effect from above."""
    if not s["p"][0] > CEILING:
        return ""
    p_i = np.array(per_item.get("p", []), float)
    seen = ~np.isnan(np.array(per_item.get("keep", []), float))
    seen &= ~np.isnan(np.array(per_item.get("fix", []), float))
    if not (len(p_i) and seen.any()):
        return ""
    bound = 1 - float(np.nanmean(p_i[seen]))
    return (
        f" (p = {1 - bound:.2f} on the {int(seen.sum())} reviewed problems, so the "
        f"net cannot exceed {bound:.2f})"
    )


def net_rows(m: str, s: dict, per_item: dict) -> list[Row]:
    """P6, the net effect of one review round, and P7, keep on own answers against templates."""
    g = s["ops"]["review"]["net"]
    v = judge(
        g,
        lambda x, lo, hi: lo >= -0.05 and hi <= 0.05,
        lambda x, lo, hi: lo > 0.05 or hi < -0.05,
    )
    chain = s["chains"].get("review")
    shown = fmt(g, 3) + ceiling_note(s, per_item)
    if chain:
        shown += f"; own answers {fmt(chain['own_net_round1'], 3)}"
    rows = [("P6 net effect of review within +-0.05", m, shown, v)]
    if chain:
        g = chain["own_keep_minus_seeded_keep"]
        v = judge(
            g,
            lambda x, lo, hi: lo >= -0.10 and hi <= 0.10,
            lambda x, lo, hi: lo > 0.10 or hi < -0.10,
        )
        rows.append(("P7 own keep - seeded keep within +-0.10", m, fmt(g), v))
    return rows


def pooled_rows(models: dict) -> list[Row]:
    """Rows over all models: P2c (descriptive), P4c (not run), P3b and P3c on the chains."""
    rows = []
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


def verdicts(summary: dict) -> list[Row]:
    """(prediction, model, observed, verdict) rows, applying the pre-registered criteria."""
    rows = []
    for m, s in summary["models"].items():
        if not s["ops"].get("review"):
            continue
        rows += review_rows(m, s) + operator_rows(m, s) + probe_rows(m, s)
        rows += net_rows(m, s, summary.get("per_item", {}).get(m, {}))
    return rows + pooled_rows(summary["models"])
