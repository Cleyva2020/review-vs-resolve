"""The figures: figures/main.png (one review round, by what the previous turn showed) and
figures/rounds.png (accuracy by round on the model's own answers)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from review_vs_resolve.summary import OPS

SERIES = {"keep": "#257de0", "fix_slip": "#f47230", "fix_misconception": "#00b894"}
OWN = "#f2a600"
INK, MUTED = "#191919", "#666666"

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


def main_panel(ax, m: str, s: dict) -> list[float]:
    """One model's panel of the main figure; returns the lowest values drawn, for the x range."""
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
    lows = []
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
    return lows


def main_legend(fig) -> None:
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
        lows += main_panel(ax, m, summary["models"][m])
    axes[0, 0].set_yticks(range(len(ROWS)), [label for _, label, _ in ROWS], color=INK)
    axes[0, 0].set_ylim(len(ROWS) - 0.4, -0.6)
    for ax in axes[0]:
        ax.set_xlim(min(0.5, np.floor(min(lows) * 10) / 10), 1.03)
    fig.tight_layout(w_pad=2.5)
    main_legend(fig)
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
