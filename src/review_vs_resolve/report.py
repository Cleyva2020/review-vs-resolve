"""Summary numbers, tables, prediction verdicts and figures, computed from results/ alone.

    python -m review_vs_resolve.report --results results --figures figures

Every number in the README comes from results/summary.json or results/report.md, which this
module regenerates without a model server. summary.py computes the numbers, verdicts.py applies
the pre-registered criteria, tables.py writes the report and figures.py draws the figures;
second_batch.py adds the second batch (results/batch2) at the end of the summary and report,
larger.py the larger-model test (results/larger) after it, and weak_review_analysis.py and
weak_review_report.py the two tests of why a review is weak (results/batch2/no-system and
results/batch2/error-kind) after that, and fresh_review_analysis.py and fresh_review_report.py
the fresh attempts under the review's conditions and the replay (results/batch2/fresh and
results/batch2/replay) last.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from review_vs_resolve import (
    fresh_review_analysis,
    fresh_review_report,
    larger,
    weak_review_analysis,
    weak_review_report,
)
from review_vs_resolve.figures import figure_main, figure_rounds
from review_vs_resolve.second_batch import second_batch, section
from review_vs_resolve.summary import summarize
from review_vs_resolve.tables import tables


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
    batch = second_batch(args.results)
    if batch:
        summary["second_batch"] = batch
    if bigger := larger.larger(args.results):
        summary["larger"] = bigger
    if weak := weak_review_analysis.weak_review(args.results):
        summary["weak_review"] = weak
    if fresh := fresh_review_analysis.fresh_review(args.results):
        summary["fresh_review"] = fresh
    args.figures.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plain_json(summary), indent=1, allow_nan=False)
    (args.results / "summary.json").write_text(text + "\n")
    report = tables(summary) + section(summary) + larger.section(summary)
    report += weak_review_report.section(summary) + fresh_review_report.section(summary)
    (args.results / "report.md").write_text(report)
    figure_main(summary, args.figures / "main.png")
    figure_rounds(summary, args.figures / "rounds.png")
    print(report)


if __name__ == "__main__":
    main()
