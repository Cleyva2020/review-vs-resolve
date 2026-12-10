"""The second batch (PREDICTIONS.md, addendum 4): P8 and the rows registered beside it. They go
under their own key at the end of summary.json and in their own section at the end of
report.md, so nothing computed from the first batch changes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from review_vs_resolve import analysis as stats
from review_vs_resolve.run import load_items
from review_vs_resolve.summary import exact_tests, later_fresh_p, ratio_ci
from review_vs_resolve.tables import EXACT_TESTS, fmt_p, fmt_rate, p_is
from review_vs_resolve.verdicts import fmt, p8_verdict

MODEL, OP = "qwen3.5:4b", "review"
FRESH, CHAINS = 6, 2  # fresh attempts per problem; the first CHAINS of them start a chain
ROWS = [row for row in EXACT_TESTS if row[0] != "own_fix_vs_template"]
NAMES = (("second batch", "second_batch"), ("both batches (descriptive)", "pooled"))
Batch = tuple[list[stats.Trial], dict]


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


def analyse(first: Batch, second: Batch, model: str = MODEL) -> dict:
    """P8 on the complete problems of the second batch, and the rows beside it, for the second
    batch alone and pooled with the first (descriptive: the first batch suggested P8)."""
    ids = complete_problems(second[0], list(second[1]), model)
    keep = set(ids)
    trials = [t for t in second[0] if t.item in keep]
    batch = same_problem_tests(trials, second[1], model)
    return {
        "problems": len(second[1]),
        "complete": len(ids),
        "p8": {**batch["own_fix_vs_new"], "verdict": p8_verdict(batch["own_fix_vs_new"])},
        **own_fix_minus_new(trials, ids, model),
        "second_batch": batch,
        "pooled": same_problem_tests(first[0] + trials, first[1] | second[1], model),
        "cut_off": cut_off(trials, model),
    }


def second_batch(results: Path) -> dict | None:
    """The analysis of results/batch2 beside results/, or None while it has no transcripts."""

    def read(path: Path) -> Batch:
        items = {i.item_id: i for i in load_items(path / "items.json")}
        return stats.load_trials(path, items), items

    if (results / "batch2" / "transcripts").is_dir():
        return analyse(read(results), read(results / "batch2"))
    return None


def section(summary: dict) -> str:
    """The report section on the second batch; empty while there is none."""
    if not (s := summary.get("second_batch")):
        return ""
    p8, cut = s["p8"], s["cut_off"]
    review = cut["review_after_wrong"] + cut["review_after_right"]
    lines = [
        "",
        "## The second batch (PREDICTIONS.md, addendum 4)",
        "",
        f"New problems, registered before any was sent: {s['complete']} of {s['problems']} have "
        "all 8 replies (6 fresh attempts, and one `review` round after fresh attempts 0 and 1), "
        "and only those count. New attempts are fresh attempts 2 to 5.",
        "",
        f"Replies that stopped at the 1200-token reply limit count as wrong: {review} `review` "
        f"replies ({cut['review_after_wrong']} after a wrong first answer, "
        f"{cut['review_after_right']} after a right one) and {cut['fresh'] or 'no'} fresh "
        "attempts.",
        "",
        f"**P8: {p8['verdict']}.** After a wrong first answer, `review` ended right in "
        f"{p8['right'][0]} of {p8['right'][1]} cases on {p8['problems']} problems, against "
        f"{p8['expected']:.2f} expected if it were right as often as a new attempt at the same "
        f"problem ({p_is(p8['p'], 'exact p')}). Own fix {fmt(s['own_fix'])}, new attempts "
        f"{fmt(s['new_right'])}, difference {fmt(s['difference'])}: each problem counted once "
        "per wrong first answer, with 95% bootstrap intervals over problems.",
        "",
        "| Problems | round 1 after | against | problems | right | expected if no difference "
        "| exact p |",
        "|---|---|---|---|---|---|---|",
    ]
    notes = []
    for name, key in NAMES:
        for test, group, other in ROWS:
            t = s[key][test]
            lines.append(
                f"| {name} | {group} | {other} | {t['problems']} | {t['right'][0]} of "
                f"{t['right'][1]} | {t['expected']:.2f} | {fmt_p(t['p'])} |"
            )
        a, b = (s[key]["own_fix_by_wording"][w] for w in ("passes_over", "other"))
        notes.append(
            f"\n{name.removesuffix(' (descriptive)').capitalize()}, by wording (descriptive): "
            f"own fix was {a['own_fixed'][0]} of "
            f"{a['own_fixed'][1]} on the {a['problems']} problems worded "
            '"correctly passes over" that had a wrong first answer, where new attempts were right '
            f"{fmt_rate(a['new_right'])} of the time, and {b['own_fixed'][0]} of "
            f"{b['own_fixed'][1]} on the other {b['problems']} ({fmt_rate(b['new_right'])})."
        )
    return "\n".join(lines + notes) + "\n"
