"""The second batch (PREDICTIONS.md, addendum 4): P8 and the rows registered beside it. They go
under their own key at the end of summary.json and in their own section at the end of
report.md, so nothing computed from the first batch changes."""

from __future__ import annotations

from pathlib import Path

from review_vs_resolve import analysis as stats
from review_vs_resolve.costs import first_batch_tokens, per_problem_right, spending, spending_lines
from review_vs_resolve.own_answers import (
    OP,
    complete_problems,
    cut_off,
    own_fix_minus_new,
    p9,
    same_problem_tests,
    stats_ci,
)
from review_vs_resolve.run import load_items
from review_vs_resolve.summary import own_wrong_outcomes, passes_over
from review_vs_resolve.tables import EXACT_TESTS, fmt_p, fmt_rate, p_is
from review_vs_resolve.verdicts import fmt, p8_verdict

MODEL = "qwen3.5:4b"
ROWS = [row for row in EXACT_TESTS if row[0] != "own_fix_vs_template"]
NAMES = (("second batch", "second_batch"), ("both batches (descriptive)", "pooled"))
Batch = tuple[list[stats.Trial], dict]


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


def review_fates(trials: list[stats.Trial], model: str) -> dict:
    """What one `review` round did to each first answer: after a right one, kept, changed to a
    wrong number, or no answer; after a wrong one, as summary.own_wrong_outcomes counts it."""
    first = {(t.item, t.sample): t.right for t in trials if t.model == model and t.phase == "fresh"}
    right = {"kept": 0, "changed": 0, "no_answer": 0}
    for t in trials:
        if (t.model, t.phase, t.op, t.round) == (model, "chain", OP, 1) and first[t.item, t.sample]:
            right["kept" if t.right else "changed" if t.value is not None else "no_answer"] += 1
    return {"right": right, "wrong": own_wrong_outcomes(trials, model, OP)}


def after_runs(first: Batch, second: Batch, model: str = MODEL) -> dict:
    """Descriptive, added after the runs, on the complete problems of the second batch (kept out
    of analyse() for its bootstraps): what the calls cost and other ways to spend them; review
    against a new attempt and against keeping the first answer; what review did to each first
    answer; P8's exact test by wording; and P8 with the cut-off reviews left out."""
    ids = complete_problems(second[0], list(second[1]), model)
    trials, items = [t for t in second[0] if t.item in set(ids)], second[1]
    right = per_problem_right(trials, items, ids, model)
    fates = review_fates(trials, model)
    fixed, broken = fates["wrong"]["fixed"], fates["right"]["changed"] + fates["right"]["no_answer"]
    by_wording = {}
    for name, wording in (("passes_over", True), ("other", False)):
        here = {i: items[i] for i in ids if passes_over(items[i]) == wording}
        kept = [t for t in trials if t.item in here]
        by_wording[name] = same_problem_tests(kept, here, model)["own_fix_vs_new"]
    return {
        "spending": spending(trials, items, ids, model),
        "first_batch_tokens": first_batch_tokens(first[0], model),
        "review_minus_new": stats_ci(right["review"] - right["new"]),
        "fixed_broken": [fixed, broken, round(stats.binomial_test(fixed, fixed + broken), 4)],
        "fates": fates,
        "own_fix_vs_new_by_wording": by_wording,
        "p8_without_cut_reviews": p9(trials, items, model)["without_cut_reviews"],
    }


def second_batch(results: Path) -> dict | None:
    """The analysis of results/batch2 beside results/, or None while it has no transcripts."""

    def read(path: Path) -> Batch:
        items = {i.item_id: i for i in load_items(path / "items.json")}
        return stats.load_trials(path, items), items

    if (results / "batch2" / "transcripts").is_dir():
        first, second = read(results), read(results / "batch2")
        return analyse(first, second) | after_runs(first, second)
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
        "| Problems | round 1 after | against | problems | right | against, right "
        "| expected if no difference | exact p |",
        "|---|---|---|---|---|---|---|---|",
    ]
    notes = []
    for name, key in NAMES:
        for test, group, other in ROWS:
            t = s[key][test]
            lines.append(
                f"| {name} | {group} | {other} | {t['problems']} | {t['right'][0]} of "
                f"{t['right'][1]} | {t['other_right'][0]} of {t['other_right'][1]} | "
                f"{t['expected']:.2f} | {fmt_p(t['p'])} |"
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
    a = s["second_batch"]["round1_vs_new"]
    notes.insert(
        0,
        f"\nSecond batch, all own answers: new attempts were right {a['other_right'][0]} of "
        f"{a['other_right'][1]} times ({a['other_right'][0] / a['other_right'][1]:.2f}). The "
        "expected count is what review would score if it were right as often as the review "
        "replies and new attempts on each problem taken together.",
    )
    notes.insert(
        1,
        '\nThe column "against, right" counts each problem\'s new attempts once; the P8 sentence '
        "above counts a problem's new attempts once per wrong first answer.",
    )
    extra = after_run_lines(s) + spending_lines(s, MODEL) if "spending" in s else []
    return "\n".join(lines + notes + extra) + "\n"


def after_run_lines(s: dict) -> list[str]:
    """Review against a new attempt and against the first answer, and what it did to each."""
    d, (fixed, broken, p), f = s["review_minus_new"], s["fixed_broken"], s["fates"]
    c, w = s["p8_without_cut_reviews"], s["own_fix_vs_new_by_wording"]
    r, x, all_p = f["right"], f["wrong"], s["second_batch"]["round1_vs_new"]["p"]
    return [
        "",
        "### Review against asking again and against keeping the answer (descriptive, added "
        "after the runs)",
        "",
        f"Per problem, the share of `review` replies right minus the share of new attempts right "
        f"is {fmt(d, 3)} (95% bootstrap interval over problems); the exact test of all own "
        f"answers against new attempts above gives {p_is(all_p)}. "
        f"Against keeping the first answer, review fixed {fixed} wrong first answers and broke "
        f"{broken} right ones (two-sided exact binomial {p_is(p)}).",
        "",
        f"What one `review` round did to the first answer: of {sum(r.values())} right ones, "
        f"{r['kept']} stayed right, {r['changed']} changed to a wrong number and {r['no_answer']} "
        f"replies gave no answer; of {sum(x.values())} wrong ones, {x['repeated']} came back as "
        f"the same wrong number (within the scoring tolerance), {x['fixed']} were fixed, "
        f"{x['other_wrong']} changed to another wrong number and {x['no_answer']} replies gave no "
        "answer.",
        "",
        f"P8's exact test with the {s['cut_off']['review_after_wrong']} cut-off reviews after a "
        f"wrong first answer left out: {c['right'][0]} of {c['right'][1]} right, against "
        f"{c['expected']:.2f} expected ({p_is(c['p'], 'exact p')}). By wording, on the "
        f'{w["passes_over"]["problems"]} problems worded "correctly passes over": '
        f"{w['passes_over']['right'][0]} of {w['passes_over']['right'][1]} against "
        f"{w['passes_over']['expected']:.2f} ({p_is(w['passes_over']['p'], 'exact p')}); on the "
        f"other {w['other']['problems']}: {w['other']['right'][0]} of {w['other']['right'][1]} "
        f"against {w['other']['expected']:.2f} ({p_is(w['other']['p'], 'exact p')}).",
    ]
