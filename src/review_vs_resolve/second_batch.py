"""The second batch (PREDICTIONS.md, addendum 4): P8 and the rows registered beside it. They go
under their own key at the end of summary.json and in their own section at the end of
report.md, so nothing computed from the first batch changes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from review_vs_resolve import analysis as stats
from review_vs_resolve.own_answers import (
    CHAINS,
    FRESH,
    OP,
    by_problem,
    complete_problems,
    cut_off,
    own_fix_minus_new,
    same_problem_tests,
    stats_ci,
)
from review_vs_resolve.run import load_items
from review_vs_resolve.tables import EXACT_TESTS, fmt_p, fmt_rate, p_is
from review_vs_resolve.verdicts import fmt, p8_verdict

MODEL = "qwen3.5:4b"
ROWS = [row for row in EXACT_TESTS if row[0] != "own_fix_vs_template"]
NAMES = (("second batch", "second_batch"), ("both batches (descriptive)", "pooled"))
Batch = tuple[list[stats.Trial], dict]
CALLS = {"fresh": {"phase": "fresh"}, "review": {"phase": "chain", "op": OP, "round": 1}}
# Ways to spend calls on one problem: name, then fresh attempts and review rounds per problem.
WAYS = {
    "first": ("keep the first answer (fresh attempts 0 and 1)", 1, 0),
    "review": ("first answer, then one `review` round of it", 1, 1),
    "new": ("first answer, then ask again; keep the new one (fresh attempts 2 to 5)", 2, 0),
    "vote": ("majority vote of three attempts (all triples of the six)", 3, 0),
}
VOTES = {"vote": "all triples of the six attempts", "vote_new": "triples of the four new attempts"}


def call_costs(trials: list[stats.Trial], model: str, **where: object) -> dict | None:
    """The calls matching `where`: how many, mean tokens read (prompt) and written (reply), mean
    seconds (NaN where none was recorded), and how many replies stopped at the reply limit. None
    if there are no such calls."""
    calls = [t for t in trials if t.model == model and where.items() <= vars(t).items()]
    if not calls:
        return None
    fields = {"read": "read", "written": "tokens", "seconds": "seconds"}
    mean = {
        k: round(float(np.array([getattr(t, f) for t in calls], float).mean()), 2)
        for k, f in fields.items()
    }
    return {"calls": len(calls), **mean, "cut": sum(t.cut for t in calls)}


def spending(trials: list[stats.Trial], items: dict, ids: list[str], model: str) -> dict:
    """Cost per call; four ways to spend calls on one problem, with their cost and the share of
    problems right; and two votes (over all six attempts, and over the four new attempts that no
    review saw) against review and a new attempt, paired over problems with a sign-flip p."""
    calls = {k: call_costs(trials, model, **w) for k, w in CALLS.items()}
    g = by_problem(trials, model)

    def right(kind: str, samples: range) -> np.ndarray:
        return np.array([np.mean([g[i][kind][s].right for s in samples]) for i in ids])

    def vote(samples: range) -> np.ndarray:
        values = {i: [g[i]["fresh"][s].value for s in samples] for i in ids}
        return np.array(
            [stats.majority_of_three(values[i], float(items[i].truth) * 100) for i in ids]
        )

    right_by = {
        "first": right("fresh", range(CHAINS)),
        "review": right("review", range(CHAINS)),
        "new": right("fresh", range(CHAINS, FRESH)),
        "vote": vote(range(FRESH)),
        "vote_new": vote(range(CHAINS, FRESH)),
    }
    ways = {
        k: {
            "calls": f + r,
            **{x: f * calls["fresh"][x] + r * calls["review"][x] for x in ("read", "written")},
            "right": stats_ci(right_by[k]),
        }
        for k, (_, f, r) in WAYS.items()
    }
    diffs = {f"{v}_vs_{o}": right_by[v] - right_by[o] for o in ("review", "new") for v in VOTES}
    paired = {
        k: {"difference": stats_ci(d), "p": round(stats.sign_flip_test(d), 4)}
        for k, d in diffs.items()
    }
    return {"calls": calls, "ways": ways, "paired": paired}


def first_batch_tokens(trials: list[stats.Trial], model: str) -> dict | None:
    """First batch: mean tokens read and written by a first answer plus two `review` rounds and
    by three fresh attempts, the calls behind its "after 2 rounds" and "majority of 3 fresh".
    Chains start only from the model's own fresh attempts (template turns are phase "seeded")."""
    fresh = call_costs(trials, model, phase="fresh")
    rounds = [call_costs(trials, model, phase="chain", op=OP, round=r) for r in (1, 2)]
    if fresh is None or None in rounds:
        return None
    return {
        f: {"review": fresh[f] + sum(r[f] for r in rounds), "vote": 3 * fresh[f]}
        for f in ("read", "written")
    }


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


def costs(first: Batch, second: Batch, model: str = MODEL) -> dict:
    """What the calls cost and the votes beside review (descriptive, added after the runs), on
    the complete problems of the second batch; kept out of analyse() for its bootstraps."""
    ids = complete_problems(second[0], list(second[1]), model)
    trials = [t for t in second[0] if t.item in set(ids)]
    return {
        "spending": spending(trials, second[1], ids, model),
        "first_batch_tokens": first_batch_tokens(first[0], model),
    }


def second_batch(results: Path) -> dict | None:
    """The analysis of results/batch2 beside results/, or None while it has no transcripts."""

    def read(path: Path) -> Batch:
        items = {i.item_id: i for i in load_items(path / "items.json")}
        return stats.load_trials(path, items), items

    if (results / "batch2" / "transcripts").is_dir():
        first, second = read(results), read(results / "batch2")
        return analyse(first, second) | costs(first, second)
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
    return "\n".join(lines + notes + (spending_lines(s) if "spending" in s else [])) + "\n"


def spending_lines(s: dict) -> list[str]:
    """Cost per call and ways to spend calls on one problem, added after the runs."""
    sp, fb = s["spending"], s["first_batch_tokens"]
    lines = [
        "",
        "### What a call costs, and other ways to spend calls (descriptive, added after the runs)",
        "",
        "Tokens read are a call's prompt tokens and tokens written its reply tokens, as the "
        "server reported them; seconds are wall time per call, sent one at a time (a problem's "
        "first call also loaded the model).",
        "",
        "| Call | calls | mean tokens read | mean tokens written | mean seconds | cut off |",
        "|---|---|---|---|---|---|",
    ]
    for k, c in sp["calls"].items():
        lines.append(
            f"| {'a fresh attempt' if k == 'fresh' else 'a `review` round'} | {c['calls']} | "
            f"{c['read']:.1f} | {c['written']:.1f} | "
            f"{c['seconds']:.1f} | {c['cut']} |"
        )
    lines += [
        "",
        "Four ways to spend calls on one problem. Costs are sums of the mean costs per call "
        "above; share right is the mean over problems, with a 95% bootstrap interval over "
        "problems.",
        "",
        "| Way | calls | tokens read | tokens written | total tokens | share of problems right |",
        "|---|---|---|---|---|---|",
    ]
    for k, w in sp["ways"].items():
        lines.append(
            f"| {WAYS[k][0]} | {w['calls']} | {w['read']:.0f} | {w['written']:.0f} | "
            f"{w['read'] + w['written']:.0f} | {fmt(w['right'])} |"
        )
    lines += [
        "",
        "The vote against review and against one new attempt, paired over problems: mean "
        "difference in share right with a 95% bootstrap interval over problems, and a two-sided "
        "sign-flip p over problems (10,000 random flips). This comparison was added after the "
        "runs and carries no verdict.",
        "",
        "| Majority vote of three | against | difference | sign-flip p |",
        "|---|---|---|---|",
    ]
    for key, d in sp["paired"].items():
        v, o = key.split("_vs_")
        lines.append(f"| {VOTES[v]} | {WAYS[o][0]} | {fmt(d['difference'], 3)} | {fmt_p(d['p'])} |")
    if fb:
        r, w = fb["read"], fb["written"]
        lines += [
            "",
            f"First batch, {MODEL}: a first answer plus two `review` rounds read {r['review']:.0f} "
            f"and wrote {w['review']:.0f} tokens per problem on average "
            f"({r['review'] + w['review']:.0f} in all), against {r['vote']:.0f} and "
            f"{w['vote']:.0f} ({r['vote'] + w['vote']:.0f}) for three fresh attempts: the calls "
            'behind "after 2 rounds" and "majority of 3 fresh" in its own-answers table. Every '
            "first-batch `review` chain starts from one of the model's own fresh attempts.",
        ]
    return lines
