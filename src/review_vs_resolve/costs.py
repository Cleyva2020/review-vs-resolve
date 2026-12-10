"""What the second batch's calls cost, and other ways to spend calls on one problem: keeping the
first answer, one `review` round, asking again, asking a third time only on disagreement, and a
majority vote of three. Descriptive, added after the runs; no verdict rests on any of it."""

from __future__ import annotations

from itertools import permutations

import numpy as np

from review_vs_resolve import analysis as stats
from review_vs_resolve.own_answers import CHAINS, FRESH, OP, agree, ask_again, by_problem, stats_ci
from review_vs_resolve.tables import fmt_p
from review_vs_resolve.verdicts import fmt

CALLS = {"fresh": {"phase": "fresh"}, "review": {"phase": "chain", "op": OP, "round": 1}}
# Ways to spend calls on one problem: name, then fresh attempts and review rounds per problem
# (None: the mean number of fresh attempts asking a third time only on disagreement takes).
WAYS = {
    "first": ("keep the first answer (fresh attempts 0 and 1)", 1, 0),
    "review": ("first answer, then one `review` round of it", 1, 1),
    "new": ("first answer, then ask again; keep the new one (fresh attempts 2 to 5)", 2, 0),
    "ask": ("ask twice, and a third time only if the two disagree", None, 0),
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


def per_problem_right(trials: list[stats.Trial], items: dict, ids: list[str], model: str) -> dict:
    """Per problem, the share right of first answers, review replies and new attempts, of a
    majority vote of three (over all six attempts, and over the four new attempts only), and of
    asking a third time only on disagreement, with the mean calls that takes."""
    g = by_problem(trials, model)

    def right(kind: str, samples: range) -> np.ndarray:
        return np.array([np.mean([g[i][kind][s].right for s in samples]) for i in ids])

    def vote(samples: range) -> np.ndarray:
        values = {i: [g[i]["fresh"][s].value for s in samples] for i in ids}
        return np.array(
            [stats.majority_of_three(values[i], float(items[i].truth) * 100) for i in ids]
        )

    ask = np.array([ask_again(g[i]["fresh"]) for i in ids]).reshape(-1, 3)
    return {
        "first": right("fresh", range(CHAINS)),
        "review": right("review", range(CHAINS)),
        "new": right("fresh", range(CHAINS, FRESH)),
        "ask": ask[:, 0],
        "ask_calls": ask[:, 1],
        "vote": vote(range(FRESH)),
        "vote_new": vote(range(CHAINS, FRESH)),
    }


def agreement(trials: list[stats.Trial], ids: list[str], model: str) -> dict:
    """Over ordered pairs of distinct fresh attempts: the share that agree, within each problem
    and then over problems, and how many agreeing pairs share a right answer."""
    g = by_problem(trials, model)
    share, right, agreed = [], 0, 0
    for i in ids:
        pairs = [(g[i]["fresh"][a], g[i]["fresh"][b]) for a, b in permutations(range(FRESH), 2)]
        same = [x for x, y in pairs if agree(x, y)]
        share.append(len(same) / len(pairs))
        right, agreed = right + sum(x.right for x in same), agreed + len(same)
    return {"agree": round(float(np.mean(share)), 4), "agreed_right": [right, agreed]}


def spending(trials: list[stats.Trial], items: dict, ids: list[str], model: str) -> dict:
    """Cost per call; five ways to spend calls on one problem, with their cost and the share of
    problems right; and two votes (over all six attempts, and over the four new attempts that no
    review saw) against review and a new attempt, paired over problems with a sign-flip p."""
    calls = {k: call_costs(trials, model, **w) for k, w in CALLS.items()}
    right_by = per_problem_right(trials, items, ids, model)
    ways = {}
    for k, (_, f, r) in WAYS.items():
        f = round(float(right_by["ask_calls"].mean()), 4) if f is None else f
        cost = {
            x: round(f * calls["fresh"][x] + r * calls["review"][x], 2) for x in ("read", "written")
        }
        ways[k] = {"calls": f + r, **cost, "right": stats_ci(right_by[k])}
    diffs = {f"{v}_vs_{o}": right_by[v] - right_by[o] for o in ("review", "new") for v in VOTES}
    paired = {
        k: {"difference": stats_ci(d), "p": round(stats.sign_flip_test(d), 4)}
        for k, d in diffs.items()
    }
    return {
        "calls": calls,
        "ways": ways,
        "paired": paired,
        "agreement": agreement(trials, ids, model),
    }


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


def spending_lines(s: dict, model: str) -> list[str]:
    """Cost per call and ways to spend calls on one problem, added after the runs."""
    sp, fb, ag = s["spending"], s["first_batch_tokens"], s["spending"]["agreement"]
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
            f"{c['read']:.1f} | {c['written']:.1f} | {c['seconds']:.1f} | {c['cut']} |"
        )
    lines += [
        "",
        "Five ways to spend calls on one problem. Costs are the calls times the mean costs per "
        "call above; share right is the mean over problems, with a 95% bootstrap interval over "
        "problems. Asking a third time only on disagreement is averaged over every ordered choice "
        "of three distinct fresh attempts within a problem, then over problems; it keeps the "
        "answer two of three attempts agree on, so it ends right as often as the majority vote.",
        "",
        "| Way | calls | tokens read | tokens written | total tokens | share of problems right |",
        "|---|---|---|---|---|---|",
    ]
    for k, w in sp["ways"].items():
        lines.append(
            f"| {WAYS[k][0]} | {w['calls']:g} | {w['read']:.0f} | {w['written']:.0f} | "
            f"{w['read'] + w['written']:.0f} | {fmt(w['right'])} |"
        )
    lines += [
        "",
        f"Two distinct fresh attempts at a problem agree (within the scoring tolerance) "
        f"{ag['agree']:.2f} of the time, over ordered pairs within each problem and then over "
        f"problems; an agreed answer is right in {ag['agreed_right'][0]} of "
        f"{ag['agreed_right'][1]} agreeing ordered pairs "
        f"({ag['agreed_right'][0] / ag['agreed_right'][1]:.2f}).",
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
            f"First batch, {model}: a first answer plus two `review` rounds read {r['review']:.0f} "
            f"and wrote {w['review']:.0f} tokens per problem on average "
            f"({r['review'] + w['review']:.0f} in all), against {r['vote']:.0f} and "
            f"{w['vote']:.0f} ({r['vote'] + w['vote']:.0f}) for three fresh attempts: the calls "
            'behind "after 2 rounds" and "majority of 3 fresh" in its own-answers table. Every '
            "first-batch `review` chain starts from one of the model's own fresh attempts.",
        ]
    return lines
