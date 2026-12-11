"""The analysis of addendum 6's two tests (weak_review.py): P12 and P13 on the review without the
system message, P14 on the model's own kind of error in a template, and the figures registered
beside them. They go under their own key at the end of summary.json and in their own section at
the end of report.md, so nothing computed before changes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from review_vs_resolve import analysis as stats
from review_vs_resolve.client import Cache, Settings
from review_vs_resolve.items import Item, misread
from review_vs_resolve.own_answers import CHAINS, p10_verdict
from review_vs_resolve.run import load_items, transcript_path
from review_vs_resolve.scoring import TOLERANCE_PP, outcome, parse_answer, setup_error
from review_vs_resolve.summary import exact_test, ratio_ci
from review_vs_resolve.verdicts import p8_verdict
from review_vs_resolve.weak_review import (
    ARMS,
    MODEL,
    REPLIES,
    STATES,
    Start,
    kind_problems,
    wrong_starts,
)

G_LINE, G_MIN_GAP = 0.5, 0.2  # P14: the line the interval is judged against; untestable below
Conversations = dict[tuple[str, int], dict[str, list["Reply"]]]


@dataclass(frozen=True)
class Reply:
    """One scored reply of either test. `arm` is "with" or "without" the system message, or the
    seeded state; `chain` is the second-batch conversation (0 for seeded replies)."""

    item: str
    chain: int
    arm: str
    sample: int
    value: float | None
    right: bool
    cut: bool
    tokens: int | None
    read: int | None


def load_replies(folder: Path, items: dict[str, Item]) -> list[Reply]:
    """Score every reply in a test's transcript, in the order it was written."""
    path = transcript_path(folder, MODEL)
    replies = []
    for r in Cache(path).records.values() if path.exists() else []:
        meta, response = r["meta"], r["response"]
        if (item := items.get(meta["item"])) is None:
            continue
        value, usage = parse_answer(response["content"]), response.get("usage", {})
        replies.append(
            Reply(
                item=meta["item"],
                chain=meta.get("chain", 0),
                arm=meta.get("arm", meta.get("state", "")),
                sample=meta["sample"],
                value=value,
                right=outcome(value, item) == "right",
                cut=response.get("finish_reason") in ("length", "max_tokens"),
                tokens=usage.get("completion_tokens"),
                read=usage.get("prompt_tokens"),
            )
        )
    return replies


def agree(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= TOLERANCE_PP


def conversations(starts: list[Start], replies: list[Reply]) -> Conversations:
    """Each complete conversation's replies by arm, in seed order: a conversation counts only if
    all its replies exist in both arms."""
    found: dict[tuple[str, int], dict[str, dict[int, Reply]]] = {}
    for r in replies:
        found.setdefault((r.item, r.chain), {a: {} for a in ARMS})[r.arm][r.sample] = r
    n, out = REPLIES["no-system"], {}
    for key in ((s.item.item_id, s.chain) for s in starts):
        if key in found and all(len(found[key][a]) == n for a in ARMS):
            out[key] = {a: [found[key][a][s] for s in range(n)] for a in ARMS}
    return out


def outcomes(convs: Conversations, arm: str, samples: range, drop_cut: bool = False) -> dict:
    """Right or not for the chosen replies of an arm, grouped by problem."""
    out: dict[str, list[bool]] = {}
    for (item, _), arms in convs.items():
        picked = [arms[arm][s] for s in samples if not (drop_cut and arms[arm][s].cut)]
        if picked:
            out.setdefault(item, []).extend(r.right for r in picked)
    return out


def review_test(convs: Conversations, new: dict, arm: str) -> dict:
    """P8's exact test for one arm on the reply with seed index 0 (one per conversation, as P8
    has one review per wrong first answer), with cut-off replies left out, on each other seed
    index, and on all replies at once (a p too small: a conversation's replies are not
    independent)."""
    n = REPLIES["no-system"]
    test = exact_test(outcomes(convs, arm, range(1)), new)
    uncut = exact_test(outcomes(convs, arm, range(1), drop_cut=True), new)
    return {
        **test,
        "verdict": p8_verdict(test),
        "without_cut": {**uncut, "verdict": p8_verdict(uncut)},
        "other_seeds": [
            exact_test(outcomes(convs, arm, range(s, s + 1)), new) for s in range(1, n)
        ],
        "all_replies": exact_test(outcomes(convs, arm, range(n)), new),
    }


def handed_back(
    convs: Conversations, firsts: dict, ids: list[str], arm: str, drop_cut: bool = False
) -> dict:
    """P13 (and P10's rule): the share of an arm's replies that are wrong and end on the wrong
    first answer's number, within the tolerance, each problem counted once per reply, with its
    95% bootstrap interval over problems."""
    index = {i: k for k, i in enumerate(ids)}
    same, n = np.zeros(len(ids)), np.zeros(len(ids))
    for key, arms in convs.items():
        for r in arms[arm]:
            if not (drop_cut and r.cut):
                n[index[key[0]]] += 1
                same[index[key[0]]] += not r.right and agree(firsts[key], r.value)
    share = ratio_ci(same, n)
    return {"same": [int(same.sum()), int(n.sum())], "share": share, "verdict": p10_verdict(share)}


def difference(convs: Conversations, ids: list[str]) -> list[float]:
    """Without minus with: the share of a conversation's replies that are right, averaged over
    conversations (each problem counted once per conversation), with a 95% interval over
    problems."""
    index = {i: k for k, i in enumerate(ids)}
    d, n = np.zeros(len(ids)), np.zeros(len(ids))
    for (item, _), arms in convs.items():
        right = {a: np.mean([r.right for r in arms[a]]) for a in ARMS}
        d[index[item]] += right["without"] - right["with"]
        n[index[item]] += 1
    return ratio_ci(d, n)


def arm_costs(convs: Conversations, arm: str) -> dict:
    """An arm's replies: how many, right, cut off at the limit, tokens written and read."""
    rs = [r for arms in convs.values() for r in arms[arm]]
    written = [r.tokens for r in rs if r.tokens is not None]
    read = [r.read for r in rs if r.read is not None]
    return {
        "replies": len(rs),
        "right": sum(r.right for r in rs),
        "cut": sum(r.cut for r in rs),
        "written_mean": round(float(np.mean(written)), 1) if written else None,
        "written_max": max(written, default=None),
        "read_mean": round(float(np.mean(read)), 1) if read else None,
    }


def new_attempts(trials: list[stats.Trial], ids: set[str]) -> dict[str, list[bool]]:
    """Fresh attempts 2 to 5 of each problem: the new attempts P8 compares against."""
    out: dict[str, list[bool]] = {}
    for t in trials:
        if t.model == MODEL and t.phase == "fresh" and t.sample >= CHAINS and t.item in ids:
            out.setdefault(t.item, []).append(t.right)
    return out


def token_row(replies: list) -> dict:
    """Replies (scored replies or trials): how many, right, cut off, and tokens written: mean,
    median, and mean over the right and over the wrong ones."""
    tokens = {
        k: [r.tokens for r in replies if r.tokens is not None and k in ("all", r.right)]
        for k in ("all", True, False)
    }
    mean = lambda xs: round(float(np.mean(xs)), 1) if xs else None  # noqa: E731
    return {
        "replies": len(replies),
        "right": sum(r.right for r in replies),
        "cut": sum(r.cut for r in replies),
        "mean": mean(tokens["all"]),
        "median": float(np.median(tokens["all"])) if tokens["all"] else None,
        "mean_right": mean(tokens[True]),
        "mean_wrong": mean(tokens[False]),
    }


def added_after(starts: list[Start], trials: list[stats.Trial], convs: Conversations) -> dict:
    """Figures added after the results: the second batch's reviews of the wrong first answers
    against test 1's arm with the system message (by seed index, as if cut at the second batch's
    reply limit, and by the exact test with the problem as stratum), whether the two sent the
    same prompt tokens, and the tokens each kind of reply wrote."""
    reviews = {(t.item, t.sample): t for t in trials if (t.phase, t.round) == ("chain", 1)}
    keys = [(s.item.item_id, s.chain) for s in starts if (s.item.item_id, s.chain) in convs]
    first, limit = {k: reviews[k] for k in keys}, Settings(MODEL).max_tokens
    by_seed = [[convs[k]["with"][s] for k in keys] for s in range(REPLIES["no-system"])]
    focus: dict[str, list[bool]] = {}
    for (item, _), t in first.items():
        focus.setdefault(item, []).append(t.right)
    new = new_attempts(trials, {item for item, _ in keys})
    return {
        "second_batch": [sum(t.right for t in first.values()), len(first)],
        "by_seed": [sum(r.right for r in rs) for rs in by_seed],
        "as_if_cut": [sum(r.right and (r.tokens or 0) <= limit for r in rs) for rs in by_seed],
        "limit": limit,
        "test": exact_test(focus, outcomes(convs, "with", range(REPLIES["no-system"]))),
        "same_prompt": sum(all(r.read == first[k].read for r in convs[k]["with"]) for k in keys),
        "tokens": {
            "fresh": token_row(
                [
                    t
                    for t in trials
                    if t.item in new
                    and t.phase == "fresh"
                    and t.model == MODEL
                    and t.sample >= CHAINS
                ]
            ),
            "second_batch": token_row(list(first.values())),
            **{a: token_row([r for k in keys for r in convs[k][a]]) for a in ARMS},
        },
    }


def no_system(batch: Path, starts: list[Start], trials: list[stats.Trial]) -> dict | None:
    """Test 1: P12 and P13 on the replies without the system message, the same figures for the
    replies with it, the paired difference, and what each arm's replies cost."""
    folder = batch / "no-system"
    if not transcript_path(folder, MODEL).exists():
        return None
    items = {s.item.item_id: s.item for s in starts}
    convs = conversations(starts, load_replies(folder, items))
    ids = list(dict.fromkeys(item for item, _ in convs))
    out = {"conversations": [len(convs), len(starts)], "problems": len(ids)}
    if not convs:
        return out
    new = new_attempts(trials, set(ids))
    firsts = {(s.item.item_id, s.chain): parse_answer(s.first) for s in starts}
    return out | {
        "p12": review_test(convs, new, "without"),
        "p13": {
            **handed_back(convs, firsts, ids, "without"),
            "without_cut": handed_back(convs, firsts, ids, "without", drop_cut=True),
        },
        "with_arm": {
            "test": review_test(convs, new, "with"),
            "handed_back": handed_back(convs, firsts, ids, "with"),
        },
        "difference": difference(convs, ids),
        "arms": {a: arm_costs(convs, a) for a in ARMS},
        "added_after": added_after(starts, trials, convs),
    }


def own_kind(value: float | None, item: Item) -> bool:
    """Whether a wrong answer is the model's most common set-up error: a set-up error
    (scoring.setup_error) at the answer of items.misread, the rate given for the not-H group
    read as the rate of the opposite result."""
    return setup_error(value, item) and agree(value, float(misread(item).truth) * 100)


def seeded_answer(item: Item, state: str) -> float:
    """The answer a seeded worked solution states, as its answer tag writes it."""
    answer = misread(item).truth if state == "own-kind" else item.seeded()[state]
    return round(float(answer) * 100, 1)


def kind_counts(
    problems: list[str], starts: list[Start], reviews: dict, replies: list[Reply], **only
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Per problem, right replies and replies: the second batch's reviews of its wrong first
    answers ("own") and each seeded state's reviews. only: own_kind=True keeps the own reviews
    of first answers of the model's own kind; drop_cut=True leaves out cut-off replies."""
    index = {i: k for k, i in enumerate(problems)}
    right = {k: np.zeros(len(problems)) for k in ("own", *STATES)}
    n = {k: np.zeros(len(problems)) for k in ("own", *STATES)}
    for s in starts:
        t, iid = reviews[s.item.item_id, s.chain], s.item.item_id
        mine = not only.get("own_kind") or own_kind(parse_answer(s.first), s.item)
        if iid in index and mine and not (only.get("drop_cut") and t.cut):
            right["own"][index[iid]] += t.right
            n["own"][index[iid]] += 1
    for r in replies:
        if r.item in index and not (only.get("drop_cut") and r.cut):
            right[r.arm][index[r.item]] += r.right
            n[r.arm][index[r.item]] += 1
    return right, n


def rates_at(right: dict, n: dict, idx: np.ndarray) -> dict[str, float]:
    return {k: right[k][idx].sum() / n[k][idx].sum() if n[k][idx].sum() else np.nan for k in n}


def g_of(rates: dict[str, float]) -> float:
    """g = (seeded own kind - own) / (seeded planted - own)."""
    gap = rates["slip"] - rates["own"]
    return (rates["own-kind"] - rates["own"]) / gap if gap else np.nan


def p14_verdict(gap: float, g: list[float]) -> str:
    """Untestable if seeded planted minus own is G_MIN_GAP or less; otherwise confirmed if the
    interval lies below G_LINE, refuted if above, inconclusive if it straddles it."""
    if np.isnan(gap) or np.isnan(g[1]):
        return "not tested"
    if gap <= G_MIN_GAP:
        return "untestable"
    return "confirmed" if g[2] < G_LINE else "refuted" if g[1] > G_LINE else "inconclusive"


def p14(right: dict, n: dict) -> dict:
    """The three fix rates on the problems that have an own review, and g with its 95% bootstrap
    interval over those problems (2000 resamples, seed 0), each resample recomputing all three."""
    keep = n["own"] > 0
    right, n = {k: v[keep] for k, v in right.items()}, {k: v[keep] for k, v in n.items()}
    point = rates_at(right, n, np.arange(int(keep.sum())))
    g = stats.bootstrap(lambda idx: g_of(rates_at(right, n, idx)), int(keep.sum()))
    gap = point["slip"] - point["own"]
    return {
        "problems": int(keep.sum()),
        "counts": {k: [int(right[k].sum()), int(n[k].sum())] for k in n},
        "rates": {k: round(float(v), 4) for k, v in point.items()},
        "gap": round(float(gap), 4),
        "g": [round(float(x), 4) for x in g],
        "verdict": p14_verdict(gap, list(g)),
    }


def error_kind(batch: Path, starts: list[Start], trials: list[stats.Trial]) -> dict | None:
    """Test 2: P14 on the problems with all eight seeded replies, and beside it g with own
    restricted to first answers of the model's own kind, with cut-off replies left out, and on
    the problems whose slip solution states no probability above 1 (its decimal slip can push
    P(not H and E) and P(E) above 1), the cut-off replies, and the seeded answers handed back."""
    folder = batch / "error-kind"
    if not transcript_path(folder, MODEL).exists():
        return None
    problems = kind_problems(starts)
    replies = load_replies(folder, {p.item_id: p for p in problems})
    have: dict[tuple[str, str], int] = {}
    for r in replies:
        have[r.item, r.arm] = have.get((r.item, r.arm), 0) + 1
    need = REPLIES["error-kind"]
    done = [p for p in problems if all(have.get((p.item_id, s)) == need for s in STATES)]
    out: dict = {"problems": [len(done), len(problems)]}
    if not done:
        return out
    ids, items = [p.item_id for p in done], {p.item_id: p for p in done}
    replies = [r for r in replies if r.item in items]
    reviews = {(t.item, t.sample): t for t in trials if (t.phase, t.round) == ("chain", 1)}
    own = [reviews[s.item.item_id, s.chain] for s in starts if s.item.item_id in items]
    back = {s: [r for r in replies if r.arm == s] for s in STATES}
    in_range = [i for i in ids if items[i].slip_product <= 1]
    return out | {
        "p14": p14(*kind_counts(ids, starts, reviews, replies)),
        "own_kind_only": p14(*kind_counts(ids, starts, reviews, replies, own_kind=True)),
        "without_cut": p14(*kind_counts(ids, starts, reviews, replies, drop_cut=True)),
        "slip_in_range": p14(*kind_counts(in_range, starts, reviews, replies))
        if in_range
        else None,
        "cut": {"own": sum(t.cut for t in own), **{s: sum(r.cut for r in back[s]) for s in back}},
        "handed_back": {
            s: [
                sum(not r.right and agree(seeded_answer(items[r.item], s), r.value) for r in rs),
                len(rs),
            ]
            for s, rs in back.items()
        },
    }


def weak_review(results: Path) -> dict | None:
    """Both tests on results/batch2, or None while neither has replies."""
    batch = results / "batch2"
    if not any(transcript_path(batch / t, MODEL).exists() for t in ("no-system", "error-kind")):
        return None
    items = {i.item_id: i for i in load_items(batch / "items.json")}
    starts, trials = wrong_starts(batch), stats.load_trials(batch, items)
    out = {
        "no_system": no_system(batch, starts, trials),
        "error_kind": error_kind(batch, starts, trials),
    }
    return {k: v for k, v in out.items() if v is not None}
