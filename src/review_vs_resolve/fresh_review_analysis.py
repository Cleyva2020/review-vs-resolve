"""The analysis of addendum 8's two tests (weak_review.py, `fresh` and `replay`): the replay's check
of the runs and its reading rule, then P15 to P17 on the two-by-two of review or fresh attempt,
with or without the system message, and the figures registered beside them. They go under their
own key at the end of summary.json and in their own section at the end of report.md, so nothing
computed before changes."""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from review_vs_resolve import analysis as stats
from review_vs_resolve.client import Cache, request_key
from review_vs_resolve.items import Item
from review_vs_resolve.run import load_items, transcript_path
from review_vs_resolve.scoring import outcome, parse_answer
from review_vs_resolve.summary import exact_test
from review_vs_resolve.weak_review import (
    ARMS,
    MODEL,
    REPLIES,
    Start,
    replay_jobs,
    start_problems,
    wrong_starts,
)
from review_vs_resolve.weak_review_analysis import (
    Conversations,
    Reply,
    conversations,
    load_replies,
    new_attempts,
    outcomes,
)

SAME = Fraction(32, 35)  # a replay part reproduces if at least this share of its replies agree
LOW = Fraction(17, 35)  # fewer right than this in part (i): the second batch's outcome again
SIDES = {"p15": 1, "p16": -1, "p17": 1}  # the side of 0 on which each prediction is confirmed
Fresh = dict[str, dict[str, list[Reply]]]


def fresh_attempts(folder: Path, problems: list[Item]) -> Fresh:
    """Each complete problem's fresh attempts by arm, in seed order: a problem counts only if all
    its replies exist in both arms."""
    found: dict[str, dict[str, dict[int, Reply]]] = {}
    for r in load_replies(folder, {p.item_id: p for p in problems}):
        found.setdefault(r.item, {a: {} for a in ARMS})[r.arm][r.sample] = r
    n, out = REPLIES["fresh"], {}
    for i in (p.item_id for p in problems):
        if i in found and all(len(found[i][a]) == n for a in ARMS):
            out[i] = {a: [found[i][a][s] for s in range(n)] for a in ARMS}
    return out


def share(replies: list[Reply], drop_cut: bool = False) -> float:
    """The share of replies that are right; with drop_cut, of those not cut off (NaN if none)."""
    kept = [r.right for r in replies if not (drop_cut and r.cut)]
    return float(np.mean(kept)) if kept else np.nan


def mean_of(values: list[float]) -> float:
    kept = [v for v in values if not np.isnan(v)]
    return float(np.mean(kept)) if kept else np.nan


def shares(convs: Conversations, fresh: Fresh, ids: list[str], drop_cut: bool = False) -> dict:
    """Per problem, the share of replies that are right in each of the four arms. A review arm's
    is the mean over the problem's conversations of each conversation's share; a fresh arm's is
    over its replies."""
    out = {}
    for arm in ARMS:
        per: dict[str, list[float]] = {i: [] for i in ids}
        for (item, _), arms in convs.items():
            per[item].append(share(arms[arm], drop_cut))
        out[f"review {arm}"] = np.array([mean_of(per[i]) for i in ids])
        out[f"fresh {arm}"] = np.array([share(fresh[i][arm], drop_cut) for i in ids])
    return out


def contrasts(sh: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """P15 to P17's per-problem differences."""
    rw, ro, fw, fo = (
        sh[k] for k in ("review with", "review without", "fresh with", "fresh without")
    )
    return {"p15": (ro - rw) - (fo - fw), "p16": rw - fw, "p17": ro - fo}


def interval(d: np.ndarray) -> list[float]:
    """The mean over problems (NaN left out) with its 95% bootstrap interval over problems (2000
    resamples, seed 0)."""
    return [round(v, 4) for v in stats.mean_ci(d)]


def verdict(ci: list[float], side: int) -> str:
    """Confirmed if the interval lies on the prediction's side of 0, refuted if on the other,
    inconclusive if it contains 0."""
    low, high = sorted((ci[1] * side, ci[2] * side))
    return "confirmed" if low > 0 else "refuted" if high < 0 else "inconclusive"


def arm_figures(replies: list[Reply]) -> dict:
    """An arm's replies: how many, right, cut off, tokens written (mean, median) and read (mean),
    and right replies per 1,000 tokens written."""
    written = [r.tokens for r in replies if r.tokens is not None]
    read = [r.read for r in replies if r.read is not None]
    right = sum(r.right for r in replies)
    return {
        "replies": len(replies),
        "right": right,
        "cut": sum(r.cut for r in replies),
        "written_mean": round(float(np.mean(written)), 1) if written else None,
        "written_median": float(np.median(written)) if written else None,
        "read_mean": round(float(np.mean(read)), 1) if read else None,
        "right_per_1000": round(1000 * right / sum(written), 2) if sum(written) else None,
    }


def beside(convs: Conversations, fresh: Fresh, ids: list[str], trials: list) -> dict:
    """The figures registered beside P15 to P17, with no verdict."""
    uncut = contrasts(shares(convs, fresh, ids, drop_cut=True))
    sh = shares(convs, fresh, ids)
    by_arm = {
        **{f"review {a}": [r for arms in convs.values() for r in arms[a]] for a in ARMS},
        **{f"fresh {a}": [r for i in ids for r in fresh[i][a]] for a in ARMS},
    }
    attempts = {a: {i: [r.right for r in fresh[i][a]] for i in ids} for a in ARMS}
    older = new_attempts(trials, set(ids))
    here = [i for i in ids if older.get(i)]
    return {
        "arms": {k: arm_figures(v) for k, v in by_arm.items()},
        "without_cut": {p: interval(d) for p, d in uncut.items()},
        "exact": {
            p: exact_test(outcomes(convs, arm, range(1)), attempts[arm])
            for p, arm in (("p16", "with"), ("p17", "without"))
        },
        "within": {
            "review": interval(sh["review without"] - sh["review with"]),
            "fresh": interval(sh["fresh without"] - sh["fresh with"]),
        },
        "fresh_with_vs_second_batch": {
            "here": [sum(sum(attempts["with"][i]) for i in here), REPLIES["fresh"] * len(here)],
            "second_batch": [sum(map(sum, older.values())), sum(map(len, older.values()))],
            "difference": interval(
                np.array([np.mean(attempts["with"][i]) - np.mean(older[i]) for i in here])
            ),
        },
    }


def two_by_two(batch: Path, starts: list[Start], trials: list) -> dict | None:
    """Test 3 with test 1: P15 to P17 as registered, on the problems complete in both."""
    folder = batch / "fresh"
    if not transcript_path(folder, MODEL).exists():
        return None
    problems = start_problems(starts)
    fresh = fresh_attempts(folder, problems)
    items = {s.item.item_id: s.item for s in starts}
    convs = conversations(starts, load_replies(batch / "no-system", items))
    reviewed = {item for item, _ in convs}
    ids = [p.item_id for p in problems if p.item_id in fresh and p.item_id in reviewed]
    out: dict = {"problems": [len(fresh), len(problems)]}
    if not ids:
        return out
    convs = {k: v for k, v in convs.items() if k[0] in ids}
    for p, d in contrasts(shares(convs, fresh, ids)).items():
        ci = interval(d)
        out[p] = {"value": ci, "verdict": verdict(ci, SIDES[p])}
    return out | beside(convs, fresh, ids, trials)


def first_difference(a: str, b: str, shorter: bool = False) -> int | None:
    """Where two replies first differ, in characters: None if they are identical or, with
    shorter, if one is the start of the other."""
    n = min(len(a), len(b))
    pos = next((k for k in range(n) if a[k] != b[k]), n)
    if pos == len(a) == len(b) or (shorter and pos == n):
        return None
    return pos


def is_right(record: dict, item: Item) -> bool:
    return outcome(parse_answer(record["response"]["content"]), item) == "right"


def part_figures(pairs: list[tuple[dict, dict, Item]], shorter: bool = False) -> dict:
    """Replayed replies against the stored ones: how many agree (character for character, or with
    shorter up to the end of the shorter reply), where the others first differ (in characters, and
    in tokens estimated from the stored reply's characters per token), and how many end right."""
    same, where = 0, []
    for new, old, _ in pairs:
        a, b = new["response"]["content"], old["response"]["content"]
        if (pos := first_difference(a, b, shorter)) is None:
            same += 1
            continue
        tokens = old["response"].get("usage", {}).get("completion_tokens") or 0
        where.append([pos, round(pos * tokens / len(b)) if b else 0])
    return {
        "replies": len(pairs),
        "same": same,
        "first_difference": sorted(where),
        "right": sum(is_right(new, item) for new, _, item in pairs),
        "stored_right": sum(is_right(old, item) for _, old, item in pairs),
    }


def reading(parts: dict, n: int, total: int) -> dict:
    """The registered reading rule. A part reproduces if at least 32 of its 35 replies agree as
    stated; (ii) is read against (iii) for the limit."""
    if n < total or n == 0:
        return {"complete": False, "decide": False, "pool": False}
    need, low = math.ceil(SAME * n), math.ceil(LOW * n)
    limit_same = parts["ii_vs_iii"]["same"] >= need
    if parts["i"]["same"] >= need:
        second_batch = "reproduced"
    else:
        second_batch = "not reproduced" if parts["i"]["right"] >= low else "same outcome"
    return {
        "complete": True,
        "need": need,
        "low": low,
        "limit_same": limit_same,
        "sessions_alike": parts["iii"]["same"] >= need,
        "second_batch": second_batch,
        "decide": parts["iii"]["same"] >= need,
        "pool": second_batch == "reproduced" and limit_same,
    }


def replay(batch: Path, starts: list[Start]) -> dict | None:
    """Test 4: each part against the replies stored before, and the reading rule."""
    path = transcript_path(batch / "replay", MODEL)
    if not path.exists():
        return None
    new = Cache(path).records
    old = Cache(transcript_path(batch, MODEL)).records
    old |= Cache(transcript_path(batch / "no-system", MODEL)).records
    rows = []
    for s in starts:
        keys = {m["arm"]: request_key(body) for body, m in replay_jobs(s)}
        if all(k in new for k in keys.values()):
            rows.append((s.item, keys))

    def pairs(part: str, store: dict, stored: str) -> list[tuple[dict, dict, Item]]:
        return [(new[k[part]], store[k[stored]], item) for item, k in rows]

    parts = {
        "i": part_figures(pairs("i", old, "i")),
        "ii": part_figures(pairs("ii", old, "iii"), shorter=True),
        "ii_vs_iii": part_figures(pairs("ii", new, "iii"), shorter=True),
        "iii": part_figures(pairs("iii", old, "iii")),
    }
    return {
        "conversations": [len(rows), len(starts)],
        "parts": parts,
        "reading": reading(parts, len(rows), len(starts)),
    }


def pooled_with(starts: list[Start], trials: list, batch: Path) -> list[int]:
    """The review with the system message over its five seed sets: the second batch's reply to
    each wrong first answer and test 1's four, right of all."""
    reviews = {(t.item, t.sample): t for t in trials if (t.phase, t.round) == ("chain", 1)}
    items = {s.item.item_id: s.item for s in starts}
    convs = conversations(starts, load_replies(batch / "no-system", items))
    first = [reviews[k] for k in convs]
    later = [r for arms in convs.values() for r in arms["with"]]
    return [sum(t.right for t in first) + sum(r.right for r in later), len(first) + len(later)]


def fresh_review(results: Path) -> dict | None:
    """Both tests on results/batch2, or None while neither has replies. P15 to P17 stand only if
    the replay's reading says they can be decided; otherwise they are "not decided"."""
    batch = results / "batch2"
    if not any(transcript_path(batch / t, MODEL).exists() for t in ("fresh", "replay")):
        return None
    items = {i.item_id: i for i in load_items(batch / "items.json")}
    starts, trials = wrong_starts(batch), stats.load_trials(batch, items)
    out = {"replay": replay(batch, starts), "two_by_two": two_by_two(batch, starts, trials)}
    rule = (out["replay"] or {}).get("reading", {"decide": False, "pool": False})
    if (t := out["two_by_two"]) and "p15" in t and not rule["decide"]:
        for p in SIDES:
            t[p]["verdict"] = "not decided"
    if rule["pool"]:
        out["pooled_with"] = pooled_with(starts, trials, batch)
    return {k: v for k, v in out.items() if v is not None}
