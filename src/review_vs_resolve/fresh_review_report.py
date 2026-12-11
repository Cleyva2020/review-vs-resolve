"""The report section on addendum 8's two tests (fresh_review_analysis.py); empty while neither
has replies. The reading rule's conclusions come first."""

from __future__ import annotations

from review_vs_resolve.verdicts import fmt
from review_vs_resolve.weak_review import LIMITS, REPLAY, REPLIES
from review_vs_resolve.weak_review_report import exact_text, whole

PARTS = {
    "i": ("(i) the second batch's review requests", "the second batch's replies, exactly"),
    "ii": ("(ii) test 1's arm (a), seed index 0", "test 1's replies, up to the shorter's end"),
    "ii_vs_iii": ("(ii) again", "part (iii)'s replies, up to the shorter's end"),
    "iii": ("(iii) test 1's arm (a), seed index 0", "test 1's replies, exactly"),
}
SHORT = {
    "i": "(i) against the second batch",
    "ii": "(ii) against test 1",
    "ii_vs_iii": "(ii) against (iii)",
    "iii": "(iii) against test 1",
}
NAMES = {
    "p15": "(review without - review with) - (fresh without - fresh with)",
    "p16": "review with - fresh with",
    "p17": "review without - fresh without",
}


def first_lines(r: dict | None, new_draw: float) -> list[str]:
    """What the reading rule says must come first."""
    if r is None or not r["reading"]["complete"]:
        done = r["conversations"] if r else [0, 35]
        return [f"The replay is not complete ({done[0]} of {done[1]} conversations), so P15 "
                "to P17 are not decided."]  # fmt: skip
    rule, n, lines = r["reading"], r["conversations"][0], []
    i, iii = r["parts"]["i"], r["parts"]["iii"]
    if not rule["decide"]:
        lines.append(
            f"**P15 to P17 are not decided.** Part (iii) of the replay is identical to test 1's "
            f"replies in {iii['same']} of {n} (at least {rule['need']} needed), so test 1's and "
            "test 3's sessions are not shown to compute alike. Below, only figures from within "
            "one session are given. Deciding them needs test 1's two arms (280 requests) and test "
            "3's (256) sent again in one session."
        )
    if rule["second_batch"] == "not reproduced":
        lines.append(
            f"**The second batch's replies were not reproduced** (part (i): {i['same']} of {n} "
            f"identical, {i['right']} right). Nothing below pools them with, or compares them "
            "to, later sessions' replies. This does not show that the sessions differ: a new "
            f"draw of these requests is expected to be right about {new_draw:.0f} times if "
            "nothing differs but the runner's cache (test 1's arm (a) counted as if cut off at "
            f"{REPLAY['i']} tokens)."
        )
    elif rule["second_batch"] == "same outcome":
        lines.append(
            f"**The second batch's replies are not reproducible token for token but agree in "
            f"outcome** (part (i): {i['same']} of {n} identical, {i['right']} right against "
            f"{i['stored_right']}). Nothing below pools them with later sessions' replies."
        )
    return lines


def positions(p: dict) -> str:
    where = p["first_difference"]
    return ", ".join(f"{c} (about {t})" for c, t in where) if where else "none"


def replay_lines(r: dict) -> list[str]:
    """Test 4: each part against the stored replies, and what the rule reads from them."""
    n, rule = r["conversations"][0], r["reading"]
    lines = [
        "",
        "### Test 4: the replay",
        "",
        f"{r['conversations'][0]} of {r['conversations'][1]} conversations have all three "
        "replayed replies. Each request went to a freshly loaded model.",
        "",
        "| Part | reply limit | compared with | agree | right | right before |",
        "|---|---|---|---|---|---|",
    ]
    for key, (name, against) in PARTS.items():
        p, limit = r["parts"][key], REPLAY[key.split("_")[0]]
        lines.append(
            f"| {name} | {limit} | {against} | {p['same']} of {n} | {p['right']} | "
            f"{p['stored_right']} |"
        )
    lines += ["", "Where the replies that differ first differ, in characters (about which token):"]
    lines += [f"- {name}: {positions(r['parts'][k])}." for k, name in SHORT.items()]
    if rule["complete"]:
        limit = "does not change" if rule["limit_same"] else "changes"
        alike = "compute alike" if rule["sessions_alike"] else "are not shown to compute alike"
        lines += [
            "",
            f"Read by the registered rule (at least {rule['need']} of {n} agree): the reply limit "
            f"{limit} what is sampled; test 1's and test 3's sessions {alike}; the second batch's "
            f"replies: {rule['second_batch']}.",
        ]
    return lines


def arms_table(arms: dict) -> list[str]:
    lines = [
        "| Arm | replies | right | cut off | mean tokens written | median | mean tokens read | "
        "right per 1,000 tokens written |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, a in arms.items():
        lines.append(
            f"| {name} | {a['replies']} | {a['right']} | {a['cut']} | {a['written_mean']} | "
            f"{whole(a['written_median'])} | {a['read_mean']} | {a['right_per_1000']} |"
        )
    return lines


def prediction_lines(t: dict, decided: bool) -> list[str]:
    """P15 to P17 with their values, or the figures from within one session if not decided."""
    n = t["problems"][0]
    if not decided:
        w = t["within"]
        return [
            "",
            f"Within test 3, fresh without - fresh with: {fmt(w['fresh'], 3)}. Within test 1, "
            f"review without - review with: {fmt(w['review'], 3)} (95% bootstrap intervals over "
            "problems).",
        ]
    lines = []
    for p, name in NAMES.items():
        lines += [
            "",
            f"**{p.upper()}: {t[p]['verdict']}.** {name} = {fmt(t[p]['value'], 3)} (the mean "
            f"over {n} problems of each problem's share of right replies, with its 95% "
            "bootstrap interval over problems).",
        ]
    return lines


def beside_lines(t: dict, decided: bool, pooled: list[int] | None) -> list[str]:
    """The figures registered beside P15 to P17."""
    if not decided:
        return []
    u, e, f = t["without_cut"], t["exact"], t["fresh_with_vs_second_batch"]
    lines = [
        "",
        f"With cut-off replies left out: P15 {fmt(u['p15'], 3)}, P16 {fmt(u['p16'], 3)}, P17 "
        f"{fmt(u['p17'], 3)}.",
        "",
        "By the stratified exact test at seed index 0 (the form of P8 and P12: test 1's reply with "
        "seed index 0 in each conversation against test 3's fresh attempts in the same arm, the "
        f"problem as stratum): with the system message, {exact_text(e['p16'])}; without it, "
        f"{exact_text(e['p17'])}.",
        "",
        f"Within test 3, fresh without - fresh with: {fmt(t['within']['fresh'], 3)}; within test "
        f"1, review without - review with: {fmt(t['within']['review'], 3)}.",
    ]
    if pooled is None:
        return [
            *lines,
            "",
            "Fresh attempts here are not compared with the second batch's, and the review with "
            "the system message is not pooled over its five seed sets: the replay does not allow "
            "it.",
        ]
    return [
        *lines,
        "",
        f"Fresh attempts with the system message here: {f['here'][0]} of {f['here'][1]} right; "
        f"the second batch's fresh attempts 2 to 5 on the same problems: "
        f"{f['second_batch'][0]} of {f['second_batch'][1]}; mean difference per problem "
        f"{fmt(f['difference'], 3)}.",
        "",
        f"The review with the system message over its five seed sets (the second batch's and "
        f"test 1's four): {pooled[0]} of {pooled[1]} right ({pooled[0] / pooled[1]:.2f}).",
    ]


def two_by_two_lines(t: dict, decided: bool, pooled: list[int] | None) -> list[str]:
    done, total = t["problems"]
    lines = [
        "",
        "### Test 3: fresh attempts under the review's conditions",
        "",
        f"{done} of {total} problems have all {REPLIES['fresh']} fresh attempts in both arms. "
        f"Reply limit {LIMITS['fresh']} tokens in all four arms.",
    ]
    if "p15" not in t:
        return lines
    return [
        *lines,
        *prediction_lines(t, decided),
        "",
        *arms_table(t["arms"]),
        *beside_lines(t, decided, pooled),
    ]


def section(summary: dict) -> str:
    """The report section on addendum 8; empty while neither test has replies."""
    if not (s := summary.get("fresh_review")):
        return ""
    cut = summary.get("weak_review", {}).get("no_system", {}).get("added_after", {})
    new_draw = sum(cut.get("as_if_cut", [])) / max(len(cut.get("as_if_cut", [])), 1)
    r, t = s.get("replay"), s.get("two_by_two")
    decided = bool(r and r["reading"]["decide"])
    lines = [
        "",
        "## Fresh attempts under the review's conditions, and a replay (PREDICTIONS.md, "
        "addendum 8)",
    ]
    for line in first_lines(r, new_draw):
        lines += ["", line]
    if r:
        lines += replay_lines(r)
    if t:
        lines += two_by_two_lines(t, decided, s.get("pooled_with"))
    return "\n".join(lines) + "\n"
