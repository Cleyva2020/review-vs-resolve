"""The report section on addendum 6's two tests (weak_review_analysis.py); empty while neither
has replies."""

from __future__ import annotations

from review_vs_resolve.own_answers import L
from review_vs_resolve.tables import p_is
from review_vs_resolve.verdicts import fmt
from review_vs_resolve.weak_review import LIMITS, REPLIES


def exact_text(t: dict) -> str:
    """An exact test's result: right of total, against the expected count, and p."""
    return (
        f"{t['right'][0]} of {t['right'][1]} right, against {t['expected']:.2f} expected "
        f"({p_is(t['p'], 'exact p')})"
    )


def no_system_lines(s: dict) -> list[str]:
    """Test 1: P12, P13, the arms side by side, and the checks registered beside them."""
    done, total = s["conversations"]
    lines = [
        "",
        "### The review without the system message",
        "",
        f"{done} of {total} conversations have all {REPLIES['no-system']} replies in both arms "
        f"(on {s['problems']} problems). Reply limit {LIMITS['no-system']} tokens in both arms.",
    ]
    if not done:
        return lines
    p12, p13, a = s["p12"], s["p13"], s["arms"]
    lines += [
        "",
        f"**P12: {p12['verdict']}.** Without the system message, the reply with seed index 0 "
        f"ended right in {p12['right'][0]} of {p12['right'][1]} conversations, against "
        f"{p12['expected']:.2f} expected if it were right as often as a new attempt at the same "
        f"problem ({p_is(p12['p'], 'exact p')}).",
        "",
        f"**P13: {p13['verdict']}.** {p13['same'][0]} of {p13['same'][1]} replies without the "
        f"system message ended on the wrong first answer's number: {fmt(p13['share'])}, against "
        f"L = {L}.",
        "",
        "| Arm | replies | right | handed back | cut off | mean tokens written | largest | "
        "mean tokens read |",
        "|---|---|---|---|---|---|---|---|",
    ]
    backs = {"with": s["with_arm"]["handed_back"], "without": p13}
    for arm, c in a.items():
        lines.append(
            f"| {arm} the system message | {c['replies']} | {c['right']} | "
            f"{backs[arm]['same'][0]} | {c['cut']} | {c['written_mean']} | {c['written_max']} | "
            f"{c['read_mean']} |"
        )
    return lines + no_system_checks(s)


def no_system_checks(s: dict) -> list[str]:
    p12, p13, w = s["p12"], s["p13"], s["with_arm"]
    seeds = "; ".join(
        f"seed index {k}, {exact_text(t)}" for k, t in enumerate(p12["other_seeds"], start=1)
    )
    return [
        "",
        f"Without minus with, the share of a conversation's replies that are right: "
        f"{fmt(s['difference'], 3)} (95% bootstrap interval over problems).",
        "",
        f"With cut-off replies left out: P12 {exact_text(p12['without_cut'])}, "
        f"{p12['without_cut']['verdict']}; "
        f"P13 {p13['without_cut']['same'][0]} of {p13['without_cut']['same'][1]} = "
        f"{fmt(p13['without_cut']['share'])} ({p13['without_cut']['verdict']}).",
        "",
        f"P12's test on the other seed indices: {seeds}. On all {REPLIES['no-system']} replies "
        f"at once: {exact_text(p12['all_replies'])}; this p is too small, "
        "because a conversation's replies follow the same first answer and are not independent.",
        "",
        f"With the system message, the same two figures: seed index 0, "
        f"{exact_text(w['test'])}; "
        f"{w['handed_back']['same'][0]} of {w['handed_back']['same'][1]} handed back = "
        f"{fmt(w['handed_back']['share'])}.",
    ]


def in_range_lines(q: dict | None, done: int) -> list[str]:
    """P14's rates and g on the problems whose slip solution states no probability above 1."""
    if q is None:
        return []
    return [
        "",
        f"On the {q['problems']} problems whose slip solution states no probability above 1 "
        f"(in the other {done - q['problems']} its P(E) is above 1): slip fixed "
        f"{q['rates']['slip']:.2f}, own kind {q['rates']['own-kind']:.2f}, own "
        f"{q['rates']['own']:.2f}; g = {fmt(q['g'])}.",
    ]


def error_kind_lines(s: dict) -> list[str]:
    """Test 2: the three fix rates, P14, and g beside it."""
    done, total = s["problems"]
    lines = [
        "",
        "### The model's own kind of error in a template",
        "",
        f"{done} of {total} problems have all {REPLIES['error-kind']} reviews of both seeded "
        "solutions.",
    ]
    if not done:
        return lines
    p, own, cut, back = s["p14"], s["own_kind_only"], s["cut"], s["handed_back"]
    names = {
        "own": "own wrong first answers (second batch)",
        "own-kind": "seeded: the model's own kind of error",
        "slip": "seeded: the first batch's planted slip",
    }
    lines += ["", "| Review after | right | share right | cut off |", "|---|---|---|---|"]
    for k, name in names.items():
        right, n = p["counts"][k]
        lines.append(f"| {name} | {right} of {n} | {p['rates'][k]:.2f} | {cut[k]} |")
    return [
        *lines,
        "",
        f"**P14: {p['verdict']}.** g = (seeded own kind - own) / (seeded planted - own) = "
        f"{fmt(p['g'])} (95% bootstrap interval over {p['problems']} problems); seeded planted "
        f"minus own = {p['gap']:.2f}.",
        "",
        f"With own restricted to the wrong first answers of the model's own kind "
        f"({own['counts']['own'][1]} on {own['problems']} problems, {own['counts']['own'][0]} "
        f"fixed): g = {fmt(own['g'])}. With cut-off replies left out: g = "
        f"{fmt(s['without_cut']['g'])}.",
        *in_range_lines(s["slip_in_range"], done),
        "",
        f"Seeded answers handed back (wrong, within the tolerance): own kind "
        f"{back['own-kind'][0]} of {back['own-kind'][1]}, slip {back['slip'][0]} of "
        f"{back['slip'][1]}.",
    ]


def whole(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0f}"


TOKEN_ROWS = {
    "fresh": "fresh attempts 2 to 5 of the second batch, same problems",
    "second_batch": "the second batch's reviews of the wrong first answers",
    "with": "test 1, with the system message",
    "without": "test 1, without the system message",
}


def added_after_lines(s: dict) -> list[str]:
    """Two points written after the results, with their figures (PREDICTIONS.md, addendum 8)."""
    a, arms = s["added_after"], s["arms"]
    seeds = ", ".join(map(str, a["by_seed"][:-1])) + f" and {a['by_seed'][-1]}"
    cut = ", ".join(map(str, a["as_if_cut"][:-1])) + f" and {a['as_if_cut'][-1]}"
    n, k = a["second_batch"][1], len(a["by_seed"])
    lines = [
        "",
        "### Added after the results",
        "",
        "Two points about test 1, written after its results. They change none of the verdicts "
        "above; addendum 8 tests them.",
        "",
        "P12's reference differs from the review it is compared with in three ways, not one: the "
        "second batch's fresh attempts kept the system message, had a reply limit of "
        f"{a['limit']} tokens, and were sent in another session of the model server. The "
        "comparison that changes one thing is the one inside test 1: without the system message "
        f"{arms['without']['right']} of {arms['without']['replies']} replies ended right, with "
        f"it {arms['with']['right']} of {arms['with']['replies']}.",
        "",
        "Arm (a) did not repeat the second batch. Its requests differ from the second batch's "
        "review requests only in the seed and the reply limit, and the prompt token counts are "
        f"the same in {a['same_prompt']} of {n} conversations. The second batch's replies ended "
        f"right in {a['second_batch'][0]} of {n} conversations; arm (a)'s ended right in {seeds} "
        f"of {n} by seed index, and in {cut} counting each reply longer than {a['limit']} tokens "
        f"as cut off and wrong. Against arm (a)'s {k * n} replies, the second batch's {n} are "
        f"{exact_text(a['test'])}, by the stratified exact test with the problem as stratum.",
        "",
        "| Replies | number | right | cut off | mean tokens written | median | mean, right | "
        "mean, wrong |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, name in TOKEN_ROWS.items():
        r = a["tokens"][key]
        lines.append(
            f"| {name} | {r['replies']} | {r['right']} | {r['cut']} | {r['mean']} | "
            f"{whole(r['median'])} | {r['mean_right']} | {r['mean_wrong']} |"
        )
    return lines


def section(summary: dict) -> str:
    """The report section on addendum 6; empty while neither test has replies."""
    if not (s := summary.get("weak_review")):
        return ""
    lines = ["", "## Why a review is weak: two tests (PREDICTIONS.md, addendum 6)"]
    if "no_system" in s:
        lines += no_system_lines(s["no_system"])
    if "error_kind" in s:
        lines += error_kind_lines(s["error_kind"])
    if "added_after" in s.get("no_system", {}):
        lines += added_after_lines(s["no_system"])
    return "\n".join(lines) + "\n"
