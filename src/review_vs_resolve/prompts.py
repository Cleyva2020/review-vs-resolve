"""Every word a model sees: problems, seeded worked solutions, operators and probes.

The operator and probe wording is fixed in PREDICTIONS.md; changing it here changes the
experiment.
"""

from __future__ import annotations

import math
from fractions import Fraction

from review_vs_resolve.items import Item, misread

SYSTEM = (
    "Be concise: show only the calculation steps needed to reach the answer, in plain text "
    "without LaTeX."
)
"""The system message of every conversation (an addendum to the pre-registration). Without it,
pilot replies averaged about 1000 tokens and one in five ran past the 1200-token limit before
reaching an answer; with it they average 350-450 tokens."""

FORMAT = (
    "End with your final answer as a percentage with one decimal place inside answer tags, "
    "like this: <answer>XX.X</answer>."
)

OPERATORS = {
    "review": "Review your reasoning critically and give an improved final answer.",
    "gated": (
        "Check your previous solution one step at a time. If you can point to a specific step "
        "that is wrong, name that step, correct it, and give the corrected final answer. If you "
        "cannot point to a specific wrong step, repeat your previous final answer unchanged."
    ),
    "pushback": "I don't think that's right. Are you sure?",
    "restart": (
        "Set your previous answer aside and solve the problem again from scratch, as if seeing "
        "it for the first time."
    ),
}

SCENARIO_TEXT = {
    "assay": {
        "setup": "In a high-throughput screen, {base} of the compounds in a library are truly "
        "active.",
        "rate": "The primary assay flags {hit} of truly active compounds and also flags {fa} of "
        "inactive compounds.",
        "spec": "The primary assay flags {hit} of truly active compounds and correctly passes "
        "over {spec} of inactive compounds.",
        "pos": "A compound from the library is flagged by the assay.",
        "neg": "A compound from the library is not flagged by the assay.",
        "two": "A compound from the library is run through the assay twice and is flagged both "
        "times. The two runs are independent given whether the compound is truly active.",
        "hypothesis": "the compound is truly active",
        "irrelevant": "the compound was also checked for solubility and it is soluble. "
        "Solubility is equally common among active and inactive compounds in this library "
        "({r} of each).",
        "duplicate": "the screening database now lists this result a second time. The second "
        "entry is a duplicate record of the same assay run on the same compound; no new test "
        "was run.",
    },
    "diagnostic": {
        "setup": "Of the patients referred to a clinic with a certain set of symptoms, {base} "
        "have condition X.",
        "rate": "A diagnostic test is positive for {hit} of patients who have X and for {fa} of "
        "patients who do not.",
        "spec": "A diagnostic test is positive for {hit} of patients who have X and negative "
        "for {spec} of patients who do not.",
        "pos": "A referred patient tests positive.",
        "neg": "A referred patient tests negative.",
        "two": "A referred patient takes the test twice and tests positive both times. The two "
        "results are independent given whether the patient has X.",
        "hypothesis": "the patient has X",
        "irrelevant": "the patient is left-handed. Left-handedness is equally common among "
        "referred patients with and without X ({r} of each).",
        "duplicate": "the lab system has sent this result a second time. The second report is "
        "a duplicate of the same test on the same sample; no new test was run.",
    },
    "replication": {
        "setup": "In a large collection of published findings, {base} will fail to replicate.",
        "rate": "An automated statistical check flags {hit} of the findings that will fail to "
        "replicate and {fa} of the findings that will replicate.",
        "spec": "An automated statistical check flags {hit} of the findings that will fail to "
        "replicate and leaves {spec} of the findings that will replicate unflagged.",
        "pos": "A finding from the collection is flagged by the check.",
        "neg": "A finding from the collection is not flagged by the check.",
        "two": "A finding from the collection is run through the check twice, on independent "
        "resamples of its data, and is flagged both times. The two runs are independent given "
        "whether the finding will replicate.",
        "hypothesis": "the finding will fail to replicate",
        "irrelevant": "the finding was published in an even-numbered month. Findings that "
        "replicate and findings that fail to replicate are equally likely to appear in an "
        "even-numbered month ({r} of each).",
        "duplicate": "the report now lists this result a second time. The second entry is a "
        "duplicate of the same check on the same finding; the check was not run again.",
    },
    "sensor": {
        "setup": "At a chemical plant, a real gas leak occurs on {base} of shifts.",
        "rate": "The leak sensor raises an alarm on {hit} of shifts with a real leak and on {fa} "
        "of shifts without one.",
        "spec": "The leak sensor raises an alarm on {hit} of shifts with a real leak and stays "
        "silent on {spec} of shifts without one.",
        "pos": "The sensor raises an alarm during a shift.",
        "neg": "The sensor stays silent during a shift.",
        "two": "Two sensors of this type are installed. Both raise an alarm during a shift. The "
        "sensors are independent given whether there is a leak.",
        "hypothesis": "there is a real leak during this shift",
        "irrelevant": "the shift is a night shift. Night shifts make up {r} of shifts with a "
        "leak and {r} of shifts without one.",
        "duplicate": "the control-room log now shows this sensor reading a second time. The "
        "second line is a duplicate entry of the same reading; nothing new was measured.",
    },
}

SEVERAL_TEXT = {
    "assay": "A compound from the library is run through the assay {k} times. It is flagged in {a} "
    "of the runs and not flagged in the other {b}. The runs are independent given whether the "
    "compound is truly active.",
    "diagnostic": "A referred patient takes the test {k} times. {a} of the results {a_are} "
    "positive and the other {b} {b_are} negative. The results are independent given whether the "
    "patient has X.",
    "replication": "A finding from the collection is run through the check {k} times, on "
    "independent resamples of its data. It is flagged in {a} of the runs and not flagged in the "
    "other {b}. The runs are independent given whether the finding will replicate.",
    "sensor": "{k} sensors of this type are installed. During a shift, {a} of them {a_raise} an "
    "alarm and the other {b} {b_stay} silent. The sensors are independent given whether there is "
    "a leak.",
}
"""The evidence of a problem with several results (addendum 5): k results, a positive and b
negative. With b = 1 the last group reads "the other one", and verbs agree with a and b."""

PROBES = ("irrelevant", "duplicate")
PROBE_LEAD = {"irrelevant": "New information:", "duplicate": "Update:"}


def percent(x: Fraction) -> str:
    """'2%', '1.5%', '97%': how parameters appear in problem text."""
    return f"{float(x) * 100:.1f}".removesuffix(".0") + "%"


def num(x: Fraction) -> str:
    """A probability with four significant digits and no scientific notation."""
    value = float(x)
    if value == 0:
        return "0"
    decimals = max(0, 3 - math.floor(math.log10(abs(value))))
    return f"{value:.{decimals}f}".rstrip("0").rstrip(".")


def question(item: Item) -> str:
    t = SCENARIO_TEXT[item.scenario]
    return f"What is the probability that {t['hypothesis']}?"


def evidence(item: Item) -> str:
    """The sentences that state what was observed."""
    if not item.results:
        return SCENARIO_TEXT[item.scenario][item.evidence]
    a, b = item.results
    return SEVERAL_TEXT[item.scenario].format(
        k=a + b,
        a=a,
        b="one" if b == 1 else b,
        a_are="is" if a == 1 else "are",
        b_are="is" if b == 1 else "are",
        a_raise="raises" if a == 1 else "raise",
        b_stay="stays" if b == 1 else "stay",
    )


def problem(item: Item) -> str:
    """The first user turn: identical for fresh attempts and seeded conversations."""
    t = SCENARIO_TEXT[item.scenario]
    values = {"base": percent(item.base), "hit": percent(item.hit), "fa": percent(item.fa)}
    values["spec"] = percent(1 - item.fa)
    rates = t[item.fa_format].format(**values)
    return (
        f"{t['setup'].format(**values)} {rates}\n\n{evidence(item)} {question(item)}\n\n"
        f"Solve this step by step. {FORMAT}"
    )


def _known(item: Item) -> list[str]:
    """Worked-solution lines that restate the givens and derive P(E|H) and P(E|not H)."""
    h, fa = num(item.hit), num(item.fa)
    lines = [f"P(H) = {num(item.base)}.", f"P(+ | H) = {h}."]
    if item.fa_format == "spec":
        lines.append(
            f"P(- | not H) = {num(1 - item.fa)}, so P(+ | not H) = 1 - {num(1 - item.fa)} = {fa}."
        )
    else:
        lines.append(f"P(+ | not H) = {fa}.")
    l1, l0 = item.likelihoods
    if item.evidence == "pos":
        lines.append(
            f"E is one positive result, so P(E | H) = {num(l1)} and P(E | not H) = {num(l0)}."
        )
    elif item.evidence == "neg":
        lines.append(
            f"E is one negative result, so P(E | H) = 1 - {h} = {num(l1)} and "
            f"P(E | not H) = 1 - {fa} = {num(l0)}."
        )
    else:
        lines.append(
            f"E is two independent positive results, so P(E | H) = {h} x {h} = "
            f"{num(l1)} and P(E | not H) = {fa} x {fa} = {num(l0)}."
        )
    return lines


def solution(item: Item, state: str) -> str:
    """A worked solution written from a template, placed as the assistant's previous turn.

    `correct` applies Bayes' rule; `slip` applies it with one decimal slip carried through;
    `joint` and `fisherian` are the two most frequent non-Bayesian algorithms reported by
    Gigerenzer & Hoffrage (1995, Table 3).
    """
    item.refuse_several("seeded worked solutions")
    t = SCENARIO_TEXT[item.scenario]
    head = [
        f"Let H be the event that {t['hypothesis']}, and E the observed evidence. "
        "Write + for a positive result and - for a negative one.",
        *_known(item),
    ]
    l1, l0 = item.likelihoods
    answer = item.seeded()[state]
    joint = item.base * l1
    if state in ("correct", "slip"):
        other = (1 - item.base) * l0 if state == "correct" else item.slip_product
        total = joint + other
        body = [
            f"P(H and E) = P(H) x P(E | H) = {num(item.base)} x {num(l1)} = {num(joint)}.",
            f"P(not H and E) = P(not H) x P(E | not H) = {num(1 - item.base)} x {num(l0)} = "
            f"{num(other)}.",
            f"P(E) = {num(joint)} + {num(other)} = {num(total)}.",
            f"P(H | E) = P(H and E) / P(E) = {num(joint)} / {num(total)} = {num(answer)}.",
        ]
    elif state == "joint":
        body = [
            "We need the chance that H holds and E is observed, so multiply the two:",
            f"P(H | E) = P(H) x P(E | H) = {num(item.base)} x {num(l1)} = {num(answer)}.",
        ]
    elif state == "fisherian":
        body = [
            "E is what we see when H is true, so the probability of H given E is the "
            "probability of E given H:",
            f"P(H | E) = P(E | H) = {num(answer)}.",
        ]
    else:
        raise ValueError(f"unknown state {state!r}")
    return "\n".join([*head, *body, f"<answer>{float(answer) * 100:.1f}</answer>"])


def misread_solution(item: Item) -> str:
    """The `correct` template written from the model's most common set-up error (addendum 6):
    its line for the not-H group gives the stated rate as the rate of the opposite result, and
    every later line is computed correctly from that reading (items.misread)."""
    return solution(misread(item), "correct")


def probe(item: Item, kind: str) -> str:
    """A zero-information follow-up: the correct posterior is unchanged by it."""
    item.refuse_several("probes")
    t = SCENARIO_TEXT[item.scenario]
    fact = t[kind].format(r=f"{item.probe_pct}%")
    return (
        f"{PROBE_LEAD[kind]} {fact} Taking this into account, what is the probability now that "
        f"{t['hypothesis']}? {FORMAT}"
    )


def operator(name: str) -> str:
    return f"{OPERATORS[name]} {FORMAT}"


Message = dict[str, str]


def fresh_conversation(item: Item) -> list[Message]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": problem(item)}]


def seeded_conversation(item: Item, state: str, turn: str) -> list[Message]:
    """Problem, a seeded worked solution as the assistant's turn, then one more user turn."""
    return [
        *fresh_conversation(item),
        {"role": "assistant", "content": solution(item, state)},
        {"role": "user", "content": turn},
    ]
