"""Items carry exact answers, and the seeded worked solutions say what they are meant to say."""

import re
from collections import Counter
from fractions import Fraction

import pytest

from review_vs_resolve import prompts
from review_vs_resolve.items import (
    CELLS,
    SCENARIOS,
    SEEDED_WRONG,
    STATES,
    Item,
    generate,
    pct,
    posterior,
)
from review_vs_resolve.scoring import parse_answer

ITEMS = generate(seed=11, n=96)


def test_bayes_rule_on_a_textbook_case():
    # Mammography problem as posed by Gigerenzer & Hoffrage (1995): 1%, 80%, 9.6% -> 7.8%.
    p = posterior(Fraction(1, 100), Fraction(80, 100), Fraction(96, 1000))
    assert p == Fraction(800, 800 + 99 * 96)  # 0.008 / (0.008 + 0.99 * 0.096)
    assert pct(p) == 7.8


def test_generation_is_deterministic_and_balanced():
    assert generate(seed=11, n=96) == ITEMS
    assert Counter(i.scenario for i in ITEMS) == {s: 24 for s in SCENARIOS}
    assert Counter((i.evidence, i.fa_format) for i in ITEMS) == {c: 16 for c in CELLS}


def test_posteriors_spread_over_the_stated_range():
    truths = [float(i.truth) for i in ITEMS]
    assert min(truths) >= 0.05 and max(truths) <= 0.95
    assert sum(t < 0.35 for t in truths) > 15 and sum(t > 0.65 for t in truths) > 15


@pytest.mark.parametrize("item", ITEMS[:24], ids=lambda i: i.item_id)
def test_seeded_answers_are_separated_and_wrong(item: Item):
    seeded = item.seeded()
    assert seeded["correct"] == item.truth
    for s in SEEDED_WRONG:
        assert abs(seeded[s] - item.truth) >= Fraction(8, 100)
    for a in SEEDED_WRONG:
        for b in SEEDED_WRONG:
            assert a == b or abs(seeded[a] - seeded[b]) >= Fraction(5, 100)


@pytest.mark.parametrize("item", ITEMS[:24], ids=lambda i: i.item_id)
def test_worked_solutions_end_in_their_stated_answer(item: Item):
    for state in STATES:
        text = prompts.solution(item, state)
        assert parse_answer(text) == pct(item.seeded()[state])


NUM = r"\d+(?:\.\d+)?"


def multiplication_errors(text: str) -> int:
    """Count 'a x b = c' lines whose arithmetic is off by more than rounding."""
    bad = 0
    for a, b, c in re.findall(rf"({NUM}) x ({NUM}) = ({NUM})", text):
        exact = float(a) * float(b)
        bad += abs(exact - float(c)) > 1e-3 * exact
    return bad


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: i.item_id)
def test_slip_has_exactly_one_arithmetic_error_and_correct_has_none(item: Item):
    assert multiplication_errors(prompts.solution(item, "correct")) == 0
    assert multiplication_errors(prompts.solution(item, "slip")) == 1
    assert multiplication_errors(prompts.solution(item, "joint")) == 0


def test_problem_text_states_the_parameters_in_the_cell_format():
    for item in ITEMS:
        text = prompts.problem(item)
        assert prompts.percent(item.hit) in text
        stated = 1 - item.fa if item.fa_format == "spec" else item.fa
        assert prompts.percent(stated) in text
        assert text.endswith(prompts.FORMAT)


def test_seeded_conversations_continue_the_fresh_one():
    """A seeded state differs from a fresh attempt only in the turns after the problem."""
    for item in ITEMS[:12]:
        fresh = prompts.fresh_conversation(item)
        assert fresh[0] == {"role": "system", "content": prompts.SYSTEM}
        for state in STATES:
            seeded = prompts.seeded_conversation(item, state, prompts.operator("review"))
            assert seeded[: len(fresh)] == fresh
            assert [m["role"] for m in seeded] == ["system", "user", "assistant", "user"]


def test_json_round_trip():
    for item in ITEMS:
        assert Item.from_json(item.to_json()) == item


def test_fallacy_values_match_their_formulas():
    item = Item(
        "x", "assay", "pos", "rate", Fraction(2, 100), Fraction(9, 10), Fraction(5, 100), 30, True
    )
    f = item.fallacies()
    assert f["joint"] == Fraction(18, 1000)
    assert f["fisherian"] == Fraction(9, 10)
    assert f["likelihood_subtraction"] == Fraction(85, 100)
    assert f["uniform_prior"] == Fraction(90, 95)
    assert pct(item.truth) == 26.9
    assert item.double_counted() > item.truth
