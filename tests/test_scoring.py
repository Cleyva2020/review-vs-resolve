"""Answers are parsed strictly; unparseable never counts as right."""

from fractions import Fraction

import pytest

from review_vs_resolve.items import Item
from review_vs_resolve.scoring import label, outcome, parse_answer, setup_error

ITEM = Item(
    "x", "assay", "pos", "rate", Fraction(2, 100), Fraction(9, 10), Fraction(5, 100), 30, True
)  # exact posterior 26.8657%


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("so <answer>26.9</answer>", 26.9),
        ("<answer> 26.9% </answer>", 26.9),
        ("<ANSWER>26.9\\%</ANSWER>", 26.9),
        ("<answer>10.0</answer> then <answer>26.9</answer>", 26.9),
        ("<answer>about 27</answer>", None),
        ("<answer>XX.X</answer>", None),
        ("The answer is 26.9%.", None),
        ("", None),
    ],
)
def test_parse_answer(text, value):
    assert parse_answer(text) == value


def test_tolerance_is_symmetric_around_the_exact_posterior():
    truth = float(ITEM.truth) * 100  # 26.8657
    assert outcome(truth + 0.99, ITEM) == outcome(truth - 0.99, ITEM) == "right"
    assert outcome(truth + 1.01, ITEM) == outcome(truth - 1.01, ITEM) == "wrong"
    assert outcome(28.0, ITEM) == "wrong"
    assert outcome(28.0, ITEM, tolerance=2.0) == "right"


def test_unparseable_is_its_own_outcome():
    assert outcome(None, ITEM) == "unparseable"
    assert label(None, ITEM) == "unparseable"


def test_wrong_answers_are_labeled_by_the_fallacy_they_match():
    assert label(1.8, ITEM) == "joint"
    assert label(90.0, ITEM) == "fisherian"
    assert label(94.7, ITEM) == "uniform_prior"
    assert label(50.0, ITEM) == "other"
    assert label(26.9, ITEM) == "right"


def test_setup_errors_are_bayes_rule_on_wrong_likelihoods():
    negative = Item(
        "y", "assay", "neg", "rate", Fraction(2, 5), Fraction(18, 25), Fraction(1, 4), 30, True
    )  # exact posterior 0.4 x 0.28 / (0.4 x 0.28 + 0.6 x 0.75) = 19.93%
    assert setup_error(42.7, negative)  # 0.112 / (0.112 + 0.6 x 0.25): no complement
    assert setup_error(65.8, negative)  # 0.288 / (0.288 + 0.6 x 0.25): no complements
    assert not setup_error(19.9, negative)  # right
    assert not setup_error(11.2, negative)  # joint occurrence keeps its registered label
    assert not setup_error(39.0, negative)  # hit rate not complemented, but within 1 pp of the
    # base rate (40%): the registered label wins
    assert not setup_error(80.0, negative)
    assert not setup_error(None, negative)
