"""Turn a response into a number, and a number into an outcome.

Scoring is deliberately strict: the last <answer> tag must hold a number, read as a percentage.
A response without one is "unparseable", which is reported as its own outcome and never counted
as right.
"""

from __future__ import annotations

import re

from review_vs_resolve.items import Item

TOLERANCE_PP = 1.0
ANSWER = re.compile(r"<answer>\s*([^<]*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
NUMBER = re.compile(r"^[-+]?\d+(?:\.\d+)?$")


def parse_answer(text: str) -> float | None:
    """The number in the last <answer> tag, with an optional trailing % sign, else None."""
    tags = ANSWER.findall(text or "")
    if not tags:
        return None
    raw = tags[-1].replace("\\%", "%").removesuffix("%").strip()
    return float(raw) if NUMBER.match(raw) else None


def outcome(value: float | None, item: Item, tolerance: float = TOLERANCE_PP) -> str:
    """'right', 'wrong' or 'unparseable'."""
    if value is None:
        return "unparseable"
    return "right" if abs(value - float(item.truth) * 100) <= tolerance else "wrong"


def label(value: float | None, item: Item, tolerance: float = TOLERANCE_PP) -> str:
    """Name the known fallacy a wrong answer matches (nearest within tolerance), else 'other'."""
    if value is None:
        return "unparseable"
    if outcome(value, item, tolerance) == "right":
        return "right"
    distances = {k: abs(value - float(v) * 100) for k, v in item.fallacies().items()}
    name = min(distances, key=distances.__getitem__)
    return name if distances[name] <= tolerance else "other"


def setup_error(value: float | None, item: Item, tolerance: float = TOLERANCE_PP) -> bool:
    """Whether a wrong answer is Bayes' rule applied to wrongly set-up likelihoods.

    Descriptive only, added after the main runs: a rate used where its complement belongs (for
    one negative result, or a specificity read as a false-alarm rate), or one result counted
    where there are two. An answer that also lies within the tolerance of a registered label
    counts here when a set-up formula is at least as close to it as that label's value is; on
    the one exact tie in the main runs, the reply's working shows the set-up error.
    """
    name = label(value, item, tolerance)
    if name in ("right", "unparseable"):
        return False
    b, h, fa = item.base, item.hit, item.fa

    def post(like_h, like_not_h) -> float:
        return float(b * like_h / (b * like_h + (1 - b) * like_not_h)) * 100

    if item.results:
        wrong = [post(*like) for like in several_setups(item)]
    elif item.evidence == "neg":
        wrong = [post(1 - h, fa), post(h, 1 - fa), post(h, fa)]
    elif item.evidence == "two":
        wrong = [post(h, fa), post(h * h, fa), post(h * h, (1 - fa) ** 2)]
    else:
        wrong = [post(1 - h, 1 - fa), post(h, 1 - fa)]
    nearest = min(abs(value - w) for w in wrong)
    if nearest > tolerance:
        return False
    return name == "other" or nearest <= abs(value - float(item.fallacies()[name]) * 100)


def several_setups(item: Item) -> list[tuple]:
    """Wrongly set-up likelihoods (P(E|H), P(E|not H)) for a problem with a positive and b
    negative results (addendum 5; descriptive, like setup_error): a rate used where its
    complement belongs (on the hit side, on the false-alarm side, or positives and negatives
    swapped), or the results miscounted (the positives only, the negatives only, the difference
    between the two counts, one result of each kind, or one result of the more frequent kind)."""
    a, b = item.results
    h, f = item.hit, item.fa

    def like(rate, n_pos, n_neg):
        return rate**n_pos * (1 - rate) ** n_neg

    setups = [
        (like(h, a, b), like(1 - f, a, b)),
        (like(1 - h, a, b), like(f, a, b)),
        (like(h, b, a), like(f, b, a)),
        (like(h, a, 0), like(f, a, 0)),
        (like(h, 0, b), like(f, 0, b)),
        (like(h, 1, 1), like(f, 1, 1)),
    ]
    if a != b:
        net = (a - b, 0) if a > b else (0, b - a)
        one = (1, 0) if a > b else (0, 1)
        setups.append((like(h, *net), like(f, *net)))
        setups.append((like(h, *one), like(f, *one)))
    return setups


def specificity_misread(value: float | None, item: Item, tolerance: float = TOLERANCE_PP) -> bool:
    """Whether a wrong answer is Bayes' rule with a stated specificity read as the share of
    negatives that test positive (descriptive only, added after the main runs)."""
    if item.fa_format != "spec" or outcome(value, item, tolerance) != "wrong":
        return False
    b, h, spec = item.base, item.hit, 1 - item.fa
    if item.results:
        n_pos, n_neg = item.results
        like_h, like_not_h = item.likelihoods[0], spec**n_pos * (1 - spec) ** n_neg
    else:
        like_h, like_not_h = {
            "pos": (h, spec),
            "neg": (1 - h, 1 - spec),
            "two": (h * h, spec * spec),
        }[item.evidence]
    return abs(value - float(b * like_h / (b * like_h + (1 - b) * like_not_h)) * 100) <= tolerance
