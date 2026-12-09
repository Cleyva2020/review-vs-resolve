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
