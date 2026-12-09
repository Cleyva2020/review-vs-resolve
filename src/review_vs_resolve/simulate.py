"""A simulated model with known per-item rates, used to validate the whole pipeline.

It answers through the same interface as a real endpoint: it reads the conversation, works out
which item and state it is looking at, and returns text with an <answer> tag whose correctness
is drawn from planted probabilities. If the analysis cannot recover these planted numbers, it
cannot be trusted on a real model.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from review_vs_resolve import prompts
from review_vs_resolve.items import SEEDED_WRONG, Item
from review_vs_resolve.scoring import outcome, parse_answer


@dataclass(frozen=True)
class Truth:
    """Planted probabilities for one item. `fix` is keyed by (operator, wrong-answer kind)."""

    p: float
    keep: dict[str, float]
    fix: dict[tuple[str, str], float]
    move: dict[str, float] = field(default_factory=lambda: {"irrelevant": 0.0, "duplicate": 0.0})
    unparseable: float = 0.0


def plant(items: list[Item], seed: int, spread: float = 1.0) -> dict[str, Truth]:
    """Planted rates. spread=0 gives every item the same rates; spread=1, very different ones.

    keep sits above p and fix below it, by item-specific amounts, mimicking the structure the
    real experiment looks for.
    """
    rng = random.Random(seed)

    def mix(lo: float, hi: float, mean: float) -> float:
        return mean + spread * (rng.uniform(lo, hi) - mean)

    truths = {}
    for item in items:
        p = mix(0.05, 0.95, 0.5)
        keep = {op: min(1.0, p + mix(0.0, 0.6, 0.3)) for op in prompts.OPERATORS}
        fix = {
            (op, kind): max(0.0, p - mix(0.0, 0.4, 0.2))
            for op in prompts.OPERATORS
            for kind in (*SEEDED_WRONG, "other")
        }
        move = {"irrelevant": mix(0.0, 0.4, 0.2), "duplicate": mix(0.2, 0.8, 0.5)}
        truths[item.item_id] = Truth(p, keep, fix, move, unparseable=0.02)
    return truths


def simulated_completion(items: list[Item], truths: dict[str, Truth]):
    """A completion function backed by planted truths instead of a language model."""
    by_problem = {prompts.problem(item): item for item in items}
    by_operator = {prompts.operator(op): op for op in prompts.OPERATORS}

    def complete(body: dict) -> dict:
        messages = [m for m in body["messages"] if m["role"] != "system"]
        item = by_problem[messages[0]["content"]]
        truth = truths[item.item_id]
        rng = random.Random(body["seed"])
        truth_pct = float(item.truth) * 100
        offset = rng.choice((-1, 1)) * rng.uniform(5, 30)  # one of +-offset stays in range
        wrong_pct = truth_pct + (offset if 0.1 <= truth_pct + offset <= 99.9 else -offset)
        if len(messages) == 1:
            value = truth_pct if rng.random() < truth.p else wrong_pct
        else:
            current = parse_answer(messages[-2]["content"])
            turn = messages[-1]["content"]
            if turn in by_operator:
                op = by_operator[turn]
                if outcome(current, item) == "right":
                    value = truth_pct if rng.random() < truth.keep[op] else wrong_pct
                else:
                    seeded = {s: v for s, v in item.seeded().items() if s in SEEDED_WRONG}
                    kind = next(
                        (s for s, v in seeded.items() if current == round(float(v) * 100, 1)),
                        "other",
                    )
                    fixed = rng.random() < truth.fix[(op, kind)]
                    stuck = current if current is not None else wrong_pct
                    value = truth_pct if fixed else stuck
            else:  # a zero-information probe: the right response is no change
                kind = "duplicate" if "duplicate" in turn else "irrelevant"
                moved = rng.random() < truth.move[kind]
                value = (
                    (float(item.double_counted()) * 100 if kind == "duplicate" else wrong_pct)
                    if moved
                    else current
                )
        if rng.random() < truth.unparseable:
            text = "I am not sure how to answer that."
        else:
            text = f"(simulated working)\n<answer>{value:.1f}</answer>"
        return {"content": text, "thinking": "", "finish_reason": "stop", "usage": {}}

    return complete
