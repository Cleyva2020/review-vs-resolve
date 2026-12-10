"""Bayesian word problems with exact answers.

Each item is a base rate P(H), a hit rate P(+|H) and a false-alarm rate P(+|not H), plus the
form the evidence takes. Every number that scoring needs (the posterior, each seeded answer,
each fallacy's answer) is computed here with rational arithmetic, so a score never depends on
floating-point rounding.

Problems with several results (PREDICTIONS.md, addendum 5) have k independent results, a of them
positive and b negative, written as the evidence "a+b-". They are drawn from cells named "k6"
and the like; seeded worked solutions and probes are not defined for them.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, replace
from fractions import Fraction

SCENARIOS = ("assay", "diagnostic", "replication", "sensor")
EVIDENCE = ("pos", "neg", "two")  # one positive, one negative, two independent positives
FA_FORMATS = ("rate", "spec")  # false-alarm rate stated directly, or as a specificity
CELLS = tuple((e, f) for e in EVIDENCE for f in FA_FORMATS)

BASE_PCT = (0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50)
HIT_PCT = tuple(range(55, 100))
FA_PCT = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40)
PROBE_PCT = (20, 25, 30, 35, 40, 45, 55, 60, 65, 70, 75, 80)

SEEDED_WRONG = ("slip", "joint", "fisherian")
STATES = ("correct", *SEEDED_WRONG)
MIN_GAP_FROM_TRUTH = Fraction(8, 100)  # every seeded wrong answer is at least 8 pp off
MIN_GAP_BETWEEN = Fraction(5, 100)  # seeded wrong answers are at least 5 pp apart
LEVELS = (3, 4, 6, 8, 10, 15, 20)  # results per problem in the larger-model test (addendum 5)
SEVERAL = re.compile(r"(\d+)\+(\d+)-")


def counts(evidence: str) -> tuple[int, int] | None:
    """(positives, negatives) of a problem with several results, else None."""
    match = SEVERAL.fullmatch(evidence)
    return (int(match[1]), int(match[2])) if match else None


def pct(x: Fraction) -> float:
    """A probability as a percentage rounded to one decimal, the format answers use."""
    return round(float(x) * 100, 1)


def posterior(base: Fraction, l1: Fraction, l0: Fraction) -> Fraction:
    """Bayes' rule: P(H|E) from P(H), P(E|H) and P(E|not H)."""
    return base * l1 / (base * l1 + (1 - base) * l0)


@dataclass(frozen=True)
class Item:
    """One problem. Percent parameters are stored exactly as Fractions of 1."""

    item_id: str
    scenario: str
    evidence: str
    fa_format: str
    base: Fraction
    hit: Fraction
    fa: Fraction
    probe_pct: int  # share of each group with the irrelevant feature (likelihood ratio 1)
    slip_up: bool  # decimal slip multiplies (True) or divides (False) the false-alarm product

    @property
    def results(self) -> tuple[int, int] | None:
        """(positives, negatives) if the problem has several results, else None."""
        return counts(self.evidence)

    @property
    def likelihoods(self) -> tuple[Fraction, Fraction]:
        """P(E|H) and P(E|not H) for the evidence actually observed. For a positive and b
        negative results the binomial coefficient is the same on both sides, so it cancels."""
        if self.results:
            a, b = self.results
            return self.hit**a * (1 - self.hit) ** b, self.fa**a * (1 - self.fa) ** b
        if self.evidence == "pos":
            return self.hit, self.fa
        if self.evidence == "neg":
            return 1 - self.hit, 1 - self.fa
        return self.hit**2, self.fa**2

    @property
    def truth(self) -> Fraction:
        return posterior(self.base, *self.likelihoods)

    @property
    def slip_product(self) -> Fraction:
        """The false-alarm product P(not H)P(E|not H) after a decimal slip."""
        factor = Fraction(10) if self.slip_up else Fraction(1, 10)
        return (1 - self.base) * self.likelihoods[1] * factor

    def refuse_several(self, what: str) -> None:
        if self.results:
            raise ValueError(f"{what} are not defined for problems with several results")

    def seeded(self) -> dict[str, Fraction]:
        """The answer each seeded worked solution states."""
        self.refuse_several("seeded worked solutions")
        l1, _ = self.likelihoods
        joint = self.base * l1
        return {
            "correct": self.truth,
            "slip": joint / (joint + self.slip_product),
            "joint": joint,  # Gigerenzer & Hoffrage (1995): "joint occurrence", p(H & D)
            "fisherian": l1,  # Gigerenzer & Hoffrage (1995): "Fisherian", p(D|H)
        }

    def fallacies(self) -> dict[str, Fraction]:
        """Answers that known non-Bayesian algorithms produce, used to label wrong answers."""
        l1, l0 = self.likelihoods
        return {
            "joint": self.base * l1,
            "fisherian": l1,
            "likelihood_subtraction": l1 - l0,
            "base_rate_only": self.base,
            "uniform_prior": l1 / (l1 + l0),
        }

    def double_counted(self) -> Fraction:
        """The posterior if the same evidence were wrongly counted twice."""
        self.refuse_several("probes")
        l1, l0 = self.likelihoods
        return posterior(self.base, l1**2, l0**2)

    def to_json(self) -> dict:
        record = {k: getattr(self, k) for k in self.__dataclass_fields__}
        for k in ("base", "hit", "fa"):
            record[k] = str(record[k])
        record["truth_pct"] = pct(self.truth)
        if not self.results:
            record["seeded_pct"] = {k: pct(v) for k, v in self.seeded().items()}
        record["fallacy_pct"] = {k: pct(v) for k, v in self.fallacies().items()}
        if not self.results:
            record["double_counted_pct"] = pct(self.double_counted())
        return record

    @staticmethod
    def from_json(record: dict) -> Item:
        fields = {k: record[k] for k in Item.__dataclass_fields__}
        for k in ("base", "hit", "fa"):
            fields[k] = Fraction(fields[k])
        return Item(**fields)


def misread(item: Item) -> Item:
    """The problem as the model's most common set-up error reads it (addendum 6): the rate given
    for the not-H group taken as the rate of the opposite result, a specificity as a false-alarm
    rate or a false-alarm rate as a specificity. Its truth is the answer that reading gives."""
    item.refuse_several("misread problems")
    return replace(item, fa=1 - item.fa, fa_format="rate" if item.fa_format == "spec" else "spec")


def well_separated(item: Item) -> bool:
    """True if the posterior is in range and every seeded answer is unambiguous to score."""
    truth, seeded = item.truth, item.seeded()
    if not Fraction(5, 100) <= truth <= Fraction(95, 100):
        return False
    wrong = [seeded[s] for s in SEEDED_WRONG]
    if any(not Fraction(1, 200) <= w <= Fraction(199, 200) for w in wrong):
        return False
    if any(abs(w - truth) < MIN_GAP_FROM_TRUTH for w in wrong):
        return False
    pairs = [(a, b) for i, a in enumerate(wrong) for b in wrong[i + 1 :]]
    if any(abs(a - b) < MIN_GAP_BETWEEN for a, b in pairs):
        return False
    # A right answer must never also match a fallacy within the widest reported tolerance.
    return all(abs(v - truth) >= Fraction(3, 100) for v in item.fallacies().values())


def draw_item(rng: random.Random, item_id: str, scenario: str, cell: tuple[str, str]) -> Item:
    """Rejection-sample parameters so posteriors spread evenly over 5-95%."""
    if cell[0] not in EVIDENCE:
        return draw_several(rng, item_id, scenario, cell)
    while True:
        low = Fraction(5 + 10 * rng.randrange(9), 100)  # pick a 10-pp band, then fill it
        for _ in range(3000):
            item = Item(
                item_id=item_id,
                scenario=scenario,
                evidence=cell[0],
                fa_format=cell[1],
                base=Fraction(str(rng.choice(BASE_PCT))) / 100,
                hit=Fraction(rng.choice(HIT_PCT), 100),
                fa=Fraction(rng.choice(FA_PCT), 100),
                probe_pct=rng.choice(PROBE_PCT),
                slip_up=rng.random() < 0.5,
            )
            if low <= item.truth < low + Fraction(1, 10) and well_separated(item):
                return item


def draw_several(rng: random.Random, item_id: str, scenario: str, cell: tuple[str, str]) -> Item:
    """A problem with k results (cell "k<k>"): the same parameter grids and posterior bands as
    draw_item, with the number of positives drawn from 1 to k - 1 alongside the rates."""
    k = int(cell[0].removeprefix("k"))
    if cell[0] != f"k{k}" or k < 2:
        raise ValueError(f"unknown cell {cell[0]!r}")
    while True:
        low = Fraction(5 + 10 * rng.randrange(9), 100)
        for _ in range(3000):
            a = rng.randrange(1, k)
            item = Item(
                item_id=item_id,
                scenario=scenario,
                evidence=f"{a}+{k - a}-",
                fa_format=cell[1],
                base=Fraction(str(rng.choice(BASE_PCT))) / 100,
                hit=Fraction(rng.choice(HIT_PCT), 100),
                fa=Fraction(rng.choice(FA_PCT), 100),
                probe_pct=0,
                slip_up=False,
            )
            fallacies = item.fallacies().values()
            if low <= item.truth < low + Fraction(1, 10) and all(
                abs(v - item.truth) >= Fraction(3, 100) for v in fallacies
            ):
                return item


def generate(seed: int, n: int, cells: tuple[tuple[str, str], ...] = CELLS) -> list[Item]:
    """n items, cycling through scenarios and difficulty cells so both stay balanced."""
    rng = random.Random(seed)
    combos = [(s, c) for c in cells for s in SCENARIOS]
    rng.shuffle(combos)
    return [draw_item(rng, f"s{seed}-{i:03d}", *combos[i % len(combos)]) for i in range(n)]
