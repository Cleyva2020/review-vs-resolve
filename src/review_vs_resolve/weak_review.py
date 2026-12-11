"""Tests of why a `review` round fixes so few of the model's own wrong answers, all on the second
batch of qwen3.5:4b. Addendum 6 of PREDICTIONS.md:

- `no-system`: the second batch's review request after each wrong first answer, sent again with
  and without the system message, four replies each;
- `error-kind`: worked solutions in the first batch's template that carry the model's own most
  common set-up error or the first batch's planted slip, each reviewed four times.

Addendum 8:

- `fresh`: four fresh attempts at each of the same problems with and without the system message,
  at the reply limit of `no-system`;
- `replay`: requests already answered, sent again: the second batch's 35 review requests, and
  `no-system`'s requests with the system message and seed index 0 at reply limits 1200 and 3000.

Without --send nothing is sent: the requests are built from the committed files and the ones
missing from the transcripts are counted, with no server needed.

    python -m review_vs_resolve.weak_review no-system
    python -m review_vs_resolve.weak_review error-kind --send --unload-every 2
    python -m review_vs_resolve.weak_review replay --send --unload-every 1
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from review_vs_resolve import analysis as stats
from review_vs_resolve import prompts
from review_vs_resolve.client import (
    Cache,
    Settings,
    http_completion,
    request_body,
    request_key,
    run_requests,
    seed_for,
)
from review_vs_resolve.items import Item, misread
from review_vs_resolve.own_answers import CHAINS, OP, complete_problems
from review_vs_resolve.run import (
    Job,
    load_items,
    ollama_unload,
    record_model_info,
    transcript_path,
    unload_every,
)
from review_vs_resolve.scoring import outcome, parse_answer

MODEL = "qwen3.5:4b"
LIMITS = {"no-system": 3000, "error-kind": 1200, "fresh": 3000}  # reply limits
REPLIES = {"no-system": 4, "error-kind": 4, "fresh": 4}  # per arm or seeded solution
REPLAY = {"i": 1200, "ii": 1200, "iii": 3000}  # the replay's three parts and their reply limits
TESTS = (*LIMITS, "replay")
ARMS = ("with", "without")  # the system message
STATES = ("own-kind", "slip")  # the seeded worked solutions
MIN_GAP = Fraction(3, 100)  # a seeded answer's least distance from the right answer


@dataclass(frozen=True)
class Start:
    """A second-batch conversation whose first answer was wrong."""

    item: Item
    chain: int
    first: str  # the first answer, as the model wrote it


def review_messages(item: Item, first: str) -> list[dict]:
    """The second batch's review request: system message, problem, first answer, review line."""
    return [
        *prompts.fresh_conversation(item),
        {"role": "assistant", "content": first},
        {"role": "user", "content": prompts.operator(OP)},
    ]


def wrong_starts(batch: Path, model: str = MODEL) -> list[Start]:
    """The second batch's conversations whose first answer is wrong, on its complete problems, in
    file order. Every request of those problems is rebuilt from the committed files with the
    second batch's seeds and settings, and must have the key the batch recorded: so a request
    built from a start sends what the second batch sent, apart from the seed and reply limit."""
    items = {i.item_id: i for i in load_items(batch / "items.json")}
    cache, settings = Cache(transcript_path(batch, model)), Settings(model)

    def sent(messages: list[dict], *seed: object) -> dict:
        key = request_key(request_body(settings, messages, seed_for(*seed)))
        if key not in cache.records:
            raise ValueError(f"the second batch sent no such request (seed {seed})")
        return cache.records[key]

    starts = []
    for i in complete_problems(stats.load_trials(batch, items), list(items), model):
        for c in range(CHAINS):
            first = sent(prompts.fresh_conversation(items[i]), i, c)["response"]["content"]
            sent(review_messages(items[i], first), i, "chain", OP, c, 1)
            if outcome(parse_answer(first), items[i]) != "right":
                starts.append(Start(items[i], c, first))
    return starts


def carries(item: Item) -> bool:
    """Whether a problem can carry both seeded solutions: each one's answer at least MIN_GAP from
    the right answer and between 0.5% and 99.5%."""
    answers = (misread(item).truth, item.seeded()["slip"])
    return all(
        abs(a - item.truth) >= MIN_GAP and Fraction(1, 200) <= a <= Fraction(199, 200)
        for a in answers
    )


def kind_problems(starts: list[Start]) -> list[Item]:
    """The problems with a wrong first answer, in file order, that can carry both solutions."""
    seen = {s.item.item_id: s.item for s in starts}
    return [item for item in seen.values() if carries(item)]


def no_system_jobs(start: Start, settings: Settings) -> list[Job]:
    """One conversation's eight requests: the review request with the system message (as the
    second batch sent it) and without it, four replies each, with the same four seeds in both."""
    messages, iid = review_messages(start.item, start.first), start.item.item_id
    jobs = []
    for arm, sent in zip(ARMS, (messages, messages[1:]), strict=True):
        for s in range(REPLIES["no-system"]):
            meta = {
                "phase": "no-system",
                "item": iid,
                "chain": start.chain,
                "arm": arm,
                "sample": s,
            }
            seed = seed_for(iid, "no-system", start.chain, s)
            jobs.append((request_body(settings, sent, seed), meta))
    return jobs


def seeded_turn(item: Item, state: str) -> str:
    return prompts.misread_solution(item) if state == "own-kind" else prompts.solution(item, state)


def error_kind_jobs(item: Item, settings: Settings) -> list[Job]:
    """One problem's eight requests: each seeded worked solution as the assistant's turn, then the
    review line, four times, presented and seeded as the first batch's seeded requests were."""
    jobs = []
    for state in STATES:
        messages = [
            *prompts.fresh_conversation(item),
            {"role": "assistant", "content": seeded_turn(item, state)},
            {"role": "user", "content": prompts.operator(OP)},
        ]
        for s in range(REPLIES["error-kind"]):
            meta = {"phase": "seeded", "item": item.item_id, "state": state, "op": OP, "sample": s}
            seed = seed_for(item.item_id, state, OP, s)
            jobs.append((request_body(settings, messages, seed), meta))
    return jobs


def start_problems(starts: list[Start]) -> list[Item]:
    """The problems with a wrong first answer, in file order."""
    return list({s.item.item_id: s.item for s in starts}.values())


def fresh_attempt_jobs(item: Item, settings: Settings) -> list[Job]:
    """One problem's eight fresh attempts: the second batch's fresh request with and without the
    system message, four times each, with the same four new seeds in both."""
    messages, iid = prompts.fresh_conversation(item), item.item_id
    jobs = []
    for arm, sent in zip(ARMS, (messages, messages[1:]), strict=True):
        for s in range(REPLIES["fresh"]):
            meta = {"phase": "fresh", "item": iid, "arm": arm, "sample": s}
            jobs.append((request_body(settings, sent, seed_for(iid, "fresh", s)), meta))
    return jobs


def replay_jobs(start: Start) -> list[Job]:
    """One conversation's three replayed requests: (i) the second batch's review request as it
    was sent; (ii) no-system's request with the system message and seed index 0, at the second
    batch's reply limit; (iii) the same request as no-system sent it."""
    messages, iid, c = review_messages(start.item, start.first), start.item.item_id, start.chain
    seeds = {
        "i": seed_for(iid, "chain", OP, c, 1),
        "ii": seed_for(iid, "no-system", c, 0),
        "iii": seed_for(iid, "no-system", c, 0),
    }
    jobs = []
    for part, limit in REPLAY.items():
        meta = {"phase": "replay", "item": iid, "chain": c, "arm": part, "sample": 0}
        body = request_body(Settings(MODEL, max_tokens=limit), messages, seeds[part])
        jobs.append((body, meta))
    return jobs


def groups(test: str, batch: Path) -> list[list[Job]]:
    """A test's requests in the order they are sent: one conversation (no-system, replay) or one
    problem (error-kind, fresh) at a time."""
    starts = wrong_starts(batch)
    if test == "replay":
        return [replay_jobs(s) for s in starts]
    settings = Settings(MODEL, max_tokens=LIMITS[test])
    if test == "no-system":
        return [no_system_jobs(s, settings) for s in starts]
    if test == "fresh":
        return [fresh_attempt_jobs(item, settings) for item in start_problems(starts)]
    return [error_kind_jobs(item, settings) for item in kind_problems(starts)]


def command_line() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test", choices=TESTS)
    parser.add_argument("--batch", type=Path, default=Path("results/batch2"))
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--unload-every", type=int, metavar="N", help="with --send")
    parser.add_argument("--send", action="store_true", help="send what is missing to --base-url")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = command_line().parse_args(argv)
    folder = args.batch / args.test
    cache, plan = Cache(transcript_path(folder, MODEL)), groups(args.test, args.batch)
    if args.send:
        folder.mkdir(parents=True, exist_ok=True)
        record_model_info(args.base_url, MODEL, folder / "models.json")
        complete = http_completion(args.base_url)
        if args.unload_every:
            unload = lambda: ollama_unload(args.base_url, MODEL)  # noqa: E731
            complete = unload_every(complete, args.unload_every, unload)
        for jobs in plan:
            run_requests(jobs, complete, cache)
    missing = sum(request_key(body) not in cache.records for jobs in plan for body, _ in jobs)
    total = sum(map(len, plan))
    after = "" if args.send else "; nothing was sent"
    print(f"{args.test}: {total} requests in {len(plan)} groups, {missing} missing{after}")


if __name__ == "__main__":
    main()
