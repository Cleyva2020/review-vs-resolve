"""The difficulty and reply-limit rules of the larger-model test (PREDICTIONS.md, addendum 5).

For each model the pilot goes up through the levels (results per problem): 24 pilot problems per
level, one fresh attempt each. The model's level is the first at which at most 20 of the 24 are
right. A local model also gets one `review` round after each attempt at that level. If more
than 2 of the 24 attempts, or of the 24 reviews, stop at the reply limit of 1200 tokens, the
level is sent again at 1600, and the model keeps 1600 from then on. More than 2 cut at 1600: the
model is limited by reply length. Above 20 right at every level: the model is at the ceiling.

    python -m review_vs_resolve.levels --model qwen3.5:9b           # the rule so far; sends nothing
    python -m review_vs_resolve.levels --model qwen3.5:9b --send    # sends what the rule needs
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from review_vs_resolve import prompts
from review_vs_resolve.client import (
    Cache,
    ClaudeSettings,
    Completion,
    Settings,
    claude_completion,
    http_completion,
    request_body,
    request_key,
    run_requests,
    seed_for,
)
from review_vs_resolve.items import LEVELS, Item
from review_vs_resolve.run import (
    AnySettings,
    Job,
    fresh_jobs,
    load_items,
    ollama_unload,
    record_claude_info,
    record_model_info,
    run_chains,
    transcript_path,
)
from review_vs_resolve.scoring import outcome, parse_answer

PILOT_N, MAX_RIGHT, MAX_CUT = 24, 20, 2
LIMITS = (1200, 1600)
LOCAL_LEVELS = (3, 4, 6, 8, 10)
CONTEXT = 4096  # the server's context window; a review chain must fit in it


def pilot_seed(k: int) -> int:
    return 1000 + k


def main_seed(k: int) -> int:
    return 2000 + k


@dataclass(frozen=True)
class Step:
    level: int
    limit: int | None  # the reply limit; None for Claude models, which have none
    phase: str  # "fresh" or "review"


def is_claude(model: str) -> bool:
    return model.startswith("claude-")


def settings_for(model: str, limit: int | None) -> AnySettings:
    return ClaudeSettings(model) if is_claude(model) else Settings(model, max_tokens=limit)


def is_cut(record: dict) -> bool:
    """Whether a reply stopped at the reply limit ("length" locally, "max_tokens" from Claude)."""
    return record["response"].get("finish_reason") in ("length", "max_tokens")


def review_jobs(items: list[Item], settings: AnySettings, cache: Cache) -> list[Job] | None:
    """The round-1 `review` requests after fresh attempt 0, as run_chains sends them; None while
    a fresh reply is missing."""
    jobs = []
    for item in items:
        first = cache.records.get(request_key(fresh_jobs([item], settings, 1)[0][0]))
        if first is None:
            return None
        history = [
            *prompts.fresh_conversation(item),
            {"role": "assistant", "content": first["response"]["content"]},
            {"role": "user", "content": prompts.operator("review")},
        ]
        seed = seed_for(item.item_id, "chain", "review", 0, 1)
        meta = {"phase": "chain", "item": item.item_id, "op": "review", "chain": 0, "round": 1}
        jobs.append((request_body(settings, history, seed), meta))
    return jobs


def outcomes(step: Step, items: list[Item], model: str, cache: Cache) -> list | None:
    """(right, cut) for each pilot problem of a step, or None while any reply is missing."""
    settings = settings_for(model, step.limit)
    if step.phase == "fresh":
        jobs = fresh_jobs(items, settings, 1)
    else:
        jobs = review_jobs(items, settings, cache)
    records = [cache.records.get(request_key(body)) for body, _ in jobs or []]
    if not jobs or any(r is None for r in records):
        return None
    return [
        (outcome(parse_answer(r["response"]["content"]), item) == "right", is_cut(r))
        for r, item in zip(records, items, strict=True)
    ]


def walk(model: str, outcome_of: Callable[[Step], list | None]) -> tuple[list, Step | None, str]:
    """Apply the rules to the replies so far: what each step showed, the next step to send
    (None once the rules have decided), and the decision."""
    claude = is_claude(model)
    limit = None if claude else LIMITS[0]
    log: list[dict] = []
    for k in LEVELS if claude else LOCAL_LEVELS:
        phase = "fresh"
        while True:
            step = Step(k, limit, phase)
            got = outcome_of(step)
            if got is None:
                return log, step, "pending"
            right, cut = sum(r for r, _ in got), sum(c for _, c in got)
            log.append({"level": k, "limit": limit, "phase": phase, "right": right, "cut": cut})
            if cut > MAX_CUT and limit == LIMITS[0]:
                limit, phase = LIMITS[1], "fresh"  # this level again, at the higher limit
                continue
            if cut > MAX_CUT:
                return log, None, "limited by reply length"
            if phase == "fresh" and right > MAX_RIGHT:
                break
            if phase == "review" or claude:
                return log, None, f"level {k}" + ("" if claude else f", reply limit {limit}")
            phase = "review"
    return log, None, "ceiling"


def pilot_items(folder: Path, k: int) -> list[Item]:
    return load_items(folder / f"items-k{k}.json")


def fits_context(cache: Cache, limit: int = LIMITS[1]) -> bool:
    """Whether the longest pilot prompt, a reply, the review line and a second reply, each at
    the higher limit, fit the context window (64 tokens allowed for the review line)."""
    prompts_seen = [
        r["response"]["usage"].get("prompt_tokens", 0)
        for r in cache.records.values()
        if r["meta"]["phase"] == "fresh"
    ]
    return max(prompts_seen, default=0) + 2 * limit + 64 <= CONTEXT


def send(
    model: str, folder: Path, complete: Completion, cache: Cache, workers: int, unload
) -> None:
    """Send what the rules need, step by step, until they decide. A local model gets one
    problem at a time and is unloaded after each. A step that ends with replies still missing
    (a failure or a rate limit) stops the loop; running again resumes it."""
    while True:
        _, step, _ = walk(model, lambda s: outcomes(s, pilot_items(folder, s.level), model, cache))
        if step is None:
            return
        if step.limit == LIMITS[1] and not fits_context(cache):
            raise SystemExit("a chain at the higher limit may not fit the context; nothing sent")
        items, settings = pilot_items(folder, step.level), settings_for(model, step.limit)
        for group in [[item] for item in items] if unload else [items]:
            if step.phase == "fresh":
                run_requests(fresh_jobs(group, settings, 1), complete, cache, workers)
            else:
                run_chains(group, settings, ["review"], 1, 1, complete, cache, workers)
            if unload:
                unload()
        if outcomes(step, items, model, cache) is None:
            print("replies are still missing; run the same command again to resume")
            return


def command_line() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--results", type=Path, default=Path("results/larger/pilot"))
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--claude", help="path to the Claude command-line tool (Claude models)")
    parser.add_argument("--claude-dir", type=Path, help="empty working folder for the Claude tool")
    parser.add_argument("--workers", type=int, default=1, help="requests in flight at once")
    parser.add_argument("--send", action="store_true", help="send what the rules need next")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = command_line().parse_args(argv)
    cache = Cache(transcript_path(args.results, args.model))
    if args.send and is_claude(args.model):
        if not (args.claude and args.claude_dir):
            raise SystemExit("sending to a Claude model needs --claude and --claude-dir")
        record_claude_info(ClaudeSettings(args.model), args.results / "models.json")
        complete = claude_completion(args.claude, args.claude_dir)
        send(args.model, args.results, complete, cache, args.workers, None)
    elif args.send:
        record_model_info(args.base_url, args.model, args.results / "models.json")
        complete = http_completion(args.base_url)

        def unload() -> None:
            ollama_unload(args.base_url, args.model)

        send(args.model, args.results, complete, cache, args.workers, unload)
    lookup = lambda s: outcomes(s, pilot_items(args.results, s.level), args.model, cache)  # noqa: E731
    log, step, decision = walk(args.model, lookup)
    for e in log:
        limit = f"limit {e['limit']}, " if e["limit"] else ""
        counts = f"{e['right']} of {PILOT_N} right, {e['cut']} cut"
        print(f"{args.model} k={e['level']} {e['phase']}: {limit}{counts}")
    after = f"; next: k={step.level} {step.phase}" if step else ""
    print(f"{args.model}: {decision}{after}" + ("" if args.send else "; nothing was sent"))


if __name__ == "__main__":
    main()
