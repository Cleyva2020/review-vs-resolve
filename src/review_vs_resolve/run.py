"""Run the experiment: fresh attempts, seeded states x operators, probes, multi-round chains.

Raw responses go to results/; nothing here computes a statistic. Every request is cached, so
an interrupted run resumes by running the same command again. Without --send, `run` only checks
the run plan against the cached transcripts and reports what is missing: it sends nothing and
needs no server.

    python -m review_vs_resolve.run items --seed 20261209 --n 60 --out results/items.json
    python -m review_vs_resolve.run run --model qwen3.5:4b --phases fresh seeded --ks 3
    python -m review_vs_resolve.run run --model qwen3.5:4b --phases fresh seeded --ks 3 --send
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from review_vs_resolve import prompts
from review_vs_resolve.client import (
    Cache,
    Completion,
    Settings,
    http_completion,
    request_body,
    run_requests,
    seed_for,
)
from review_vs_resolve.items import CELLS, STATES, Item, generate

Job = tuple[dict, dict]


def load_items(path: Path) -> list[Item]:
    return [Item.from_json(r) for r in json.loads(path.read_text())]


def drop_repeats(items: list[Item], earlier: list[Item]) -> list[Item]:
    """The items whose setting, evidence, format and three rates repeat neither an earlier item
    set nor an item before them, so that a new batch asks only problems not asked before."""

    def key(i: Item) -> tuple:
        return i.scenario, i.evidence, i.fa_format, i.base, i.hit, i.fa

    seen = {key(i): i.item_id for i in earlier}
    kept = []
    for item in items:
        if key(item) in seen:
            print(f"dropped {item.item_id}: it repeats {seen[key(item)]}")
        else:
            seen[key(item)] = item.item_id
            kept.append(item)
    return kept


def transcript_path(results: Path, model: str) -> Path:
    return results / "transcripts" / f"{model.replace(':', '-')}.jsonl"


def fresh_jobs(items: list[Item], settings: Settings, k: int) -> list[Job]:
    return [
        (
            request_body(settings, prompts.fresh_conversation(item), seed_for(item.item_id, s)),
            {"phase": "fresh", "item": item.item_id, "sample": s},
        )
        for item in items
        for s in range(k)
    ]


def seeded_jobs(items: list[Item], settings: Settings, turns: list[str], k: int) -> list[Job]:
    """Every seeded state followed by each operator; probes follow the correct state only."""
    jobs = []
    for turn in turns:
        is_probe = turn in prompts.PROBES
        for item in items:
            for state in ("correct",) if is_probe else STATES:
                text = prompts.probe(item, turn) if is_probe else prompts.operator(turn)
                messages = prompts.seeded_conversation(item, state, text)
                for s in range(k):
                    meta = {
                        "phase": "probe" if is_probe else "seeded",
                        "item": item.item_id,
                        "state": state,
                        "op": turn,
                        "sample": s,
                    }
                    seed = seed_for(item.item_id, state, turn, s)
                    jobs.append((request_body(settings, messages, seed), meta))
    return jobs


def run_chains(
    items: list[Item],
    settings: Settings,
    ops: list[str],
    chains: int,
    rounds: int,
    complete: Completion | None,
    cache: Cache,
    workers: int,
) -> int:
    """Multi-round runs from the model's own fresh answers, keeping the full history.

    Returns the number of requests still to be sent. A reply that is missing (or failed) stops
    its chain, and the chain's later rounds, which depend on it, count as missing too; a chain
    whose first answer is missing counts all its rounds as missing.
    """
    missing = 0
    fresh = {
        (r["meta"]["item"], r["meta"]["sample"]): r["response"]["content"]
        for r in cache.records.values()
        if r["meta"]["phase"] == "fresh"
    }
    for op in ops:
        histories = {
            (item.item_id, c): [
                *prompts.fresh_conversation(item),
                {"role": "assistant", "content": fresh[(item.item_id, c)]},
            ]
            for item in items
            for c in range(chains)
            if (item.item_id, c) in fresh
        }
        missing += rounds * (len(items) * chains - len(histories))
        for t in range(1, rounds + 1):
            turn = {"role": "user", "content": prompts.operator(op)}
            jobs = [
                (
                    request_body(settings, [*h, turn], seed_for(iid, "chain", op, c, t)),
                    {"phase": "chain", "item": iid, "op": op, "chain": c, "round": t},
                )
                for (iid, c), h in histories.items()
            ]
            print(f"{settings.model} chains {op} round {t}: {len(jobs)} requests")
            records = run_requests(jobs, complete, cache, workers)
            for key, record in zip(list(histories), records, strict=True):
                if record is None:  # missing or failed: stop this chain, a rerun resumes it
                    missing += 1 + rounds - t
                    del histories[key]
                else:
                    reply = {"role": "assistant", "content": record["response"]["content"]}
                    histories[key].extend([turn, reply])
    return missing


def record_model_info(base_url: str, model: str, path: Path) -> None:
    """Save the server version and the model's metadata (Ollama endpoints only)."""
    root = base_url.rstrip("/").removesuffix("/v1")
    info = json.loads(path.read_text()) if path.exists() else {}
    try:
        with urllib.request.urlopen(f"{root}/api/version", timeout=10) as r:
            version = json.load(r)
        request = urllib.request.Request(f"{root}/api/show", json.dumps({"model": model}).encode())
        with urllib.request.urlopen(request, timeout=30) as r:
            show = json.load(r)
    except OSError:
        return
    keep = ("details", "parameters", "thinking", "capabilities", "modified_at")
    info[model] = {"server": version, **{k: show.get(k) for k in keep}}
    path.write_text(json.dumps(info, indent=1) + "\n")


def command_line() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("items", help="generate an item set")
    make.add_argument("--seed", type=int, required=True)
    make.add_argument("--n", type=int, required=True)
    make.add_argument("--cells", nargs="*", default=[f"{e}-{f}" for e, f in CELLS])
    make.add_argument("--out", type=Path, required=True)
    make.add_argument(
        "--exclude",
        type=Path,
        nargs="*",
        default=[],
        help="drop problems that repeat one in these item files or an earlier one of the new set",
    )
    go = sub.add_parser("run", help="check the run plan against the transcripts, or query a model")
    go.add_argument("--model", required=True)
    go.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    go.add_argument("--items", type=Path, default=Path("results/items.json"))
    go.add_argument("--results", type=Path, default=Path("results"))
    go.add_argument("--phases", nargs="+", default=["fresh", "seeded", "chains"])
    go.add_argument("--kf", type=int, default=8, help="fresh attempts per item")
    go.add_argument("--ks", type=int, default=3, help="samples per seeded state and operator")
    go.add_argument("--ops", nargs="+", default=["review"])
    go.add_argument("--probes", nargs="*", default=list(prompts.PROBES))
    go.add_argument("--chain-ops", nargs="+", default=["review", "gated"])
    go.add_argument("--chains", type=int, default=4, help="multi-round chains per item")
    go.add_argument("--rounds", type=int, default=3)
    go.add_argument("--first", type=int, help="only the first N items")
    go.add_argument("--workers", type=int, default=1, help="requests in flight at once")
    go.add_argument(
        "--send",
        action="store_true",
        help="send requests missing from the transcripts to --base-url (default: only count them)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = command_line().parse_args(argv)
    if args.command == "items":
        cells = tuple(tuple(c.split("-")) for c in args.cells)
        items = generate(args.seed, args.n, cells)
        if args.exclude:
            earlier = [i for path in args.exclude for i in load_items(path)]
            items = drop_repeats(items, earlier)
            print(f"{args.n - len(items)} of {args.n} problems dropped as repeats")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps([i.to_json() for i in items], indent=1) + "\n")
        return

    items = load_items(args.items)[: args.first]
    settings = Settings(args.model)
    cache = Cache(transcript_path(args.results, args.model))
    complete = http_completion(args.base_url) if args.send else None
    if args.send:
        record_model_info(args.base_url, args.model, args.results / "models.json")
    missing = 0
    for phase in args.phases:
        if phase == "fresh":
            jobs = fresh_jobs(items, settings, args.kf)
        elif phase == "seeded":
            jobs = seeded_jobs(items, settings, args.ops, args.ks)
        elif phase == "probes":
            jobs = seeded_jobs(items, settings, args.probes, args.ks)
        elif phase == "chains":
            missing += run_chains(
                items,
                settings,
                args.chain_ops,
                args.chains,
                args.rounds,
                complete,
                cache,
                args.workers,
            )
            continue
        else:
            raise SystemExit(f"unknown phase {phase!r}")
        print(f"{args.model} {phase}: {len(jobs)} requests")
        missing += sum(r is None for r in run_requests(jobs, complete, cache, args.workers))
    if not args.send:
        print(f"{args.model}: {missing} missing from the transcripts; nothing was sent")


if __name__ == "__main__":
    main()
