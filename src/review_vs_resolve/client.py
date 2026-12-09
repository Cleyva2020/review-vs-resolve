"""A small client for OpenAI-compatible chat endpoints, with a response cache.

Every request is identified by the SHA-256 of its full JSON body (model, sampling settings,
seed and messages). A rerun never repeats a request it already made, and the analysis can be
reproduced from the cache alone, without a model server.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

Completion = Callable[[dict], dict]  # request body -> {"content", "finish_reason", "usage"}


@dataclass(frozen=True)
class Settings:
    """Sampling settings pinned for every request; thinking is switched off."""

    model: str
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 1200
    reasoning_effort: str = "none"


def request_body(settings: Settings, messages: list[dict], seed: int) -> dict:
    return {**asdict(settings), "seed": seed, "messages": messages}


def request_key(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def seed_for(*parts: object) -> int:
    """A stable 31-bit seed from a request's identity, so reruns sample identically."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


def http_completion(base_url: str, timeout: float = 900) -> Completion:
    """POST to {base_url}/chat/completions and keep only what the analysis needs."""

    def complete(body: dict) -> dict:
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
        choice = data["choices"][0]
        return {
            "content": choice["message"].get("content") or "",
            "thinking": choice["message"].get("reasoning") or "",
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage", {}),
        }

    return complete


class Cache:
    """Append-only JSONL of responses keyed by request hash (reads .jsonl or .jsonl.gz)."""

    def __init__(self, path: Path):
        self.path = path
        self.records: dict[str, dict] = {}
        for source in (path.with_suffix(".jsonl.gz"), path):
            if source.exists():
                with (gzip.open if source.suffix == ".gz" else open)(source, "rt") as f:
                    for line in f:
                        record = json.loads(line)
                        self.records[record["key"]] = record

    def add(self, record: dict) -> None:
        self.records[record["key"]] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")


def run_requests(
    jobs: list[tuple[dict, dict]], complete: Completion | None, cache: Cache, workers: int = 1
) -> list[dict | None]:
    """Run (body, meta) jobs, at most `workers` at a time; return records in job order.

    Cached requests are not sent again. Without a completion function nothing is sent: requests
    missing from the cache are counted and come back as None. A request that fails three times
    is reported and left out (None), so an interrupted or partly failed run resumes by simply
    running it again.
    """

    def attempt(body: dict) -> tuple[dict, float]:
        for tries in range(3):
            start = time.monotonic()
            try:
                return complete(body), time.monotonic() - start
            except Exception as error:  # network errors, timeouts, server restarts
                if tries == 2:
                    raise
                print(f"retrying after {error!r}", file=sys.stderr)
                time.sleep(5 * (tries + 1))
        raise AssertionError("unreachable")

    keys = [request_key(body) for body, _ in jobs]
    todo = {k: (body, meta) for k, (body, meta) in zip(keys, jobs, strict=True)}
    todo = {k: job for k, job in todo.items() if k not in cache.records}
    if complete is None:
        print(f"  {len(todo)} of {len(jobs)} not in the transcripts; not sent")
        return [cache.records.get(k) for k in keys]
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(attempt, body): k for k, (body, _) in todo.items()}
        for done, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            body, meta = todo[key]
            try:
                response, elapsed = future.result()
            except Exception as error:
                failed += 1
                print(f"failed {meta}: {error!r}", file=sys.stderr)
                continue
            settings = {k: v for k, v in body.items() if k != "messages"}
            cache.add(
                {
                    "key": key,
                    "meta": meta,
                    "request": settings,
                    "response": response,
                    "elapsed_s": round(elapsed, 2),
                }
            )
            if done % 50 == 0:
                print(f"  {done}/{len(todo)} done", file=sys.stderr)
    if failed:
        print(f"{failed} requests failed; run again to retry them", file=sys.stderr)
    return [cache.records.get(k) for k in keys]
