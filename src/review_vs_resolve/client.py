"""A small client for OpenAI-compatible chat endpoints, with a response cache.

Every request is identified by the SHA-256 of its full JSON body (model, sampling settings,
seed and messages). A rerun never repeats a request it already made, and the analysis can be
reproduced from the cache alone, without a model server.

Claude models are called through the Claude command-line tool instead (claude_completion), behind
the same Completion function.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar

Completion = Callable[[dict], dict]  # request body -> {"content", "finish_reason", "usage"}


@dataclass(frozen=True)
class Settings:
    """Sampling settings pinned for every request; thinking is switched off."""

    model: str
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 1200
    reasoning_effort: str = "none"


@dataclass(frozen=True)
class ClaudeSettings:
    """What the Claude command-line tool lets a caller pin (addendum 5): the model, the effort
    level and the tool's version. Thinking is adaptive and cannot be switched off; "low" is the
    lowest effort. Temperature, top_p, a seed and a reply limit cannot be set, so they are the
    tool's own (its requests carry a limit of 128000 tokens)."""

    model: str
    effort: str = "low"
    tool: str = "2.1.337"
    seed_name: ClassVar[str] = "sample"  # not sent: it only tells a request's samples apart


def request_body(settings: Settings | ClaudeSettings, messages: list[dict], seed: int) -> dict:
    name = getattr(settings, "seed_name", "seed")
    return {**asdict(settings), name: seed, "messages": messages}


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


class RateLimitError(RuntimeError):
    """The tool reported a rate or usage limit; nothing more is sent in this run."""


def tool_version(executable: str) -> str:
    done = subprocess.run([executable, "--version"], capture_output=True, text=True, check=True)
    return done.stdout.split()[0]


class ClaudeTool:
    """Calls through the Claude command-line tool from `workdir`, an empty folder outside any
    project, with only HOME, USER, LOGNAME, PATH and TERM set, so no project instructions or
    memory are loaded.

    A first turn is saved as a session. A follow-up turn resumes the session whose first reply
    it continues (looked up in an index kept beside `workdir`), forked, so that the saved first
    turn never changes and every follow-up sees exactly one first turn. After the first rate- or
    usage-limit error, every later call fails at once without calling the tool.
    """

    def __init__(self, executable: str, workdir: Path, timeout: float = 900):
        self.executable, self.workdir, self.timeout = executable, workdir, timeout
        self.version, self.lock, self.tripped = tool_version(executable), threading.Lock(), []
        self.index_path = workdir.parent / f"{workdir.name}.sessions.json"
        self.env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME")}
        self.env |= {"PATH": "/usr/bin:/bin", "TERM": "dumb"}

    def call(self, body: dict, prompt: str, extra: list[str]) -> dict:
        args = [self.executable, "-p", prompt, "--model", body["model"], "--tools", ""]
        args += ["--system-prompt", body["messages"][0]["content"], "--output-format", "json"]
        args += ["--strict-mcp-config", "--effort", body["effort"], *extra]
        done = subprocess.run(
            args, cwd=self.workdir, env=self.env, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, timeout=self.timeout,
        )  # fmt: skip
        try:
            out = json.loads(done.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"exit {done.returncode}: {done.stderr[-300:]}") from None
        if out.get("is_error") or done.returncode:
            error = f"{out.get('api_error_status')} {out.get('subtype')}: {out.get('result')}"
            if out.get("api_error_status") in (429, 529) or "limit" in error.lower():
                self.tripped.append(error)
                raise RateLimitError(error)
            raise RuntimeError(error)
        return out

    def index(self, update: Callable[[dict], object]) -> object:
        """Read, change and save the session index, one thread at a time."""
        with self.lock:
            path = self.index_path
            data = json.loads(path.read_text()) if path.exists() else {}
            result = update(data)
            path.write_text(json.dumps(data, indent=1))
            return result

    def turn(self, body: dict) -> dict:
        """Send a first turn as a new saved session, or a follow-up as a fork of its first turn."""
        messages = body["messages"]
        if len(messages) == 2:
            session = str(uuid.uuid4())
            out = self.call(body, messages[1]["content"], ["--session-id", session])
            reply = {"role": "assistant", "content": out.get("result") or ""}
            key = conversation_key(body, [*messages, reply])
            self.index(lambda d: d.setdefault("first", {}).setdefault(key, []).append(session))
            return out
        if len(messages) != 4:
            raise ValueError("only a first turn and one follow-up turn are supported")
        key = conversation_key(body, messages[:3])
        first = self.index(lambda d: d.get("first", {}).get(key, [None])[0])
        if first is None:
            raise RuntimeError("no saved session holds this first reply")
        out = self.call(body, messages[3]["content"], ["--resume", first, "--fork-session"])
        self.index(lambda d: d.setdefault("forks", []).append(out["session_id"]))
        return out

    def __call__(self, body: dict) -> dict:
        if self.tripped:
            raise RateLimitError(f"stopped after a limit error: {self.tripped[0]}")
        if body["tool"] != self.version:
            raise RuntimeError(f"the tool is version {self.version}, not {body['tool']}")
        out = self.turn(body)
        usage, models = out.get("usage", {}), out.get("modelUsage", {})
        keep = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        return {
            "content": out.get("result") or "",
            "thinking": "",  # the tool does not return thinking text, only its token count
            "finish_reason": out.get("stop_reason"),
            "usage": {
                **{k: usage.get(k) for k in keep},
                "completion_tokens": usage.get("output_tokens"),
                "thinking_tokens": usage.get("output_tokens_details", {}).get("thinking_tokens"),
                "models": sorted(models),
                "max_output_tokens": max(m.get("maxOutputTokens") or 0 for m in models.values()),
            },
        }


def claude_completion(executable: str, workdir: Path, timeout: float = 900) -> Completion:
    """The Completion function for a Claude model (see ClaudeTool)."""
    return ClaudeTool(executable, workdir, timeout)


def conversation_key(body: dict, messages: list[dict]) -> str:
    return request_key({"model": body["model"], "effort": body["effort"], "messages": messages})


class Cache:
    """Append-only JSONL of responses keyed by request hash."""

    def __init__(self, path: Path):
        self.path = path
        self.records: dict[str, dict] = {}
        if path.exists():
            with open(path) as f:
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
