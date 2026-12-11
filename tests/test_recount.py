"""scripts/recount.py agrees with the committed results, and notices a changed number on either
side: a reported value, or one raw reply."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "recount.py"


def recount(results: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--results", str(results)],
        capture_output=True,
        text=True,
        check=False,
    )


def copy(tmp_path: Path) -> Path:
    return Path(shutil.copytree(ROOT / "results", tmp_path / "results"))


def test_recount_matches_the_committed_results():
    done = recount(ROOT / "results")
    assert done.returncode == 0, done.stdout[-2000:]
    assert done.stdout.rstrip().endswith(", 0 mismatched")


def test_a_changed_reported_value_is_a_mismatch(tmp_path):
    results = copy(tmp_path)
    path = results / "summary.json"
    summary = json.loads(path.read_text())
    summary["second_batch"]["p8"]["expected"] += 0.001
    path.write_text(json.dumps(summary))
    done = recount(results)
    assert done.returncode == 1
    assert re.search(r"^P8 .*MISMATCH$", done.stdout, re.MULTILINE)


def test_a_changed_reply_is_a_mismatch(tmp_path):
    results = copy(tmp_path)
    truth = {i["item_id"]: i["truth_pct"] for i in json.loads((results / "items.json").read_text())}
    path = results / "transcripts" / "qwen3.5-4b.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    first = next(r for r in records if r["meta"]["phase"] == "fresh")
    first["response"]["content"] = f"<answer>{truth[first['meta']['item']] + 30:.1f}</answer>"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    done = recount(results)
    assert done.returncode == 1
    assert re.search(r"^qwen3.5:4b p .*MISMATCH$", done.stdout, re.MULTILINE)
