"""The larger-model test (PREDICTIONS.md, addendum 5): what the pilot rules decided for each
model, and, on each main run, P9 to P11 beside what the small model showed. It goes under its
own key at the end of summary.json and in its own section at the end of report.md."""

from __future__ import annotations

import json
from pathlib import Path

from review_vs_resolve import analysis as stats
from review_vs_resolve.client import Cache
from review_vs_resolve.levels import PILOT_N, outcomes, pilot_items, walk
from review_vs_resolve.own_answers import analyse_batch, complete_problems, pooled_difference
from review_vs_resolve.run import load_items, transcript_path
from review_vs_resolve.tables import p_is
from review_vs_resolve.verdicts import fmt

MODELS = (
    "qwen3.5:9b",
    "gemma4:12b",
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-fable-5-2",
)
SMALL = {  # the small model's second batch, as addendum 5 registers it
    "p9": "12 of 35 against 22.0 expected",
    "p9_uncut": "12 of 32 against 20.5 expected",
    "p10": "20 of 35 = 0.57 [0.40, 0.74]; L = 0.3953",
    "p11": "+0.045 [0.004, 0.086]; 2.28 against 2 calls",
}
REOPENED = "reopened under higher memory limits (addendum 7)"


def guard_sizes(folder: Path) -> dict:
    """The loaded sizes the memory guard read during the local pilots (sizes.json), by model."""
    path = folder / "sizes.json"
    return json.loads(path.read_text())["models"] if path.exists() else {}


def pilot(folder: Path, model: str) -> dict | None:
    """What the difficulty and reply-limit rules decided from a model's pilot replies, and
    whether the memory limits kept the model from running (before or after a decision)."""
    path = transcript_path(folder, model)
    if not path.exists():
        return None
    cache = Cache(path)
    log, step, decision = walk(
        model, lambda s: outcomes(s, pilot_items(folder, s.level), model, cache)
    )
    size = guard_sizes(folder).get(model)
    if size and size["not_run"]:
        reason = f"not run: {size['not_run']}"
        decision = reason if step else f"{decision}; {reason}"
    else:
        decision += f"; next: k={step.level} {step.phase}" if step else ""
        decision += f"; largest loaded size {size['largest_gb']:.1f} GB" if size else ""
    return {"steps": log, "decision": decision, "replies": len(cache.records), "size": size}


def main_run(folder: Path, model: str) -> dict | None:
    """P9 to P11 on a model's main run: the problems of the level file its replies come from."""
    if not transcript_path(folder, model).exists():
        return None
    sets = {p.stem: {i.item_id: i for i in load_items(p)} for p in folder.glob("items-k*.json")}
    every = {k: v for items in sets.values() for k, v in items.items()}
    trials = [t for t in stats.load_trials(folder, every) if t.model == model]
    asked = {t.item for t in trials}
    name = next((n for n, items in sorted(sets.items()) if asked & set(items)), None)
    if name is None or not complete_problems(trials, list(sets[name]), model):
        return None
    return {"problem_set": f"{name}.json", **analyse_batch(trials, sets[name], model)}


def larger(results: Path) -> dict | None:
    """The pilot decisions, each main run, and P11 pooled over the main runs."""
    folder = results / "larger"
    if not (folder / "pilot" / "transcripts").is_dir():
        return None
    out: dict = {"pilot": {}, "main": {}}
    for model in MODELS:
        run = main_run(folder, model)
        if decided := pilot(folder / "pilot", model):
            size = decided["size"] or {}
            if size.get("not_run") and (run or size.get("main_run")):
                decided["decision"] += f"; {REOPENED}"
            out["pilot"][model] = decided
        if run:
            out["main"][model] = run
    diffs = [run["p11"].pop("per_problem") for run in out["main"].values()]
    out["p11_pooled"] = pooled_difference(diffs)
    return out


def steps_text(steps: list[dict]) -> str:
    """'k=3: 22 of 24; k=4: 19 of 24; review: 5 cut; k=4 at 1600: ...' for the pilot table."""
    parts = []
    for e in steps:
        if e["phase"] == "review":
            parts.append(f"review: {e['cut']} cut")
            continue
        limit = f" at {e['limit']}" if e["limit"] and e["limit"] != 1200 else ""
        cut = f", {e['cut']} cut" if e["cut"] else ""
        parts.append(f"k={e['level']}{limit}: {e['right']} of {PILOT_N}{cut}")
    return "; ".join(parts)


def main_size_text(model: str, m: dict) -> str:
    """The memory guard's readings during a reopened main run, from sizes.json."""
    n = m["unload_after_requests"]
    every = "every request" if n == 1 else f"every {n} requests"
    stopped = f" The run was stopped: {m['stopped']}." if m.get("stopped") else ""
    return (
        f"{model}, main run (addendum 7): the loaded size, read exactly from the server every "
        f"second with the model unloaded after {every}, was at most "
        f"{m['first_bytes'] / 1e9:.2f} GB by the first reply (limit 11.0 GB) and at most "
        f"{m['largest_bytes'] / 1e9:.2f} GB throughout (limit 12.0 GB).{stopped}"
    )


def prediction_rows(m: str, r: dict) -> list[str]:
    """One model's predictions table: what the small model showed, what was observed."""
    p9, uncut, p10, p11 = r["p9"], r["p9"]["without_cut_reviews"], r["p10"], r["p11"]
    return [
        "",
        f"**{m}** ({r['problem_set']}: {r['complete']} of {r['problems']} problems complete; "
        f"cut off: {r['cut_off']['fresh']} fresh attempts, {r['cut_off']['review_after_wrong']} "
        f"reviews after a wrong first answer, {r['cut_off']['review_after_right']} after a "
        "right one).",
        "",
        "| Prediction | Small model | Observed | Verdict |",
        "|---|---|---|---|",
        f"| P9 | {SMALL['p9']} | {p9['right'][0]} of {p9['right'][1]} against "
        f"{p9['expected']:.1f} ({p_is(p9['p'])}) | {p9['verdict']} |",
        f"| P9 without cut-off reviews (sensitivity) | {SMALL['p9_uncut']} | {uncut['right'][0]} "
        f"of {uncut['right'][1]} against {uncut['expected']:.1f} ({p_is(uncut['p'])}) | "
        f"{uncut['verdict']} |",
        f"| P10 | {SMALL['p10']} | {p10['same'][0]} of {p10['same'][1]} = "
        f"{fmt(p10['share'])} | {p10['verdict']} |",
        f"| P11, this model (decided pooled) | {SMALL['p11']} | {fmt(p11['difference'], 3)}; "
        f"{p11['calls'][0]:.2f} against {p11['calls'][1]} calls; {p11['tokens'][0]:.0f} against "
        f"{p11['tokens'][1]:.0f} tokens | |",
    ]


def section(summary: dict) -> str:
    """The report section on the larger models; empty while there is no pilot."""
    if not (s := summary.get("larger")):
        return ""
    reopened = any(REOPENED in p["decision"] for p in s["pilot"].values())
    lines = [
        "",
        f"## Larger models (PREDICTIONS.md, {'addenda 5 and 7' if reopened else 'addendum 5'})",
        "",
        f"Pilot: {PILOT_N} problems per level (k results per problem), one fresh attempt each. "
        f"A model's level is the first with at most 20 of {PILOT_N} right; with none, it is at "
        "the ceiling and has no main run.",
        "",
        "| Model | Pilot (right of 24 by level; cut-off replies) | Decision |",
        "|---|---|---|",
    ]
    for m, p in s["pilot"].items():
        n = p["replies"]
        sent = (
            steps_text(p["steps"]) or f"no level complete; {n} {'reply' if n == 1 else 'replies'}"
        )
        lines.append(f"| {m} | {sent} | {p['decision']} |")
    if any(p.get("size") for p in s["pilot"].values()):
        lines += [
            "",
            "Loaded sizes of the local models are the memory guard's readings of `ollama ps` every "
            "2 s (GB of 10^9 bytes). From 10 GB up it shows whole GB, so a reading of 10.0 covers "
            "9.95 to 10.99 GB.",
        ]
    for m, p in s["pilot"].items():
        if main := (p.get("size") or {}).get("main_run"):
            lines += ["", main_size_text(m, main)]
    for m, r in s["main"].items():
        lines += prediction_rows(m, r)
    pooled = s["p11_pooled"]
    if pooled["problems"]:
        lines += [
            "",
            f"**P11, pooled over {len(s['main'])} main runs ({pooled['problems']} problems): "
            f"{pooled['verdict']}.** Asking again minus answer plus review, "
            f"{fmt(pooled['difference'], 3)}.",
        ]
    return "\n".join(lines) + "\n"
