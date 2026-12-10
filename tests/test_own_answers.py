"""A batch of own answers: P9 to P11 per model, pooled P11, and the larger-model section."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from review_vs_resolve import analysis, larger
from review_vs_resolve.client import Cache, Settings, run_requests
from review_vs_resolve.own_answers import (
    L,
    analyse_batch,
    ask_again,
    p10_verdict,
    pooled_difference,
)
from review_vs_resolve.run import fresh_jobs, load_items

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def second_batch() -> dict:
    items = {i.item_id: i for i in load_items(REPO / "results/batch2/items.json")}
    return analyse_batch(analysis.load_trials(REPO / "results/batch2", items), items, "qwen3.5:4b")


def test_the_second_batch_gives_the_small_models_registered_figures(second_batch):
    p9, p10, p11 = second_batch["p9"], second_batch["p10"], second_batch["p11"]
    assert (p9["right"], p9["expected"], p9["verdict"]) == ([12, 35], 22.0, "confirmed")
    uncut = p9["without_cut_reviews"]
    assert uncut["right"] == [12, 32] and round(uncut["expected"], 1) == 20.5
    assert p10["same"] == [20, 35] and round(p10["share"][1], 4) == L
    assert p11["difference"] == [0.0445, 0.0038, 0.0859] and p11["calls"] == [2.28, 2]
    assert round(p11["ask_again"][0], 3) == 0.913 and round(p11["review"][0], 3) == 0.868
    assert second_batch["cut_off"] == {"fresh": 0, "review_after_wrong": 3, "review_after_right": 4}


def test_p10_is_decided_against_the_lower_end_of_the_small_models_interval():
    assert p10_verdict([L, 0.2, 0.6]) == "confirmed"
    assert p10_verdict([0.3, 0.1, L - 0.001]) == "refuted"
    assert p10_verdict([0.3, 0.1, 0.5]) == "inconclusive"
    assert p10_verdict([np.nan, np.nan, np.nan]) == "not tested"


def trial(value: float | None, right: bool, tokens: int = 100) -> analysis.Trial:
    outcome = "right" if right else "wrong" if value is not None else "unparseable"
    return analysis.Trial("m", "fresh", "i", "", "", 0, 0, value, outcome, outcome, False, tokens)


def test_asking_again_uses_disagreement():
    assert ask_again({s: trial(50.0, True) for s in range(6)}) == (1.0, 2.0, 200.0)
    no_two_agree = {s: trial(10.0 * s, False) for s in range(6)}
    assert ask_again(no_two_agree) == (0.0, 3.0, 300.0)
    one_wrong = {s: trial(50.0, True) for s in range(5)} | {5: trial(20.0, False)}
    accuracy, calls, _ = ask_again(one_wrong)
    assert accuracy == 1.0 and 2 < calls < 3  # a lone wrong answer is always outvoted


def test_pooled_p11_resamples_problems_within_each_model():
    assert pooled_difference([[0.1] * 80, [0.05] * 80])["verdict"] == "confirmed"
    assert pooled_difference([[0.1] * 80, [0.05] * 80])["difference"] == [0.075, 0.075, 0.075]
    assert pooled_difference([[-0.1, 0.05] * 40])["verdict"] == "refuted"
    assert pooled_difference([[0.3, -0.25] * 40])["verdict"] == "inconclusive"
    assert pooled_difference([])["verdict"] == "not tested"


def test_the_section_shows_each_pilot_and_each_main_runs_predictions(second_batch):
    run = {**second_batch, "problem_set": "items-k6.json"}
    run["p11"] = {k: v for k, v in run["p11"].items() if k != "per_problem"}
    steps = [
        {"level": 3, "limit": 1200, "phase": "fresh", "right": 22, "cut": 0},
        {"level": 4, "limit": 1200, "phase": "fresh", "right": 19, "cut": 1},
        {"level": 4, "limit": 1200, "phase": "review", "right": 19, "cut": 5},
        {"level": 4, "limit": 1600, "phase": "fresh", "right": 20, "cut": 0},
    ]
    summary = {
        "larger": {
            "pilot": {
                "m": {"steps": steps, "decision": "level 4, reply limit 1600", "replies": 120}
            },
            "main": {"m": run},
            "p11_pooled": {
                "difference": [0.04, 0.01, 0.07],
                "problems": 80,
                "verdict": "confirmed",
            },
        }
    }
    text = larger.section(summary)
    assert "k=3: 22 of 24; k=4: 19 of 24, 1 cut; review: 5 cut; k=4 at 1600: 20 of 24" in text
    assert "| P9 | 12 of 35 against 22.0 expected | 12 of 35 against 22.0 (p < 0.001) |" in text
    assert "| P10 | 20 of 35 = 0.57 [0.40, 0.74]; L = 0.3953 | 20 of 35 = 0.57 [0.40, 0.74]" in text
    assert "**P11, pooled over 1 main runs (80 problems): confirmed.**" in text


def test_the_guards_record_overrides_the_pilot_decision(tmp_path):
    shutil.copy(REPO / "results/larger/pilot/items-k3.json", tmp_path / "items-k3.json")
    sizes = {
        "gemma4:12b": {"first_gb": 7.7, "largest_gb": 13.0, "not_run": "too big"},
        "qwen3.5:9b": {"first_gb": 7.6, "largest_gb": 10.0, "not_run": None},
    }
    (tmp_path / "sizes.json").write_text(json.dumps({"models": sizes}))
    for model in sizes:
        larger.transcript_path(tmp_path, model).parent.mkdir(exist_ok=True)
        larger.transcript_path(tmp_path, model).touch()
    assert larger.pilot(tmp_path, "gemma4:12b")["decision"] == "not run: too big"
    assert larger.pilot(tmp_path, "qwen3.5:9b")["decision"] == (
        "pending; next: k=3 fresh; largest loaded size 10.0 GB"
    )


def test_a_level_the_size_check_rules_out_is_kept_beside_the_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(larger, "walk", lambda model, outcome: ([], None, "level 6, limit 1600"))
    sizes = {"q": {"first_gb": 7.6, "largest_gb": 10.0, "not_run": "peak 9.64 GB"}}
    (tmp_path / "sizes.json").write_text(json.dumps({"models": sizes}))
    larger.transcript_path(tmp_path, "q").parent.mkdir()
    larger.transcript_path(tmp_path, "q").touch()
    assert larger.pilot(tmp_path, "q")["decision"] == "level 6, limit 1600; not run: peak 9.64 GB"


def test_a_model_stopped_before_any_level_is_shown_as_not_run():
    size = {"first_gb": 7.7, "largest_gb": 13.0, "not_run": "its loaded size reached 13 GB"}
    pilot = {"steps": [], "decision": "not run: its loaded size reached 13 GB", "replies": 1}
    summary = {
        "larger": {
            "pilot": {"g": {**pilot, "size": size}},
            "main": {},
            "p11_pooled": {"problems": 0},
        }
    }
    text = larger.section(summary)
    assert "| g | no level complete; 1 reply | not run: its loaded size reached 13 GB |" in text
    assert "a reading of 10.0 covers 9.95 to 10.99 GB" in text


def test_a_main_run_without_a_complete_problem_shows_no_predictions(tmp_path):
    shutil.copy(REPO / "results/larger/items-k6.json", tmp_path / "items-k6.json")
    item = load_items(tmp_path / "items-k6.json")[0]
    settings = Settings("qwen3.5:9b", max_tokens=1600)

    def reply(body: dict) -> dict:
        return {"content": "<answer>50.0</answer>", "finish_reason": "stop", "usage": {}}

    cache = Cache(larger.transcript_path(tmp_path, "qwen3.5:9b"))
    run_requests(fresh_jobs([item], settings, 1), reply, cache)
    assert larger.main_run(tmp_path, "qwen3.5:9b") is None


def test_a_reopened_model_is_marked_beside_the_reason_it_was_not_run(tmp_path, monkeypatch):
    monkeypatch.setattr(larger, "walk", lambda model, outcome: ([], None, "level 6, limit 1600"))
    main = {"unload_after_requests": 1, "first_bytes": 8.9e9, "largest_bytes": 9.7e9}
    sizes = {"qwen3.5:9b": {"first_gb": 7.6, "largest_gb": 10.0, "not_run": "peak 9.64 GB"}}
    folder = tmp_path / "larger" / "pilot"
    folder.mkdir(parents=True)
    (folder / "sizes.json").write_text(json.dumps({"models": sizes}))
    larger.transcript_path(folder, "qwen3.5:9b").parent.mkdir()
    larger.transcript_path(folder, "qwen3.5:9b").touch()
    before = larger.larger(tmp_path)["pilot"]["qwen3.5:9b"]["decision"]
    assert before == "level 6, limit 1600; not run: peak 9.64 GB"
    sizes["qwen3.5:9b"]["main_run"] = main
    (folder / "sizes.json").write_text(json.dumps({"models": sizes}))
    s = larger.larger(tmp_path)
    assert s["pilot"]["qwen3.5:9b"]["decision"] == f"{before}; {larger.REOPENED}"
    text = larger.section({"larger": s})
    assert "## Larger models (PREDICTIONS.md, addenda 5 and 7)" in text
    assert "unloaded after every request, was at most 8.90 GB by the first reply" in text
    assert "at most 9.70 GB throughout (limit 12.0 GB)." in text
