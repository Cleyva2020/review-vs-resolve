"""The report regenerates every table, verdict and figure from results/ alone."""

import json

import numpy as np

from review_vs_resolve import analysis, prompts, report
from review_vs_resolve.client import Cache, Settings, run_requests
from review_vs_resolve.items import generate
from review_vs_resolve.run import fresh_jobs, run_chains, seeded_jobs, transcript_path
from review_vs_resolve.simulate import plant, simulated_completion
from review_vs_resolve.summary import replicated_test, stratified_test


def test_report_runs_offline_on_simulated_results(tmp_path):
    items = generate(seed=9, n=40)
    (tmp_path / "items.json").write_text(json.dumps([i.to_json() for i in items]))
    settings = Settings("sim")
    complete = simulated_completion(items, plant(items, seed=1))
    cache = Cache(transcript_path(tmp_path, settings.model))
    run_requests(fresh_jobs(items, settings, 6), complete, cache)
    run_requests(seeded_jobs(items, settings, ["review", "gated", "pushback"], 2), complete, cache)
    run_requests(seeded_jobs(items, settings, list(prompts.PROBES), 2), complete, cache)
    run_chains(items, settings, ["review"], 3, 3, complete, cache, workers=4)

    report.main(["--results", str(tmp_path), "--figures", str(tmp_path / "figures")])

    summary = json.loads((tmp_path / "summary.json").read_text())
    sim = summary["models"]["sim"]
    assert set(sim["ops"]) == {"review", "gated", "pushback"}
    assert sim["chains"]["review"]["observed"][0] == sim["chains"]["review"]["A"][0]
    tables = (tmp_path / "report.md").read_text()
    assert "| sim | " in tables and "P1 keep - p" in tables and "P3b" in tables
    assert (tmp_path / "figures" / "main.png").stat().st_size > 10_000
    assert (tmp_path / "figures" / "rounds.png").stat().st_size > 10_000

    # The same-problem comparison reads p only from fresh attempts that did not start a chain.
    fresh = [
        t
        for t in analysis.load_trials(tmp_path, {i.item_id: i for i in items})
        if t.phase == "fresh"
    ]
    starts = [t for t in fresh if t.sample < 3 and t.outcome != "right"]
    later = {
        i: np.mean([t.outcome == "right" for t in fresh if t.item == i and t.sample >= 3])
        for i in {t.item for t in starts}
    }
    own = sim["chains"]["review"]
    w = own["same_problems"]
    assert w["n"] == len(later) > 0
    # Counted once per wrong first answer, like own fix.
    assert abs(w["later_right_after_wrong"][0] - np.mean([later[t.item] for t in starts])) < 1e-3
    assert sum(own["own_wrong_round1"].values()) == own["own_starts"][1]
    # The rates-based gain is the README formula applied to p, own keep and own fix.
    p, keep, fix = sim["p"][0], own["own_keep"][0], own["own_fix"][0]
    assert abs(own["own_net_rates"][0] - (p * keep + (1 - p) * fix - p)) < 1e-3


def test_spread_test_needs_two_samples_per_item():
    single = [np.array([1.0]), np.array([0.0]), np.array([1.0])]
    assert replicated_test(single) is None
    paired = [np.array([1.0, 1.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0])]
    assert 0 < replicated_test(paired) <= 1


def test_fix_spread_test_skips_items_missing_a_wrong_state():
    one, zero, none = np.array([1.0]), np.array([0.0]), np.array([])
    slip, joint, fisherian = [one, zero, one], [one, zero, none], [zero, zero, one]
    assert 0 < stratified_test([slip, joint, fisherian]) <= 1  # third item left out
    assert stratified_test([[one, none], [one, zero], [one, zero]]) is None
