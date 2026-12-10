"""`run` checks the plan without sending anything; a new item set drops repeated problems."""

import json
from dataclasses import replace
from fractions import Fraction

from review_vs_resolve import run
from review_vs_resolve.client import Cache, Settings, run_requests
from review_vs_resolve.items import generate


def test_run_without_send_contacts_no_server(tmp_path, capsys):
    items = generate(seed=3, n=2)
    (tmp_path / "items.json").write_text(json.dumps([i.to_json() for i in items]))
    cache = Cache(run.transcript_path(tmp_path, "m"))
    jobs = run.fresh_jobs(items, Settings("m"), 2)
    run_requests(jobs[:3], lambda body: {"content": "x", "finish_reason": "stop"}, cache)

    args = ["run", "--model", "m", "--phases", "fresh", "--kf", "2"]
    args += ["--items", str(tmp_path / "items.json"), "--results", str(tmp_path)]
    run.main([*args, "--base-url", "http://127.0.0.1:9/v1"])  # nothing listens on port 9

    assert "m: 1 missing from the transcripts; nothing was sent" in capsys.readouterr().out
    assert len(Cache(run.transcript_path(tmp_path, "m")).records) == 3
    assert not (tmp_path / "models.json").exists()


def test_dry_run_counts_the_rounds_of_chains_whose_first_answer_is_missing(tmp_path, capsys):
    items = generate(seed=3, n=2)
    (tmp_path / "items.json").write_text(json.dumps([i.to_json() for i in items]))
    args = ["run", "--model", "m", "--phases", "fresh", "chains", "--kf", "3"]
    args += ["--chain-ops", "review", "--chains", "2", "--rounds", "2"]
    run.main([*args, "--items", str(tmp_path / "items.json"), "--results", str(tmp_path)])

    # 2 problems x 3 fresh attempts, and 2 problems x 2 chains x 2 rounds
    assert "m: 14 missing from the transcripts; nothing was sent" in capsys.readouterr().out


def test_drop_repeats_keeps_order_and_drops_only_exact_repeats():
    items = generate(seed=5, n=6)
    again = replace(items[1], item_id="earlier-1")
    near = replace(items[2], item_id="earlier-2", hit=items[2].hit + Fraction(1, 100))
    repeat = replace(items[4], item_id="new-6")
    kept = run.drop_repeats([*items, repeat], [again, near])

    assert [i.item_id for i in kept] == [items[k].item_id for k in (0, 2, 3, 4, 5)]
