"""Without --send, `run` checks the run plan against the transcripts and sends nothing."""

import json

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
