"""The collection report prints one screen from saved files, with no network and no write."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK))

import collection_report  # noqa: E402

NOW = datetime(2026, 10, 19, 22, 0, tzinfo=timezone.utc).timestamp()


def iso(seconds_before_now: float) -> str:
    return datetime.fromtimestamp(NOW - seconds_before_now, timezone.utc).isoformat()


def plan(tmp_path: Path, route: str, model: dict, jobs: list[tuple[str, int]]) -> Path:
    label = "luna" if "codex_model" in model else "sonnet"
    jobs = [dict(block="b", task="ols", model=label, platform="python", prompt="zero_shot",
                 condition=condition, output_format="json", rep=rep, global_rep=rep)
            for condition, rep in jobs]
    manifest = tmp_path / "plan" / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps(dict(protocol_sha256="abc", jobs=jobs,
                                        protocol=dict(policy=dict(provider_route=route, **model)))))
    return manifest


def finish(manifest: Path, index: int, success: bool, minutes_ago: float, call: dict) -> None:
    job = json.loads(manifest.read_text())["jobs"][index]
    folder = manifest.parent / "runs/abc" / collection_report.central.job_id(job) / "attempt_0001"
    folder.mkdir(parents=True)
    (folder / "run_record.json").write_text(json.dumps(dict(
        job=job, protocol_sha256="abc", status="completed", completed_at=iso(60 * minutes_ago),
        outcome=dict(primary_success=success), calls=[call])))


def test_report_of_a_running_plan_has_five_lines_and_writes_nothing(tmp_path):
    manifest = plan(tmp_path, "ChatGPT login of the computer", dict(codex_model=dict(model="gpt-6-luna")),
                    [("chatbot", 0), ("self_repair", 0), ("agent", 0), ("agent", 1)])
    usage = dict(input_tokens=2_000_000, cached_input_tokens=1_000_000, output_tokens=100_000)
    finish(manifest, 0, False, 10, dict(usage=usage))
    finish(manifest, 1, True, 5, dict(usage=usage))
    waiting = manifest.parent / "runs/abc" / collection_report.central.job_id(
        json.loads(manifest.read_text())["jobs"][2]) / "attempt_0001"
    waiting.mkdir(parents=True)
    (waiting / "state.json").write_text(json.dumps(dict(status="quota_wait")))
    state = tmp_path / "usage_state.json"
    state.write_text(json.dumps(dict(observations=dict(codex=dict(
        observed_at=NOW - 2 * 3600, windows=dict(seven_day=dict(used=0.85, resets_at=NOW + 86400)))))))
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    report = collection_report.build_report([manifest], usage_state=state, now=NOW, summaries=tmp_path)
    text = collection_report.render(report)
    lines = text.splitlines()

    assert len(lines) == 5
    assert lines[0].startswith("running: 2 of 4 runs")
    assert [line.split(":")[0] for line in lines[1:]] == ["Status", "Cost", "Limits", "Statistics"]
    assert "1 waiting for a usage reset" in lines[1] and "1 not started" in lines[1]
    assert "ChatGPT plan" in lines[2] and "US$" in lines[2]
    assert "85 percent" in lines[3] and "Stale" in lines[3]
    assert "chatbot 0.0" in lines[4] and "self-repair 100.0" in lines[4]
    assert "Buenos Aires (" in text and "UTC)" in text
    assert str(tmp_path) not in text
    assert report["done"] == 2 and report["planned"] == 4
    assert report["statistics"]["by_condition"]["self_repair"] == 100.0
    after = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert after == before


def test_report_of_a_finished_api_plan_names_the_spent_money_and_the_console(tmp_path, capsys):
    manifest = plan(tmp_path, "Anthropic API key, given only to the claude process",
                    dict(claude_model=dict(model="claude-sonnet-5-5")), [("chatbot", 0), ("agent", 0)])
    finish(manifest, 0, True, 90, dict(total_cost_usd=0.10))
    finish(manifest, 1, True, 80, dict(total_cost_usd=0.30))

    collection_report.main(["--manifest", str(manifest), "--usage-state", str(tmp_path / "none.json")])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("finished: 2 of 2 runs")
    assert "US$ 0.40 spent on the API key" in lines[2] and "balance: provider console" in lines[2]

    collection_report.main(["--manifest", str(manifest), "--json", "--budget", "10"])
    data = json.loads(capsys.readouterr().out)
    assert data["state"] == "finished" and data["cost"]["budget_left_usd"] == 9.6


def test_a_paper_summary_of_the_same_runs_gives_the_statistics(tmp_path):
    manifest = plan(tmp_path, "Anthropic API key", dict(claude_model=dict(model="claude-sonnet-5-5")),
                    [("chatbot", 0)])
    finish(manifest, 0, False, 90, dict(total_cost_usd=0.10))
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/sonnet55_paper_summary.json").write_text(json.dumps(dict(
        model_id="claude-sonnet-5-5", completed=1, success=1.0, success_by_condition=dict(chatbot=1.0))))

    text = collection_report.render(collection_report.build_report([manifest], now=NOW, summaries=tmp_path))
    assert "success 100.0 percent; chatbot 100.0 percent (paper scoring, sonnet55_paper_summary.json)" in text
