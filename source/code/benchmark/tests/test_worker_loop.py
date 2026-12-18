"""Tests of the queue worker (worker_loop.py) and its bundle script (no network)."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pytest

BENCHMARK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK))

import worker_loop as wl  # noqa: E402


def pacing_args(**overrides) -> argparse.Namespace:
    values = dict(
        usage_probe="auto", usage_command=None, usage_probe_interval_seconds=300.0,
        pacing_target_runs_per_5h=None, pacing_reserve_fraction=None,
        pacing_min_delay_seconds=None, pacing_session_soft_limit_percent=None,
        pacing_session_hard_limit_percent=None, pacing_session_reserve_percent=None,
        pacing_weekly_all_hard_limit_percent=None,
        pacing_weekly_sonnet_hard_limit_percent=None,
        pacing_weekly_fill_target_percent=None, no_session_fill=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_bundle_script_copies_only_files_that_exist():
    """agents-metrics-code-8: the build stopped at the removed usage_probe_oauth.py."""
    script = (BENCHMARK / "central" / "build_worker_bundle.sh").read_text()
    loop = re.search(r"for f in (.*?); do", script, re.S).group(1)
    names = loop.replace("\\", " ").split()
    assert "worker_loop.py" in names
    missing = [name for name in names if not (BENCHMARK / name).exists()]
    assert missing == []


def test_default_usage_probe_uses_an_existing_probe(tmp_path, monkeypatch):
    """The default probe must not run the removed usage_probe_oauth.py."""
    monkeypatch.setattr(wl.harness, "pty", object())
    pacing = wl.build_pacing(tmp_path, pacing_args())
    probe = pacing.usage_probe
    assert probe is not None and probe.enabled
    assert probe.mode == "claude-tui"
    assert "usage_probe_oauth" not in (probe.command or "")


def test_default_usage_probe_without_a_pty_stops_with_a_message(tmp_path, monkeypatch):
    monkeypatch.setattr(wl.harness, "pty", None)
    with pytest.raises(SystemExit, match="usage probe"):
        wl.build_pacing(tmp_path, pacing_args())


def test_command_probe_needs_a_command(tmp_path):
    with pytest.raises(SystemExit, match="--usage-command"):
        wl.build_pacing(tmp_path, pacing_args(usage_probe="command"))
    pacing = wl.build_pacing(
        tmp_path, pacing_args(usage_probe="command", usage_command="echo {}")
    )
    assert pacing.usage_probe.command == "echo {}"


class StopLoop(Exception):
    pass


class FakeClient:
    def __init__(self, cells, push_error=False):
        self.cells = list(cells)
        self.push_error = push_error
        self.released = []

    def claim(self, max_cells=1, usage=None):
        return {"cells": [self.cells.pop(0)] if self.cells else []}

    def push_records(self, items):
        if self.push_error:
            raise wl.QueueError("POST /v1/records failed", status=503)
        return {}

    def release(self, queue_id, reason):
        self.released.append((queue_id, reason))
        return {}


class FakePacing:
    usage_probe = None

    def before_run(self, label):
        pass

    def record(self, record):
        pass


def run_main(monkeypatch, tmp_path, client, *extra):
    monkeypatch.setattr(wl, "QueueClient", lambda: client)
    monkeypatch.setattr(wl, "build_pacing", lambda runs_dir, args: FakePacing())
    monkeypatch.setattr(wl.harness, "MODEL", wl.harness.MODEL)
    monkeypatch.setattr(wl.harness, "RUNS_DIR", wl.harness.RUNS_DIR)
    monkeypatch.setattr(wl.harness, "run_cell", lambda *a, **k: {"cell_id": "c__rep01", "uuid": "u1"})
    monkeypatch.setattr(wl.harness, "write_run_record", lambda record: None)
    monkeypatch.setattr(wl.harness, "is_provider_limit_record", lambda record: False)
    monkeypatch.setattr(wl, "build_item", lambda run_dir, record: {"record": record})
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        raise StopLoop

    monkeypatch.setattr(wl.time, "sleep", fake_sleep)
    argv = ["--runs-dir", str(tmp_path / "runs"), "--skip-preflight", "--usage-probe", "off", *extra]
    try:
        rc = wl.main(argv)
    except StopLoop:
        rc = None
    return rc, sleeps


def cell(task_id=None, platform="python"):
    return {"queue_id": 7, "task_id": task_id or wl.TASKS[0].task_id, "platform": platform,
            "prompt_mode": "zero_shot", "exec_mode": "no_feedback", "rep": 1}


def test_once_returns_1_after_a_failed_push(monkeypatch, tmp_path):
    """agents-metrics-code-9: --once reported success although the record did not reach the server."""
    client = FakeClient([cell()], push_error=True)
    rc, _ = run_main(monkeypatch, tmp_path, client, "--once")
    assert rc == 1
    assert client.released == [(7, "push failed after local write")]


def test_once_returns_0_after_a_pushed_record(monkeypatch, tmp_path):
    rc, _ = run_main(monkeypatch, tmp_path, FakeClient([cell()]), "--once")
    assert rc == 0


def test_invalid_cell_release_does_not_sleep_as_a_provider_limit(monkeypatch, tmp_path, capsys):
    """A release for an unknown task is not a provider limit: no one-hour sleep."""
    client = FakeClient([cell(task_id="no_such_task")])
    rc, sleeps = run_main(monkeypatch, tmp_path, client)
    assert rc is None
    assert sleeps == [wl.EMPTY_QUEUE_SLEEP_SECONDS]
    assert client.released == [(7, "unknown task no_such_task")]
    assert "provider limit" not in capsys.readouterr().out
