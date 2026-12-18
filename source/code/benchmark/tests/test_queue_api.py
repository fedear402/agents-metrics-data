"""Tests of the central queue API (code/benchmark/central/api.py).

The database tests start a throwaway PostgreSQL cluster in a temporary folder
and stop it at the end. The project environment does not hold the API
packages, so run the file with them:

    uv run --frozen --with fastapi==0.139.0 --with 'psycopg[binary]==3.3.4' \
        --with httpx pytest -q code/benchmark/tests/test_queue_api.py

The tests skip when fastapi, psycopg or httpx is missing, and the database
tests also skip when initdb and pg_ctl are not on PATH.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
psycopg = pytest.importorskip("psycopg")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

CENTRAL = Path(__file__).resolve().parents[1] / "central"
ADMIN_KEY = "admin-key"
WORKER_KEYS = {"w1": "key-1", "w2": "key-2"}
SLOT = ("t1", "python", "zero_shot", "self_repair")


def load_api():
    spec = importlib.util.spec_from_file_location("queue_central_api", CENTRAL / "api.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look up their module
    spec.loader.exec_module(module)
    return module


api = load_api()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def pg(tmp_path_factory):
    initdb, pg_ctl = shutil.which("initdb"), shutil.which("pg_ctl")
    if not initdb or not pg_ctl:
        pytest.skip("PostgreSQL binaries (initdb, pg_ctl) not found")
    base = tmp_path_factory.mktemp("queue_pg")
    data = base / "data"
    subprocess.run(
        [initdb, "-D", str(data), "-U", "test", "--auth=trust", "-E", "UTF8"],
        check=True, capture_output=True,
    )
    port = free_port()
    options = f"-p {port} -c listen_addresses=127.0.0.1 -c unix_socket_directories=''"
    start = [pg_ctl, "-D", str(data), "-w", "-l", str(base / "pg.log"), "-o", options]
    subprocess.run(start + ["start"], check=True, capture_output=True)
    try:
        with psycopg.connect(f"postgresql://test@127.0.0.1:{port}/postgres", autocommit=True) as conn:
            conn.execute("CREATE DATABASE am")
        dsn = f"postgresql://test@127.0.0.1:{port}/am"
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute((CENTRAL / "schema.sql").read_text())
        yield {"dsn": dsn, "restart": start + ["restart", "-m", "fast"]}
    finally:
        subprocess.run([pg_ctl, "-D", str(data), "-m", "immediate", "stop"], capture_output=True)


def sql(dsn: str, query: str, args=None):
    with psycopg.connect(dsn, autocommit=True) as conn:
        cur = conn.execute(query, args)
        return cur.fetchall() if cur.description else None


@pytest.fixture
def client(pg, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", pg["dsn"])
    monkeypatch.setenv("ADMIN_KEY_SHA256", hashlib.sha256(ADMIN_KEY.encode()).hexdigest())
    monkeypatch.setattr(api, "_pool", None)
    # The queue is closed unless this variable is "1" (Review follow-up, agents-metrics 402). Most tests use an open queue.
    monkeypatch.setenv("AGENTS_METRICS_QUEUE_OPEN", "1")
    sql(pg["dsn"], "TRUNCATE scores, runs, queue, workers RESTART IDENTITY CASCADE")
    parity = json.dumps({"python": True, "r": True, "stata": True})
    for worker_id, key in WORKER_KEYS.items():
        sql(pg["dsn"],
            "INSERT INTO workers (worker_id, key_sha256, parity_verified) VALUES (%s, %s, %s)",
            (worker_id, hashlib.sha256(key.encode()).hexdigest(), parity))
    for rep in (1, 2):
        sql(pg["dsn"],
            "INSERT INTO queue (task_id, platform, prompt_mode, exec_mode, rep)"
            " VALUES (%s, %s, %s, %s, %s)", (*SLOT, rep))
    return TestClient(api.app)


def auth(worker: str) -> dict[str, str]:
    key = ADMIN_KEY if worker == "admin" else WORKER_KEYS[worker]
    return {"Authorization": f"Bearer {key}"}


def record(uuid: str, rep: int, ok: bool = True) -> dict:
    task, platform, prompt, mode = SLOT
    base = f"{task}__{platform}__{prompt}__{mode}"
    return {"record": {
        "uuid": uuid, "cell_id": f"{base}__rep{rep:02d}", "cell_id_base": base,
        "task_id": task, "platform": platform, "exec_mode": mode, "prompt_mode": prompt,
        "rep": rep, "model": "claude-sonnet-4-6",
        "claude": {"ok": ok, "raw_meta": {"modelUsage": {"claude-sonnet-4-6": {}}}},
    }}


def push(client, worker: str, item: dict) -> str:
    resp = client.post("/v1/records", json={"items": [item]}, headers=auth(worker))
    assert resp.status_code == 200, resp.text
    return resp.json()["results"][0]["status"]


def score(client, worker: str, run_uuid: str, body: dict | None = None):
    row = {"run_uuid": run_uuid, "score": body or {"x": 1}, "task_success": True}
    return client.post("/v1/scores", json={"rows": [row]}, headers=auth(worker))


def test_score_of_a_duplicate_run_does_not_mark_the_slot_of_another_run(client, pg):
    """agents-metrics-code-3: the slot moves to scored only for its own run."""
    assert push(client, "w1", record("A", 1)) == "inserted"
    assert push(client, "w2", record("B", 1)) == "flagged"  # duplicate of the slot
    assert score(client, "w2", "B").json()["results"][0]["status"] == "upserted"
    assert sql(pg["dsn"], "SELECT state, run_uuid FROM queue WHERE rep = 1") == [("saved", "A")]
    assert score(client, "w1", "A").json()["results"][0]["status"] == "upserted"
    assert sql(pg["dsn"], "SELECT state, run_uuid FROM queue WHERE rep = 1") == [("scored", "A")]


def test_push_scores_reports_a_score_the_server_rejects(client, pg, tmp_path, monkeypatch):
    """agents-metrics-code-4: a score for a run the server does not hold fails the push."""
    sys.path.insert(0, str(CENTRAL.parent))
    import push_scores
    import queue_client

    def via_testclient(self, method, path, payload=None, retry=False):
        resp = client.request(method, path, json=payload, headers=auth("w1"))
        if resp.status_code >= 400:
            raise queue_client.QueueError(f"{method} {path} failed", status=resp.status_code)
        return resp.json()

    monkeypatch.setattr(queue_client.QueueClient, "request", via_testclient)
    monkeypatch.setattr(queue_client.QueueClient, "__init__", lambda self: None)
    runs = tmp_path / "runs"
    (runs / "cellZ").mkdir(parents=True)
    (runs / "cellZ" / "run_record.json").write_text(json.dumps({"uuid": "NOT-INGESTED"}))
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"scoring_version": "v", "scores": [
        {"run_dir": "cellZ", "task_success": True}]}))
    assert push_scores.main(["--report", str(report), "--runs-dir", str(runs)]) == 1
    assert sql(pg["dsn"], "SELECT count(*) FROM scores") == [(0,)]


def test_healthz_reports_every_queue_state(client, pg):
    """agents-metrics-code-13: /healthz showed saved 0 while every slot was scored."""
    assert push(client, "w1", record("A", 1)) == "inserted"
    assert score(client, "w1", "A").json()["results"][0]["status"] == "upserted"
    assert push(client, "w1", record("C", 2, ok=False)) == "inserted"
    body = client.get("/healthz").json()
    assert body["ok"] is True and body["db"] is True
    assert (body["scored"], body["no_response"], body["saved"], body["pending"]) == (1, 1, 0, 0)
    assert body["failed"] == 0 and body["leased"] == 0


def test_healthz_is_not_ok_when_the_database_query_fails(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"postgresql://test@127.0.0.1:{free_port()}/none")
    monkeypatch.setattr(api, "_pool", None)
    body = TestClient(api.app).get("/healthz").json()
    assert body["db"] is False
    assert body["ok"] is False


def test_requests_after_a_database_restart_succeed(client, pg):
    """agents-metrics-code-10: an idle pooled connection broke after a restart (first call 503)."""
    for _ in range(3):
        assert client.get("/v1/status", headers=auth("admin")).status_code == 200
    subprocess.run(pg["restart"], check=True, capture_output=True)
    codes = [client.get("/v1/status", headers=auth("admin")).status_code for _ in range(3)]
    assert codes == [200, 200, 200]


def test_a_worker_cannot_overwrite_the_score_of_another_workers_run(client, pg):
    """agents-metrics-code-12: only the producing worker or the admin key scores a run."""
    assert push(client, "w1", record("A", 1)) == "inserted"
    assert score(client, "w1", "A", {"own": True}).json()["results"][0]["status"] == "upserted"
    forged = score(client, "w2", "A", {"forged": True}).json()["results"][0]
    assert forged["status"] == "error"
    assert sql(pg["dsn"], "SELECT score FROM scores WHERE run_uuid = 'A'") == [({"own": True},)]
    assert score(client, "admin", "A", {"admin": True}).json()["results"][0]["status"] == "upserted"
    assert sql(pg["dsn"], "SELECT score FROM scores WHERE run_uuid = 'A'") == [({"admin": True},)]


CELL = {"task_id": "t1", "platform": "python", "prompt_mode": "zero_shot", "exec_mode": "self_repair"}


@pytest.mark.parametrize("field, value", [
    ("task_id", "\x00"), ("task_id", "T1;drop"), ("platform", "ñ"),
    ("prompt_mode", "xxx"), ("exec_mode", "none"),
])
def test_cell_reps_rejects_values_outside_the_grid(client, field, value):
    """agents-metrics-live-3: a NUL byte gave HTTP 500 and an unknown value 200 with no reps."""
    resp = client.get("/v1/cell_reps", params={**CELL, field: value})
    assert resp.status_code == 422


def test_cell_reps_answers_a_valid_cell(client):
    resp = client.get("/v1/cell_reps", params=CELL)
    assert resp.status_code == 200
    assert [r["rep"] for r in resp.json()["reps"]] == [1, 2]


def test_central_readme_lists_every_endpoint_and_the_public_ones():
    """agents-metrics-code-11: the README listed 8 of 12 endpoints and called only /healthz public."""
    from fastapi.routing import APIRoute

    readme = (CENTRAL / "README.md").read_text()
    table_line = next(line for line in readme.splitlines() if line.startswith("| `api.py` |"))
    routes = [route for route in api.app.routes if isinstance(route, APIRoute)]
    assert len(routes) == 12
    for route in routes:
        assert f"`{route.path}`" in table_line, route.path

    def needs_key(route) -> bool:
        return any(dep.call is api.require_auth for dep in route.dependant.dependencies)

    public = sorted(route.path for route in routes if not needs_key(route))
    assert public == ["/healthz", "/v1/cell_reps"]
    start = readme.index("- Every endpoint except")
    rule = readme[start:readme.index("requires", start)]
    assert all(f"`{path}`" in rule for path in public)


def test_duplicate_view_counts_one_slot_across_model_aliases(client, pg):
    """agents-metrics-live-4: runs stored as 'sonnet' and 'claude-sonnet-4-6' fill one slot."""
    legacy = record("A", 1)
    legacy["record"]["model"] = "sonnet"
    assert push(client, "w1", legacy) == "inserted"
    assert push(client, "w2", record("B", 1)) == "flagged"
    rows = sql(pg["dsn"], "SELECT cell_id_base, rep, model_alias, n_uuids FROM qa_natural_key_dupes")
    assert rows == [("t1__python__zero_shot__self_repair", 1, "claude-sonnet-4-6,sonnet", 2)]


def test_a_closed_queue_refuses_work_and_says_so(client, pg, monkeypatch):
    """Review follow-up (agents-metrics 402): the retired queue hands out no slot and stores no record or score."""
    monkeypatch.delenv("AGENTS_METRICS_QUEUE_OPEN")
    for path, body in (
        ("/v1/claim", {"max_cells": 1}),
        ("/v1/records", {"items": [record("A", 1)]}),
        ("/v1/scores", {"rows": [{"run_uuid": "A", "score": {"x": 1}}]}),
        ("/v1/preflight", {}),
        ("/v1/heartbeat", {"queue_id": 1}),
        ("/v1/release", {"queue_id": 1}),
    ):
        resp = client.post(path, json=body, headers=auth("w1"))
        assert resp.status_code == 410, (path, resp.status_code, resp.text)
        assert "retired" in resp.json()["detail"]
    assert client.get("/v1/worker_bundle", headers=auth("w1")).status_code == 410
    assert client.post("/v1/admin/requeue_failed", headers=auth("admin")).status_code == 410
    assert sql(pg["dsn"], "SELECT state, count(*) FROM queue GROUP BY state") == [("pending", 2)]
    assert sql(pg["dsn"], "SELECT count(*) FROM runs") == [(0,)]
    health = client.get("/healthz").json()
    assert health["closed"] is True and health["ok"] is True
    assert client.get("/v1/status", headers=auth("admin")).status_code == 200


def test_an_open_queue_says_it_is_open(client):
    assert client.get("/healthz").json()["closed"] is False


def test_parked_slots_are_counted_and_not_needed(client, pg):
    """Review follow-up (agents-metrics 402): parked slots show in /healthz and leave the target of /v1/status."""
    sql(pg["dsn"], "UPDATE queue SET state = 'parked' WHERE rep = 2")
    health = client.get("/healthz").json()
    assert health["parked"] == 1 and health["pending"] == 1
    status = client.get("/v1/status", headers=auth("admin")).json()
    cell = status["by_exec_prompt"]["self_repair|zero_shot"]
    assert cell == {"have": 0, "target": 1, "needed": 1}
    assert status["states"]["parked"] == 1
