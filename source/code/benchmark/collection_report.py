"""One-screen report of a prepared collection: status, cost, limits, statistics.

Run from the repository root. Give one manifest, or several (for example both halves of a model plan):

    uv run --no-sync python code/benchmark/collection_report.py --manifest data/runs/full_2026-10-17/sol/0_4/manifest.json
    uv run --no-sync python code/benchmark/collection_report.py --manifest M1 --manifest M2 [--budget 300] [--json]

The report reads only saved files: the manifest, the run records and states under ``runs/<protocol>/``,
the collector quota file ``runs/provider_quota.json``, and the usage watcher state
``data/collections/usage_watch/state.json``. It sends no request and writes no file. ``usage_watch.py status``
takes a new usage reading, and it appends to ``usage_watch.jsonl``.

Line 1 gives a state word, the count done of planned, and the time left. Four lines follow:

- Status: done, in progress, waiting for a usage reset, on hold, and not started.
- Cost: Claude runs sum the cost that Claude Code saved for each call. Codex runs are priced from the saved tokens
  at the list prices of ``workflows/full_design_2026_10_17/paper_rows.py``. An API key cannot read its own
  balance, so the line names the provider console unless ``--budget`` gives a budget.
- Limits: the newest usage reading with its age, and a recorded quota rejection. An API key has no usage window.
- Statistics: success by agency condition. A ``<model>_paper_summary.json`` of ``paper_rows.py`` with the same
  model and the same number of finished runs gives the paper scoring. Otherwise the line gives the collector check,
  which can differ from the paper scoring.

The collector files (``prospective_collect.py`` and its tests) are pinned by source hash in every prepared
manifest, so this report lives in its own module.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import prospective_collect as central  # noqa: E402

USAGE_STATE = ROOT / "data/collections/usage_watch/state.json"
SUMMARIES = ROOT / "data/collections"  # <model>_paper_summary.json files of paper_rows.py
BUENOS_AIRES = ZoneInfo("America/Argentina/Buenos_Aires")
# Chosen limits, not provider values.
ACTIVE_SECONDS = 30 * 60  # a result or a state change this recent means the collection runs
STALE_SECONDS = 60 * 60  # a usage reading older than this is stale
RATE_WINDOW_SECONDS = 2 * 60 * 60  # the time left uses the results of this window
CONDITIONS = (("chatbot", "chatbot"), ("self_repair", "self-repair"), ("agent", "agent"))
WAITING = {"in_progress": "in progress", "quota_wait": "waiting for a usage reset", "paused": "paused",
           "needs_review": "on hold"}


def epoch(value) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    return None


def when(seconds: float) -> str:
    utc = datetime.fromtimestamp(seconds, timezone.utc)
    local = utc.astimezone(BUENOS_AIRES)
    return f"{local:%-d %b %H:%M} Buenos Aires ({utc:%H:%M} UTC)"


def span(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 120:
        return f"{minutes} minutes"
    if minutes < 48 * 60:
        return f"{round(minutes / 60)} hours"
    return f"{round(minutes / 1440)} days"


def label(path: Path) -> str:
    """A plan name without the machine part of the path."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def codex_pricer(model_id: str | None):
    """The paper's Codex list-price function and the rates of one model, or None."""
    rows = load("collection_report_paper_rows", HERE / "workflows/full_design_2026_10_17/paper_rows.py")
    key = next((k for k, v in rows.SETTINGS.items() if v["model_id"] == model_id), None)
    if key not in rows.CODEX_RATES:
        return None
    pricing = load("collection_report_pricing", HERE / "production_paper_pricing.py")
    return lambda record: rows.price_sol(record, pricing, rows.CODEX_RATES[key])[0]


def run_cost(record: dict, provider: str, pricer) -> float | None:
    calls = [c for c in record.get("calls") or [] if not c.get("quota_rejected_before_response")]
    if provider == "codex":
        return pricer(record) if pricer else None
    costs = [c.get("total_cost_usd") for c in calls]
    if not costs or any(not isinstance(value, (int, float)) for value in costs):
        return None
    return float(sum(costs))


def paper_summary(model_id: str | None, done: int, folder: Path) -> tuple[dict, str] | None:
    """A paper_rows.py summary of the same model and the same number of finished runs, if one exists."""
    for path in sorted(Path(folder).glob("*/*_paper_summary.json")):
        summary = json.loads(path.read_text())
        if summary.get("model_id") == model_id and summary.get("completed") == done:
            return summary, path.name
    return None


def build_report(manifests: list[Path], usage_state: Path = USAGE_STATE, budget: float | None = None,
                 now: float | None = None, summaries: Path = SUMMARIES) -> dict:
    now = time.time() if now is None else now
    loaded = [(Path(path), json.loads(Path(path).read_text())) for path in manifests]
    policy = loaded[0][1].get("protocol", {}).get("policy", {})
    provider = "codex" if "codex_model" in policy else "claude"
    model_id = (policy.get("codex_model") or policy.get("claude_model") or {}).get("model")
    route = policy.get("provider_route", "")
    api_key = "api key" in route.lower()
    pricer = codex_pricer(model_id) if provider == "codex" else None

    results: dict[str, int] = {}  # terminal statuses of saved run records
    counts: dict[str, int] = {}  # states of unfinished jobs, and not_started
    finished_at, activity, costs, unpriced = [], [], [], 0
    outcomes: dict[str, list[bool]] = {key: [] for key, _ in CONDITIONS}
    rejection = None
    for path, manifest in loaded:
        run_root = path.parent / "runs" / manifest["protocol_sha256"]
        quota_file = path.parent / "runs" / "provider_quota.json"
        if quota_file.is_file():
            entry = json.loads(quota_file.read_text()).get(provider)
            if entry:
                rejection = entry
        for job in manifest["jobs"]:
            folder = run_root / central.job_id(job)
            record = central.completed(folder, manifest["protocol_sha256"])
            if record is not None:
                results[record["status"]] = results.get(record["status"], 0) + 1
                done_at = epoch(record.get("completed_at"))
                if done_at:
                    finished_at.append(done_at)
                cost = run_cost(record, provider, pricer)
                if cost is None:
                    unpriced += 1
                else:
                    costs.append(cost)
                success = record.get("outcome", {}).get("primary_success")
                if isinstance(success, bool) and job["condition"] in outcomes:
                    outcomes[job["condition"]].append(success)
                continue
            state_file = folder / "attempt_0001" / "state.json"
            if state_file.is_file():
                status = json.loads(state_file.read_text()).get("status", "in_progress")
                counts[status] = counts.get(status, 0) + 1
                activity.append(state_file.stat().st_mtime)
            else:
                counts["not_started"] = counts.get("not_started", 0) + 1

    planned = sum(len(manifest["jobs"]) for _, manifest in loaded)
    done = sum(results.values())
    last_result = max(finished_at) if finished_at else None
    newest = max(finished_at + activity) if finished_at or activity else None
    if done == planned:
        state = "finished"
    elif newest is not None and now - newest <= ACTIVE_SECONDS:
        state = "running"
    else:
        state = "stopped"
    recent = [t for t in finished_at if t >= now - RATE_WINDOW_SECONDS]
    time_left = None
    if state == "running" and len(recent) >= 2:
        rate = len(recent) / max(now - min(recent), 60.0)
        time_left = (planned - done) / rate

    spent = sum(costs)
    per_run = spent / len(costs) if costs else None
    cost = dict(usd=round(spent, 2), basis=("api_key" if api_key else "plan_list_price") if costs else None,
                per_run_usd=round(per_run, 4) if per_run is not None else None,
                projected_usd=round(per_run * planned, 2) if per_run is not None and done < planned else None,
                unpriced_runs=unpriced, budget_usd=budget,
                budget_left_usd=round(budget - spent, 2) if budget is not None else None)

    reading = None
    if usage_state and Path(usage_state).is_file():
        reading = (json.loads(Path(usage_state).read_text()).get("observations") or {}).get(provider)
    read_at = epoch(reading.get("observed_at")) if reading else None
    windows = {}
    if reading:
        for name, window in (reading.get("windows") or {}).items():
            if ":" not in name and isinstance(window, dict) and isinstance(window.get("used"), (int, float)):
                windows[name] = dict(used_percent=round(100 * window["used"]), resets_utc=(
                    datetime.fromtimestamp(window["resets_at"], timezone.utc).isoformat()
                    if isinstance(window.get("resets_at"), (int, float)) else None))
    limits = dict(provider=provider, api_key=api_key, windows=windows,
                  reading_utc=datetime.fromtimestamp(read_at, timezone.utc).isoformat() if read_at else None,
                  age_seconds=round(now - read_at) if read_at else None,
                  stale=bool(read_at and now - read_at > STALE_SECONDS),
                  rejection=dict(observed_utc=_iso(rejection.get("observed_at")),
                                 reset_utc=_iso(rejection.get("reset_at"))) if rejection else None)

    rates = {key: round(100 * sum(v) / len(v), 1) for key, v in outcomes.items() if v}
    scored = [v for values in outcomes.values() for v in values]
    success = round(100 * sum(scored) / len(scored), 1) if scored else None
    source = "collector check"
    found = paper_summary(model_id, done, summaries) if done else None
    if found:
        summary, source = found[0], f"paper scoring, {found[1]}"
        success = round(100 * summary["success"], 1)
        rates = {key: round(100 * value, 1) for key, value in summary["success_by_condition"].items()}
    return dict(plan=", ".join(label(path.parent) for path, _ in loaded), model=model_id, state=state,
                planned=planned, done=done, results=results, counts=counts,
                last_result_utc=_iso(last_result), time_left_seconds=round(time_left) if time_left else None,
                cost=cost, limits=limits,
                statistics=dict(success=success, by_condition=rates, source=source),
                now_utc=_iso(now))


def _iso(value) -> str | None:
    seconds = epoch(value)
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat() if seconds else None


def render(report: dict) -> str:
    planned, done = report["planned"], report["done"]
    first = f"{report['state']}: {done:,} of {planned:,} runs ({report['model']}, {report['plan']})."
    if report["state"] == "running" and report["time_left_seconds"]:
        end = epoch(report["now_utc"]) + report["time_left_seconds"]
        first += f" About {span(report['time_left_seconds'])} left, end near {when(end)}."
    elif report["state"] == "running":
        first += " Time left: not known before more results arrive."
    elif report["last_result_utc"]:
        first += f" Last result {when(epoch(report['last_result_utc']))}."

    counts, results = report["counts"], report["results"]
    parts = [f"{done:,} done"]
    other_results = sorted(k for k in results if k != "completed")
    if other_results:
        parts[0] += " (" + ", ".join(f"{results[k]:,} {k.replace('_', ' ')}{'s' * (results[k] != 1)}"
                                     for k in other_results) + ")"
    for key, words in WAITING.items():
        if counts.get(key):
            parts.append(f"{counts[key]:,} {words}")
    for key in sorted(k for k in counts if k not in WAITING and k != "not_started"):
        parts.append(f"{counts[key]:,} {key.replace('_', ' ')}")
    if counts.get("not_started"):
        parts.append(f"{counts['not_started']:,} not started")
    status = "Status: " + ", ".join(parts) + "."
    if len(parts) == 1:
        status += " No run is in progress, waiting or on hold."

    cost = report["cost"]
    if cost["basis"] is None:
        money = "Cost: no priced run yet."
    else:
        where = "spent on the API key" if cost["basis"] == "api_key" else (
            "at list price, paid by the ChatGPT plan (no API money)" if report["limits"]["provider"] == "codex"
            else "at list price, paid by the Claude plan (no API money)")
        money = f"Cost: US$ {cost['usd']:,.2f} {where}, US$ {cost['per_run_usd']:.4f} per run"
        if cost["projected_usd"] is not None:
            money += f", about US$ {cost['projected_usd']:,.0f} for all runs"
        money += "."
        if cost["unpriced_runs"]:
            money += f" {cost['unpriced_runs']:,} runs have no price."
        if cost["budget_usd"] is not None:
            money += f" Budget US$ {cost['budget_usd']:,.2f}, US$ {cost['budget_left_usd']:,.2f} left."
        elif cost["basis"] == "api_key":
            money += " The key cannot read its own credit: balance: provider console."

    limits = report["limits"]
    rejection = limits["rejection"]
    if limits["api_key"]:
        line = "Limits: an API key has no usage window; the provider console shows the credit."
    elif limits["reading_utc"]:
        windows = ", ".join(
            f"{name.replace('_', '-')} window {w['used_percent']} percent used"
            + (f", resets {when(epoch(w['resets_utc']))}" if w["resets_utc"] else "")
            for name, w in sorted(limits["windows"].items()))
        line = (f"Limits: {limits['provider'].capitalize()} reading of {when(epoch(limits['reading_utc']))}, "
                f"{span(limits['age_seconds'])} old: {windows or 'no window value'}.")
        if limits["stale"]:
            line += (f" Stale: older than {STALE_SECONDS // 60} minutes (a chosen limit);"
                     " usage_watch.py status takes a new reading.")
    else:
        line = f"Limits: no saved {limits['provider'].capitalize()} usage reading."
    if rejection:
        line += f" Quota rejection recorded at {when(epoch(rejection['observed_utc']))}" + (
            f", reset {when(epoch(rejection['reset_utc']))}." if rejection["reset_utc"] else ", reset not known.")
    elif not limits["api_key"] or report["counts"].get("quota_wait"):
        line += " No quota rejection is recorded."

    stats = report["statistics"]
    if stats["success"] is None:
        statistics = "Statistics: no scored run yet."
    else:
        rates = ", ".join(f"{words} {stats['by_condition'][key]:.1f}" for key, words in CONDITIONS
                          if key in stats["by_condition"])
        note = (stats["source"] if stats["source"] != "collector check"
                else "collector check; paper_rows.py gives the paper scoring")
        statistics = f"Statistics: success {stats['success']:.1f} percent; {rates} percent ({note})."
    return "\n".join([first, status, money, line, statistics])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--usage-state", type=Path, default=USAGE_STATE)
    parser.add_argument("--budget", type=float, help="budget in US$ for the Cost line")
    parser.add_argument("--json", action="store_true", help="print the same facts as JSON")
    args = parser.parse_args(argv)
    report = build_report(args.manifest, usage_state=args.usage_state, budget=args.budget)
    print(json.dumps(report, indent=2) if args.json else render(report))


if __name__ == "__main__":
    main()
