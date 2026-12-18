"""Paths recorded under the earlier repository root compare equal to current paths."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paper_reference_validation as prv  # noqa: E402
import paper_robustness as pr  # noqa: E402
import repo_paths  # noqa: E402

OLD = "/Users/federicolopez/LOCAL/GALIANI/AGENTS-METRICS"


def test_old_root_maps_to_current_root():
    assert repo_paths.repo_path(OLD + "/data/tasks/a.csv") == repo_paths.ROOT / "data/tasks/a.csv"


def test_other_paths_stay_unchanged():
    assert repo_paths.repo_path("data/tasks/a.csv") == Path("data/tasks/a.csv")
    assert repo_paths.repo_path("/tmp/elsewhere/a.csv") == Path("/tmp/elsewhere/a.csv")


def test_dataset_groups_gives_a_repository_relative_id_for_an_old_root_path():
    catalog = {"t": {"data_path": OLD + "/data/tasks/inputs/pilot.csv"}}
    assert pr.dataset_groups(catalog) == {"t": "data/tasks/inputs/pilot.csv"}


def test_welfare_route_accepts_an_old_root_data_path():
    task = "hard_conditional_logit_welfare"
    relative = prv.WELFARE.relative_to(prv.ROOT)
    entry = {"data_path": f"{OLD}/{relative}/input.csv"}
    if not (prv.WELFARE / "native_validation.json").exists():
        return
    routes = prv.welfare_routes(task, entry, {"beta"})
    assert routes, "the old-root path dropped the welfare routes"
