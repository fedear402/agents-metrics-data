"""The first documents an agent or a replicator reads state the sample of the current paper."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NUMBERS = ROOT / "data/analysis/six_models/data/numbers.json"


@pytest.mark.parametrize("name", ["README.md", "AGENTS.md", "quality_reports/current_state.md"])
def test_document_states_the_runs_and_models_of_the_current_paper(name):
    macros = json.loads(NUMBERS.read_text())["macros"]
    text = (ROOT / name).read_text()
    head = text[: text.index("\n## ", text.index("\n## ") + 1)] if name == "AGENTS.md" else text[: text.index("\n## ")]
    assert f"{macros['numRunsTotal']} runs" in head
    assert f"{macros['numModelsWord']} models" in head
    assert f"{macros['numTasks']} tasks" in head


@pytest.mark.parametrize("name", ["quality_reports/OPEN_ITEMS.md", "MEMORY.md", "PROJECT_MAP.md"])
def test_legacy_state_pages_are_removed(name):
    assert not (ROOT / name).exists()
