"""Read absolute paths that stored files recorded under the earlier repository root.

Catalogs, overlays and run records written before the folder rename of
2026-11-03 hold absolute paths under ``RECORDED_ROOT``. The macOS disk ignores
letter case, so these paths still open the files, but ``Path`` compares them as
text and they never equal a path built from the current ``ROOT``. A worktree or
another checkout has a different root as well. ``repo_path`` maps such a path to
the same relative location under the current root. The stored files keep their
recorded text, because other files record their hashes.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORDED_ROOT = Path("/Users/federicolopez/LOCAL/GALIANI/AGENTS-METRICS")


def repo_path(path: str | Path) -> Path:
    """Return ``path`` under the current root when it was recorded under the old root."""
    path = Path(path)
    if path.is_relative_to(RECORDED_ROOT):
        return ROOT / path.relative_to(RECORDED_ROOT)
    return path
