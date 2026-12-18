"""Retained collection programs keep the bytes that their guards pin.

A text-wide word rename on 12 Nov 2026 changed accelerate.py, and the guarded
adapter then refused to load. Old words in these programs stay (AGENTS.md 1.8).
"""
import hashlib
import re
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / 'workflows/production_repairs_2026_09_21'


def test_guarded_adapter_pin_matches_retained_base_adapter():
    guarded = (WORKFLOW / 'accelerate_guarded.py').read_text()
    pinned = re.search(r"BASE_SHA256 = '([0-9a-f]{64})'", guarded).group(1)
    assert hashlib.sha256((WORKFLOW / 'accelerate.py').read_bytes()).hexdigest() == pinned
