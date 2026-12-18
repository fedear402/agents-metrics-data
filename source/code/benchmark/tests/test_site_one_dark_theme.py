"""The website has one dark theme (Fede, 12 November 2026).

No style sheet, page or script reacts to the reader's light setting. Every page declares the
dark color scheme before its style sheets load, and the color tokens are dark.
"""
from __future__ import annotations

import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[2] / "site"
GENERATED = {"site-data.js", "chart-data.js", "site-text.js"}
META = '<meta name="color-scheme" content="dark">'


def luminance(hex_color: str) -> float:
    def channel(value: int) -> float:
        c = value / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def test_no_source_reacts_to_the_light_setting():
    sources = [p for p in SITE.iterdir()
               if p.suffix in {".css", ".html", ".js", ".cjs", ".py", ".sh"} and p.name not in GENERATED]
    assert sources
    for path in sources:
        assert "prefers-color-scheme" not in path.read_text(encoding="utf-8"), path.name


def test_every_page_declares_the_dark_scheme():
    for name in ("index.html", "explore.html", "presentation.html", "build_task_pages.py"):
        assert META in (SITE / name).read_text(encoding="utf-8"), name


def test_the_color_tokens_are_dark():
    css = (SITE / "tokens.css").read_text(encoding="utf-8")
    root = css.split(":root", 1)[1].split("}", 1)[0]
    assert re.search(r"color-scheme:\s*dark;", root)
    bg = re.search(r"--bg:\s*#([0-9A-Fa-f]{6})", root).group(1)
    text = re.search(r"--text:\s*#([0-9A-Fa-f]{6})", root).group(1)
    assert luminance(bg) < 0.1
    assert luminance(text) > 0.5
