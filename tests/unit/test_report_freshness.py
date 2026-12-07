"""The committed ``reports/comparison.md`` matches the committed JSON (T15).

The ``test-results`` block only depends on versioned files (``reports/metrics/*.json``,
``configs/``), so it is rendered again from the real reports and compared byte for byte;
this also runs in CI, where ``models/`` and ``data/processed/`` do not exist.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from stacktagger.report import MARKERS, load_sources, render_markdown

REPO_ROOT = Path(__file__).resolve().parents[2]


def _block(markdown: str, marker: str) -> str:
    match = re.search(
        rf"<!-- BEGIN:{marker} -->\n.*?<!-- END:{marker} -->", markdown, flags=re.DOTALL
    )
    assert match, marker
    return match.group(0)


@pytest.fixture(scope="module")
def committed() -> str:
    return (REPO_ROOT / "reports" / "comparison.md").read_text(encoding="utf-8")


def test_committed_results_block_matches_the_committed_json(real_config, committed):
    rendered = render_markdown(load_sources(real_config), {}, real_config.paths.comparison_report)
    assert _block(rendered, "test-results") == _block(committed, "test-results")


def test_committed_report_holds_every_marker(committed):
    for marker in MARKERS:
        _block(committed, marker)


def test_committed_report_was_generated_with_the_local_sources(committed):
    # R4: a report regenerated without models/ or data/processed/ loses sections.
    assert "Statistiques du split indisponibles" not in committed
    assert "Courbes indisponibles" not in committed
    assert "Plafond indisponible" not in committed
