"""The README copies some blocks of ``reports/comparison.md`` verbatim (T17, #18).

Every ``<!-- BEGIN:x -->`` ... ``<!-- END:x -->`` block present in the README must be
byte-identical to the block with the same marker in the committed report, so that no
figure drifts between the two documents. Only reads versioned text files: no extra needed.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"
REPORT = REPO_ROOT / "reports" / "comparison.md"
EXPECTED_README_MARKERS = {"test-results", "error-analysis"}

_BEGIN = re.compile(r"<!-- BEGIN:([a-z0-9-]+) -->")


def _markers(markdown: str) -> list[str]:
    return _BEGIN.findall(markdown)


def _block(markdown: str, marker: str) -> str:
    match = re.search(
        rf"<!-- BEGIN:{re.escape(marker)} -->\n.*?<!-- END:{re.escape(marker)} -->",
        markdown,
        flags=re.DOTALL,
    )
    assert match, f"bloc {marker} absent ou non fermé"
    return match.group(0)


def _out_of_sync(readme: str, report: str) -> list[str]:
    """Markers whose README block differs from (or is missing in) the report."""
    diverging = []
    for marker in _markers(readme):
        if marker not in _markers(report) or _block(readme, marker) != _block(report, marker):
            diverging.append(marker)
    return diverging


@pytest.fixture(scope="module")
def readme() -> str:
    return README.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def report() -> str:
    return REPORT.read_text(encoding="utf-8")


def test_readme_carries_the_planned_blocks_once(readme):
    markers = _markers(readme)
    assert set(markers) >= EXPECTED_README_MARKERS
    assert len(markers) == len(set(markers))


def test_every_readme_block_is_identical_to_the_report(readme, report):
    assert _out_of_sync(readme, report) == []


def test_a_changed_decimal_in_the_readme_is_detected(readme, report):
    block = _block(readme, "test-results")
    digit = re.search(r"\d\.(\d)", block)
    assert digit, "aucune décimale dans le bloc test-results"
    position = digit.start(1)
    tampered_digit = "1" if block[position] != "1" else "2"
    tampered = readme.replace(block, block[:position] + tampered_digit + block[position + 1 :])
    assert _out_of_sync(tampered, report) == ["test-results"]


def test_a_readme_block_missing_from_the_report_is_detected():
    readme = "<!-- BEGIN:extra -->\nx\n<!-- END:extra -->\n"
    assert _out_of_sync(readme, "") == ["extra"]
