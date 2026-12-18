"""Drift notebook (T28): committed executed; reads reports/drift_recent.json only.

Re-run it with ``make drift-notebook``.
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO_ROOT / "notebooks" / "03_drift.ipynb"
REPORT = REPO_ROOT / "reports" / "drift_recent.json"


@pytest.fixture(scope="module")
def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _code_cells(notebook: dict) -> list[dict]:
    return [c for c in notebook["cells"] if c["cell_type"] == "code"]


def _source(notebook: dict) -> str:
    return "\n".join("".join(cell["source"]) for cell in _code_cells(notebook))


def _text_outputs(notebook: dict) -> str:
    chunks: list[str] = []
    for cell in _code_cells(notebook):
        for out in cell["outputs"]:
            for key in ("text", "data"):
                value = out.get(key)
                if isinstance(value, dict):
                    value = value.get("text/plain", "")
                if value:
                    chunks.append("".join(value))
    return "\n".join(chunks)


def test_notebook_is_valid_nbformat_4(notebook):
    assert notebook["nbformat"] == 4
    nbformat.validate(nbformat.reads(NOTEBOOK.read_text(encoding="utf-8"), as_version=4))


def test_every_code_cell_was_executed_in_order_without_error(notebook):
    counts = [cell["execution_count"] for cell in _code_cells(notebook)]
    assert counts and all(isinstance(n, int) and n > 0 for n in counts)
    assert counts == sorted(counts) and len(set(counts)) == len(counts)
    for cell in _code_cells(notebook):
        assert all(out["output_type"] != "error" for out in cell["outputs"])


def test_no_absolute_machine_path():
    assert "/Users/" not in NOTEBOOK.read_text(encoding="utf-8")


def test_notebook_only_reads_the_drift_report_and_never_evaluates(notebook):
    source = _source(notebook)
    assert "paths.drift_report" in source  # the path comes from configs/config.yaml
    forbidden_names = (
        "read_csv",
        "load_raw",
        "stacktagger.models",
        "stacktagger.drift",
        ".predict",
    )
    for forbidden in forbidden_names:
        assert forbidden not in source, forbidden


def test_displayed_figures_come_from_the_report(notebook):
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    served = report["guard"]["model"]
    shown = _text_outputs(notebook)
    assert f"{report['dataset']['n_questions']}" in shown
    assert f"{report['models'][served]['recent']['micro_f1']:.3f}" in shown
    assert f"{report['models'][served]['delta']['drop_points']:.3f}"[:4] in shown
