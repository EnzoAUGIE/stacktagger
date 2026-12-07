"""Colab fallback notebook (T08): checked by its structure only, never executed."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pytest

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "colab_train_distilbert.ipynb"


@pytest.fixture(scope="module")
def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _code(notebook: dict) -> list[str]:
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def test_notebook_is_valid_nbformat_4(notebook):
    assert notebook["nbformat"] == 4
    nbformat.validate(nbformat.reads(NOTEBOOK.read_text(encoding="utf-8"), as_version=4))


def test_notebook_is_committed_without_outputs(notebook):
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_every_code_cell_is_preceded_by_a_markdown_cell(notebook):
    cells = notebook["cells"]
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            assert i > 0 and cells[i - 1]["cell_type"] == "markdown", f"code cell {i}"


def test_notebook_runs_the_training_steps_in_order(notebook):
    source = "\n".join(_code(notebook))
    steps = [
        "nvidia-smi",
        "git clone",
        "uv sync --extra dl",
        "make data",
        "make train-bert",
        "seeds.json",
        "zip -r",
        "files.download",
    ]
    positions = [source.find(step) for step in steps]
    assert -1 not in positions, dict(zip(steps, positions, strict=True))
    assert positions == sorted(positions)
    assert "models/distilbert" in source


def test_notebook_never_evaluates_on_test(notebook):
    source = "\n".join(_code(notebook)).lower()
    for forbidden in ("make evaluate", "stacktagger.evaluate", "--split", "load_split"):
        assert forbidden not in source
