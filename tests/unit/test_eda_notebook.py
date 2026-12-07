"""EDA notebook (T14): committed executed, with its outputs; checked by structure only.

Unlike the Colab notebook (committed without outputs), this one must carry a clean,
complete run. Re-run it with
``uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb``.
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO_ROOT / "notebooks" / "01_eda.ipynb"
FIGURES = REPO_ROOT / "reports" / "figures"
EXPECTED_FIGURES = [
    "eda_tag_frequency.png",
    "eda_title_length.png",
    "eda_tags_per_question.png",
    "eda_topk_coverage.png",
    "eda_cooccurrence_heatmap.png",
]


@pytest.fixture(scope="module")
def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _code_cells(notebook: dict) -> list[dict]:
    return [c for c in notebook["cells"] if c["cell_type"] == "code"]


def test_notebook_is_valid_nbformat_4(notebook):
    assert notebook["nbformat"] == 4
    nbformat.validate(nbformat.reads(NOTEBOOK.read_text(encoding="utf-8"), as_version=4))


def test_every_code_cell_was_executed_in_order(notebook):
    counts = [cell["execution_count"] for cell in _code_cells(notebook)]
    assert counts, "notebook has no code cell"
    assert all(isinstance(n, int) and n > 0 for n in counts), counts
    assert counts == sorted(counts) and len(set(counts)) == len(counts), counts


def test_no_cell_output_is_an_error(notebook):
    for i, cell in enumerate(_code_cells(notebook)):
        assert all(out["output_type"] != "error" for out in cell["outputs"]), f"code cell {i}"


def test_no_absolute_machine_path_in_sources_or_outputs():
    assert "/Users/" not in NOTEBOOK.read_text(encoding="utf-8")


def test_every_code_cell_is_preceded_by_a_markdown_cell(notebook):
    cells = notebook["cells"]
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            assert i > 0 and cells[i - 1]["cell_type"] == "markdown", f"cell {i}"


def test_notebook_reads_paths_from_config_and_loads_with_load_raw(notebook):
    source = "\n".join("".join(cell["source"]) for cell in _code_cells(notebook))
    assert "load_config()" in source
    assert "load_raw(" in source
    assert "read_csv" not in source  # load_raw owns keep_default_na=False


@pytest.mark.parametrize("name", EXPECTED_FIGURES)
def test_expected_figure_exists(name):
    assert (FIGURES / name).is_file()
