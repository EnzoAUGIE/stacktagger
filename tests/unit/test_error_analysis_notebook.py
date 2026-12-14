"""Error analysis notebook (T16): committed executed; checked by structure only.

It re-reads the Test predictions of the saved models (read only: no fit, no save, no
threshold tuning) and exports its numbered insights to ``reports/error_analysis.json``.
Re-run it with ``make error-analysis`` (needs the ``dl`` extra, ``models/`` and
``data/processed/``); CI only checks the committed result.
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO_ROOT / "notebooks" / "02_error_analysis.ipynb"
FIGURES = REPO_ROOT / "reports" / "figures"
ERROR_ANALYSIS = REPO_ROOT / "reports" / "error_analysis.json"
EXPECTED_FIGURES = [
    "error_confusions.png",
    "error_per_tag_f1_vs_frequency.png",
    "error_divergence_minilm_distilbert.png",
    "error_empty_predictions.png",
]


@pytest.fixture(scope="module")
def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def code(notebook) -> str:
    return "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")


@pytest.fixture(scope="module")
def analysis() -> dict:
    return json.loads(ERROR_ANALYSIS.read_text(encoding="utf-8"))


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
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert "/Users/" not in text and "/home/" not in text


def test_every_code_cell_is_preceded_by_a_markdown_cell(notebook):
    cells = notebook["cells"]
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            assert i > 0 and cells[i - 1]["cell_type"] == "markdown", f"cell {i}"


def test_notebook_reads_the_saved_models_and_the_test_split(code):
    for call in ("load_config()", "load_split(", "load_model(", "apply_thresholds("):
        assert call in code, call


@pytest.mark.parametrize(
    "forbidden",
    ["read_csv", ".fit(", ".save(", "optimize_thresholds", '"val"', "'val'"],
)
def test_notebook_tunes_nothing(code, forbidden):
    assert forbidden not in code


@pytest.mark.parametrize("name", EXPECTED_FIGURES)
def test_expected_figure_exists(name):
    assert (FIGURES / name).is_file()


def test_error_analysis_json_is_complete(analysis):
    assert analysis["schema_version"] == 1
    assert analysis["split"] == "test"
    assert set(analysis["models"]) == {"naive", "tfidf_linear", "minilm_linear", "distilbert"}
    assert analysis["metrics_match"] and all(analysis["metrics_match"].values())
    assert len(analysis["insights"]) >= 3
    assert all(i["text"].strip() and i["values"] for i in analysis["insights"])


def test_error_analysis_json_matches_the_test_reports(analysis):
    for model in analysis["models"]:
        path = REPO_ROOT / "reports" / "metrics" / f"{model}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        assert analysis["n_questions"] == report["n_samples"]


def test_every_insight_ends_with_what_to_conclude(analysis):
    for insight in analysis["insights"]:
        assert "À retenir" in insight["text"], insight["id"]


def test_confusion_insight_defines_a_taken_for_b(analysis):
    confusion = next(i for i in analysis["insights"] if i["id"] == "correlated-confusions")
    assert "« A pris pour B »" in confusion["text"]


def test_frequency_insight_reports_the_significance(analysis):
    frequency = next(i for i in analysis["insights"] if i["id"] == "frequency-f1")
    assert set(frequency["values"]["spearman_p"]) == set(analysis["models"])
    assert "significative" in frequency["text"]


def test_pivot_table_sort_keyword_is_a_real_pandas_parameter(code):
    """ipython:S930 on ``sort=False`` is a false positive: the keyword exists in pandas."""
    import ast
    import inspect

    import pandas as pd

    calls = [
        node
        for node in ast.walk(ast.parse(code.replace("%", "#%")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "pivot_table"
    ]
    assert calls, "pivot_table call not found"
    accepted = inspect.signature(pd.pivot_table).parameters
    for call in calls:
        assert {kw.arg for kw in call.keywords} <= set(accepted)
        assert any(kw.arg == "sort" for kw in call.keywords)
