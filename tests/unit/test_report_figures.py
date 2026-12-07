"""``report.make_figures``: PNG files of the comparative report, from the JSON only (T15)."""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import pytest

from stacktagger.report import load_sources, make_figures

FIGURE_FILES = {
    "f1_bars": "comparison_f1_bars.png",
    "per_tag": "comparison_per_tag_f1.png",
    "quality_latency": "comparison_quality_latency.png",
    "curves": "distilbert_training_curves.png",
}


@pytest.fixture
def sources(report_project):
    return load_sources(report_project)


def test_make_figures_writes_four_non_empty_png(sources, tmp_path):
    figures = make_figures(sources, tmp_path / "figures")
    assert {k: p.name for k, p in figures.items()} == FIGURE_FILES
    for path in figures.values():
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_curves_are_skipped_without_history(sources, tmp_path):
    figures = make_figures(dataclasses.replace(sources, history=None), tmp_path)
    assert "curves" not in figures
    assert not (tmp_path / FIGURE_FILES["curves"]).exists()


def test_no_figure_without_test_report(sources, tmp_path):
    figures = make_figures(dataclasses.replace(sources, test={}, history=None), tmp_path)
    assert figures == {}


def test_zero_latency_and_incomplete_per_tag_do_not_crash(sources, tmp_path):
    naive = sources.test["naive"]
    ops = {**naive["ops"], "latency_ms": {"single": {"p50": 0, "p95": 0}}}
    classification = {**naive["classification"], "per_tag_f1": {"python": 0.6}}
    naive = {**naive, "ops": ops, "classification": classification, "robustness": {}}
    sources = dataclasses.replace(sources, test={**sources.test, "naive": naive})
    figures = make_figures(sources, tmp_path)
    assert figures["quality_latency"].stat().st_size > 0
    assert figures["per_tag"].stat().st_size > 0


def test_report_module_does_not_import_torch():
    code = (
        "import sys, stacktagger.report; "
        "assert 'torch' not in sys.modules; "
        "assert 'stacktagger.models.distilbert' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
