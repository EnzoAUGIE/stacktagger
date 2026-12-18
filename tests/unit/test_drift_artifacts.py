"""Committed drift artefacts stay consistent with each other (like ``test_report_freshness``)."""

import hashlib
import json
import re
from pathlib import Path

import pytest

from stacktagger.config import load_config
from stacktagger.drift_report import EDA_MARKER, render_eda_block, render_markdown

CFG = load_config()
MODELS = ("naive", "tfidf_linear", "minilm_linear", "distilbert")
TOP_LEVEL_KEYS = {
    "schema_version",
    "generated_at",
    "git_commit",
    "protocol",
    "dataset",
    "historical_reference",
    "label_frequencies",
    "disappeared_labels",
    "emerging_tags",
    "recent_top30_overlap",
    "models",
    "guard",
}
DATE_LINE = re.compile(r"^Généré par .*$", re.MULTILINE)


@pytest.fixture(scope="module")
def report():
    return json.loads(CFG.paths.drift_report.read_text(encoding="utf-8"))


def test_json_has_the_schema_keys_and_the_four_models(report):
    assert set(report) >= TOP_LEVEL_KEYS
    assert tuple(report["models"]) == MODELS
    assert report["protocol"]["single_opening"] is True
    boot = report["protocol"]["bootstrap"]
    assert boot == {
        "n_resamples": CFG.evaluation.bootstrap.n_resamples,
        "confidence": CFG.evaluation.bootstrap.confidence,
        "seed": CFG.seed,
    }
    assert len(report["label_frequencies"]) == CFG.labels.top_k


def test_v1_figures_are_the_ones_of_reports_metrics(report):
    for name in MODELS:
        metrics = json.loads((CFG.paths.metrics_dir / f"{name}.json").read_text(encoding="utf-8"))
        ref = report["models"][name]["reference_v1_test"]
        assert ref["micro_f1"] == metrics["classification"]["micro_f1"]
        assert ref["macro_f1"] == metrics["classification"]["macro_f1"]
        assert ref["micro_f1_ci95"] == metrics["robustness"]["micro_f1_ci95"]
        assert ref["n_samples"] == metrics["n_samples"]


def test_markdown_is_the_rendering_of_the_json(report):
    committed = CFG.paths.drift_report_md.read_text(encoding="utf-8")
    assert DATE_LINE.sub("", committed) == DATE_LINE.sub("", render_markdown(report))


def test_eda_block_is_the_rendering_of_the_json(report):
    text = CFG.paths.eda_findings.read_text(encoding="utf-8")
    begin, end = f"<!-- BEGIN:{EDA_MARKER} -->", f"<!-- END:{EDA_MARKER} -->"
    block = text[text.index(begin) : text.index(end) + len(end)]
    assert block == "\n".join([begin, *render_eda_block(report), end])


def test_csv_hash_matches_the_current_raw_file(report):
    digest = hashlib.sha256(Path(CFG.paths.recent_csv).read_bytes()).hexdigest()
    assert report["protocol"]["recent_csv_sha256"] == digest
