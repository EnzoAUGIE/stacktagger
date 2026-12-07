"""Hand-written report JSON (``tests/fixtures/reports``) used by the ``report.py`` tests.

Round values, checkable by hand, that keep the **shape** of the real case: the fallback beats
the recommended model on Test micro-F1 with overlapping CI95, naive scores better on Test than
on Val, and the best DistilBERT seed is above the seeds mean.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "reports"
MODELS = ["distilbert", "minilm_linear", "naive", "tfidf_linear"]
TOP_KEYS = [
    "schema_version", "model", "split", "generated_at", "git_commit", "n_samples",
    "labels", "classification", "ranking", "robustness", "ops", "thresholds",
    "mlflow_run_id", "extra",
]  # fmt: skip


def _read(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("model", MODELS)
def test_test_report_fixture_follows_schema_v1(model):
    data = _read(f"metrics/{model}.json")
    assert list(data) == TOP_KEYS
    assert data["schema_version"] == 1 and data["model"] == model and data["split"] == "test"
    assert set(data["classification"]["per_tag_f1"]) == set(data["labels"])
    low, high = data["robustness"]["micro_f1_ci95"]
    assert low <= data["classification"]["micro_f1"] <= high
    assert set(data["ops"]["latency_ms"]) == {"single", "batch_32"}


def test_fixtures_keep_the_shape_of_the_real_case():
    tfidf, minilm = _read("metrics/tfidf_linear.json"), _read("metrics/minilm_linear.json")
    assert tfidf["classification"]["micro_f1"] > minilm["classification"]["micro_f1"]
    (a_low, a_high), (b_low, b_high) = (
        tfidf["robustness"]["micro_f1_ci95"],
        minilm["robustness"]["micro_f1_ci95"],
    )
    assert max(a_low, b_low) <= min(a_high, b_high)
    val = _read("val_metrics.json")["models"]
    naive_test = _read("metrics/naive.json")["classification"]["micro_f1"]
    assert val["naive"]["classification"]["micro_f1"] < naive_test
    seeds = val["distilbert"]["seeds"]
    assert val["distilbert"]["classification"]["micro_f1"] > seeds["mean"]
