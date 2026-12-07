"""Comparison tab reports (T11): read only ``reports_dir``, never invent a number.

Seams: ``load_comparison(reports_dir)``, ``comparison_table``, ``recommend``,
``reports_dir_from_env``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from stacktagger import app_reports
from stacktagger.app_reports import (
    RECOMMENDED_MODEL,
    VAL_METRICS_FILE,
    comparison_table,
    load_comparison,
    recommend,
    reports_dir_from_env,
)
from stacktagger.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLE_COLUMNS = [
    "Modèle",
    "micro-F1 [IC95]",
    "macro-F1",
    "P@1",
    "R@3",
    "Latence p50 (ms)",
    "Taille (Mo)",
    "Entraînement (s)",
]


def _metrics(name: str, micro: float, ci: list[float], latency: float) -> dict:
    return {
        "schema_version": 1,
        "model": name,
        "split": "test",
        "classification": {"micro_f1": micro, "macro_f1": micro - 0.01, "per_tag_f1": {}},
        "ranking": {"precision_at_1": 0.7123, "recall_at_3": 0.8123},
        "robustness": {"micro_f1_ci95": ci},
        "ops": {
            "latency_ms": {"single": {"p50": latency, "p95": latency * 2}},
            "model_size_mb": 12.5,
            "train_time_s": 33.3,
            "train_device": "cpu",
        },
    }


def _val(models: dict[str, float], seeds: dict | None = None) -> dict:
    return {
        "schema_version": 1,
        "split": "val",
        "models": {
            name: {
                "classification": {"micro_f1": micro},
                "seeds": seeds if name == "distilbert" else None,
            }
            for name, micro in models.items()
        },
    }


def _write(path: Path, payload: dict | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = payload if isinstance(payload, str) else json.dumps(payload)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def reports(tmp_path) -> Path:
    root = tmp_path / "reports"
    _write(
        root / "metrics" / "minilm_linear.json", _metrics("minilm_linear", 0.6311, [0.6, 0.66], 4.2)
    )
    _write(root / "metrics" / "naive.json", _metrics("naive", 0.5411, [0.5, 0.58], 0.02))
    _write(root / "metrics" / "distilbert.json", _metrics("distilbert", 0.6511, [0.62, 0.68], 35.7))
    _write(
        root / "similarity.json",
        {
            "k": 5,
            "tag_overlap_at_k": 0.5937,
            "n_indexed": 4609,
            "query_latency_ms": {"p50": 4.4},
            "encoder": "fake-encoder",
        },
    )
    seeds = {"mean": 0.6677, "std": 0.0044, "per_seed": []}
    _write(
        root / VAL_METRICS_FILE,
        _val({"minilm_linear": 0.6789, "naive": 0.5234, "distilbert": 0.6912}, seeds),
    )
    # Decoy outside reports_dir: must never be read.
    _write(tmp_path / "models" / "minilm_linear" / "train_meta.json", {"val": {"micro_f1": 0.1}})
    return root


# --- load_comparison -----------------------------------------------------------------------------


def test_reports_are_loaded_recommended_first_then_by_test_micro_f1(reports):
    comparison = load_comparison(reports)

    assert [m.model for m in comparison.models] == ["minilm_linear", "distilbert", "naive"]
    minilm = comparison.models[0]
    assert minilm.micro_f1 == 0.6311
    assert minilm.micro_f1_ci95 == (0.6, 0.66)
    assert minilm.macro_f1 == pytest.approx(0.6211)
    assert minilm.precision_at_1 == 0.7123
    assert minilm.recall_at_3 == 0.8123
    assert minilm.latency_p50_ms == 4.2
    assert minilm.size_mb == 12.5
    assert minilm.train_time_s == 33.3
    assert minilm.train_device == "cpu"
    assert minilm.val_micro_f1 == 0.6789
    assert comparison.val_available is True
    assert comparison.warnings == []
    assert comparison.empty is False


def test_seeds_and_similarity_come_from_the_reports(reports):
    comparison = load_comparison(reports)

    distilbert = next(m for m in comparison.models if m.model == "distilbert")
    assert (distilbert.val_seeds_mean, distilbert.val_seeds_std) == (0.6677, 0.0044)
    naive = next(m for m in comparison.models if m.model == "naive")
    assert naive.val_seeds_mean is None
    assert comparison.similarity == app_reports.SimilarityReport(
        k=5,
        tag_overlap_at_k=0.5937,
        n_indexed=4609,
        query_latency_p50_ms=4.4,
        encoder="fake-encoder",
    )


def test_missing_dir_gives_an_empty_comparison(tmp_path):
    comparison = load_comparison(tmp_path / "absent")
    assert comparison.empty is True
    assert comparison.models == []
    assert comparison.similarity is None
    assert comparison.val_available is False
    assert comparison.warnings == []


def test_invalid_json_is_skipped_with_a_warning(reports):
    _write(reports / "metrics" / "tfidf_linear.json", "{broken")
    _write(reports / "similarity.json", "[1, 2")

    comparison = load_comparison(reports)

    assert "tfidf_linear" not in [m.model for m in comparison.models]
    assert comparison.similarity is None
    assert any("tfidf_linear.json" in w for w in comparison.warnings)
    assert any("similarity.json" in w for w in comparison.warnings)


def test_missing_keys_become_none(tmp_path):
    _write(tmp_path / "metrics" / "naive.json", {"model": "naive", "classification": {}})

    report = load_comparison(tmp_path).models[0]

    assert report.model == "naive"
    assert report.micro_f1 is None
    assert report.micro_f1_ci95 is None
    assert report.latency_p50_ms is None
    assert report.train_device is None


def test_absent_val_metrics_hides_every_val_value(reports):
    (reports / VAL_METRICS_FILE).unlink()

    comparison = load_comparison(reports)

    assert comparison.val_available is False
    assert all(m.val_micro_f1 is None for m in comparison.models)
    assert all(m.val_seeds_mean is None and m.val_seeds_std is None for m in comparison.models)
    assert any("make val-summary" in w for w in comparison.warnings)


def test_unknown_val_schema_version_is_ignored(reports):
    payload = _val({"minilm_linear": 0.6789})
    payload["schema_version"] = 2
    _write(reports / VAL_METRICS_FILE, payload)

    comparison = load_comparison(reports)

    assert comparison.val_available is False
    assert all(m.val_micro_f1 is None for m in comparison.models)
    assert comparison.warnings


# --- recommend -----------------------------------------------------------------------------------


def test_recommend_reports_the_val_to_test_drop(reports):
    recommendation = recommend(load_comparison(reports))

    assert recommendation.model == RECOMMENDED_MODEL
    assert recommendation.test_micro_f1 == 0.6311
    assert recommendation.ci95 == (0.6, 0.66)
    assert recommendation.latency_p50_ms == 4.2
    assert recommendation.val_micro_f1 == 0.6789
    assert recommendation.val_test_drop == pytest.approx(0.0478)
    assert recommendation.best_val_model == "distilbert"


def test_recommend_has_no_drop_without_val(reports):
    (reports / VAL_METRICS_FILE).unlink()

    recommendation = recommend(load_comparison(reports))

    assert recommendation.val_micro_f1 is None
    assert recommendation.val_test_drop is None
    assert recommendation.best_val_model is None


def test_recommend_is_none_without_a_report_of_the_recommended_model(reports):
    assert recommend(load_comparison(reports), recommended="tfidf_linear") is None


# --- comparison_table ----------------------------------------------------------------------------


def test_table_has_stable_french_columns_and_dashes_for_missing_values(reports):
    _write(reports / "metrics" / "tfidf_linear.json", {"model": "tfidf_linear"})

    table = comparison_table(load_comparison(reports))

    assert list(table.columns) == TABLE_COLUMNS
    assert table["Modèle"].tolist()[0] == "minilm_linear"
    assert table.iloc[0]["micro-F1 [IC95]"] == "0.631 [0.600, 0.660]"
    tfidf = table[table["Modèle"] == "tfidf_linear"].iloc[0]
    assert set(tfidf.drop("Modèle")) == {"—"}


# --- real versioned reports and config coherence -------------------------------------------------


def test_real_reports_give_four_complete_models_and_val():
    comparison = load_comparison(REPO_ROOT / "reports")

    assert {m.model for m in comparison.models} == {
        "naive",
        "tfidf_linear",
        "minilm_linear",
        "distilbert",
    }
    assert comparison.val_available is True
    assert comparison.similarity is not None
    table = comparison_table(comparison)
    assert table["Modèle"].tolist()[0] == RECOMMENDED_MODEL
    assert not table.isin(["—"]).any().any()
    assert not table.isna().any().any()


def test_recommended_model_is_the_serving_default():
    serving = yaml.safe_load((REPO_ROOT / "configs" / "serving.yaml").read_text(encoding="utf-8"))
    assert serving["default_model"] == RECOMMENDED_MODEL


def test_val_metrics_file_name_matches_the_config():
    paths = load_config().paths
    assert paths.val_metrics.name == VAL_METRICS_FILE
    assert paths.val_metrics.parent == paths.metrics_dir.parent
    assert paths.metrics_dir.name == app_reports.METRICS_SUBDIR
    assert paths.similarity_report.name == app_reports.SIMILARITY_FILE


def test_reports_dir_defaults_to_the_project_reports(monkeypatch):
    monkeypatch.delenv("REPORTS_DIR", raising=False)
    assert reports_dir_from_env() == REPO_ROOT / "reports"


def test_reports_dir_reads_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    assert reports_dir_from_env() == tmp_path
