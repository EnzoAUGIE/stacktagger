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


# --- served generation (STACKTAGGER_CONFIG) ------------------------------------------------------

V2_CONFIG = """\
inherits: config.yaml
generation: v2
paths:
  metrics_dir: reports/v2/metrics
  val_metrics: reports/v2/val_metrics.json
  similarity_report: reports/v2/similarity.json
"""
V1_CONFIG = """\
paths:
  metrics_dir: reports/metrics
  val_metrics: reports/val_metrics.json
  similarity_report: reports/similarity.json
  drift_report: reports/drift_recent.json
drift:
  max_micro_f1_drop_points: 5
  guarded_generation: v2
"""


def _recent(
    name: str, split: str, micro: float, ci: list[float], n: int, fp: float | None = None
) -> dict:
    payload = _metrics(name, micro, ci, 4.2)
    payload["split"] = split
    payload["n_samples"] = n
    if fp is not None:
        payload["extra"] = {
            "out_of_space_test": {
                "n_questions": 254,
                "rate_any_prediction": fp,
                "rate_ci95": [fp - 0.05, fp + 0.05],
            }
        }
    return payload


FP_V1 = {"naive": 0.0433, "tfidf_linear": 0.2992, "minilm_linear": 0.4016, "distilbert": 0.5630}
FP_V2 = {"naive": 0.0433, "tfidf_linear": 0.2598, "minilm_linear": 0.3071, "distilbert": 0.2166}


@pytest.fixture
def project_v2(tmp_path) -> Path:
    """A project root with a v1 config, a v2 config inheriting it, and v2 reports."""
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "config.yaml").write_text(V1_CONFIG, encoding="utf-8")
    (root / "configs" / "config_v2.yaml").write_text(V2_CONFIG, encoding="utf-8")
    metrics = root / "reports" / "v2" / "metrics"
    for name, micro in [
        ("minilm_linear", 0.6099),
        ("naive", 0.4501),
        ("tfidf_linear", 0.5801),
        ("distilbert", 0.6301),
    ]:
        _write(
            metrics / f"{name}.json",
            _recent(name, "test_recent", micro, [0.56, 0.65], 348, FP_V2[name]),
        )
        _write(
            metrics / f"{name}_v1_on_test_recent.json",
            _recent(name, "test_recent", micro - 0.07, [0.4, 0.5], 348, FP_V1[name]),
        )
    _write(
        metrics / "minilm_linear_test_v1.json",
        _recent("minilm_linear", "test_v1", 0.5968, [0.5698, 0.6255], 539),
    )
    _write(
        metrics / "minilm_linear_v1_on_test_recent.json",
        _recent(
            "minilm_linear", "test_recent", 0.5314, [0.4885, 0.5722], 348, FP_V1["minilm_linear"]
        ),
    )
    _write(
        root / "reports" / "metrics" / "minilm_linear.json",
        _recent("minilm_linear", "test", 0.6160, [0.5889, 0.6441], 539),
    )
    _write(root / "reports" / "v2" / VAL_METRICS_FILE, _val({"minilm_linear": 0.6401}))
    _write(
        root / "reports" / "drift_recent.json",
        {
            "dataset": {"n_questions": 4000},
            "guard": {
                "proposed_max_drop_points": 4.0,
                "models": {"minilm_linear": {"observed_drop_points": 8.7188}},
            },
            "decoy": {"micro_f1": 0.1111},
        },
    )
    return root


def _served(root: Path) -> app_reports.ServedReports:
    return app_reports.served_reports_from_config(root / "configs" / "config_v2.yaml")


def test_paths_come_from_the_config_with_inherits_resolved(project_v2):
    served = _served(project_v2)

    assert served.generation == "v2"
    assert served.metrics_dir == project_v2 / "reports" / "v2" / "metrics"
    assert served.val_metrics == project_v2 / "reports" / "v2" / "val_metrics.json"
    assert served.similarity_report == project_v2 / "reports" / "v2" / "similarity.json"
    assert served.drift_report == project_v2 / "reports" / "drift_recent.json"


def test_the_environment_variable_selects_the_generation(monkeypatch, project_v2):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(project_v2 / "configs" / "config_v2.yaml"))
    monkeypatch.setenv("REPORTS_DIR", str(project_v2 / "nowhere"))

    assert app_reports.served_reports_from_env() == _served(project_v2)


def test_without_the_variable_the_v1_layout_is_unchanged(monkeypatch, tmp_path):
    monkeypatch.delenv("STACKTAGGER_CONFIG", raising=False)
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))

    served = app_reports.served_reports_from_env()

    assert served == app_reports.legacy_reports(tmp_path)
    assert served.generation == "v1" and served.drift_report is None
    assert served.metrics_dir == tmp_path / "metrics"


def test_an_unreadable_config_is_reported_not_swallowed(tmp_path):
    with pytest.raises(ValueError, match="illisible"):
        app_reports.served_reports_from_config(tmp_path / "configs" / "absent.yaml")


def test_annex_files_are_not_shown_as_models(project_v2):
    comparison = load_comparison(_served(project_v2))

    assert {m.model for m in comparison.models} == {
        "naive",
        "tfidf_linear",
        "minilm_linear",
        "distilbert",
    }
    assert comparison.generation == "v2" and comparison.split == "test_recent"
    assert app_reports.split_label(comparison.split) == "test récent"
    assert comparison.models[0].micro_f1 == 0.6099
    assert comparison.warnings == []


def test_v2_without_similarity_report_says_so_instead_of_showing_v1_numbers(project_v2):
    comparison = load_comparison(_served(project_v2))

    assert comparison.similarity is None
    assert comparison.similarity_note is not None
    assert "génération v2" in comparison.similarity_note
    assert "non réévalué" in comparison.similarity_note


def test_v1_without_similarity_report_adds_no_note(tmp_path):
    _write(tmp_path / "metrics" / "naive.json", _metrics("naive", 0.54, [0.5, 0.58], 0.02))

    assert load_comparison(tmp_path).similarity_note is None


def _micro(path: Path) -> float:
    return json.loads(path.read_text(encoding="utf-8"))["classification"]["micro_f1"]


def test_each_evolution_value_comes_from_its_own_source_file(project_v2):
    served = _served(project_v2)
    evolution = app_reports.load_evolution(served, "minilm_linear")
    v1_dir, v2_dir = project_v2 / "reports" / "metrics", served.metrics_dir

    assert evolution is not None
    assert evolution.v1_on_v1_test == app_reports.Score(0.616, (0.5889, 0.6441), 539)
    assert evolution.v1_on_v1_test.micro_f1 == _micro(v1_dir / "minilm_linear.json")
    assert evolution.v2_on_v1_test.micro_f1 == _micro(v2_dir / "minilm_linear_test_v1.json")
    assert evolution.v1_on_recent.micro_f1 == _micro(
        v2_dir / "minilm_linear_v1_on_test_recent.json"
    )
    assert evolution.v2_on_recent.micro_f1 == _micro(v2_dir / "minilm_linear.json")
    assert evolution.v2_on_v1_test.micro_f1 == 0.5968 != evolution.v1_on_v1_test.micro_f1
    assert evolution.recent_n_questions == 4000


def test_the_v1_on_v1_test_value_never_comes_from_the_test_v1_annex_file(project_v2):
    served = _served(project_v2)
    (project_v2 / "reports" / "metrics" / "minilm_linear.json").unlink()

    evolution = app_reports.load_evolution(served, "minilm_linear")

    assert evolution is not None and evolution.v1_on_v1_test is None


def test_served_guard_uses_x_of_the_resolved_config_and_the_displayed_subtraction(project_v2):
    served = _served(project_v2)
    evolution = app_reports.load_evolution(served, "minilm_linear")

    assert served.max_drop_points == 5
    assert evolution.served_max_drop_points == 5
    assert evolution.served_drop_points == pytest.approx(-1.31)  # 0.5968 - 0.6099, in points


def test_v1_guard_comes_from_the_drift_report_not_from_the_config(project_v2):
    evolution = app_reports.load_evolution(_served(project_v2), "minilm_linear")

    assert evolution.v1_max_drop_points == 4.0  # drift report; the config says 5
    assert evolution.v1_observed_drop_points == 8.7188


def test_out_of_space_rates_come_from_the_v1_and_v2_files_of_the_four_models(project_v2):
    rows = app_reports.load_out_of_space(_served(project_v2))

    assert [r.model for r in rows] == ["naive", "tfidf_linear", "minilm_linear", "distilbert"]
    for row in rows:
        assert row.n_questions == 254
        assert row.v1.rate == FP_V1[row.model] and row.v2.rate == FP_V2[row.model]
        assert row.v2.ci95 == pytest.approx((FP_V2[row.model] - 0.05, FP_V2[row.model] + 0.05))


def test_out_of_space_is_empty_in_v1(tmp_path):
    assert app_reports.load_out_of_space(app_reports.legacy_reports(tmp_path)) == []


def test_evolution_with_missing_files_keeps_what_exists(project_v2):
    (project_v2 / "reports" / "drift_recent.json").unlink()
    (project_v2 / "reports" / "v2" / "metrics" / "minilm_linear_test_v1.json").unlink()

    evolution = app_reports.load_evolution(_served(project_v2), "minilm_linear")

    assert evolution is not None
    assert evolution.v2_on_v1_test is None and evolution.v1_observed_drop_points is None
    assert evolution.served_drop_points is None and evolution.served_max_drop_points == 5
    assert evolution.v1_on_recent is not None and evolution.v2_on_recent is not None


def test_evolution_is_absent_in_v1_and_without_any_report(project_v2, tmp_path):
    assert app_reports.load_evolution(app_reports.legacy_reports(tmp_path), "naive") is None
    for path in (project_v2 / "reports").rglob("*.json"):
        if path.name != VAL_METRICS_FILE:
            path.unlink()
    assert app_reports.load_evolution(_served(project_v2), "minilm_linear") is None


def test_real_v2_reports_are_the_served_generation(monkeypatch):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(REPO_ROOT / "configs" / "config_v2.yaml"))

    served = app_reports.served_reports_from_env()
    comparison = load_comparison(served)

    assert served.metrics_dir == REPO_ROOT / "reports" / "v2" / "metrics"
    assert comparison.generation == "v2" and comparison.split == "test_recent"
    assert [m.model for m in comparison.models][0] == RECOMMENDED_MODEL
    assert comparison.models[0].micro_f1 == pytest.approx(0.6099, abs=5e-5)
    assert comparison.similarity is None
    assert app_reports.load_evolution(served, RECOMMENDED_MODEL) is not None


# --- threshold curve (issue #42) -----------------------------------------------------------------


def _curve_served(tmp_path, content: str | None):
    path = tmp_path / "curve.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    return app_reports.ServedReports(
        generation="v2",
        root=tmp_path,
        metrics_dir=tmp_path,
        val_metrics=tmp_path / "v.json",
        similarity_report=tmp_path / "s.json",
        threshold_curve=path,
    )


def test_the_curve_is_read_as_one_row_per_model_and_threshold(tmp_path):
    document = {
        "schema_version": 1,
        "n_labelled": 10,
        "n_out_of_space": 4,
        "models": {
            "a": {
                "points": [
                    {"threshold": 0.1, "micro_f1_labelled": 0.5, "out_of_space_rate": 0.9},
                    {"threshold": 0.2, "micro_f1_labelled": 0.6, "out_of_space_rate": 0.8},
                ]
            }
        },
    }
    curve = app_reports.load_threshold_curve(_curve_served(tmp_path, json.dumps(document)))

    assert curve is not None and (curve.n_labelled, curve.n_out_of_space) == (10, 4)
    assert curve.points.to_dict("list") == {
        "Modèle": ["a", "a"],
        "Seuil global": [0.1, 0.2],
        "micro-F1 Val (étiquetées)": [0.5, 0.6],
        "Faux positifs hors vocabulaire": [0.9, 0.8],
    }


@pytest.mark.parametrize(
    "content", [None, "{broken", "[]", '{"schema_version": 2}', '{"schema_version": 1}']
)
def test_a_missing_or_invalid_curve_is_none(tmp_path, content):
    assert app_reports.load_threshold_curve(_curve_served(tmp_path, content)) is None


def test_v1_reports_have_no_curve(tmp_path):
    assert app_reports.load_threshold_curve(app_reports.legacy_reports(tmp_path)) is None
