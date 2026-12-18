"""Tests for the drift measure (seam: ``build_drift_report``, ``run_drift``, ``main``)."""

import json
import math

import numpy as np
import pytest

import stacktagger.drift as drift
from stacktagger.config import load_config
from stacktagger.drift import (
    DriftAlreadyMeasuredError,
    propose_max_drop,
    run_drift,
)
from tests.conftest import RECENT_LABELS, RECENT_REFERENCE_MICRO_F1, recent_reference
from tests.fixtures.fake_models import KeywordModel


def _load_keyword(name, cfg):
    return KeywordModel(RECENT_LABELS, {}, 0)


@pytest.fixture
def report(recent_project):
    return run_drift(recent_project, load=_load_keyword)


def test_metrics_use_only_labelled_questions_and_the_label_space(report):
    # Hand computation, 4 labelled questions among 7 (see RECENT_CSV_ROWS):
    # alpha java {java}, beta php {php}, gamma python {python, java}, eta php {php}.
    recent = report["models"]["naive"]["recent"]
    assert report["dataset"]["n_labelled"] == 4
    assert recent["n_samples"] == 4
    assert recent["micro_f1"] == pytest.approx(8 / 9)
    assert recent["per_tag_support"] == {"java": 2, "php": 2, "python": 1, "ruby": 0}
    assert recent["per_tag_f1"]["java"] == pytest.approx(2 / 3)
    assert recent["per_tag_f1"]["php"] == pytest.approx(1.0)


def test_label_with_zero_support_has_null_f1_and_two_macro_readings(report):
    recent = report["models"]["naive"]["recent"]
    assert recent["per_tag_f1"]["ruby"] is None
    assert recent["n_present_labels"] == 3
    assert recent["macro_f1_all_labels"] == pytest.approx((2 / 3 + 1 + 1 + 0) / 4)
    assert recent["macro_f1_present_labels"] == pytest.approx((2 / 3 + 1 + 1) / 3)


def test_out_of_space_false_positives_match_a_hand_built_case(report):
    # Out of space: "delta rust" (no label word), "go java tutorial" (predicts java), "zeta".
    out = report["models"]["naive"]["out_of_space"]
    assert out["n_questions"] == 3
    assert out["rate_any_prediction"] == pytest.approx(1 / 3)
    assert out["mean_predicted_labels"] == pytest.approx(1 / 3)
    assert out["top_predicted_tags"] == [{"tag": "java", "n_questions": 1}]


def test_reference_block_is_the_sentinel_json_not_recomputed(report):
    for name, micro in RECENT_REFERENCE_MICRO_F1.items():
        ref = report["models"][name]["reference_v1_test"]
        expected = recent_reference(name, RECENT_LABELS)
        assert ref["micro_f1"] == micro
        assert ref["macro_f1"] == expected["classification"]["macro_f1"]
        assert ref["per_tag_f1"] == expected["classification"]["per_tag_f1"]
        assert ref["micro_f1_ci95"] == expected["robustness"]["micro_f1_ci95"]
        assert ref["source"] == f"reports/metrics/{name}.json"
        assert ref["git_commit"] == "abc1234"


def test_delta_is_recent_minus_reference_and_drop_in_points(report):
    section = report["models"]["minilm_linear"]
    assert section["delta"]["micro_f1"] == pytest.approx(8 / 9 - 0.9)
    assert section["delta"]["drop_points"] == pytest.approx(100 * (0.9 - 8 / 9))


def test_thresholds_are_not_modified(recent_project):
    model = KeywordModel(RECENT_LABELS, {}, 0)
    before = model.thresholds.copy()
    run_drift(recent_project, load=lambda name, cfg: model)
    assert np.array_equal(model.thresholds, before)


def test_bootstrap_uses_config_and_is_deterministic(recent_project):
    first = run_drift(recent_project, load=_load_keyword)
    recent_project.paths.drift_report.unlink()
    second = run_drift(recent_project, load=_load_keyword)
    ci = first["models"]["naive"]["recent"]
    assert ci["micro_f1_ci95"] == second["models"]["naive"]["recent"]["micro_f1_ci95"]
    assert ci["n_resamples"] == recent_project.evaluation.bootstrap.n_resamples
    assert ci["confidence"] == recent_project.evaluation.bootstrap.confidence
    assert first["protocol"]["bootstrap"]["seed"] == recent_project.seed


def test_dataset_counts_are_computed_by_the_code(report):
    dataset = report["dataset"]
    assert dataset["n_rows"] == dataset["n_questions"] == 7
    assert dataset["has_bom"] is True
    assert dataset["n_tag_assignments"] == 10
    assert dataset["n_distinct_tags"] == 7  # java json php python rust swiftui go
    assert dataset["n_distinct_tags_without_null"] == 7
    assert dataset["tags_per_question_hist"] == {"0": 1, "1": 2, "2": 4, "3": 0, "4": 0, "5": 0}
    assert dataset["n_tags_normalized"] == 2  # Java, JSON
    assert dataset["n_titles_common_with_historical"] == 0
    assert dataset["n_titles_common_with_historical_casefold"] == 1
    assert dataset["n_out_of_space"] == 3
    assert dataset["labels_per_question_hist"]["1"] == 3
    assert dataset["labels_per_question_hist"]["2"] == 1


def test_frequencies_disappeared_and_emerging_tags(report):
    freq = {row["tag"]: row for row in report["label_frequencies"]}
    assert freq["java"]["historical_count"] == 2
    assert freq["java"]["historical_share"] == pytest.approx(2 / 4)
    assert freq["java"]["recent_count"] == 2
    assert freq["java"]["recent_share"] == pytest.approx(2 / 7)
    assert freq["java"]["delta_share_points"] == pytest.approx(100 * (2 / 7 - 2 / 4))
    assert report["disappeared_labels"] == ["ruby"]
    emerging = {row["tag"]: row["recent_count"] for row in report["emerging_tags"]}
    assert emerging == {"rust": 2, "go": 1, "json": 1, "swiftui": 1}
    assert [row["tag"] for row in report["emerging_tags"]] == ["rust", "go", "json", "swiftui"]


def test_guard_proposes_x_for_the_serving_default(report):
    guard = report["guard"]
    section = report["models"]["minilm_linear"]
    h_v1 = 0.05
    low, high = section["recent"]["micro_f1_ci95"]
    h_recent = (high - low) / 2
    assert guard["model"] == "minilm_linear"
    assert guard["half_width_v1"] == pytest.approx(h_v1)
    assert guard["combined_half_width"] == pytest.approx(math.hypot(h_v1, h_recent))
    assert guard["proposed_max_drop_points"] == math.ceil(100 * math.hypot(h_v1, h_recent))
    assert guard["seed_std_val_distilbert"] == 0.0034
    assert set(guard["models"]) == set(RECENT_REFERENCE_MICRO_F1)


def test_propose_max_drop_known_values_and_ceiling():
    # sqrt(0.03^2 + 0.04^2) = 0.05 -> 5 points exactly (no spurious extra point).
    assert propose_max_drop((0.5, 0.56), (0.6, 0.68)) == 5.0
    # 100 * hypot(0.0301, 0.04) = 5.006... -> next whole point.
    assert propose_max_drop((0.0, 0.0602), (0.0, 0.08)) == 6.0


def test_propose_max_drop_is_symmetric():
    a, b = (0.4, 0.5), (0.6, 0.9)
    assert propose_max_drop(a, b) == propose_max_drop(b, a)


def test_run_drift_refuses_a_second_opening_without_reading_the_csv(recent_project, monkeypatch):
    run_drift(recent_project, load=_load_keyword)
    calls = []
    monkeypatch.setattr(drift, "load_recent", lambda path: calls.append(path))
    with pytest.raises(DriftAlreadyMeasuredError):
        run_drift(recent_project, load=_load_keyword)
    assert calls == []


def test_model_loading_failure_never_opens_the_recent_csv(recent_project, monkeypatch):
    calls = []
    monkeypatch.setattr(drift, "load_recent", lambda path: calls.append(path))

    def broken(name, cfg):
        raise FileNotFoundError("models/naive not found")

    with pytest.raises(FileNotFoundError):
        run_drift(recent_project, load=broken)
    assert calls == []
    assert not recent_project.paths.drift_report.exists()


def test_misaligned_model_labels_stop_before_the_csv(recent_project, monkeypatch):
    calls = []
    monkeypatch.setattr(drift, "load_recent", lambda path: calls.append(path))
    with pytest.raises(ValueError, match="labels"):
        run_drift(recent_project, load=lambda n, c: KeywordModel(["java"], {}, 0))
    assert calls == []


def test_reference_on_another_split_stops_before_the_csv(recent_project, monkeypatch):
    calls = []
    monkeypatch.setattr(drift, "load_recent", lambda path: calls.append(path))
    path = recent_project.paths.metrics_dir / "naive.json"
    payload = recent_reference("naive", RECENT_LABELS)
    payload["split"] = "val"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="test"):
        run_drift(recent_project, load=_load_keyword)
    assert calls == []


def test_nothing_is_logged_before_the_report_is_written(recent_project, caplog):
    seen_at_log = []

    class Spy(KeywordModel):
        def predict_proba(self, texts):
            seen_at_log.append(len(caplog.records))
            return super().predict_proba(texts)

    with caplog.at_level("INFO", logger="stacktagger.drift"):
        run_drift(recent_project, load=lambda n, c: Spy(RECENT_LABELS, {}, 0))
    assert not any(r.name == "stacktagger.drift" for r in caplog.records[: seen_at_log[0]])
    assert any("Drift naive" in r.getMessage() for r in caplog.records)


def test_report_is_valid_json_on_disk(report, recent_project):
    on_disk = json.loads(recent_project.paths.drift_report.read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(report))
    assert on_disk["schema_version"] == 1
    assert on_disk["protocol"]["single_opening"] is True
    assert len(on_disk["protocol"]["recent_csv_sha256"]) == 64


def test_build_drift_report_requires_the_drift_section(recent_project):
    cfg = recent_project.model_copy(update={"drift": None})
    with pytest.raises(ValueError, match="drift"):
        drift.build_drift_report(
            None, None, None, cfg, serving_default="x", seed_std=None,
            generated_at="", git_commit=None, recent_csv_sha256="",
        )  # fmt: skip


def test_main_returns_0_then_1(recent_project, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(recent_project.root / "configs" / "config.yaml"))
    monkeypatch.setattr(drift, "load_model", _load_keyword)
    monkeypatch.setattr(drift, "run_drift", _bind_fake_loader(drift.run_drift))
    assert drift.main() == 0
    assert drift.main() == 1
    assert load_config().paths.drift_report.exists()


def test_main_returns_1_when_a_model_is_missing(recent_project, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(recent_project.root / "configs" / "config.yaml"))
    assert drift.main() == 1  # no models/ directory in the temporary project
    assert not recent_project.paths.drift_report.exists()


def _bind_fake_loader(real_run):
    def run(cfg):
        return real_run(cfg, load=_load_keyword)

    return run
