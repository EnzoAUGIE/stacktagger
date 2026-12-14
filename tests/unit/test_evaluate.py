"""Unified evaluation: JSON schema (ARCH §9), file output, CLI behaviour."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from stacktagger import evaluate as evaluate_module
from stacktagger.data.load import SplitData
from stacktagger.data.make_dataset import build_dataset
from stacktagger.evaluate import evaluate_model, main, write_metrics
from stacktagger.models import registry
from stacktagger.train import train_model
from tests.fixtures.fake_models import KeywordModel

FAKE = "tests.fixtures.fake_models:KeywordModel"
LABELS = ["c#", "python", "java"]


@pytest.fixture
def keyword_data() -> SplitData:
    """200 questions; the title mentions the true tags, except for ~20 % (noise)."""
    rng = np.random.default_rng(0)
    Y = (rng.random((200, 3)) < 0.35).astype(np.int8)
    titles = []
    for row in Y:
        mentioned = [t for t, y in zip(LABELS, row, strict=True) if y and rng.random() < 0.8]
        titles.append("how to " + " ".join(mentioned))
    return SplitData(np.arange(200), titles, Y, LABELS)


def test_metrics_json_schema(tmp_project, keyword_data, tmp_path):
    model_dir = tmp_path / "models" / "keyword"
    model = KeywordModel(LABELS, {}, 0)
    model.save(model_dir)
    (model_dir / "train_meta.json").write_text(
        json.dumps({"train_time_s": 1.5, "train_device": "cpu"}), encoding="utf-8"
    )

    result = evaluate_model(model, keyword_data, tmp_project, model_dir)

    assert list(result) == [
        "schema_version", "model", "split", "generated_at", "git_commit", "n_samples",
        "labels", "classification", "ranking", "robustness", "ops", "thresholds",
        "mlflow_run_id", "extra",
    ]  # fmt: skip
    assert result["schema_version"] == 1
    assert result["model"] == "keyword"
    assert result["split"] == tmp_project.evaluation.split
    assert result["generated_at"].endswith("Z")
    assert result["git_commit"] is None or isinstance(result["git_commit"], str)
    assert result["n_samples"] == 200
    assert result["labels"] == LABELS

    classification = result["classification"]
    assert set(classification) == {
        "micro_f1", "macro_f1", "samples_f1", "hamming_loss", "per_tag_f1",
    }  # fmt: skip
    assert len(classification["per_tag_f1"]) == len(LABELS)
    assert set(result["ranking"]) == {"precision_at_1", "precision_at_3", "recall_at_3", "lrap"}

    robustness = result["robustness"]
    low, high = robustness["micro_f1_ci95"]
    assert low <= classification["micro_f1"] <= high
    assert robustness["n_resamples"] == tmp_project.evaluation.bootstrap.n_resamples
    assert robustness["confidence"] == tmp_project.evaluation.bootstrap.confidence

    ops = result["ops"]
    for key in ("single", "batch_32"):
        assert 0 <= ops["latency_ms"][key]["p50"] <= ops["latency_ms"][key]["p95"]
    assert ops["latency_device"] == "cpu"
    assert ops["model_size_mb"] > 0
    assert ops["train_time_s"] == 1.5
    assert ops["train_device"] == "cpu"
    assert result["thresholds"] == dict.fromkeys(LABELS, 0.5)
    assert result["mlflow_run_id"] is None
    assert result["extra"] == {}
    json.dumps(result)  # fully serializable


def test_ops_train_fields_are_null_without_train_meta(tmp_project, keyword_data, tmp_path):
    model = KeywordModel(LABELS, {}, 0)
    model.save(tmp_path / "m")
    ops = evaluate_model(model, keyword_data, tmp_project, tmp_path / "m")["ops"]
    assert ops["train_time_s"] is None and ops["train_device"] is None


def test_evaluation_is_deterministic_apart_from_timing(tmp_project, keyword_data, tmp_path):
    model = KeywordModel(LABELS, {}, 0)
    model.save(tmp_path / "m")
    a = evaluate_model(model, keyword_data, tmp_project, tmp_path / "m")
    b = evaluate_model(model, keyword_data, tmp_project, tmp_path / "m")
    for key in ("classification", "ranking", "robustness"):
        assert a[key] == b[key]


def test_write_metrics_creates_parent_and_keeps_key_order(tmp_path):
    path = tmp_path / "reports" / "metrics" / "m.json"
    write_metrics({"b": 1, "a": 2}, path)
    assert list(json.loads(path.read_text(encoding="utf-8"))) == ["b", "a"]


@pytest.fixture
def trained_project(tmp_project, monkeypatch):
    build_dataset(tmp_project)
    monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", FAKE)
    monkeypatch.setattr(evaluate_module, "load_config", lambda: tmp_project)
    monkeypatch.setattr(evaluate_module, "setup_logging", lambda: None)
    return tmp_project


def test_main_without_trained_models_warns_and_exits_zero(trained_project, caplog):
    with caplog.at_level(logging.WARNING):
        assert main([]) == 0
    assert "No trained model" in caplog.text
    assert not trained_project.paths.metrics_dir.exists()


def test_main_evaluates_trained_models_into_metrics_dir(trained_project):
    train_model("naive", trained_project)
    assert main([]) == 0
    written = json.loads((trained_project.paths.metrics_dir / "naive.json").read_text("utf-8"))
    assert written["model"] == "naive"
    assert written["split"] == "test"
    assert written["ops"]["train_device"] == "cpu"


def test_main_split_option_overrides_config(trained_project):
    train_model("naive", trained_project)
    assert main(["--model", "naive", "--split", "val"]) == 0
    written = json.loads((trained_project.paths.metrics_dir / "naive.json").read_text("utf-8"))
    assert written["split"] == "val"


def test_main_explicit_model_that_is_not_trained_fails(trained_project, caplog):
    assert main(["--model", "naive"]) != 0
    assert "make train-baseline" in caplog.text


def test_evaluate_model_rejects_model_whose_labels_differ_from_the_data(
    tmp_project, keyword_data, tmp_path
):
    # Same length, different order: columns of predict_proba would be silently misaligned.
    model = KeywordModel(["python", "c#", "java"], {}, 0)
    with pytest.raises(ValueError, match="labels"):
        evaluate_model(model, keyword_data, tmp_project, tmp_path / "models" / "keyword")


def test_model_size_excludes_the_training_checkpoints(tmp_project, keyword_data):
    model_dir = tmp_project.paths.models_dir / "keyword"
    KeywordModel(LABELS, {}, 0).save(model_dir)
    before = evaluate_model(KeywordModel(LABELS, {}, 0), keyword_data, tmp_project, model_dir)

    nested = model_dir / "checkpoints" / "seed-1"
    nested.mkdir(parents=True)
    (nested / "e0001.last.safetensors").write_bytes(b"\0" * 2_000_000)
    object.__setattr__(tmp_project.paths, "distilbert_checkpoints", model_dir / "checkpoints")

    after = evaluate_model(KeywordModel(LABELS, {}, 0), keyword_data, tmp_project, model_dir)
    assert after["ops"]["model_size_mb"] == before["ops"]["model_size_mb"]
