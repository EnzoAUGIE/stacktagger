"""Tests for the centralised configuration (seam: load_config)."""

import os
import random
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from stacktagger.config import Config, load_config, set_global_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_CONFIG = REPO_ROOT / "configs" / "config.yaml"


def _write_project_config(root: Path, **overrides) -> Path:
    """Copy the real config into root/configs/ with top-level overrides."""
    raw = yaml.safe_load(REAL_CONFIG.read_text())
    raw.update(overrides)
    target = root / "configs" / "config.yaml"
    target.parent.mkdir(parents=True)
    target.write_text(yaml.safe_dump(raw))
    return target


def test_real_config_loads_with_absolute_existing_raw_csv():
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.seed == 42
    assert cfg.labels.top_k == 30
    assert cfg.paths.raw_csv.is_absolute()
    assert cfg.paths.raw_csv.exists()


def test_real_config_declares_the_four_models():
    cfg = load_config(REAL_CONFIG)
    assert {"naive", "tfidf_linear", "minilm_linear", "distilbert"} <= set(cfg.models)


def test_paths_are_resolved_under_the_project_root(tmp_path):
    path = _write_project_config(tmp_path)
    cfg = load_config(path)
    assert cfg.root == tmp_path
    assert cfg.paths.splits == tmp_path / "data/processed/splits.json"
    assert cfg.paths.models_dir == tmp_path / "models"


def test_split_ratios_not_summing_to_one_raise_validation_error(tmp_path):
    raw = yaml.safe_load(REAL_CONFIG.read_text())
    path = _write_project_config(tmp_path, split={**raw["split"], "train": 0.8})
    with pytest.raises(ValidationError):
        load_config(path)


def test_config_path_from_environment_variable(tmp_path, monkeypatch):
    path = _write_project_config(tmp_path, seed=7)
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(path))
    assert load_config().seed == 7


def test_explicit_path_wins_over_environment_variable(tmp_path, monkeypatch):
    path = _write_project_config(tmp_path, seed=7)
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(path))
    assert load_config(REAL_CONFIG).seed == 42


def test_config_is_frozen():
    cfg = load_config(REAL_CONFIG)
    with pytest.raises(ValidationError):
        cfg.seed = 1


def test_set_global_seed_makes_numpy_and_random_reproducible():
    set_global_seed(123)
    first = (np.random.rand(), random.random())
    set_global_seed(123)
    second = (np.random.rand(), random.random())
    assert first == second
    assert os.environ["PYTHONHASHSEED"] == "123"


def test_every_registered_model_has_a_config_section(real_config):
    from stacktagger.models.registry import available_models

    assert set(real_config.models) == set(available_models())


def test_serving_and_similarity_paths_are_resolved_under_the_root(tmp_path):
    cfg = load_config(_write_project_config(tmp_path))
    assert cfg.paths.similarity_index == tmp_path / "models/similarity_index"
    assert cfg.paths.similarity_report == tmp_path / "reports/similarity.json"
    assert cfg.paths.val_metrics == tmp_path / "reports/val_metrics.json"
    assert cfg.paths.serving == tmp_path / "configs/serving.yaml"


def test_report_input_paths_are_resolved_under_the_root(tmp_path):
    cfg = load_config(_write_project_config(tmp_path))
    assert cfg.paths.error_analysis == tmp_path / "reports/error_analysis.json"
    assert cfg.paths.distilbert_experiments == tmp_path / "reports/distilbert_experiments.json"


def test_search_section_only_holds_k_the_encoder_comes_from_minilm_linear(real_config):
    assert real_config.search.k == 5
    assert set(type(real_config.search).model_fields) == {"k"}
    assert real_config.models["minilm_linear"]["encoder"]


def test_distilbert_checkpoints_live_under_the_shipped_model_dir(tmp_path):
    cfg = load_config(_write_project_config(tmp_path))
    assert cfg.paths.distilbert_checkpoints == tmp_path / "models/distilbert/checkpoints"


def _write_config(tmp_path, **encoder_overrides):
    raw = yaml.safe_load(REAL_CONFIG.read_text(encoding="utf-8"))
    raw["encoder"]["onnx"].update(encoder_overrides)
    path = tmp_path / "configs" / "config.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_encoder_backend_defaults_to_torch(monkeypatch):
    monkeypatch.delenv("STACKTAGGER_ENCODER_BACKEND", raising=False)
    cfg = load_config(REAL_CONFIG)
    assert cfg.encoder.backend == "torch"
    assert cfg.encoder.onnx.file in {"model.onnx", "model_int8.onnx"}
    assert cfg.encoder.onnx.intra_op_threads == 1
    assert cfg.encoder.onnx.max_micro_f1_delta == 0.002
    assert cfg.paths.onnx_parity == cfg.root / "reports" / "onnx_parity.json"


@pytest.mark.parametrize(
    ("value", "expected"), [("onnx", "onnx"), ("torch", "torch"), ("", "torch")]
)
def test_encoder_backend_is_overridden_by_the_environment(monkeypatch, value, expected):
    monkeypatch.setenv("STACKTAGGER_ENCODER_BACKEND", value)
    assert load_config(REAL_CONFIG).encoder.backend == expected


def test_invalid_encoder_backend_in_the_environment_is_rejected(monkeypatch):
    monkeypatch.setenv("STACKTAGGER_ENCODER_BACKEND", "tensorflow")
    with pytest.raises(ValueError, match="backend"):
        load_config(REAL_CONFIG)


@pytest.mark.parametrize(
    "override",
    [
        {"intra_op_threads": 0},
        {"max_batch_tokens": 0},
        {"max_micro_f1_delta": 0},
        {"opset": 0},
        {"unknown": 1},
    ],
)
def test_invalid_onnx_settings_are_rejected(tmp_path, override):
    with pytest.raises(ValueError):
        load_config(_write_config(tmp_path, **override))


def test_recent_dataset_paths_are_resolved_under_the_root(tmp_path):
    cfg = load_config(_write_project_config(tmp_path))
    assert cfg.paths.recent_csv == tmp_path / "data/raw/stackoverflow_questions.csv"
    assert cfg.paths.drift_report == tmp_path / "reports/drift_recent.json"
    assert cfg.paths.drift_report_md == tmp_path / "reports/drift_recent.md"
    assert cfg.paths.eda_findings == tmp_path / "docs/EDA_FINDINGS.md"
    assert cfg.paths.config_v2 == tmp_path / "configs/config_v2.yaml"


def test_real_config_declares_the_drift_section():
    drift = load_config(REAL_CONFIG).drift
    assert drift is not None
    assert drift.n_emerging_tags == 20
    assert drift.max_micro_f1_drop_points == 4
    assert drift.guarded_generation == "v1"


def _drift_override(**changes):
    raw = yaml.safe_load(REAL_CONFIG.read_text())
    return {**raw["drift"], **changes}


@pytest.mark.parametrize(
    "changes",
    [
        {"n_emerging_tags": 0},
        {"max_micro_f1_drop_points": -1.0},
        {"max_micro_f1_drop_points": 0},
        {"guarded_generation": "v3"},
    ],
)
def test_invalid_drift_settings_are_rejected(tmp_path, changes):
    path = _write_project_config(tmp_path, drift=_drift_override(**changes))
    with pytest.raises(ValidationError):
        load_config(path)


def test_positive_drift_threshold_is_accepted(tmp_path):
    path = _write_project_config(tmp_path, drift=_drift_override(max_micro_f1_drop_points=3))
    assert load_config(path).drift.max_micro_f1_drop_points == 3


def test_config_without_drift_section_stays_valid(tmp_path):
    raw = yaml.safe_load(REAL_CONFIG.read_text())
    del raw["drift"]
    for key in ("recent_csv", "drift_report", "drift_report_md", "eda_findings", "config_v2"):
        del raw["paths"][key]
    target = tmp_path / "configs" / "config.yaml"
    target.parent.mkdir(parents=True)
    target.write_text(yaml.safe_dump(raw))
    cfg = load_config(target)
    assert cfg.drift is None
    assert cfg.paths.recent_csv is None
    assert cfg.paths.config_v2 is None
