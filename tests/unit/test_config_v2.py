"""Tests for the config inheritance and the v2 configuration (seam: load_config)."""

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from stacktagger.config import Config, load_base_config, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_CONFIG = REPO_ROOT / "configs" / "config.yaml"
V2_CONFIG = REPO_ROOT / "configs" / "config_v2.yaml"
GRID_ONLY_KEYS = ("tfidf_linear", "minilm_linear")


def _write(path: Path, raw: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _project(tmp_path: Path, child: dict, parent_edit=None) -> Path:
    """Copy of the real ``config.yaml`` as the parent, plus a ``child.yaml`` inheriting it."""
    raw = yaml.safe_load(V1_CONFIG.read_text(encoding="utf-8"))
    if parent_edit is not None:
        parent_edit(raw)
    _write(tmp_path / "configs" / "config.yaml", raw)
    return _write(tmp_path / "configs" / "child.yaml", {"inherits": "config.yaml", **child})


def test_child_is_merged_deeply_over_its_parent(tmp_path):
    child = _project(
        tmp_path,
        {
            "seed": 7,
            "paths": {"splits": "elsewhere/splits.json"},
            "models": {"minilm_linear": {"search": {"C": [0.3]}}},
        },
    )
    cfg = load_config(child)
    parent = load_config(tmp_path / "configs" / "config.yaml")
    assert cfg.seed == 7
    assert cfg.paths.splits == tmp_path / "elsewhere" / "splits.json"
    assert cfg.paths.dataset == parent.paths.dataset  # untouched sibling key survives
    assert cfg.models["minilm_linear"]["search"] == {"C": [0.3]}  # list replaced, not appended
    assert cfg.models["minilm_linear"]["encoder"] == parent.models["minilm_linear"]["encoder"]
    assert cfg.models["distilbert"] == parent.models["distilbert"]


def test_inherits_key_is_not_a_config_field_and_base_config_is_recorded(tmp_path):
    cfg = load_config(_project(tmp_path, {}))
    assert cfg.base_config == tmp_path / "configs" / "config.yaml"


def test_a_parent_that_inherits_is_refused(tmp_path):
    def edit(raw):
        raw["inherits"] = "grand.yaml"

    _write(tmp_path / "configs" / "grand.yaml", {"seed": 1})
    child = _project(tmp_path, {}, parent_edit=edit)
    with pytest.raises(ValueError, match="one level"):
        load_config(child)


def test_v2_config_loads_with_resolved_paths_and_base_config():
    cfg = load_config(V2_CONFIG)
    assert cfg.generation == "v2"
    assert cfg.base_config == V1_CONFIG
    assert cfg.paths.models_dir == REPO_ROOT / "models" / "v2"
    assert cfg.paths.dataset == REPO_ROOT / "data" / "processed" / "v2" / "dataset.parquet"
    assert cfg.paths.raw_csv == load_config(V1_CONFIG).paths.raw_csv
    for value in cfg.paths.model_dump().values():
        if value is not None:
            assert REPO_ROOT in Path(value).parents


def test_v1_config_has_no_base_and_is_generation_v1():
    cfg = load_config(V1_CONFIG)
    assert cfg.generation == "v1"
    assert cfg.base_config is None
    assert cfg.paths.split_report is None


def test_load_base_config_returns_the_v1_config():
    base = load_base_config(load_config(V2_CONFIG))
    assert base.generation == "v1"
    assert base.paths.models_dir == REPO_ROOT / "models"


def test_load_base_config_without_a_parent_raises():
    with pytest.raises(ValueError, match="no base"):
        load_base_config(load_config(V1_CONFIG))


def test_unknown_generation_is_refused(tmp_path):
    raw = yaml.safe_load(V1_CONFIG.read_text(encoding="utf-8"))
    raw["generation"] = "v3"
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path / "configs" / "config.yaml", raw))


def test_generation_must_match_the_models_directory_name(tmp_path):
    raw = yaml.safe_load(V1_CONFIG.read_text(encoding="utf-8"))
    raw["generation"] = "v2"  # models_dir is still ``models``
    with pytest.raises(ValidationError, match="models_dir"):
        load_config(_write(tmp_path / "configs" / "config.yaml", raw))


def test_hyperparameters_are_equal_to_v1_except_the_two_reduced_grids():
    v1, v2 = load_config(V1_CONFIG), load_config(V2_CONFIG)
    assert set(v1.models) == set(v2.models)
    for name in v1.models:
        expected = dict(v1.models[name])
        actual = dict(v2.models[name])
        if name in GRID_ONLY_KEYS:
            expected.pop("search")
            actual.pop("search")
        assert actual == expected, name


def test_every_v2_grid_value_belongs_to_the_v1_grid():
    v1, v2 = load_config(V1_CONFIG), load_config(V2_CONFIG)
    for name in GRID_ONLY_KEYS:
        for key, values in v2.models[name]["search"].items():
            assert len(values) == 1
            assert set(values) <= set(v1.models[name]["search"][key])


def test_v2_grids_are_the_candidates_retained_by_v1_when_available():
    v2 = load_config(V2_CONFIG)
    models_dir = load_config(V1_CONFIG).paths.models_dir
    tfidf = models_dir / "tfidf_linear" / "search_results.json"
    minilm = models_dir / "minilm_linear" / "minilm.json"
    if not (tfidf.is_file() and minilm.is_file()):
        pytest.skip("v1 models are gitignored and absent here")
    best = json.loads(tfidf.read_text(encoding="utf-8"))["best"]
    assert v2.models["tfidf_linear"]["search"] == {
        "classifiers": [best["classifier"]],
        "C": [best["C"]],
    }
    best = json.loads(minilm.read_text(encoding="utf-8"))["best"]
    assert v2.models["minilm_linear"]["search"] == {"C": [best["C"]]}


def test_experiment_differs_and_split_and_seed_are_inherited():
    v1, v2 = load_config(V1_CONFIG), load_config(V2_CONFIG)
    assert v2.mlflow.experiment == "stacktagger-v2" != v1.mlflow.experiment
    assert v2.split == v1.split
    assert v2.seed == v1.seed


def test_no_v2_output_path_equals_a_v1_path():
    v1, v2 = load_config(V1_CONFIG), load_config(V2_CONFIG)
    for key in (
        "models_dir",
        "metrics_dir",
        "comparison_report",
        "val_metrics",
        "splits",
        "dataset",
        "labels",
        "embeddings",
        "onnx_parity",
        "figures_dir",
        "similarity_index",
        "similarity_report",
        "distilbert_checkpoints",
    ):
        assert getattr(v2.paths, key) != getattr(v1.paths, key), key


def test_inherited_input_paths_stay_equal_to_v1():
    v1, v2 = load_config(V1_CONFIG), load_config(V2_CONFIG)
    for key in ("raw_csv", "recent_csv", "drift_report", "serving"):
        assert getattr(v2.paths, key) == getattr(v1.paths, key), key


def test_config_remains_a_config_instance():
    assert isinstance(load_config(V2_CONFIG), Config)
