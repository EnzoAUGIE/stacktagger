"""MLflow helpers: no-op when disabled, flattened numeric metrics when enabled."""

from __future__ import annotations

import re

import mlflow
import pytest

from stacktagger.tracking import (
    log_dict,
    log_metrics,
    log_params,
    log_split_metrics,
    mlflow_run,
    sanitize_key,
    tracking_uri,
)


def test_disabled_tracking_yields_none_and_creates_no_mlruns(tmp_project):
    with mlflow_run(tmp_project, "train-x") as run:
        assert run is None
        log_params(run, {"a": 1})  # tolerated
        log_metrics(run, {"a": 1.0})
    assert not tmp_project.paths.mlruns.exists()


@pytest.fixture
def enabled_project(tmp_project):
    return tmp_project.model_copy(
        update={"mlflow": tmp_project.mlflow.model_copy(update={"enabled": True})}
    )


def test_enabled_tracking_logs_flattened_numeric_metrics(enabled_project):
    cfg = enabled_project
    with mlflow_run(cfg, "train-x", tags={"model": "x"}) as run:
        assert run is not None
        log_metrics(run, {"val": {"micro_f1": 0.5, "n": 3}, "note": "text", "flag": True})
        log_params(run, {"seed": 42, "models": {"lr": 0.1}})
        run_id = run.info.run_id

    client = mlflow.MlflowClient(tracking_uri=tracking_uri(cfg))
    experiment = client.get_experiment_by_name(cfg.mlflow.experiment)
    assert experiment is not None
    data = client.get_run(run_id).data
    assert data.metrics == {"val.micro_f1": 0.5, "val.n": 3.0}
    assert data.params == {"seed": "42", "models.lr": "0.1"}
    assert data.tags["model"] == "x"
    assert client.get_run(run_id).info.run_name == "train-x"


def test_main_prints_the_tracking_uri_derived_from_the_config(tmp_project, monkeypatch, capsys):
    from stacktagger.tracking import main

    monkeypatch.setenv("STACKTAGGER_CONFIG", str(tmp_project.root / "configs" / "config.yaml"))
    assert main() == 0
    assert capsys.readouterr().out.strip() == tracking_uri(tmp_project)


def test_makefile_does_not_hardcode_the_mlflow_store_path():
    from pathlib import Path

    makefile = (Path(__file__).resolve().parents[2] / "Makefile").read_text(encoding="utf-8")
    assert "mlflow.db" not in makefile
    assert "stacktagger.tracking" in makefile


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("c#", "c_sharp"),
        ("c++", "c_plus_plus"),
        (".net", ".net"),
        ("asp.net-mvc", "asp.net-mvc"),
        ("val.classification.micro_f1", "val.classification.micro_f1"),
        ("a b/c", "a b/c"),
        ("f#:x?", "f_sharp_x_"),
    ],
)
def test_sanitize_key_maps_invalid_characters(raw, expected):
    assert sanitize_key(raw) == expected


@pytest.mark.parametrize("raw", ["c#", "c++", ".net", "asp.net-mvc", "objective-c", "f#:x?"])
def test_sanitize_key_is_idempotent(raw):
    assert sanitize_key(sanitize_key(raw)) == sanitize_key(raw)


def test_sanitized_tag_names_do_not_collide():
    tags = ["c", "c#", "c++", "c+", ".net", "asp.net-mvc", "objective-c"]
    assert len({sanitize_key(tag) for tag in tags}) == len(tags)


def test_log_metrics_sanitizes_names(enabled_project):
    cfg = enabled_project
    with mlflow_run(cfg, "train-x") as run:
        log_metrics(run, {"f1": {"c#": 0.25, "c++": 0.5, ".net": 1.0}})
        run_id = run.info.run_id

    metrics = mlflow.MlflowClient(tracking_uri=tracking_uri(cfg)).get_run(run_id).data.metrics
    assert metrics == {"f1.c_sharp": 0.25, "f1.c_plus_plus": 0.5, "f1..net": 1.0}


def test_log_params_sanitizes_names(enabled_project):
    cfg = enabled_project
    with mlflow_run(cfg, "train-x") as run:
        log_params(run, {"weights": {"c#": 2}})
        run_id = run.info.run_id

    params = mlflow.MlflowClient(tracking_uri=tracking_uri(cfg)).get_run(run_id).data.params
    assert params == {"weights.c_sharp": "2"}


@pytest.mark.parametrize("log", [log_metrics, log_params])
def test_colliding_sanitized_names_raise_before_logging(enabled_project, log):
    expected = re.escape("'c_sharp' <- ['c#', 'c_sharp']")
    with mlflow_run(enabled_project, "train-x") as run, pytest.raises(ValueError, match=expected):
        log(run, {"c#": 1.0, "c_sharp": 2.0})


def test_collision_check_tolerates_a_disabled_run():
    log_metrics(None, {"c#": 1.0, "c_sharp": 2.0})


def test_log_dict_writes_json_artifact_with_original_keys(enabled_project):
    cfg = enabled_project
    with mlflow_run(cfg, "train-x") as run:
        log_dict(run, {"c#": 0.25, "c++": 0.5}, "val_per_tag_f1.json")
        run_id = run.info.run_id

    loaded = mlflow.artifacts.load_dict(
        mlflow.MlflowClient(tracking_uri=tracking_uri(cfg)).get_run(run_id).info.artifact_uri
        + "/val_per_tag_f1.json"
    )
    assert loaded == {"c#": 0.25, "c++": 0.5}
    log_dict(None, {"a": 1}, "ignored.json")  # tolerated when disabled


def _run_metrics_and_artifacts(cfg, run_id):
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(cfg))
    run = client.get_run(run_id)
    artifacts = {info.path for info in client.list_artifacts(run_id)}
    return run.data.metrics, artifacts, run.info.artifact_uri


def test_log_split_metrics_logs_top_level_scalars_as_is(enabled_project):
    cfg = enabled_project
    with mlflow_run(cfg, "train-x") as run:
        log_split_metrics(
            run, {"best_epoch": 3, "train_time_s": 1.5, "ranking": {"precision_at_1": 0.7}}, "val"
        )
        run_id = run.info.run_id

    metrics, artifacts, _ = _run_metrics_and_artifacts(cfg, run_id)
    assert metrics == {
        "val.best_epoch": 3.0,
        "val.train_time_s": 1.5,
        "val.ranking.precision_at_1": 0.7,
    }
    assert artifacts == set()


def test_log_split_metrics_sends_nested_per_tag_entries_to_json_artifacts(enabled_project):
    cfg = enabled_project
    metrics_in = {
        "classification": {"micro_f1": 0.5, "per_tag_f1": {"c#": 0.25, "c++": 0.5}},
        "seeds": {"42": {"micro_f1": 0.4, "per_tag_f1": {".net": 1.0}}},
    }
    with mlflow_run(cfg, "train-x") as run:
        log_split_metrics(run, metrics_in, "val")
        run_id = run.info.run_id

    metrics, artifacts, uri = _run_metrics_and_artifacts(cfg, run_id)
    assert metrics == {"val.classification.micro_f1": 0.5, "val.seeds.42.micro_f1": 0.4}
    assert artifacts == {"val_classification_per_tag_f1.json", "val_seeds_42_per_tag_f1.json"}
    assert mlflow.artifacts.load_dict(f"{uri}/val_classification_per_tag_f1.json") == {
        "c#": 0.25,
        "c++": 0.5,
    }
    assert mlflow.artifacts.load_dict(f"{uri}/val_seeds_42_per_tag_f1.json") == {".net": 1.0}


def test_log_split_metrics_keeps_same_named_per_tag_entries_of_two_groups(enabled_project):
    cfg = enabled_project
    metrics_in = {
        "classification": {"per_tag_f1": {"c#": 0.25}},
        "calibration": {"per_tag_f1": {"c#": 0.75}},
    }
    with mlflow_run(cfg, "eval-x") as run:
        log_split_metrics(run, metrics_in, "test")
        run_id = run.info.run_id

    metrics, artifacts, uri = _run_metrics_and_artifacts(cfg, run_id)
    assert metrics == {}
    assert artifacts == {"test_classification_per_tag_f1.json", "test_calibration_per_tag_f1.json"}
    assert mlflow.artifacts.load_dict(f"{uri}/test_classification_per_tag_f1.json") == {"c#": 0.25}
    assert mlflow.artifacts.load_dict(f"{uri}/test_calibration_per_tag_f1.json") == {"c#": 0.75}


def test_log_split_metrics_tolerates_a_disabled_run():
    log_split_metrics(None, {"best_epoch": 1, "classification": {"per_tag_f1": {"c#": 1.0}}}, "val")
