"""Edge cases of ``tracking.log_split_metrics`` (#24): what goes to metrics vs JSON artifacts."""

from __future__ import annotations

import copy
from typing import Any

import mlflow
import pytest

from stacktagger.config import Config
from stacktagger.tracking import log_split_metrics, mlflow_run, tracking_uri


@pytest.fixture
def enabled_project(tmp_project: Config) -> Config:
    return tmp_project.model_copy(
        update={"mlflow": tmp_project.mlflow.model_copy(update={"enabled": True})}
    )


def _log_and_read(
    cfg: Config, metrics: dict[str, Any], split: str, **kwargs: Any
) -> tuple[dict[str, float], dict[str, Any]]:
    """Log ``metrics`` in a fresh run; return its metrics and its artifacts loaded as dicts."""
    with mlflow_run(cfg, "edge") as run:
        log_split_metrics(run, metrics, split, **kwargs)
        run_id = run.info.run_id
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(cfg))
    info = client.get_run(run_id).info
    artifacts = {
        a.path: mlflow.artifacts.load_dict(f"{info.artifact_uri}/{a.path}")
        for a in client.list_artifacts(run_id)
    }
    return client.get_run(run_id).data.metrics, artifacts


def test_caller_metrics_are_left_untouched(enabled_project: Config) -> None:
    # evaluate writes the result JSON with these very dicts: logging must not alter them.
    metrics = {
        "classification": {"micro_f1": 0.5, "per_tag_f1": {"c#": 0.25, ".net": 1.0}},
        "ranking": {"precision_at_1": 0.7},
    }
    before = copy.deepcopy(metrics)
    _log_and_read(enabled_project, metrics, "test")
    assert metrics == before


def test_top_level_per_tag_mapping_is_named_after_the_split_only(enabled_project: Config) -> None:
    metrics, artifacts = _log_and_read(
        enabled_project, {"per_tag_f1": {"c++": 0.5}, "micro_f1": 0.4}, "val"
    )
    assert metrics == {"val.micro_f1": 0.4}
    assert artifacts == {"val_per_tag_f1.json": {"c++": 0.5}}


def test_per_tag_prefixed_scalar_is_an_aggregate_not_an_artifact(enabled_project: Config) -> None:
    # Only mappings are indexed by tag; a scalar such as a tag count is an ordinary metric.
    metrics, artifacts = _log_and_read(
        enabled_project, {"classification": {"per_tag_count": 30}}, "val"
    )
    assert metrics == {"val.classification.per_tag_count": 30.0}
    assert artifacts == {}


def test_custom_prefix_selects_which_mappings_become_artifacts(enabled_project: Config) -> None:
    metrics, artifacts = _log_and_read(
        enabled_project,
        {"classification": {"by_tag_f1": {"c#": 0.25}, "support": {"all": 12}}},
        "test",
        per_tag_prefix="by_tag_",
    )
    assert metrics == {"test.classification.support.all": 12.0}
    assert artifacts == {"test_classification_by_tag_f1.json": {"c#": 0.25}}


def test_empty_metrics_log_nothing(enabled_project: Config) -> None:
    assert _log_and_read(enabled_project, {}, "val") == ({}, {})


def test_colliding_artifact_names_raise_before_logging_anything(enabled_project: Config) -> None:
    # ("x", "y", "per_tag_f1") and ("x_y", "per_tag_f1") both join to val_x_y_per_tag_f1.json:
    # the second artifact would silently overwrite the first.
    metrics = {
        "micro_f1": 0.5,
        "x": {"y": {"per_tag_f1": {"c#": 0.25}}},
        "x_y": {"per_tag_f1": {"c++": 0.75}},
    }
    with mlflow_run(enabled_project, "edge") as run:
        run_id = run.info.run_id
        with pytest.raises(ValueError, match=r"val_x_y_per_tag_f1\.json") as excinfo:
            log_split_metrics(run, metrics, "val")
    message = str(excinfo.value)
    assert "x.y.per_tag_f1" in message
    assert "x_y.per_tag_f1" in message
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(enabled_project))
    assert client.get_run(run_id).data.metrics == {}
    assert client.list_artifacts(run_id) == []
