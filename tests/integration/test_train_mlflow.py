"""Non-regression for #24: training with MLflow enabled on tags such as ``c#``, ``c++``, ``.net``.

MLflow rejects metric names containing ``#`` or ``+``; per-tag scores must go to a JSON artifact
and every remaining metric name must be valid. The backend is a SQLite store under ``tmp_path``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import mlflow
import pytest

from stacktagger.config import Config
from stacktagger.data.load import load_split
from stacktagger.data.make_dataset import build_dataset
from stacktagger.models import registry
from stacktagger.models.registry import ModelUnavailableError, get_model_class
from stacktagger.tracking import tracking_uri
from stacktagger.train import train_model

FAKE = "tests.fixtures.fake_models:ConstantModel"
VALID_METRIC_NAME = re.compile(r"^[A-Za-z0-9_\-./ ]+$")
PER_TAG_ARTIFACT = "val_classification_per_tag_f1.json"


def _real_model_or_skip(name: str) -> None:
    """Skip only while the model's own module is not delivered yet; fail on any other error."""
    try:
        get_model_class(name)
    except ModelUnavailableError as exc:
        cause = exc.__cause__
        module_name = registry.MODEL_REGISTRY[name].partition(":")[0]
        if isinstance(cause, ModuleNotFoundError) and cause.name == module_name:
            pytest.skip(f"{name} not available yet: {exc}")
        raise


@pytest.fixture
def mlflow_project(tmp_project: Config) -> Config:
    cfg = tmp_project.model_copy(
        update={"mlflow": tmp_project.mlflow.model_copy(update={"enabled": True})}
    )
    build_dataset(cfg)
    return cfg


@pytest.mark.parametrize("backend", ["fake", "naive"])
def test_train_with_mlflow_enabled_handles_special_character_tags(
    backend: str, mlflow_project: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = mlflow_project
    if backend == "fake":
        monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", FAKE)
    else:
        _real_model_or_skip("naive")
    labels = load_split(cfg, "train").labels
    assert {"c#", "c++", ".net"} <= set(labels)  # the scenario that broke MLflow

    meta = train_model("naive", cfg)

    client = mlflow.MlflowClient(tracking_uri=tracking_uri(cfg))
    run = client.get_run(meta["mlflow_run_id"])
    assert run.info.status == "FINISHED"

    metrics = run.data.metrics
    assert all(VALID_METRIC_NAME.match(name) for name in metrics), sorted(metrics)
    for name in (
        "val.classification.micro_f1",
        "val.classification.macro_f1",
        "val.ranking.precision_at_1",
        "val.ranking.recall_at_3",
        "train_time_s",
    ):
        assert name in metrics, sorted(metrics)
    assert not any("per_tag_f1" in name for name in metrics)

    artifact_dir = Path(client.download_artifacts(run.info.run_id, "", dst_path=str(cfg.root)))
    per_tag = json.loads((artifact_dir / PER_TAG_ARTIFACT).read_text(encoding="utf-8"))
    assert set(per_tag) == set(labels)
    assert {"c#", "c++", ".net"} <= set(per_tag)
    assert per_tag == meta["val"]["classification"]["per_tag_f1"]


def test_run_artifacts_stay_under_the_configured_mlruns_dir(
    mlflow_project: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", FAKE)
    meta = train_model("naive", mlflow_project)

    client = mlflow.MlflowClient(tracking_uri=tracking_uri(mlflow_project))
    artifact_uri = client.get_run(meta["mlflow_run_id"]).info.artifact_uri
    mlruns = mlflow_project.paths.mlruns.resolve()
    assert artifact_uri.startswith(mlruns.as_uri()), artifact_uri
    assert list(mlruns.rglob(PER_TAG_ARTIFACT))


def test_train_meta_keeps_per_tag_f1_with_original_tag_names(
    mlflow_project: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", FAKE)
    meta = train_model("naive", mlflow_project)

    path = mlflow_project.paths.models_dir / "naive" / "train_meta.json"
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk == meta
    per_tag = on_disk["val"]["classification"]["per_tag_f1"]
    assert {"c#", "c++", ".net"} <= set(per_tag)
    assert not any("sharp" in tag or "plus" in tag for tag in per_tag)
    assert on_disk["mlflow_run_id"] is not None
