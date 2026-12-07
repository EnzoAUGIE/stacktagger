"""Non-regression for #24: evaluation with MLflow enabled on tags such as ``c#``, ``c++``, ``.net``.

Per-tag scores must go to a JSON artifact, never to MLflow metrics. The backend is a SQLite store
under ``tmp_path``.

The evaluated split is the test split of the MINI FAKE PROJECT built from
``tests/fixtures/mini_posts.csv`` (``tmp_project``), never the real test set.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pytest

from stacktagger import evaluate as evaluate_module
from stacktagger.config import Config
from stacktagger.data.load import load_split
from stacktagger.data.make_dataset import build_dataset
from stacktagger.models import registry
from stacktagger.tracking import tracking_uri
from stacktagger.train import train_model
from tests.integration.test_train_mlflow import FAKE, _real_model_or_skip

PER_TAG_ARTIFACT = "test_classification_per_tag_f1.json"


@pytest.mark.parametrize("backend", ["fake", "naive"])
def test_evaluate_with_mlflow_enabled_logs_per_tag_f1_as_artifact(
    backend: str, tmp_project: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if backend == "fake":
        monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", FAKE)
    else:
        _real_model_or_skip("naive")
    build_dataset(tmp_project)
    train_model("naive", tmp_project)  # MLflow disabled: only the eval run is inspected

    cfg = tmp_project.model_copy(
        update={"mlflow": tmp_project.mlflow.model_copy(update={"enabled": True})}
    )
    assert cfg.evaluation.split == "test"
    labels = load_split(cfg, "test").labels  # mini fake project, not the real test set
    assert {"c#", "c++", ".net"} <= set(labels)  # the scenario that broke MLflow
    monkeypatch.setattr(evaluate_module, "load_config", lambda: cfg)
    monkeypatch.setattr(evaluate_module, "setup_logging", lambda: None)

    assert evaluate_module.main(["--model", "naive"]) == 0

    result = json.loads((cfg.paths.metrics_dir / "naive.json").read_text(encoding="utf-8"))
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(cfg))
    run = client.get_run(result["mlflow_run_id"])
    assert run.info.status == "FINISHED"

    metrics = run.data.metrics
    assert "test.classification.micro_f1" in metrics, sorted(metrics)
    assert "test.ranking.precision_at_1" in metrics, sorted(metrics)
    assert not any("per_tag" in name for name in metrics), sorted(metrics)

    downloads = tmp_path / "downloads"
    downloads.mkdir()
    artifact_dir = Path(client.download_artifacts(run.info.run_id, "", dst_path=str(downloads)))
    per_tag = json.loads((artifact_dir / PER_TAG_ARTIFACT).read_text(encoding="utf-8"))
    assert set(per_tag) == set(labels)
    assert per_tag == result["classification"]["per_tag_f1"]
