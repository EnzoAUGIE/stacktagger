"""MLflow helpers: no-op when disabled, flattened numeric metrics when enabled."""

from __future__ import annotations

import mlflow
import pytest

from stacktagger.tracking import log_metrics, log_params, mlflow_run, tracking_uri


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
