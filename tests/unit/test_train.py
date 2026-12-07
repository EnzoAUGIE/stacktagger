"""Generic training: validation data only, ``train_meta.json``, clear errors."""

from __future__ import annotations

import json

import pytest

from stacktagger import train as train_module
from stacktagger.data.load import load_split
from stacktagger.data.make_dataset import build_dataset
from stacktagger.models import registry
from stacktagger.train import main, train_model

FAKE = "tests.fixtures.fake_models:ConstantModel"


@pytest.fixture
def project(tmp_project, monkeypatch):
    build_dataset(tmp_project)
    monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", FAKE)
    return tmp_project


def test_train_model_writes_artefacts_and_train_meta(project):
    meta = train_model("naive", project)

    model_dir = project.paths.models_dir / "naive"
    assert (model_dir / "labels_thresholds.json").exists()
    on_disk = json.loads((model_dir / "train_meta.json").read_text(encoding="utf-8"))
    assert on_disk == meta
    assert on_disk["model"] == "naive"
    assert on_disk["seed"] == project.seed
    assert on_disk["params"] == project.models["naive"]
    assert on_disk["n_train"] == len(load_split(project, "train").titles)
    assert on_disk["n_val"] == len(load_split(project, "val").titles)
    assert on_disk["train_device"] == "cpu"
    assert on_disk["train_time_s"] >= 0
    assert on_disk["mlflow_run_id"] is None  # MLflow disabled in tmp_project
    assert 0.0 <= on_disk["val"]["classification"]["micro_f1"] <= 1.0
    assert "lrap" in on_disk["val"]["ranking"]


def test_train_never_reads_the_test_split(project, monkeypatch):
    requested: list[str] = []
    real = train_module.load_split

    def spy(cfg, name):
        requested.append(name)
        return real(cfg, name)

    monkeypatch.setattr(train_module, "load_split", spy)
    train_model("naive", project)
    assert sorted(requested) == ["train", "val"]


def test_main_trains_every_requested_model(project, monkeypatch):
    monkeypatch.setattr(train_module, "load_config", lambda: project)
    monkeypatch.setattr(train_module, "setup_logging", lambda: None)  # keep caplog's handler
    assert main(["--model", "naive"]) == 0
    assert (project.paths.models_dir / "naive" / "train_meta.json").exists()


def test_main_exits_nonzero_with_clear_message_for_unavailable_model(project, monkeypatch, caplog):
    monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", "stacktagger.models.absent:Absent")
    monkeypatch.setattr(train_module, "load_config", lambda: project)
    monkeypatch.setattr(train_module, "setup_logging", lambda: None)  # keep caplog's handler
    assert main(["--model", "naive"]) != 0
    assert "unavailable" in caplog.text


def test_main_exits_nonzero_for_unknown_model(project, monkeypatch, caplog):
    monkeypatch.setattr(train_module, "load_config", lambda: project)
    monkeypatch.setattr(train_module, "setup_logging", lambda: None)  # keep caplog's handler
    assert main(["--model", "nope"]) != 0
    assert "nope" in caplog.text


def test_main_requires_a_model(project, monkeypatch):
    monkeypatch.setattr(train_module, "load_config", lambda: project)
    monkeypatch.setattr(train_module, "setup_logging", lambda: None)  # keep caplog's handler
    with pytest.raises(SystemExit):
        main([])
