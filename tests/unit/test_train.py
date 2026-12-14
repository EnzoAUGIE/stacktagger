"""Generic training: validation data only, ``train_meta.json``, clear errors."""

from __future__ import annotations

import json

import pytest

from stacktagger import train as train_module
from stacktagger.data.load import load_split
from stacktagger.data.make_dataset import build_dataset
from stacktagger.models import registry
from stacktagger.train import main, train_model
from tests.fixtures.fake_models import ConstantModel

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


# --- --resume (T21) -------------------------------------------------------------------------------


class ResumableModel(ConstantModel):
    """ConstantModel that supports ``fit(resume=True)`` and reports restored time."""

    supports_resume = True
    restored_time_s = 0.0
    resume_calls: list[bool] = []

    def fit(self, X_train, Y_train, X_val, Y_val, *, resume: bool = False):
        type(self).resume_calls.append(resume)
        self.restored_time_s = 2.5 if resume else 0.0
        return super().fit(X_train, Y_train, X_val, Y_val)


RESUMABLE = f"{__name__}:ResumableModel"


def test_train_meta_is_not_resumed_by_default(project):
    meta = train_model("naive", project)
    assert meta["resumed"] is False
    assert meta["train_time_restored_s"] is None


def test_resume_is_forwarded_to_fit_and_recorded_in_train_meta(project, monkeypatch):
    monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", RESUMABLE)
    ResumableModel.resume_calls = []
    meta = train_model("naive", project, resume=True)
    assert ResumableModel.resume_calls == [True]
    assert meta["resumed"] is True
    assert meta["train_time_restored_s"] == 2.5
    assert meta["train_time_s"] >= 0


def test_resume_is_not_passed_to_fit_when_not_requested(project, monkeypatch):
    monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", RESUMABLE)
    ResumableModel.resume_calls = []
    train_model("naive", project)
    assert ResumableModel.resume_calls == [False]


def test_main_refuses_resume_for_a_model_without_support(project, monkeypatch, capsys):
    monkeypatch.setattr(train_module, "load_config", lambda: project)
    with pytest.raises(SystemExit) as exit_info:
        main(["--model", "naive", "--resume"])
    assert exit_info.value.code == 2
    assert "--resume is not supported by model 'naive'" in capsys.readouterr().err
    assert not (project.paths.models_dir / "naive").exists()  # nothing was trained


def test_main_resume_trains_a_model_that_supports_it(project, monkeypatch):
    monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", RESUMABLE)
    monkeypatch.setattr(train_module, "load_config", lambda: project)
    monkeypatch.setattr(train_module, "setup_logging", lambda: None)
    assert main(["--model", "naive", "--resume"]) == 0


def test_main_resume_of_an_unknown_model_is_reported_by_the_training_loop(
    project, monkeypatch, caplog
):
    monkeypatch.setattr(train_module, "load_config", lambda: project)
    monkeypatch.setattr(train_module, "setup_logging", lambda: None)
    assert main(["--model", "nope", "--resume"]) == 1
    assert "nope" in caplog.text


def test_main_exits_1_with_a_clear_message_on_an_incompatible_checkpoint(
    project, monkeypatch, caplog
):
    from stacktagger.models.checkpoint import CheckpointMismatchError

    def refuse(name, cfg, *, resume=False):
        raise CheckpointMismatchError("differing keys: ['params']")

    monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", RESUMABLE)
    monkeypatch.setattr(train_module, "train_model", refuse)
    monkeypatch.setattr(train_module, "load_config", lambda: project)
    monkeypatch.setattr(train_module, "setup_logging", lambda: None)
    assert main(["--model", "naive", "--resume"]) == 1
    assert "differing keys" in caplog.text


def test_real_registry_declares_resume_only_for_distilbert():
    pytest.importorskip("torch")
    flags = {
        name: getattr(registry.get_model_class(name), "supports_resume", False)
        for name in ("naive", "tfidf_linear", "distilbert")
    }
    assert flags == {"naive": False, "tfidf_linear": False, "distilbert": True}
