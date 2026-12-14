"""DistilBERT checkpoints and resume (torch, ``slow``): a tiny backbone, CPU, synthetic data."""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

import numpy as np
import pytest

from stacktagger.models import distilbert
from stacktagger.models.checkpoint import (
    CHECKPOINT_FILE,
    CheckpointMismatchError,
    CheckpointStore,
)
from stacktagger.models.context import ModelContext
from stacktagger.models.distilbert import DistilBertModel
from tests.unit.test_distilbert import SLOW_LABELS, _synthetic, tiny_backbone  # noqa: F401

pytestmark = [pytest.mark.slow, pytest.mark.usefixtures("tiny_backbone")]


class Interrupted(Exception):
    """Simulated crash right after a checkpoint was committed."""


@pytest.fixture
def interrupt_after(monkeypatch):
    """``interrupt_after(n)``: the n-th committed checkpoint is followed by a simulated crash."""

    def install(n: int) -> None:
        commits = {"count": 0}

        class Crashing(CheckpointStore):
            def commit(self, *args, **kwargs):
                checkpoint = super().commit(*args, **kwargs)
                commits["count"] += 1
                if commits["count"] == n:
                    raise Interrupted
                return checkpoint

        monkeypatch.setattr(distilbert, "CheckpointStore", Crashing)

    return install


@pytest.fixture
def run_params(real_config) -> dict:
    return {
        **real_config.models["distilbert"],
        "max_epochs": 3,
        "early_stopping_patience": 5,
        "seeds": [42],
        "batch_size": 8,
        "device": "cpu",
    }


@pytest.fixture
def data():
    X_train, Y_train = _synthetic(32)
    X_val, Y_val = _synthetic(12, offset=100)
    return X_train, Y_train, X_val, Y_val


def _context(tmp_project, directory: Path) -> ModelContext:
    return dataclasses.replace(ModelContext.from_config(tmp_project), checkpoints_dir=directory)


def _model(params, context) -> DistilBertModel:
    return DistilBertModel(SLOW_LABELS, params, 42, context=context)


def _same_training(first: DistilBertModel, second: DistilBertModel) -> None:
    key = ("seed", "epoch", "train_loss", "val_micro_f1")
    assert [{k: e[k] for k in key} for e in first.history] == [
        {k: e[k] for k in key} for e in second.history
    ]
    assert first.best_seed == second.best_seed
    assert first.seed_results["per_seed"] == second.seed_results["per_seed"]
    assert np.array_equal(first.thresholds, second.thresholds)
    titles = ["python list sort", "java stream", "sql join"]
    assert np.array_equal(first.predict_proba(titles), second.predict_proba(titles))


def test_resume_after_an_interruption_equals_an_uninterrupted_run(
    run_params,
    data,
    tmp_project,
    tmp_path,
    interrupt_after,
):
    reference = _model(run_params, _context(tmp_project, tmp_path / "ref")).fit(*data)

    context = _context(tmp_project, tmp_path / "ckpt")
    interrupt_after(1)
    with pytest.raises(Interrupted):
        _model(run_params, context).fit(*data)
    interrupt_after(10_000)
    resumed = _model(run_params, context).fit(*data, resume=True)

    _same_training(reference, resumed)
    assert len(resumed.history) == 3
    assert resumed.restored_time_s == pytest.approx(resumed.history[0]["epoch_time_s"])
    assert reference.restored_time_s == 0.0


def test_checkpoints_are_written_per_seed_with_last_and_best_only(
    run_params,
    data,
    tmp_project,
    tmp_path,
    interrupt_after,
):
    context = _context(tmp_project, tmp_path / "ckpt")
    interrupt_after(2)
    with pytest.raises(Interrupted):
        _model(run_params, context).fit(*data)

    seed_dir = tmp_path / "ckpt" / "seed-42"
    names = {p.name for p in seed_dir.iterdir()}
    assert CHECKPOINT_FILE in names
    assert "e0002.last.safetensors" in names and "e0002.last_state.pt" in names
    assert sum(n.endswith("best.safetensors") for n in names) == 1
    assert not any(n.endswith(".tmp") for n in names)
    assert not any(n.startswith("e0001.last") for n in names)


def test_a_finished_seed_keeps_only_its_best_checkpoint_and_is_not_retrained(
    run_params,
    data,
    tmp_project,
    tmp_path,
    monkeypatch,
):
    context = _context(tmp_project, tmp_path / "ckpt")
    first = _model(run_params, context).fit(*data)
    names = {p.name for p in (tmp_path / "ckpt" / "seed-42").iterdir()}
    assert len(names) == 2 and CHECKPOINT_FILE in names
    assert next(iter(names - {CHECKPOINT_FILE})).endswith("best.safetensors")

    torch = pytest.importorskip("torch")

    def no_training(self, *args, **kwargs):
        raise AssertionError("a finished seed must not be trained again")

    monkeypatch.setattr(torch.optim.AdamW, "step", no_training)
    second = _model(run_params, context).fit(*data, resume=True)

    _same_training(first, second)
    assert second.restored_time_s == pytest.approx(sum(e["epoch_time_s"] for e in first.history))


def test_resume_with_several_seeds_skips_finished_ones_and_resumes_the_current_one(
    run_params,
    data,
    tmp_project,
    tmp_path,
    interrupt_after,
):
    params = {**run_params, "seeds": [42, 43]}
    reference = _model(params, _context(tmp_project, tmp_path / "ref")).fit(*data)

    context = _context(tmp_project, tmp_path / "ckpt")
    interrupt_after(4)  # seed 42: epochs 1-3, seed 43: epoch 1
    with pytest.raises(Interrupted):
        _model(params, context).fit(*data)
    interrupt_after(10_000)
    resumed = _model(params, context).fit(*data, resume=True)

    _same_training(reference, resumed)
    assert [e["seed"] for e in resumed.history] == [42] * 3 + [43] * 3


def test_incompatible_configuration_is_refused_and_nothing_is_deleted(
    run_params,
    data,
    tmp_project,
    tmp_path,
    interrupt_after,
):
    context = _context(tmp_project, tmp_path / "ckpt")
    interrupt_after(1)
    with pytest.raises(Interrupted):
        _model(run_params, context).fit(*data)
    before = sorted(p.name for p in (tmp_path / "ckpt" / "seed-42").iterdir())

    changed = {**run_params, "learning_rate": run_params["learning_rate"] * 2}
    with pytest.raises(CheckpointMismatchError, match="params"):
        _model(changed, context).fit(*data, resume=True)
    assert sorted(p.name for p in (tmp_path / "ckpt" / "seed-42").iterdir()) == before


def test_resume_with_different_data_is_refused(
    run_params,
    data,
    tmp_project,
    tmp_path,
):
    context = _context(tmp_project, tmp_path / "ckpt")
    _model(run_params, context).fit(*data)
    X_train, Y_train, X_val, Y_val = data
    with pytest.raises(CheckpointMismatchError, match="data"):
        _model(run_params, context).fit(X_train[:-1], Y_train[:-1], X_val, Y_val, resume=True)


def test_device_does_not_change_the_fingerprint(
    run_params,
    data,
    tmp_project,
    tmp_path,
):
    context = _context(tmp_project, tmp_path / "ckpt")
    _model(run_params, context).fit(*data)
    other_device = {**run_params, "device": "auto", "eval_batch_size": 7}
    # no CheckpointMismatchError: only the training maths is fingerprinted
    _model(other_device, context).fit(*data, resume=True)


def test_resume_without_any_checkpoint_trains_from_scratch_with_a_warning(
    run_params,
    data,
    tmp_project,
    tmp_path,
    caplog,
):
    context = _context(tmp_project, tmp_path / "ckpt")
    with caplog.at_level(logging.WARNING, logger="stacktagger.models.distilbert"):
        model = _model(run_params, context).fit(*data, resume=True)
    assert "no checkpoint" in caplog.text
    assert len(model.history) == 3


def test_fit_without_resume_deletes_previous_checkpoints_with_a_warning(
    run_params,
    data,
    tmp_project,
    tmp_path,
    caplog,
):
    directory = tmp_path / "ckpt"
    stale = directory / "seed-42"
    stale.mkdir(parents=True)
    (stale / "stale.txt").write_text("old")
    with caplog.at_level(logging.WARNING, logger="stacktagger.models.distilbert"):
        _model(run_params, _context(tmp_project, directory)).fit(*data)
    assert "Deleting previous checkpoints" in caplog.text
    assert not (stale / "stale.txt").exists()


def test_without_a_checkpoints_dir_nothing_is_written(
    run_params,
    data,
    tmp_project,
    tmp_path,
):
    context = dataclasses.replace(ModelContext.from_config(tmp_project), checkpoints_dir=None)
    model = _model(run_params, context).fit(*data)
    assert len(model.history) == 3
    assert not tmp_project.paths.distilbert_checkpoints.exists()


def test_saved_model_is_unchanged_by_checkpoints(
    run_params,
    data,
    tmp_project,
    tmp_path,
):
    model_dir = tmp_path / "models" / "distilbert"
    context = _context(tmp_project, model_dir / "checkpoints")
    model = _model(run_params, context).fit(*data)
    model.save(model_dir)

    assert (model_dir / "checkpoints" / "seed-42" / CHECKPOINT_FILE).exists()
    assert set(json.loads((model_dir / "distilbert.json").read_text())) == {
        "params",
        "seed",
        "best_seed",
        "train_device",
    }
    loaded = DistilBertModel.load(model_dir)
    titles = ["python list sort", "java stream"]
    assert np.allclose(loaded.predict_proba(titles), model.predict_proba(titles), atol=1e-6)
