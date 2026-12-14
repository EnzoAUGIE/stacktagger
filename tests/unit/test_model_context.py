"""``ModelContext``: built from the config, immutable, and handed to every model by the registry."""

from __future__ import annotations

import dataclasses
import inspect
from typing import Any

import numpy as np
import pytest

from stacktagger import metrics
from stacktagger.data.make_dataset import build_dataset
from stacktagger.models import registry
from stacktagger.models.context import ModelContext
from stacktagger.models.registry import (
    ModelUnavailableError,
    available_models,
    create_model,
    get_model_class,
)
from stacktagger.train import train_model
from tests.fixtures.fake_models import ConstantModel


class LegacyModel:
    """Pre-context constructor: ``(labels, params, seed)`` only."""

    name = "legacy"

    def __init__(self, labels: list[str], params: dict[str, Any], seed: int) -> None:
        self.labels = list(labels)


# --- ModelContext itself ---------------------------------------------------------------------


def test_threshold_grid_is_the_metrics_grid_as_a_tuple(real_config):
    context = ModelContext.from_config(real_config)
    assert isinstance(context.threshold_grid, tuple)
    assert context.threshold_grid == tuple(metrics.threshold_grid(real_config).tolist())


def test_threshold_grid_matches_the_configured_bounds(real_config):
    # configs/config.yaml: grid 0.05 -> 0.95 by 0.01, default 0.5
    context = ModelContext.from_config(real_config)
    assert len(context.threshold_grid) == 91
    assert context.threshold_grid[0] == 0.05
    assert context.threshold_grid[-1] == 0.95
    assert context.threshold_grid[45] == 0.5
    assert context.default_threshold == 0.5


def test_threshold_grid_is_usable_by_optimize_thresholds(real_config):
    context = ModelContext.from_config(real_config)
    Y_val = np.array([[1, 0], [0, 0], [1, 0]])
    scores = np.array([[0.9, 0.2], [0.1, 0.3], [0.7, 0.1]])
    thresholds = metrics.optimize_thresholds(
        Y_val, scores, np.asarray(context.threshold_grid), context.default_threshold
    )
    # tag 0: smallest grid threshold separating 0.1 from 0.7; tag 1 has no positive -> default
    assert thresholds[0] == pytest.approx(0.11)
    assert thresholds[1] == 0.5


def test_contexts_from_the_same_config_are_equal_and_hashable(real_config):
    first = ModelContext.from_config(real_config)
    second = ModelContext.from_config(real_config)
    assert first == second
    assert hash(first) == hash(second)
    assert len({first, second}) == 1


def test_model_context_is_immutable(tmp_project):
    context = ModelContext.from_config(tmp_project)
    with pytest.raises(dataclasses.FrozenInstanceError):
        context.dataset_path = tmp_project.root  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        context.threshold_grid = (0.1,)  # type: ignore[misc]


def test_model_context_follows_the_config_and_hardcodes_no_path(real_config, tmp_path):
    custom_thresholds = real_config.thresholds.model_copy(
        update={"default": 0.3, "grid_start": 0.1, "grid_stop": 0.3, "grid_step": 0.1}
    )
    custom_paths = real_config.paths.model_copy(
        update={"dataset": tmp_path / "elsewhere.parquet", "embeddings": tmp_path / "emb.npy"}
    )
    cfg = real_config.model_copy(update={"paths": custom_paths, "thresholds": custom_thresholds})
    context = ModelContext.from_config(cfg)
    assert context.dataset_path == tmp_path / "elsewhere.parquet"
    assert context.embeddings_path == tmp_path / "emb.npy"
    assert context.default_threshold == 0.3
    assert context.threshold_grid == (0.1, 0.2, 0.3)


# --- How the registry and training hand the context to models -------------------------------


def test_create_model_rejects_a_constructor_without_context_keyword(monkeypatch, tmp_project):
    monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", f"{__name__}:LegacyModel")
    with pytest.raises(TypeError, match="context"):
        create_model("naive", tmp_project, ["a"])


def test_train_model_fits_a_model_that_received_the_project_context(monkeypatch, tmp_project):
    build_dataset(tmp_project)
    monkeypatch.setitem(
        registry.MODEL_REGISTRY, "naive", "tests.fixtures.fake_models:ConstantModel"
    )
    seen: list[ModelContext | None] = []
    real_fit = ConstantModel.fit

    def spy_fit(self, *args, **kwargs):
        seen.append(self.context)
        return real_fit(self, *args, **kwargs)

    monkeypatch.setattr(ConstantModel, "fit", spy_fit)
    train_model("naive", tmp_project)

    assert seen == [ModelContext.from_config(tmp_project)]


def test_load_model_does_not_inject_a_context(monkeypatch, tmp_project):
    # The registry's load path never builds a context: everything predict needs
    # (thresholds, weights) must come from the saved artefacts.
    monkeypatch.setitem(
        registry.MODEL_REGISTRY, "naive", "tests.fixtures.fake_models:ConstantModel"
    )
    model = create_model("naive", tmp_project, ["a", "b"])
    path = tmp_project.paths.models_dir / "naive"
    model.save(path)
    assert registry.load_model("naive", tmp_project).context is None


# --- Contract for the real models (activates as T04-T07 deliver their modules) --------------


# Only these missing modules justify a skip: the model module itself (not delivered yet) or an
# optional deep learning dependency (the CI does not install the ``dl`` extra).
_OPTIONAL_DL_DEPENDENCIES = frozenset({"torch", "transformers", "sentence_transformers"})


def _registered_class_or_skip(name: str) -> type:
    """Skip only for a not-yet-delivered module or a missing ``dl`` extra; fail otherwise.

    A delivered model whose module is broken (bad internal import, missing class) must not be
    hidden behind a skip.
    """
    try:
        return get_model_class(name)
    except ModelUnavailableError as exc:
        cause = exc.__cause__
        module_name = registry.MODEL_REGISTRY[name].partition(":")[0]
        missing = getattr(cause, "name", None) if isinstance(cause, ModuleNotFoundError) else None
        root = (missing or "").split(".")[0]
        if missing == module_name or root in _OPTIONAL_DL_DEPENDENCIES:
            pytest.skip(f"{name} not available yet: {exc}")
        raise


@pytest.mark.parametrize("name", available_models())
def test_registered_model_takes_context_as_a_keyword_only_parameter(name, tmp_project):
    cls = _registered_class_or_skip(name)
    parameter = inspect.signature(cls.__init__).parameters.get("context")
    assert parameter is not None, f"{cls.__name__}.__init__ has no `context` parameter"
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None
    model = create_model(name, tmp_project, ["a", "b"])
    assert model.labels == ["a", "b"]


@pytest.mark.parametrize("name", available_models())
def test_registered_model_fit_without_context_raises_value_error(name, tmp_project):
    cls = _registered_class_or_skip(name)
    model = cls(["a", "b"], tmp_project.models[name], tmp_project.seed)
    Y = np.array([[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="ModelContext"):
        model.fit(["x", "y"], Y, ["x", "y"], Y)


def test_checkpoints_dir_comes_from_the_config_and_defaults_to_none(real_config):
    context = ModelContext.from_config(real_config)
    assert context.checkpoints_dir == real_config.paths.distilbert_checkpoints
    assert dataclasses.replace(context, checkpoints_dir=None).checkpoints_dir is None
