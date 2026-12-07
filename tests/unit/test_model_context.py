"""``ModelContext`` contract: legacy constructors are rejected, training hands models a context."""

from __future__ import annotations

from typing import Any

import pytest

from stacktagger.data.make_dataset import build_dataset
from stacktagger.models import registry
from stacktagger.models.context import ModelContext
from stacktagger.models.registry import create_model
from stacktagger.train import train_model
from tests.fixtures.fake_models import ConstantModel


class LegacyModel:
    """Pre-context constructor: ``(labels, params, seed)`` only."""

    name = "legacy"

    def __init__(self, labels: list[str], params: dict[str, Any], seed: int) -> None:
        self.labels = list(labels)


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


def test_loaded_model_has_no_context(monkeypatch, tmp_project):
    monkeypatch.setitem(
        registry.MODEL_REGISTRY, "naive", "tests.fixtures.fake_models:ConstantModel"
    )
    model = create_model("naive", tmp_project, ["a", "b"])
    path = tmp_project.paths.models_dir / "naive"
    model.save(path)
    assert registry.load_model("naive", tmp_project).context is None
