"""Model registry: declared names, lazy resolution, error modes, no torch at import."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from stacktagger.models import registry
from stacktagger.models.context import ModelContext
from stacktagger.models.registry import (
    ModelUnavailableError,
    UnknownModelError,
    available_models,
    create_model,
    get_model_class,
    load_model,
)
from tests.fixtures.fake_models import ConstantModel

DECLARED = ["naive", "tfidf_linear", "minilm_linear", "distilbert"]


def test_available_models_lists_the_four_models_in_declaration_order():
    assert available_models() == DECLARED


def test_unknown_model_error_lists_every_valid_name():
    with pytest.raises(UnknownModelError) as exc:
        get_model_class("nope")
    assert isinstance(exc.value, KeyError)
    message = str(exc.value)
    assert all(name in message for name in DECLARED)


def test_missing_module_raises_model_unavailable_error(monkeypatch):
    monkeypatch.setitem(registry.MODEL_REGISTRY, "naive", "stacktagger.models.absent:Absent")
    with pytest.raises(ModelUnavailableError) as exc:
        get_model_class("naive")
    assert isinstance(exc.value, ImportError)
    assert "stacktagger.models.absent" in str(exc.value)
    assert "uv sync --extra dl" in str(exc.value)


def test_get_model_class_resolves_registered_class(monkeypatch):
    monkeypatch.setitem(
        registry.MODEL_REGISTRY, "naive", "tests.fixtures.fake_models:ConstantModel"
    )
    assert get_model_class("naive") is ConstantModel


def test_create_model_passes_labels_section_and_seed(monkeypatch, tmp_project):
    monkeypatch.setitem(
        registry.MODEL_REGISTRY, "naive", "tests.fixtures.fake_models:ConstantModel"
    )
    model = create_model("naive", tmp_project, ["a", "b"])
    assert isinstance(model, ConstantModel)
    assert model.labels == ["a", "b"]
    assert model.params == tmp_project.models["naive"]
    assert model.seed == tmp_project.seed


def test_create_model_passes_the_context_built_from_the_config(monkeypatch, tmp_project):
    monkeypatch.setitem(
        registry.MODEL_REGISTRY, "naive", "tests.fixtures.fake_models:ConstantModel"
    )
    model = create_model("naive", tmp_project, ["a", "b"])
    assert model.context == ModelContext.from_config(tmp_project)


def test_load_model_reads_from_models_dir(monkeypatch, tmp_project):
    monkeypatch.setitem(
        registry.MODEL_REGISTRY, "naive", "tests.fixtures.fake_models:ConstantModel"
    )
    model = ConstantModel(["a", "b"], {}, 0).fit(
        ["x"], np.array([[1, 0]]), ["x"], np.array([[1, 0]])
    )
    model.save(tmp_project.paths.models_dir / "naive")
    assert load_model("naive", tmp_project).labels == ["a", "b"]


def test_load_model_without_directory_points_to_training(monkeypatch, tmp_project):
    monkeypatch.setitem(
        registry.MODEL_REGISTRY, "naive", "tests.fixtures.fake_models:ConstantModel"
    )
    with pytest.raises(FileNotFoundError, match="make train-baseline"):
        load_model("naive", tmp_project)


def test_importing_registry_does_not_load_torch():
    code = (
        "import sys, stacktagger.models.registry, stacktagger.train, stacktagger.evaluate\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
        "assert 'transformers' not in sys.modules\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
