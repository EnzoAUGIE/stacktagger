"""Registry / config edge cases: real config sections, shipped modules, no torch at import."""

from __future__ import annotations

import subprocess
import sys

import pytest

from stacktagger.models.registry import (
    MODEL_REGISTRY,
    ModelUnavailableError,
    UnknownModelError,
    create_model,
    get_model_class,
)


def test_every_registered_model_has_a_config_section(real_config):
    for name in MODEL_REGISTRY:
        assert isinstance(real_config.models[name], dict), name


def test_create_model_for_unknown_name_raises_before_touching_config(real_config):
    with pytest.raises(UnknownModelError):
        create_model("nope", real_config, ["c#"])


@pytest.mark.parametrize("name", ["", "NAIVE", "naive ", "tfidf-linear"])
def test_model_names_are_matched_exactly(name):
    with pytest.raises(UnknownModelError):
        get_model_class(name)


def test_not_yet_implemented_models_raise_model_unavailable_not_a_raw_import_error():
    # On this branch the four model modules do not exist yet (lots B and C).
    # When a lot adds one, this test must not fail: only a *missing* module is checked.
    for name, target in MODEL_REGISTRY.items():
        module = target.partition(":")[0]
        try:
            get_model_class(name)
        except ModelUnavailableError as exc:
            assert module in str(exc)


def test_core_modules_import_without_torch_nor_transformers():
    code = (
        "import sys\n"
        "import stacktagger.metrics, stacktagger.tracking, stacktagger.device\n"
        "import stacktagger.models.base, stacktagger.models.context, stacktagger.models.registry\n"
        "import stacktagger.data.make_dataset, stacktagger.train, stacktagger.evaluate\n"
        "heavy = ('torch', 'transformers', 'sentence_transformers')\n"
        "bad = [m for m in heavy if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_wrong_class_name_raises_model_unavailable_not_attribute_error(monkeypatch):
    monkeypatch.setitem(MODEL_REGISTRY, "typo", "stacktagger.models.base:NoSuchClass")
    with pytest.raises(ModelUnavailableError, match="NoSuchClass"):
        get_model_class("typo")
