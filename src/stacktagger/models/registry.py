"""Lazy model registry: ``name -> "module:Class"``, resolved with ``importlib`` on demand.

Nothing heavy is imported at module load, so the CI (without the ``dl`` extra) can import it.
"""

from __future__ import annotations

import importlib

from stacktagger.config import Config
from stacktagger.models.base import TagModel
from stacktagger.models.context import ModelContext
from stacktagger.models.encoder import EncoderRuntime

MODEL_REGISTRY: dict[str, str] = {
    "naive": "stacktagger.models.naive:NaiveModel",
    "tfidf_linear": "stacktagger.models.tfidf_linear:TfidfLinearModel",
    "minilm_linear": "stacktagger.models.minilm_linear:MiniLMLinearModel",
    "distilbert": "stacktagger.models.distilbert:DistilBertModel",
}


class UnknownModelError(KeyError):
    """The requested model name is not declared in the registry."""


class ModelUnavailableError(ImportError):
    """The model is declared but its module or one of its dependencies is missing."""


def available_models() -> list[str]:
    """Registry keys, in declaration order."""
    return list(MODEL_REGISTRY)


def get_model_class(name: str) -> type[TagModel]:
    """Import and return the class registered under ``name``.

    Raises:
        UnknownModelError: if ``name`` is not declared.
        ModelUnavailableError: if the module or one of its dependencies cannot be imported.
    """
    if name not in MODEL_REGISTRY:
        raise UnknownModelError(f"Unknown model {name!r}; valid names: {available_models()}")
    module_name, _, class_name = MODEL_REGISTRY[name].partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ModelUnavailableError(
            f"Model {name!r} is unavailable: cannot import {module_name!r} ({exc}). "
            "It may not be implemented yet; deep learning models need `uv sync --extra dl`."
        ) from exc
    try:
        return getattr(module, class_name)
    except AttributeError as exc:
        raise ModelUnavailableError(
            f"Model {name!r} is unavailable: module {module_name!r} was imported "
            f"but has no class {class_name!r}."
        ) from exc


def create_model(name: str, cfg: Config, labels: list[str]) -> TagModel:
    """Instantiate ``name`` as ``cls(labels, params, seed, context=context)``.

    ``params`` is the ``models.<name>`` config section, ``seed`` the global seed and
    ``context`` a ``ModelContext`` built from ``cfg`` (threshold grid, dataset and
    embeddings paths). Constructors must accept ``context`` as a keyword argument.
    """
    cls = get_model_class(name)
    context = ModelContext.from_config(cfg)
    # The TagModel Protocol cannot declare __init__, so type checkers see `object.__init__` here.
    return cls(labels, cfg.models[name], cfg.seed, context=context)  # type: ignore[call-arg]


def load_model(name: str, cfg: Config) -> TagModel:
    """Load a trained model from ``<models_dir>/<name>/``.

    Classes declaring ``uses_encoder_runtime`` also receive the ``EncoderRuntime`` of the config.
    """
    path = cfg.paths.models_dir / name
    if not path.is_dir():
        raise FileNotFoundError(
            f"{path} not found. Train it first with `make train-baseline` or `make train-bert`."
        )
    cls = get_model_class(name)
    if getattr(cls, "uses_encoder_runtime", False):
        # Not part of the TagModel Protocol, hence unknown to type checkers.
        return cls.load(path, runtime=EncoderRuntime.from_config(cfg))  # type: ignore[call-arg]
    return cls.load(path)
