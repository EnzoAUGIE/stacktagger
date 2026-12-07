"""Serving configuration and the ``TaggingService`` behind the API (T10).

The service loads every model of ``serving.yaml`` at startup. A model that cannot be loaded
(not trained, ``dl`` extra missing, corrupted artefact) puts the service in Degraded mode: it
starts anyway with the other models and reports the reason in ``health()``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from stacktagger.api.schemas import (
    CompareResponse,
    HealthResponse,
    ModelInfo,
    PredictResponse,
    SimilarQuestionOut,
    SimilarResponse,
    TagScore,
)
from stacktagger.config import Config
from stacktagger.metrics import apply_thresholds
from stacktagger.models.base import TagModel
from stacktagger.models.registry import UnknownModelError, available_models, load_model
from stacktagger.search.similarity import ENCODER_MODEL, INDEX_META_FILE, SimilarityIndex
from stacktagger.train import TRAIN_META_FILE

logger = logging.getLogger(__name__)

Loader = Callable[[str, Config], TagModel]


class ServingConfig(BaseModel):
    """``configs/serving.yaml``: which models the API loads, and how it listens.

    ``models`` order is the fallback order when ``default_model`` is not loaded.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    models: list[str]
    default_model: str
    similarity: bool
    host: str
    port: int
    log_level: str

    @model_validator(mode="after")
    def _check_default_model(self) -> ServingConfig:
        if self.default_model not in self.models:
            raise ValueError(
                f"default_model {self.default_model!r} must be one of models {self.models}"
            )
        return self


def load_serving_config(cfg: Config) -> ServingConfig:
    """Read and validate ``paths.serving``."""
    raw = yaml.safe_load(cfg.paths.serving.read_text(encoding="utf-8"))
    return ServingConfig(**raw)


class ModelNotLoadedError(RuntimeError):
    """The model is known (registry) but not loaded by the service (Degraded mode)."""


class SimilarityUnavailableError(RuntimeError):
    """The similarity index is not loaded (no ``minilm_linear``, no index, or a mismatch)."""


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1_000_000


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _key_test_metrics(metrics: dict[str, Any]) -> dict[str, float | None]:
    """Key Test metrics of a ``reports/metrics/<name>.json`` file."""
    latency = metrics.get("ops", {}).get("latency_ms", {}).get("single", {})
    return {
        "micro_f1": metrics.get("classification", {}).get("micro_f1"),
        "macro_f1": metrics.get("classification", {}).get("macro_f1"),
        "precision_at_1": metrics.get("ranking", {}).get("precision_at_1"),
        "recall_at_3": metrics.get("ranking", {}).get("recall_at_3"),
        "latency_p50_ms": latency.get("p50"),
    }


class TaggingService:
    """Suggestions, comparisons and similar questions from already loaded dependencies."""

    def __init__(
        self,
        models: dict[str, TagModel],
        unavailable: dict[str, str],
        *,
        default_model: str,
        served: list[str],
        index: SimilarityIndex | None,
        models_dir: Path,
        metrics_dir: Path,
        default_k: int,
        similarity_enabled: bool = True,
        similarity_reason: str = "the similarity index is not loaded",
    ) -> None:
        self.models = dict(models)
        self.unavailable = dict(unavailable)
        self.default_model = default_model
        self.served = list(served)
        self.index = index
        self.models_dir = models_dir
        self.metrics_dir = metrics_dir
        self.default_k = default_k
        self.similarity_enabled = similarity_enabled
        self.similarity_reason = similarity_reason

    @classmethod
    def from_config(
        cls, cfg: Config, serving: ServingConfig, *, loader: Loader = load_model
    ) -> TaggingService:
        """Load every served model (Degraded mode on failure) and the similarity index."""
        models: dict[str, TagModel] = {}
        unavailable: dict[str, str] = {}
        for name in serving.models:
            try:
                models[name] = loader(name, cfg)
            except (FileNotFoundError, ImportError) as exc:
                unavailable[name] = str(exc)
            except Exception as exc:  # any broken artefact must not prevent the startup
                unavailable[name] = f"{type(exc).__name__}: {exc}"
            if name in unavailable:
                logger.warning("Model %s unavailable: %s", name, unavailable[name])
            else:
                logger.info("Model %s loaded", name)

        index, reason = None, "similarity disabled in serving.yaml"
        if serving.similarity:
            index, reason = cls._load_index(cfg, models.get(ENCODER_MODEL))
            if index is None:
                logger.warning("Similarity search unavailable: %s", reason)
        return cls(
            models,
            unavailable,
            default_model=serving.default_model,
            served=serving.models,
            index=index,
            models_dir=cfg.paths.models_dir,
            metrics_dir=cfg.paths.metrics_dir,
            default_k=cfg.search.k,
            similarity_enabled=serving.similarity,
            similarity_reason=reason,
        )

    @staticmethod
    def _load_index(cfg: Config, minilm: TagModel | None) -> tuple[SimilarityIndex | None, str]:
        """The index sharing the encoder of the loaded ``minilm_linear``, or why there is none."""
        path = cfg.paths.similarity_index
        if minilm is None:
            return None, f"{ENCODER_MODEL} is not loaded (its encoder embeds the queries)"
        if not (path / INDEX_META_FILE).exists():
            return None, f"{path} not found; build it with `make index`"
        expected = minilm.params["encoder"]  # type: ignore[attr-defined]
        try:
            index = SimilarityIndex.load(path, encoder=minilm.encoder)  # type: ignore[attr-defined]
        except Exception as exc:  # a broken index must not prevent the startup
            return None, f"cannot load {path}: {type(exc).__name__}: {exc}"
        if index.encoder_name != expected:
            return None, (
                f"index built with encoder {index.encoder_name!r} but {ENCODER_MODEL} uses "
                f"{expected!r}; rebuild it with `make index`"
            )
        return index, ""

    # --- health and models -----------------------------------------------------------------

    def health(self) -> HealthResponse:
        degraded = bool(self.unavailable) or (self.similarity_enabled and self.index is None)
        return HealthResponse(
            status="degraded" if degraded else "ok",
            default_model=self.default_model,
            models_loaded=[name for name in self.served if name in self.models],
            models_unavailable=dict(self.unavailable),
            similarity_available=self.index is not None,
        )

    def models_info(self) -> list[ModelInfo]:
        """Served models with their version, on-disk size and key Test metrics."""
        infos = []
        for name in self.served:
            model_dir = self.models_dir / name
            meta = _read_json(model_dir / TRAIN_META_FILE) or {}
            metrics = _read_json(self.metrics_dir / f"{name}.json")
            infos.append(
                ModelInfo(
                    name=name,
                    loaded=name in self.models,
                    version=meta.get("trained_at"),
                    size_mb=_dir_size_mb(model_dir) if model_dir.is_dir() else None,
                    test_metrics=_key_test_metrics(metrics) if metrics is not None else None,
                )
            )
        return infos

    # --- predictions -----------------------------------------------------------------------

    def _resolve(self, name: str | None) -> str:
        """Loaded model to use: ``name``, else the default model, else the first loaded one.

        Raises:
            UnknownModelError: if ``name`` is not declared in the registry, or not enabled in
                ``serving.yaml`` (no retry can succeed without changing the configuration).
            ModelNotLoadedError: if the requested model is enabled but could not be loaded, or
                if no model is loaded at all.
        """
        if name is None:
            for candidate in [self.default_model, *self.served]:
                if candidate in self.models:
                    return candidate
            raise ModelNotLoadedError(
                f"No model is loaded (unavailable: {sorted(self.unavailable)}); see /health"
            )
        if name in self.models:
            return name
        if name not in available_models():
            raise UnknownModelError(f"Unknown model {name!r}; valid names: {available_models()}")
        if name not in self.served:
            raise UnknownModelError(
                f"Model {name!r} is not enabled on this API; enabled models: {self.served}"
            )
        raise ModelNotLoadedError(f"Model {name!r} is not loaded: {self.unavailable.get(name)}")

    def suggest(self, title: str, model: str | None, top_k: int) -> PredictResponse:
        """Suggestion of ``model`` for ``title``: the ``top_k`` best-scored labels."""
        name = self._resolve(model)
        tag_model = self.models[name]
        start = time.perf_counter()
        scores = np.asarray(tag_model.predict_proba([title]))
        above = apply_thresholds(scores, tag_model.thresholds)[0]
        order = np.argsort(-scores[0], kind="stable")[:top_k]
        latency_ms = _elapsed_ms(start)
        tags = [
            TagScore(
                tag=tag_model.labels[j], score=float(scores[0, j]), above_threshold=bool(above[j])
            )
            for j in order
        ]
        logger.info(
            "prediction",
            extra={
                "event": "prediction",
                "model": name,
                "latency_ms": latency_ms,
                "tags": [t.tag for t in tags],
                "title": title,
            },
        )
        return PredictResponse(model=name, tags=tags, latency_ms=latency_ms)

    def compare(self, title: str, top_k: int) -> CompareResponse:
        """Suggestions of every loaded model, in ``serving.yaml`` order."""
        loaded = [name for name in self.served if name in self.models]
        return CompareResponse(predictions=[self.suggest(title, name, top_k) for name in loaded])

    def similar(self, title: str, k: int | None) -> SimilarResponse:
        """The ``k`` (``search.k`` by default) indexed questions closest to ``title``.

        Raises:
            SimilarityUnavailableError: if the index is not loaded.
        """
        if self.index is None:
            raise SimilarityUnavailableError(
                f"Similarity search unavailable: {self.similarity_reason}"
            )
        start = time.perf_counter()
        hits = self.index.query(title, k or self.default_k)
        return SimilarResponse(
            results=[
                SimilarQuestionOut(
                    post_id=h.post_id, title=h.title, tags=list(h.tags), score=h.score
                )
                for h in hits
            ],
            latency_ms=_elapsed_ms(start),
        )
