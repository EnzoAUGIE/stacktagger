"""Serving configuration and the ``TaggingService`` behind the API (T10).

The service loads every model of ``serving.yaml`` at startup. A model that cannot be loaded
(not trained, ``dl`` extra missing, corrupted artefact) puts the service in Degraded mode: it
starts anyway with the other models and reports the reason in ``health()``.

Reasons shown to clients (``/health``, error ``detail``) are short and stable (``REASON_*``,
``SIMILARITY_*``): the full error, which may hold absolute paths or internal messages, only goes
to the logs.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from stacktagger.api.schemas import (
    BatchPredictResponse,
    CompareResponse,
    HealthResponse,
    ModelInfo,
    PredictResponse,
    SimilarQuestionOut,
    SimilarResponse,
    TagScore,
    TitlePrediction,
)
from stacktagger.api.uploads import UploadLimits, check_batch_size
from stacktagger.config import Config
from stacktagger.metrics import apply_thresholds
from stacktagger.models.base import TagModel
from stacktagger.models.checkpoint import dir_size_mb
from stacktagger.models.registry import UnknownModelError, available_models, load_model
from stacktagger.search.similarity import ENCODER_MODEL, INDEX_META_FILE, SimilarityIndex
from stacktagger.train import TRAIN_META_FILE

logger = logging.getLogger(__name__)

Loader = Callable[[str, Config], TagModel]

ENABLE_TFIDF_ENV = "STACKTAGGER_ENABLE_TFIDF"
MAX_BATCH_TITLES_ENV = "STACKTAGGER_MAX_BATCH_TITLES"
OPTIONAL_MODEL = "tfidf_linear"  # the model ``ENABLE_TFIDF_ENV`` switches

REASON_ARTEFACT_MISSING = "artefact introuvable"
REASON_DEPENDENCY_MISSING = "dépendance manquante (extra dl)"
REASON_LOAD_FAILED = "échec du chargement"
REASON_ENCODER_FAILED = "échec du chargement de l'encodeur"
SIMILARITY_DISABLED = "similarité désactivée dans serving.yaml"
SIMILARITY_NO_ENCODER = f"{ENCODER_MODEL} non chargé"
SIMILARITY_INDEX_MISSING = "index de similarité introuvable"
SIMILARITY_INDEX_FAILED = "index de similarité indisponible"
SIMILARITY_ENCODER_MISMATCH = "index construit avec un autre encodeur"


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
    max_upload_bytes: int
    max_batch_titles: int
    batch_chunk_size: int  # titles per model call of a batch (bounds the peak memory)
    cors_origins: list[str] = []  # browser origins allowed to call the API; [] = no CORS (T24)

    @model_validator(mode="after")
    def _check_default_model(self) -> ServingConfig:
        if self.default_model not in self.models:
            raise ValueError(
                f"default_model {self.default_model!r} must be one of models {self.models}"
            )
        return self

    @model_validator(mode="after")
    def _check_limits(self) -> ServingConfig:
        for name in ("max_upload_bytes", "max_batch_titles", "batch_chunk_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        return self

    @property
    def upload_limits(self) -> UploadLimits:
        return UploadLimits(max_bytes=self.max_upload_bytes, max_titles=self.max_batch_titles)


def load_serving_config(cfg: Config) -> ServingConfig:
    """Read ``paths.serving``, apply the deployment settings of the environment, validate.

    Environment (documented exception to rule 6, like ``PORT``), each ignored when unset or empty:

    - ``STACKTAGGER_ENABLE_TFIDF``: ``1`` serves ``tfidf_linear``, ``0`` does not;
    - ``STACKTAGGER_MAX_BATCH_TITLES``: overrides ``max_batch_titles``.
    """
    raw = yaml.safe_load(cfg.paths.serving.read_text(encoding="utf-8"))
    enabled = os.environ.get(ENABLE_TFIDF_ENV)
    if enabled:
        raw["models"] = _toggle_tfidf(raw["models"], enabled)
    limit = os.environ.get(MAX_BATCH_TITLES_ENV)
    if limit:
        if not (limit.isascii() and limit.isdigit() and int(limit) >= 1):
            raise ValueError(f"{MAX_BATCH_TITLES_ENV} must be an integer >= 1, got {limit!r}")
        raw["max_batch_titles"] = int(limit)
    return ServingConfig(**raw)


def _toggle_tfidf(models: list[str], enabled: str) -> list[str]:
    """``models`` with or without ``tfidf_linear``; added before ``naive``, the last fallback."""
    if enabled not in ("0", "1"):
        raise ValueError(f"{ENABLE_TFIDF_ENV} must be 1 or 0, got {enabled!r}")
    if enabled == "0":
        return [name for name in models if name != OPTIONAL_MODEL]
    if OPTIONAL_MODEL in models:
        return models
    position = models.index("naive") if "naive" in models else len(models)
    return [*models[:position], OPTIONAL_MODEL, *models[position:]]


class ModelNotLoadedError(RuntimeError):
    """The model is known (registry) but not loaded by the service (Degraded mode)."""


class SimilarityUnavailableError(RuntimeError):
    """The similarity index is not loaded (no ``minilm_linear``, no index, or a mismatch)."""


def _short_reason(exc: Exception) -> str:
    """Client-safe reason of a loading failure (never the message, which may hold paths)."""
    if isinstance(exc, FileNotFoundError):
        return REASON_ARTEFACT_MISSING
    if isinstance(exc, ImportError):
        return REASON_DEPENDENCY_MISSING
    return REASON_LOAD_FAILED


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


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


def _rank(
    tag_model: TagModel, scores: np.ndarray, top_k: int, threshold: float | None = None
) -> list[list[TagScore]]:
    """The ``top_k`` best-scored labels of each row of ``scores`` (stable order on ties).

    ``above_threshold`` uses the per-tag calibrated thresholds, or ``threshold`` for every tag
    when it is given.
    """
    thresholds = tag_model.thresholds if threshold is None else np.full(scores.shape[1], threshold)
    above = apply_thresholds(scores, thresholds)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
    return [
        [
            TagScore(
                tag=tag_model.labels[j],
                score=float(scores[i, j]),
                above_threshold=bool(above[i, j]),
            )
            for j in row
        ]
        for i, row in enumerate(order)
    ]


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
        limits: UploadLimits,
        similarity_enabled: bool = True,
        similarity_reason: str = SIMILARITY_INDEX_FAILED,
        checkpoints_dir: Path | None = None,
        batch_chunk_size: int | None = None,
    ) -> None:
        self.models = dict(models)
        self.unavailable = dict(unavailable)
        self.default_model = default_model
        self.served = list(served)
        self.index = index
        self.models_dir = models_dir
        self.metrics_dir = metrics_dir
        self.default_k = default_k
        self.limits = limits
        self.batch_chunk_size = batch_chunk_size  # None: a batch is a single model call
        self.similarity_enabled = similarity_enabled
        self.similarity_reason = similarity_reason
        self.checkpoints_dir = checkpoints_dir  # training checkpoints: not part of a model's size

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
            except Exception as exc:  # any broken artefact must not prevent the startup
                unavailable[name] = _short_reason(exc)
                logger.warning(
                    "Model %s unavailable (%s): %s: %s",
                    name,
                    unavailable[name],
                    type(exc).__name__,
                    exc,
                )
            else:
                logger.info("Model %s loaded", name)

        index, reason = None, SIMILARITY_DISABLED
        if serving.similarity:
            index, reason = cls._load_index(cfg, models.get(ENCODER_MODEL))
        return cls(
            models,
            unavailable,
            default_model=serving.default_model,
            served=serving.models,
            index=index,
            models_dir=cfg.paths.models_dir,
            metrics_dir=cfg.paths.metrics_dir,
            default_k=cfg.search.k,
            limits=serving.upload_limits,
            batch_chunk_size=serving.batch_chunk_size,
            similarity_enabled=serving.similarity,
            similarity_reason=reason,
            checkpoints_dir=cfg.paths.distilbert_checkpoints,
        )

    @staticmethod
    def _load_index(cfg: Config, minilm: TagModel | None) -> tuple[SimilarityIndex | None, str]:
        """The index sharing the encoder of the loaded ``minilm_linear``, or why there is none.

        The short reason is returned; the detailed one is logged.
        """
        path = cfg.paths.similarity_index
        if minilm is None:
            logger.warning(
                "Similarity search unavailable: %s is not loaded (its encoder embeds the queries)",
                ENCODER_MODEL,
            )
            return None, SIMILARITY_NO_ENCODER
        if not (path / INDEX_META_FILE).exists():
            logger.warning(
                "Similarity search unavailable: %s not found; build it with `make index`", path
            )
            return None, SIMILARITY_INDEX_MISSING
        expected = minilm.params["encoder"]  # type: ignore[attr-defined]
        try:
            index = SimilarityIndex.load(path, encoder=minilm.encoder)  # type: ignore[attr-defined]
        except Exception as exc:  # a broken index must not prevent the startup
            logger.warning(
                "Similarity search unavailable: cannot load %s: %s: %s",
                path,
                type(exc).__name__,
                exc,
            )
            return None, SIMILARITY_INDEX_FAILED
        if index.encoder_name != expected:
            logger.warning(
                "Similarity search unavailable: index built with encoder %r but %s uses %r; "
                "rebuild it with `make index`",
                index.encoder_name,
                ENCODER_MODEL,
                expected,
            )
            return None, SIMILARITY_ENCODER_MISMATCH
        return index, ""

    def warm_up(self) -> None:
        """Load the ``minilm_linear`` encoder now, so that no request pays for its loading.

        On failure (Degraded mode), ``minilm_linear`` and the similarity index, which shares
        its encoder, become unavailable; the full error is logged.
        """
        encoder = getattr(self.models.get(ENCODER_MODEL), "encoder", None)
        if encoder is None:
            return
        try:
            encoder.encode(["warm up"])
        except Exception as exc:  # a broken encoder must not prevent the startup
            logger.warning(
                "Model %s unavailable (%s): %s: %s",
                ENCODER_MODEL,
                REASON_ENCODER_FAILED,
                type(exc).__name__,
                exc,
            )
            del self.models[ENCODER_MODEL]
            self.unavailable[ENCODER_MODEL] = REASON_ENCODER_FAILED
            if self.index is not None:
                self.index, self.similarity_reason = None, SIMILARITY_NO_ENCODER
        else:
            logger.info("Encoder of %s loaded", ENCODER_MODEL)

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
                    size_mb=(
                        dir_size_mb(model_dir, exclude=self.checkpoints_dir)
                        if model_dir.is_dir()
                        else None
                    ),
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

    def suggest(
        self, title: str, model: str | None, top_k: int, threshold: float | None = None
    ) -> PredictResponse:
        """Suggestion of ``model`` for ``title``: the ``top_k`` best-scored labels.

        ``threshold`` (global mode) replaces every per-tag threshold for ``above_threshold``.
        """
        name = self._resolve(model)
        tag_model = self.models[name]
        start = time.perf_counter()
        scores = np.asarray(tag_model.predict_proba([title]))
        tags = _rank(tag_model, scores, top_k, threshold)[0]
        latency_ms = _elapsed_ms(start)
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
        return PredictResponse(
            model=name,
            tags=tags,
            latency_ms=latency_ms,
            threshold_mode="calibrated" if threshold is None else "global",
            threshold_used=threshold,
        )

    def suggest_batch(
        self,
        titles: list[str],
        model: str | None,
        top_k: int,
        *,
        source: Literal["json", "file"],
        threshold: float | None = None,
    ) -> BatchPredictResponse:
        """Suggestion of ``model`` for each title of a Lot de titres.

        The model receives ``batch_chunk_size`` titles at a time, which bounds the memory of the
        features and embeddings. Each title gets exactly the Suggestion ``suggest`` would give it
        alone. The event logged carries the counts only: never a title, a tag or a file name.

        Raises:
            PayloadTooLargeError: more than ``limits.max_titles`` titles (413).
        """
        check_batch_size(len(titles), self.limits)
        name = self._resolve(model)
        tag_model = self.models[name]
        start = time.perf_counter()
        step = self.batch_chunk_size or len(titles)
        rankings = [
            ranking
            for first in range(0, len(titles), step)
            for ranking in _rank(
                tag_model,
                np.asarray(tag_model.predict_proba(titles[first : first + step])),
                top_k,
                threshold,
            )
        ]
        latency_ms = _elapsed_ms(start)
        logger.info(
            "batch_prediction",
            extra={
                "event": "batch_prediction",
                "model": name,
                "n_titles": len(titles),
                "latency_ms": latency_ms,
                "source": source,
            },
        )
        return BatchPredictResponse(
            model=name,
            n_titles=len(titles),
            predictions=[
                TitlePrediction(index=i, title=title, tags=tags)
                for i, (title, tags) in enumerate(zip(titles, rankings, strict=True))
            ],
            latency_ms=latency_ms,
            threshold_mode="calibrated" if threshold is None else "global",
            threshold_used=threshold,
        )

    def compare(self, title: str, top_k: int, threshold: float | None = None) -> CompareResponse:
        """Suggestions of every loaded model, in ``serving.yaml`` order."""
        loaded = [name for name in self.served if name in self.models]
        return CompareResponse(
            predictions=[self.suggest(title, name, top_k, threshold) for name in loaded]
        )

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
