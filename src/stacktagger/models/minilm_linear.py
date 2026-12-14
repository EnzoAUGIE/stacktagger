"""M3: frozen MiniLM sentence embeddings and a one-vs-rest logistic regression head.

The embeddings of every question of the processed dataset are cached (``paths.embeddings``)
so that training and the similarity index (T09) do not re-encode them. ``sentence_transformers``
is imported lazily (``models.encoder``): this module imports and instantiates without the ``dl``
extra.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.multiclass import OneVsRestClassifier

from stacktagger.models.base import load_labels_and_thresholds, save_labels_and_thresholds
from stacktagger.models.context import ModelContext
from stacktagger.models.encoder import (
    EncoderRuntime,
    SentenceEncoder,
    TextEncoder,
    load_encoder,
)
from stacktagger.models.tfidf_linear import search_linear_head

logger = logging.getLogger(__name__)

HEAD_FILE = "head.joblib"
MINILM_FILE = "minilm.json"
ENCODER_DIR = "encoder"

Encode = Callable[[list[str]], np.ndarray]


def load_dataset_titles(dataset_path: Path) -> list[str]:
    """Titles of every question of the processed dataset, in parquet row order.

    Raises:
        FileNotFoundError: if the dataset has not been built.
    """
    if not dataset_path.exists():
        raise FileNotFoundError(f"{dataset_path} not found. Run `make data` first.")
    return pd.read_parquet(dataset_path, columns=["title"])["title"].tolist()


def _titles_sha256(titles: list[str]) -> str:
    return hashlib.sha256(json.dumps(titles, ensure_ascii=False).encode("utf-8")).hexdigest()


def build_embeddings_cache(
    dataset_titles: list[str],
    encode: Encode,
    cache_path: Path,
    *,
    encoder: str,
    normalize: bool,
) -> np.ndarray:
    """Embeddings of ``dataset_titles`` (one row per title, same order), cached on disk.

    The ``.npy`` cache is reused only if its metadata (``cache_path`` with a ``.json`` suffix)
    matches the encoder, ``normalize`` flag, number of rows and SHA-256 of the titles;
    otherwise the titles are encoded with ``encode`` and both files are rewritten.
    """
    meta_path = cache_path.with_suffix(".json")
    expected = {
        "encoder": encoder,
        "normalize_embeddings": normalize,
        "n_rows": len(dataset_titles),
        "titles_sha256": _titles_sha256(dataset_titles),
    }
    if cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if {key: meta.get(key) for key in expected} == expected:
            logger.info("Reusing embeddings cache %s", cache_path)
            return np.load(cache_path)
    logger.info("Encoding %d titles into %s", len(dataset_titles), cache_path)
    embeddings = np.asarray(encode(list(dataset_titles)))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embeddings)
    meta_path.write_text(
        json.dumps({**expected, "dim": int(embeddings.shape[1])}, indent=2), encoding="utf-8"
    )
    return embeddings


class MiniLMLinearModel:
    """Frozen MiniLM title embeddings with a one-vs-rest logistic regression head."""

    name = "minilm_linear"
    # ``registry.load_model`` passes the ``EncoderRuntime`` of the config to ``load``.
    uses_encoder_runtime = True

    def __init__(
        self,
        labels: list[str],
        params: dict[str, Any],
        seed: int,
        *,
        context: ModelContext | None = None,
        encoder: TextEncoder | None = None,
    ) -> None:
        self.labels = list(labels)
        self.params = dict(params)
        self.seed = seed
        self.context = context
        self.thresholds: np.ndarray | None = None
        self.head: OneVsRestClassifier | None = None
        self.best_: dict[str, Any] = {}
        self.search_results_: list[dict[str, Any]] = []
        self._encoder: TextEncoder = encoder or SentenceEncoder(
            self.params["encoder"],
            batch_size=self.params["batch_size"],
            normalize=self.params["normalize_embeddings"],
        )

    @property
    def encoder(self) -> TextEncoder:
        """The sentence encoder (shared with the similarity index by the API)."""
        return self._encoder

    @property
    def device(self) -> str | None:
        """Device of the encoder (``None`` until sentence-transformers has picked one)."""
        return getattr(self._encoder, "device", "cpu")

    def fit(
        self, X_train: list[str], Y_train: np.ndarray, X_val: list[str], Y_val: np.ndarray
    ) -> MiniLMLinearModel:
        """Embed Train and Val through the dataset cache, then search the head's C on Val."""
        if self.context is None:
            raise ValueError(
                "MiniLMLinearModel.fit requires a ModelContext; build the model with "
                "registry.create_model or pass context=ModelContext.from_config(cfg)"
            )
        ctx = self.context
        titles = load_dataset_titles(ctx.dataset_path)
        cache = build_embeddings_cache(
            titles,
            self._encode,
            ctx.embeddings_path,
            encoder=self.params["encoder"],
            normalize=self.params["normalize_embeddings"],
        )
        # A duplicated title has a single embedding, so keeping any of its rows is safe.
        row_of = {title: row for row, title in enumerate(titles)}
        found = search_linear_head(
            self._embed_from_cache(X_train, row_of, cache),
            np.asarray(Y_train),
            self._embed_from_cache(X_val, row_of, cache),
            np.asarray(Y_val),
            [("logreg", C) for C in self.params["search"]["C"]],
            self.params,
            np.asarray(ctx.threshold_grid),
            ctx.default_threshold,
            random_state=self.seed,
        )
        self.head, self.thresholds = found.estimator, found.thresholds
        self.best_, self.search_results_ = found.best, found.results
        return self

    def _embed_from_cache(
        self, texts: list[str], row_of: dict[str, int], cache: np.ndarray
    ) -> np.ndarray:
        """Cached embeddings of ``texts``; titles absent from the cache are encoded live."""
        embeddings = np.empty((len(texts), cache.shape[1]), dtype=cache.dtype)
        missing = []
        for i, text in enumerate(texts):
            row = row_of.get(text)
            if row is None:
                missing.append(i)
            else:
                embeddings[i] = cache[row]
        if missing:
            logger.info("Encoding %d titles absent from the embeddings cache", len(missing))
            embeddings[missing] = self._encode([texts[i] for i in missing])
        return embeddings

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Per-tag probabilities from live (uncached) embeddings, ``(len(texts), n_labels)``."""
        if self.head is None:
            raise ValueError("MiniLMLinearModel must be fitted or loaded before predicting")
        if len(texts) == 0:
            return np.zeros((0, len(self.labels)))
        return np.asarray(self.head.predict_proba(self._encode(list(texts))), dtype=float)

    def save(self, path: Path) -> None:
        """Write ``head.joblib``, ``labels_thresholds.json``, ``minilm.json`` and the encoder
        (``encoder/``), so that ``load`` needs neither the network nor the Hugging Face cache.
        """
        if self.head is None or self.thresholds is None:
            raise ValueError("MiniLMLinearModel must be fitted before being saved")
        save_labels_and_thresholds(path, self.labels, self.thresholds)
        joblib.dump(self.head, path / HEAD_FILE)
        payload = {
            "params": self.params,
            "seed": self.seed,
            "best": self.best_,
            "results": self.search_results_,
        }
        (path / MINILM_FILE).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._encoder.save(path / ENCODER_DIR)

    @classmethod
    def load(cls, path: Path, *, runtime: EncoderRuntime | None = None) -> MiniLMLinearModel:
        """Rebuild a fitted model from ``path`` without context; the encoder loads on CPU.

        The encoder is read offline from ``path/encoder`` and run by ``runtime`` (torch when
        ``None``). An artefact saved without it (before #25) falls back to the Hub identifier
        ``params["encoder"]`` (Hugging Face cache), with the torch backend only.

        Raises:
            FileNotFoundError: if a file of the artefact, or of the ONNX encoder, is missing.
        """
        labels, thresholds = load_labels_and_thresholds(path)
        payload = json.loads((path / MINILM_FILE).read_text(encoding="utf-8"))
        params = payload["params"]
        options = {"batch_size": params["batch_size"], "normalize": params["normalize_embeddings"]}
        encoder_dir = path / ENCODER_DIR
        runtime = runtime or EncoderRuntime()
        # The Hub fallback below needs torch: any other backend requires encoder/.
        if encoder_dir.is_dir() or runtime.backend != "torch":
            encoder = load_encoder(encoder_dir, runtime=runtime, **options)
        else:
            logger.warning(
                "%s has no %s/ directory: loading the encoder %r from the Hugging Face Hub "
                "or cache instead; retrain minilm_linear to save it with the model.",
                path,
                ENCODER_DIR,
                params["encoder"],
            )
            encoder = SentenceEncoder(params["encoder"], device="cpu", **options)
        model = cls(labels, params, payload["seed"], encoder=encoder)
        model.head = joblib.load(path / HEAD_FILE)
        model.thresholds = thresholds
        model.best_, model.search_results_ = payload["best"], payload["results"]
        return model

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Encode ``texts`` with the sentence encoder."""
        return self._encoder.encode(list(texts))
