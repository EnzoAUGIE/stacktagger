"""M3: frozen MiniLM sentence embeddings and a one-vs-rest logistic regression head.

The embeddings of every question of the processed dataset are cached (``paths.embeddings``)
so that training and the similarity index (T09) do not re-encode them. ``sentence_transformers``
is imported lazily: this module imports and instantiates without the ``dl`` extra.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stacktagger.models.context import ModelContext

logger = logging.getLogger(__name__)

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

    def __init__(
        self,
        labels: list[str],
        params: dict[str, Any],
        seed: int,
        *,
        context: ModelContext | None = None,
    ) -> None:
        self.labels = list(labels)
        self.params = dict(params)
        self.seed = seed
        self.context = context
        self.thresholds: np.ndarray | None = None
        self.device: str | None = None  # None: sentence-transformers picks the device
        self._encoder: Any = None

    def fit(
        self, X_train: list[str], Y_train: np.ndarray, X_val: list[str], Y_val: np.ndarray
    ) -> MiniLMLinearModel:
        """Embed Train and Val through the dataset embeddings cache."""
        if self.context is None:
            raise ValueError(
                "MiniLMLinearModel.fit requires a ModelContext; build the model with "
                "registry.create_model or pass context=ModelContext.from_config(cfg)"
            )
        ctx = self.context
        build_embeddings_cache(
            load_dataset_titles(ctx.dataset_path),
            self._encode,
            ctx.embeddings_path,
            encoder=self.params["encoder"],
            normalize=self.params["normalize_embeddings"],
        )
        return self

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Encode ``texts`` with the sentence-transformers encoder, loaded on first use."""
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "MiniLMLinearModel needs sentence-transformers: run `uv sync --extra dl`."
                ) from exc
            self._encoder = SentenceTransformer(self.params["encoder"], device=self.device)
            self.device = str(self._encoder.device)
        return np.asarray(
            self._encoder.encode(
                list(texts),
                batch_size=self.params["batch_size"],
                normalize_embeddings=self.params["normalize_embeddings"],
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
