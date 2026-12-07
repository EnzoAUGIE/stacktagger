"""Similarity index over the titles of every question (T09).

The vectors come from the MiniLM encoder of ``minilm_linear`` (``models.minilm_linear``
section, the single source of truth for the encoder) through the shared embeddings cache, so
the index never re-encodes the dataset when the cache matches. The index stores no copy of the
encoder: it is handed the one of the loaded ``minilm_linear`` model.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from stacktagger.config import Config
from stacktagger.data.load import load_dataset
from stacktagger.models.encoder import TextEncoder
from stacktagger.models.minilm_linear import build_embeddings_cache

logger = logging.getLogger(__name__)

INDEX_SCHEMA_VERSION = 1
EMBEDDINGS_FILE = "embeddings.npy"
METADATA_FILE = "metadata.parquet"
INDEX_META_FILE = "index.json"
ENCODER_MODEL = "minilm_linear"


@dataclass(frozen=True)
class SimilarQuestion:
    """An indexed question close to a query title, with its cosine similarity."""

    post_id: int
    title: str
    tags: tuple[str, ...]
    score: float


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` largest values of ``scores`` (1-D), in decreasing order."""
    k = min(k, scores.shape[0])
    if k == 0:
        return np.empty(0, dtype=np.int64)
    candidates = np.argpartition(-scores, k - 1)[:k]
    return candidates[np.argsort(-scores[candidates], kind="stable")]


class SimilarityIndex:
    """L2-normalized title embeddings with their question metadata; cosine = dot product."""

    def __init__(
        self,
        embeddings: np.ndarray,
        post_ids: list[int],
        titles: list[str],
        tags: list[tuple[str, ...]],
        *,
        encoder: TextEncoder,
        encoder_name: str,
    ) -> None:
        if not len(embeddings) == len(post_ids) == len(titles) == len(tags):
            raise ValueError("embeddings, post_ids, titles and tags must have the same length")
        self.embeddings = _l2_normalize(embeddings)
        self.post_ids = [int(p) for p in post_ids]
        self.titles = list(titles)
        self.tags = [tuple(t) for t in tags]
        self.encoder = encoder
        self.encoder_name = encoder_name
        self._row_of = {p: i for i, p in enumerate(self.post_ids)}

    @property
    def n(self) -> int:
        """Number of indexed questions."""
        return len(self.post_ids)

    @property
    def dim(self) -> int:
        """Dimension of the embeddings."""
        return int(self.embeddings.shape[1])

    def rows_of(self, post_ids: list[int]) -> np.ndarray:
        """Index rows of ``post_ids``.

        Raises:
            KeyError: if a post id is not indexed.
        """
        return np.array([self._row_of[int(p)] for p in post_ids], dtype=np.int64)

    def _question(self, row: int, score: float) -> SimilarQuestion:
        return SimilarQuestion(self.post_ids[row], self.titles[row], self.tags[row], float(score))

    def query(self, title: str, k: int) -> list[SimilarQuestion]:
        """The ``k`` (at most ``n``) indexed questions closest to ``title``, best first."""
        vector = _l2_normalize(self.encoder.encode([title]))[0]
        scores = self.embeddings @ vector
        return [self._question(row, scores[row]) for row in _top_k(scores, k)]

    def save(self, path: Path) -> None:
        """Write ``embeddings.npy``, ``metadata.parquet`` and ``index.json`` into ``path``."""
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / EMBEDDINGS_FILE, self.embeddings)
        pd.DataFrame(
            {"post_id": self.post_ids, "title": self.titles, "tags": [list(t) for t in self.tags]}
        ).to_parquet(path / METADATA_FILE, index=False)
        meta = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "encoder": self.encoder_name,
            "n": self.n,
            "dim": self.dim,
        }
        (path / INDEX_META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, encoder: TextEncoder) -> SimilarityIndex:
        """Read an index written by ``save``; queries are encoded with ``encoder``.

        Raises:
            FileNotFoundError: if a file of the index is missing.
            ValueError: if ``index.json`` disagrees with the stored embeddings or metadata.
        """
        meta = json.loads((path / INDEX_META_FILE).read_text(encoding="utf-8"))
        embeddings = np.load(path / EMBEDDINGS_FILE)
        frame = pd.read_parquet(path / METADATA_FILE)
        for key, actual in (
            ("n", len(embeddings)),
            ("n", len(frame)),
            ("dim", embeddings.shape[1]),
        ):
            if meta[key] != actual:
                raise ValueError(
                    f"Inconsistent {path / INDEX_META_FILE}: {key}={meta[key]} but the stored "
                    f"index has {key}={actual}; rebuild it with `make index`."
                )
        return cls(
            embeddings,
            frame["post_id"].tolist(),
            frame["title"].tolist(),
            [tuple(str(t) for t in tags) for tags in frame["tags"]],
            encoder=encoder,
            encoder_name=meta["encoder"],
        )


def build_index(cfg: Config, encoder: TextEncoder) -> SimilarityIndex:
    """Index every question of ``paths.dataset`` (out-of-space ones included).

    Embeddings come from the ``paths.embeddings`` cache shared with ``minilm_linear``; titles
    are encoded with ``encoder`` only when the cache is missing or stale.
    """
    params = cfg.models[ENCODER_MODEL]
    dataset = load_dataset(cfg)
    titles = dataset["title"].tolist()
    embeddings = build_embeddings_cache(
        titles,
        encoder.encode,
        cfg.paths.embeddings,
        encoder=params["encoder"],
        normalize=params["normalize_embeddings"],
    )
    logger.info("Indexed %d questions (dim %d)", len(titles), embeddings.shape[1])
    return SimilarityIndex(
        embeddings,
        dataset["post_id"].tolist(),
        titles,
        [tuple(str(t) for t in tags) for tags in dataset["tags"]],
        encoder=encoder,
        encoder_name=params["encoder"],
    )
