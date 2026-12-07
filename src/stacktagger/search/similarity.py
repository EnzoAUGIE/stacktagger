"""Similarity index over the titles of every question (T09).

The vectors come from the MiniLM encoder of ``minilm_linear`` (``models.minilm_linear``
section, the single source of truth for the encoder) through the shared embeddings cache, so
the index never re-encodes the dataset when the cache matches. The index stores no copy of the
encoder: it is handed the one of the loaded ``minilm_linear`` model.

``python -m stacktagger.search.similarity`` (``make index``) builds and saves the index, then
measures Tag-overlap@k once on the Test questions (no tuning) into ``paths.similarity_report``.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stacktagger.config import Config, load_config, set_global_seed, setup_logging
from stacktagger.data.load import load_dataset, load_split
from stacktagger.models.encoder import SentenceEncoder, TextEncoder
from stacktagger.models.minilm_linear import ENCODER_DIR, build_embeddings_cache

logger = logging.getLogger(__name__)

REPORT_SCHEMA_VERSION = 1
OVERLAP_SPLIT = "test"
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

    def neighbours_of_rows(self, rows: np.ndarray, k: int) -> np.ndarray:
        """Rows of the ``k`` (at most ``n - 1``) nearest neighbours of each indexed row, best
        first, shape ``(len(rows), k)``; a row is never its own neighbour.
        """
        rows = np.asarray(rows, dtype=np.int64)
        scores = self.embeddings[rows] @ self.embeddings.T
        scores[np.arange(len(rows)), rows] = -np.inf
        k = min(k, self.n - 1)
        return np.array([_top_k(row_scores, k) for row_scores in scores], dtype=np.int64).reshape(
            len(rows), k
        )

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


def tag_overlap_at_k(index: SimilarityIndex, post_ids: list[int], k: int) -> float:
    """Mean, over ``post_ids``, of the share of their ``k`` nearest indexed questions (the
    question itself excluded) that have at least one Tag in common with them.
    """
    rows = index.rows_of(post_ids)
    neighbours = index.neighbours_of_rows(rows, k)
    shares = []
    for row, found in zip(rows, neighbours, strict=True):
        own = set(index.tags[row])
        shares.append(np.mean([bool(own & set(index.tags[n])) for n in found]))
    return float(np.mean(shares))


def _query_latency_ms(index: SimilarityIndex, titles: list[str], cfg: Config) -> dict[str, float]:
    """p50 / p95 latency in ms of one ``query`` (encoding included)."""
    lat = cfg.evaluation.latency
    for i in range(lat.n_warmup):
        index.query(titles[i % len(titles)], cfg.search.k)
    times = []
    for i in range(lat.n_runs):
        start = time.perf_counter()
        index.query(titles[i % len(titles)], cfg.search.k)
        times.append((time.perf_counter() - start) * 1000.0)
    p50, p95 = np.percentile(times, [50, 95])
    return {"p50": float(p50), "p95": float(p95)}


def run_index(cfg: Config, encoder: TextEncoder) -> dict[str, Any]:
    """Build and save the index, measure Tag-overlap@k on Test and the query latency.

    Writes the report to ``paths.similarity_report`` and returns it.
    """
    index = build_index(cfg, encoder)
    index.save(cfg.paths.similarity_index)
    test = load_split(cfg, OVERLAP_SPLIT)
    k = cfg.search.k
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "encoder": index.encoder_name,
        "n_indexed": index.n,
        "k": k,
        "split": OVERLAP_SPLIT,
        "n_queries": len(test.post_ids),
        "tag_overlap_at_k": tag_overlap_at_k(index, test.post_ids.tolist(), k),
        "query_latency_ms": _query_latency_ms(index, test.titles, cfg),
    }
    path = cfg.paths.similarity_report
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Tag-overlap@%d on %s = %.4f; index saved to %s, report to %s",
        k,
        OVERLAP_SPLIT,
        report["tag_overlap_at_k"],
        cfg.paths.similarity_index,
        path,
    )
    return report


def default_encoder(cfg: Config) -> SentenceEncoder:
    """The encoder saved with ``minilm_linear`` (offline), else its Hub identifier."""
    params = cfg.models[ENCODER_MODEL]
    options = {"batch_size": params["batch_size"], "normalize": params["normalize_embeddings"]}
    encoder_dir = cfg.paths.models_dir / ENCODER_MODEL / ENCODER_DIR
    if encoder_dir.is_dir():
        return SentenceEncoder.load(encoder_dir, **options)
    logger.warning(
        "%s not found: using the encoder %r from the Hugging Face Hub or cache; retrain "
        "minilm_linear to save it with the model.",
        encoder_dir,
        params["encoder"],
    )
    return SentenceEncoder(params["encoder"], **options)


def main() -> int:
    """CLI entry point (``make index``)."""
    cfg = load_config()
    setup_logging()
    set_global_seed(cfg.seed)
    run_index(cfg, default_encoder(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
