"""Build ``data/processed/``: dataset parquet, label space and the single shared split."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stacktagger.config import Config, load_config, set_global_seed, setup_logging
from stacktagger.data.load import load_raw
from stacktagger.data.preprocess import add_labels, binarize, select_top_labels, to_wide
from stacktagger.data.split import stratified_split

logger = logging.getLogger(__name__)

NULL_TAG = "null"


@dataclass(frozen=True)
class DatasetSummary:
    """Headline counts of a ``build_dataset`` run."""

    n_rows: int
    n_questions: int
    n_tags: int
    n_null_rows: int
    n_labelled: int
    n_out_of_space: int
    split_sizes: dict[str, int]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write deterministic JSON (sorted keys, 2-space indent) so reruns are byte-identical."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _log_label_distribution(
    labels: list[str], Y: np.ndarray, rows_by_split: dict[str, np.ndarray]
) -> None:
    per_split = {name: Y[rows].sum(axis=0) for name, rows in rows_by_split.items()}
    present = sum(all(per_split[name][j] > 0 for name in per_split) for j in range(len(labels)))
    logger.info("%d/%d labels present in each split", present, len(labels))
    logger.info("Label distribution per split:")
    for j, label in enumerate(labels):
        logger.info(
            "  %-24s %5d %5d %5d",
            label,
            per_split["train"][j],
            per_split["val"][j],
            per_split["test"][j],
        )


def build_dataset(cfg: Config) -> DatasetSummary:
    """Run the whole data pipeline and write ``dataset``, ``labels`` and ``splits`` artifacts.

    The Top-K label space is computed on all questions, then only the labelled questions are
    split (stratified, at ``post_id`` level) with the seed and ratios of ``cfg``.
    """
    raw = load_raw(cfg.paths.raw_csv)
    n_null_rows = int((raw["tag_name"] == NULL_TAG).sum())
    logger.info("Tag %r kept: %d rows", NULL_TAG, n_null_rows)

    wide = to_wide(raw)
    labels, counts = select_top_labels(wide, cfg.labels.top_k)
    dataset = add_labels(wide, labels)

    labelled = dataset[dataset["labels"].map(len) > 0].reset_index(drop=True)
    n_labelled = len(labelled)
    n_out = len(dataset) - n_labelled
    Y = binarize(labelled["labels"].tolist(), labels)
    logger.info(
        "Label space: top-%d tags (min count %d); %d labelled questions (%.1f%%), "
        "%d out of label space; %.3f labels/question",
        len(labels),
        min(counts.values()),
        n_labelled,
        100 * n_labelled / len(dataset),
        n_out,
        Y.sum() / n_labelled,
    )

    post_ids = labelled["post_id"].to_numpy(dtype=np.int64)
    ratios = {"train": cfg.split.train, "val": cfg.split.val, "test": cfg.split.test}
    parts = stratified_split(post_ids, Y, ratios, cfg.seed)
    row_of = {int(p): i for i, p in enumerate(post_ids)}
    rows_by_split = {name: np.array([row_of[int(p)] for p in ids]) for name, ids in parts.items()}
    _log_label_distribution(labels, Y, rows_by_split)

    cfg.paths.dataset.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(cfg.paths.dataset, index=False)
    _write_json(cfg.paths.labels, {"top_k": cfg.labels.top_k, "labels": labels, "counts": counts})
    _write_json(
        cfg.paths.splits,
        {
            "seed": cfg.seed,
            "ratios": ratios,
            **{name: ids.tolist() for name, ids in parts.items()},
        },
    )
    logger.info(
        "Wrote %s (%d rows), %s (%d labels), %s",
        cfg.paths.dataset,
        len(dataset),
        cfg.paths.labels,
        len(labels),
        cfg.paths.splits,
    )
    return DatasetSummary(
        n_rows=len(raw),
        n_questions=len(dataset),
        n_tags=int(raw["tag_name"].nunique()),
        n_null_rows=n_null_rows,
        n_labelled=n_labelled,
        n_out_of_space=n_out,
        split_sizes={name: len(ids) for name, ids in parts.items()},
    )


def main() -> None:
    """Entry point of ``make data``."""
    setup_logging()
    cfg = load_config()
    set_global_seed(cfg.seed)
    build_dataset(cfg)


if __name__ == "__main__":
    main()
