"""Build the v2 dataset and its split: v1 data plus the recent questions, Negatives included.

The v2 Split is made of three populations: the historical questions (the v1 split, unchanged),
the recent questions that have at least one label of the v1 label space (stratified split) and
the Negatives, the recent questions with none (random split, apart). Nothing here reads a
report: the split depends only on the questions, the v1 label space, the ratios and the seed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from stacktagger.config import Config, load_base_config, load_config, set_global_seed, setup_logging
from stacktagger.data.make_dataset import _write_json
from stacktagger.data.preprocess import add_labels, binarize
from stacktagger.data.recent import load_recent
from stacktagger.data.split import random_split, stratified_split

logger = logging.getLogger(__name__)

HISTORICAL_SOURCE = "historical"
RECENT_SOURCE = "recent"
PARTS = ("train", "val", "test")
CATEGORIES = ("historical", "recent_labelled", "recent_negative")
NEGATIVE_SPLIT_NOTE = (
    "random_split (ShuffleSplit en 2 étapes, seed), séparé du split stratifié des étiquetées"
)
METHODS = {
    "historical": "split v1 (data/processed/splits.json), inchangé",
    "recent_labelled": "stratified_split (stratification itérative multi-label, 2 étapes, seed)",
    "recent_negative": NEGATIVE_SPLIT_NOTE,
}


@dataclass(frozen=True)
class DatasetV2Summary:
    """Sizes of the v2 split and the number of test titles also found in train or val."""

    composition: dict[str, dict[str, int]]  # part -> category -> number of questions
    n_duplicate_titles: int


def _sha256_of_ids(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def _historical_frame(base: Config) -> pd.DataFrame:
    historical = pd.read_parquet(base.paths.dataset)
    return pd.DataFrame(
        {
            "post_id": historical["post_id"].astype(str),
            "title": historical["title"],
            "tags": [list(tags) for tags in historical["tags"]],
            "labels": [list(labels) for labels in historical["labels"]],
            "source": HISTORICAL_SOURCE,
        }
    )


def _recent_frame(cfg: Config, labels: list[str]) -> pd.DataFrame:
    recent, _ = load_recent(cfg.paths.recent_csv)
    recent = add_labels(recent, labels)
    return recent[["post_id", "title", "tags", "labels", "source"]]


def _split_recent(
    recent: pd.DataFrame, labels: list[str], cfg: Config
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Stratified split of the labelled questions, random split of the Negatives (apart)."""
    ratios = {"train": cfg.split.train, "val": cfg.split.val, "test": cfg.split.test}
    has_label = recent["labels"].map(len) > 0
    labelled, negatives = recent[has_label], recent[~has_label]
    Y = binarize(labelled["labels"].tolist(), labels)
    labelled_parts = stratified_split(labelled["post_id"].to_numpy(), Y, ratios, cfg.seed)
    negative_parts = random_split(negatives["post_id"].to_numpy(), ratios, cfg.seed)
    return labelled_parts, negative_parts


def _check(
    categories: dict[str, dict[str, list[str]]],
    recent: pd.DataFrame,
    historical_out_of_space: set[str],
    v1_test: set[str],
) -> None:
    """Raise ``RuntimeError`` if the split breaks one of its invariants."""
    ids = {part: set().union(*map(set, cats.values())) for part, cats in categories.items()}
    if ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]:
        raise RuntimeError("v2 split parts are not disjoint")
    if v1_test & (ids["train"] | ids["val"]):
        raise RuntimeError("a v1 Test question is in the v2 train or val part")
    in_split = ids["train"] | ids["val"] | ids["test"]
    recent_ids = set(recent["post_id"])
    placed = [i for part in categories.values() for i in part["recent_labelled"]]
    placed += [i for part in categories.values() for i in part["recent_negative"]]
    if len(placed) != len(set(placed)) or set(placed) != recent_ids:
        raise RuntimeError("every recent question must be in exactly one part")
    if in_split & historical_out_of_space:
        raise RuntimeError("a historical out-of-space question is in the split")
    if not all(i.startswith("r-") for i in ids["test"]):
        raise RuntimeError("the v2 test part must contain recent questions only")
    for part, cats in categories.items():
        if not cats["recent_labelled"] or not cats["recent_negative"]:
            raise RuntimeError(f"part {part!r} needs a labelled and a Negative recent question")


def _label_counts(dataset: pd.DataFrame, ids: list[str], labels: list[str]) -> dict[str, int]:
    rows = dataset.set_index("post_id").loc[ids]
    Y = binarize(rows["labels"].tolist(), labels)
    return {label: int(n) for label, n in zip(labels, Y.sum(axis=0), strict=True)}


def build_dataset_v2(cfg: Config) -> DatasetV2Summary:
    """Write ``dataset``, ``labels``, ``splits`` of the v2 config and the split report.

    ``cfg`` is the v2 config; the v1 files are read through ``load_base_config`` (read only).

    Raises:
        ValueError: ``cfg`` has no base config, or there are too few Negatives for a part.
        RuntimeError: an invariant of the split is broken (see ``_check``).
    """
    base = load_base_config(cfg)
    labels_payload = json.loads(base.paths.labels.read_text(encoding="utf-8"))
    labels = list(labels_payload["labels"])
    v1_splits = json.loads(base.paths.splits.read_text(encoding="utf-8"))

    historical = _historical_frame(base)
    recent = _recent_frame(cfg, labels)
    labelled_parts, negative_parts = _split_recent(recent, labels, cfg)

    categories = {
        part: {
            "historical": [str(i) for i in v1_splits[part]] if part != "test" else [],
            "recent_labelled": labelled_parts[part].tolist(),
            "recent_negative": negative_parts[part].tolist(),
        }
        for part in PARTS
    }
    historical_out = set(historical.loc[historical["labels"].map(len) == 0, "post_id"])
    v1_test = {str(i) for i in v1_splits["test"]}
    _check(categories, recent, historical_out, v1_test)

    dataset = pd.concat([historical, recent], ignore_index=True)
    composition = {
        part: {cat: len(ids) for cat, ids in cats.items()} for part, cats in categories.items()
    }
    splits_ids = {
        part: sorted(i for ids in cats.values() for i in ids) for part, cats in categories.items()
    }
    titles = dataset.set_index("post_id")["title"]
    seen = set(titles.loc[splits_ids["train"] + splits_ids["val"]])
    n_duplicate_titles = sum(title in seen for title in titles.loc[splits_ids["test"]])
    if n_duplicate_titles:
        logger.warning("%d test titles also appear in train or val", n_duplicate_titles)

    ratios = {"train": cfg.split.train, "val": cfg.split.val, "test": cfg.split.test}
    cfg.paths.dataset.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(cfg.paths.dataset, index=False)
    cfg.paths.labels.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base.paths.labels, cfg.paths.labels)
    _write_json(
        cfg.paths.splits,
        {
            "seed": cfg.seed,
            "ratios": ratios,
            **splits_ids,
            "composition": composition,
            "negative_split": NEGATIVE_SPLIT_NOTE,
        },
    )
    if cfg.paths.split_report is not None:
        _write_json(
            cfg.paths.split_report,
            _split_report(cfg, dataset, labels, categories, splits_ids, composition, ratios),
        )
    logger.info("v2 split composition: %s", composition)
    return DatasetV2Summary(composition=composition, n_duplicate_titles=n_duplicate_titles)


def _split_report(
    cfg: Config,
    dataset: pd.DataFrame,
    labels: list[str],
    categories: dict[str, dict[str, list[str]]],
    splits_ids: dict[str, list[str]],
    composition: dict[str, dict[str, int]],
    ratios: dict[str, float],
) -> dict[str, Any]:
    """Versioned summary: sizes, hashes, label counts for train and val, sizes only for test."""
    test_counts = _label_counts(dataset, splits_ids["test"], labels)
    return {
        "seed": cfg.seed,
        "ratios": ratios,
        "methods": METHODS,
        "composition": composition,
        "totals": {cat: sum(composition[part][cat] for part in PARTS) for cat in CATEGORIES},
        "sha256": {
            part: {cat: _sha256_of_ids(ids) for cat, ids in cats.items()}
            for part, cats in categories.items()
        },
        "train": {
            "n_questions": len(splits_ids["train"]),
            "label_counts": _label_counts(dataset, splits_ids["train"], labels),
        },
        "val": {
            "n_questions": len(splits_ids["val"]),
            "label_counts": _label_counts(dataset, splits_ids["val"], labels),
        },
        "test": {
            "n_questions": len(splits_ids["test"]),
            "n_labels_present": sum(n > 0 for n in test_counts.values()),
        },
    }


def main() -> None:
    """Entry point of ``make data-v2`` (``STACKTAGGER_CONFIG`` must name the v2 config)."""
    setup_logging()
    cfg = load_config()
    set_global_seed(cfg.seed)
    build_dataset_v2(cfg)


if __name__ == "__main__":
    main()
