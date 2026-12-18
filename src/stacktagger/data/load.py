"""Loading of the raw long-format CSV (one row per question/tag pair)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from stacktagger.config import Config
from stacktagger.data.preprocess import binarize

logger = logging.getLogger(__name__)

RAW_COLUMNS = ("post_id", "tag_name", "tag_id", "tag_position", "title")
_INT_COLUMNS = ("post_id", "tag_id", "tag_position")
_STR_COLUMNS = ("title", "tag_name")


def load_raw(path: Path) -> pd.DataFrame:
    """Read the raw CSV, keeping the literal ``null`` tag as a string (never NaN).

    Raises:
        ValueError: if an expected column is missing.
    """
    df = pd.read_csv(path, keep_default_na=False)
    missing = [col for col in RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    df = df.astype({**dict.fromkeys(_INT_COLUMNS, "int64"), **dict.fromkeys(_STR_COLUMNS, str)})
    logger.info(
        "Loaded %d rows: %d questions, %d distinct tags (%s)",
        len(df),
        df["post_id"].nunique(),
        df["tag_name"].nunique(),
        path,
    )
    return df


SPLIT_NAMES = ("train", "val", "test")
_MAKE_DATA_HINT = "Run `make data` first."


@dataclass(frozen=True)
class SplitData:
    """One Split: ids, cleaned titles (not lowercased) and the multi-hot label matrix."""

    post_ids: np.ndarray  # (n,) int64 for the v1 split, str for the v2 one ("r-<n>" ids)
    titles: list[str]
    Y: np.ndarray  # (n, n_labels) int8, columns in ``labels`` order
    labels: list[str]


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. {_MAKE_DATA_HINT}")
    return path


def load_dataset(cfg: Config) -> pd.DataFrame:
    """Read ``dataset.parquet`` (all questions: ``post_id``, ``title``, ``tags``, ``labels``)."""
    return pd.read_parquet(_require(cfg.paths.dataset))


def load_labels(cfg: Config) -> list[str]:
    """Read the ordered label space from ``labels.json``."""
    payload = json.loads(_require(cfg.paths.labels).read_text(encoding="utf-8"))
    return list(payload["labels"])


def load_split(cfg: Config, name: str) -> SplitData:
    """Load one Split (``train``, ``val`` or ``test``): the only data entry point for models.

    Raises:
        ValueError: if ``name`` is not a known split.
        FileNotFoundError: if ``make data`` has not been run.
    """
    if name not in SPLIT_NAMES:
        raise ValueError(f"Unknown split {name!r}; expected one of {list(SPLIT_NAMES)}")
    splits = json.loads(_require(cfg.paths.splits).read_text(encoding="utf-8"))
    labels = load_labels(cfg)
    dataset = load_dataset(cfg).set_index("post_id")
    post_ids = np.asarray(splits[name])
    rows = dataset.loc[post_ids]
    return SplitData(
        post_ids=post_ids,
        titles=rows["title"].tolist(),
        Y=binarize([list(x) for x in rows["labels"]], labels),
        labels=labels,
    )
