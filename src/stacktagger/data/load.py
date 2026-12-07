"""Loading of the raw long-format CSV (one row per question/tag pair)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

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
