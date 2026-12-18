"""Loader of the recent questions dataset, normalised to the internal wide schema."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from stacktagger.data.preprocess import clean_title

logger = logging.getLogger(__name__)

RECENT_COLUMNS: tuple[str, ...] = ("question", "tag1", "tag2", "tag3", "tag4", "tag5")
RECENT_SOURCE = "recent"
RECENT_ID_PREFIX = "r-"
_TAG_COLUMNS = RECENT_COLUMNS[1:]
_UTF8_BOM = b"\xef\xbb\xbf"


@dataclass(frozen=True)
class RecentLoadStats:
    """Counts gathered while loading the recent file."""

    n_rows: int  # data rows read
    n_empty_questions: int  # dropped: empty title after cleaning
    n_tags_normalized: int  # non-empty cells whose value changed when normalised
    n_duplicate_tags: int  # duplicates removed within a question
    n_without_tags: int  # kept questions with no tag at all
    has_bom: bool  # the file starts with EF BB BF


def normalize_tag(raw: str) -> str:
    """Strip, lowercase and join inner whitespace runs with ``-`` (Stack Overflow convention)."""
    return "-".join(raw.lower().split())


def load_recent(path: Path) -> tuple[pd.DataFrame, RecentLoadStats]:
    """Read the recent CSV and return ``post_id``, ``title``, ``tags``, ``source`` columns.

    ``post_id`` is ``r-<n>``, ``n`` being the 1-based rank of the data row in the file (computed
    before any filtering). Rows keep the file order.

    Raises:
        ValueError: if the columns are not exactly ``RECENT_COLUMNS`` (e.g. wrong separator).
    """
    with path.open("rb") as handle:
        has_bom = handle.read(len(_UTF8_BOM)) == _UTF8_BOM
    raw = pd.read_csv(
        path,
        sep=";",
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        quotechar='"',
        doublequote=True,
    )
    if tuple(raw.columns) != RECENT_COLUMNS:
        raise ValueError(f"Expected columns {list(RECENT_COLUMNS)} in {path}, got {list(raw.columns)}")

    post_ids: list[str] = []
    titles: list[str] = []
    tag_lists: list[list[str]] = []
    n_empty = n_normalized = n_duplicates = n_without_tags = 0
    for rank, row in enumerate(raw.itertuples(index=False), start=1):
        title = clean_title(row[0])
        if not title:
            n_empty += 1
            continue
        tags: list[str] = []
        for cell in row[1:]:
            tag = normalize_tag(cell)
            if not tag:
                continue
            if tag != cell:
                n_normalized += 1
            if tag in tags:
                n_duplicates += 1
            else:
                tags.append(tag)
        n_without_tags += not tags
        post_ids.append(f"{RECENT_ID_PREFIX}{rank}")
        titles.append(title)
        tag_lists.append(tags)

    df = pd.DataFrame(
        {
            "post_id": post_ids,
            "title": titles,
            "tags": tag_lists,
            "source": RECENT_SOURCE,
        }
    )
    stats = RecentLoadStats(
        n_rows=len(raw),
        n_empty_questions=n_empty,
        n_tags_normalized=n_normalized,
        n_duplicate_tags=n_duplicates,
        n_without_tags=n_without_tags,
        has_bom=has_bom,
    )
    logger.info("Loaded recent questions from %s: %s", path, stats)
    return df, stats
