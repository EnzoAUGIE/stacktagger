"""Pure functions turning the long raw table into the wide, labelled question table."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd


def clean_title(title: str) -> str:
    """Strip and collapse whitespace; nothing else (case and ``# + . -`` are preserved)."""
    return " ".join(title.split())


def to_wide(df_long: pd.DataFrame) -> pd.DataFrame:
    """Pivot the long table into one row per question: ``post_id``, ``title``, ``tags``.

    Tags are ordered by ``tag_position``, titles are cleaned, rows are sorted by ``post_id``.

    Raises:
        ValueError: if a ``post_id`` carries several different titles.
    """
    n_titles = df_long.groupby("post_id")["title"].nunique()
    inconsistent = n_titles[n_titles > 1].index.tolist()
    if inconsistent:
        raise ValueError(f"post_id with several different titles: {inconsistent}")

    ordered = df_long.sort_values(["post_id", "tag_position"], kind="stable")
    wide = ordered.groupby("post_id", sort=True).agg(
        title=("title", "first"),
        tags=("tag_name", list),
    )
    wide["title"] = wide["title"].map(clean_title)
    return wide.reset_index()[["post_id", "title", "tags"]]


def select_top_labels(wide: pd.DataFrame, top_k: int) -> tuple[list[str], dict[str, int]]:
    """Return the ``top_k`` most frequent tags and their question counts.

    Ordered by decreasing question count, then by increasing name on ties.
    """
    counter: Counter[str] = Counter()
    for tags in wide["tags"]:
        counter.update(set(tags))
    ranked = sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    labels = [tag for tag, _ in ranked]
    return labels, dict(ranked)


def add_labels(wide: pd.DataFrame, labels: Sequence[str]) -> pd.DataFrame:
    """Add a ``labels`` column: the question's tags in the label space, in ``labels`` order.

    Every question is kept; out-of-space questions get an empty list.
    """
    result = wide.copy()
    tag_sets = [set(tags) for tags in wide["tags"]]
    result["labels"] = [[label for label in labels if label in tags] for tags in tag_sets]
    return result


def binarize(label_lists: Sequence[Sequence[str]], labels: Sequence[str]) -> np.ndarray:
    """Multi-hot encode ``label_lists`` into an ``int8`` matrix with columns in ``labels`` order."""
    index = {label: j for j, label in enumerate(labels)}
    Y = np.zeros((len(label_lists), len(labels)), dtype=np.int8)
    for i, row in enumerate(label_lists):
        for label in row:
            Y[i, index[label]] = 1
    return Y
