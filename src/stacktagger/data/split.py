"""Iterative multi-label stratified split, done at the question (``post_id``) level."""

from __future__ import annotations

import logging
from collections.abc import Mapping

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.model_selection import ShuffleSplit

logger = logging.getLogger(__name__)


def _check_inputs(post_ids: np.ndarray, ratios: Mapping[str, float]) -> None:
    total = ratios["train"] + ratios["val"] + ratios["test"]
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1, got {total}")
    if len(np.unique(post_ids)) != len(post_ids):
        raise ValueError("post_ids contains duplicates")


def _check_parts(parts: dict[str, np.ndarray], post_ids: np.ndarray) -> None:
    union = np.concatenate(list(parts.values()))
    if len(np.unique(union)) != len(union) or set(union.tolist()) != set(post_ids.tolist()):
        raise RuntimeError("Split parts are not disjoint or do not cover all questions")


def stratified_split(
    post_ids: np.ndarray,
    Y: np.ndarray,
    ratios: Mapping[str, float],
    seed: int,
) -> dict[str, np.ndarray]:
    """Split questions into ``train`` / ``val`` / ``test`` with iterative stratification.

    A first split separates ``train`` from the rest (``val + test``); a second one, with
    the same seed, cuts the rest into ``val`` and ``test``. Returns sorted ``post_id`` arrays.

    Raises:
        ValueError: if the ratios do not sum to 1, if ``post_ids`` and ``Y`` differ in length
            or if ``post_ids`` has duplicates.
        RuntimeError: if the parts are not disjoint or do not cover the input.
    """
    post_ids = np.asarray(post_ids)
    if len(post_ids) != len(Y):
        raise ValueError(f"post_ids and Y must have the same length: {len(post_ids)} != {len(Y)}")
    _check_inputs(post_ids, ratios)

    rest_ratio = ratios["val"] + ratios["test"]
    first = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=rest_ratio, random_state=seed)
    train_idx, rest_idx = next(first.split(np.zeros(len(Y)), Y))

    second = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=ratios["test"] / rest_ratio, random_state=seed
    )
    val_rel, test_rel = next(second.split(np.zeros(len(rest_idx)), Y[rest_idx]))

    parts = {
        "train": np.sort(post_ids[train_idx]),
        "val": np.sort(post_ids[rest_idx[val_rel]]),
        "test": np.sort(post_ids[rest_idx[test_rel]]),
    }
    _check_parts(parts, post_ids)
    _log_sizes(parts, seed)
    return parts


def _log_sizes(parts: dict[str, np.ndarray], seed: int) -> None:
    logger.info(
        "Split (seed=%d): %s",
        seed,
        " ".join(f"{name}={len(ids)}" for name, ids in parts.items()),
    )


def random_split(
    post_ids: np.ndarray,
    ratios: Mapping[str, float],
    seed: int,
) -> dict[str, np.ndarray]:
    """Split questions at random into ``train`` / ``val`` / ``test``, without stratification.

    Same two-step convention as :func:`stratified_split`, with ``ShuffleSplit``: ``train``
    against the rest (``val + test``), then the rest cut with the same seed. Used for the
    Negatives of the v2 split, which have no labels to stratify on. Returns sorted arrays.

    Raises:
        ValueError: if the ratios do not sum to 1, if ``post_ids`` has duplicates or if
            there are too few ids to fill every part.
        RuntimeError: if the parts are not disjoint or do not cover the input.
    """
    post_ids = np.asarray(post_ids)
    _check_inputs(post_ids, ratios)

    rest_ratio = ratios["val"] + ratios["test"]
    first = ShuffleSplit(n_splits=1, test_size=rest_ratio, random_state=seed)
    train_idx, rest_idx = next(first.split(post_ids))
    second = ShuffleSplit(n_splits=1, test_size=ratios["test"] / rest_ratio, random_state=seed)
    val_rel, test_rel = next(second.split(rest_idx))

    parts = {
        "train": np.sort(post_ids[train_idx]),
        "val": np.sort(post_ids[rest_idx[val_rel]]),
        "test": np.sort(post_ids[rest_idx[test_rel]]),
    }
    empty = [name for name, ids in parts.items() if len(ids) == 0]
    if empty:
        raise ValueError(f"Too few ids ({len(post_ids)}) to fill the parts {empty}")
    _check_parts(parts, post_ids)
    _log_sizes(parts, seed)
    return parts
