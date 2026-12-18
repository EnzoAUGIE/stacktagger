"""Pure NumPy / scikit-learn metrics: classification, ranking, per-tag thresholds, bootstrap."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    label_ranking_average_precision_score,
)

from stacktagger.config import Config

_TOP_PREDICTED = 10  # labels listed in the out-of-space summary


def apply_thresholds(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Binarize scores with one threshold per tag: ``score >= threshold`` (int8)."""
    return (np.asarray(scores) >= np.asarray(thresholds)).astype(np.int8)


def classification_metrics(
    Y_true: np.ndarray, Y_pred: np.ndarray, labels: list[str]
) -> dict[str, float | dict[str, float]]:
    """Micro / macro / samples F1, Hamming loss and per-tag F1 (``zero_division=0``)."""
    per_tag = f1_score(Y_true, Y_pred, average=None, zero_division=0)
    return {
        "micro_f1": float(f1_score(Y_true, Y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(Y_true, Y_pred, average="macro", zero_division=0)),
        "samples_f1": float(f1_score(Y_true, Y_pred, average="samples", zero_division=0)),
        "hamming_loss": float(hamming_loss(Y_true, Y_pred)),
        "per_tag_f1": {tag: float(v) for tag, v in zip(labels, per_tag, strict=True)},
    }


def _top_k_hits(Y_true: np.ndarray, scores: np.ndarray, k: int) -> np.ndarray:
    """Number of true labels among the top-k per question (stable sort: ties -> lowest index)."""
    n_labels = np.asarray(scores).shape[1]
    if not 1 <= k <= n_labels:
        raise ValueError(f"k={k} must be between 1 and the number of labels ({n_labels})")
    top = np.argsort(-np.asarray(scores), axis=1, kind="stable")[:, :k]
    return np.take_along_axis(np.asarray(Y_true), top, axis=1).sum(axis=1)


def precision_at_k(Y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Mean over questions of |top-k ∩ true| / k.

    The denominator is always ``k``, so the score is capped at ``mean(min(|true|, k)) / k``:
    when k exceeds the average number of true labels per question, even a perfect ranking
    scores below 1 (e.g. P@3 <= mean(min(|true|, 3)) / 3). Read it with that bound in mind.

    Raises:
        ValueError: if ``k`` is not between 1 and the number of labels.
    """
    return float(np.mean(_top_k_hits(Y_true, scores, k) / k))


def precision_at_k_upper_bound(Y_true: np.ndarray, k: int) -> float:
    """Best reachable P@k for these labels: ``mean(min(|true|, k)) / k`` (0.0 without question).

    Raises:
        ValueError: if ``k < 1``.
    """
    if k < 1:
        raise ValueError(f"k={k} must be >= 1")
    n_true = np.asarray(Y_true).sum(axis=1)
    if n_true.size == 0:
        return 0.0
    return float(np.mean(np.minimum(n_true, k)) / k)


def recall_at_k(Y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Mean over questions of |top-k ∩ true| / |true|; questions without label are ignored."""
    n_true = np.asarray(Y_true).sum(axis=1)
    mask = n_true > 0
    if not mask.any():
        return 0.0
    return float(np.mean(_top_k_hits(Y_true, scores, k)[mask] / n_true[mask]))


def ranking_metrics(Y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Threshold-free metrics: P@1, P@3, R@3 and label ranking average precision."""
    return {
        "precision_at_1": precision_at_k(Y_true, scores, 1),
        "precision_at_3": precision_at_k(Y_true, scores, 3),
        "recall_at_3": recall_at_k(Y_true, scores, 3),
        "lrap": float(label_ranking_average_precision_score(Y_true, scores)),
    }


def threshold_grid(cfg: Config) -> np.ndarray:
    """Increasing grid ``[grid_start, grid_stop]`` by ``grid_step``, rounded to 6 decimals."""
    t = cfg.thresholds
    n_steps = int(round((t.grid_stop - t.grid_start) / t.grid_step))
    return np.round(t.grid_start + t.grid_step * np.arange(n_steps + 1), 6)


def optimize_thresholds(
    Y_val: np.ndarray, scores_val: np.ndarray, grid: np.ndarray, default: float
) -> np.ndarray:
    """Per tag, the smallest grid threshold maximizing that tag's F1 on validation data.

    A tag without positive, or whose best F1 is 0, gets ``default`` (ADR 0004).
    """
    Y_val = np.asarray(Y_val)
    scores_val = np.asarray(scores_val)
    thresholds = np.full(Y_val.shape[1], default, dtype=float)
    for j in range(Y_val.shape[1]):
        y = Y_val[:, j].astype(bool)
        if not y.any():
            continue
        pred = scores_val[:, j, None] >= grid[None, :]  # (n, n_grid)
        tp = (pred & y[:, None]).sum(axis=0)
        fp = (pred & ~y[:, None]).sum(axis=0)
        fn = y.sum() - tp
        f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        best = int(np.argmax(f1))  # first maximum = smallest threshold
        if f1[best] > 0:
            thresholds[j] = grid[best]
    return thresholds


def bootstrap_ci(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the micro-F1, resampling questions with replacement."""
    Y_true = np.asarray(Y_true).astype(bool)
    Y_pred = np.asarray(Y_pred).astype(bool)
    tp = (Y_true & Y_pred).sum(axis=1)
    pred = Y_pred.sum(axis=1)
    true = Y_true.sum(axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(Y_true), size=(n_resamples, len(Y_true)))
    tp_s, denom = tp[idx].sum(axis=1), pred[idx].sum(axis=1) + true[idx].sum(axis=1)
    f1 = np.where(denom > 0, 2 * tp_s / np.maximum(denom, 1), 0.0)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(f1, [alpha, 1.0 - alpha])
    return float(low), float(high)


def labelled_mask(Y: np.ndarray) -> np.ndarray:
    """``(n,)`` boolean mask of the questions that have at least one label."""
    return np.asarray(Y).sum(axis=1) > 0


def out_of_space_metrics(Y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    """What a model predicts on out-of-space questions (those without any label of the space).

    Every prediction is a false positive. ``rate_any_prediction`` is the share of questions with
    at least one label above its threshold; the rates are ``None`` without question.
    """
    Y_pred = np.asarray(Y_pred)
    n = int(len(Y_pred))
    predicted = Counter(
        {tag: int(count) for tag, count in zip(labels, Y_pred.sum(axis=0), strict=True) if count}
    )
    ranked = sorted(predicted.items(), key=lambda item: (-item[1], item[0]))[:_TOP_PREDICTED]
    return {
        "n_questions": n,
        "rate_any_prediction": float((Y_pred.sum(axis=1) > 0).mean()) if n else None,
        "mean_predicted_labels": float(Y_pred.sum(axis=1).mean()) if n else None,
        "top_predicted_tags": [{"tag": tag, "n_questions": count} for tag, count in ranked],
    }


def bootstrap_rate_ci(
    flags: np.ndarray, n_resamples: int, confidence: float, seed: int
) -> tuple[float, float]:
    """Percentile bootstrap CI of a proportion, resampling questions with replacement."""
    flags = np.asarray(flags).astype(float)
    if len(flags) == 0:
        raise ValueError("bootstrap_rate_ci needs at least one question")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(flags), size=(n_resamples, len(flags)))
    rates = flags[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(rates, [alpha, 1.0 - alpha])
    return float(low), float(high)
