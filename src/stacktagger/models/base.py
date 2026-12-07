"""The ``TagModel`` contract shared by every model, plus shared threshold I/O helpers.

This module must never import heavy dependencies (torch, transformers, ...).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from stacktagger.metrics import apply_thresholds

LABELS_THRESHOLDS_FILE = "labels_thresholds.json"


@runtime_checkable
class TagModel(Protocol):
    """A multi-label tag model: constructed as ``(labels, params, seed)``.

    ``fit`` learns on Train and tunes everything (hyperparameters, early stopping and
    per-tag ``thresholds``) on Val only. ``predict_proba`` returns shape ``(n, n_labels)``
    with values in [0, 1], and ``(0, n_labels)`` for an empty input.
    """

    name: str
    labels: list[str]
    thresholds: np.ndarray

    def fit(
        self, X_train: list[str], Y_train: np.ndarray, X_val: list[str], Y_val: np.ndarray
    ) -> TagModel: ...

    def predict_proba(self, texts: list[str]) -> np.ndarray: ...

    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path) -> TagModel: ...


def predict_tags(model: TagModel, texts: list[str]) -> np.ndarray:
    """Binary predictions with the model's per-tag thresholds (no "at least one tag" fallback)."""
    return apply_thresholds(model.predict_proba(texts), model.thresholds)


def save_labels_and_thresholds(path: Path, labels: list[str], thresholds: np.ndarray) -> None:
    """Write ``labels_thresholds.json`` into the directory ``path`` (created if needed)."""
    if len(labels) != len(thresholds):
        raise ValueError(f"{len(labels)} labels but {len(thresholds)} thresholds")
    path.mkdir(parents=True, exist_ok=True)
    payload = {"labels": list(labels), "thresholds": [float(t) for t in thresholds]}
    (path / LABELS_THRESHOLDS_FILE).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_labels_and_thresholds(path: Path) -> tuple[list[str], np.ndarray]:
    """Read ``labels_thresholds.json`` from the directory ``path``.

    Raises:
        ValueError: if labels and thresholds have inconsistent lengths.
    """
    payload = json.loads((path / LABELS_THRESHOLDS_FILE).read_text(encoding="utf-8"))
    labels, thresholds = list(payload["labels"]), np.asarray(payload["thresholds"], dtype=float)
    if len(labels) != len(thresholds):
        raise ValueError(
            f"Inconsistent {LABELS_THRESHOLDS_FILE}: {len(labels)} labels, "
            f"{len(thresholds)} thresholds"
        )
    return labels, thresholds
