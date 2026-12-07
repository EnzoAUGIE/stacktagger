"""Fake ``TagModel`` implementations for tests (also used by the API tests, T10)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from stacktagger.models.base import load_labels_and_thresholds, save_labels_and_thresholds
from stacktagger.models.context import ModelContext


class ConstantModel:
    """Scores every question with the Train frequency of each label."""

    name = "constant"

    def __init__(
        self,
        labels: list[str],
        params: dict[str, Any],
        seed: int,
        *,
        context: ModelContext | None = None,
    ) -> None:
        self.labels = list(labels)
        self.params = params
        self.seed = seed
        self.context = context
        self.thresholds = np.full(len(self.labels), params.get("default_threshold", 0.5))
        self.frequencies = np.zeros(len(self.labels))

    def fit(
        self, X_train: list[str], Y_train: np.ndarray, X_val: list[str], Y_val: np.ndarray
    ) -> ConstantModel:
        self.frequencies = np.asarray(Y_train).mean(axis=0)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return np.tile(self.frequencies, (len(texts), 1)).reshape(len(texts), len(self.labels))

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        save_labels_and_thresholds(path, self.labels, self.thresholds)
        np.save(path / "frequencies.npy", self.frequencies)

    @classmethod
    def load(cls, path: Path) -> ConstantModel:
        labels, thresholds = load_labels_and_thresholds(path)
        model = cls(labels, {}, 0)
        model.thresholds = thresholds
        model.frequencies = np.load(path / "frequencies.npy")
        return model


class KeywordModel:
    """Scores 1.0 when the tag name appears in the lowercased title, else 0.0."""

    name = "keyword"

    def __init__(
        self,
        labels: list[str],
        params: dict[str, Any],
        seed: int,
        *,
        context: ModelContext | None = None,
    ) -> None:
        self.labels = list(labels)
        self.params = params
        self.seed = seed
        self.context = context
        self.thresholds = np.full(len(self.labels), params.get("default_threshold", 0.5))

    def fit(
        self, X_train: list[str], Y_train: np.ndarray, X_val: list[str], Y_val: np.ndarray
    ) -> KeywordModel:
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        scores = np.zeros((len(texts), len(self.labels)))
        for i, text in enumerate(texts):
            lowered = text.lower()
            for j, tag in enumerate(self.labels):
                scores[i, j] = 1.0 if tag in lowered else 0.0
        return scores

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        save_labels_and_thresholds(path, self.labels, self.thresholds)

    @classmethod
    def load(cls, path: Path) -> KeywordModel:
        labels, thresholds = load_labels_and_thresholds(path)
        model = cls(labels, {}, 0)
        model.thresholds = thresholds
        return model
