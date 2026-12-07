"""M0 naive baseline: Train tag frequencies, boosted when the tag name appears in the title.

The score of a tag is its frequency in Train; if ``keyword_rule`` is on and the tag name (or
its variant with ``-`` replaced by a space) appears as a whole token in the lowercased title,
the score becomes ``keyword_score``. Per-tag thresholds are tuned on Val like every model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from stacktagger.metrics import optimize_thresholds
from stacktagger.models.base import load_labels_and_thresholds, save_labels_and_thresholds
from stacktagger.models.context import ModelContext

NAIVE_FILE = "naive.json"
REQUIRED_PARAMS = ("keyword_rule", "keyword_score")

# A tag matches only as a whole token: ``# + . -`` count as token characters (preprocessing
# rule 5), so ``c`` is not found in ``c#`` or ``objective-c``, ``.net`` not in ``asp.net``.
# A trailing ``.`` or ``-`` only extends the token when a word character follows ("Is it C.").
_TOKEN_BEFORE = r"(?<![\w#+.\-])"
_TOKEN_AFTER = r"(?![\w#+]|[.\-]\w)"


def keyword_pattern(tag: str) -> re.Pattern[str]:
    """Regex matching ``tag`` (or its ``-`` → space variant) as a whole token, lowercase input."""
    variants = dict.fromkeys([tag.lower(), tag.lower().replace("-", " ")])
    alternatives = "|".join(re.escape(v) for v in variants)
    return re.compile(f"{_TOKEN_BEFORE}(?:{alternatives}){_TOKEN_AFTER}")


def _validate_params(params: dict[str, Any]) -> None:
    missing = [key for key in REQUIRED_PARAMS if key not in params]
    if missing:
        raise ValueError(f"models.naive is missing required parameters: {missing}")


class NaiveModel:
    """Train frequency prior per tag, overridden by ``keyword_score`` on a tag-name match."""

    name = "naive"

    def __init__(
        self,
        labels: list[str],
        params: dict[str, Any],
        seed: int,
        *,
        context: ModelContext | None = None,
    ) -> None:
        _validate_params(params)
        self.labels = list(labels)
        self.params = dict(params)
        self.seed = seed
        self.context = context
        self.thresholds: np.ndarray | None = None
        self.priors = np.zeros(len(self.labels))
        self._patterns = [keyword_pattern(tag) for tag in self.labels]

    def fit(
        self, X_train: list[str], Y_train: np.ndarray, X_val: list[str], Y_val: np.ndarray
    ) -> NaiveModel:
        """Learn Train frequencies, then tune per-tag thresholds on Val."""
        if self.context is None:
            raise ValueError(
                "NaiveModel.fit requires a ModelContext; build the model with "
                "registry.create_model or pass context=ModelContext.from_config(cfg)"
            )
        ctx = self.context
        self.priors = np.asarray(Y_train, dtype=float).mean(axis=0)
        self.thresholds = optimize_thresholds(
            Y_val,
            self.predict_proba(X_val),
            np.asarray(ctx.threshold_grid),
            ctx.default_threshold,
        )
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Priors tiled over ``texts``, with ``keyword_score`` where the tag name is found."""
        scores = np.tile(self.priors, (len(texts), 1)).reshape(len(texts), len(self.labels))
        if not self.params["keyword_rule"]:
            return scores
        keyword_score = float(self.params["keyword_score"])
        for i, text in enumerate(texts):
            lowered = text.lower()
            for j, pattern in enumerate(self._patterns):
                if pattern.search(lowered):
                    scores[i, j] = keyword_score
        return scores

    def save(self, path: Path) -> None:
        """Write ``labels_thresholds.json`` and ``naive.json`` (priors and params)."""
        if self.thresholds is None:
            raise ValueError("NaiveModel must be fitted before being saved")
        save_labels_and_thresholds(path, self.labels, self.thresholds)
        payload = {"priors": self.priors.tolist(), "params": self.params, "seed": self.seed}
        (path / NAIVE_FILE).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> NaiveModel:
        """Rebuild a fitted model from ``path``, without any context."""
        labels, thresholds = load_labels_and_thresholds(path)
        payload = json.loads((path / NAIVE_FILE).read_text(encoding="utf-8"))
        model = cls(labels, payload["params"], payload["seed"])
        model.priors = np.asarray(payload["priors"], dtype=float)
        model.thresholds = thresholds
        return model
