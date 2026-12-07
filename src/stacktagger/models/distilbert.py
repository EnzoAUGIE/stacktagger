"""M2: DistilBERT fine-tuned for multi-label tagging (one sigmoid per tag).

``torch`` and ``transformers`` are imported lazily inside functions and methods: the module and
the constructor stay importable without the ``dl`` extra (the CI does not install it).
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import numpy as np

from stacktagger.models.context import ModelContext

_INT_PARAMS = (
    "max_length",
    "batch_size",
    "eval_batch_size",
    "max_epochs",
    "early_stopping_patience",
)
_FLOAT_PARAMS = ("learning_rate", "warmup_ratio", "weight_decay")
_STR_PARAMS = ("pretrained", "device")
REQUIRED_PARAMS = (*_STR_PARAMS, *_INT_PARAMS, *_FLOAT_PARAMS, "use_pos_weight", "seeds")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_params(params: dict[str, Any]) -> dict[str, Any]:
    """Check the ``models.distilbert`` section and return it unchanged.

    Raises:
        ValueError: naming the first missing or invalid key.
    """
    missing = [key for key in REQUIRED_PARAMS if key not in params]
    if missing:
        raise ValueError(f"Missing DistilBERT params: {missing}")
    for key in _STR_PARAMS:
        if not isinstance(params[key], str) or not params[key]:
            raise ValueError(f"DistilBERT param {key!r} must be a non-empty string")
    for key in _INT_PARAMS:
        if not _is_int(params[key]) or params[key] < 1:
            raise ValueError(f"DistilBERT param {key!r} must be a positive integer")
    for key in _FLOAT_PARAMS:
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, Real) or value < 0:
            raise ValueError(f"DistilBERT param {key!r} must be a non-negative number")
    if not isinstance(params["use_pos_weight"], bool):
        raise ValueError("DistilBERT param 'use_pos_weight' must be a boolean")
    seeds = params["seeds"]
    if not isinstance(seeds, list) or not seeds or not all(_is_int(s) for s in seeds):
        raise ValueError("DistilBERT param 'seeds' must be a non-empty list of integers")
    return params


class EarlyStopping:
    """Stop after ``patience`` consecutive epochs without a strict improvement of the score.

    Epochs are numbered from 1 in the order of ``update`` calls.
    """

    def __init__(self, patience: int) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        self.patience = patience
        self.best_score = -math.inf
        self.best_epoch = 0
        self.improved = False
        self._epoch = 0
        self._bad_epochs = 0

    def update(self, score: float) -> bool:
        """Record the score of the next epoch; return ``True`` to keep training."""
        self._epoch += 1
        self.improved = score > self.best_score
        if self.improved:
            self.best_score = score
            self.best_epoch = self._epoch
            self._bad_epochs = 0
        else:
            self._bad_epochs += 1
        return self._bad_epochs < self.patience


def aggregate_seeds(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and sample standard deviation (``ddof=1``, 0 for one seed) of ``val_micro_f1``.

    Raises:
        ValueError: if ``results`` is empty (no seed was trained).
    """
    if not results:
        raise ValueError("Cannot aggregate an empty list of seed results")
    scores = np.array([r["val_micro_f1"] for r in results], dtype=float)
    std = float(scores.std(ddof=1)) if len(scores) > 1 else 0.0
    return {"mean": float(scores.mean()), "std": std, "per_seed": results}


class DistilBertModel:
    """DistilBERT fine-tuned on Train, early-stopped and thresholded on Val, best of N seeds."""

    name = "distilbert"

    def __init__(
        self,
        labels: list[str],
        params: dict[str, Any],
        seed: int,
        *,
        context: ModelContext | None = None,
    ) -> None:
        self.labels = list(labels)
        self.params = _validate_params(params)
        self.seed = seed
        self.context = context
        # Unset (NaN) until ``fit`` tunes them on Val or ``load`` reads them back.
        self.thresholds = np.full(len(self.labels), np.nan)
        self.device = "cpu"

    def fit(
        self, X_train: list[str], Y_train: np.ndarray, X_val: list[str], Y_val: np.ndarray
    ) -> DistilBertModel:
        """Fine-tune once per seed, keep the seed with the best Val micro-F1."""
        if self.context is None:
            raise ValueError(
                "DistilBertModel.fit requires a ModelContext; build the model with "
                "registry.create_model or pass context=ModelContext.from_config(cfg)"
            )
        raise NotImplementedError
