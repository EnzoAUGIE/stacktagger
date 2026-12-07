"""M2: DistilBERT fine-tuned for multi-label tagging (one sigmoid per tag).

``torch`` and ``transformers`` are imported lazily inside functions and methods: the module and
the constructor stay importable without the ``dl`` extra (the CI does not install it).
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from stacktagger.config import set_global_seed
from stacktagger.device import get_device
from stacktagger.metrics import apply_thresholds, classification_metrics, optimize_thresholds
from stacktagger.models.base import load_labels_and_thresholds, save_labels_and_thresholds
from stacktagger.models.context import ModelContext

logger = logging.getLogger(__name__)

HF_DIR = "hf"  # save_pretrained output: weights, config and tokenizer
PARAMS_FILE = "distilbert.json"
SEEDS_FILE = "seeds.json"
HISTORY_FILE = "history.json"
_CURVES = ("train_loss", "val_micro_f1", "epoch_time_s")  # logged to MLflow per seed and epoch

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
        self.best_seed: int | None = None
        self.seed_results: dict[str, Any] = {}
        self.history: list[dict[str, Any]] = []
        self._tokenizer: Any = None
        self._network: Any = None

    def fit(
        self, X_train: list[str], Y_train: np.ndarray, X_val: list[str], Y_val: np.ndarray
    ) -> DistilBertModel:
        """Fine-tune once per seed, keep the seed with the best Val micro-F1."""
        if self.context is None:
            raise ValueError(
                "DistilBertModel.fit requires a ModelContext; build the model with "
                "registry.create_model or pass context=ModelContext.from_config(cfg)"
            )
        grid = np.asarray(self.context.threshold_grid)
        default = self.context.default_threshold
        self.device = get_device(self.params["device"])
        logger.info("Fine-tuning %s on %s", self.params["pretrained"], self.device)

        self.history = []
        results: list[dict[str, Any]] = []
        best: _SeedRun | None = None
        for seed in self.params["seeds"]:
            run = self._train_seed(seed, X_train, Y_train, X_val, Y_val, grid, default)
            results.append(
                {"seed": seed, "best_epoch": run.best_epoch, "val_micro_f1": run.val_micro_f1}
            )
            if best is None or run.val_micro_f1 > best.val_micro_f1:  # ties: first seed wins
                best = run
        assert best is not None  # ``seeds`` is validated as non-empty

        self.seed_results = aggregate_seeds(results)
        self.best_seed = best.seed
        self.thresholds = best.thresholds
        self._tokenizer, self._network = best.tokenizer, best.network.to(self.device).eval()
        logger.info(
            "Kept seed %d: val micro_f1=%.4f (mean %.4f +/- %.4f over %d seeds)",
            best.seed,
            best.val_micro_f1,
            self.seed_results["mean"],
            self.seed_results["std"],
            len(results),
        )
        return self

    def _train_seed(
        self,
        seed: int,
        X_train: list[str],
        Y_train: np.ndarray,
        X_val: list[str],
        Y_val: np.ndarray,
        grid: np.ndarray,
        default: float,
    ) -> _SeedRun:
        """Fine-tune one backbone with early stopping on Val micro-F1; best weights kept."""
        import torch
        from transformers import get_linear_schedule_with_warmup

        p = self.params
        set_global_seed(seed)
        if self.device == "mps":
            torch.mps.manual_seed(seed)
        tokenizer, network = _load_backbone(p["pretrained"], len(self.labels))
        network.to(self.device)

        Y_train_t = torch.as_tensor(np.asarray(Y_train), dtype=torch.float32)
        steps_per_epoch = math.ceil(len(X_train) / p["batch_size"])
        total_steps = steps_per_epoch * p["max_epochs"]
        optimizer = torch.optim.AdamW(
            network.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"]
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(p["warmup_ratio"] * total_steps), total_steps
        )
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=self._pos_weight(Y_train))
        generator = torch.Generator().manual_seed(seed)
        stopper = EarlyStopping(p["early_stopping_patience"])
        best_state: dict[str, Any] = {}
        best_thresholds = np.full(len(self.labels), default)

        for epoch in range(1, p["max_epochs"] + 1):
            started = time.perf_counter()
            network.train()
            losses = []
            for idx in torch.randperm(len(X_train), generator=generator).split(p["batch_size"]):
                batch = self._tokenize(tokenizer, [X_train[i] for i in idx.tolist()])
                logits = network(**batch).logits
                loss = loss_fn(logits, Y_train_t[idx].to(self.device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(loss.item())
            train_pass_s = time.perf_counter() - started

            scores_val = self._scores(tokenizer, network, X_val)
            thresholds = optimize_thresholds(Y_val, scores_val, grid, default)
            val_micro_f1 = classification_metrics(
                Y_val, apply_thresholds(scores_val, thresholds), self.labels
            )["micro_f1"]
            entry = {
                "seed": seed,
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_micro_f1": val_micro_f1,
                "train_pass_s": train_pass_s,
                "epoch_time_s": time.perf_counter() - started,
                "steps": len(losses),
            }
            self.history.append(entry)
            _log_epoch(entry)
            logger.info("seed %d epoch %d: %s", seed, epoch, entry)

            keep_going = stopper.update(val_micro_f1)
            if stopper.improved:
                best_state = {
                    k: v.detach().to("cpu").clone() for k, v in network.state_dict().items()
                }
                best_thresholds = thresholds
            if not keep_going:
                break

        if not best_state:
            observed = [e["val_micro_f1"] for e in self.history if e["seed"] == seed]
            raise RuntimeError(
                f"seed {seed}: no epoch out of {len(observed)} epoch(s) produced a finite "
                f"Val micro-F1 (observed {observed}); no weights to keep"
            )
        network.load_state_dict(best_state)
        return _SeedRun(
            seed=seed,
            best_epoch=stopper.best_epoch,
            val_micro_f1=stopper.best_score,
            thresholds=best_thresholds,
            tokenizer=tokenizer,
            network=network.to("cpu"),
        )

    def _pos_weight(self, Y_train: np.ndarray) -> Any:
        """``n_neg / n_pos`` per tag (1 for a tag without positive) or ``None`` if disabled."""
        if not self.params["use_pos_weight"]:
            return None
        import torch

        Y = np.asarray(Y_train, dtype=float)
        pos = Y.sum(axis=0)
        weight = np.where(pos > 0, (len(Y) - pos) / np.maximum(pos, 1), 1.0)
        return torch.as_tensor(weight, dtype=torch.float32, device=self.device)

    def _tokenize(self, tokenizer: Any, texts: list[str]) -> dict[str, Any]:
        batch = tokenizer(
            texts,
            truncation=True,
            max_length=self.params["max_length"],
            padding=True,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in batch.items()}

    def _scores(self, tokenizer: Any, network: Any, texts: list[str]) -> np.ndarray:
        """Sigmoid scores ``(n, n_labels)`` in float64, by batches of ``eval_batch_size``."""
        if not texts:
            return np.zeros((0, len(self.labels)), dtype=np.float64)
        import torch

        network.eval()
        size = self.params["eval_batch_size"]
        chunks = []
        with torch.no_grad():
            for start in range(0, len(texts), size):
                logits = network(**self._tokenize(tokenizer, texts[start : start + size])).logits
                # Leave the device first: MPS has no float64.
                chunks.append(torch.sigmoid(logits).cpu().numpy().astype(np.float64))
        return np.concatenate(chunks)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Per-tag probabilities ``(n, n_labels)``; ``(0, n_labels)`` for an empty input."""
        if self._network is None:
            raise RuntimeError("DistilBertModel is not fitted: call fit or load first")
        return self._scores(self._tokenizer, self._network, list(texts))

    def save(self, path: Path) -> None:
        """Write safetensors weights and tokenizer (``hf/``), thresholds, params, seeds, history."""
        if self._network is None:
            raise RuntimeError("DistilBertModel is not fitted: nothing to save")
        path.mkdir(parents=True, exist_ok=True)
        self._network.save_pretrained(path / HF_DIR, safe_serialization=True)
        self._tokenizer.save_pretrained(path / HF_DIR)
        save_labels_and_thresholds(path, self.labels, self.thresholds)
        _write_json(
            path / PARAMS_FILE,
            {
                "params": self.params,
                "seed": self.seed,
                "best_seed": self.best_seed,
                "train_device": self.device,
            },
        )
        _write_json(path / SEEDS_FILE, self.seed_results)
        _write_json(path / HISTORY_FILE, self.history)

    @classmethod
    def load(cls, path: Path) -> DistilBertModel:
        """Rebuild a fitted model from ``save`` artefacts, on CPU and without context."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        labels, thresholds = load_labels_and_thresholds(path)
        meta = json.loads((path / PARAMS_FILE).read_text(encoding="utf-8"))
        model = cls(labels, meta["params"], meta["seed"])
        model.thresholds = thresholds
        model.best_seed = meta["best_seed"]
        model.seed_results = json.loads((path / SEEDS_FILE).read_text(encoding="utf-8"))
        model.history = json.loads((path / HISTORY_FILE).read_text(encoding="utf-8"))
        # Local safetensors only: never the Hub, never a pickled .bin through torch.load.
        model._tokenizer = AutoTokenizer.from_pretrained(path / HF_DIR, local_files_only=True)
        network = AutoModelForSequenceClassification.from_pretrained(
            path / HF_DIR, use_safetensors=True, local_files_only=True
        )
        model._network = network.to("cpu").eval()
        return model


@dataclass
class _SeedRun:
    """Outcome of one seed: best epoch, its Val micro-F1 and thresholds, weights on CPU."""

    seed: int
    best_epoch: int
    val_micro_f1: float
    thresholds: np.ndarray
    tokenizer: Any
    network: Any


def _load_backbone(pretrained: str, n_labels: int) -> tuple[Any, Any]:
    """Pretrained tokenizer and multi-label classification model (seam replaced in tests)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(pretrained)
    network = AutoModelForSequenceClassification.from_pretrained(
        pretrained, num_labels=n_labels, problem_type="multi_label_classification"
    )
    return tokenizer, network


def _log_epoch(entry: dict[str, Any]) -> None:
    """Log one epoch's curves as ``seed<s>.<metric>`` at ``step=epoch`` if an MLflow run is active.

    ``train.train_model`` keeps its run open during ``fit``; without an active run this is a no-op
    (it never starts an implicit run).
    """
    import mlflow

    if mlflow.active_run() is None:
        return
    prefix = f"seed{entry['seed']}"
    mlflow.log_metrics(
        {f"{prefix}.{key}": float(entry[key]) for key in _CURVES},
        step=entry["epoch"],
    )


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
