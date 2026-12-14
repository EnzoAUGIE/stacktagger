"""Short DistilBERT check of training and of checkpoint resume (T21).

Runs on 300 Train titles and 300 Val titles (never Test), 1 seed, 2 epochs:

1. a reference run without interruption;
2. a run killed right after the epoch-1 checkpoint (simulated crash);
3. a ``fit(resume=True)`` that must complete epoch 2 and give the same history and scores.

Everything (checkpoints included) goes to a temporary directory deleted on exit: nothing is
written into ``models/``, ``mlruns/`` or ``reports/``. Device: ``models.distilbert.device`` of the
config. The comparison is exact on CPU; on MPS or CUDA the resume is only equivalent, so scores
are compared within ``TOLERANCE``.

Usage (Hugging Face cache only, no download)::

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python scripts/verify_distilbert_short.py
"""

from __future__ import annotations

import dataclasses
import logging
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from stacktagger.config import load_config, setup_logging
from stacktagger.data.load import load_split
from stacktagger.models import distilbert
from stacktagger.models.checkpoint import CheckpointStore
from stacktagger.models.context import ModelContext
from stacktagger.models.distilbert import DistilBertModel

logger = logging.getLogger("verify_distilbert_short")

SUBSAMPLE_SIZE = 300  # Train and Val titles used by this check (not a config key)
N_EPOCHS = 2
INTERRUPT_AFTER_COMMITS = 1  # crash right after the epoch-1 checkpoint
TOLERANCE = 1e-4  # max |score difference| accepted between reference and resumed runs


class SimulatedCrash(Exception):
    """Raised right after the n-th checkpoint was committed."""


def _crashing_store(after: int) -> type[CheckpointStore]:
    commits = {"count": 0}

    class Crashing(CheckpointStore):
        def commit(self, *args: Any, **kwargs: Any):  # noqa: ANN202
            checkpoint = super().commit(*args, **kwargs)
            commits["count"] += 1
            if commits["count"] == after:
                raise SimulatedCrash
            return checkpoint

    return Crashing


def main() -> int:
    """Run the check; return 1 if the resumed run differs from the reference."""
    setup_logging()
    cfg = load_config()
    train, val = load_split(cfg, "train"), load_split(cfg, "val")
    X_train, Y_train = train.titles[:SUBSAMPLE_SIZE], train.Y[:SUBSAMPLE_SIZE]
    X_val, Y_val = val.titles[:SUBSAMPLE_SIZE], val.Y[:SUBSAMPLE_SIZE]
    params = {
        **cfg.models["distilbert"],
        "max_epochs": N_EPOCHS,
        "early_stopping_patience": N_EPOCHS,
        "seeds": [cfg.seed],
    }

    def build(directory: Path) -> DistilBertModel:
        context = dataclasses.replace(
            ModelContext.from_config(cfg), checkpoints_dir=directory / "checkpoints"
        )
        return DistilBertModel(train.labels, params, cfg.seed, context=context)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        started = time.perf_counter()
        reference = build(root / "reference").fit(X_train, Y_train, X_val, Y_val)
        logger.info("Reference run: %.1fs on %s", time.perf_counter() - started, reference.device)

        original_store = distilbert.CheckpointStore
        distilbert.CheckpointStore = _crashing_store(INTERRUPT_AFTER_COMMITS)
        try:
            build(root / "resumed").fit(X_train, Y_train, X_val, Y_val)
        except SimulatedCrash:
            logger.info("Simulated crash after the epoch-1 checkpoint")
        else:
            logger.error("The interrupted run was not interrupted")
            return 1
        finally:
            distilbert.CheckpointStore = original_store

        seed_dir = root / "resumed" / "checkpoints" / f"seed-{cfg.seed}"
        logger.info("Checkpoint files: %s", sorted(p.name for p in seed_dir.iterdir()))
        resumed = build(root / "resumed").fit(X_train, Y_train, X_val, Y_val, resume=True)
        logger.info("Checkpoint files after resume: %s", sorted(p.name for p in seed_dir.iterdir()))

    probe = X_val[:64]
    max_diff = float(np.abs(reference.predict_proba(probe) - resumed.predict_proba(probe)).max())
    losses = [(e["epoch"], e["train_loss"], e["val_micro_f1"]) for e in resumed.history]
    logger.info("Resumed history (epoch, train_loss, val_micro_f1): %s", losses)
    logger.info("Reference history: %s", [(e["epoch"], e["train_loss"]) for e in reference.history])
    logger.info(
        "restored_time_s=%.2f, max |score difference| reference vs resumed = %.3g (tolerance %g)",
        resumed.restored_time_s,
        max_diff,
        TOLERANCE,
    )

    if len(resumed.history) != N_EPOCHS or max_diff > TOLERANCE:
        logger.error("Resume check FAILED")
        return 1
    logger.info("Resume check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
