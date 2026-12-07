"""Short DistilBERT check: 300 Train titles, 1 epoch, 1 seed, on MPS.

Validates the training loop end to end and measures the duration of one epoch, without the full
``make train-bert`` run. Reads Train and Val only (never Test) and saves the model into a
temporary directory that is deleted on exit: nothing is written into the models directory.

Usage (Hugging Face cache only, no download)::

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python scripts/verify_distilbert_short.py
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from pathlib import Path

from stacktagger.config import load_config, setup_logging
from stacktagger.data.load import load_split
from stacktagger.models.context import ModelContext
from stacktagger.models.distilbert import DistilBertModel
from stacktagger.tracking import mlflow_run

logger = logging.getLogger("verify_distilbert_short")

SUBSAMPLE_SIZE = 300  # Train titles used by this check (validated constant, not a config key)
EXPECTED_DEVICE = "mps"


def main() -> int:
    """Run the short check; return 1 if training did not run on MPS."""
    setup_logging()
    cfg = load_config()
    train, val = load_split(cfg, "train"), load_split(cfg, "val")
    full_params = cfg.models["distilbert"]
    params = {**full_params, "max_epochs": 1, "seeds": [cfg.seed]}
    model = DistilBertModel(train.labels, params, cfg.seed, context=ModelContext.from_config(cfg))

    tags = {"model": "distilbert", "stage": "verify"}
    with mlflow_run(cfg, "verify-distilbert-short", tags=tags) as run:
        started = time.perf_counter()
        model.fit(train.titles[:SUBSAMPLE_SIZE], train.Y[:SUBSAMPLE_SIZE], val.titles, val.Y)
        fit_time_s = time.perf_counter() - started
        if run is not None:
            import mlflow

            mlflow.log_dict({"device": model.device, "history": model.history}, "verify.json")
            mlflow.log_metric("fit_time_s", fit_time_s)

    with tempfile.TemporaryDirectory() as tmp:
        model.save(Path(tmp) / "distilbert")
        saved = sorted(p.name for p in (Path(tmp) / "distilbert").iterdir())
    logger.info("Saved to a temporary directory (deleted): %s", saved)

    epoch = model.history[0]
    eval_time_s = epoch["epoch_time_s"] - epoch["train_pass_s"]
    full_epoch_s = epoch["train_pass_s"] * len(train.titles) / SUBSAMPLE_SIZE + eval_time_s
    worst_case_s = full_epoch_s * full_params["max_epochs"] * len(full_params["seeds"])
    logger.info("device=%s history=%s", model.device, json.dumps(model.history))
    logger.info(
        "Measured on %d titles: %d steps of batch_size %d, epoch %.1fs "
        "(train pass %.1fs + Val scoring of %d titles %.1fs), fit %.1fs",
        SUBSAMPLE_SIZE,
        epoch["steps"],
        params["batch_size"],
        epoch["epoch_time_s"],
        epoch["train_pass_s"],
        len(val.titles),
        eval_time_s,
        fit_time_s,
    )
    logger.info(
        "ESTIMATE (linear extrapolation, not a measurement): full epoch on %d Train titles "
        "~%.1f min; worst case %d epochs x %d seeds ~%.1f min",
        len(train.titles),
        full_epoch_s / 60,
        full_params["max_epochs"],
        len(full_params["seeds"]),
        worst_case_s / 60,
    )

    if model.device != EXPECTED_DEVICE:
        logger.error("Training ran on %s, expected %s", model.device, EXPECTED_DEVICE)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
