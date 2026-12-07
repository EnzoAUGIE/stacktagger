"""Generic training: ``python -m stacktagger.train --model <name> [--model <name> ...]``.

Only the Train and Val splits are read here; the Test split is reserved for evaluation.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from typing import Any

from stacktagger.config import Config, load_config, set_global_seed, setup_logging
from stacktagger.data.load import load_split
from stacktagger.metrics import apply_thresholds, classification_metrics, ranking_metrics
from stacktagger.models.registry import (
    ModelUnavailableError,
    UnknownModelError,
    create_model,
)
from stacktagger.tracking import log_dict, log_metrics, log_params, mlflow_run

logger = logging.getLogger(__name__)

TRAIN_META_FILE = "train_meta.json"
PER_TAG_PREFIX = "per_tag_"


def _log_val_metrics(run: Any, val_metrics: dict[str, Any], train_time_s: float) -> None:
    """Log aggregates as MLflow metrics and each per-tag dict as ``val_<key>.json``.

    Per-tag dictionaries (keys starting with ``per_tag_``) are indexed by tag names such as
    ``c#``: they are stored whole as JSON artifacts so the original names are preserved.
    """
    aggregates: dict[str, Any] = {}
    for group, values in val_metrics.items():
        aggregates[group] = {}
        for key, value in values.items():
            if key.startswith(PER_TAG_PREFIX):
                log_dict(run, value, f"val_{key}.json")
            else:
                aggregates[group][key] = value
    log_metrics(run, {"val": aggregates, "train_time_s": train_time_s})


def train_model(name: str, cfg: Config) -> dict[str, Any]:
    """Fit model ``name`` on Train (tuning on Val), save it and write ``train_meta.json``.

    Returns the metadata dictionary that was written.
    """
    set_global_seed(cfg.seed)
    train, val = load_split(cfg, "train"), load_split(cfg, "val")
    model = create_model(name, cfg, train.labels)

    with mlflow_run(cfg, f"train-{name}", tags={"model": name, "stage": "train"}) as run:
        started = time.perf_counter()
        model.fit(train.titles, train.Y, val.titles, val.Y)
        train_time_s = time.perf_counter() - started

        scores = model.predict_proba(val.titles)
        val_metrics = {
            "classification": classification_metrics(
                val.Y, apply_thresholds(scores, model.thresholds), val.labels
            ),
            "ranking": ranking_metrics(val.Y, scores),
        }
        model_dir = cfg.paths.models_dir / name
        model.save(model_dir)

        meta: dict[str, Any] = {
            "model": name,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "train_time_s": train_time_s,
            "train_device": getattr(model, "device", "cpu"),
            "seed": cfg.seed,
            "params": cfg.models[name],
            "n_train": len(train.titles),
            "n_val": len(val.titles),
            "val": val_metrics,
            "mlflow_run_id": run.info.run_id if run is not None else None,
        }
        (model_dir / TRAIN_META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log_params(run, {"seed": cfg.seed, **{f"model.{k}": v for k, v in meta["params"].items()}})
        _log_val_metrics(run, val_metrics, train_time_s)

    logger.info(
        "Trained %s in %.1fs: val micro_f1=%.4f, saved to %s",
        name,
        train_time_s,
        val_metrics["classification"]["micro_f1"],
        model_dir,
    )
    return meta


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns a non-zero exit code if a model cannot be trained."""
    parser = argparse.ArgumentParser(description="Train one or several registered models.")
    parser.add_argument("--model", action="append", required=True, help="registry name")
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config()
    for name in args.model:
        try:
            train_model(name, cfg)
        except (UnknownModelError, ModelUnavailableError) as exc:
            logger.error("Cannot train %s: %s", name, exc)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
