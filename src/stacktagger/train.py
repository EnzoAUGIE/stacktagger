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

import numpy as np

from stacktagger.config import Config, load_config, set_global_seed, setup_logging
from stacktagger.data.load import SplitData, load_split
from stacktagger.metrics import (
    apply_thresholds,
    classification_metrics,
    labelled_mask,
    out_of_space_metrics,
    ranking_metrics,
)
from stacktagger.models.checkpoint import CheckpointError
from stacktagger.models.registry import (
    ModelUnavailableError,
    UnknownModelError,
    create_model,
    get_model_class,
)
from stacktagger.tracking import log_metrics, log_params, log_split_metrics, mlflow_run

logger = logging.getLogger(__name__)

TRAIN_META_FILE = "train_meta.json"


def _val_breakdown(val: SplitData, scores: np.ndarray, thresholds: np.ndarray) -> dict[str, Any]:
    """Val metrics of the labelled questions and out-of-space rate, when Val has Negatives.

    ``val`` stays the tuning objective on the whole Val; P@k, LRAP and samples-F1 only make sense
    on questions that have labels, hence the separate sections. Empty (v1) if Val has no row
    without label.
    """
    mask = labelled_mask(val.Y)
    if mask.all():
        return {}
    Y_pred = apply_thresholds(scores, thresholds)
    return {
        "val_labelled": {
            "n": int(mask.sum()),
            "classification": classification_metrics(val.Y[mask], Y_pred[mask], val.labels),
            "ranking": ranking_metrics(val.Y[mask], scores[mask]),
        },
        "val_out_of_space": out_of_space_metrics(Y_pred[~mask], val.labels),
    }


def train_model(name: str, cfg: Config, *, resume: bool = False) -> dict[str, Any]:
    """Fit model ``name`` on Train (tuning on Val), save it and write ``train_meta.json``.

    Args:
        resume: continue from the model's checkpoints. Only passed to ``fit`` when requested, so
            models without checkpoints keep the plain ``TagModel.fit`` signature.

    Returns the metadata dictionary that was written.
    """
    set_global_seed(cfg.seed)
    train, val = load_split(cfg, "train"), load_split(cfg, "val")
    model = create_model(name, cfg, train.labels)

    with mlflow_run(cfg, f"train-{name}", tags={"model": name, "stage": "train"}) as run:
        started = time.perf_counter()
        if resume:
            model.fit(train.titles, train.Y, val.titles, val.Y, resume=True)  # type: ignore[call-arg]
        else:
            model.fit(train.titles, train.Y, val.titles, val.Y)
        train_time_s = time.perf_counter() - started
        restored_time_s = float(getattr(model, "restored_time_s", 0.0)) if resume else 0.0

        scores = model.predict_proba(val.titles)
        val_metrics = {
            "classification": classification_metrics(
                val.Y, apply_thresholds(scores, model.thresholds), val.labels
            ),
            "ranking": ranking_metrics(val.Y, scores),
        }
        breakdown = _val_breakdown(val, scores, model.thresholds)
        model_dir = cfg.paths.models_dir / name
        model.save(model_dir)

        meta: dict[str, Any] = {
            "model": name,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "train_time_s": train_time_s,
            "resumed": restored_time_s > 0,
            "train_time_restored_s": restored_time_s if restored_time_s > 0 else None,
            "train_device": getattr(model, "device", "cpu"),
            "seed": cfg.seed,
            "params": cfg.models[name],
            "n_train": len(train.titles),
            "n_val": len(val.titles),
            "val": val_metrics,
            **breakdown,
            "mlflow_run_id": run.info.run_id if run is not None else None,
        }
        (model_dir / TRAIN_META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log_params(run, {"seed": cfg.seed, **{f"model.{k}": v for k, v in meta["params"].items()}})
        log_split_metrics(run, val_metrics, "val")
        if breakdown:
            log_split_metrics(run, breakdown["val_labelled"], "val_labelled")
            log_metrics(
                run,
                {
                    "val_out_of_space": {
                        "rate": breakdown["val_out_of_space"]["rate_any_prediction"]
                    }
                },
            )
        log_metrics(run, {"train_time_s": train_time_s})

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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from the model's checkpoints (models that support it only)",
    )
    args = parser.parse_args(argv)
    if args.resume:
        _require_resume_support(parser, args.model)

    setup_logging()
    cfg = load_config()
    for name in args.model:
        try:
            train_model(name, cfg, resume=args.resume)
        except (UnknownModelError, ModelUnavailableError) as exc:
            logger.error("Cannot train %s: %s", name, exc)
            return 1
        except CheckpointError as exc:
            logger.error("Cannot resume %s: %s", name, exc)
            return 1
    return 0


def _require_resume_support(parser: argparse.ArgumentParser, names: list[str]) -> None:
    """Exit with code 2 if a requested model cannot resume (unknown names are reported later)."""
    for name in names:
        try:
            model_class = get_model_class(name)
        except (UnknownModelError, ModelUnavailableError):
            continue
        if not getattr(model_class, "supports_resume", False):
            parser.error(f"--resume is not supported by model {name!r} (no checkpoints)")


if __name__ == "__main__":
    raise SystemExit(main())
