"""Unified evaluation: ``python -m stacktagger.evaluate [--model NAME] [--split SPLIT]``.

Writes ``<metrics_dir>/<model>.json`` following the schema of ``docs/architecture.md`` §9.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from stacktagger.config import Config, load_config, set_global_seed, setup_logging
from stacktagger.data.load import SplitData, load_split
from stacktagger.metrics import (
    apply_thresholds,
    bootstrap_ci,
    classification_metrics,
    ranking_metrics,
)
from stacktagger.models.base import TagModel, check_labels_aligned
from stacktagger.models.registry import (
    ModelUnavailableError,
    UnknownModelError,
    available_models,
    load_model,
)
from stacktagger.tracking import log_split_metrics, mlflow_run
from stacktagger.train import TRAIN_META_FILE

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


def _git_commit(root: Path) -> str | None:
    """Short HEAD hash, or ``None`` outside a git repository (or without git)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _latency(model: TagModel, titles: list[str], cfg: Config) -> dict[str, dict[str, float]]:
    """p50 / p95 latency in ms of ``predict_proba`` on one title and on a batch."""
    lat = cfg.evaluation.latency
    cycle = [titles[i % len(titles)] for i in range(max(lat.batch_size, lat.n_warmup + lat.n_runs))]

    def measure(make_input: Any) -> dict[str, float]:
        for i in range(lat.n_warmup):
            model.predict_proba(make_input(i))
        times = []
        for i in range(lat.n_runs):
            start = time.perf_counter()
            model.predict_proba(make_input(i))
            times.append((time.perf_counter() - start) * 1000.0)
        p50, p95 = np.percentile(times, [50, 95])
        return {"p50": float(p50), "p95": float(p95)}

    return {
        "single": measure(lambda i: [cycle[i]]),
        f"batch_{lat.batch_size}": measure(lambda i: cycle[: lat.batch_size]),
    }


def _dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1_000_000


def evaluate_model(
    model: TagModel,
    data: SplitData,
    cfg: Config,
    model_dir: Path,
    split: str | None = None,
) -> dict[str, Any]:
    """Evaluate ``model`` on ``data`` (thresholds come from the model, never re-tuned here)."""
    check_labels_aligned(model.labels, data.labels)
    scores = model.predict_proba(data.titles)
    Y_pred = apply_thresholds(scores, model.thresholds)
    classification = classification_metrics(data.Y, Y_pred, data.labels)
    boot = cfg.evaluation.bootstrap
    low, high = bootstrap_ci(data.Y, Y_pred, boot.n_resamples, boot.confidence, cfg.seed)

    meta_path = model_dir / TRAIN_META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    return {
        "schema_version": SCHEMA_VERSION,
        "model": model_dir.name,  # registry key = directory name
        "split": split or cfg.evaluation.split,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git_commit(cfg.root),
        "n_samples": len(data.titles),
        "labels": list(data.labels),
        "classification": classification,
        "ranking": ranking_metrics(data.Y, scores),
        "robustness": {
            "micro_f1_ci95": [low, high],
            "n_resamples": boot.n_resamples,
            "confidence": boot.confidence,
        },
        "ops": {
            "latency_ms": _latency(model, data.titles, cfg),
            "latency_device": getattr(model, "device", "cpu"),
            "model_size_mb": _dir_size_mb(model_dir),
            "train_time_s": meta.get("train_time_s"),
            "train_device": meta.get("train_device"),
        },
        "thresholds": {tag: float(t) for tag, t in zip(data.labels, model.thresholds, strict=True)},
        "mlflow_run_id": None,
        "extra": {},
    }


def write_metrics(result: dict[str, Any], path: Path) -> None:
    """Write ``result`` as indented JSON, keeping key order (parents are created)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; no trained model found is a warning, not an error."""
    parser = argparse.ArgumentParser(description="Evaluate trained models on a split.")
    parser.add_argument("--model", action="append", help="registry name (default: all trained)")
    parser.add_argument("--split", help="split to evaluate on (default: evaluation.split)")
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config()
    set_global_seed(cfg.seed)
    split = args.split or cfg.evaluation.split

    names = args.model or [n for n in available_models() if (cfg.paths.models_dir / n).is_dir()]
    if not names:
        logger.warning("No trained model found in %s: nothing to evaluate", cfg.paths.models_dir)
        return 0

    data = load_split(cfg, split)
    for name in names:
        try:
            model = load_model(name, cfg)
        except (UnknownModelError, ModelUnavailableError, FileNotFoundError) as exc:
            logger.error("Cannot evaluate %s: %s", name, exc)
            return 1
        with mlflow_run(cfg, f"eval-{name}", tags={"model": name, "stage": "eval"}) as run:
            result = evaluate_model(model, data, cfg, cfg.paths.models_dir / name, split)
            result["mlflow_run_id"] = run.info.run_id if run is not None else None
            write_metrics(result, cfg.paths.metrics_dir / f"{name}.json")
            log_split_metrics(
                run,
                {"classification": result["classification"], "ranking": result["ranking"]},
                split,
            )
        logger.info(
            "Evaluated %s on %s: micro_f1=%.4f", name, split, result["classification"]["micro_f1"]
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
