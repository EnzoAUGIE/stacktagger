"""Copy the validation metrics of every trained model into ``reports/val_metrics.json`` (T11).

The Val micro-F1 only lives in ``models/<name>/train_meta.json`` (key ``val``, written by
``train.py``), which the demo never reads. This module **copies** it, with no computation and
no rounding, into a versioned report next to (not inside) ``reports/metrics/``, so the demo
and the T15 report can show Val vs Test. ``python -m stacktagger.export_val`` (``make
val-summary``, also run by ``make evaluate``).
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stacktagger.config import load_config, setup_logging

logger = logging.getLogger(__name__)

VAL_SCHEMA_VERSION = 1
TRAIN_META_FILE = "train_meta.json"
SEEDS_FILE = "seeds.json"  # same name as in models/distilbert.py (not imported: it pulls torch)
SOURCE = "models/<name>/train_meta.json (+ seeds.json)"
_ROOT_KEYS = ("trained_at", "n_val")
_OPS_KEYS = ("train_time_s", "train_device")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _seeds(meta: dict[str, Any], model_dir: Path) -> Any:
    """``train_meta["seeds"]``, else ``<model_dir>/seeds.json``, else ``None``."""
    if "seeds" in meta:
        return meta["seeds"]
    seeds_path = model_dir / SEEDS_FILE
    if seeds_path.is_file():
        try:
            return _read_json(seeds_path)
        except (OSError, ValueError):
            logger.warning("%s is unreadable: seeds exported as null", seeds_path)
    return None


def _entry(meta: dict[str, Any], model_dir: Path) -> dict[str, Any]:
    val = meta.get("val") or {}
    classification = val.get("classification")
    if isinstance(classification, dict):
        classification = {k: v for k, v in classification.items() if k != "per_tag_f1"}
    entry: dict[str, Any] = {key: meta.get(key) for key in _ROOT_KEYS}
    entry["classification"] = classification
    entry["ranking"] = val.get("ranking")
    entry.update({key: meta.get(key) for key in _OPS_KEYS})
    entry["seeds"] = _seeds(meta, model_dir)
    _copy_breakdown(meta, entry)
    return entry


def _copy_breakdown(meta: dict[str, Any], entry: dict[str, Any]) -> None:
    """Copy the v2 sections (labelled questions, out-of-space rate) when they exist."""
    labelled = meta.get("val_labelled")
    if isinstance(labelled, dict):
        classification = labelled.get("classification")
        if isinstance(classification, dict):
            classification = {k: v for k, v in classification.items() if k != "per_tag_f1"}
        entry["val_labelled"] = {**labelled, "classification": classification}
    if "val_out_of_space" in meta:
        entry["val_out_of_space"] = meta["val_out_of_space"]


def collect_val_metrics(models_dir: Path) -> dict[str, Any]:
    """``{name: entry}`` for every ``models_dir/<name>/train_meta.json``, sorted by name."""
    models: dict[str, Any] = {}
    if not models_dir.is_dir():
        return models
    for meta_path in sorted(models_dir.glob(f"*/{TRAIN_META_FILE}")):
        model_dir = meta_path.parent
        try:
            meta = _read_json(meta_path)
        except (OSError, ValueError):
            logger.warning("%s is unreadable: model %s skipped", meta_path, model_dir.name)
            continue
        if not isinstance(meta, dict):
            logger.warning("%s is not an object: model %s skipped", meta_path, model_dir.name)
            continue
        models[model_dir.name] = _entry(meta, model_dir)
    return dict(sorted(models.items()))


def build_summary(models: dict[str, Any]) -> dict[str, Any]:
    """Versioned envelope of the per-model entries."""
    return {
        "schema_version": VAL_SCHEMA_VERSION,
        "split": "val",
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": SOURCE,
        "models": models,
    }


def write_val_metrics(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (``make val-summary``)."""
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    setup_logging()
    cfg = load_config()
    models = collect_val_metrics(cfg.paths.models_dir)
    if not models:
        logger.warning(
            "no %s under %s: %s left untouched",
            TRAIN_META_FILE,
            cfg.paths.models_dir,
            cfg.paths.val_metrics,
        )
        return 0
    write_val_metrics(build_summary(models), cfg.paths.val_metrics)
    logger.info("val metrics of %s written to %s", ", ".join(models), cfg.paths.val_metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
