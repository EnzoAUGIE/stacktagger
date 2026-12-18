"""Micro-F1 and out-of-space false-positive rate as a function of the global threshold (#42).

``python -m stacktagger.threshold_curve`` (``make threshold-curve-v2``, with
``STACKTAGGER_CONFIG=configs/config_v2.yaml``) scores the **Val** split with every trained model,
then binarizes the scores with one global threshold of the grid ``threshold_curve`` (the same
threshold for every tag, like the API's global mode). The Test splits are never read: this module
only calls ``load_split(cfg, "val")``.

Definitions are the ones of ``train.py`` / ``reports/v2/val_metrics.json``: the micro-F1 of the
labelled Val questions and of the whole (mixed) Val, and ``out_of_space_metrics`` on the Val
questions without any label of the space (``rate_any_prediction``: share of them with at least one
predicted tag). The per-tag calibrated thresholds are reported as a reference. Writes
``paths.threshold_curve`` (JSON) and ``paths.threshold_curve_figure`` (PNG).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from stacktagger.config import Config, load_config, set_global_seed, setup_logging
from stacktagger.data.load import SplitData, load_split
from stacktagger.metrics import (
    apply_thresholds,
    classification_metrics,
    labelled_mask,
    out_of_space_metrics,
)
from stacktagger.models.base import TagModel
from stacktagger.models.registry import ModelUnavailableError, available_models, load_model

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
CURVE_SPLIT = "val"
SOURCE = "models/<name> scored on the Val split, one global threshold for every tag"


class CurveConfigError(ValueError):
    """The configuration lacks the curve grid or its output paths."""


def curve_grid(cfg: Config) -> list[float]:
    """Increasing thresholds of ``threshold_curve``, rounded to 6 decimals."""
    grid = cfg.threshold_curve
    if grid is None:
        raise CurveConfigError("the configuration has no 'threshold_curve' section")
    n_steps = int(round((grid.grid_stop - grid.grid_start) / grid.grid_step))
    return [
        float(t) for t in np.round(grid.grid_start + grid.grid_step * np.arange(n_steps + 1), 6)
    ]


def _point(val: SplitData, mask: np.ndarray, Y_pred: np.ndarray) -> dict[str, Any]:
    """Metrics of one binarization of the Val scores (labelled, mixed and out-of-space)."""
    mixed = classification_metrics(val.Y, Y_pred, val.labels)["micro_f1"]
    labelled = classification_metrics(val.Y[mask], Y_pred[mask], val.labels)["micro_f1"]
    out = out_of_space_metrics(Y_pred[~mask], val.labels)["rate_any_prediction"]
    return {
        "micro_f1_labelled": float(labelled),
        "micro_f1_mixed": float(mixed),
        "out_of_space_rate": None if out is None else float(out),
    }


def model_curve(model: TagModel, val: SplitData, grid: list[float]) -> dict[str, Any]:
    """Calibrated reference and one point per global threshold for ``model`` on ``val``."""
    scores = np.asarray(model.predict_proba(val.titles))
    mask = labelled_mask(val.Y)
    calibrated = _point(val, mask, apply_thresholds(scores, model.thresholds))
    points = [
        {
            "threshold": t,
            **_point(val, mask, apply_thresholds(scores, np.full(scores.shape[1], t))),
        }
        for t in grid
    ]
    return {"calibrated": calibrated, "points": points}


def compute_curves(
    cfg: Config, *, load: Callable[[str, Config], TagModel] = load_model
) -> dict[str, Any]:
    """The curve document: every loadable model on the Val split (models never modified)."""
    grid = curve_grid(cfg)
    val = load_split(cfg, CURVE_SPLIT)
    mask = labelled_mask(val.Y)
    models: dict[str, Any] = {}
    for name in available_models():
        try:
            model = load(name, cfg)
        except (FileNotFoundError, ModelUnavailableError) as exc:
            logger.warning("model %s skipped: %s", name, exc)
            continue
        models[name] = model_curve(model, val, grid)
    if not models:
        raise FileNotFoundError(f"no trained model under {cfg.paths.models_dir}")
    return {
        "schema_version": SCHEMA_VERSION,
        "split": CURVE_SPLIT,
        "generation": cfg.generation,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": SOURCE,
        "grid": {"start": grid[0], "stop": grid[-1], "n_thresholds": len(grid)},
        "n_val": len(val.titles),
        "n_labelled": int(mask.sum()),
        "n_out_of_space": int((~mask).sum()),
        "models": models,
    }


def write_figure(document: dict[str, Any], path: Path) -> None:
    """Two panels sharing the threshold axis: micro-F1 (labelled Val) and out-of-space rate."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
    for name, curve in document["models"].items():
        thresholds = [p["threshold"] for p in curve["points"]]
        top.plot(
            thresholds, [p["micro_f1_labelled"] for p in curve["points"]], marker="o", label=name
        )
        bottom.plot(thresholds, [p["out_of_space_rate"] for p in curve["points"]], marker="o")
    top.set_ylabel("micro-F1 (étiquetées)")
    bottom.set_ylabel("faux positifs hors vocabulaire")
    bottom.set_xlabel("seuil global")
    top.legend()
    top.set_title(
        f"Val v2 : seuil global (étiquetées n = {document['n_labelled']}, "
        f"hors vocabulaire n = {document['n_out_of_space']})"
    )
    for axis in (top, bottom):
        axis.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_outputs(cfg: Config, document: dict[str, Any]) -> tuple[Path, Path]:
    """Write the JSON then the figure; return their paths."""
    json_path, figure_path = cfg.paths.threshold_curve, cfg.paths.threshold_curve_figure
    if json_path is None or figure_path is None:
        raise CurveConfigError(
            "paths.threshold_curve and paths.threshold_curve_figure are required "
            "(STACKTAGGER_CONFIG=configs/config_v2.yaml)"
        )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_figure(document, figure_path)
    return json_path, figure_path


def main() -> int:
    """CLI entry point (``make threshold-curve-v2``)."""
    setup_logging()
    cfg = load_config()
    set_global_seed(cfg.seed)
    try:
        json_path, figure_path = write_outputs(cfg, compute_curves(cfg))
    except (CurveConfigError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 1
    logger.info("wrote %s and %s", json_path, figure_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
