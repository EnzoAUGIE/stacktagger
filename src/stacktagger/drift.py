"""Drift of the v1 models on the recent dataset: ``python -m stacktagger.drift``.

The recent file is opened exactly once. ``run_drift`` loads everything else first (labels,
historical dataset, v1 reference metrics, v1 models) and only then reads the recent CSV; nothing
is logged before ``reports/drift_recent.json`` is written. The existing report blocks a second
run (there is no ``--force``: delete the file by hand to measure again).

Thresholds are the v1 per-tag thresholds, never re-tuned. Metrics use the Top-30 v1 label space
only (tags outside it count neither as true positives nor as false negatives).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from stacktagger.config import Config, load_config, set_global_seed, setup_logging
from stacktagger.data.load import load_dataset, load_labels
from stacktagger.data.preprocess import add_labels, binarize, select_top_labels
from stacktagger.data.recent import RecentLoadStats, load_recent
from stacktagger.evaluate import _git_commit
from stacktagger.metrics import (
    apply_thresholds,
    bootstrap_ci,
    classification_metrics,
    precision_at_k_upper_bound,
    ranking_metrics,
)
from stacktagger.models.base import TagModel, check_labels_aligned
from stacktagger.models.registry import (
    ModelUnavailableError,
    UnknownModelError,
    available_models,
    load_model,
)

logger = logging.getLogger(__name__)

DRIFT_SCHEMA_VERSION = 1
_TOP_PREDICTED = 10
_REFERENCE_SPLIT = "test"
_GUARD_METHOD = (
    "X = ceil(100 * sqrt(h_v1^2 + h_recent^2)) points of micro-F1 for the production model, where "
    "h_v1 and h_recent are the half-widths of the 95% bootstrap CIs of the v1 Test and of the "
    "recent dataset (independent samples, same protocol). A larger drop exceeds the sampling "
    "noise of both measures."
)


class DriftAlreadyMeasuredError(RuntimeError):
    """The drift report exists: the recent dataset is opened only once."""


@dataclass(frozen=True)
class DriftInputs:
    """Everything that is not the recent dataset."""

    labels: list[str]  # label space v1 (labels.json), v1 order
    historical: pd.DataFrame  # dataset.parquet: post_id, title, tags, labels
    references: dict[str, dict[str, Any]]  # reports/metrics/<m>.json, read as is
    models: dict[str, TagModel]  # v1 models, already loaded


def propose_max_drop(reference_ci: tuple[float, float], recent_ci: tuple[float, float]) -> float:
    """Smallest whole number of micro-F1 points above the combined 95% noise of two CIs."""
    h_ref = (reference_ci[1] - reference_ci[0]) / 2.0
    h_rec = (recent_ci[1] - recent_ci[0]) / 2.0
    # round() first so that a float artefact just above an integer does not add a point.
    return float(math.ceil(round(100.0 * math.hypot(h_ref, h_rec), 9)))


def _combined_half_width(
    reference_ci: tuple[float, float], recent_ci: tuple[float, float]
) -> float:
    h_ref = (reference_ci[1] - reference_ci[0]) / 2.0
    h_rec = (recent_ci[1] - recent_ci[0]) / 2.0
    return math.hypot(h_ref, h_rec)


def _summary(values: pd.Series) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _histogram(counts: pd.Series, start: int, stop: int) -> dict[str, int]:
    top = max(stop, int(counts.max()) if len(counts) else stop)
    return {str(k): int((counts == k).sum()) for k in range(start, top + 1)}


def _dataset_section(
    recent: pd.DataFrame,
    stats: RecentLoadStats,
    historical: pd.DataFrame,
    n_labelled: int,
    labelled_counts: pd.Series,
) -> dict[str, Any]:
    tag_counts = recent["tags"].map(len)
    all_tags = [tag for tags in recent["tags"] for tag in tags]
    distinct = set(all_tags)
    titles = recent["title"]
    hist_titles = set(historical["title"])
    hist_titles_folded = {title.casefold() for title in hist_titles}
    return {
        "n_rows": stats.n_rows,
        "n_questions": len(recent),
        "n_empty_questions": stats.n_empty_questions,
        "has_bom": stats.has_bom,
        "n_distinct_tags": len(distinct),
        "n_distinct_tags_without_null": len(distinct - {"null"}),
        "n_tag_assignments": len(all_tags),
        "tags_per_question_mean": float(tag_counts.mean()),
        "tags_per_question_hist": _histogram(tag_counts, 0, 5),
        "n_null_tag": all_tags.count("null"),
        "n_tags_normalized": stats.n_tags_normalized,
        "n_duplicate_tags": stats.n_duplicate_tags,
        "title_chars": _summary(titles.str.len()),
        "title_words": _summary(titles.str.split().map(len)),
        "n_duplicate_titles_within": int(len(recent) - titles.nunique()),
        "n_titles_common_with_historical": int(titles.isin(hist_titles).sum()),
        "n_titles_common_with_historical_casefold": int(
            titles.str.casefold().isin(hist_titles_folded).sum()
        ),
        "n_labelled": n_labelled,
        "n_out_of_space": len(recent) - n_labelled,
        "labels_per_labelled_question_mean": float(labelled_counts.mean()),
        "labels_per_question_hist": _histogram(labelled_counts, 1, 5),
    }


def _frequency_sections(
    recent: pd.DataFrame, inputs: DriftInputs, n_emerging: int, top_k: int
) -> dict[str, Any]:
    labels = inputs.labels
    historical = inputs.historical
    hist_counts: Counter[str] = Counter()
    for tags in historical["tags"]:
        hist_counts.update(set(tags))
    recent_counts: Counter[str] = Counter()
    for tags in recent["tags"]:
        recent_counts.update(set(tags))
    n_hist, n_recent = len(historical), len(recent)

    frequencies = []
    for tag in labels:
        hist_share = hist_counts[tag] / n_hist
        recent_share = recent_counts[tag] / n_recent
        frequencies.append(
            {
                "tag": tag,
                "historical_count": hist_counts[tag],
                "historical_share": hist_share,
                "recent_count": recent_counts[tag],
                "recent_share": recent_share,
                "delta_share_points": 100.0 * (recent_share - hist_share),
            }
        )
    emerging = sorted(
        (tag for tag in recent_counts if tag not in hist_counts and tag not in labels),
        key=lambda tag: (-recent_counts[tag], tag),
    )[:n_emerging]
    recent_top, _ = select_top_labels(recent, top_k)
    return {
        "label_frequencies": frequencies,
        "disappeared_labels": [tag for tag in labels if recent_counts[tag] == 0],
        "emerging_tags": [
            {
                "tag": tag,
                "recent_count": recent_counts[tag],
                "recent_share": recent_counts[tag] / n_recent,
            }
            for tag in emerging
        ],
        "recent_top30_overlap": {
            "n_common": len(set(recent_top) & set(labels)),
            "recent_only": [tag for tag in recent_top if tag not in labels],
            "historical_only": [tag for tag in labels if tag not in recent_top],
        },
    }


def _reference_section(reference: dict[str, Any], name: str) -> dict[str, Any]:
    return {
        "source": f"reports/metrics/{name}.json",
        "micro_f1": reference["classification"]["micro_f1"],
        "macro_f1": reference["classification"]["macro_f1"],
        "precision_at_1": reference["ranking"]["precision_at_1"],
        "recall_at_3": reference["ranking"]["recall_at_3"],
        "per_tag_f1": reference["classification"]["per_tag_f1"],
        "micro_f1_ci95": reference["robustness"]["micro_f1_ci95"],
        "n_samples": reference["n_samples"],
        "generated_at": reference["generated_at"],
        "git_commit": reference["git_commit"],
    }


def _model_section(
    model: TagModel,
    reference: dict[str, Any],
    name: str,
    scores: np.ndarray,
    mask: np.ndarray,
    Y: np.ndarray,
    labels: list[str],
    cfg: Config,
) -> dict[str, Any]:
    boot = cfg.evaluation.bootstrap
    Y_pred_all = apply_thresholds(scores, model.thresholds)
    Y_pred, scores_in = Y_pred_all[mask], scores[mask]
    classification = classification_metrics(Y, Y_pred, labels)
    ranking = ranking_metrics(Y, scores_in)
    low, high = bootstrap_ci(Y, Y_pred, boot.n_resamples, boot.confidence, cfg.seed)

    support = Y.sum(axis=0)
    per_tag = classification["per_tag_f1"]
    present = [tag for tag, n in zip(labels, support, strict=True) if n > 0]
    per_tag_f1: dict[str, float | None] = {
        tag: (per_tag[tag] if n > 0 else None) for tag, n in zip(labels, support, strict=True)
    }
    recent_section = {
        "n_samples": int(len(Y)),
        "micro_f1": classification["micro_f1"],
        "macro_f1_all_labels": classification["macro_f1"],
        "macro_f1_present_labels": float(np.mean([per_tag[tag] for tag in present])),
        "n_present_labels": len(present),
        "samples_f1": classification["samples_f1"],
        "hamming_loss": classification["hamming_loss"],
        "precision_at_1": ranking["precision_at_1"],
        "precision_at_3": ranking["precision_at_3"],
        "precision_at_3_upper_bound": precision_at_k_upper_bound(Y, 3),
        "recall_at_3": ranking["recall_at_3"],
        "lrap": ranking["lrap"],
        "micro_f1_ci95": [low, high],
        "n_resamples": boot.n_resamples,
        "confidence": boot.confidence,
        "empty_prediction_rate": float((Y_pred.sum(axis=1) == 0).mean()),
        "per_tag_f1": per_tag_f1,
        "per_tag_support": {tag: int(n) for tag, n in zip(labels, support, strict=True)},
    }

    Y_out = Y_pred_all[~mask]
    n_out = int(len(Y_out))
    predicted = Counter(
        {tag: int(n) for tag, n in zip(labels, Y_out.sum(axis=0), strict=True) if n}
    )
    ranked = sorted(predicted.items(), key=lambda item: (-item[1], item[0]))[:_TOP_PREDICTED]
    out_of_space = {
        "n_questions": n_out,
        "rate_any_prediction": float((Y_out.sum(axis=1) > 0).mean()) if n_out else None,
        "mean_predicted_labels": float(Y_out.sum(axis=1).mean()) if n_out else None,
        "top_predicted_tags": [{"tag": tag, "n_questions": n} for tag, n in ranked],
    }

    ref = _reference_section(reference, name)
    delta = {
        "micro_f1": recent_section["micro_f1"] - ref["micro_f1"],
        "macro_f1": recent_section["macro_f1_all_labels"] - ref["macro_f1"],
        "precision_at_1": recent_section["precision_at_1"] - ref["precision_at_1"],
        "recall_at_3": recent_section["recall_at_3"] - ref["recall_at_3"],
        "drop_points": 100.0 * (ref["micro_f1"] - recent_section["micro_f1"]),
    }
    return {
        "recent": recent_section,
        "out_of_space": out_of_space,
        "reference_v1_test": ref,
        "delta": delta,
    }


def _guard_section(
    models: dict[str, dict[str, Any]], serving_default: str, seed_std: float | None
) -> dict[str, Any]:
    def widths(name: str) -> tuple[float, float, float]:
        ref_ci = tuple(models[name]["reference_v1_test"]["micro_f1_ci95"])
        rec_ci = tuple(models[name]["recent"]["micro_f1_ci95"])
        return (
            (ref_ci[1] - ref_ci[0]) / 2.0,
            (rec_ci[1] - rec_ci[0]) / 2.0,
            _combined_half_width(ref_ci, rec_ci),
        )

    h_v1, h_recent, combined = widths(serving_default)
    proposed = propose_max_drop(
        tuple(models[serving_default]["reference_v1_test"]["micro_f1_ci95"]),
        tuple(models[serving_default]["recent"]["micro_f1_ci95"]),
    )
    per_model = {}
    for name, section in models.items():
        observed = section["delta"]["drop_points"]
        per_model[name] = {
            "combined_half_width": widths(name)[2],
            "observed_drop_points": observed,
            "within_proposed": observed <= proposed,
        }
    return {
        "method": _GUARD_METHOD,
        "model": serving_default,
        "half_width_v1": h_v1,
        "half_width_recent": h_recent,
        "combined_half_width": combined,
        "proposed_max_drop_points": proposed,
        "models": per_model,
        "seed_std_val_distilbert": seed_std,
    }


def build_drift_report(
    recent: pd.DataFrame,
    stats: RecentLoadStats,
    inputs: DriftInputs,
    cfg: Config,
    *,
    serving_default: str,
    seed_std: float | None,
    generated_at: str,
    git_commit: str | None,
    recent_csv_sha256: str,
) -> dict[str, Any]:
    """Compute the whole report in memory (no I/O)."""
    if cfg.drift is None:
        raise ValueError("The `drift` section is missing from the configuration")
    if serving_default not in inputs.models:
        raise ValueError(f"Serving default model {serving_default!r} has no drift measure")
    labels = inputs.labels
    labelled = add_labels(recent, labels)
    mask = labelled["labels"].map(len).to_numpy() > 0
    Y = binarize(labelled.loc[mask, "labels"].tolist(), labels)
    titles = recent["title"].tolist()
    boot = cfg.evaluation.bootstrap

    models: dict[str, dict[str, Any]] = {}
    for name, model in inputs.models.items():
        scores = model.predict_proba(titles)  # one pass over labelled and out-of-space questions
        models[name] = _model_section(
            model, inputs.references[name], name, scores, mask, Y, labels, cfg
        )

    labelled_counts = labelled.loc[mask, "labels"].map(len)
    return {
        "schema_version": DRIFT_SCHEMA_VERSION,
        "generated_at": generated_at,
        "git_commit": git_commit,
        "protocol": {
            "recent_csv": Path(os.path.relpath(cfg.paths.recent_csv, cfg.root)).as_posix(),
            "recent_csv_sha256": recent_csv_sha256,
            "label_space": "data/processed/labels.json, Top-30 v1, inchangé",
            "thresholds": "seuils par tag v1, non réajustés",
            "reference": "reports/metrics/<m>.json, relus sans recalcul",
            "bootstrap": {
                "n_resamples": boot.n_resamples,
                "confidence": boot.confidence,
                "seed": cfg.seed,
            },
            "single_opening": True,
            "models": list(inputs.models),
        },
        "dataset": _dataset_section(
            recent, stats, inputs.historical, int(mask.sum()), labelled_counts
        ),
        "historical_reference": {
            "n_questions": len(inputs.historical),
            "source": "data/processed/dataset.parquet + labels.json counts",
        },
        **_frequency_sections(recent, inputs, cfg.drift.n_emerging_tags, cfg.labels.top_k),
        "models": models,
        "guard": _guard_section(models, serving_default, seed_std),
    }


def _serving_default(cfg: Config) -> str:
    serving = yaml.safe_load(cfg.paths.serving.read_text(encoding="utf-8"))
    return str(serving["default_model"])


def _retained_seed_std(cfg: Config) -> float | None:
    """Std between seeds (Val) of the retained DistilBERT config, if the file lists one."""
    path = cfg.paths.distilbert_experiments
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    for config in payload.get("configs", []):
        if config.get("retained"):
            return config.get("std")
    return None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_inputs(
    cfg: Config, load: Callable[[str, Config], TagModel]
) -> tuple[DriftInputs, str, float | None]:
    labels = load_labels(cfg)
    historical = load_dataset(cfg)
    references: dict[str, dict[str, Any]] = {}
    models: dict[str, TagModel] = {}
    for name in available_models():
        path = cfg.paths.metrics_dir / f"{name}.json"
        reference = json.loads(path.read_text(encoding="utf-8"))
        if reference["labels"] != labels or reference["split"] != _REFERENCE_SPLIT:
            raise ValueError(f"{path} does not describe the v1 {_REFERENCE_SPLIT} on these labels")
        references[name] = reference
        model = load(name, cfg)
        check_labels_aligned(model.labels, labels)
        models[name] = model
    inputs = DriftInputs(labels, historical, references, models)
    return inputs, _serving_default(cfg), _retained_seed_std(cfg)


def run_drift(
    cfg: Config, *, load: Callable[[str, Config], TagModel] = load_model
) -> dict[str, Any]:
    """Measure the drift once and write ``paths.drift_report``; return the report."""
    if cfg.paths.drift_report is None or cfg.paths.recent_csv is None:
        raise ValueError("paths.drift_report and paths.recent_csv must be configured")
    if cfg.paths.drift_report.exists():
        raise DriftAlreadyMeasuredError(
            f"{cfg.paths.drift_report} exists: the recent dataset is opened only once"
        )
    inputs, serving_default, seed_std = _load_inputs(cfg, load)  # any failure stops before the CSV
    recent, stats = load_recent(cfg.paths.recent_csv)  # the only read of the recent dataset
    report = build_drift_report(
        recent,
        stats,
        inputs,
        cfg,
        serving_default=serving_default,
        seed_std=seed_std,
        generated_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit=_git_commit(cfg.root),
        recent_csv_sha256=_sha256(cfg.paths.recent_csv),
    )
    cfg.paths.drift_report.parent.mkdir(parents=True, exist_ok=True)
    cfg.paths.drift_report.write_text(
        json.dumps(report, indent=2, sort_keys=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name, section in report["models"].items():  # only after the file is written
        logger.info(
            "Drift %s: micro_f1 %.4f (v1 test %.4f)",
            name,
            section["recent"]["micro_f1"],
            section["reference_v1_test"]["micro_f1"],
        )
    return report


def main() -> int:
    """CLI entry point: 1 when the report exists or an input is missing."""
    setup_logging()
    cfg = load_config()
    set_global_seed(cfg.seed)
    try:
        run_drift(cfg)
    except DriftAlreadyMeasuredError as exc:
        logger.error("Mesure déjà faite : %s. Supprimez le fichier pour la refaire.", exc)
        return 1
    except (FileNotFoundError, ModelUnavailableError, UnknownModelError, ValueError) as exc:
        logger.error("Mesure de dérive impossible : %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
