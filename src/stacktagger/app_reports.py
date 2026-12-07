"""Reports read by the demo's comparison tab (T11). Every number comes from ``reports_dir``.

Reads ``metrics/<name>.json`` (Test, schema v1), ``similarity.json`` (T09) and
``val_metrics.json`` (copy of the Val metrics, ``make val-summary``), and nothing else.

Import constraint: this module runs in the light demo image, so it only imports the standard
library and ``pandas`` (a streamlit dependency). ``REPORTS_DIR`` is read from the environment,
not from ``configs/config.yaml`` (documented exception to rule 6); the file names are kept
consistent with the config by tests.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

REPORTS_DIR_ENV = "REPORTS_DIR"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RECOMMENDED_MODEL = "minilm_linear"  # fallback when /health is unreachable (= serving.yaml)
METRICS_SUBDIR = "metrics"
SIMILARITY_FILE = "similarity.json"
VAL_METRICS_FILE = "val_metrics.json"
VAL_SCHEMA_VERSION = 1
MISSING = "—"
TABLE_COLUMNS = [
    "Modèle",
    "micro-F1 [IC95]",
    "macro-F1",
    "P@1",
    "R@3",
    "Latence p50 (ms)",
    "Taille (Mo)",
    "Entraînement (s)",
]


@dataclass(frozen=True)
class ModelReport:
    model: str
    micro_f1: float | None
    micro_f1_ci95: tuple[float, float] | None
    macro_f1: float | None
    precision_at_1: float | None
    recall_at_3: float | None
    latency_p50_ms: float | None
    size_mb: float | None
    train_time_s: float | None
    train_device: str | None
    val_micro_f1: float | None
    val_seeds_mean: float | None
    val_seeds_std: float | None


@dataclass(frozen=True)
class SimilarityReport:
    k: int
    tag_overlap_at_k: float
    n_indexed: int
    query_latency_p50_ms: float | None
    encoder: str


@dataclass(frozen=True)
class Comparison:
    models: list[ModelReport]
    similarity: SimilarityReport | None
    val_available: bool
    warnings: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.models and self.similarity is None


@dataclass(frozen=True)
class Recommendation:
    model: str
    test_micro_f1: float
    ci95: tuple[float, float] | None
    latency_p50_ms: float | None
    val_micro_f1: float | None
    val_test_drop: float | None
    best_val_model: str | None


def reports_dir_from_env() -> Path:
    """``$REPORTS_DIR``, else ``<project root>/reports``."""
    value = os.environ.get(REPORTS_DIR_ENV)
    return Path(value) if value else PROJECT_ROOT / "reports"


def _get(data: Any, *keys: str) -> Any:
    """Nested lookup; ``None`` as soon as a key is missing."""
    for key in keys:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def _ci95(value: Any) -> tuple[float, float] | None:
    if isinstance(value, list | tuple) and len(value) == 2:
        return float(value[0]), float(value[1])
    return None


def _read(path: Path, warnings: list[str]) -> dict[str, Any] | None:
    """JSON object of ``path``, or ``None`` (with a warning when the file is unreadable)."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        warnings.append(f"{path.name} illisible : ignoré")
        return None
    if not isinstance(data, dict):
        warnings.append(f"{path.name} n'est pas un objet JSON : ignoré")
        return None
    return data


def _val_models(reports_dir: Path, warnings: list[str]) -> dict[str, Any] | None:
    path = reports_dir / VAL_METRICS_FILE
    if not path.is_file():
        warnings.append(f"{VAL_METRICS_FILE} absent : lancez make val-summary")
        return None
    data = _read(path, warnings)
    if data is None:
        return None
    if data.get("schema_version") != VAL_SCHEMA_VERSION:
        warnings.append(f"{VAL_METRICS_FILE} : schema_version inconnu, ignoré")
        return None
    models = data.get("models")
    return models if isinstance(models, dict) else {}


def _model_report(name: str, data: dict[str, Any], val: dict[str, Any] | None) -> ModelReport:
    val_entry = (val or {}).get(name)
    return ModelReport(
        model=str(data.get("model") or name),
        micro_f1=_get(data, "classification", "micro_f1"),
        micro_f1_ci95=_ci95(_get(data, "robustness", "micro_f1_ci95")),
        macro_f1=_get(data, "classification", "macro_f1"),
        precision_at_1=_get(data, "ranking", "precision_at_1"),
        recall_at_3=_get(data, "ranking", "recall_at_3"),
        latency_p50_ms=_get(data, "ops", "latency_ms", "single", "p50"),
        size_mb=_get(data, "ops", "model_size_mb"),
        train_time_s=_get(data, "ops", "train_time_s"),
        train_device=_get(data, "ops", "train_device"),
        val_micro_f1=_get(val_entry, "classification", "micro_f1"),
        val_seeds_mean=_get(val_entry, "seeds", "mean"),
        val_seeds_std=_get(val_entry, "seeds", "std"),
    )


def _similarity(reports_dir: Path, warnings: list[str]) -> SimilarityReport | None:
    data = _read(reports_dir / SIMILARITY_FILE, warnings)
    if data is None:
        return None
    try:
        return SimilarityReport(
            k=int(data["k"]),
            tag_overlap_at_k=float(data["tag_overlap_at_k"]),
            n_indexed=int(data["n_indexed"]),
            query_latency_p50_ms=_get(data, "query_latency_ms", "p50"),
            encoder=str(data["encoder"]),
        )
    except (KeyError, TypeError, ValueError):
        warnings.append(f"{SIMILARITY_FILE} incomplet : ignoré")
        return None


def _display_order(models: list[ModelReport], recommended: str) -> list[ModelReport]:
    """Recommended model first, then by Test micro-F1 descending (missing values last)."""
    return sorted(
        models,
        key=lambda m: (
            m.model != recommended,
            m.micro_f1 is None,
            -(m.micro_f1 or 0.0),
            m.model,
        ),
    )


def load_comparison(reports_dir: Path) -> Comparison:
    """Everything the comparison tab shows, read from ``reports_dir`` only."""
    if not reports_dir.is_dir():
        return Comparison([], None, False, [])
    warnings: list[str] = []
    val = _val_models(reports_dir, warnings)
    models = []
    for path in sorted((reports_dir / METRICS_SUBDIR).glob("*.json")):
        data = _read(path, warnings)
        if data is not None:
            models.append(_model_report(path.stem, data, val))
    return Comparison(
        models=_display_order(models, RECOMMENDED_MODEL),
        similarity=_similarity(reports_dir, warnings),
        val_available=val is not None,
        warnings=warnings,
    )


def recommend(c: Comparison, recommended: str = RECOMMENDED_MODEL) -> Recommendation | None:
    """Figures of the recommendation box; ``None`` without a Test report of ``recommended``."""
    report = next((m for m in c.models if m.model == recommended), None)
    if report is None or report.micro_f1 is None:
        return None
    drop = None
    if report.val_micro_f1 is not None:
        drop = report.val_micro_f1 - report.micro_f1
    with_val = [m for m in c.models if m.val_micro_f1 is not None]
    best_val = max(with_val, key=lambda m: m.val_micro_f1 or 0.0).model if with_val else None
    return Recommendation(
        model=report.model,
        test_micro_f1=report.micro_f1,
        ci95=report.micro_f1_ci95,
        latency_p50_ms=report.latency_p50_ms,
        val_micro_f1=report.val_micro_f1,
        val_test_drop=drop,
        best_val_model=best_val,
    )


def _fmt(value: float | None, spec: str) -> str:
    return MISSING if value is None else format(value, spec)


def _fmt_micro(m: ModelReport) -> str:
    if m.micro_f1 is None:
        return MISSING
    if m.micro_f1_ci95 is None:
        return format(m.micro_f1, ".3f")
    low, high = m.micro_f1_ci95
    return f"{m.micro_f1:.3f} [{low:.3f}, {high:.3f}]"


def comparison_table(c: Comparison) -> pd.DataFrame:
    """Display table (French column names, rounded strings, ``—`` for missing values)."""
    rows = [
        [
            m.model,
            _fmt_micro(m),
            _fmt(m.macro_f1, ".3f"),
            _fmt(m.precision_at_1, ".3f"),
            _fmt(m.recall_at_3, ".3f"),
            _fmt(m.latency_p50_ms, ".3g"),
            _fmt(m.size_mb, ".3g"),
            _fmt(m.train_time_s, ".1f"),
        ]
        for m in c.models
    ]
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)
