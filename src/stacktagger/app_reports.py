"""Reports read by the demo's comparison tab (T11). Every number comes from ``reports_dir``.

Reads the metrics of the four models (Test, schema v1), the similarity report, the Val metrics
and, for a generation other than v1, the drift report: nothing else.

The reports shown are those of the served generation: when ``STACKTAGGER_CONFIG`` is set (same
variable as the API), the paths come from that config (``inherits`` resolved, paths relative to
the project root = parent of the config directory). Without it, the historical layout of
``REPORTS_DIR`` is kept (v1).

Import constraint: this module runs in the light demo image, so it only imports the standard
library, ``pandas`` (a streamlit dependency) and ``yaml``; it must not import
``stacktagger.config`` (numpy, pydantic). ``REPORTS_DIR`` and ``STACKTAGGER_CONFIG`` are read
from the environment (documented exception to rule 6).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

REPORTS_DIR_ENV = "REPORTS_DIR"
CONFIG_ENV = "STACKTAGGER_CONFIG"  # same variable as the API (stacktagger.config.CONFIG_ENV_VAR)
DEFAULT_GENERATION = "v1"
MODEL_NAMES = ("naive", "tfidf_linear", "minilm_linear", "distilbert")
V1_TEST_SUFFIX = "_test_v1"  # <model>_test_v1.json: v1 model on the v1 Test (annex file)
V1_RECENT_SUFFIX = "_v1_on_test_recent"  # <model>_v1_on_test_recent.json (annex file)
SPLIT_LABELS = {"test": "test", "test_recent": "test récent"}
NO_SIMILARITY_NOTE = (
    "aucun rapport de similarité pour la génération {generation} "
    "(l'index est celui de v1, non réévalué)"
)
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
class ServedReports:
    """Where the reports of the served generation live (resolved paths, nothing is read here)."""

    generation: str
    root: Path  # directory shown in the "no report" message
    metrics_dir: Path
    val_metrics: Path
    similarity_report: Path
    drift_report: Path | None = None
    threshold_curve: Path | None = None  # Val curve vs global threshold (#42), v2 only
    v1_metrics_dir: Path | None = None  # metrics of the inherited (v1) config
    max_drop_points: float | None = (
        None  # X of the served generation (drift.max_micro_f1_drop_points)
    )


@dataclass(frozen=True)
class Comparison:
    models: list[ModelReport]
    similarity: SimilarityReport | None
    val_available: bool
    warnings: list[str] = field(default_factory=list)
    generation: str = DEFAULT_GENERATION
    split: str | None = None
    similarity_note: str | None = None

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


@dataclass(frozen=True)
class Score:
    micro_f1: float
    ci95: tuple[float, float] | None
    n_samples: int | None


@dataclass(frozen=True)
class Evolution:
    """v1 -> v2 and drift figures of one model, each read from an existing report (or ``None``)."""

    model: str
    v1_on_v1_test: Score | None  # <v1 metrics_dir>/<model>.json
    v2_on_v1_test: (
        Score | None
    )  # <metrics_dir>/<model>_test_v1.json (informative, test already seen)
    v1_on_recent: Score | None  # <metrics_dir>/<model>_v1_on_test_recent.json
    v2_on_recent: Score | None  # <metrics_dir>/<model>.json
    recent_n_questions: int | None
    served_max_drop_points: float | None  # X of the served generation, from the config
    served_drop_points: float | None  # displayed subtraction: v2 on test v1 - v2 on recent
    v1_max_drop_points: float | None  # drift report, guard.proposed_max_drop_points
    v1_observed_drop_points: float | None  # drift report, guard.models.<model>


@dataclass(frozen=True)
class Rate:
    rate: float
    ci95: tuple[float, float] | None


@dataclass(frozen=True)
class OutOfSpace:
    """Share of out-of-vocabulary questions that get a (false) tag, v1 then v2, recent test."""

    model: str
    n_questions: int | None
    v1: Rate | None
    v2: Rate | None


def reports_dir_from_env() -> Path:
    """``$REPORTS_DIR``, else ``<project root>/reports``."""
    value = os.environ.get(REPORTS_DIR_ENV)
    return Path(value) if value else PROJECT_ROOT / "reports"


def legacy_reports(reports_dir: Path) -> ServedReports:
    """Historical layout (v1): ``metrics/``, ``val_metrics.json``, ``similarity.json``."""
    return ServedReports(
        generation=DEFAULT_GENERATION,
        root=reports_dir,
        metrics_dir=reports_dir / METRICS_SUBDIR,
        val_metrics=reports_dir / VAL_METRICS_FILE,
        similarity_report=reports_dir / SIMILARITY_FILE,
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    import yaml  # lazy: only needed when STACKTAGGER_CONFIG is set (import guard of the demo)

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"configuration illisible : {path} ({exc.__class__.__name__})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"configuration invalide : {path} n'est pas un objet YAML")
    return data


def served_reports_from_config(config_path: Path) -> ServedReports:
    """Report paths of the generation described by ``config_path`` (one ``inherits`` level)."""
    raw = _read_yaml(config_path)
    parent_name = raw.pop("inherits", None)
    paths: dict[str, Any] = {}
    drift: dict[str, Any] = {}
    v1_metrics: Any = None
    if parent_name:
        parent = _read_yaml(config_path.parent / str(parent_name))
        paths.update(parent.get("paths") or {})
        drift.update(parent.get("drift") or {})
        v1_metrics = paths.get("metrics_dir")
    paths.update(raw.get("paths") or {})
    drift.update(raw.get("drift") or {})
    root = config_path.parent.parent
    try:
        metrics_dir, val_metrics, similarity = (
            root / paths["metrics_dir"],
            root / paths["val_metrics"],
            root / paths["similarity_report"],
        )
    except KeyError as exc:
        raise ValueError(f"configuration invalide : paths.{exc.args[0]} manquant") from exc
    drift_report = paths.get("drift_report")
    return ServedReports(
        generation=str(raw.get("generation") or DEFAULT_GENERATION),
        root=metrics_dir.parent,
        metrics_dir=metrics_dir,
        val_metrics=val_metrics,
        similarity_report=similarity,
        drift_report=root / drift_report if drift_report else None,
        threshold_curve=root / paths["threshold_curve"] if paths.get("threshold_curve") else None,
        v1_metrics_dir=root / v1_metrics if v1_metrics else None,
        max_drop_points=drift.get("max_micro_f1_drop_points"),
    )


def served_reports_from_env() -> ServedReports:
    """Reports of the served generation: ``$STACKTAGGER_CONFIG`` if set, else ``$REPORTS_DIR``."""
    config = os.environ.get(CONFIG_ENV)
    if config:
        return served_reports_from_config(Path(config))
    return legacy_reports(reports_dir_from_env())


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


def _val_models(path: Path, warnings: list[str]) -> dict[str, Any] | None:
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


def _similarity(path: Path, warnings: list[str]) -> SimilarityReport | None:
    data = _read(path, warnings)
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


def load_comparison(source: Path | ServedReports) -> Comparison:
    """Everything the comparison tab shows: a reports directory (v1) or a served generation."""
    served = legacy_reports(source) if isinstance(source, Path) else source
    if not served.root.is_dir():
        return Comparison([], None, False, [], generation=served.generation)
    warnings: list[str] = []
    val = _val_models(served.val_metrics, warnings)
    models = []
    splits: list[str] = []
    for name in MODEL_NAMES:  # annex files of the directory (*_test_v1, ...) are not models
        data = _read(served.metrics_dir / f"{name}.json", warnings)
        if data is not None:
            models.append(_model_report(name, data, val))
            if isinstance(data.get("split"), str):
                splits.append(data["split"])
    similarity = _similarity(served.similarity_report, warnings)
    note = None
    if similarity is None and served.generation != DEFAULT_GENERATION:
        note = NO_SIMILARITY_NOTE.format(generation=served.generation)
    return Comparison(
        models=_display_order(models, RECOMMENDED_MODEL),
        similarity=similarity,
        val_available=val is not None,
        warnings=warnings,
        generation=served.generation,
        split=splits[0] if splits else None,
        similarity_note=note,
    )


def split_label(split: str | None) -> str:
    """Human label of a metrics ``split`` field (unknown values are shown as is)."""
    return MISSING if split is None else SPLIT_LABELS.get(split, split)


def _score(data: dict[str, Any] | None) -> Score | None:
    micro = _get(data, "classification", "micro_f1")
    if micro is None:
        return None
    return Score(
        micro_f1=micro,
        ci95=_ci95(_get(data, "robustness", "micro_f1_ci95")),
        n_samples=_get(data, "n_samples"),
    )


def load_evolution(served: ServedReports, model: str) -> Evolution | None:
    """v1 -> v2 and drift figures of ``model``; ``None`` for v1 or when nothing is available."""
    if served.generation == DEFAULT_GENERATION:
        return None
    warnings: list[str] = []
    metrics = served.metrics_dir
    drift = _read(served.drift_report, warnings) if served.drift_report else None
    v1_on_v1 = (
        _score(_read(served.v1_metrics_dir / f"{model}.json", warnings))
        if served.v1_metrics_dir
        else None
    )
    v2_on_v1 = _score(_read(metrics / f"{model}{V1_TEST_SUFFIX}.json", warnings))
    v2_on_recent = _score(_read(metrics / f"{model}.json", warnings))
    drop = None
    if v2_on_v1 is not None and v2_on_recent is not None:
        drop = (v2_on_v1.micro_f1 - v2_on_recent.micro_f1) * 100  # definition of the guard
    evolution = Evolution(
        model=model,
        v1_on_v1_test=v1_on_v1,
        v2_on_v1_test=v2_on_v1,
        v1_on_recent=_score(_read(metrics / f"{model}{V1_RECENT_SUFFIX}.json", warnings)),
        v2_on_recent=v2_on_recent,
        recent_n_questions=_get(drift, "dataset", "n_questions"),
        served_max_drop_points=served.max_drop_points,
        served_drop_points=drop,
        v1_max_drop_points=_get(drift, "guard", "proposed_max_drop_points"),
        v1_observed_drop_points=_get(drift, "guard", "models", model, "observed_drop_points"),
    )
    figures = [
        v for k, v in vars(evolution).items() if k not in ("model", "served_max_drop_points")
    ]
    return evolution if any(v is not None for v in figures) else None


def _rate(data: dict[str, Any] | None) -> Rate | None:
    value = _get(data, "extra", "out_of_space_test", "rate_any_prediction")
    if value is None:
        return None
    return Rate(float(value), _ci95(_get(data, "extra", "out_of_space_test", "rate_ci95")))


def load_out_of_space(served: ServedReports) -> list[OutOfSpace]:
    """False-positive rate on out-of-vocabulary questions, v1 then v2, for the four models."""
    if served.generation == DEFAULT_GENERATION:
        return []
    warnings: list[str] = []
    rows = []
    for name in MODEL_NAMES:
        v1 = _read(served.metrics_dir / f"{name}{V1_RECENT_SUFFIX}.json", warnings)
        v2 = _read(served.metrics_dir / f"{name}.json", warnings)
        n = _get(v2, "extra", "out_of_space_test", "n_questions")
        if n is None:
            n = _get(v1, "extra", "out_of_space_test", "n_questions")
        row = OutOfSpace(name, n, _rate(v1), _rate(v2))
        if row.v1 is not None or row.v2 is not None:
            rows.append(row)
    return rows


THRESHOLD_CURVE_SCHEMA_VERSION = 1
CURVE_COLUMNS = [
    "Modèle",
    "Seuil global",
    "micro-F1 Val (étiquetées)",
    "Faux positifs hors vocabulaire",
]


@dataclass(frozen=True)
class ThresholdCurve:
    """Val micro-F1 and out-of-space false-positive rate per global threshold (one row each)."""

    points: pd.DataFrame  # columns CURVE_COLUMNS
    n_labelled: int
    n_out_of_space: int


def load_threshold_curve(served: ServedReports) -> ThresholdCurve | None:
    """The curve written by ``make threshold-curve-v2``; ``None`` if absent or unreadable."""
    if served.threshold_curve is None:
        return None
    data = _read(served.threshold_curve, [])
    if data is None or data.get("schema_version") != THRESHOLD_CURVE_SCHEMA_VERSION:
        return None
    try:
        rows = [
            {
                CURVE_COLUMNS[0]: str(name),
                CURVE_COLUMNS[1]: float(p["threshold"]),
                CURVE_COLUMNS[2]: float(p["micro_f1_labelled"]),
                CURVE_COLUMNS[3]: float(p["out_of_space_rate"]),
            }
            for name, curve in data["models"].items()
            for p in curve["points"]
        ]
        n_labelled, n_out = int(data["n_labelled"]), int(data["n_out_of_space"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    if not rows:
        return None
    return ThresholdCurve(pd.DataFrame(rows), n_labelled, n_out)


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
