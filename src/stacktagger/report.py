"""Comparative report ``reports/comparison.md`` and its figures, from generated JSON only (T15).

Inputs, all read from the paths of ``configs/config.yaml``:

- ``reports/metrics/<model>.json`` (Test, schema v1, required);
- ``reports/val_metrics.json``, ``reports/similarity.json``, ``reports/error_analysis.json``
  (T16) and ``reports/distilbert_experiments.json`` (issue #8), versioned and optional;
- ``models/distilbert/history.json`` and ``data/processed/`` (local only, optional);
- ``configs/serving.yaml``: the recommended model (``default_model``) and its fallback.

Every number of the report is read or computed from those files; every comparative sentence
(who is ahead, ratios, overlaps) is decided by the code at render time. A missing optional
source drops its section and says what to run. ``python -m stacktagger.report``
(``make report``, also run by ``make evaluate``).
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import os
import posixpath
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stacktagger.api.dependencies import load_serving_config
from stacktagger.config import Config, load_config, setup_logging
from stacktagger.data.load import SPLIT_NAMES, load_split
from stacktagger.export_experiments import EXPERIMENTS_ISSUE
from stacktagger.metrics import precision_at_k_upper_bound

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
HISTORY_FILE = "history.json"  # == models.distilbert.HISTORY_FILE (not imported: it pulls torch)
SEARCH_RESULTS_FILE = "search_results.json"  # == models.tfidf_linear.SEARCH_RESULTS_FILE
CALIBRATED_CLASSIFIER = "linear_svc_calibrated"  # OvR head of CalibratedClassifierCV per tag
CURVES_MODEL = "distilbert"  # registry key whose training curves and seeds are reported
BASELINE_MODEL = "naive"  # M0: no hyperparameter search, gives the Val/Test sampling noise
ENCODER_SUBDIR = "encoder"  # pretrained encoder embedded in models/<name>/ (minilm_linear)
RANKING_K = 3  # k of ranking.precision_at_3 / recall_at_3
MODEL_IDS = {"naive": "M0", "tfidf_linear": "M1", "distilbert": "M2", "minilm_linear": "M3"}


@dataclass(frozen=True)
class SplitStats:
    n_train: int
    n_val: int
    n_test: int
    labels_per_question_test: float
    p_at_k_ceiling: float  # metrics.precision_at_k_upper_bound(Y_test, RANKING_K)


@dataclass(frozen=True)
class ReportSources:
    test: dict[str, dict[str, Any]]  # model -> reports/metrics/<model>.json, sorted by name
    val: dict[str, dict[str, Any]]  # model -> val_metrics["models"][model]; {} if absent
    val_meta: dict[str, Any] | None  # val_metrics envelope (generated_at, source)
    similarity: dict[str, Any] | None
    history: list[dict[str, Any]] | None  # models/distilbert/history.json
    experiments: dict[str, Any] | None  # paths.distilbert_experiments
    error_analysis: dict[str, Any] | None  # paths.error_analysis
    split_stats: SplitStats | None  # needs data/processed/
    recommended: str  # serving.default_model
    fallback: str | None  # next serving model with a Test report
    batch_key: str  # f"batch_{cfg.evaluation.latency.batch_size}"
    val_candidates: dict[str, int]  # configurations compared on Val, per model
    val_epochs: int | None  # DistilBERT epochs evaluated on Val by early stopping
    encoder_size_mb: dict[str, float]  # size of models/<m>/encoder/ when present locally
    retained_classifier: dict[str, str]  # models/<m>/search_results.json best.classifier
    config_facts: dict[str, Any]  # DistilBERT params, latency protocol, paths (from cfg)
    warnings: tuple[str, ...]  # consistency problems, shown in the report


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _read_json(path: Path, root: Path, warnings: list[str]) -> Any:
    """Parsed JSON of ``path``; ``None`` if absent, or unreadable (with a warning)."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _warn(warnings, f"{_rel(path, root)} illisible : ignoré")
        return None


def _read_versioned(path: Path, root: Path, warnings: list[str]) -> dict[str, Any] | None:
    data = _read_json(path, root, warnings)
    if data is None:
        return None
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        _warn(warnings, f"{_rel(path, root)} : schema_version inconnu, ignoré")
        return None
    return data


def _one_line(message: str) -> str:
    """Escape CR, LF and the other control characters (log injection, python:S5145)."""
    return "".join(
        ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii") for ch in message
    )


def _warn(warnings: list[str], message: str) -> None:
    """Log ``message`` on one line; ``warnings`` (rendered in the report) keeps it as is."""
    logger.warning("%s", _one_line(message))
    warnings.append(message)


def _get(data: Any, *keys: str) -> Any:
    """Nested dict lookup; ``None`` as soon as a key is missing."""
    for key in keys:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def _test_reports(cfg: Config, warnings: list[str]) -> dict[str, dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    for path in sorted(cfg.paths.metrics_dir.glob("*.json")):
        data = _read_versioned(path, cfg.root, warnings)
        if data is not None:
            reports[path.stem] = data
    return reports


def _check_test_consistency(
    cfg: Config, test: dict[str, dict[str, Any]], warnings: list[str]
) -> None:
    for key in ("n_samples", "labels", "split"):
        values = {name: data.get(key) for name, data in test.items()}
        if len({json.dumps(v) for v in values.values()}) > 1:
            detail = ", ".join(f"{name} : {v}" for name, v in values.items())
            _warn(warnings, f"{key} diffère entre les rapports de Test ({detail})")
    for name, data in test.items():
        if data.get("split") not in (None, cfg.evaluation.split):
            _warn(
                warnings,
                f"{name} : split {data.get('split')} ≠ evaluation.split {cfg.evaluation.split}",
            )


def _val_models(cfg: Config, warnings: list[str]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    data = _read_versioned(cfg.paths.val_metrics, cfg.root, warnings)
    if data is None:
        return {}, None
    models = data.get("models")
    return (models if isinstance(models, dict) else {}), data


def _history(cfg: Config, warnings: list[str]) -> list[dict[str, Any]] | None:
    data = _read_json(cfg.paths.models_dir / CURVES_MODEL / HISTORY_FILE, cfg.root, warnings)
    return data if isinstance(data, list) and data else None


def _split_stats(cfg: Config) -> SplitStats | None:
    try:
        splits = {name: load_split(cfg, name) for name in SPLIT_NAMES}
    except FileNotFoundError:
        logger.info("data/processed/ not found: split statistics skipped")
        return None
    Y_test = splits["test"].Y
    return SplitStats(
        n_train=len(splits["train"].post_ids),
        n_val=len(splits["val"].post_ids),
        n_test=len(splits["test"].post_ids),
        labels_per_question_test=float(np.asarray(Y_test).sum(axis=1).mean()),
        p_at_k_ceiling=precision_at_k_upper_bound(Y_test, RANKING_K),
    )


def _check_split_stats(
    stats: SplitStats | None,
    test: dict[str, dict[str, Any]],
    val: dict[str, Any],
    warnings: list[str],
) -> None:
    if stats is None:
        return
    for name, data in test.items():
        if data.get("n_samples") != stats.n_test:
            _warn(warnings, f"{name} : n_samples {data.get('n_samples')} ≠ n_test {stats.n_test}")
    for name, entry in val.items():
        if _get(entry, "n_val") not in (None, stats.n_val):
            _warn(warnings, f"{name} : n_val {_get(entry, 'n_val')} ≠ split val {stats.n_val}")


def _check_experiments(
    experiments: dict[str, Any] | None, val: dict[str, Any], cfg: Config, warnings: list[str]
) -> None:
    """The retained configuration of issue #8 must be the one whose seeds are in val_metrics."""
    seeds_mean = _get(val, CURVES_MODEL, "seeds", "mean")
    if experiments is None or seeds_mean is None:
        return
    name = _rel(cfg.paths.distilbert_experiments, cfg.root)
    retained = [c for c in experiments.get("configs", []) if c.get("retained")]
    decimals = experiments.get("decimals")
    if len(retained) != 1 or not isinstance(decimals, int):
        _warn(warnings, f"{name} : configuration retenue introuvable ou ambiguë")
    elif round(seeds_mean, decimals) != round(retained[0]["mean"], decimals):
        _warn(
            warnings,
            f"{name} : moyenne retenue {retained[0]['mean']} ≠ moyenne des seeds "
            f"de val_metrics.json {round(seeds_mean, decimals)}",
        )


def _fallback(models: list[str], recommended: str, test: dict[str, Any]) -> str | None:
    """First serving model, in serving order, other than ``recommended`` with a Test report."""
    return next((m for m in models if m != recommended and m in test), None)


def _search_size(search: Any) -> int:
    """Number of configurations of a grid search section (product of the list lengths)."""
    if not isinstance(search, dict):
        return 1
    return math.prod(len(v) for v in search.values() if isinstance(v, list))


def _evaluated_epochs(
    history: list[dict[str, Any]] | None, val: dict[str, Any], params: dict[str, Any]
) -> int | None:
    """Checkpoints compared on Val by early stopping: rows of history, else best + patience."""
    if history is not None:
        return len(history)
    per_seed = _get(val, CURVES_MODEL, "seeds", "per_seed")
    patience, max_epochs = params.get("early_stopping_patience"), params.get("max_epochs")
    if not isinstance(per_seed, list) or patience is None or max_epochs is None:
        return None
    return sum(min(int(s["best_epoch"]) + int(patience), int(max_epochs)) for s in per_seed)


def _val_candidates(cfg: Config, experiments: dict[str, Any] | None) -> dict[str, int]:
    """Configurations compared on Val: grid size, or DistilBERT configurations of issue #8.

    DistilBERT is left out when the experiments export is missing (count unknown).
    """
    candidates: dict[str, int] = {}
    for name, params in cfg.models.items():
        if name == CURVES_MODEL:
            configs = (experiments or {}).get("configs")
            if configs:
                candidates[name] = len(configs)
        else:
            candidates[name] = _search_size(params.get("search"))
    return candidates


def _dir_size_mb(path: Path) -> float:
    """Same unit as evaluate's ``ops.model_size_mb``: bytes / 1e6."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1_000_000


def _encoder_sizes(cfg: Config, test: dict[str, Any]) -> dict[str, float]:
    sizes: dict[str, float] = {}
    for name in test:
        encoder = cfg.paths.models_dir / name / ENCODER_SUBDIR
        if encoder.is_dir():
            sizes[name] = _dir_size_mb(encoder)
    return sizes


def _retained_classifiers(cfg: Config, test: dict[str, Any], warnings: list[str]) -> dict[str, str]:
    """Classifier retained by the Val search, for the models whose local artefact has one."""
    retained: dict[str, str] = {}
    for name in test:
        data = _read_json(cfg.paths.models_dir / name / SEARCH_RESULTS_FILE, cfg.root, warnings)
        best = data.get("best") if isinstance(data, dict) else None
        if isinstance(best, dict) and isinstance(best.get("classifier"), str):
            retained[name] = best["classifier"]
    return retained


def _config_facts(cfg: Config) -> dict[str, Any]:
    latency = cfg.evaluation.latency
    return {
        "distilbert": dict(cfg.models.get(CURVES_MODEL, {})),
        "search": {
            name: {
                key: len(values)
                for key, values in params["search"].items()
                if isinstance(values, list)
            }
            for name, params in cfg.models.items()
            if isinstance(params.get("search"), dict)
        },
        "latency": {
            "n_warmup": latency.n_warmup,
            "n_runs": latency.n_runs,
            "batch_size": latency.batch_size,
        },
        "paths": {
            key: _rel(getattr(cfg.paths, key), cfg.root)
            for key in type(cfg.paths).model_fields
            if getattr(cfg.paths, key) is not None  # optional paths (e.g. v2 only) may be unset
        },
        "history": _rel(cfg.paths.models_dir / CURVES_MODEL / HISTORY_FILE, cfg.root),
    }


def load_sources(cfg: Config) -> ReportSources:
    """Read every report input; optional ones are ``None`` / ``{}`` when absent."""
    warnings: list[str] = []
    test = _test_reports(cfg, warnings)
    _check_test_consistency(cfg, test, warnings)
    val, val_meta = _val_models(cfg, warnings)
    history = _history(cfg, warnings)
    experiments = _read_versioned(cfg.paths.distilbert_experiments, cfg.root, warnings)
    _check_experiments(experiments, val, cfg, warnings)
    split_stats = _split_stats(cfg)
    _check_split_stats(split_stats, test, val, warnings)
    serving = load_serving_config(cfg)
    return ReportSources(
        test=test,
        val=val,
        val_meta=val_meta,
        similarity=_read_versioned(cfg.paths.similarity_report, cfg.root, warnings),
        history=history,
        experiments=experiments,
        error_analysis=_read_versioned(cfg.paths.error_analysis, cfg.root, warnings),
        split_stats=split_stats,
        recommended=serving.default_model,
        fallback=_fallback(serving.models, serving.default_model, test),
        batch_key=f"batch_{cfg.evaluation.latency.batch_size}",
        val_candidates=_val_candidates(cfg, experiments),
        val_epochs=_evaluated_epochs(history, val, cfg.models.get(CURVES_MODEL, {})),
        encoder_size_mb=_encoder_sizes(cfg, test),
        retained_classifier=_retained_classifiers(cfg, test, warnings),
        config_facts=_config_facts(cfg),
        warnings=tuple(warnings),
    )


# --- derived facts: every comparative sentence of the report is decided here ---------------

MICRO_F1 = ("classification", "micro_f1")
CI95 = ("robustness", "micro_f1_ci95")
LATENCY_SINGLE_P50 = ("ops", "latency_ms", "single", "p50")
MODEL_SIZE = ("ops", "model_size_mb")
TIE_BREAK_RANKING = ("precision_at_1", "recall_at_3")  # product use: suggest a few tags


@dataclass(frozen=True)
class Gap:
    model: str
    val: float
    test: float
    gap: float  # Val - Test micro-F1 (positive = worse on Test)
    relative: float | None  # gap - gap of BASELINE_MODEL
    seeds_mean_gap: float | None  # seeds mean (Val) - Test, models trained on several seeds


@dataclass(frozen=True)
class NoiseVerdict:
    model: str
    gap: float
    ratio: float | None  # gap / noise
    exceeds: bool  # gap > noise


@dataclass(frozen=True)
class NoiseAssessment:
    baseline_gap: float
    noise: float  # |gap of BASELINE_MODEL|
    verdicts: list[NoiseVerdict]  # other models, by increasing gap
    largest: str | None  # model exceeding the noise the most


@dataclass(frozen=True)
class RecommendationFacts:
    recommended: str
    fallback: str
    micro: dict[str, float]
    ci: dict[str, tuple[float, float] | None]
    ci_overlap: bool | None
    micro_leader: str | None  # None on a tie
    micro_diff: float  # |recommended - fallback|
    ranking: dict[str, dict[str, float | None]]  # metric -> model -> value
    ranking_leaders: dict[str, str | None]
    latency: dict[str, float | None]
    faster: str | None
    latency_ratio: float | None  # slower / faster
    size: dict[str, float | None]
    larger: str | None
    size_ratio: float | None  # larger / smaller


def _ci(data: dict[str, Any]) -> tuple[float, float] | None:
    value = _get(data, *CI95)
    if isinstance(value, list | tuple) and len(value) == 2:
        return float(value[0]), float(value[1])
    return None


def _val_test_gaps(sources: ReportSources) -> list[Gap]:
    """Val - Test micro-F1 of every model with both reports, by increasing gap."""
    raw: list[tuple[str, float, float, float | None]] = []
    for name, data in sources.test.items():
        val = _get(sources.val.get(name), *MICRO_F1)
        test = _get(data, *MICRO_F1)
        if val is None or test is None:
            continue
        seeds_mean = _get(sources.val.get(name), "seeds", "mean")
        raw.append((name, float(val), float(test), seeds_mean))
    base = next((val - test for name, val, test, _ in raw if name == BASELINE_MODEL), None)
    gaps = [
        Gap(
            model=name,
            val=val,
            test=test,
            gap=val - test,
            relative=None if base is None else (val - test) - base,
            seeds_mean_gap=None if seeds_mean is None else float(seeds_mean) - test,
        )
        for name, val, test, seeds_mean in raw
    ]
    return sorted(gaps, key=lambda g: g.gap)


def _noise_assessment(gaps: list[Gap]) -> NoiseAssessment | None:
    """|gap of naive| as the sampling noise; does each other gap exceed it?"""
    base = next((g for g in gaps if g.model == BASELINE_MODEL), None)
    if base is None:
        return None
    noise = abs(base.gap)
    verdicts = [
        NoiseVerdict(
            model=g.model,
            gap=g.gap,
            ratio=g.gap / noise if noise > 0 else None,
            exceeds=g.gap > noise,
        )
        for g in gaps
        if g.model != BASELINE_MODEL
    ]
    exceeding = [v for v in verdicts if v.exceeds]
    largest = max(exceeding, key=lambda v: v.gap).model if exceeding else None
    return NoiseAssessment(base.gap, noise, verdicts, largest)


def _order_follows_candidates(
    gaps: list[Gap], candidates: dict[str, int]
) -> tuple[bool, list[str], list[str]]:
    """Does the increasing-gap order match the increasing number of Val candidates?"""
    by_gap = [g.model for g in gaps if g.model in candidates]
    by_candidates = sorted(by_gap, key=lambda m: candidates[m])
    increasing = all(candidates[a] < candidates[b] for a, b in itertools.pairwise(by_gap))
    return increasing, by_gap, by_candidates


def _ci_overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Do two intervals share at least one point (touching intervals overlap)?"""
    return max(a[0], b[0]) <= min(a[1], b[1])


def _overlap_matrix(sources: ReportSources) -> dict[tuple[str, str], bool | None]:
    """CI95 overlap of every ordered pair of models; ``None`` if a CI is missing."""
    cis = {name: _ci(data) for name, data in sources.test.items()}
    matrix: dict[tuple[str, str], bool | None] = {}
    for a, ci_a in cis.items():
        for b, ci_b in cis.items():
            if a != b:
                matrix[(a, b)] = None if ci_a is None or ci_b is None else _ci_overlap(ci_a, ci_b)
    return matrix


def _best_by(sources: ReportSources, path: tuple[str, ...], higher_is_better: bool) -> str | None:
    """Model with the best value at ``path`` in its Test report (``None`` if no value)."""
    values = {
        name: v for name, data in sources.test.items() if (v := _get(data, *path)) is not None
    }
    if not values:
        return None
    pick = max if higher_is_better else min
    return pick(values, key=lambda name: values[name])


def _leader(values: dict[str, float | None], higher_is_better: bool) -> str | None:
    """Model with the strictly best value of two; ``None`` on a tie or a missing value."""
    if any(v is None for v in values.values()) or len(set(values.values())) < len(values):
        return None
    pick = max if higher_is_better else min
    return pick(values, key=lambda name: values[name])


def _ratio(values: dict[str, float | None], larger: str | None) -> float | None:
    if larger is None:
        return None
    smaller = next(v for name, v in values.items() if name != larger)
    return None if not smaller else values[larger] / smaller


def _recommendation_facts(sources: ReportSources) -> RecommendationFacts | None:
    """Test-only comparison of the recommended model with its fallback."""
    rec, fb = sources.recommended, sources.fallback
    if fb is None or rec not in sources.test or fb not in sources.test:
        return None
    pair = {rec: sources.test[rec], fb: sources.test[fb]}
    micro = {name: float(_get(d, *MICRO_F1)) for name, d in pair.items()}
    ci = {name: _ci(d) for name, d in pair.items()}
    ranking = {
        metric: {name: _get(d, "ranking", metric) for name, d in pair.items()}
        for metric in TIE_BREAK_RANKING
    }
    latency = {name: _get(d, *LATENCY_SINGLE_P50) for name, d in pair.items()}
    size = {name: _get(d, *MODEL_SIZE) for name, d in pair.items()}
    faster = _leader(latency, higher_is_better=False)
    larger = _leader(size, higher_is_better=True)
    slower = None if faster is None else next(n for n in pair if n != faster)
    return RecommendationFacts(
        recommended=rec,
        fallback=fb,
        micro=micro,
        ci=ci,
        ci_overlap=None if None in ci.values() else _ci_overlap(ci[rec], ci[fb]),
        micro_leader=_leader(dict(micro), higher_is_better=True),
        micro_diff=abs(micro[rec] - micro[fb]),
        ranking=ranking,
        ranking_leaders={m: _leader(v, higher_is_better=True) for m, v in ranking.items()},
        latency=latency,
        faster=faster,
        latency_ratio=_ratio(latency, slower),
        size=size,
        larger=larger,
        size_ratio=_ratio(size, larger),
    )


# --- markdown rendering --------------------------------------------------------------------

MARKERS = (
    "test-results",
    "val-test",
    "recommendation",
    "error-analysis",
)  # <!-- BEGIN:x --> ... <!-- END:x -->
MISSING = "—"
SCORE_DECIMALS = 3  # scores are shown with 3 decimals (same rule as the demo)
ISSUE_URL = "https://github.com/EnzoAUGIE/stacktagger/issues/{number}"
ERROR_NOTEBOOK = "notebooks/02_error_analysis.ipynb"  # writes paths.error_analysis (T16)
ADR_RECOMMENDATION = "0005"  # ADR recording the recommendation criterion (docs/adr/)

# (header, path in the Test report, higher is better, format); bold = best of the column
RESULT_COLUMNS: tuple[tuple[str, tuple[str, ...], bool, str], ...] = (
    ("macro-F1", ("classification", "macro_f1"), True, ".3f"),
    ("samples-F1", ("classification", "samples_f1"), True, ".3f"),
    ("Hamming", ("classification", "hamming_loss"), False, ".3f"),
    ("P@1", ("ranking", "precision_at_1"), True, ".3f"),
    ("P@3", ("ranking", "precision_at_3"), True, ".3f"),
    ("R@3", ("ranking", "recall_at_3"), True, ".3f"),
    ("LRAP", ("ranking", "lrap"), True, ".3f"),
)
# (label, path, higher is better, format) of the recommendation table
RECOMMENDATION_ROWS: tuple[tuple[str, tuple[str, ...], bool, str], ...] = (
    ("micro-F1", MICRO_F1, True, ".3f"),
    ("macro-F1", ("classification", "macro_f1"), True, ".3f"),
    ("P@1", ("ranking", "precision_at_1"), True, ".3f"),
    ("P@3", ("ranking", "precision_at_3"), True, ".3f"),
    ("R@3", ("ranking", "recall_at_3"), True, ".3f"),
    ("LRAP", ("ranking", "lrap"), True, ".3f"),
    ("Latence p50 1 titre (ms)", LATENCY_SINGLE_P50, False, ".3g"),
    ("Taille (Mo)", MODEL_SIZE, False, ".3g"),
)  # no training time: minilm_linear's is the head alone on cached embeddings (not comparable)
UNROUNDED_GAPS_NOTE = (
    "Écarts calculés sur les valeurs non arrondies des JSON : soustraire les valeurs affichées "
    "peut donner une unité de différence sur la dernière décimale."
)
RANKING_LABELS = {"precision_at_1": "P@1", "recall_at_3": f"R@{RANKING_K}"}


def _fmt(value: Any, spec: str = ".3f") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return MISSING
    return format(value, spec)


def _label(name: str, sources: ReportSources | None = None) -> str:
    label = f"{MODEL_IDS[name]} {name}" if name in MODEL_IDS else name
    if sources is not None and name == sources.recommended:
        label += " (recommandé)"
    elif sources is not None and name == sources.fallback:
        label += " (repli)"
    return label


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " et " + items[-1]


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _block(marker: str, lines: list[str]) -> list[str]:
    return [f"<!-- BEGIN:{marker} -->", *lines, f"<!-- END:{marker} -->"]


def _link(path: Path, report_path: Path, text: str) -> str:
    target = Path(os.path.relpath(path, report_path.parent)).as_posix()
    return f"![{text}]({target})"


def _ordered_by_micro(sources: ReportSources) -> list[str]:
    return sorted(
        sources.test,
        key=lambda n: (
            _get(sources.test[n], *MICRO_F1) is None,
            -(_get(sources.test[n], *MICRO_F1) or 0),
            n,
        ),
    )


def _header(sources: ReportSources) -> list[str]:
    paths = sources.config_facts["paths"]
    lines = [
        "# Rapport comparatif des modèles",
        "",
        "> Généré par `make report` (`python -m stacktagger.report`) à partir des seuls JSON "
        "produits par le code. Ne pas éditer à la main : chaque chiffre et chaque comparaison "
        "sont recalculés à chaque génération.",
        "",
        "Sources :",
        "",
    ]
    for name, data in sources.test.items():
        lines.append(
            f"- `{paths['metrics_dir']}/{name}.json` (Test) : généré le "
            f"{data.get('generated_at') or MISSING}, commit `{data.get('git_commit') or MISSING}`"
        )
    optional = (
        (paths["val_metrics"], sources.val_meta),
        (paths["similarity_report"], sources.similarity),
        (paths["error_analysis"], sources.error_analysis),
        (paths["distilbert_experiments"], sources.experiments),
    )
    for path, data in optional:
        status = f"généré le {data.get('generated_at') or MISSING}" if data else "absent"
        lines.append(f"- `{path}` : {status}")
    history = "présent" if sources.history else "absent"
    split = "présent" if sources.split_stats else "absent"
    lines.append(f"- `{sources.config_facts['history']}` (local, gitignoré) : {history}")
    lines.append(f"- `data/processed/` (local, gitignoré) : {split}")
    if sources.warnings:
        lines += ["", *(f"> **Attention :** {w}" for w in sources.warnings)]
    return lines


def _section_split(sources: ReportSources) -> list[str]:
    lines = ["## 1. Données du split", ""]
    stats = sources.split_stats
    if stats is None:
        return [
            *lines,
            "Statistiques du split indisponibles : `data/processed/` absent (lancez `make data`).",
        ]
    return [
        *lines,
        *_table(
            ["n_train", "n_val", "n_test", "labels par question (Test)"],
            [
                [
                    str(stats.n_train),
                    str(stats.n_val),
                    str(stats.n_test),
                    _fmt(stats.labels_per_question_test),
                ]
            ],
        ),
        "",
        "Un seul split au niveau `post_id`, partagé par tous les modèles.",
    ]


def _cell(sources: ReportSources, name: str, path: tuple[str, ...], higher: bool, spec: str) -> str:
    text = _fmt(_get(sources.test[name], *path), spec)
    return f"**{text}**" if text != MISSING and _best_by(sources, path, higher) == name else text


def _micro_cell(sources: ReportSources, name: str) -> str:
    text = _cell(sources, name, MICRO_F1, True, ".3f")
    ci = _ci(sources.test[name])
    return text if ci is None else f"{text} [{ci[0]:.3f}, {ci[1]:.3f}]"


def _results_rows(sources: ReportSources) -> list[list[str]]:
    batch = ("ops", "latency_ms", sources.batch_key, "p50")
    rows = []
    for name in _ordered_by_micro(sources):
        data = sources.test[name]
        p95 = _fmt(_get(data, "ops", "latency_ms", "single", "p95"), ".3g")
        train = _fmt(_get(data, "ops", "train_time_s"), ".1f")
        device = _get(data, "ops", "train_device")
        rows.append(
            [
                _label(name, sources),
                _micro_cell(sources, name),
                *(
                    _cell(sources, name, path, higher, spec)
                    for _, path, higher, spec in RESULT_COLUMNS
                ),
                f"{_cell(sources, name, LATENCY_SINGLE_P50, False, '.3g')} / {p95}",
                _cell(sources, name, batch, False, ".3g"),
                _cell(sources, name, MODEL_SIZE, False, ".3g"),
                train if device is None else f"{train} ({device})",
            ]
        )
    return rows


def _first(sources: ReportSources, *path: str) -> Any:
    return next((v for d in sources.test.values() if (v := _get(d, *path)) is not None), None)


def _metrics_legend(n_seeds: int) -> list[str]:
    return [
        "Lecture des colonnes :",
        "",
        "- micro-F1 : F1 calculé sur toutes les paires (question, tag) à la fois ; c'est la "
        "métrique principale.",
        "- macro-F1 : moyenne des F1 par tag ; chaque tag pèse autant, qu'il soit rare ou "
        "fréquent.",
        "- samples-F1 : moyenne des F1 calculés question par question.",
        "- Hamming : part des cases (question, tag) mal prédites ; plus bas = mieux.",
        "- P@k : part de vrais tags parmi les k premiers tags du classement "
        f"(k = 1 ou {RANKING_K}).",
        "- R@k : part des vrais tags de la question retrouvés dans les k premiers "
        f"(k = {RANKING_K}).",
        "- LRAP : qualité de tout le classement ; 1 quand les vrais tags sont tous classés "
        "devant les autres.",
        "- IC95 : intervalle de confiance à 95 % du micro-F1, par bootstrap des questions du Test.",
        f"- Entraînement : durée mesurée, non comparable d'un modèle à l'autre : total des "
        f"{n_seeds} seeds pour {CURVES_MODEL}, tête seule pour minilm_linear quand ses "
        "embeddings étaient en cache (calcul des embeddings non compté).",
    ]


def _section_results(
    sources: ReportSources, figures: dict[str, Path], report_path: Path
) -> list[str]:
    batch_size = sources.config_facts["latency"]["batch_size"]
    header = [
        "Modèle",
        "micro-F1 [IC95]",
        *(c[0] for c in RESULT_COLUMNS),
        "Latence 1 titre p50 / p95 (ms)",
        f"Latence batch {batch_size} p50 (ms)",
        "Taille (Mo)",
        "Entraînement (s, device)",
    ]
    hamming = _best_by(sources, ("classification", "hamming_loss"), higher_is_better=False)
    micro = _best_by(sources, MICRO_F1, higher_is_better=True)
    body = [
        *_table(header, _results_rows(sources)),
        "",
        f"n = {_first(sources, 'n_samples')} questions de Test ; IC95 bootstrap "
        f"({_first(sources, 'robustness', 'n_resamples')} tirages) ; latences mesurées sur "
        f"`{_first(sources, 'ops', 'latency_device')}`. En gras : meilleure valeur de chaque "
        "colonne (la plus basse pour Hamming, latences et taille). Trié par micro-F1 décroissant.",
        "",
        *_metrics_legend(len(sources.config_facts["distilbert"].get("seeds", []))),
    ]
    if hamming is not None and hamming != micro:
        body += [
            "",
            f"Le Hamming loss le plus bas est celui de {_label(hamming)}, qui n'a pas le meilleur "
            f"micro-F1 : sur {len(_first(sources, 'labels') or [])} tags, la plupart des cases "
            "valent 0, si bien qu'un modèle qui prédit peu de tags obtient un Hamming bas. "
            "Cette métrique ne départage pas les modèles.",
        ]
    lines = ["## 2. Résultats sur le Test", "", *_block("test-results", body)]
    if "f1_bars" in figures:
        lines += ["", _link(figures["f1_bars"], report_path, "micro-F1 et macro-F1 Test, IC95")]
    return lines


def _noise_lines(noise: NoiseAssessment, n_models: int) -> list[str]:
    direction = (
        "meilleur sur le Test que sur le Val"
        if noise.baseline_gap < 0
        else ("moins bon sur le Test que sur le Val" if noise.baseline_gap > 0 else "identique")
    )
    lines = [
        f"{_label(BASELINE_MODEL)} ne fait aucune recherche d'hyperparamètres (seuls ses seuils "
        f"par tag sont réglés sur Val, comme pour les {n_models} modèles) : son écart de "
        f"{noise.baseline_gap:+.3f} ({direction}) donne l'ordre de grandeur du bruit "
        f"d'échantillonnage entre Val et Test, soit |écart M0| = {noise.noise:.3f}.",
        "",
    ]
    for v in noise.verdicts:
        ratio = "" if v.ratio is None else f", soit {v.ratio:.1f} × |écart M0|"
        verdict = (
            "dépasse cette variation" if v.exceeds else "reste du même ordre que cette variation"
        )
        lines.append(f"- {_label(v.model)} : écart {v.gap:+.3f}{ratio} : {verdict}.")
    within = [_label(v.model) for v in noise.verdicts if not v.exceeds]
    exceeding = [_label(v.model) for v in noise.verdicts if v.exceeds and v.model != noise.largest]
    parts = []
    if within:
        verb = "restent" if len(within) > 1 else "reste"
        parts.append(f"la baisse de {_join(within)} {verb} du même ordre que cette variation")
    if noise.largest is not None:
        who = _join(exceeding) + " et surtout " if exceeding else ""
        plural = bool(exceeding)
        subject = ("celles" if plural else "celle") if within else "la baisse"
        verb = "la dépassent" if plural else "la dépasse"
        parts.append(f"{subject} de {who}{_label(noise.largest)} {verb}")
    if parts:
        sentence = ", alors que ".join(parts)
        lines += ["", sentence[0].upper() + sentence[1:] + "."]
    lines += [
        "",
        "Règle appliquée : un écart « dépasse » le bruit quand il est strictement supérieur à "
        "|écart M0|. Un seul tirage Val/Test : c'est un ordre de grandeur, pas un test.",
    ]
    return lines


def _configurations(count: int) -> str:
    return f"{count} configuration{'s' if count > 1 else ''}"


def _candidates_detail(sources: ReportSources, name: str) -> str:
    count = sources.val_candidates[name]
    search = sources.config_facts["search"].get(name)
    if search:
        detail = " × ".join(f"{n} {key}" for key, n in search.items())
        return f"{_label(name)} : {_configurations(count)} ({detail})"
    if name == CURVES_MODEL:
        n_seeds = (sources.experiments or {}).get("n_seeds") or len(
            sources.config_facts["distilbert"].get("seeds", [])
        )
        url = ISSUE_URL.format(number=EXPERIMENTS_ISSUE)
        epochs = (
            ""
            if sources.val_epochs is None
            else f", soit {sources.val_epochs} epochs évaluées pour la configuration retenue"
        )
        return (
            f"{_label(name)} : {_configurations(count)} × {n_seeds} seeds "
            f"([issue #{EXPERIMENTS_ISSUE}]({url})), epoch retenue par l'arrêt anticipé sur "
            f"Val{epochs}, puis choix de la meilleure seed"
        )
    return f"{_label(name)} : {_configurations(count)} (aucune recherche)"


def _candidates_lines(sources: ReportSources, gaps: list[Gap]) -> list[str]:
    follows, by_gap, by_candidates = _order_follows_candidates(gaps, sources.val_candidates)
    if len(by_gap) < 2:
        return []
    details = [_candidates_detail(sources, name) for name in by_candidates]
    gap_order = " < ".join(_label(n) for n in by_gap)
    lines = [
        "",
        "Choix faits sur Val, en plus des seuils par tag (nombre de configurations "
        "comparées) : " + " ; ".join(details) + ".",
    ]
    if follows:
        return [
            *lines,
            "",
            f"L'ordre des écarts ({gap_order}) suit le nombre de choix faits sur Val : c'est "
            "cohérent avec une malédiction du gagnant (plus on choisit sur Val, plus le score "
            "Val du modèle retenu est optimiste).",
        ]
    cand_order = " < ".join(_label(n) for n in by_candidates)
    warning = (
        f"**Attention :** l'ordre des écarts ({gap_order}) ne suit pas l'ordre du nombre de "
        f"configurations comparées sur Val ({cand_order}). Le nombre de choix faits sur Val "
        "n'explique donc pas seul l'ordre des écarts."
    )
    if CURVES_MODEL in by_gap:
        without = {m: n for m, n in sources.val_candidates.items() if m != CURVES_MODEL}
        holds_without = not _order_follows_candidates(gaps, without)[0]
        understated = (
            "le décompte en configurations sous-estime les choix faits sur Val (il choisit "
            "aussi l'epoch et la seed)"
        )
        warning += (
            f" Ce constat tient même en écartant {_label(CURVES_MODEL)}, dont {understated}."
            if holds_without
            else f" Ce constat est fragile : il ne tient que par {_label(CURVES_MODEL)}, dont "
            f"{understated}."
        )
    return [*lines, "", warning]


def _section_val_test(sources: ReportSources) -> list[str]:
    title = ["## 3. Val vs Test : malédiction du gagnant", ""]
    gaps = _val_test_gaps(sources)
    if not gaps:
        body = [
            "Métriques Val indisponibles : `reports/val_metrics.json` absent ou illisible "
            "(lancez `make val-summary`)."
        ]
        return [*title, *_block("val-test", body)]
    base = next((g.gap for g in gaps if g.model == BASELINE_MODEL), None)
    rows = []
    for g in gaps:
        rows.append(
            [
                _label(g.model),
                _fmt(g.val),
                _fmt(g.test),
                f"{g.gap:+.3f}",
                MISSING if g.relative is None else f"{g.relative:+.3f}",
            ]
        )
        seeds = _get(sources.val.get(g.model), "seeds")
        if g.seeds_mean_gap is not None:
            n = len(seeds.get("per_seed") or [])
            relative = MISSING if base is None else f"{g.seeds_mean_gap - base:+.3f}"
            rows.append(
                [
                    f"{_label(g.model)} (moyenne des {n} seeds ± std)",
                    f"{seeds['mean']:.3f} ± {_fmt(seeds.get('std'))}",
                    _fmt(g.test),
                    f"{g.seeds_mean_gap:+.3f}",
                    relative,
                ]
            )
    body = [
        *_table(
            ["Modèle", "micro-F1 Val", "micro-F1 Test", "écart (Val − Test)", "écart relatif à M0"],
            rows,
        ),
        "",
        "Écart positif : le modèle est moins bon sur le Test que sur le Val. Écart relatif à "
        "M0 = écart du modèle − écart de naive. La Val a servi au réglage (seuils, "
        "hyperparamètres, arrêt anticipé) : elle n'est pas un argument de comparaison. "
        + UNROUNDED_GAPS_NOTE,
        "",
    ]
    noise = _noise_assessment(gaps)
    if noise is not None:
        body += _noise_lines(noise, len(sources.test))
    body += _candidates_lines(sources, gaps)
    return [*title, *_block("val-test", body)]


def _section_significance(sources: ReportSources) -> list[str]:
    names = _ordered_by_micro(sources)
    matrix = _overlap_matrix(sources)
    words = {True: "oui", False: "non", None: MISSING}
    rows = [
        [_label(a)] + [MISSING if a == b else words[matrix[(a, b)]] for b in names] for a in names
    ]
    lines = [
        "## 4. Significativité",
        "",
        "Recouvrement des IC95 bootstrap du micro-F1 Test (oui = les intervalles se recouvrent) :",
        "",
        *_table(["", *(_label(n) for n in names)], rows),
        "",
    ]
    facts = _recommendation_facts(sources)
    if facts is not None and facts.ci_overlap is not None:
        verdict = "se recouvrent" if facts.ci_overlap else "ne se recouvrent pas"
        lines += [
            f"Les IC95 de {_label(facts.recommended)} et de {_label(facts.fallback)} {verdict}.",
            "",
        ]
    lines.append(
        "Un recouvrement d'IC95 n'est pas un test statistique (piste d'amélioration : "
        "bootstrap apparié, qui rééchantillonne les mêmes questions pour les deux modèles)."
    )
    return lines


def _section_per_tag(
    sources: ReportSources, figures: dict[str, Path], report_path: Path
) -> list[str]:
    lines = ["## 5. F1 par tag", ""]
    if "per_tag" in figures:
        lines += [_link(figures["per_tag"], report_path, "F1 Test par tag et par modèle"), ""]
    rows = []
    for name in _ordered_by_micro(sources):
        per_tag = _get(sources.test[name], "classification", "per_tag_f1") or {}
        if not per_tag:
            continue
        best = max(per_tag, key=lambda t: per_tag[t])
        worst = min(per_tag, key=lambda t: per_tag[t])
        rows.append(
            [_label(name), f"`{best}` ({per_tag[best]:.3f})", f"`{worst}` ({per_tag[worst]:.3f})"]
        )
    return [*lines, *_table(["Modèle", "Meilleur tag (F1)", "Pire tag (F1)"], rows)]


def _section_latency(
    sources: ReportSources, figures: dict[str, Path], report_path: Path
) -> list[str]:
    lines = ["## 6. Qualité vs latence", ""]
    if "quality_latency" in figures:
        lines += [
            _link(
                figures["quality_latency"],
                report_path,
                "micro-F1 Test en fonction de la latence p50 (échelle log)",
            ),
            "",
        ]
    rec = sources.recommended
    rec_latency = _get(sources.test.get(rec), *LATENCY_SINGLE_P50)
    if not rec_latency:
        return [*lines, f"Latence de {_label(rec)} indisponible."]
    lines.append(
        f"Latence p50 sur 1 titre de {_label(rec)} ({rec_latency:.3g} ms) comparée aux "
        "autres modèles :"
    )
    lines.append("")
    for name in _ordered_by_micro(sources):
        other = _get(sources.test[name], *LATENCY_SINGLE_P50)
        if name == rec or not other:
            continue
        if other > rec_latency:
            lines.append(
                f"- {_label(rec)} est {other / rec_latency:.1f} fois plus rapide que "
                f"{_label(name)} ({other:.3g} ms)."
            )
        else:
            lines.append(
                f"- {_label(rec)} est {rec_latency / other:.1f} fois plus lent que "
                f"{_label(name)} ({other:.3g} ms)."
            )
    return lines


def _section_ceiling(sources: ReportSources) -> list[str]:
    lines = ["## 7. Plafond de P@3", ""]
    stats = sources.split_stats
    if stats is None:
        return [*lines, "Plafond indisponible : `data/processed/` absent (lancez `make data`)."]
    rows = []
    for name in _ordered_by_micro(sources):
        p3 = _get(sources.test[name], "ranking", "precision_at_3")
        share = (
            MISSING
            if p3 is None or not stats.p_at_k_ceiling
            else f"{p3 / stats.p_at_k_ceiling:.3f}"
        )
        rows.append([_label(name), _fmt(p3), share])
    return [
        *lines,
        f"Une question du Test porte en moyenne {stats.labels_per_question_test:.3f} labels. "
        f"P@{RANKING_K} divise toujours par {RANKING_K} : même un classement parfait ne dépasse "
        f"pas mean(min(|vrais|, {RANKING_K})) / {RANKING_K} = **{stats.p_at_k_ceiling:.3f}** "
        "sur ce Test.",
        "",
        *_table(["Modèle", f"P@{RANKING_K}", f"P@{RANKING_K} / plafond"], rows),
    ]


def _verified(ok: bool, text: str) -> str:
    return text if ok else f"**Non vérifié :** {text}"


def _fmt_ci(ci: tuple[float, float] | None) -> str:
    return MISSING if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _quality_argument(f: RecommendationFacts) -> str:
    rec, fb = f.recommended, f.fallback
    ci = (
        f"{_fmt_ci(f.ci[rec])} pour {rec}, {_fmt_ci(f.ci[fb])} pour {fb}"
        if f.ci_overlap is not None
        else "IC95 indisponibles"
    )
    if f.micro_leader is None:
        lead = f"micro-F1 identiques ({f.micro[rec]:.3f})"
    else:
        other = fb if f.micro_leader == rec else rec
        lead = (
            f"{f.micro_leader} est légèrement devant ({f.micro[f.micro_leader]:.3f} contre "
            f"{f.micro[other]:.3f}, écart {f.micro_diff:.3f})"
        )
    if f.ci_overlap:
        return (
            f"(a) Qualité : micro-F1 Test statistiquement à égalité, les IC95 se recouvrent "
            f"({ci}) ; sur le micro-F1, {lead}."
        )
    return _verified(
        False,
        f"(a) Qualité : les IC95 du micro-F1 Test ne se recouvrent pas "
        f"({ci}) ; {lead}. L'égalité statistique ne tient pas.",
    )


def _ranking_argument(f: RecommendationFacts) -> str:
    rec, fb = f.recommended, f.fallback
    values = " ; ".join(
        f"{RANKING_LABELS.get(m, m)} {_fmt(v[rec])} contre {_fmt(v[fb])}"
        for m, v in f.ranking.items()
    )
    ok = all(leader == rec for leader in f.ranking_leaders.values())
    text = (
        f"(b) Départage par les métriques de classement, qui correspondent à l'usage produit "
        f"(suggérer {RANKING_K} tags) : {values} ({rec} contre {fb})."
    )
    if ok:
        return f"{text} Avantage {rec}."
    behind = [RANKING_LABELS.get(m, m) for m, leader in f.ranking_leaders.items() if leader != rec]
    return _verified(False, f"{text} {rec} n'est pas devant en {_join(behind)}.")


def _latency_argument(f: RecommendationFacts, sources: ReportSources) -> str:
    rec, fb = f.recommended, f.fallback
    values = (
        f"p50 sur 1 titre : {_fmt(f.latency[rec], '.3g')} ms pour {rec}, "
        f"{_fmt(f.latency[fb], '.3g')} ms pour {fb}"
    )
    if f.faster == rec and f.latency_ratio is not None:
        text = f"(c) Latence : {rec} est ×{f.latency_ratio:.1f} plus rapide ({values})."
        if sources.retained_classifier.get(fb) == CALIBRATED_CLASSIFIER:
            n_tags = len(sources.test[fb].get("labels") or [])
            text += (
                f" Cause structurelle : la tête de {fb} (classifieur retenu "
                f"`{CALIBRATED_CLASSIFIER}`, `models/{fb}/{SEARCH_RESULTS_FILE}`) contient, "
                f"pour chacun des {n_tags} tags, un `CalibratedClassifierCV` (un classifieur "
                "calibré par pli de validation croisée), tous évalués séquentiellement à chaque "
                "appel ; `n_jobs` n'agit que sur l'ajustement (`fit`), pas sur la prédiction."
            )
        return (
            f"{text} Le départage repose d'abord sur le classement (b), la latence ne vient "
            "qu'ensuite."
        )
    return _verified(False, f"(c) Latence : {rec} n'est pas plus rapide ({values}).")


def _size_argument(f: RecommendationFacts, encoder_mb: float | None) -> str:
    rec, fb = f.recommended, f.fallback
    values = f"{_fmt(f.size[rec], '.3g')} Mo contre {_fmt(f.size[fb], '.3g')} Mo"
    if f.larger == rec and f.size_ratio is not None:
        cause = (
            f", dont {encoder_mb:.3g} Mo pour l'encodeur pré-entraîné embarqué "
            f"(`models/{rec}/{ENCODER_SUBDIR}/`)"
            if encoder_mb is not None
            else " (taille du dossier `models/<modèle>/`, encodeur embarqué compris)"
        )
        return (
            f"(d) Compromis assumé : {rec} est ×{f.size_ratio:.1f} plus volumineux "
            f"({values}{cause})."
        )
    return f"(d) Taille : pas de compromis, {rec} n'est pas plus volumineux ({values})."


def _section_recommendation(sources: ReportSources) -> list[str]:
    title = ["## 8. Recommandation", ""]
    f = _recommendation_facts(sources)
    if f is None:
        missing = sources.recommended if sources.recommended not in sources.test else "repli"
        body = [
            f"Recommandation indisponible : `{sources.recommended}` (`configs/serving.yaml`) "
            f"ou son modèle de repli n'a pas de rapport de Test ({missing})."
        ]
        return [*title, *_block("recommendation", body)]
    rec, fb = f.recommended, f.fallback
    rows = []
    for label, path, higher, spec in RECOMMENDATION_ROWS:
        a, b = _get(sources.test[rec], *path), _get(sources.test[fb], *path)
        diff = MISSING if a is None or b is None else format(a - b, "+" + spec)
        leader = _leader({rec: a, fb: b}, higher)
        rows.append([label, _fmt(a, spec), _fmt(b, spec), diff, leader or "égalité"])
    checks = [
        f.ci_overlap is True,
        all(leader == rec for leader in f.ranking_leaders.values()),
        f.faster == rec,
    ]
    conclusion = (
        f"Conclusion : à qualité Test statistiquement équivalente, {rec} est préféré pour son "
        f"classement et sa latence, au prix de sa taille ; {fb} reste le repli."
        if all(checks)
        else "Conclusion : l'argumentaire n'est pas entièrement vérifié par les données (points "
        "marqués « Non vérifié ») ; la recommandation de `configs/serving.yaml` est à réexaminer."
    )
    body = [
        f"**Production : `{rec}` ; repli : `{fb}`** (noms lus dans `configs/serving.yaml`). Le "
        f"critère de recommandation est consigné dans l'ADR {ADR_RECOMMENDATION} (`docs/adr/`). "
        "Les métriques Val ont servi au réglage et ne sont pas un argument : tout ce qui suit "
        "porte sur le Test.",
        "",
        *_table(["Métrique (Test)", rec, fb, f"écart ({rec} − {fb})", "avantage"], rows),
        "",
        UNROUNDED_GAPS_NOTE,
        "",
        "Argumentaire :",
        "",
        f"- {_quality_argument(f)}",
        f"- {_ranking_argument(f)}",
        f"- {_latency_argument(f, sources)}",
        f"- {_size_argument(f, sources.encoder_size_mb.get(rec))}",
        "",
        conclusion,
    ]
    return [*title, *_block("recommendation", body)]


def _experiments_lines(sources: ReportSources) -> list[str]:
    url = ISSUE_URL.format(number=EXPERIMENTS_ISSUE)
    exp = sources.experiments
    if exp is None:
        return [
            f"Historique des configurations essayées : voir l'[issue #{EXPERIMENTS_ISSUE}]"
            f"({url}) (`reports/distilbert_experiments.json` absent, lancez "
            "`make experiments-summary`)."
        ]
    configs = exp.get("configs") or []
    source = exp.get("source") or {}
    spec = f".{exp.get('decimals', SCORE_DECIMALS)}f"  # precision of the source table
    rows = [
        [
            f"**{c['config']}** (retenue)" if c.get("retained") else c["config"],
            f"{c['mean']:{spec}} ± {_fmt(c.get('std'), spec)}",
            _fmt(c.get("best_seed_val_micro_f1"), spec),
            _fmt(c.get("duration_s"), ".0f"),
        ]
        for c in configs
    ]
    n = exp.get("n_seeds")
    lines = [
        f"Configurations essayées (micro-F1 Val sur {n} seeds), tirées de l'[issue "
        f"#{source.get('issue', EXPERIMENTS_ISSUE)}]({source.get('comment_url') or url}) par "
        "`make experiments-summary` :",
        "",
        *_table(["Configuration", "Moyenne ± std", "Meilleure seed", "Durée (s)"], rows),
        "",
        f"- Critère, cité depuis l'issue : « {exp.get('criterion_text', '')} » (moyenne des "
        f"{n} seeds, pas la meilleure seed).",
    ]
    retained = [c for c in configs if c.get("retained")]
    if configs and retained:
        best_mean = max(configs, key=lambda c: c["mean"])
        best_seed = max(configs, key=lambda c: c.get("best_seed_val_micro_f1") or 0)
        if best_mean is retained[0]:
            lines.append(
                f"- La configuration retenue a la meilleure moyenne ({best_mean['mean']:{spec}})."
            )
        else:
            lines.append(
                f"- **Attention :** la configuration retenue n'a pas la meilleure moyenne "
                f"({best_mean['config']} : {best_mean['mean']:{spec}})."
            )
        if best_seed is not retained[0]:
            lines.append(
                f"- La meilleure seed isolée ({best_seed['best_seed_val_micro_f1']:{spec}}, "
                f"{best_seed['config']}) appartient à une configuration non retenue : "
                "ce n'est pas le critère."
            )
    return lines


def _section_distilbert(
    sources: ReportSources, figures: dict[str, Path], report_path: Path
) -> list[str]:
    params = sources.config_facts["distilbert"]
    lines = ["## 9. DistilBERT : entraînement", ""]
    keys = (
        "pretrained",
        "max_length",
        "learning_rate",
        "batch_size",
        "max_epochs",
        "early_stopping_patience",
        "use_pos_weight",
        "seeds",
    )
    lines += [
        "Configuration retenue (`configs/config.yaml`, `models.distilbert`) : "
        + ", ".join(f"`{k}` = {params[k]}" for k in keys if k in params)
        + ".",
        "",
    ]
    seeds = _get(sources.val.get(CURVES_MODEL), "seeds")
    if isinstance(seeds, dict) and seeds.get("per_seed"):
        per_seed = seeds["per_seed"]
        rows = [[str(s["seed"]), str(s["best_epoch"]), _fmt(s["val_micro_f1"])] for s in per_seed]
        best = max(per_seed, key=lambda s: s["val_micro_f1"])
        lines += [
            *_table(["Seed", "Meilleure epoch", "micro-F1 Val"], rows),
            "",
            f"Moyenne ± écart-type (d'échantillon) : {seeds['mean']:.3f} ± "
            f"{_fmt(seeds.get('std'))}. "
            f"Le modèle servi est la meilleure seed (seed {best['seed']}, "
            f"{best['val_micro_f1']:.3f} sur Val).",
            "",
        ]
    else:
        lines += [
            "Seeds indisponibles : `reports/val_metrics.json` absent (lancez `make val-summary`).",
            "",
        ]
    if sources.history and "curves" in figures:
        lines += [
            _link(
                figures["curves"],
                report_path,
                "perte d'entraînement et micro-F1 Val par epoch, une courbe par seed",
            ),
            "",
        ]
    else:
        lines += [
            f"Courbes indisponibles : {sources.config_facts['history']} absent "
            "(local, produit par `make train-bert`).",
            "",
        ]
    return [*lines, *_experiments_lines(sources)]


def _section_similarity(sources: ReportSources) -> list[str]:
    lines = ["## 10. Recherche de questions similaires", ""]
    s = sources.similarity
    if s is None:
        return [
            *lines,
            "Rapport de similarité indisponible : `reports/similarity.json` absent "
            "(lancez `make index`).",
        ]
    latency = s.get("query_latency_ms") or {}
    return [
        *lines,
        f"Index de {s.get('n_indexed')} titres encodés par `{s.get('encoder')}`. Sur les "
        f"{s.get('n_queries')} questions du {s.get('split')}, tag-overlap@{s.get('k')} = "
        f"**{_fmt(s.get('tag_overlap_at_k'))}** (part des {s.get('k')} voisins qui partagent au "
        f"moins un tag avec la question) ; latence par requête p50 "
        f"{_fmt(latency.get('p50'), '.3g')} ms, p95 {_fmt(latency.get('p95'), '.3g')} ms.",
    ]


def _from_report(target: str, sources: ReportSources) -> str:
    """Link target of a root-relative ``target`` as seen from ``comparison.md``."""
    report_dir = posixpath.dirname(sources.config_facts["paths"]["comparison_report"])
    return posixpath.relpath(target, report_dir or ".")


def _section_error_analysis(sources: ReportSources) -> list[str]:
    lines = ["## 11. Analyse d'erreurs", ""]
    notebook = f"[`{ERROR_NOTEBOOK}`]({_from_report(ERROR_NOTEBOOK, sources)})"
    data = sources.error_analysis
    if data is None:
        return [
            *lines,
            f"Analyse d'erreurs indisponible : `{sources.config_facts['paths']['error_analysis']}` "
            f"absent (lancez `make error-analysis`, notebook {notebook}).",
        ]
    match = data.get("metrics_match") or {}
    checked = [name for name, ok in match.items() if ok]
    body = [f"- {insight['text']}" for insight in data.get("insights") or []]
    if match:
        body += [
            "",
            f"Contrôle : micro-F1 recalculés depuis les modèles sauvegardés identiques aux "
            f"rapports de Test pour {len(checked)} modèles sur {len(match)} "
            f"({data.get('n_questions')} questions, lecture seule, aucun réglage).",
        ]
    figures = [
        f"![{posixpath.basename(f)}]({_from_report(f, sources)})" for f in data.get("figures") or []
    ]
    tail = [
        "",
        f"Enseignements rédigés par le code du notebook {notebook} (`make error-analysis`).",
    ]
    if figures:
        tail += ["", *figures]
    return [*lines, *_block("error-analysis", body), *tail]


def _section_measures(sources: ReportSources) -> list[str]:
    latency = sources.config_facts["latency"]
    devices = sorted({str(_get(d, "ops", "latency_device")) for d in sources.test.values()})
    n_resamples = _first(sources, "robustness", "n_resamples")
    confidence = _first(sources, "robustness", "confidence")
    n_seeds = len(sources.config_facts["distilbert"].get("seeds", []))
    train_devices = ", ".join(
        f"{name} `{_get(d, 'ops', 'train_device')}`" for name, d in sources.test.items()
    )
    return [
        "## 12. Précisions de mesure",
        "",
        f"- Latence : {latency['n_warmup']} appels de chauffe puis {latency['n_runs']} appels "
        f"mesurés, sur 1 titre et sur un batch de {latency['batch_size']} titres, device "
        f"`{', '.join(devices)}`.",
        f"- IC95 : bootstrap percentile du micro-F1 ({n_resamples} tirages des questions du "
        f"Test, confiance {confidence}).",
        "- Taille : somme des fichiers de `models/<modèle>/` en octets / 1e6 (pour un modèle à "
        "encodeur pré-entraîné, l'encodeur embarqué est compris).",
        f"- Temps d'entraînement : {CURVES_MODEL} = total des {n_seeds} seeds ; "
        "minilm_linear = la tête seule quand le cache d'embeddings existait (sinon "
        f"l'encodage est inclus). Devices bruts d'entraînement : {train_devices}.",
        "- Test : aucun réglage n'a suivi l'évaluation par `make evaluate` ; une nouvelle passe "
        "ne peut changer que les mesures d'exploitation (taille, latences, durée "
        "d'entraînement), pas les métriques de qualité.",
    ]


def render_markdown(sources: ReportSources, figures: dict[str, Path], report_path: Path) -> str:
    """Full ``comparison.md``; figure links are relative to ``report_path``."""
    sections = [
        _header(sources),
        _section_split(sources),
        _section_results(sources, figures, report_path),
        _section_val_test(sources),
        _section_significance(sources),
        _section_per_tag(sources, figures, report_path),
        _section_latency(sources, figures, report_path),
        _section_ceiling(sources),
        _section_recommendation(sources),
        _section_distilbert(sources, figures, report_path),
        _section_similarity(sources),
        _section_error_analysis(sources),
        _section_measures(sources),
    ]
    return "\n\n".join("\n".join(lines) for lines in sections) + "\n"


# --- figures -------------------------------------------------------------------------------

FIGURES = {  # file names under paths.figures_dir
    "f1_bars": "comparison_f1_bars.png",
    "per_tag": "comparison_per_tag_f1.png",
    "quality_latency": "comparison_quality_latency.png",
    "curves": "distilbert_training_curves.png",
}
FIGURE_DPI = 120


def _save(fig: Any, path: Path) -> Path:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _figure_f1_bars(sources: ReportSources, path: Path) -> Path:
    import matplotlib.pyplot as plt

    names = _ordered_by_micro(sources)
    micro = [_get(sources.test[n], *MICRO_F1) or 0 for n in names]
    macro = [_get(sources.test[n], "classification", "macro_f1") or 0 for n in names]
    cis = [_ci(sources.test[n]) for n in names]
    yerr = np.array(
        [[m - ci[0], ci[1] - m] if ci else [0, 0] for m, ci in zip(micro, cis, strict=True)]
    ).T
    x = np.arange(len(names))
    width = 1 / 3
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, micro, width, yerr=yerr, capsize=4, label="micro-F1 (IC95)")
    ax.bar(x + width / 2, macro, width, label="macro-F1")
    ax.set_xticks(x, [_label(n) for n in names])
    ax.set_ylabel("F1 (Test)")
    ax.set_ylim(0, 1)
    ax.set_title("micro-F1 et macro-F1 sur le Test")
    ax.legend()
    return _save(fig, path)


def _figure_per_tag(sources: ReportSources, path: Path) -> Path:
    import matplotlib.pyplot as plt

    names = _ordered_by_micro(sources)
    tags = list(_first(sources, "labels") or [])
    matrix = np.array(
        [
            [
                _get(sources.test[n], "classification", "per_tag_f1", t)
                if _get(sources.test[n], "classification", "per_tag_f1", t) is not None
                else np.nan
                for n in names
            ]
            for t in tags
        ],
        dtype=float,
    ).reshape(len(tags), len(names))
    fig, ax = plt.subplots(figsize=(2 * len(names) + 3, len(tags) // 3 + 3))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), [_label(n) for n in names])
    ax.set_yticks(range(len(tags)), tags)
    for i, j in itertools.product(range(len(tags)), range(len(names))):
        if not np.isnan(matrix[i, j]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, label="F1 (Test)")
    ax.set_title("F1 par tag sur le Test (tags par fréquence décroissante)")
    return _save(fig, path)


def _figure_quality_latency(sources: ReportSources, path: Path) -> Path:
    import matplotlib.pyplot as plt

    names = _ordered_by_micro(sources)
    latency = {n: _get(sources.test[n], *LATENCY_SINGLE_P50) for n in names}
    positive = [v for v in latency.values() if v]
    floor = min(positive) / 2 if positive else 1  # log scale: zero latencies drawn at a floor
    fig, ax = plt.subplots(figsize=(7, 5))
    for rank, name in enumerate(names):
        micro = _get(sources.test[name], *MICRO_F1)
        if micro is None:
            continue
        x = latency[name] or floor
        ci = _ci(sources.test[name])
        yerr = [[micro - ci[0]], [ci[1] - micro]] if ci else None
        marker = "*" if name == sources.recommended else ("s" if name == sources.fallback else "o")
        ax.errorbar(x, micro, yerr=yerr, fmt=marker, markersize=10, capsize=4)
        offset = (8, 6) if rank % 2 == 0 else (8, -14)  # alternate: close points stay legible
        ax.annotate(_label(name, sources), (x, micro), textcoords="offset points", xytext=offset)
    ax.set_xscale("log")
    ax.set_xlim(floor / 2, max(positive or [floor]) * 20)  # room for the labels on the right
    ax.set_xlabel("Latence p50 sur 1 titre (ms, échelle log)")
    ax.set_ylabel("micro-F1 Test (IC95)")
    ax.set_title("Qualité vs latence (étoile : recommandé, carré : repli)")
    return _save(fig, path)


def _figure_curves(sources: ReportSources, path: Path) -> Path:
    import matplotlib.pyplot as plt

    history = sources.history or []
    per_seed = _get(sources.val.get(CURVES_MODEL), "seeds", "per_seed") or []
    best_epochs = {s["seed"]: s["best_epoch"] for s in per_seed}
    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(11, 4))
    for seed in sorted({row["seed"] for row in history}):
        rows = sorted((r for r in history if r["seed"] == seed), key=lambda r: r["epoch"])
        epochs = [r["epoch"] for r in rows]
        f1 = [r["val_micro_f1"] for r in rows]
        ax_loss.plot(epochs, [r["train_loss"] for r in rows], marker="o", label=f"seed {seed}")
        (line,) = ax_f1.plot(epochs, f1, marker="o", label=f"seed {seed}")
        best = best_epochs.get(seed, epochs[int(np.argmax(f1))])
        best_f1 = next((r["val_micro_f1"] for r in rows if r["epoch"] == best), None)
        if best_f1 is not None:
            ax_f1.scatter([best], [best_f1], s=150, marker="*", color=line.get_color(), zorder=3)
    ax_loss.set(xlabel="epoch", ylabel="perte d'entraînement", title="Perte (Train)")
    ax_f1.set(xlabel="epoch", ylabel="micro-F1 (Val)", title="micro-F1 Val (étoile : meilleure)")
    ax_loss.legend()
    ax_f1.legend()
    return _save(fig, path)


def make_figures(sources: ReportSources, figures_dir: Path) -> dict[str, Path]:
    """Write the report figures under ``figures_dir``; ``{key: path}`` of those written."""
    import matplotlib

    matplotlib.use("Agg")
    if not sources.test:
        return {}
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "f1_bars": _figure_f1_bars(sources, figures_dir / FIGURES["f1_bars"]),
        "per_tag": _figure_per_tag(sources, figures_dir / FIGURES["per_tag"]),
        "quality_latency": _figure_quality_latency(
            sources, figures_dir / FIGURES["quality_latency"]
        ),
    }
    if sources.history:
        figures["curves"] = _figure_curves(sources, figures_dir / FIGURES["curves"])
    return figures


def write_report(cfg: Config) -> Path | None:
    """Load the sources, write the figures then ``paths.comparison_report``; ``None`` if no
    Test report exists (nothing written)."""
    sources = load_sources(cfg)
    if not sources.test:
        logger.warning(
            "no Test report under %s: %s left untouched (run make evaluate)",
            cfg.paths.metrics_dir,
            cfg.paths.comparison_report,
        )
        return None
    figures = make_figures(sources, cfg.paths.figures_dir)
    path = cfg.paths.comparison_report
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(sources, figures, path), encoding="utf-8")
    logger.info("comparative report written to %s (%d figures)", path, len(figures))
    return path


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (``make report``)."""
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    setup_logging()
    write_report(load_config())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
