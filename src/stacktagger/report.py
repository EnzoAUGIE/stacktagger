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

import itertools
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stacktagger.api.dependencies import load_serving_config
from stacktagger.config import Config
from stacktagger.data.load import SPLIT_NAMES, load_split
from stacktagger.metrics import precision_at_k_upper_bound

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
HISTORY_FILE = "history.json"  # == models.distilbert.HISTORY_FILE (not imported: it pulls torch)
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
    encoder_size_mb: dict[str, float]  # size of models/<m>/encoder/ when present locally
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


def _warn(warnings: list[str], message: str) -> None:
    logger.warning(message)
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


def _val_candidates(
    cfg: Config, history: list[dict[str, Any]] | None, val: dict[str, Any]
) -> dict[str, int]:
    candidates: dict[str, int] = {}
    for name, params in cfg.models.items():
        if name == CURVES_MODEL:
            epochs = _evaluated_epochs(history, val, params)
            if epochs is not None:
                candidates[name] = epochs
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


def _config_facts(cfg: Config) -> dict[str, Any]:
    latency = cfg.evaluation.latency
    return {
        "distilbert": dict(cfg.models.get(CURVES_MODEL, {})),
        "latency": {
            "n_warmup": latency.n_warmup,
            "n_runs": latency.n_runs,
            "batch_size": latency.batch_size,
        },
        "paths": {
            key: _rel(getattr(cfg.paths, key), cfg.root) for key in type(cfg.paths).model_fields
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
        val_candidates=_val_candidates(cfg, history, val),
        encoder_size_mb=_encoder_sizes(cfg, test),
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
