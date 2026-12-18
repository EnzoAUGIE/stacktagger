"""Hand-written v1 / v2 report JSON for ``report_v2`` tests (sentinel, non-round values).

``write_reports_v2(cfg)`` writes, under the v2 config of a ``tmp_project``: the 12 v2 metrics
files, the 4 v1 Test files (``reports/metrics``), ``val_metrics``, ``split_v2``, a minimal
``drift_recent`` and ``serving.yaml``. Nothing is computed: every number is a literal below.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from stacktagger.config import Config, load_config

REAL_CONFIGS = Path(__file__).resolve().parents[3] / "configs"
LABELS = ["python", "java", "c#", "ruby"]
MODELS = ("naive", "tfidf_linear", "distilbert", "minilm_linear")
PRODUCTION = "minilm_linear"
NEGATIVES_SHA = "ab" * 32

# (micro_f1, ci95, macro_f1, p@1, r@3, p50 single latency ms) per model for each measure.
# Keys: v1 Test v1 | v2 Test v1 (informative) | v1 test récent | v2 test récent.
MEASURES: dict[str, dict[str, tuple[float, tuple[float, float], float, float, float, float]]] = {
    "naive": {
        "v1_test_v1": (0.412, (0.370, 0.455), 0.311, 0.401, 0.512, 0.02),
        "v2_test_v1": (0.405, (0.362, 0.449), 0.305, 0.396, 0.508, 0.02),
        "v1_recent": (0.390, (0.340, 0.441), 0.288, 0.380, 0.490, 0.02),
        "v2_recent": (0.401, (0.352, 0.452), 0.299, 0.391, 0.500, 0.02),
    },
    "tfidf_linear": {
        "v1_test_v1": (0.621, (0.590, 0.655), 0.571, 0.662, 0.725, 42.5),
        "v2_test_v1": (0.612, (0.581, 0.646), 0.562, 0.655, 0.718, 41.0),
        "v1_recent": (0.534, (0.495, 0.575), 0.480, 0.571, 0.640, 40.5),
        "v2_recent": (0.598, (0.560, 0.636), 0.541, 0.633, 0.702, 43.1),
    },
    "distilbert": {
        "v1_test_v1": (0.640, (0.608, 0.672), 0.590, 0.690, 0.790, 120.0),
        "v2_test_v1": (0.633, (0.601, 0.666), 0.583, 0.684, 0.781, 118.0),
        "v1_recent": (0.560, (0.520, 0.601), 0.500, 0.600, 0.700, 115.0),
        "v2_recent": (0.630, (0.592, 0.668), 0.575, 0.670, 0.760, 119.0),
    },
    "minilm_linear": {
        "v1_test_v1": (0.616, (0.589, 0.644), 0.566, 0.698, 0.807, 5.55),
        "v2_test_v1": (0.611, (0.584, 0.639), 0.561, 0.693, 0.801, 5.61),
        "v1_recent": (0.5321, (0.4971, 0.5671), 0.4791, 0.5811, 0.6921, 5.4),
        "v2_recent": (0.6012, (0.5632, 0.6392), 0.5512, 0.6412, 0.7512, 5.7),
    },
}

# Out-of-space (Negatives of the test) per generation: (rate, ci95, mean labels, top tags).
OUT_OF_SPACE: dict[
    str, dict[str, tuple[float, tuple[float, float], float, list[tuple[str, int]]]]
] = {
    m: {
        "v1": (0.5 + 0.01 * i, (0.40, 0.62), 0.9, [("python", 20 - i), ("java", 10)]),
        "v2": (0.2 + 0.01 * i, (0.12, 0.29), 0.3, [("java", 8), ("python", 5 - min(i, 3))]),
    }
    for i, m in enumerate(MODELS)
}
N_NEGATIVES = 254
N_LABELLED = 348
SUPPORT = {"python": 120, "java": 96, "c#": 40, "ruby": 0}
N_PRESENT = 3


def _per_tag(micro: float, shift: float) -> dict[str, float]:
    return {tag: round(micro + shift + 0.01 * j, 4) for j, tag in enumerate(LABELS)}


def _metrics(
    model: str, split: str, key: str, generation: str, *, extra: dict[str, Any] | None
) -> dict[str, Any]:
    micro, ci, macro, p1, r3, p50 = MEASURES[model][key]
    shift = 0.05 if generation == "v2" else 0.0
    return {
        "schema_version": 1,
        "model": model,
        "split": split,
        "generated_at": "2026-12-20T10:00:00Z",
        "git_commit": "def5678",
        "n_samples": N_LABELLED if split == "test_recent" else 539,
        "labels": LABELS,
        "classification": {
            "micro_f1": micro,
            "macro_f1": macro,
            "samples_f1": micro - 0.01,
            "hamming_loss": 0.04,
            "per_tag_f1": _per_tag(micro, shift),
        },
        "ranking": {
            "precision_at_1": p1,
            "precision_at_3": p1 - 0.3,
            "recall_at_3": r3,
            "lrap": 0.7,
        },
        "robustness": {"micro_f1_ci95": list(ci), "n_resamples": 1000, "confidence": 0.95},
        "ops": {"latency_ms": {"single": {"p50": p50, "p95": p50 * 2}}, "model_size_mb": 10.0},
        "thresholds": dict.fromkeys(LABELS, 0.4),
        "mlflow_run_id": None,
        "extra": extra or {},
    }


def _recent_extra(model: str, generation: str, *, sha: str = NEGATIVES_SHA) -> dict[str, Any]:
    rate, ci, mean, top = OUT_OF_SPACE[model][generation]
    key = f"{generation}_recent"
    macro_present = round(MEASURES[model][key][2] * 4 / N_PRESENT, 4)
    return {
        "generation": generation,
        "test_part": "labelled",
        "test_composition": {"n_labelled": N_LABELLED, "n_negative": N_NEGATIVES},
        "macro_f1_present_labels": macro_present,
        "n_present_labels": N_PRESENT,
        "per_tag_support": SUPPORT,
        "out_of_space_test": {
            "n_questions": N_NEGATIVES,
            "rate_any_prediction": rate,
            "mean_predicted_labels": mean,
            "top_predicted_tags": [{"tag": t, "n_questions": n} for t, n in top],
            "rate_ci95": list(ci),
            "n_resamples": 1000,
            "confidence": 0.95,
        },
        "out_of_space_post_ids_sha256": sha,
    }


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def v2_config(tmp_project: Config) -> Config:
    """The v2 config of ``tmp_project`` (the real ``config_v2.yaml`` copied next to its parent)."""
    shutil.copy(REAL_CONFIGS / "config_v2.yaml", tmp_project.root / "configs" / "config_v2.yaml")
    return load_config(tmp_project.root / "configs" / "config_v2.yaml")


def write_reports_v2(cfg: Config) -> None:
    """Write every input of ``report_v2`` for the v2 config ``cfg``."""
    base = load_config(cfg.base_config)
    for model in MODELS:
        out = cfg.paths.metrics_dir
        _write(
            out / f"{model}.json",
            _metrics(model, "test_recent", "v2_recent", "v2", extra=_recent_extra(model, "v2")),
        )
        _write(
            out / f"{model}_v1_on_test_recent.json",
            _metrics(model, "test_recent", "v1_recent", "v1", extra=_recent_extra(model, "v1")),
        )
        _write(
            out / f"{model}_test_v1.json",
            _metrics(
                model,
                "test_v1",
                "v2_test_v1",
                "v2",
                extra={"informative": True, "note": "informatif, déjà consulté"},
            ),
        )
        _write(
            base.paths.metrics_dir / f"{model}.json",
            _metrics(model, "test", "v1_test_v1", "v1", extra=None),
        )
    _write(cfg.paths.val_metrics, _val_metrics())
    _write(cfg.paths.split_report, _split_report())
    _write(cfg.paths.drift_report, _drift())
    cfg.paths.serving.parent.mkdir(parents=True, exist_ok=True)
    cfg.paths.serving.write_text(f"default_model: {PRODUCTION}\n", encoding="utf-8")


def _val_metrics() -> dict[str, Any]:
    models = {}
    for i, model in enumerate(MODELS):
        models[model] = {
            "n_val": 1132,
            "classification": {"micro_f1": 0.5 + 0.0123 * (i + 1), "macro_f1": 0.5},
            "ranking": {"precision_at_1": 0.5},
            "val_labelled": {
                "n": 879,
                "classification": {"micro_f1": 0.6 + 0.0111 * (i + 1), "macro_f1": 0.55},
                "ranking": {"precision_at_1": 0.6},
            },
            "val_out_of_space": {
                "n_questions": 253,
                "rate_any_prediction": 0.05 + 0.0345 * (i + 1),
                "mean_predicted_labels": 0.1,
                "top_predicted_tags": [],
            },
        }
    return {"schema_version": 1, "split": "val", "models": models}


def _split_report() -> dict[str, Any]:
    return {
        "seed": 42,
        "ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
        "methods": {
            "historical": "split v1, inchangé",
            "recent_labelled": "stratified_split (fixture)",
            "recent_negative": "random_split (fixture)",
        },
        "composition": {
            "train": {"historical": 2504, "recent_labelled": 1613, "recent_negative": 1183},
            "val": {"historical": 530, "recent_labelled": 349, "recent_negative": 253},
            "test": {
                "historical": 0,
                "recent_labelled": N_LABELLED,
                "recent_negative": N_NEGATIVES,
            },
        },
        "totals": {"historical": 3034, "recent_labelled": 2310, "recent_negative": 1690},
        "test": {"n_questions": N_LABELLED + N_NEGATIVES, "n_labels_present": N_PRESENT},
    }


def _drift() -> dict[str, Any]:
    return {
        "models": {
            model: {"out_of_space": {"n_questions": 1690, "rate_any_prediction": 0.4 + 0.0137 * i}}
            for i, model in enumerate(MODELS)
        }
    }
