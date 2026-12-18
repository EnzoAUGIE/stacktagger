"""Shared pytest fixtures.

Seam: ``load_config``. Every test that needs a project layout builds one under
``tmp_path`` so nothing ever touches the real ``data/``, ``models/`` or ``mlruns/``.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from stacktagger.config import Config, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"
MINI_CSV = Path(__file__).resolve().parent / "fixtures" / "mini_posts.csv"

SyntheticMultilabel = Callable[..., tuple[list[str], np.ndarray]]


@pytest.fixture
def mini_csv_path() -> Path:
    """Path of the hand-built 30-row CSV (contains the ``null`` tag)."""
    return MINI_CSV


@pytest.fixture
def real_config() -> Config:
    """The repository's real configuration."""
    return load_config(REAL_CONFIG_PATH)


@pytest.fixture
def tmp_project(tmp_path: Path) -> Config:
    """A self-contained project under ``tmp_path``: mini CSV, top_k=5, MLflow disabled."""
    raw = yaml.safe_load(REAL_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["labels"]["top_k"] = 5
    raw["mlflow"]["enabled"] = False

    config_path = tmp_path / "configs" / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    raw_csv = tmp_path / raw["paths"]["raw_csv"]
    raw_csv.parent.mkdir(parents=True)
    shutil.copy(MINI_CSV, raw_csv)

    return load_config(config_path)


@pytest.fixture
def synthetic_multilabel() -> SyntheticMultilabel:
    """Factory of fake ``(titles, Y)`` data for split tests; each label has >= 20 positives."""

    def make(n: int = 300, n_labels: int = 6, seed: int = 0) -> tuple[list[str], np.ndarray]:
        rng = np.random.default_rng(seed)
        titles = [f"synthetic question {i}" for i in range(n)]
        Y = (rng.random((n, n_labels)) < 0.15).astype(np.int8)
        for j in range(n_labels):
            missing = 20 - int(Y[:, j].sum())
            if missing > 0:
                zeros = np.flatnonzero(Y[:, j] == 0)
                Y[rng.choice(zeros, size=missing, replace=False), j] = 1
        return titles, Y

    return make


REPORT_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "reports"
REAL_SERVING_PATH = REPO_ROOT / "configs" / "serving.yaml"


@pytest.fixture
def report_project(tmp_project: Config) -> Config:
    """``tmp_project`` with the hand-written report JSON (``tests/fixtures/reports``).

    Copies the 4 Test reports, ``val_metrics``, ``similarity``, ``error_analysis``,
    ``distilbert_experiments``, the DistilBERT history (``models/distilbert/history.json``),
    the tfidf_linear search results (``models/tfidf_linear/search_results.json``)
    and the real ``serving.yaml``. ``data/processed/`` is not built.
    """
    paths = tmp_project.paths
    shutil.copytree(REPORT_FIXTURES / "metrics", paths.metrics_dir)
    for name, target in (
        ("val_metrics.json", paths.val_metrics),
        ("similarity.json", paths.similarity_report),
        ("error_analysis.json", paths.error_analysis),
        ("distilbert_experiments.json", paths.distilbert_experiments),
        ("distilbert_history.json", paths.models_dir / "distilbert" / "history.json"),
        (
            "tfidf_linear_search_results.json",
            paths.models_dir / "tfidf_linear" / "search_results.json",
        ),
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPORT_FIXTURES / name, target)
    shutil.copy(REAL_SERVING_PATH, paths.serving)
    return tmp_project


RECENT_LABELS = ["java", "php", "python", "ruby"]
RECENT_CSV_ROWS = [
    "question;tag1;tag2;tag3;tag4;tag5",
    "alpha java;Java;JSON;;;",
    "beta php;php;;;;",
    "gamma python;python;java;;;",
    "delta rust;rust;swiftui;;;",
    "go java tutorial;go;;;;",
    "zeta;;;;;",
    "eta php;php;rust;;;",
]
RECENT_REFERENCE_MICRO_F1 = {
    "naive": 0.5,
    "tfidf_linear": 0.6,
    "minilm_linear": 0.9,
    "distilbert": 0.7,
}


def recent_reference(name: str, labels: list[str]) -> dict:
    """Hand-written ``reports/metrics/<name>.json`` with sentinel values (never recomputed)."""
    micro = RECENT_REFERENCE_MICRO_F1[name]
    return {
        "model": name,
        "split": "test",
        "generated_at": "2026-01-01T00:00:00Z",
        "git_commit": "abc1234",
        "n_samples": 100,
        "labels": labels,
        "classification": {
            "micro_f1": micro,
            "macro_f1": micro - 0.1,
            "per_tag_f1": {tag: 0.25 + 0.01 * j for j, tag in enumerate(labels)},
        },
        "ranking": {"precision_at_1": micro + 0.01, "recall_at_3": micro + 0.02},
        "robustness": {"micro_f1_ci95": [micro - 0.05, micro + 0.05]},
    }


@pytest.fixture
def recent_project(tmp_project: Config) -> Config:
    """``tmp_project`` with a v1 project (labels, historical dataset, references, serving).

    Adds the recent CSV (``RECENT_CSV_ROWS``, with BOM). Labels are ``RECENT_LABELS``; ``ruby``
    has no recent question. The historical dataset holds one title shared with the recent file.
    """
    paths = tmp_project.paths
    for target in (paths.labels, paths.dataset, paths.serving, paths.recent_csv):
        target.parent.mkdir(parents=True, exist_ok=True)
    paths.labels.write_text(json.dumps({"labels": RECENT_LABELS}), encoding="utf-8")
    historical = pd.DataFrame(
        {
            "post_id": [1, 2, 3, 4],
            "title": ["Alpha Java", "old ruby question", "old java question", "old php question"],
            "tags": [["java"], ["ruby", "actionscript-3"], ["java", "xml"], ["php"]],
            "labels": [["java"], ["ruby"], ["java"], ["php"]],
        }
    )
    historical.to_parquet(paths.dataset)
    paths.serving.write_text("default_model: minilm_linear\n", encoding="utf-8")
    paths.distilbert_experiments.parent.mkdir(parents=True, exist_ok=True)
    paths.distilbert_experiments.write_text(
        json.dumps(
            {"configs": [{"retained": False, "std": 0.1}, {"retained": True, "std": 0.0034}]}
        ),
        encoding="utf-8",
    )
    paths.metrics_dir.mkdir(parents=True, exist_ok=True)
    for name in RECENT_REFERENCE_MICRO_F1:
        (paths.metrics_dir / f"{name}.json").write_text(
            json.dumps(recent_reference(name, RECENT_LABELS)), encoding="utf-8"
        )
    paths.recent_csv.write_bytes(b"\xef\xbb\xbf" + "\n".join(RECENT_CSV_ROWS).encode("utf-8"))
    return tmp_project
