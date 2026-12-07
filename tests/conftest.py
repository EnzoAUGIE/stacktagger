"""Shared pytest fixtures.

Seam: ``load_config``. Every test that needs a project layout builds one under
``tmp_path`` so nothing ever touches the real ``data/``, ``models/`` or ``mlruns/``.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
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
