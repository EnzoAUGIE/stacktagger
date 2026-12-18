"""Central configuration: one validated, frozen ``Config`` built from ``config.yaml``."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, model_validator

CONFIG_ENV_VAR = "STACKTAGGER_CONFIG"
# Deployment setting (documented exception to rule 6, like ``API_URL``): the images without torch
# select the ONNX encoder through it.
ENCODER_BACKEND_ENV_VAR = "STACKTAGGER_ENCODER_BACKEND"
DEFAULT_CONFIG_RELATIVE = Path("configs") / "config.yaml"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Paths(_Section):
    raw_csv: Path
    dataset: Path
    labels: Path
    splits: Path
    embeddings: Path
    models_dir: Path
    metrics_dir: Path
    figures_dir: Path
    comparison_report: Path
    mlruns: Path
    similarity_index: Path
    similarity_report: Path
    val_metrics: Path
    serving: Path
    error_analysis: Path
    distilbert_experiments: Path
    distilbert_checkpoints: Path
    onnx_parity: Path
    recent_csv: Path | None = None
    drift_report: Path | None = None
    drift_report_md: Path | None = None
    eda_findings: Path | None = None
    config_v2: Path | None = None


class LabelsConfig(_Section):
    top_k: int

    @model_validator(mode="after")
    def _check_top_k(self) -> LabelsConfig:
        if self.top_k < 1:
            raise ValueError("labels.top_k must be >= 1")
        return self


class SplitConfig(_Section):
    train: float
    val: float
    test: float

    @model_validator(mode="after")
    def _check_ratios(self) -> SplitConfig:
        if abs(self.train + self.val + self.test - 1.0) > 1e-9:
            raise ValueError("split ratios must sum to 1")
        return self


class ThresholdsConfig(_Section):
    grid_start: float
    grid_stop: float
    grid_step: float
    default: float

    @model_validator(mode="after")
    def _check_grid(self) -> ThresholdsConfig:
        if self.grid_start >= self.grid_stop:
            raise ValueError("thresholds.grid_start must be < grid_stop")
        if self.grid_step <= 0:
            raise ValueError("thresholds.grid_step must be > 0")
        return self


class BootstrapConfig(_Section):
    n_resamples: int
    confidence: float


class LatencyConfig(_Section):
    n_warmup: int
    n_runs: int
    batch_size: int


class EvaluationConfig(_Section):
    split: str
    bootstrap: BootstrapConfig
    latency: LatencyConfig


class RegressionConfig(_Section):
    min_val_micro_f1: float


class MlflowConfig(_Section):
    enabled: bool
    experiment: str


class SearchConfig(_Section):
    """Similarity search; the encoder is ``models.minilm_linear.encoder`` (single source)."""

    k: int

    @model_validator(mode="after")
    def _check_k(self) -> SearchConfig:
        if self.k < 1:
            raise ValueError("search.k must be >= 1")
        return self


class OnnxConfig(_Section):
    """ONNX export and inference settings of the sentence encoder (T26)."""

    file: str
    opset: int
    intra_op_threads: int
    max_batch_tokens: int  # padded tokens of one inference (bounds the memory)
    cpu_mem_arena: bool
    max_micro_f1_delta: float

    @model_validator(mode="after")
    def _check_positive(self) -> OnnxConfig:
        if self.opset < 1:
            raise ValueError("encoder.onnx.opset must be >= 1")
        if self.intra_op_threads < 1:
            raise ValueError("encoder.onnx.intra_op_threads must be >= 1")
        if self.max_batch_tokens < 1:
            raise ValueError("encoder.onnx.max_batch_tokens must be >= 1")
        if self.max_micro_f1_delta <= 0:
            raise ValueError("encoder.onnx.max_micro_f1_delta must be > 0")
        return self


class EncoderConfig(_Section):
    """Backend that runs the sentence encoder of ``minilm_linear``."""

    backend: Literal["torch", "onnx"]
    onnx: OnnxConfig


class DriftConfig(_Section):
    """Drift of the v1 models on the recent dataset (T27) and its regression guard."""

    n_emerging_tags: int
    max_micro_f1_drop_points: float | None
    guarded_generation: Literal["v1", "v2"]

    @model_validator(mode="after")
    def _check_values(self) -> DriftConfig:
        if self.n_emerging_tags < 1:
            raise ValueError("drift.n_emerging_tags must be >= 1")
        if self.max_micro_f1_drop_points is not None and self.max_micro_f1_drop_points <= 0:
            raise ValueError("drift.max_micro_f1_drop_points must be > 0")
        return self


class Config(_Section):
    """Whole project configuration. ``models`` sections are validated by each model."""

    seed: int
    root: Path
    paths: Paths
    labels: LabelsConfig
    split: SplitConfig
    thresholds: ThresholdsConfig
    evaluation: EvaluationConfig
    regression: RegressionConfig
    mlflow: MlflowConfig
    search: SearchConfig
    encoder: EncoderConfig
    drift: DriftConfig | None = None
    models: dict[str, dict[str, Any]]


def load_config(path: Path | None = None) -> Config:
    """Load the config from ``path``, ``$STACKTAGGER_CONFIG`` or ``<root>/configs/config.yaml``.

    Relative paths are resolved against the project root, i.e. the parent of the
    directory containing the config file. A non-empty ``$STACKTAGGER_ENCODER_BACKEND``
    replaces ``encoder.backend``.
    """
    if path is None:
        env_path = os.environ.get(CONFIG_ENV_VAR)
        path = Path(env_path) if env_path else PROJECT_ROOT / DEFAULT_CONFIG_RELATIVE
    path = Path(path).resolve()
    root = path.parent.parent
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["paths"] = {key: root / value for key, value in raw["paths"].items()}
    backend = os.environ.get(ENCODER_BACKEND_ENV_VAR)
    if backend:
        raw["encoder"] = {**raw["encoder"], "backend": backend}
    return Config(root=root, **raw)


def set_global_seed(seed: int) -> None:
    """Seed ``random``, ``numpy``, ``PYTHONHASHSEED`` and torch (only if importable)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging for the ``main()`` entry points."""
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s %(message)s",
        force=True,
    )
