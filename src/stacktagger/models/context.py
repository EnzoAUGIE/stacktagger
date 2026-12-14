"""``ModelContext``: the typed, immutable project context handed to every model at creation.

Kept in its own light module so model implementations can import it without importing the
registry (and without any heavy dependency: ``metrics`` only needs NumPy and scikit-learn).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from stacktagger import metrics
from stacktagger.config import Config


@dataclass(frozen=True)
class ModelContext:
    """Project-wide settings a model needs at training time beyond its ``models.<name>`` section.

    Only ``fit`` needs it: whatever ``predict_proba`` relies on (tuned thresholds, weights) is
    saved in the model artefacts, so ``load`` rebuilds a model without any context.

    Attributes:
        threshold_grid: candidate thresholds for ``metrics.optimize_thresholds``, as computed by
            ``metrics.threshold_grid`` (a tuple so the context stays hashable and comparable).
        default_threshold: ``thresholds.default``, used for tags that cannot be tuned.
        dataset_path: ``paths.dataset`` (processed dataset).
        embeddings_path: ``paths.embeddings`` (MiniLM embeddings cache).
        checkpoints_dir: ``paths.distilbert_checkpoints``; ``None`` disables checkpointing.
    """

    threshold_grid: tuple[float, ...]
    default_threshold: float
    dataset_path: Path
    embeddings_path: Path
    checkpoints_dir: Path | None = None

    @classmethod
    def from_config(cls, cfg: Config) -> ModelContext:
        """Build the context from the validated project ``Config``."""
        return cls(
            threshold_grid=tuple(metrics.threshold_grid(cfg).tolist()),
            default_threshold=cfg.thresholds.default,
            dataset_path=cfg.paths.dataset,
            embeddings_path=cfg.paths.embeddings,
            checkpoints_dir=cfg.paths.distilbert_checkpoints,
        )
