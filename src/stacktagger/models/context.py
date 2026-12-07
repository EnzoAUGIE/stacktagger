"""``ModelContext``: the typed, immutable project context handed to every model at creation.

Kept in its own light module so model implementations can import it without importing the
registry (and without any heavy dependency).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from stacktagger.config import Config, ThresholdsConfig


@dataclass(frozen=True)
class ModelContext:
    """Project-wide settings a model may need beyond its own ``models.<name>`` section.

    Attributes:
        thresholds: the ``thresholds`` section (tuning grid and default threshold).
        dataset_path: ``paths.dataset`` (processed dataset).
        embeddings_path: ``paths.embeddings`` (MiniLM embeddings cache).
    """

    thresholds: ThresholdsConfig
    dataset_path: Path
    embeddings_path: Path

    @classmethod
    def from_config(cls, cfg: Config) -> ModelContext:
        """Build the context from the validated project ``Config``."""
        return cls(
            thresholds=cfg.thresholds,
            dataset_path=cfg.paths.dataset,
            embeddings_path=cfg.paths.embeddings,
        )
