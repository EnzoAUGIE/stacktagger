"""Serving configuration and the tagging service behind the API (T10)."""

from __future__ import annotations

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from stacktagger.config import Config


class ServingConfig(BaseModel):
    """``configs/serving.yaml``: which models the API loads, and how it listens.

    ``models`` order is the fallback order when ``default_model`` is not loaded.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    models: list[str]
    default_model: str
    similarity: bool
    host: str
    port: int
    log_level: str

    @model_validator(mode="after")
    def _check_default_model(self) -> ServingConfig:
        if self.default_model not in self.models:
            raise ValueError(
                f"default_model {self.default_model!r} must be one of models {self.models}"
            )
        return self


def load_serving_config(cfg: Config) -> ServingConfig:
    """Read and validate ``paths.serving``."""
    raw = yaml.safe_load(cfg.paths.serving.read_text(encoding="utf-8"))
    return ServingConfig(**raw)
