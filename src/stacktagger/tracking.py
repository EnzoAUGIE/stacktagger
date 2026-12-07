"""MLflow helpers: local SQLite backend, one experiment, disabled with ``mlflow.enabled: false``."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from stacktagger.config import Config, load_config


def _flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def tracking_uri(cfg: Config) -> str:
    """SQLite URI inside ``paths.mlruns`` (the file store is deprecated in recent MLflow)."""
    cfg.paths.mlruns.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(cfg.paths.mlruns / 'mlflow.db').resolve()}"


@contextmanager
def mlflow_run(cfg: Config, run_name: str, tags: dict[str, str] | None = None) -> Iterator[Any]:
    """Start an MLflow run in the project experiment and yield it (``None`` when disabled)."""
    if not cfg.mlflow.enabled:
        yield None
        return
    import mlflow

    mlflow.set_tracking_uri(tracking_uri(cfg))
    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        yield run


def log_params(run: Any, params: Mapping[str, Any]) -> None:
    """Log nested parameters flattened as ``a.b``; a ``None`` run is tolerated."""
    if run is None:
        return
    import mlflow

    mlflow.log_params({key: str(value) for key, value in _flatten(params).items()})


def log_metrics(run: Any, metrics: Mapping[str, Any]) -> None:
    """Log nested numeric metrics flattened as ``a.b``; non-numeric values are ignored."""
    if run is None:
        return
    import mlflow

    numeric = {
        key: float(value)
        for key, value in _flatten(metrics).items()
        if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    }
    mlflow.log_metrics(numeric)


def main() -> int:
    """Print the tracking URI of the configured project (used by ``make mlflow``)."""
    sys.stdout.write(tracking_uri(load_config()) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
