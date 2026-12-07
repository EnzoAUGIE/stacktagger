"""MLflow helpers: local SQLite backend, one experiment, disabled with ``mlflow.enabled: false``.

Metric and parameter names are sanitized (``c#`` -> ``c_sharp``) because MLflow rejects most
punctuation; per-tag dictionaries are better logged whole with :func:`log_dict`, which keeps
the original tag names.
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from stacktagger.config import Config, load_config

PER_TAG_PREFIX = "per_tag_"

_INVALID_CHAR = re.compile(r"[^A-Za-z0-9_\-./ ]")
_REPLACEMENTS = {"#": "_sharp", "+": "_plus"}


def sanitize_key(key: str) -> str:
    """Make ``key`` a valid MLflow name: ``#`` -> ``_sharp``, ``+`` -> ``_plus``, others -> ``_``.

    Characters in ``[A-Za-z0-9_./ -]`` are kept, so ``.net`` and ``asp.net-mvc`` are unchanged
    and the function is idempotent.
    """
    return _INVALID_CHAR.sub(lambda m: _REPLACEMENTS.get(m.group(), "_"), key)


def _sanitize_keys(values: Mapping[str, Any]) -> dict[str, Any]:
    """Sanitize every key; raise ``ValueError`` if two distinct keys map to the same name.

    Colliding names are refused rather than silently renamed so that a logged name always maps
    back to exactly one original key.
    """
    sources: dict[str, list[str]] = {}
    for key in values:
        sources.setdefault(sanitize_key(key), []).append(key)
    collisions = {name: keys for name, keys in sources.items() if len(keys) > 1}
    if collisions:
        details = "; ".join(f"{name!r} <- {keys}" for name, keys in sorted(collisions.items()))
        raise ValueError(f"MLflow names collide after sanitization: {details}")
    return {sanitize_key(key): value for key, value in values.items()}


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
    if mlflow.get_experiment_by_name(cfg.mlflow.experiment) is None:
        artifacts = (cfg.paths.mlruns / "artifacts").resolve()
        mlflow.create_experiment(cfg.mlflow.experiment, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        yield run


def log_params(run: Any, params: Mapping[str, Any]) -> None:
    """Log nested parameters flattened as ``a.b`` with sanitized names; ``None`` run tolerated.

    Raises:
        ValueError: if two parameter names collide once sanitized.
    """
    if run is None:
        return
    import mlflow

    flat = _sanitize_keys(_flatten(params))
    mlflow.log_params({key: str(value) for key, value in flat.items()})


def log_metrics(run: Any, metrics: Mapping[str, Any]) -> None:
    """Log nested numeric metrics flattened as ``a.b`` with sanitized names.

    Non-numeric values are ignored; a ``None`` run is tolerated.

    Raises:
        ValueError: if two metric names collide once sanitized.
    """
    if run is None:
        return
    import mlflow

    numeric = {
        key: float(value)
        for key, value in _flatten(metrics).items()
        if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    }
    mlflow.log_metrics(_sanitize_keys(numeric))


def log_dict(run: Any, values: Mapping[str, Any], artifact_file: str) -> None:
    """Log ``values`` as a JSON artifact with its keys untouched; a ``None`` run is tolerated."""
    if run is None:
        return
    import mlflow

    mlflow.log_dict(dict(values), artifact_file)


def _split_per_tag(
    values: Mapping[str, Any], path: tuple[str, ...], per_tag_prefix: str
) -> tuple[dict[str, Any], dict[tuple[str, ...], Mapping[str, Any]]]:
    """Separate per-tag mappings (at any depth) from the remaining values, keeping the nesting."""
    rest: dict[str, Any] = {}
    per_tag: dict[tuple[str, ...], Mapping[str, Any]] = {}
    for key, value in values.items():
        if not isinstance(value, Mapping):
            rest[key] = value
        elif key.startswith(per_tag_prefix):
            per_tag[(*path, key)] = value
        else:
            rest[key], nested = _split_per_tag(value, (*path, key), per_tag_prefix)
            per_tag.update(nested)
    return rest, per_tag


def log_split_metrics(
    run: Any,
    metrics: Mapping[str, Any],
    split: str,
    per_tag_prefix: str = PER_TAG_PREFIX,
) -> None:
    """Log the metrics of one split: aggregates as metrics, per-tag mappings as JSON artifacts.

    Aggregates (scalars at any level, e.g. ``best_epoch`` or ``classification.micro_f1``) are
    logged with :func:`log_metrics` as ``<split>.<group>.<key>``. Every mapping whose key starts
    with ``per_tag_prefix`` is indexed by tag names such as ``c#``: it is logged whole with
    :func:`log_dict` as ``<split>_<group>_<key>.json`` (e.g. ``val_classification_per_tag_f1.json``)
    so the original tag names are kept. A ``None`` run is tolerated.

    Raises:
        ValueError: if two per-tag mappings get the same artifact name (e.g. ``x.y.per_tag_f1``
            and ``x_y.per_tag_f1``); the names are checked before any MLflow call, so nothing
            is logged and no artifact is overwritten.
    """
    if run is None:
        return
    aggregates, per_tag = _split_per_tag(metrics, (), per_tag_prefix)
    artifacts = _artifact_names(per_tag, split)
    for name, path in artifacts.items():
        log_dict(run, per_tag[path], name)
    log_metrics(run, {split: aggregates})


def _artifact_names(
    per_tag: Mapping[tuple[str, ...], Any], split: str
) -> dict[str, tuple[str, ...]]:
    """Map each artifact name ``<split>_<path>.json`` to its path; raise ``ValueError`` on clash."""
    sources: dict[str, list[tuple[str, ...]]] = {}
    for path in per_tag:
        sources.setdefault("_".join((split, *path)) + ".json", []).append(path)
    collisions = {name: paths for name, paths in sources.items() if len(paths) > 1}
    if collisions:
        details = "; ".join(
            f"{name!r} <- {['.'.join(path) for path in paths]}"
            for name, paths in sorted(collisions.items())
        )
        raise ValueError(f"Per-tag artifact names collide: {details}")
    return {name: paths[0] for name, paths in sources.items()}


def main() -> int:
    """Print the tracking URI of the configured project (used by ``make mlflow``)."""
    sys.stdout.write(tracking_uri(load_config()) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
