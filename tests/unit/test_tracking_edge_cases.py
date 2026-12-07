"""Edge cases of MLflow name sanitization and experiment creation (#24)."""

from __future__ import annotations

import math

import mlflow
import pandas as pd
import pytest

from stacktagger.config import Config
from stacktagger.tracking import log_dict, log_metrics, mlflow_run, sanitize_key, tracking_uri


@pytest.fixture
def enabled_project(tmp_project: Config) -> Config:
    return tmp_project.model_copy(
        update={"mlflow": tmp_project.mlflow.model_copy(update={"enabled": True})}
    )


def test_no_two_tags_of_the_raw_dataset_collide_once_sanitized(real_config: Config) -> None:
    tags = set(pd.read_csv(real_config.paths.raw_csv, keep_default_na=False)["tag_name"])
    assert {"c#", "c++", "c", ".net", "f#", "visual-c++"} <= tags
    by_name: dict[str, list[str]] = {}
    for tag in tags:
        by_name.setdefault(sanitize_key(tag), []).append(tag)
    assert {name: src for name, src in by_name.items() if len(src) > 1} == {}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("c♯", "c_"), ("café", "caf_"), ("", ""), ("visual-c++", "visual-c_plus_plus")],
)
def test_sanitize_key_handles_unicode_and_empty_keys(raw: str, expected: str) -> None:
    assert sanitize_key(raw) == expected


def test_non_finite_values_are_dropped_before_the_collision_check(enabled_project: Config) -> None:
    cfg = enabled_project
    with mlflow_run(cfg, "train-x") as run:
        # c_sharp would collide with c#, but a NaN value is never logged, so no collision.
        log_metrics(run, {"f1": {"c#": 0.25, "c_sharp": math.nan, "c++": math.inf, "c": -0.5}})
        run_id = run.info.run_id

    metrics = mlflow.MlflowClient(tracking_uri=tracking_uri(cfg)).get_run(run_id).data.metrics
    assert metrics == {"f1.c_sharp": 0.25, "f1.c": -0.5}


def test_existing_experiment_keeps_its_artifact_location(enabled_project: Config) -> None:
    cfg = enabled_project
    legacy = (cfg.root / "legacy_artifacts").resolve()
    mlflow.set_tracking_uri(tracking_uri(cfg))
    experiment_id = mlflow.create_experiment(cfg.mlflow.experiment, legacy.as_uri())

    with mlflow_run(cfg, "train-x") as run:
        log_dict(run, {"c#": 1.0}, "val_per_tag_f1.json")
        assert run.info.experiment_id == experiment_id
        artifact_uri = run.info.artifact_uri

    assert artifact_uri.startswith(legacy.as_uri()), artifact_uri
    assert list(legacy.rglob("val_per_tag_f1.json"))
    assert not (cfg.paths.mlruns / "artifacts").exists()


def test_new_experiment_artifacts_do_not_depend_on_the_working_directory(
    enabled_project: Config, tmp_path_factory: pytest.TempPathFactory, monkeypatch
) -> None:
    cwd = tmp_path_factory.mktemp("elsewhere")
    monkeypatch.chdir(cwd)
    with mlflow_run(enabled_project, "train-x") as run:
        log_dict(run, {"c++": 0.5}, "val_per_tag_f1.json")

    assert list(cwd.iterdir()) == []  # MLflow's default would have been <cwd>/mlruns
    assert list((enabled_project.paths.mlruns / "artifacts").rglob("val_per_tag_f1.json"))


def test_a_second_run_reuses_the_experiment(enabled_project: Config) -> None:
    with mlflow_run(enabled_project, "a") as first:
        first_id = first.info.experiment_id
    with mlflow_run(enabled_project, "b") as second:
        assert second.info.experiment_id == first_id


def test_source_files_have_no_invalid_escape_sequences() -> None:
    """Regression (#24): an invalid escape such as ``\\-`` in a docstring warns on 3.11
    and becomes a SyntaxError under ``-W error`` on 3.12+."""
    import warnings
    from pathlib import Path

    import stacktagger

    src = Path(stacktagger.__file__).parent
    for path in sorted(src.rglob("*.py")):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
