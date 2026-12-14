"""T26 deployment settings of ``serving.yaml`` overridden by the environment.

Seam: ``load_serving_config(cfg)`` with environment variables set.
"""

from __future__ import annotations

import pytest
import yaml

from stacktagger.api.dependencies import load_serving_config

RENDER_LIKE = {
    "models": ["minilm_linear", "naive"],
    "default_model": "minilm_linear",
    "similarity": True,
    "host": "0.0.0.0",
    "port": 10000,
    "log_level": "INFO",
    "max_upload_bytes": 2_000_000,
    "max_batch_titles": 300,
    "batch_chunk_size": 64,
}


@pytest.fixture
def load(tmp_path, real_config, monkeypatch):
    """``serving.yaml`` with ``changes``, loaded with a clean environment."""
    monkeypatch.delenv("STACKTAGGER_ENABLE_TFIDF", raising=False)
    monkeypatch.delenv("STACKTAGGER_MAX_BATCH_TITLES", raising=False)
    path = tmp_path / "serving.yaml"
    paths = real_config.paths.model_copy(update={"serving": path})
    cfg = real_config.model_copy(update={"paths": paths})

    def _load(**changes):
        path.write_text(yaml.safe_dump({**RENDER_LIKE, **changes}), encoding="utf-8")
        return load_serving_config(cfg)

    return _load


@pytest.mark.parametrize("value", [None, "", "0"])
def test_tfidf_linear_is_not_served_by_default(load, monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("STACKTAGGER_ENABLE_TFIDF", value)
    assert load().models == ["minilm_linear", "naive"]


def test_the_environment_enables_tfidf_linear_before_naive(load, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_ENABLE_TFIDF", "1")
    assert load().models == ["minilm_linear", "tfidf_linear", "naive"]


def test_enabling_an_already_listed_tfidf_linear_changes_nothing(load, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_ENABLE_TFIDF", "1")
    models = ["minilm_linear", "tfidf_linear", "distilbert", "naive"]
    assert load(models=models).models == models


def test_the_environment_can_also_disable_a_listed_tfidf_linear(load, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_ENABLE_TFIDF", "0")
    models = ["minilm_linear", "tfidf_linear", "naive"]
    assert load(models=models).models == ["minilm_linear", "naive"]


def test_the_environment_overrides_the_batch_limit(load, monkeypatch):
    assert load().max_batch_titles == 300
    monkeypatch.setenv("STACKTAGGER_MAX_BATCH_TITLES", "50")
    assert load().upload_limits.max_titles == 50


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("STACKTAGGER_ENABLE_TFIDF", "yes"),
        ("STACKTAGGER_MAX_BATCH_TITLES", "0"),
        ("STACKTAGGER_MAX_BATCH_TITLES", "many"),
    ],
)
def test_an_invalid_value_is_refused_with_the_variable_name(load, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        load()
