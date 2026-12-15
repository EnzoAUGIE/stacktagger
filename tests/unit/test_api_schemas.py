"""T10 API contract: request validation (PRD §8) and ``serving.yaml`` (seam: Pydantic models)."""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from stacktagger.api.dependencies import ServingConfig, load_serving_config
from stacktagger.api.schemas import CompareRequest, PredictRequest, SimilarRequest

VALID_SERVING = {
    "models": ["minilm_linear", "tfidf_linear"],
    "default_model": "minilm_linear",
    "similarity": True,
    "host": "0.0.0.0",
    "port": 8000,
    "log_level": "INFO",
    "max_upload_bytes": 2_000_000,
    "max_batch_titles": 1000,
    "batch_chunk_size": 64,
}


@pytest.mark.parametrize("title", ["ab", "x" * 301, "   ", "  ab  "])
@pytest.mark.parametrize("request_cls", [PredictRequest, CompareRequest, SimilarRequest])
def test_titles_outside_3_to_300_characters_after_strip_are_rejected(request_cls, title):
    with pytest.raises(ValidationError):
        request_cls(title=title)


@pytest.mark.parametrize(
    ("title", "expected"),
    [("abc", "abc"), ("x" * 300, "x" * 300), ("  How to use LINQ?  ", "How to use LINQ?")],
)
def test_titles_of_3_to_300_characters_are_accepted_and_stripped(title, expected):
    assert PredictRequest(title=title).title == expected


def test_predict_defaults_to_the_default_model_and_five_tags():
    request = PredictRequest(title="How to use LINQ?")
    assert request.model is None
    assert request.top_k == 5
    assert CompareRequest(title="How to use LINQ?").top_k == 5
    assert SimilarRequest(title="How to use LINQ?").k is None


def test_top_k_and_k_must_be_positive():
    with pytest.raises(ValidationError):
        PredictRequest(title="abc", top_k=0)
    with pytest.raises(ValidationError):
        CompareRequest(title="abc", top_k=0)
    with pytest.raises(ValidationError):
        SimilarRequest(title="abc", k=0)


def test_default_model_must_be_one_of_the_served_models():
    with pytest.raises(ValidationError, match="default_model"):
        ServingConfig(**{**VALID_SERVING, "default_model": "distilbert"})


def test_unknown_key_in_serving_yaml_is_rejected(tmp_path, real_config):
    path = tmp_path / "serving.yaml"
    path.write_text(yaml.safe_dump({**VALID_SERVING, "typo": 1}), encoding="utf-8")
    cfg = real_config.model_copy(
        update={"paths": real_config.paths.model_copy(update={"serving": path})}
    )
    with pytest.raises(ValidationError):
        load_serving_config(cfg)


def test_the_real_serving_yaml_loads(real_config):
    serving = load_serving_config(real_config)
    assert serving.models == ["minilm_linear", "tfidf_linear", "distilbert", "naive"]
    assert serving.default_model == "minilm_linear"
    assert serving.similarity is True
    assert serving.port == 8000


def test_batch_request_needs_at_least_one_title_and_strips_each():
    from stacktagger.api.schemas import BatchPredictRequest

    request = BatchPredictRequest(titles=["  How to use LINQ?  ", "abc"])
    assert request.titles == ["How to use LINQ?", "abc"]
    assert (request.model, request.top_k) == (None, 5)
    with pytest.raises(ValidationError):
        BatchPredictRequest(titles=[])
    with pytest.raises(ValidationError):
        BatchPredictRequest(titles=["abc", "ab"])
    with pytest.raises(ValidationError):
        BatchPredictRequest(titles=["abc"], top_k=51)


def test_real_serving_yaml_declares_the_documented_limits(real_config):
    serving = load_serving_config(real_config)
    assert serving.max_upload_bytes == 2_000_000
    assert serving.max_batch_titles == 1000
    assert serving.batch_chunk_size == 64
