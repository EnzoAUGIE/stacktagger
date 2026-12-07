"""Demo HTTP client (T11): parsing, error mapping and timeouts, without network.

Seam: ``ApiClient`` with an injected ``FakeSession``, ``client_from_env``, ``order_for_display``.
"""

from __future__ import annotations

import pytest
import requests

from stacktagger import app_client
from stacktagger.app_client import (
    ApiClient,
    ApiError,
    ApiUnavailableError,
    ModelSuggestion,
    SimilarQuestion,
    TagSuggestion,
    client_from_env,
    order_for_display,
)
from tests.fixtures.fake_api import HEALTH_DEGRADED, FakeResponse, FakeSession

BASE = "http://api.test"


def _client(session: FakeSession) -> ApiClient:
    return ApiClient(BASE, session=session)


# --- parsing of the three routes -----------------------------------------------------------------


def test_health_is_parsed_into_a_health_status():
    health = _client(FakeSession.healthy()).health()
    assert health.status == "ok"
    assert health.default_model == "minilm_linear"
    assert health.models_loaded == ["minilm_linear", "tfidf_linear", "distilbert", "naive"]
    assert health.models_unavailable == {}
    assert health.similarity_available is True
    assert health.degraded is False


def test_degraded_health_exposes_the_reasons():
    health = _client(FakeSession.healthy(HEALTH_DEGRADED)).health()
    assert health.degraded is True
    assert health.models_unavailable == {"distilbert": "extra dl not installed"}
    assert health.similarity_available is False


def test_compare_returns_one_suggestion_per_model_in_api_order():
    session = FakeSession.healthy()
    suggestions = _client(session).compare("How to parse JSON in python?", top_k=2)
    assert [s.model for s in suggestions] == ["tfidf_linear", "minilm_linear", "naive"]
    assert suggestions[0].tags == [
        TagSuggestion("python", 0.91, True),
        TagSuggestion("json", 0.12, False),
    ]
    assert suggestions[1].latency_ms == 11.25
    assert session.calls[-1].url == f"{BASE}/predict/compare"
    assert session.calls[-1].json == {"title": "How to parse JSON in python?", "top_k": 2}


def test_similar_returns_questions_with_a_stack_overflow_link():
    session = FakeSession.healthy()
    results = _client(session).similar("parse json", k=2)
    assert results[0] == SimilarQuestion(
        4321, "Parsing JSON with python requests", ["python", "json"], 0.83
    )
    assert results[0].url == "https://stackoverflow.com/q/4321"
    assert session.calls[-1].json == {"title": "parse json", "k": 2}


def test_every_call_carries_an_explicit_timeout():
    session = FakeSession.healthy()
    client = _client(session)
    client.health()
    client.compare("title", 3)
    client.similar("title", 3)
    timeouts = [call.timeout for call in session.calls]
    assert timeouts == [
        app_client.HEALTH_TIMEOUT_S,
        app_client.REQUEST_TIMEOUT_S,
        app_client.REQUEST_TIMEOUT_S,
    ]
    assert all(isinstance(t, float) and t > 0 for t in timeouts)


# --- error mapping -------------------------------------------------------------------------------


@pytest.mark.parametrize("exc", [requests.ConnectionError("refused"), requests.Timeout("too slow")])
def test_unreachable_api_raises_api_unavailable_with_start_hints(exc):
    client = _client(FakeSession.failing(exc))
    for call in (client.health, lambda: client.compare("title", 3), lambda: client.similar("t", 1)):
        with pytest.raises(ApiUnavailableError) as info:
            call()
        assert "make serve" in str(info.value)
        assert "docker compose up" in str(info.value)


@pytest.mark.parametrize(
    "exc",
    [
        requests.exceptions.InvalidSchema("No connection adapters were found for 'localhost:8000'"),
        requests.exceptions.InvalidURL("Invalid URL 'http:///health': No host supplied"),
        requests.RequestException("anything else"),
    ],
)
def test_invalid_api_url_raises_api_unavailable_naming_the_url(exc):
    client = ApiClient("localhost:8000", session=FakeSession.failing(exc))
    for call in (client.health, lambda: client.compare("title", 3), lambda: client.similar("t", 1)):
        with pytest.raises(ApiUnavailableError) as info:
            call()
        assert "localhost:8000" in str(info.value)
        assert "make serve" in str(info.value)
        assert "docker compose up" in str(info.value)


def test_404_becomes_api_error_with_its_detail():
    session = FakeSession({("POST", "/similar"): FakeResponse(404, {"detail": "unknown model"})})
    with pytest.raises(ApiError) as info:
        _client(session).similar("title", 1)
    assert info.value.status_code == 404
    assert info.value.detail == "unknown model"


def test_422_list_detail_is_flattened_into_readable_text():
    detail = [
        {"loc": ["body", "title"], "msg": "String should have at least 3 characters", "type": "x"}
    ]
    session = FakeSession({("POST", "/predict/compare"): FakeResponse(422, {"detail": detail})})
    with pytest.raises(ApiError) as info:
        _client(session).compare("ab", 5)
    assert info.value.status_code == 422
    assert info.value.detail == "title: String should have at least 3 characters"


def test_503_becomes_api_error_with_its_detail():
    session = FakeSession(
        {("POST", "/similar"): FakeResponse(503, {"detail": "similarity index unavailable"})}
    )
    with pytest.raises(ApiError) as info:
        _client(session).similar("title", 1)
    assert info.value.status_code == 503
    assert info.value.detail == "similarity index unavailable"


def test_error_without_json_body_still_has_a_readable_detail():
    session = FakeSession({("GET", "/health"): FakeResponse(500, text="Internal Server Error")})
    with pytest.raises(ApiError) as info:
        _client(session).health()
    assert info.value.status_code == 500
    assert info.value.detail


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(200, text="<html>not json</html>"),
        FakeResponse(200, {"unexpected": True}),
        FakeResponse(200, {"predictions": [{"model": "x"}]}),
    ],
)
def test_unexpected_payload_becomes_api_error(response):
    session = FakeSession({("POST", "/predict/compare"): response})
    with pytest.raises(ApiError) as info:
        _client(session).compare("title", 3)
    assert info.value.status_code == 200
    assert info.value.detail == "réponse inattendue de l'API"


# --- client_from_env and order_for_display -------------------------------------------------------


def test_client_from_env_defaults_to_localhost(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    assert client_from_env().base_url == "http://localhost:8000"


def test_client_from_env_reads_api_url_and_strips_the_trailing_slash(monkeypatch):
    monkeypatch.setenv("API_URL", "http://api:8000/")
    session = FakeSession.healthy()
    client = client_from_env(session=session)
    assert client.base_url == "http://api:8000"
    client.health()
    assert session.calls[0].url == "http://api:8000/health"


def _suggestion(name: str) -> ModelSuggestion:
    return ModelSuggestion(name, [], 1.0)


def test_order_for_display_puts_the_recommended_model_first():
    names = ["tfidf_linear", "minilm_linear", "naive", "distilbert"]
    ordered = order_for_display([_suggestion(n) for n in names], recommended="minilm_linear")
    assert [s.model for s in ordered] == ["minilm_linear", "tfidf_linear", "naive", "distilbert"]


def test_order_for_display_keeps_api_order_when_recommended_is_absent():
    names = ["tfidf_linear", "naive"]
    ordered = order_for_display([_suggestion(n) for n in names], recommended="minilm_linear")
    assert [s.model for s in ordered] == names
