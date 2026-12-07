"""Contract test: the demo client parses what the real FastAPI app returns (fake models).

Seam: ``ApiClient`` over ``TestClient(create_app(service))`` used as the session.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from stacktagger.api.main import create_app
from stacktagger.app_client import ApiClient, ApiError, order_for_display
from tests.integration.test_api import TITLE, _service

# The client always passes timeout= (contract); Starlette's TestClient ignores it and warns.
pytestmark = pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")


def _client(service) -> ApiClient:
    return ApiClient("http://testserver", session=TestClient(create_app(service)))


def test_health_compare_and_similar_match_the_api_contract(tmp_path):
    client = _client(_service(tmp_path))

    health = client.health()
    assert health.status == "ok"
    assert health.default_model == "minilm_linear"

    suggestions = client.compare(TITLE, top_k=3)
    assert {s.model for s in suggestions} == {
        "minilm_linear",
        "tfidf_linear",
        "distilbert",
        "naive",
    }
    assert all(len(s.tags) == 3 for s in suggestions)
    assert order_for_display(suggestions, health.default_model)[0].model == "minilm_linear"

    similar = client.similar("jquery loop", k=2)
    assert len(similar) == 2
    assert similar[0].url == f"https://stackoverflow.com/q/{similar[0].post_id}"


def test_degraded_health_and_similar_503_are_reported(tmp_path):
    client = _client(_service(tmp_path, distilbert=False, index=False))

    health = client.health()
    assert health.degraded is True
    assert "distilbert" in health.models_unavailable
    assert health.similarity_available is False

    with pytest.raises(ApiError) as info:
        client.similar("jquery loop", k=2)
    assert info.value.status_code == 503
    assert info.value.detail


def test_short_title_is_a_readable_422(tmp_path):
    with pytest.raises(ApiError) as info:
        _client(_service(tmp_path)).compare("ab", top_k=3)
    assert info.value.status_code == 422
    assert "title" in info.value.detail
