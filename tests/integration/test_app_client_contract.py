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


def test_predict_file_uploads_a_csv_and_matches_the_api_contract(tmp_path):
    client = _client(_service(tmp_path))
    content = b"title\nHow to call a python script from c#\nWhy is my jquery loop slow\n"

    batch = client.predict_file("titles.csv", content, model="tfidf_linear", top_k=3)

    assert batch.model == "tfidf_linear" and batch.n_titles == 2
    assert [p.index for p in batch.predictions] == [0, 1]
    assert batch.predictions[0].title == "How to call a python script from c#"
    assert all(len(p.tags) == 3 for p in batch.predictions)
    assert batch.latency_ms >= 0


def test_predict_file_errors_of_the_real_api_are_readable(tmp_path):
    client = _client(_service(tmp_path))
    with pytest.raises(ApiError) as unsupported:
        client.predict_file("titles.json", b"[]", model=None, top_k=3)
    assert unsupported.value.status_code == 415
    with pytest.raises(ApiError) as invalid:
        client.predict_file("titles.txt", b"ab\n", model=None, top_k=3)
    assert invalid.value.status_code == 422 and "ligne" in invalid.value.detail
    with pytest.raises(ApiError) as unknown:
        client.predict_file("titles.txt", b"some title", model="gpt-5", top_k=3)
    assert unknown.value.status_code == 404


def test_example_csv_is_accepted_by_the_real_api(tmp_path):
    client = _client(_service(tmp_path))
    from stacktagger.app_client import example_csv

    batch = client.predict_file(
        "example.csv", example_csv(["How to sort?", "Why, oh why?"]).encode(), model=None, top_k=2
    )
    assert batch.n_titles == 2
