"""T10 API edge cases at the HTTP seam (QA): unicode bounds, bounded k, logged error statuses.

Seam: ``create_app(service)`` + ``TestClient``, with the fake service of ``test_api``.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from stacktagger.api.main import create_app
from tests.integration.test_api import INDEXED, TITLE, _service


@pytest.fixture
def client(tmp_path) -> TestClient:
    return TestClient(create_app(_service(tmp_path)))


# --- title bounds are counted in characters, not bytes ----------------------------------------


def test_a_300_character_non_ascii_title_is_accepted(client):
    title = "é" * 300  # 600 bytes in UTF-8, still 300 characters
    response = client.post("/predict", json={"title": title, "model": "naive"})
    assert response.status_code == 200


def test_a_301_character_non_ascii_title_is_422(client):
    response = client.post("/predict", json={"title": "é" * 301})
    assert response.status_code == 422


def test_emoji_and_cjk_titles_are_served(client):
    response = client.post("/predict", json={"title": "如何在 Python 中排序 🐍", "top_k": 2})
    assert response.status_code == 200
    assert len(response.json()["tags"]) == 2


def test_the_title_is_stripped_before_reaching_the_model(client, caplog):
    with caplog.at_level(logging.INFO):
        client.post("/predict", json={"title": f"   {TITLE}   ", "model": "naive"})
    [record] = [r for r in caplog.records if getattr(r, "event", None) == "prediction"]
    assert record.title == TITLE


# --- request body edge cases ------------------------------------------------------------------


def test_explicit_null_model_uses_the_default_model(client):
    response = client.post("/predict", json={"title": TITLE, "model": None})
    assert response.status_code == 200
    assert response.json()["model"] == "minilm_linear"


def test_a_body_that_is_not_json_is_422(client):
    response = client.post(
        "/predict", content=b"not json", headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422


@pytest.mark.parametrize("top_k", [0, -1])
def test_non_positive_top_k_is_422_on_predict_and_compare(client, top_k):
    assert client.post("/predict", json={"title": TITLE, "top_k": top_k}).status_code == 422
    assert client.post("/predict/compare", json={"title": TITLE, "top_k": top_k}).status_code == 422


@pytest.mark.parametrize("k", [0, -3])
def test_non_positive_k_is_422_on_similar(client, k):
    assert client.post("/similar", json={"title": TITLE, "k": k}).status_code == 422


def test_k_larger_than_the_index_returns_every_indexed_question_once(client):
    response = client.post("/similar", json={"title": "django list", "k": 10_000})
    assert response.status_code == 200
    post_ids = [r["post_id"] for r in response.json()["results"]]
    assert sorted(post_ids) == [10, 20, 30, 40]
    assert len(post_ids) == len(INDEXED)
    scores = [r["score"] for r in response.json()["results"]]
    assert scores == sorted(scores, reverse=True)


# --- Degraded mode ----------------------------------------------------------------------------


def test_compare_in_degraded_mode_skips_the_unavailable_models(tmp_path):
    client = TestClient(create_app(_service(tmp_path, minilm=False, distilbert=False)))
    response = client.post("/predict/compare", json={"title": TITLE, "top_k": 1})
    assert response.status_code == 200
    assert [p["model"] for p in response.json()["predictions"]] == ["tfidf_linear", "naive"]


def test_error_details_are_plain_strings(tmp_path):
    client = TestClient(create_app(_service(tmp_path, distilbert=False, index=False)))
    for response in (
        client.post("/predict", json={"title": TITLE, "model": "nope"}),
        client.post("/predict", json={"title": TITLE, "model": "distilbert"}),
        client.post("/similar", json={"title": TITLE}),
    ):
        assert isinstance(response.json()["detail"], str)
        assert response.json()["detail"]


# --- every request is logged, errors included -------------------------------------------------


@pytest.mark.parametrize(
    ("path", "body", "status"),
    [
        ("/predict", {"title": TITLE, "model": "nope"}, 404),
        ("/predict", {"title": "ab"}, 422),
        ("/predict", {"title": TITLE, "model": "distilbert"}, 503),
        ("/similar", {"title": TITLE}, 503),
    ],
)
def test_error_responses_are_logged_with_their_status_code(tmp_path, caplog, path, body, status):
    client = TestClient(create_app(_service(tmp_path, distilbert=False, index=False)))
    with caplog.at_level(logging.INFO):
        assert client.post(path, json=body).status_code == status
    requests = [r for r in caplog.records if getattr(r, "event", None) == "request"]
    assert requests[-1].path == path
    assert requests[-1].method == "POST"
    assert requests[-1].status_code == status
    assert requests[-1].duration_ms >= 0
