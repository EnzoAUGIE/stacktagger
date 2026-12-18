"""Global threshold (issue #42) on every prediction route, driven through HTTP with fake models.

Seam: ``create_app(service)`` + ``TestClient``. ``tfidf_linear`` is a constant model: scores
0.4, 0.3, 0.2, 0.1, 0.05 for ``c#, python, jquery, java, php`` and calibrated thresholds 0.25.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from stacktagger.api.dependencies import TaggingService
from stacktagger.api.main import create_app
from stacktagger.api.uploads import UploadLimits
from tests.fixtures.fake_models import ConstantModel

LABELS = ["c#", "python", "jquery", "java", "php"]
TITLE = "How to call python from c#"
CALIBRATED = [True, True, False, False, False]


def _constant() -> ConstantModel:
    model = ConstantModel(LABELS, {}, 0)
    model.frequencies = np.array([0.4, 0.3, 0.2, 0.1, 0.05])
    model.thresholds = np.full(len(LABELS), 0.25)
    return model


@pytest.fixture
def client(tmp_path) -> TestClient:
    service = TaggingService(
        {"tfidf_linear": _constant()},
        {},
        default_model="tfidf_linear",
        served=["tfidf_linear"],
        index=None,
        models_dir=tmp_path / "models",
        metrics_dir=tmp_path / "reports" / "metrics",
        default_k=2,
        limits=UploadLimits(max_bytes=1_000, max_titles=4),
        similarity_enabled=False,
    )
    return TestClient(create_app(service))


def _above(tags: list[dict]) -> list[bool]:
    return [t["above_threshold"] for t in tags]


def _upload(client, **form):
    return client.post(
        "/predict/file",
        files={"file": ("t.txt", "some title", "text/plain")},
        data={"top_k": "5", **form},
    )


def test_without_threshold_the_calibrated_thresholds_are_used(client):
    body = client.post("/predict", json={"title": TITLE, "top_k": 5}).json()
    assert body["threshold_mode"] == "calibrated" and body["threshold_used"] is None
    assert _above(body["tags"]) == CALIBRATED


def test_predict_global_threshold_replaces_the_calibrated_ones(client):
    body = client.post("/predict", json={"title": TITLE, "top_k": 5, "threshold": 0.15}).json()
    assert body["threshold_mode"] == "global" and body["threshold_used"] == 0.15
    assert _above(body["tags"]) == [True, True, True, False, False]
    high = client.post("/predict", json={"title": TITLE, "top_k": 5, "threshold": 0.9}).json()
    assert _above(high["tags"]) == [False] * 5


def test_global_threshold_is_inclusive_like_the_calibrated_one(client):
    body = client.post("/predict", json={"title": TITLE, "top_k": 5, "threshold": 0.3}).json()
    assert _above(body["tags"]) == [True, True, False, False, False]


def test_scores_and_ranking_do_not_depend_on_the_threshold(client):
    plain = client.post("/predict", json={"title": TITLE, "top_k": 5}).json()["tags"]
    tuned = client.post("/predict", json={"title": TITLE, "top_k": 5, "threshold": 0.05}).json()
    assert [(t["tag"], t["score"]) for t in tuned["tags"]] == [
        (t["tag"], t["score"]) for t in plain
    ]


def test_batch_global_threshold(client):
    body = client.post(
        "/predict/batch", json={"titles": [TITLE, "another title"], "top_k": 5, "threshold": 0.15}
    ).json()
    assert body["threshold_mode"] == "global" and body["threshold_used"] == 0.15
    assert [_above(p["tags"]) for p in body["predictions"]] == [
        [True, True, True, False, False]
    ] * 2


def test_compare_global_threshold_reaches_every_model(client):
    body = client.post(
        "/predict/compare", json={"title": TITLE, "top_k": 5, "threshold": 0.15}
    ).json()
    assert body["predictions"]
    for prediction in body["predictions"]:
        assert prediction["threshold_mode"] == "global" and prediction["threshold_used"] == 0.15
        assert _above(prediction["tags"]) == [True, True, True, False, False]


def test_compare_without_threshold_stays_calibrated(client):
    body = client.post("/predict/compare", json={"title": TITLE, "top_k": 5}).json()
    assert [p["threshold_mode"] for p in body["predictions"]] == ["calibrated"]
    assert _above(body["predictions"][0]["tags"]) == CALIBRATED


def test_file_global_threshold_form_field(client):
    body = _upload(client, threshold="0.15").json()
    assert body["threshold_mode"] == "global" and body["threshold_used"] == 0.15
    assert _above(body["predictions"][0]["tags"]) == [True, True, True, False, False]


def test_file_without_threshold_stays_calibrated(client):
    body = _upload(client).json()
    assert body["threshold_mode"] == "calibrated" and body["threshold_used"] is None
    assert _above(body["predictions"][0]["tags"]) == CALIBRATED


@pytest.mark.parametrize("value", [0, 1, -0.1, 1.5, "abc", None])
@pytest.mark.parametrize("route", ["/predict", "/predict/batch", "/predict/compare"])
def test_json_routes_reject_an_invalid_threshold_with_422(client, route, value):
    body = {"titles": [TITLE]} if route == "/predict/batch" else {"title": TITLE}
    if value is not None:
        body["threshold"] = value
    response = client.post(route, json=body)
    assert response.status_code == (200 if value is None else 422)


@pytest.mark.parametrize("value", ["0", "1", "-0.1", "1.5", "abc", "nan"])
def test_file_route_rejects_an_invalid_threshold_with_422(client, value):
    assert _upload(client, threshold=value).status_code == 422
