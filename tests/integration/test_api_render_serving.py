"""Enzo's two T26 decisions, seen through HTTP with the repository ``serving.yaml`` files.

Render serves ``minilm_linear`` and ``naive`` with at most 100 titles per batch; the local file
keeps 1000. The artefacts are the fake ones of the CI smoke test (ONNX backend, no torch).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from stacktagger.api.dependencies import TaggingService, load_serving_config
from stacktagger.api.main import create_app
from stacktagger.config import load_config
from tests.conftest import REPO_ROOT
from tests.fixtures.build_smoke_models import build_smoke_models

RENDER = "deploy/render/serving.yaml"
LOCAL = "configs/serving.yaml"
LONG_TITLE = ("How to fix a jquery error " * 20)[:300]


@pytest.fixture
def client_for(tmp_project, monkeypatch):
    """A client of the service built from one of the repository ``serving.yaml`` files."""
    monkeypatch.setenv("STACKTAGGER_ENCODER_BACKEND", "onnx")
    monkeypatch.delenv("STACKTAGGER_ENABLE_TFIDF", raising=False)
    monkeypatch.delenv("STACKTAGGER_MAX_BATCH_TITLES", raising=False)
    cfg = load_config(tmp_project.root / "configs" / "config.yaml")
    build_smoke_models(cfg.paths.models_dir, cfg)

    def _client(serving: str, **env: str) -> TestClient:
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        text = (REPO_ROOT / serving).read_text(encoding="utf-8")
        cfg.paths.serving.write_text(text, encoding="utf-8")
        service = TaggingService.from_config(cfg, load_serving_config(cfg))
        return TestClient(create_app(service))

    return _client


def _batch(client: TestClient, route: str, titles: list[str]):
    if route == "/predict/batch":
        return client.post(route, json={"titles": titles})
    content = ("\n".join(titles) + "\n").encode()
    return client.post(route, files={"file": ("titles.txt", content, "text/plain")})


@pytest.mark.parametrize("route", ["/predict/batch", "/predict/file"])
@pytest.mark.parametrize(("serving", "limit"), [(RENDER, 100), (LOCAL, 1000)])
def test_a_batch_of_long_titles_is_accepted_up_to_the_limit(client_for, serving, limit, route):
    with client_for(serving) as client:
        accepted = _batch(client, route, [LONG_TITLE] * limit)
        assert accepted.status_code == 200
        assert accepted.json()["n_titles"] == limit
        assert len(accepted.json()["predictions"]) == limit

        refused = _batch(client, route, [LONG_TITLE] * (limit + 1))
        assert refused.status_code == 413
        assert f"Trop de titres : {limit} au maximum par lot" in refused.json()["detail"]
        assert "Traceback" not in refused.text


@pytest.mark.parametrize("route", ["/predict/batch", "/predict/file"])
def test_the_environment_changes_the_limit_of_both_batch_routes(client_for, route):
    with client_for(RENDER, STACKTAGGER_MAX_BATCH_TITLES="2") as client:
        assert _batch(client, route, [LONG_TITLE] * 2).status_code == 200
        assert _batch(client, route, [LONG_TITLE] * 3).status_code == 413


def test_render_does_not_serve_tfidf_linear_by_default(client_for):
    body = {"title": "How to fix a jquery error", "top_k": 3}
    with client_for(RENDER) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["models_loaded"] == ["minilm_linear", "naive"]
        assert client.post("/predict", json=body).json()["model"] == "minilm_linear"
        compared = client.post("/predict/compare", json=body).json()["predictions"]
        assert [p["model"] for p in compared] == ["minilm_linear", "naive"]
        assert client.post("/predict", json={**body, "model": "tfidf_linear"}).status_code == 404


def test_render_serves_tfidf_linear_when_the_variable_enables_it(client_for):
    body = {"title": "How to fix a jquery error", "model": "tfidf_linear"}
    with client_for(RENDER, STACKTAGGER_ENABLE_TFIDF="1") as client:
        assert client.get("/health").json()["status"] == "ok"
        response = client.post("/predict", json=body)
        assert response.status_code == 200
        assert response.json()["model"] == "tfidf_linear"
