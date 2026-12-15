"""The fake artefacts of the CI smoke test (T26) load into a healthy, strict-startup service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from stacktagger.api.dependencies import TaggingService, load_serving_config
from stacktagger.api.main import create_app
from stacktagger.config import load_config
from tests.conftest import REPO_ROOT
from tests.fixtures.build_smoke_models import build_smoke_models


@pytest.mark.parametrize(
    ("enable_tfidf", "served"),
    [
        ("0", ["minilm_linear", "naive"]),
        ("1", ["minilm_linear", "tfidf_linear", "naive"]),
    ],
)
def test_smoke_models_make_the_render_service_healthy(
    tmp_project, monkeypatch, enable_tfidf, served
):
    monkeypatch.setenv("STACKTAGGER_ENCODER_BACKEND", "onnx")
    monkeypatch.setenv("STACKTAGGER_ENABLE_TFIDF", enable_tfidf)
    cfg = load_config(tmp_project.root / "configs" / "config.yaml")
    cfg.paths.serving.write_text(
        (REPO_ROOT / "deploy" / "render" / "serving.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    build_smoke_models(cfg.paths.models_dir, cfg)
    service = TaggingService.from_config(cfg, load_serving_config(cfg))

    with TestClient(create_app(service, require_healthy=True)) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["similarity_available"] is True
        assert health["models_loaded"] == served
        body = {"title": "How to fix a jquery error", "top_k": 3}
        assert client.post("/predict", json=body).status_code == 200
        compared = client.post("/predict/compare", json=body).json()["predictions"]
        assert [p["model"] for p in compared] == served
        assert client.post("/similar", json={"title": body["title"]}).status_code == 200
