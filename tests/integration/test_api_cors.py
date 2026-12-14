"""CORS (T24): off by default, limited to the configured origins when set."""

from __future__ import annotations

from fastapi.testclient import TestClient

from stacktagger.api.main import create_app
from tests.integration.test_api import _service

ORIGIN = "https://enzoaugie-stacktagger.hf.space"


def _preflight(client: TestClient, origin: str):
    return client.options(
        "/predict",
        headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
    )


def test_no_origin_configured_means_no_cors_header(tmp_path):
    with TestClient(create_app(_service(tmp_path))) as client:
        response = client.get("/health", headers={"Origin": ORIGIN})
        assert "access-control-allow-origin" not in response.headers
        assert "access-control-allow-origin" not in _preflight(client, ORIGIN).headers


def test_configured_origin_is_allowed_and_another_is_refused(tmp_path):
    with TestClient(create_app(_service(tmp_path), cors_origins=[ORIGIN])) as client:
        ok = _preflight(client, ORIGIN)
        assert ok.status_code == 200
        assert ok.headers["access-control-allow-origin"] == ORIGIN
        assert "access-control-allow-credentials" not in ok.headers
        other = _preflight(client, "https://evil.example")
        assert other.status_code == 400
        assert "access-control-allow-origin" not in other.headers
        simple = client.get("/health", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in simple.headers
