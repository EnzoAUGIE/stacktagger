"""Strict startup of the API (T26, Render): an incomplete deployment must fail loudly.

Seam: ``create_app(..., require_healthy=True)`` run through the ``TestClient`` lifespan.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from stacktagger.api.main import create_app
from tests.integration.test_api import _service


def test_strict_startup_of_a_healthy_service_serves(tmp_path):
    with TestClient(create_app(_service(tmp_path), require_healthy=True)) as client:
        assert client.get("/health").json()["status"] == "ok"


def test_strict_startup_of_a_degraded_service_fails_with_the_reasons(tmp_path, caplog):
    app = create_app(_service(tmp_path, distilbert=False, index=False), require_healthy=True)

    with (
        caplog.at_level(logging.ERROR, logger="stacktagger.api.main"),
        pytest.raises(RuntimeError) as info,
        TestClient(app),
    ):
        pass

    message = str(info.value)
    assert message.startswith("Démarrage refusé")
    assert "distilbert" in message  # models_unavailable
    assert "index de similarité" in message  # why the similarity search is unavailable
    assert "STACKTAGGER_MODELS_REVISION" in message and "ONNX" in message
    assert message in [record.getMessage() for record in caplog.records]


def test_default_startup_of_a_degraded_service_still_serves(tmp_path):
    with TestClient(create_app(_service(tmp_path, distilbert=False))) as client:
        assert client.get("/health").json()["status"] == "degraded"
