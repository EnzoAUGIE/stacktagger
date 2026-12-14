"""Strict startup of the API (T26, Render): an incomplete deployment must fail loudly.

Seam: ``create_app(..., require_healthy=True)`` run through the ``TestClient`` lifespan.
"""

from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from stacktagger.api.dependencies import ServingConfig, TaggingService
from stacktagger.api.main import create_app
from stacktagger.config import load_config
from stacktagger.models.base import save_labels_and_thresholds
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


def _minilm_artefact_without_onnx(directory) -> None:
    """A ``minilm_linear`` artefact as published before T26: tokenizer only, no ``onnx/``."""
    (directory / "encoder").mkdir(parents=True)
    (directory / "encoder" / "tokenizer.json").write_text("{}", encoding="utf-8")
    save_labels_and_thresholds(directory, ["python", "java"], np.array([0.5, 0.5]))
    head = OneVsRestClassifier(LogisticRegression()).fit(np.eye(2), np.eye(2, dtype=int))
    joblib.dump(head, directory / "head.joblib")
    params = {"batch_size": 2, "normalize_embeddings": True, "encoder": "fake"}
    payload = {"params": params, "seed": 0, "best": {}, "results": []}
    (directory / "minilm.json").write_text(json.dumps(payload), encoding="utf-8")


def test_strict_startup_refuses_a_revision_without_the_onnx_encoder(tmp_project, monkeypatch):
    """Depends on the onnx lot of T26 (backend from the environment and ``OnnxEncoder``)."""
    monkeypatch.setenv("STACKTAGGER_ENCODER_BACKEND", "onnx")
    cfg = load_config(tmp_project.root / "configs" / "config.yaml")
    _minilm_artefact_without_onnx(cfg.paths.models_dir / "minilm_linear")
    serving = ServingConfig(
        models=["minilm_linear"],
        default_model="minilm_linear",
        similarity=False,
        host="127.0.0.1",
        port=8000,
        log_level="INFO",
        max_upload_bytes=1000,
        max_batch_titles=10,
        batch_chunk_size=64,
    )
    app = create_app(TaggingService.from_config(cfg, serving), require_healthy=True)

    refused = pytest.raises(RuntimeError, match="'minilm_linear': 'artefact introuvable'")
    with refused, TestClient(app):
        pass
