"""T10 FastAPI application (PRD §8), driven through HTTP with fake models (no torch).

Seam: ``create_app(service)`` + ``TestClient``.
"""

from __future__ import annotations

import io
import json
import logging
import runpy
import shutil
import socket
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
import uvicorn
import yaml
from fastapi.testclient import TestClient

from stacktagger.api import logging as api_logging
from stacktagger.api import main as api_main
from stacktagger.api.dependencies import TaggingService
from stacktagger.api.main import create_app
from stacktagger.api.uploads import UploadLimits
from stacktagger.search.similarity import SimilarityIndex
from tests.fixtures.fake_encoder import FakeEncoder
from tests.fixtures.fake_models import ConstantModel, KeywordModel

REPO_ROOT = Path(__file__).resolve().parents[2]
LABELS = ["c#", "python", "jquery", "java", "php"]
INDEXED = ["django list", "jquery loop", "malloc error", "how to fix c# error"]
TITLE = "How to call python from c#"


def _constant() -> ConstantModel:
    model = ConstantModel(LABELS, {}, 0)
    model.frequencies = np.array([0.4, 0.3, 0.2, 0.1, 0.05])
    model.thresholds = np.full(len(LABELS), 0.25)
    return model


def _index() -> SimilarityIndex:
    encoder = FakeEncoder()
    return SimilarityIndex(
        encoder.encode(INDEXED),
        [10, 20, 30, 40],
        INDEXED,
        [("python", "django"), ("jquery",), ("c",), ("c#",)],
        encoder=encoder,
        encoder_name="fake",
    )


def _service(tmp_path: Path, *, minilm: bool = True, distilbert: bool = True, index: bool = True):
    models = {"tfidf_linear": _constant(), "naive": KeywordModel(LABELS, {}, 0)}
    if minilm:
        models = {"minilm_linear": KeywordModel(LABELS, {}, 0), **models}
    unavailable = {} if distilbert else {"distilbert": "models/distilbert not found"}
    if distilbert:
        models["distilbert"] = _constant()
    if not minilm:
        unavailable["minilm_linear"] = "models/minilm_linear not found"
    return TaggingService(
        models,
        unavailable,
        default_model="minilm_linear",
        served=["minilm_linear", "tfidf_linear", "distilbert", "naive"],
        index=_index() if index else None,
        models_dir=tmp_path / "models",
        metrics_dir=tmp_path / "reports" / "metrics",
        default_k=2,
        limits=UploadLimits(max_bytes=2_000_000, max_titles=1000),
    )


@pytest.fixture
def client(tmp_path) -> TestClient:
    return TestClient(create_app(_service(tmp_path)))


# --- /health and /models -------------------------------------------------------------------------


def test_health_is_ok_when_every_served_model_and_the_index_are_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["default_model"] == "minilm_linear"
    assert body["models_loaded"] == ["minilm_linear", "tfidf_linear", "distilbert", "naive"]
    assert body["models_unavailable"] == {}
    assert body["similarity_available"] is True


def test_health_reports_degraded_mode_with_status_200(tmp_path):
    client = TestClient(create_app(_service(tmp_path, distilbert=False)))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert "distilbert" in response.json()["models_unavailable"]


def test_models_lists_every_served_model(client):
    response = client.get("/models")
    assert response.status_code == 200
    names = [m["name"] for m in response.json()]
    assert names == ["minilm_linear", "tfidf_linear", "distilbert", "naive"]
    assert set(response.json()[0]) == {"name", "loaded", "version", "size_mb", "test_metrics"}


# --- /predict ------------------------------------------------------------------------------------


def test_predict_returns_the_suggestion_schema(client):
    response = client.post("/predict", json={"title": TITLE, "model": "tfidf_linear", "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"model", "tags", "latency_ms", "threshold_mode", "threshold_used"}
    assert body["threshold_mode"] == "calibrated" and body["threshold_used"] is None
    assert body["model"] == "tfidf_linear"
    assert [t["tag"] for t in body["tags"]] == ["c#", "python", "jquery"]
    assert [t["above_threshold"] for t in body["tags"]] == [True, True, False]
    assert set(body["tags"][0]) == {"tag", "score", "above_threshold"}


def test_predict_without_model_uses_minilm_linear(client):
    response = client.post("/predict", json={"title": TITLE})
    assert response.json()["model"] == "minilm_linear"
    assert len(response.json()["tags"]) == 5


def test_predict_without_model_falls_back_when_minilm_linear_is_absent(tmp_path):
    client = TestClient(create_app(_service(tmp_path, minilm=False)))
    assert client.post("/predict", json={"title": TITLE}).json()["model"] == "tfidf_linear"


def test_unknown_model_is_404_with_the_valid_names(client):
    response = client.post("/predict", json={"title": TITLE, "model": "gpt-5"})
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert "gpt-5" in detail
    for name in ("naive", "tfidf_linear", "minilm_linear", "distilbert"):
        assert name in detail


def test_declared_but_unloaded_model_is_503(tmp_path):
    client = TestClient(create_app(_service(tmp_path, distilbert=False)))
    response = client.post("/predict", json={"title": TITLE, "model": "distilbert"})
    assert response.status_code == 503
    assert "not found" in response.json()["detail"]


def test_registry_model_not_enabled_in_serving_yaml_is_404(tmp_path):
    service = _service(tmp_path)
    service.served.remove("naive")
    del service.models["naive"]
    client = TestClient(create_app(service))
    response = client.post("/predict", json={"title": TITLE, "model": "naive"})
    assert response.status_code == 404
    assert "naive" in response.json()["detail"]


@pytest.mark.parametrize("title", ["ab", "x" * 301, "    "])
def test_invalid_title_is_422(client, title):
    assert client.post("/predict", json={"title": title}).status_code == 422
    assert client.post("/predict/compare", json={"title": title}).status_code == 422
    assert client.post("/similar", json={"title": title}).status_code == 422


def test_predict_logs_a_prediction_event(client, caplog):
    with caplog.at_level(logging.INFO):
        client.post("/predict", json={"title": TITLE, "model": "naive"})
    [record] = [r for r in caplog.records if getattr(r, "event", None) == "prediction"]
    assert record.model == "naive"
    assert record.tags
    assert record.latency_ms >= 0
    requests = [r for r in caplog.records if getattr(r, "event", None) == "request"]
    assert requests[-1].path == "/predict"
    assert requests[-1].status_code == 200


# --- /predict/compare and /similar ---------------------------------------------------------------


def test_compare_returns_every_loaded_model(client):
    response = client.post("/predict/compare", json={"title": TITLE, "top_k": 2})
    assert response.status_code == 200
    models = [p["model"] for p in response.json()["predictions"]]
    assert models == ["minilm_linear", "tfidf_linear", "distilbert", "naive"]


def test_similar_returns_the_closest_questions(client):
    response = client.post("/similar", json={"title": "django list"})
    assert response.status_code == 200
    body = response.json()
    assert len(body["results"]) == 2  # default_k
    assert body["results"][0] == {
        "post_id": 10,
        "title": "django list",
        "tags": ["python", "django"],
        "score": pytest.approx(1.0, abs=1e-5),
    }
    assert body["latency_ms"] >= 0
    assert len(client.post("/similar", json={"title": "django", "k": 3}).json()["results"]) == 3


def test_similar_without_index_is_503(tmp_path):
    client = TestClient(create_app(_service(tmp_path, index=False)))
    assert client.post("/similar", json={"title": "django list"}).status_code == 503


# --- MiniLM encoder loaded at startup -----------------------------------------------------------


class _BrokenEncoder(FakeEncoder):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def encode(self, texts: list[str]) -> np.ndarray:
        raise self.error


def _service_with_encoder(tmp_path: Path, encoder: FakeEncoder) -> TaggingService:
    service = _service(tmp_path)
    service.models["minilm_linear"].encoder = encoder
    service.index = SimilarityIndex(
        FakeEncoder().encode(INDEXED),  # another instance: `encoder` sees no call before startup
        [10, 20, 30, 40],
        INDEXED,
        [("python",), ("jquery",), ("c",), ("c#",)],
        encoder=encoder,
        encoder_name="fake",
    )
    return service


def test_the_minilm_encoder_is_loaded_at_startup_before_the_first_request(tmp_path):
    encoder = FakeEncoder()
    app = create_app(_service_with_encoder(tmp_path, encoder))

    with TestClient(app) as client:
        assert len(encoder.calls) == 1  # startup, no request yet
        client.post("/similar", json={"title": "django list"})
        assert len(encoder.calls) == 2


def test_an_encoder_that_fails_at_startup_degrades_minilm_and_similarity(tmp_path, caplog):
    secret = f"{tmp_path}/models/minilm_linear/encoder/model.safetensors"
    service = _service_with_encoder(tmp_path, _BrokenEncoder(OSError(f"cannot read {secret}")))

    with caplog.at_level(logging.INFO), TestClient(create_app(service)) as client:
        health = client.get("/health")
        predict = client.post("/predict", json={"title": TITLE})
        minilm = client.post("/predict", json={"title": TITLE, "model": "minilm_linear"})
        similar = client.post("/similar", json={"title": "django list"})

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["models_unavailable"] == {
        "minilm_linear": "échec du chargement de l'encodeur"
    }
    assert health.json()["similarity_available"] is False
    assert predict.json()["model"] == "tfidf_linear"
    assert minilm.status_code == 503
    assert similar.status_code == 503
    for response in (health, minilm, similar):
        assert str(tmp_path) not in response.text
    assert secret in caplog.text


# --- OpenAPI -------------------------------------------------------------------------------------


def test_docs_and_openapi_list_the_five_routes(client):
    assert client.get("/docs").status_code == 200
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert {"/health", "/models", "/predict", "/predict/compare", "/similar"} <= set(
        response.json()["paths"]
    )


# --- startup from the configuration and main() ---------------------------------------------------


@pytest.fixture
def configured_project(tmp_project, monkeypatch):
    """``tmp_project`` with a ``serving.yaml`` (nothing trained) selected via the env var."""
    shutil.copy(REPO_ROOT / "configs" / "serving.yaml", tmp_project.paths.serving)
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(tmp_project.root / "configs" / "config.yaml"))
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield tmp_project
    root.handlers[:] = handlers
    root.setLevel(level)


def test_app_starts_in_degraded_mode_when_nothing_is_trained(configured_project):
    with TestClient(create_app()) as client:
        body = client.get("/health").json()
        assert body["status"] == "degraded"
        assert body["models_loaded"] == []
        assert set(body["models_unavailable"]) == {
            "minilm_linear",
            "tfidf_linear",
            "distilbert",
            "naive",
        }
        assert client.post("/predict", json={"title": TITLE}).status_code == 503


def test_main_runs_uvicorn_with_the_host_and_port_of_serving_yaml(configured_project, monkeypatch):
    calls = []
    monkeypatch.setattr(api_main.uvicorn, "run", lambda app, **kw: calls.append((app, kw)))
    serving = yaml.safe_load(configured_project.paths.serving.read_text(encoding="utf-8"))

    assert api_main.main() == 0

    [(app, kwargs)] = calls
    assert app.title == "StackTagger API"
    assert kwargs["host"] == serving["host"]
    assert kwargs["port"] == serving["port"]


def test_main_hands_logging_to_our_json_config_without_uvicorn_access_log(
    configured_project, monkeypatch
):
    calls = []
    monkeypatch.setattr(api_main.uvicorn, "run", lambda app, **kw: calls.append(kw))

    api_main.main()

    [kwargs] = calls
    assert kwargs["log_config"] is None  # no text handlers from uvicorn's default config
    assert kwargs["access_log"] is False  # the middleware already logs the `request` event


@pytest.fixture
def restore_uvicorn_loggers():
    loggers = [logging.getLogger(name) for name in ("uvicorn", "uvicorn.error", "uvicorn.access")]
    saved = [(lg, list(lg.handlers), lg.propagate, lg.disabled, lg.level) for lg in loggers]
    yield
    for lg, handlers, propagate, disabled, level in saved:
        lg.handlers[:] = handlers
        lg.propagate, lg.disabled = propagate, disabled
        lg.setLevel(level)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_a_real_server_logs_exactly_one_event_per_request(
    configured_project, restore_uvicorn_loggers, monkeypatch
):
    """uvicorn ``configure_logging`` (access_log=False), then our lifespan, then real requests."""
    stream = io.StringIO()
    monkeypatch.setattr(api_logging.sys, "stderr", stream)
    port = _free_port()
    config = uvicorn.Config(
        create_app(), host="127.0.0.1", port=port, log_config=None, access_log=False
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.started
        for _ in range(2):
            assert httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200
    finally:
        server.should_exit = True
        thread.join(timeout=10)

    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    per_request = [
        line
        for line in lines
        if line.get("path") == "/health" or (line["logger"] == "uvicorn.access")
    ]
    assert [line.get("event") for line in per_request] == ["request", "request"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # runpy: module already imported
def test_request_logger_has_a_stable_name_under_python_m(configured_project, monkeypatch, caplog):
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: apps.append(app))

    with pytest.raises(SystemExit):
        runpy.run_module("stacktagger.api.main", run_name="__main__")

    with TestClient(apps[0]) as client, caplog.at_level(logging.INFO):
        client.get("/health")
    [record] = [r for r in caplog.records if getattr(r, "event", None) == "request"]
    assert record.name == "stacktagger.api.main"


def test_root_redirects_to_the_docs(client):
    response = client.get("/", follow_redirects=False)

    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/docs"
    assert client.get("/").status_code == 200  # the redirect lands on the Swagger UI
