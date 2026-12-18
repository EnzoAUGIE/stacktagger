"""T22 ``/predict/batch`` and ``/predict/file``, driven through HTTP with fake models (no torch).

Seam: ``create_app(service)`` + ``TestClient``.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient

from stacktagger.api.dependencies import TaggingService
from stacktagger.api.main import create_app
from stacktagger.api.uploads import UploadLimits
from tests.fixtures.fake_models import ConstantModel, KeywordModel

LABELS = ["c#", "python", "jquery", "java", "php"]
LIMITS = UploadLimits(max_bytes=1_000, max_titles=4)
TITLES = ["How to call a python script from c#", "java and php together", "plain question here"]


def _constant() -> ConstantModel:
    model = ConstantModel(LABELS, {}, 0)
    model.frequencies = np.array([0.4, 0.3, 0.2, 0.1, 0.05])
    model.thresholds = np.full(len(LABELS), 0.25)
    return model


def _service(tmp_path, *, limits: UploadLimits = LIMITS):
    """minilm_linear and tfidf_linear loaded, distilbert enabled but unavailable (503)."""
    models = {"minilm_linear": KeywordModel(LABELS, {}, 0), "tfidf_linear": _constant()}
    return TaggingService(
        models,
        {"distilbert": "models/distilbert not found"},
        default_model="minilm_linear",
        served=["minilm_linear", "tfidf_linear", "distilbert"],
        index=None,
        models_dir=tmp_path / "models",
        metrics_dir=tmp_path / "reports" / "metrics",
        default_k=2,
        limits=limits,
        similarity_enabled=False,
    )


@pytest.fixture
def client(tmp_path) -> TestClient:
    return TestClient(create_app(_service(tmp_path)))


def _upload(client, name, content, content_type="text/plain", **form):
    return client.post("/predict/file", files={"file": (name, content, content_type)}, data=form)


# --- /predict/batch ------------------------------------------------------------------------------


def test_batch_returns_one_suggestion_per_title_in_input_order(client):
    response = client.post("/predict/batch", json={"titles": TITLES, "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "model",
        "n_titles",
        "predictions",
        "latency_ms",
        "threshold_mode",
        "threshold_used",
    }
    assert body["threshold_mode"] == "calibrated" and body["threshold_used"] is None
    assert body["model"] == "minilm_linear" and body["n_titles"] == 3
    assert [p["index"] for p in body["predictions"]] == [0, 1, 2]
    assert [p["title"] for p in body["predictions"]] == TITLES
    assert all(len(p["tags"]) == 3 for p in body["predictions"])
    assert set(body["predictions"][0]["tags"][0]) == {"tag", "score", "above_threshold"}


def test_batch_suggestion_equals_the_one_of_predict(client):
    batch = client.post("/predict/batch", json={"titles": TITLES, "model": "tfidf_linear"}).json()
    for prediction in batch["predictions"]:
        single = client.post(
            "/predict", json={"title": prediction["title"], "model": "tfidf_linear"}
        )
        assert prediction["tags"] == single.json()["tags"]


def test_batch_strips_titles_and_defaults_to_five_tags(client):
    body = client.post("/predict/batch", json={"titles": ["  padded title  "]}).json()
    assert body["predictions"][0]["title"] == "padded title"
    assert len(body["predictions"][0]["tags"]) == 5


def test_batch_unknown_model_is_404(client):
    response = client.post("/predict/batch", json={"titles": TITLES, "model": "gpt-5"})
    assert response.status_code == 404 and "gpt-5" in response.json()["detail"]


def test_batch_model_not_loaded_is_503(client):
    response = client.post("/predict/batch", json={"titles": TITLES, "model": "distilbert"})
    assert response.status_code == 503


@pytest.mark.parametrize(
    "payload",
    [
        {"titles": []},
        {"titles": ["ok title", "ab"]},
        {"titles": ["x" * 301]},
        {"titles": TITLES, "top_k": 0},
        {"titles": TITLES, "top_k": 51},
        {},
    ],
)
def test_batch_invalid_body_is_422(client, payload):
    assert client.post("/predict/batch", json=payload).status_code == 422


def test_batch_with_more_titles_than_the_limit_is_413(client):
    response = client.post("/predict/batch", json={"titles": ["some title"] * 5})
    assert response.status_code == 413
    assert "4" in response.json()["detail"]


def test_batch_with_exactly_the_limit_is_accepted(client):
    assert client.post("/predict/batch", json={"titles": ["some title"] * 4}).status_code == 200


def test_batch_body_over_the_declared_limit_is_413_before_parsing(tmp_path):
    client = TestClient(create_app(_service(tmp_path)))
    padding = "a" * (LIMITS.max_body_bytes + 10)
    response = client.post("/predict/batch", json={"titles": ["some title"], "model": padding})
    assert response.status_code == 413


# --- /predict/file: success ---------------------------------------------------------------------


def test_file_txt_is_predicted_like_a_json_batch(client):
    response = _upload(client, "titles.txt", "\n".join(TITLES), top_k="3")
    assert response.status_code == 200
    expected = client.post("/predict/batch", json={"titles": TITLES, "top_k": 3}).json()
    body = response.json()
    assert body["predictions"] == expected["predictions"]
    assert body["n_titles"] == 3


def test_file_csv_with_a_title_column(client):
    content = "id,title\n1,How to call a python script from c#\n2,java and php together\n"
    response = _upload(client, "titles.csv", content, "text/csv")
    assert response.status_code == 200
    assert [p["title"] for p in response.json()["predictions"]] == [
        "How to call a python script from c#",
        "java and php together",
    ]


def test_file_model_and_top_k_form_fields(client):
    response = _upload(client, "t.txt", "some title", model="tfidf_linear", top_k="2")
    body = response.json()
    assert body["model"] == "tfidf_linear" and len(body["predictions"][0]["tags"]) == 2


def test_file_empty_model_field_means_the_default_model(client):
    assert _upload(client, "t.txt", "some title", model="").json()["model"] == "minilm_linear"


def test_file_without_content_type_or_with_octet_stream_is_accepted(client):
    assert (
        _upload(client, "t.csv", "title\nsome title", "application/octet-stream").status_code == 200
    )


def test_the_example_file_of_the_repository_is_accepted(tmp_path):
    from pathlib import Path

    example = Path(__file__).resolve().parents[2] / "data" / "examples" / "titles_example.csv"
    client = TestClient(create_app(_service(tmp_path, limits=UploadLimits(2_000_000, 1000))))
    response = _upload(client, example.name, example.read_bytes(), "text/csv")
    assert response.status_code == 200
    assert 8 <= response.json()["n_titles"] <= 10


# --- /predict/file: errors -----------------------------------------------------------------------


def test_file_unknown_model_is_404(client):
    assert _upload(client, "t.txt", "some title", model="gpt-5").status_code == 404


def test_file_model_not_loaded_is_503(client):
    assert _upload(client, "t.txt", "some title", model="distilbert").status_code == 503


def test_file_too_large_is_413_even_when_the_body_fits_the_overhead(client):
    response = _upload(client, "t.txt", "x" * (LIMITS.max_bytes + 1))
    assert response.status_code == 413
    assert str(LIMITS.max_bytes) in response.json()["detail"]


def test_file_more_titles_than_the_limit_is_413(client):
    assert _upload(client, "t.txt", "\n".join(["some title"] * 5)).status_code == 413


def test_file_body_over_the_limit_is_413_from_content_length_alone(client):
    big = "x" * (LIMITS.max_body_bytes + 1)
    response = _upload(client, "t.txt", big)
    assert response.status_code == 413
    assert "volumineux" in response.json()["detail"]


def test_file_streamed_body_without_content_length_is_cut_at_the_limit(tmp_path):
    """Raw ASGI call: the TestClient would buffer the whole body, hiding how much is read."""
    import asyncio

    app = create_app(_service(tmp_path))
    head = (
        b'--x\r\nContent-Disposition: form-data; name="file"; filename="t.txt"\r\n'
        b"Content-Type: text/plain\r\n\r\n"
    )
    chunk, n_chunks = b"x" * 10_000, 200  # 2 MB offered, about 66 KB accepted
    queue = [head, *[chunk] * n_chunks]
    reads, sent = [], []

    async def receive():
        reads.append(1)
        if not queue:
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": queue.pop(0), "more_body": bool(queue)}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/predict/file",
        "query_string": b"",
        "headers": [(b"content-type", b"multipart/form-data; boundary=x")],  # no content-length
    }
    asyncio.run(app(scope, receive, send))
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    assert status == 413
    assert len(reads) < n_chunks // 10  # the body was cut long before its end


@pytest.mark.parametrize("name", ["titles.json", "titles.xlsx", "titles"])
def test_file_with_another_extension_is_415(client, name):
    assert _upload(client, name, "some title").status_code == 415


def test_file_with_a_content_type_outside_the_allow_list_is_415(client):
    assert _upload(client, "t.txt", "some title", "application/pdf").status_code == 415


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("t.txt", b""),
        ("t.txt", b"\n \n"),
        ("t.txt", "accentué".encode("latin-1")),
        ("t.txt", b"title\x00"),
        ("t.csv", b"name\nfoo\n"),
        ("t.txt", b"ab\nsome title"),
    ],
)
def test_file_invalid_content_is_422(client, name, content):
    assert _upload(client, name, content).status_code == 422


@pytest.mark.parametrize("top_k", ["0", "51", "abc"])
def test_file_invalid_top_k_is_422(client, top_k):
    assert _upload(client, "t.txt", "some title", top_k=top_k).status_code == 422


def test_file_missing_is_422(client):
    assert client.post("/predict/file", data={"top_k": "3"}).status_code == 422


def test_error_details_never_echo_the_file_content(client):
    secret = "my very private question"
    response = _upload(client, "t.txt", f"{secret}\nab")
    assert response.status_code == 422
    assert secret not in response.text


# --- logs ----------------------------------------------------------------------------------------


def _log_text(caplog) -> str:
    parts = []
    for record in caplog.records:
        parts.append(record.getMessage())
        parts.extend(str(v) for v in vars(record).values())
    return "\n".join(parts)


@pytest.mark.parametrize("route", ["json", "file", "file-error"])
def test_no_title_filename_or_tag_reaches_the_logs_of_a_batch(client, caplog, route):
    secret_titles = ["confidential payroll question", "another secret title here"]
    with caplog.at_level(logging.DEBUG):
        if route == "json":
            client.post("/predict/batch", json={"titles": secret_titles})
        elif route == "file":
            _upload(client, "payroll-secrets.txt", "\n".join(secret_titles))
        else:
            _upload(client, "payroll-secrets.txt", "\n".join(secret_titles + ["ab"]))
    text = _log_text(caplog)
    for title in secret_titles:
        assert title not in text
    assert "payroll-secrets" not in text


def test_a_batch_logs_one_batch_prediction_event_with_counts_only(client, caplog):
    with caplog.at_level(logging.INFO):
        _upload(client, "t.txt", "\n".join(TITLES))
    [record] = [r for r in caplog.records if getattr(r, "event", None) == "batch_prediction"]
    assert (record.model, record.n_titles, record.source) == ("minilm_linear", 3, "file")
    assert not hasattr(record, "title") and not hasattr(record, "tags")


# --- chunked prediction (T26) --------------------------------------------------------------------


class _Recording(KeywordModel):
    """``KeywordModel`` remembering the size of each ``predict_proba`` call."""

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.sizes: list[int] = []

    def predict_proba(self, texts):
        self.sizes.append(len(texts))
        return super().predict_proba(texts)


@pytest.mark.parametrize("route", ["/predict/batch", "/predict/file"])
def test_a_batch_reaches_the_model_in_chunks_of_the_configured_size(tmp_path, route):
    model = _Recording(LABELS, {}, 0)
    service = _service(tmp_path, limits=UploadLimits(max_bytes=1_000, max_titles=10))
    service.models["minilm_linear"] = model
    service.batch_chunk_size = 3
    client = TestClient(create_app(service))
    titles = [f"{LABELS[i % len(LABELS)]} question {i}" for i in range(7)]

    if route == "/predict/batch":
        response = client.post(route, json={"titles": titles})
    else:
        response = _upload(client, "titles.txt", "\n".join(titles))

    assert response.status_code == 200
    assert model.sizes == [3, 3, 1]
    body = response.json()
    assert body["n_titles"] == 7
    assert [p["index"] for p in body["predictions"]] == list(range(7))
    assert [p["title"] for p in body["predictions"]] == titles
    for prediction in body["predictions"]:
        single = client.post("/predict", json={"title": prediction["title"]})
        assert prediction["tags"] == single.json()["tags"]
