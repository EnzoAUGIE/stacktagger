"""Demo HTTP client (T11): parsing, error mapping and timeouts, without network.

Seam: ``ApiClient`` with an injected ``FakeSession``, ``client_from_env``, ``order_for_display``.
"""

from __future__ import annotations

import pytest
import requests

from stacktagger import app_client
from stacktagger.app_client import (
    ApiClient,
    ApiError,
    ApiUnavailableError,
    ApiWakingError,
    BatchSuggestion,
    ModelSuggestion,
    SimilarQuestion,
    TagSuggestion,
    TitleSuggestion,
    client_from_env,
    example_csv,
    order_for_display,
    results_to_csv,
)
from tests.fixtures.fake_api import HEALTH_DEGRADED, FakeResponse, FakeSession

BASE = "http://api.test"


def _client(session: FakeSession) -> ApiClient:
    return ApiClient(BASE, session=session)


# --- parsing of the three routes -----------------------------------------------------------------


def test_health_is_parsed_into_a_health_status():
    health = _client(FakeSession.healthy()).health()
    assert health.status == "ok"
    assert health.default_model == "minilm_linear"
    assert health.models_loaded == ["minilm_linear", "tfidf_linear", "distilbert", "naive"]
    assert health.models_unavailable == {}
    assert health.similarity_available is True
    assert health.degraded is False


def test_degraded_health_exposes_the_reasons():
    health = _client(FakeSession.healthy(HEALTH_DEGRADED)).health()
    assert health.degraded is True
    assert health.models_unavailable == {"distilbert": "extra dl not installed"}
    assert health.similarity_available is False


def test_compare_returns_one_suggestion_per_model_in_api_order():
    session = FakeSession.healthy()
    suggestions = _client(session).compare("How to parse JSON in python?", top_k=2)
    assert [s.model for s in suggestions] == ["tfidf_linear", "minilm_linear", "naive"]
    assert suggestions[0].tags == [
        TagSuggestion("python", 0.91, True),
        TagSuggestion("json", 0.12, False),
    ]
    assert suggestions[1].latency_ms == 11.25
    assert session.calls[-1].url == f"{BASE}/predict/compare"
    assert session.calls[-1].json == {"title": "How to parse JSON in python?", "top_k": 2}


def test_similar_returns_questions_with_a_stack_overflow_link():
    session = FakeSession.healthy()
    results = _client(session).similar("parse json", k=2)
    assert results[0] == SimilarQuestion(
        4321, "Parsing JSON with python requests", ["python", "json"], 0.83
    )
    assert results[0].url == "https://stackoverflow.com/q/4321"
    assert session.calls[-1].json == {"title": "parse json", "k": 2}


def test_every_call_carries_a_connect_and_a_read_timeout():
    session = FakeSession.healthy()
    client = _client(session)
    client.health()
    client.compare("title", 3)
    client.similar("title", 3)
    expected = (app_client.CONNECT_TIMEOUT_S, app_client.WAKE_TIMEOUT_S)
    assert [call.timeout for call in session.calls] == [expected] * 3


def test_read_timeout_outlasts_a_cold_start_and_connect_timeout_stays_short():
    assert app_client.WAKE_TIMEOUT_S >= 90
    assert app_client.FILE_TIMEOUT_S >= app_client.WAKE_TIMEOUT_S
    assert 0 < app_client.CONNECT_TIMEOUT_S <= 5  # a stopped local API fails at once


# --- error mapping -------------------------------------------------------------------------------


@pytest.mark.parametrize("exc", [requests.ConnectionError("refused")])
def test_unreachable_api_raises_api_unavailable_with_start_hints(exc):
    client = _client(FakeSession.failing(exc))
    for call in (client.health, lambda: client.compare("title", 3), lambda: client.similar("t", 1)):
        with pytest.raises(ApiUnavailableError) as info:
            call()
        assert "make serve" in str(info.value)
        assert "docker compose up" in str(info.value)


def test_a_timeout_means_the_api_is_waking_up():
    client = _client(FakeSession.failing(requests.ReadTimeout("too slow")))
    for call in (client.health, lambda: client.compare("title", 3), lambda: client.similar("t", 1)):
        with pytest.raises(ApiWakingError) as info:
            call()
        assert str(info.value) == app_client.API_WAKING_MESSAGE
    assert app_client.API_WAKING_MESSAGE.startswith("L'API se réveille, environ 1 min")
    assert issubclass(ApiWakingError, ApiUnavailableError)  # still only two exception families


@pytest.mark.parametrize(
    "exc",
    [
        requests.exceptions.InvalidSchema("No connection adapters were found for 'localhost:8000'"),
        requests.exceptions.InvalidURL("Invalid URL 'http:///health': No host supplied"),
        requests.RequestException("anything else"),
    ],
)
def test_invalid_api_url_raises_api_unavailable_naming_the_url(exc):
    client = ApiClient("localhost:8000", session=FakeSession.failing(exc))
    for call in (client.health, lambda: client.compare("title", 3), lambda: client.similar("t", 1)):
        with pytest.raises(ApiUnavailableError) as info:
            call()
        assert "localhost:8000" in str(info.value)
        assert "make serve" in str(info.value)
        assert "docker compose up" in str(info.value)


def test_404_becomes_api_error_with_its_detail():
    session = FakeSession({("POST", "/similar"): FakeResponse(404, {"detail": "unknown model"})})
    with pytest.raises(ApiError) as info:
        _client(session).similar("title", 1)
    assert info.value.status_code == 404
    assert info.value.detail == "unknown model"


def test_422_list_detail_is_flattened_into_readable_text():
    detail = [
        {"loc": ["body", "title"], "msg": "String should have at least 3 characters", "type": "x"}
    ]
    session = FakeSession({("POST", "/predict/compare"): FakeResponse(422, {"detail": detail})})
    with pytest.raises(ApiError) as info:
        _client(session).compare("ab", 5)
    assert info.value.status_code == 422
    assert info.value.detail == "title: String should have at least 3 characters"


def test_503_becomes_api_error_with_its_detail():
    session = FakeSession(
        {("POST", "/similar"): FakeResponse(503, {"detail": "similarity index unavailable"})}
    )
    with pytest.raises(ApiError) as info:
        _client(session).similar("title", 1)
    assert info.value.status_code == 503
    assert info.value.detail == "similarity index unavailable"


def test_error_without_json_body_still_has_a_readable_detail():
    session = FakeSession({("GET", "/health"): FakeResponse(500, text="Internal Server Error")})
    with pytest.raises(ApiError) as info:
        _client(session).health()
    assert info.value.status_code == 500
    assert info.value.detail


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(200, text="<html>not json</html>"),
        FakeResponse(200, {"unexpected": True}),
        FakeResponse(200, {"predictions": [{"model": "x"}]}),
    ],
)
def test_unexpected_payload_becomes_api_error(response):
    session = FakeSession({("POST", "/predict/compare"): response})
    with pytest.raises(ApiError) as info:
        _client(session).compare("title", 3)
    assert info.value.status_code == 200
    assert info.value.detail == "réponse inattendue de l'API"


# --- client_from_env and order_for_display -------------------------------------------------------


def test_client_from_env_defaults_to_localhost(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    assert client_from_env().base_url == "http://localhost:8000"


def test_client_from_env_reads_api_url_and_strips_the_trailing_slash(monkeypatch):
    monkeypatch.setenv("API_URL", "http://api:8000/")
    session = FakeSession.healthy()
    client = client_from_env(session=session)
    assert client.base_url == "http://api:8000"
    client.health()
    assert session.calls[0].url == "http://api:8000/health"


def _suggestion(name: str) -> ModelSuggestion:
    return ModelSuggestion(name, [], 1.0)


def test_order_for_display_puts_the_recommended_model_first():
    names = ["tfidf_linear", "minilm_linear", "naive", "distilbert"]
    ordered = order_for_display([_suggestion(n) for n in names], recommended="minilm_linear")
    assert [s.model for s in ordered] == ["minilm_linear", "tfidf_linear", "naive", "distilbert"]


def test_order_for_display_keeps_api_order_when_recommended_is_absent():
    names = ["tfidf_linear", "naive"]
    ordered = order_for_display([_suggestion(n) for n in names], recommended="minilm_linear")
    assert [s.model for s in ordered] == names


# --- predict_file, results_to_csv, example_csv (T23) ---------------------------------------------


def test_predict_file_posts_a_multipart_upload_and_parses_the_batch():
    session = FakeSession.healthy()
    batch = _client(session).predict_file("titles.csv", b"title\nabc\n", model=None, top_k=3)

    [call] = session.calls
    assert (call.method, call.url) == ("POST", f"{BASE}/predict/file")
    assert call.files == {"file": ("titles.csv", b"title\nabc\n", "text/csv")}
    assert call.data == {"top_k": "3"}  # no "model" field when the API default is wanted
    assert call.json is None
    assert call.timeout == (app_client.CONNECT_TIMEOUT_S, app_client.FILE_TIMEOUT_S)

    assert isinstance(batch, BatchSuggestion)
    assert (batch.model, batch.n_titles, batch.latency_ms) == ("minilm_linear", 2, 6.5)
    first = batch.predictions[0]
    assert isinstance(first, TitleSuggestion)
    assert (first.index, first.title) == (0, "Parsing JSON with python requests")
    assert first.tags[0] == TagSuggestion("python", 0.91, True)
    assert first.predicted == ["python"]
    assert batch.predictions[1].predicted == ["json", "python"]


def test_predict_file_sends_the_model_when_chosen():
    session = FakeSession.healthy()
    _client(session).predict_file("t.txt", b"abc", model="tfidf_linear", top_k=5)
    assert session.calls[0].data == {"top_k": "5", "model": "tfidf_linear"}


@pytest.mark.parametrize(
    ("filename", "content_type"),
    [
        ("a.csv", "text/csv"),
        ("A.TXT", "text/plain"),
        ("a.json", "application/octet-stream"),
        ("noext", "application/octet-stream"),
    ],
)
def test_predict_file_declares_a_content_type_from_the_extension(filename, content_type):
    session = FakeSession.healthy()
    _client(session).predict_file(filename, b"x", model=None, top_k=1)
    assert session.calls[0].files["file"][2] == content_type


@pytest.mark.parametrize(
    ("status", "detail"),
    [
        (413, "Fichier trop volumineux : 2000000 octets au maximum."),
        (415, "Format de fichier non pris en charge : extensions acceptées .csv et .txt."),
        (422, "Fichier vide."),
    ],
)
def test_predict_file_errors_carry_the_detail_written_by_the_api(status, detail):
    session = FakeSession({("POST", "/predict/file"): FakeResponse(status, {"detail": detail})})
    with pytest.raises(ApiError) as info:
        _client(session).predict_file("t.txt", b"x", model=None, top_k=1)
    assert (info.value.status_code, info.value.detail) == (status, detail)


def test_predict_file_unreachable_api_raises_api_unavailable():
    session = FakeSession.failing(requests.ConnectionError("refused"))
    with pytest.raises(ApiUnavailableError):
        _client(session).predict_file("t.txt", b"x", model=None, top_k=1)


def test_predict_file_unexpected_payload_is_an_api_error():
    session = FakeSession({("POST", "/predict/file"): FakeResponse(200, {"model": "x"})})
    with pytest.raises(ApiError, match="inattendue"):
        _client(session).predict_file("t.txt", b"x", model=None, top_k=1)


def _batch() -> BatchSuggestion:
    return BatchSuggestion(
        model="minilm_linear",
        n_titles=2,
        predictions=[
            TitleSuggestion(
                0,
                "How to sort, really?",
                [TagSuggestion("python", 0.911, True), TagSuggestion("json", 0.1, False)],
            ),
            TitleSuggestion(1, "nothing fits", [TagSuggestion("java", 0.05, False)]),
        ],
        latency_ms=1.0,
    )


def test_results_to_csv_has_the_documented_columns_and_formats():
    lines = results_to_csv(_batch()).splitlines()
    assert lines[0] == "index,title,predicted_tags,suggestion"
    assert lines[1] == '0,"How to sort, really?",python,python:0.91;json:0.10'
    assert lines[2] == "1,nothing fits,,java:0.05"  # empty Prediction: empty cell


def test_results_to_csv_round_trips_through_the_csv_module():
    import csv
    import io

    rows = list(csv.DictReader(io.StringIO(results_to_csv(_batch()))))
    assert [r["title"] for r in rows] == ["How to sort, really?", "nothing fits"]
    assert rows[0]["predicted_tags"] == "python"


def test_results_to_csv_neutralises_spreadsheet_formulas():
    batch = BatchSuggestion(
        "m",
        1,
        [TitleSuggestion(0, '=HYPERLINK("http://evil")', [TagSuggestion("-x", 0.5, True)])],
        1.0,
    )
    row = results_to_csv(batch).splitlines()[1]
    assert row.startswith("0,\"'=HYPERLINK")
    assert ",'-x," in row


def test_example_csv_is_a_header_and_one_quoted_title_per_line():
    text = example_csv(["How to sort?", 'say "hi", please'])
    assert text == 'title\n"How to sort?"\n"say ""hi"", please"\n'


def test_example_csv_is_accepted_back_by_the_api_parser():
    from stacktagger.api.uploads import UploadLimits, parse_titles_file

    titles = ["How to sort a list?", "Why, oh why?"]
    parsed = parse_titles_file(
        "e.csv", "text/csv", example_csv(titles).encode(), UploadLimits(1000, 10)
    )
    assert parsed == titles


def test_a_file_that_takes_too_long_asks_for_fewer_lines_not_for_a_wake_up():
    client = _client(FakeSession.failing(requests.ReadTimeout("too slow")))
    with pytest.raises(app_client.ApiFileTimeoutError) as info:
        client.predict_file("titles.txt", b"title", model=None, top_k=3)
    assert str(info.value) == app_client.FILE_TIMEOUT_MESSAGE
    assert "Réduisez le nombre de lignes" in str(info.value)
    assert "réveille" not in str(info.value)
    assert issubclass(app_client.ApiFileTimeoutError, ApiUnavailableError)


def test_a_connect_timeout_of_a_file_still_means_the_api_is_waking_up():
    client = _client(FakeSession.failing(requests.ConnectTimeout("no route")))
    with pytest.raises(ApiWakingError):
        client.predict_file("titles.txt", b"title", model=None, top_k=3)


def test_predict_posts_the_model_to_predict_and_parses_one_suggestion():
    prediction = {
        "model": "naive",
        "tags": [{"tag": "java", "score": 0.05, "above_threshold": False}],
        "latency_ms": 0.75,
    }
    session = FakeSession({("POST", "/predict"): FakeResponse(200, prediction)})

    suggestion = _client(session).predict("How to parse JSON?", 2, model="naive")

    assert session.calls[-1].url == f"{BASE}/predict"
    assert session.calls[-1].json == {"title": "How to parse JSON?", "model": "naive", "top_k": 2}
    assert suggestion.model == "naive" and suggestion.latency_ms == 0.75
    assert [t.tag for t in suggestion.tags] == ["java"]


# --- global threshold (issue #42) ----------------------------------------------------------------

GLOBAL_PREDICTION = {
    "model": "minilm_linear",
    "tags": [{"tag": "python", "score": 0.4, "above_threshold": True}],
    "latency_ms": 1.5,
    "threshold_mode": "global",
    "threshold_used": 0.3,
}


def test_calibrated_calls_send_no_threshold_at_all():
    session = FakeSession.healthy()
    session.routes[("POST", "/predict")] = FakeResponse(200, GLOBAL_PREDICTION)
    client = _client(session)

    client.compare("a title", 2)
    client.predict("a title", 2, model="minilm_linear")
    client.predict_file("t.txt", b"abc", model=None, top_k=2)

    compare, predict, upload = session.calls
    assert "threshold" not in compare.json
    assert "threshold" not in predict.json
    assert "threshold" not in upload.data


def test_global_threshold_is_sent_by_compare_predict_and_predict_file():
    session = FakeSession.healthy()
    session.routes[("POST", "/predict")] = FakeResponse(200, GLOBAL_PREDICTION)
    client = _client(session)

    client.compare("a title", 2, threshold=0.3)
    client.predict("a title", 2, model="minilm_linear", threshold=0.3)
    client.predict_file("t.txt", b"abc", model=None, top_k=2, threshold=0.3)

    compare, predict, upload = session.calls
    assert compare.json == {"title": "a title", "top_k": 2, "threshold": 0.3}
    assert predict.json["threshold"] == 0.3
    assert upload.data == {"top_k": "2", "threshold": "0.3"}


def test_the_threshold_mode_of_the_answer_is_parsed():
    session = FakeSession.healthy()
    session.routes[("POST", "/predict")] = FakeResponse(200, GLOBAL_PREDICTION)
    client = _client(session)

    global_ = client.predict("a title", 2, model="minilm_linear", threshold=0.3)
    calibrated = client.compare("a title", 2)[0]

    assert (global_.threshold_mode, global_.threshold_used) == ("global", 0.3)
    assert (calibrated.threshold_mode, calibrated.threshold_used) == ("calibrated", None)
