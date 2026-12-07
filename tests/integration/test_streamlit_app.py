"""Streamlit demo (T11), driven through ``AppTest`` with a fake API session (no network).

Seams: the rendered app (``AppTest.from_file``), ``app_client.client_from_env`` replaced by a
client over ``FakeSession``, and ``REPORTS_DIR`` pointing at ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from stacktagger import app_client
from stacktagger.app_client import ApiClient
from stacktagger.app_reports import VAL_METRICS_FILE
from tests.fixtures.fake_api import HEALTH_DEGRADED, FakeResponse, FakeSession
from tests.unit.test_app_reports import _metrics, _val, _write

APP = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
EXAMPLE = "How to parse JSON in Python with requests?"


@pytest.fixture
def reports(tmp_path) -> Path:
    root = tmp_path / "reports"
    _write(
        root / "metrics" / "minilm_linear.json",
        _metrics("minilm_linear", 0.6311, [0.6022, 0.6644], 4.2),
    )
    _write(root / "metrics" / "distilbert.json", _metrics("distilbert", 0.6511, [0.62, 0.68], 35.7))
    _write(root / VAL_METRICS_FILE, _val({"minilm_linear": 0.6789, "distilbert": 0.6912}))
    _write(
        root / "similarity.json",
        {
            "k": 5,
            "tag_overlap_at_k": 0.5937,
            "n_indexed": 4609,
            "query_latency_ms": {"p50": 4.4},
            "encoder": "fake-encoder",
        },
    )
    return root


def _app(monkeypatch, session: FakeSession, reports_dir: Path) -> AppTest:
    monkeypatch.setattr(
        app_client, "client_from_env", lambda: ApiClient("http://api.test", session=session)
    )
    monkeypatch.setenv("REPORTS_DIR", str(reports_dir))
    return AppTest.from_file(str(APP), default_timeout=30).run()


def _texts(elements) -> str:
    return "\n".join(str(e.value) for e in elements)


def _suggest(at: AppTest, title: str = EXAMPLE) -> AppTest:
    at.text_input(key="title").set_value(title)
    return at.button(key="suggest").click().run()


def test_healthy_api_with_reports_renders_three_tabs_and_the_status(monkeypatch, reports):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    assert not at.exception
    assert [tab.label for tab in at.tabs] == [
        "Suggérer des tags",
        "Questions similaires",
        "Comparaison des modèles",
    ]
    assert "ok" in _texts(at.sidebar.success)
    assert "minilm_linear, tfidf_linear, distilbert, naive" in _texts(at.sidebar.markdown)


def test_example_button_fills_the_title(monkeypatch, reports):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    at.button(key=f"example-{EXAMPLE}").click().run()

    assert at.text_input(key="title").value == EXAMPLE


def test_suggest_shows_one_column_per_model_recommended_first(monkeypatch, reports):
    session = FakeSession.healthy()
    at = _app(monkeypatch, session, reports)
    at.slider(key="top_k").set_value(7)

    at = _suggest(at)

    assert not at.exception
    compare_calls = [c for c in session.calls if c.url.endswith("/predict/compare")]
    assert compare_calls[-1].json == {"title": EXAMPLE, "top_k": 7}
    headers = [m.value for m in at.markdown if m.value.startswith("#### ")]
    assert headers == [
        "#### minilm_linear :green-badge[recommandé]",
        "#### tfidf_linear",
        "#### naive",
    ]
    captions = _texts(at.caption)
    assert "latence : 11.2 ms" in captions
    assert "latence : 2.5 ms" in captions
    assert "**Prédiction : python**" in _texts(at.markdown)
    assert "aucun tag n'atteint son seuil" in _texts(at.markdown)


def test_similar_tab_links_to_stack_overflow(monkeypatch, reports):
    at = _app(monkeypatch, FakeSession.healthy(), reports)
    at.text_input(key="similar_title").set_value("parse json")

    at = at.button(key="search").click().run()

    assert not at.exception
    links = at.dataframe[0].value["Lien"].tolist()
    assert "https://stackoverflow.com/q/4321" in links


def test_stopped_api_shows_how_to_start_it_without_traceback(monkeypatch, reports):
    at = _app(monkeypatch, FakeSession.failing(requests.ConnectionError("refused")), reports)

    assert not at.exception
    assert "make serve" in _texts(at.sidebar.error)
    assert {c.value for c in at.sidebar.code} == {"make serve", "docker compose up"}

    at = _suggest(at)

    assert not at.exception
    assert "docker compose up" in _texts(at.main.error)


def test_api_url_without_scheme_shows_unreachable_without_traceback(monkeypatch, reports):
    monkeypatch.setenv("API_URL", "localhost:8000")
    monkeypatch.setenv("REPORTS_DIR", str(reports))

    at = AppTest.from_file(str(APP), default_timeout=30).run()

    assert not at.exception
    assert "API injoignable à localhost:8000" in _texts(at.sidebar.error)

    at = _suggest(at)

    assert not at.exception
    assert "API injoignable" in _texts(at.main.error)


def test_degraded_api_shows_status_and_reasons(monkeypatch, reports):
    at = _app(monkeypatch, FakeSession.healthy(HEALTH_DEGRADED), reports)

    assert "degraded" in _texts(at.sidebar.warning)
    sidebar = _texts(at.sidebar.markdown)
    assert "**distilbert** indisponible : extra dl not installed" in sidebar
    assert "**Recherche de similarité** : indisponible" in sidebar


def test_missing_reports_dir_asks_to_run_make_evaluate(monkeypatch, tmp_path):
    at = _app(monkeypatch, FakeSession.healthy(), tmp_path / "absent")

    assert not at.exception
    assert "make evaluate" in _texts(at.info)


def test_recommendation_box_uses_the_report_numbers(monkeypatch, reports):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    box = _texts(at.info)
    assert "minilm_linear" in box
    assert "0.631" in box  # Test micro-F1 of the fixture
    assert "[0.602, 0.664]" in box  # its CI95
    assert "0.679" in box  # Val micro-F1 of the fixture
    assert "+0.048" in box  # Val - Test
    assert "35.7 ms" in box  # distilbert latency
    assert "Malédiction du gagnant" in box


def test_recommendation_box_without_val_shows_no_val_number(monkeypatch, reports):
    (reports / VAL_METRICS_FILE).unlink()

    at = _app(monkeypatch, FakeSession.healthy(), reports)

    box = _texts(at.info)
    assert "val indisponible" in box
    assert "0.631" in box
    assert "0.679" not in box
    assert "0.691" not in box


def test_similar_503_is_a_warning(monkeypatch, reports):
    session = FakeSession.healthy()
    session.routes[("POST", "/similar")] = FakeResponse(503, {"detail": "index unavailable"})
    at = _app(monkeypatch, session, reports)
    at.text_input(key="similar_title").set_value("parse json")

    at = at.button(key="search").click().run()

    assert not at.exception
    assert "index unavailable" in _texts(at.warning)


def test_short_title_shows_the_length_rule(monkeypatch, reports):
    session = FakeSession.healthy()
    session.routes[("POST", "/predict/compare")] = FakeResponse(
        422, {"detail": [{"loc": ["body", "title"], "msg": "too short"}]}
    )
    at = _suggest(_app(monkeypatch, session, reports), title="ab")

    assert not at.exception
    assert "titre de 3 à 300 caractères" in _texts(at.error)
