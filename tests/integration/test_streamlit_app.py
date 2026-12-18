"""Streamlit demo (T11), driven through ``AppTest`` with a fake API session (no network).

Seams: the rendered app (``AppTest.from_file``), ``app_client.client_from_env`` replaced by a
client over ``FakeSession``, and ``REPORTS_DIR`` pointing at ``tmp_path``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from stacktagger import app_client
from stacktagger.app_client import ApiClient
from stacktagger.app_reports import VAL_METRICS_FILE
from tests.fixtures.fake_api import (
    COMPARE,
    HEALTH_DEGRADED,
    HEALTH_OK,
    FakeResponse,
    FakeSession,
)
from tests.unit.test_app_reports import _metrics, _val, _write, project_v2  # noqa: F401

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


def _suggest_all(at: AppTest, title: str = EXAMPLE) -> AppTest:
    """Suggest with « Tous les modèles » (the default is the single recommended model)."""
    at.selectbox(key="suggest_model").select("Tous les modèles (comparaison)")
    return _suggest(at, title)


def test_healthy_api_with_reports_renders_four_tabs_and_the_status(monkeypatch, reports):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    assert not at.exception
    assert [tab.label for tab in at.tabs] == [
        "Suggérer des tags",
        "Questions similaires",
        "Comparaison des modèles",
        "Prédiction par fichier",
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

    at = _suggest_all(at)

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
    at = _suggest_all(_app(monkeypatch, session, reports), title="ab")

    assert not at.exception
    assert "titre de 3 à 300 caractères" in _texts(at.error)


# --- "Prédiction par fichier" tab (T23) ----------------------------------------------------


class FakeUpload:
    """What ``st.file_uploader`` returns: ``name`` and ``getvalue()``."""

    def __init__(self, name: str, content: bytes) -> None:
        self.name = name
        self._content = content

    def getvalue(self) -> bytes:
        return self._content


def _with_upload(monkeypatch, upload: FakeUpload | None) -> None:
    """AppTest cannot drive ``file_uploader``: the script resolves ``st.file_uploader`` at call."""
    import streamlit as st

    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)


def _downloads(at: AppTest) -> dict[str, object]:
    return {b.proto.label: b for b in at.get("download_button")}


def _predict_file(at: AppTest) -> AppTest:
    return at.button(key="predict_file").click().run()


def test_file_tab_shows_the_table_the_caption_and_both_download_buttons(monkeypatch, reports):
    session = FakeSession.healthy()
    _with_upload(monkeypatch, FakeUpload("titles.csv", b"title\nParsing JSON\n"))
    at = _app(monkeypatch, session, reports)
    assert "Télécharger un exemple" in _downloads(at)
    assert "Télécharger les résultats (CSV)" not in _downloads(at)  # nothing predicted yet

    at = _predict_file(at)

    assert not at.exception
    [call] = [c for c in session.calls if c.url.endswith("/predict/file")]
    assert call.files["file"][:2] == ("titles.csv", b"title\nParsing JSON\n")
    assert call.data == {"top_k": "5", "model": "minilm_linear"}  # the recommended one first
    table = at.dataframe[-1].value
    assert list(table.columns) == ["Titre", "Prédiction", "Suggestion"]
    assert table["Titre"].tolist() == ["Parsing JSON with python requests", "Read a JSON file"]
    assert table["Prédiction"].tolist() == ["python", "json, python"]
    assert table["Suggestion"][0] == "python (0.91), json (0.12)"
    assert "minilm_linear" in _texts(at.caption) and "2 titres" in _texts(at.caption)
    assert "Télécharger les résultats (CSV)" in _downloads(at)


def test_file_tab_model_selectbox_lists_the_loaded_models_recommended_first(monkeypatch, reports):
    _with_upload(monkeypatch, None)
    at = _app(monkeypatch, FakeSession.healthy(), reports)
    box = at.selectbox(key="file_model")
    assert list(box.options)[0] == "minilm_linear"
    assert set(box.options) == {"minilm_linear", "tfidf_linear", "distilbert", "naive"}


def test_file_tab_without_a_file_asks_for_one(monkeypatch, reports):
    _with_upload(monkeypatch, None)
    session = FakeSession.healthy()
    at = _predict_file(_app(monkeypatch, session, reports))
    assert not at.exception
    assert "Choisissez d'abord un fichier" in _texts(at.warning)
    assert not [c for c in session.calls if c.url.endswith("/predict/file")]


@pytest.mark.parametrize(
    ("status", "detail"),
    [
        (413, "Fichier trop volumineux : 2000000 octets au maximum."),
        (413, "Trop de titres : 100 au maximum par lot."),
        (415, "Format de fichier non pris en charge : extensions acceptées .csv et .txt."),
        (422, "Titres invalides (entre 3 et 300 caractères) aux lignes : 2."),
    ],
)
def test_file_tab_shows_the_message_written_by_the_api(monkeypatch, reports, status, detail):
    session = FakeSession.healthy()
    session.routes[("POST", "/predict/file")] = FakeResponse(status, {"detail": detail})
    _with_upload(monkeypatch, FakeUpload("titles.txt", b"x"))

    at = _predict_file(_app(monkeypatch, session, reports))

    assert not at.exception
    assert detail in _texts(at.error)
    assert "Télécharger les résultats (CSV)" not in _downloads(at)


def test_file_tab_other_api_errors_use_the_generic_message(monkeypatch, reports):
    session = FakeSession.healthy()
    session.routes[("POST", "/predict/file")] = FakeResponse(503, {"detail": "modèle indisponible"})
    _with_upload(monkeypatch, FakeUpload("titles.txt", b"x"))
    at = _predict_file(_app(monkeypatch, session, reports))
    assert "modèle indisponible" in _texts(at.error)


def test_file_tab_with_an_unreachable_api_shows_an_error_without_exception(monkeypatch, reports):
    session = FakeSession.failing(requests.ConnectionError("refused"))
    _with_upload(monkeypatch, FakeUpload("titles.txt", b"x"))

    at = _app(monkeypatch, session, reports)
    assert not at.exception
    # health unknown: the only choice is the API default (sent as no model at all)
    assert list(at.selectbox(key="file_model").options) == ["modèle par défaut de l'API"]
    assert at.selectbox(key="file_model").value is None

    at = _predict_file(at)

    assert not at.exception
    assert "API injoignable" in _texts(at.main.error)


def test_file_tab_keeps_the_result_when_the_page_reruns(monkeypatch, reports):
    _with_upload(monkeypatch, FakeUpload("titles.txt", b"Parsing JSON"))
    at = _predict_file(_app(monkeypatch, FakeSession.healthy(), reports)).run()  # e.g. a download
    assert len(at.dataframe[-1].value) == 2


def test_unreachable_api_offers_a_retry_that_calls_health_again(monkeypatch, reports):
    session = FakeSession.failing(requests.ConnectionError("refused"))
    at = _app(monkeypatch, session, reports)

    assert "L'API se réveille, environ 1 min" in _texts(at.sidebar.info)
    retry = at.sidebar.button(key="retry-api")
    calls_before = len(session.calls)

    at = retry.click().run()

    assert not at.exception
    assert len(session.calls) > calls_before  # /health was asked again


# --- Cold start of the API (T26) --------------------------------------------------------------


def test_sleeping_api_says_it_is_waking_up_and_retry_calls_health_again(monkeypatch, reports):
    session = FakeSession.failing(requests.ReadTimeout("still asleep"))
    at = _app(monkeypatch, session, reports)

    assert not at.exception
    assert "L'API se réveille, environ 1 min" in _texts(at.sidebar.info)
    assert not at.sidebar.code  # no local start hint: the API exists, it is only asleep
    assert "make serve" not in _texts(at.sidebar.error)

    session.routes = FakeSession.healthy().routes  # awake now
    at = at.sidebar.button(key="retry-api").click().run()

    assert not at.exception
    assert [c.url for c in session.calls if c.url.endswith("/health")][1:]
    assert "ok" in _texts(at.sidebar.success)


def test_timeout_of_a_request_shows_the_waking_message(monkeypatch, reports):
    session = FakeSession.healthy()
    session.routes[("POST", "/predict/compare")] = requests.ReadTimeout("slow")

    at = _suggest_all(_app(monkeypatch, session, reports))

    assert not at.exception
    assert "L'API se réveille, environ 1 min" in _texts(at.main.error)


@pytest.mark.parametrize("route", [("GET", "/health"), ("POST", "/predict/compare")])
def test_unexpected_error_never_shows_a_traceback(monkeypatch, reports, route):
    session = FakeSession.healthy()
    session.routes[route] = RuntimeError("secret /internal/path")

    at = _app(monkeypatch, session, reports)
    if route[0] == "POST":
        at = _suggest_all(at)

    assert not at.exception
    shown = _texts(at.error)
    assert "erreur inattendue" in shown
    assert "RuntimeError" not in shown and "secret" not in shown
    assert at.button(key="retry-error")


def test_an_api_serving_two_models_renders_both_columns_and_choices(monkeypatch, reports):
    """Render serves minilm_linear and naive only (T26)."""
    served = ["minilm_linear", "naive"]
    health = {**HEALTH_OK, "models_loaded": served}
    session = FakeSession.healthy(health)
    predictions = [p for p in COMPARE["predictions"] if p["model"] in served]
    session.routes[("POST", "/predict/compare")] = FakeResponse(200, {"predictions": predictions})
    _with_upload(monkeypatch, None)

    at = _suggest_all(_app(monkeypatch, session, reports))

    assert not at.exception and not at.error
    headers = [m.value for m in at.markdown if m.value.startswith("#### ")]
    assert [h.split()[1] for h in headers] == served
    assert list(at.selectbox(key="file_model").options) == served


def test_a_file_timeout_shows_its_own_message(monkeypatch, reports):
    session = FakeSession.healthy()
    session.routes[("POST", "/predict/file")] = requests.ReadTimeout("slow")
    _with_upload(monkeypatch, FakeUpload("titles.txt", b"one title"))

    at = _predict_file(_app(monkeypatch, session, reports))

    assert not at.exception
    assert "Réduisez le nombre de lignes" in _texts(at.main.error)
    assert "réveille" not in _texts(at.main.error)


# --- Choix du modèle de l'onglet « Suggérer des tags » -----------------------------


def _predict_route(session: FakeSession, model: str) -> None:
    prediction = next(p for p in COMPARE["predictions"] if p["model"] == model)
    session.routes[("POST", "/predict")] = FakeResponse(200, prediction)


def test_suggest_model_choices_come_from_health_and_default_to_the_recommended(
    monkeypatch, reports
):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    box = at.selectbox(key="suggest_model")

    assert list(box.options) == [
        "Tous les modèles (comparaison)",
        "minilm_linear (recommandé)",
        "tfidf_linear",
        "distilbert",
        "naive",
    ]
    assert box.value == "minilm_linear"


def test_suggest_with_one_model_makes_a_single_predict_call_and_one_block(monkeypatch, reports):
    session = FakeSession.healthy()
    _predict_route(session, "tfidf_linear")
    at = _app(monkeypatch, session, reports)
    at.selectbox(key="suggest_model").select("tfidf_linear")
    at.slider(key="top_k").set_value(3)

    at = _suggest(at)

    assert not at.exception and not at.error
    suggest_calls = [c for c in session.calls if c.url.endswith(("/predict", "/predict/compare"))]
    assert len(suggest_calls) == 1
    assert suggest_calls[0].url.endswith("/predict")
    assert suggest_calls[0].json == {"title": EXAMPLE, "model": "tfidf_linear", "top_k": 3}
    headers = [m.value for m in at.markdown if m.value.startswith("#### ")]
    assert headers == ["#### tfidf_linear"]
    assert "latence : 2.5 ms" in _texts(at.caption)


def test_suggest_with_the_recommended_default_marks_the_single_block(monkeypatch, reports):
    session = FakeSession.healthy()
    _predict_route(session, "minilm_linear")

    at = _suggest(_app(monkeypatch, session, reports))

    headers = [m.value for m in at.markdown if m.value.startswith("#### ")]
    assert headers == ["#### minilm_linear :green-badge[recommandé]"]


def test_suggest_with_all_models_compares_every_model(monkeypatch, reports):
    session = FakeSession.healthy()
    at = _app(monkeypatch, session, reports)
    at.selectbox(key="suggest_model").select("Tous les modèles (comparaison)")

    at = _suggest(at)

    suggest_calls = [c for c in session.calls if c.url.endswith(("/predict", "/predict/compare"))]
    assert [c.url.rsplit("/", 2)[-2:] for c in suggest_calls] == [["predict", "compare"]]
    headers = [m.value for m in at.markdown if m.value.startswith("#### ")]
    assert len(headers) == 3


def test_suggest_with_a_model_not_enabled_shows_the_404_of_the_api(monkeypatch, reports):
    session = FakeSession.healthy()
    session.routes[("POST", "/predict")] = FakeResponse(404, {"detail": "unknown model"})
    at = _app(monkeypatch, session, reports)

    at = _suggest(at)

    assert not at.exception
    assert "HTTP 404" in _texts(at.error)


def test_sidebar_links_to_the_api_docs(monkeypatch, reports):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    assert "[Documentation de l'API](http://api.test/docs)" in _texts(at.sidebar.markdown)


# --- generation served by the API (STACKTAGGER_CONFIG) -------------------------------------------


@pytest.fixture
def served_v2(monkeypatch, request) -> Path:
    root = request.getfixturevalue("project_v2")
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(root / "configs" / "config_v2.yaml"))
    return root


def _page_text(at: AppTest) -> str:
    parts = [_texts(at.markdown), _texts(at.caption), _texts(at.info), _texts(at.subheader)]
    parts.extend(df.value.to_csv() for df in at.dataframe)
    return "\n".join(parts)


def test_v2_comparison_tab_shows_the_v2_table_and_the_generation_mention(
    monkeypatch, reports, served_v2
):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    assert not at.exception
    page = _page_text(at)
    assert "Génération v2, test récent" in page
    assert "0.610 [0.560, 0.650]" in page  # minilm_linear v2, with its CI95
    assert "_test_v1" not in page and "_v1_on_test_recent" not in page
    assert "0.631" not in page  # the v1 fixture reports (REPORTS_DIR) are not read


def test_v2_recommendation_box_has_the_v2_figures(monkeypatch, reports, served_v2):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    box = _texts(at.info)
    assert "Modèle recommandé : minilm_linear" in box
    assert "0.610" in box and "[0.560, 0.650]" in box
    assert "0.640" in box  # v2 Val micro-F1


def test_v2_shows_the_four_exact_labels_with_their_values(monkeypatch, reports, served_v2):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    page = _page_text(at)
    assert "Évolution v1 → v2 et dérive" in page
    assert "- v1 sur test v1 : 0.616 [0.589, 0.644]" in page
    assert "- v2 sur test v1 : 0.597 [0.570, 0.625] (informatif, test déjà consulté)" in page
    assert "- v1 sur test récent : 0.531 [0.488, 0.572]" in page
    assert "- v2 sur test récent : 0.610 [0.560, 0.650]" in page
    assert "v1 sur test v1 : 0.597" not in page  # the *_test_v1 file is the v2 model
    assert "4000 questions" in page


def test_v2_guard_shows_the_served_generation_first_then_v1_for_the_record(
    monkeypatch, reports, served_v2
):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    page = _page_text(at)
    served = "seuil X = 5 points, baisse observée -1.31 points"
    memo = "Garde-fou v1 (pour mémoire) : seuil X = 4 points, baisse observée 8.7 points."
    assert served in page and "dans la tolérance" in page
    assert memo in page
    assert page.index(served) < page.index(memo)


def test_v2_shows_the_out_of_space_false_positive_rates_v1_then_v2(monkeypatch, reports, served_v2):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    page = _page_text(at)
    assert "Faux positifs hors vocabulaire" in page and "n = 254" in page
    for model, v1, v2 in [
        ("naive", "0.043", "0.043"),
        ("tfidf_linear", "0.299", "0.260"),
        ("minilm_linear", "0.402", "0.307"),
        ("distilbert", "0.563", "0.217"),
    ]:
        assert re.search(rf'{model},"{v1} \[[^"]*\]","{v2} \[', page), model  # table row


def test_v2_similarity_is_honest_and_shows_no_v1_numbers(monkeypatch, reports, served_v2):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    page = _page_text(at)
    assert "aucun rapport de similarité pour la génération v2" in page
    assert "4609" not in page and "0.594" not in page


def test_v1_comparison_tab_has_no_generation_mention_nor_evolution(monkeypatch, reports):
    monkeypatch.delenv("STACKTAGGER_CONFIG", raising=False)

    at = _app(monkeypatch, FakeSession.healthy(), reports)

    page = _page_text(at)
    assert "Génération" not in page and "Évolution" not in page
    assert "4609 questions indexées" in page


def test_unreadable_config_shows_an_error_in_the_comparison_tab(monkeypatch, reports, tmp_path):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(tmp_path / "absent.yaml"))

    at = _app(monkeypatch, FakeSession.healthy(), reports)

    assert not at.exception
    assert "configuration illisible" in _texts(at.error)


# --- global threshold (issue #42) ----------------------------------------------------------------

CALIBRATED_LABEL = "Seuils calibrés (recommandé)"
GLOBAL_LABEL = "Seuil global"
HELP_SENTENCE = "moins de tags et moins de faux positifs, mais fait manquer plus de tags"


def _sliders(at: AppTest, key: str) -> list:
    return [s for s in at.slider if s.key == key]


@pytest.mark.parametrize("prefix", ["suggest", "file"])
def test_threshold_mode_defaults_to_calibrated_and_hides_the_slider(monkeypatch, reports, prefix):
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    radio = at.radio(key=f"{prefix}_threshold_mode")
    assert list(radio.options) == [CALIBRATED_LABEL, GLOBAL_LABEL]
    assert radio.value == CALIBRATED_LABEL
    assert not _sliders(at, f"{prefix}_threshold")
    assert not [c for c in at.caption if HELP_SENTENCE in str(c.value)]


@pytest.mark.parametrize("prefix", ["suggest", "file"])
def test_global_mode_shows_the_slider_and_the_help_sentence(monkeypatch, reports, prefix):
    at = _app(monkeypatch, FakeSession.healthy(), reports)
    at.radio(key=f"{prefix}_threshold_mode").set_value(GLOBAL_LABEL).run()

    [slider] = _sliders(at, f"{prefix}_threshold")
    assert (slider.min, slider.max, slider.step, slider.value) == (0.05, 0.95, 0.05, 0.5)
    assert [c for c in at.caption if HELP_SENTENCE in str(c.value)]

    at.radio(key=f"{prefix}_threshold_mode").set_value(CALIBRATED_LABEL).run()
    assert not _sliders(at, f"{prefix}_threshold")


def test_suggest_in_calibrated_mode_sends_no_threshold(monkeypatch, reports):
    session = FakeSession.healthy()
    at = _suggest_all(_app(monkeypatch, session, reports))

    assert not at.exception
    [call] = [c for c in session.calls if c.url.endswith("/predict/compare")]
    assert "threshold" not in call.json


def test_suggest_in_global_mode_sends_the_chosen_threshold(monkeypatch, reports):
    session = FakeSession.healthy()
    at = _app(monkeypatch, session, reports)
    at.radio(key="suggest_threshold_mode").set_value(GLOBAL_LABEL).run()
    at.slider(key="suggest_threshold").set_value(0.3).run()
    at = _suggest_all(at)

    assert not at.exception
    [call] = [c for c in session.calls if c.url.endswith("/predict/compare")]
    assert call.json["threshold"] == 0.3


def test_suggest_one_model_in_global_mode_sends_the_threshold_to_predict(monkeypatch, reports):
    session = FakeSession.healthy()
    session.routes[("POST", "/predict")] = FakeResponse(
        200,
        {
            "model": "minilm_linear",
            "tags": [{"tag": "python", "score": 0.4, "above_threshold": True}],
            "latency_ms": 1.0,
            "threshold_mode": "global",
            "threshold_used": 0.35,
        },
    )
    at = _app(monkeypatch, session, reports)
    at.radio(key="suggest_threshold_mode").set_value(GLOBAL_LABEL).run()
    at.slider(key="suggest_threshold").set_value(0.35).run()
    at = _suggest(at)

    [call] = [c for c in session.calls if c.url.endswith("/predict")]
    assert call.json["threshold"] == 0.35
    assert [c for c in at.caption if "seuil global : 0.35" in str(c.value)]


def test_file_tab_in_global_mode_sends_the_threshold_as_a_form_field(monkeypatch, reports):
    session = FakeSession.healthy()
    _with_upload(monkeypatch, FakeUpload("titles.csv", b"title\nParsing JSON\n"))
    at = _app(monkeypatch, session, reports)
    at.radio(key="file_threshold_mode").set_value(GLOBAL_LABEL).run()
    at.slider(key="file_threshold").set_value(0.25).run()
    at = _predict_file(at)

    assert not at.exception
    [call] = [c for c in session.calls if c.url.endswith("/predict/file")]
    assert call.data["threshold"] == "0.25"


def test_file_tab_in_calibrated_mode_sends_no_threshold(monkeypatch, reports):
    session = FakeSession.healthy()
    _with_upload(monkeypatch, FakeUpload("titles.csv", b"title\nParsing JSON\n"))
    _predict_file(_app(monkeypatch, session, reports))

    [call] = [c for c in session.calls if c.url.endswith("/predict/file")]
    assert "threshold" not in call.data


# --- threshold curve of the comparison tab (issue #42) -------------------------------------------

CURVE = {
    "schema_version": 1,
    "split": "val",
    "n_labelled": 879,
    "n_out_of_space": 253,
    "models": {
        "distilbert": {
            "calibrated": {},
            "points": [
                {"threshold": 0.25, "micro_f1_labelled": 0.61, "out_of_space_rate": 0.31},
                {"threshold": 0.75, "micro_f1_labelled": 0.58, "out_of_space_rate": 0.15},
            ],
        }
    },
}


def _with_curve_config(root: Path) -> None:
    config = root / "configs" / "config_v2.yaml"
    config.write_text(
        config.read_text(encoding="utf-8") + "  threshold_curve: reports/v2/threshold_curve.json\n",
        encoding="utf-8",
    )


def test_v2_comparison_tab_shows_the_curve_computed_on_val(monkeypatch, reports, served_v2):
    _with_curve_config(served_v2)
    _write(served_v2 / "reports" / "v2" / "threshold_curve.json", CURVE)
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    assert not at.exception
    page = _page_text(at)
    assert "Effet du seuil global (Val)" in page
    assert "879 questions étiquetées, 253 hors vocabulaire" in page
    assert "jamais sur le test" in page
    assert "indisponible" not in page


def test_v2_comparison_tab_degrades_gracefully_without_the_curve(monkeypatch, reports, served_v2):
    _with_curve_config(served_v2)
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    assert not at.exception
    page = _page_text(at)
    assert "Effet du seuil global (Val)" in page
    assert "make threshold-curve-v2" in page


def test_v2_comparison_tab_ignores_an_unreadable_curve(monkeypatch, reports, served_v2):
    _with_curve_config(served_v2)
    (served_v2 / "reports" / "v2" / "threshold_curve.json").write_text("{not json", "utf-8")
    at = _app(monkeypatch, FakeSession.healthy(), reports)

    assert not at.exception
    assert "make threshold-curve-v2" in _page_text(at)
