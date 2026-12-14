"""Space entry point (T24): download, then serve; a failed download never stops the startup."""

from __future__ import annotations

import logging

import pytest

from stacktagger.api import main as api_main
from stacktagger.api import space
from stacktagger.api.logging import UVICORN_ACCESS_LOGGER, UVICORN_LOGGERS
from stacktagger.hub import FetchOutcome


def _patch(monkeypatch, tmp_project, outcome: FetchOutcome, calls: dict) -> None:
    monkeypatch.setattr(space, "load_config", lambda: tmp_project)
    import shutil

    from tests.conftest import REAL_SERVING_PATH

    shutil.copy(REAL_SERVING_PATH, tmp_project.paths.serving)

    def fake_fetch(cfg, models, **kw):
        calls["fetch"] = (list(models), kw)
        return outcome

    monkeypatch.setattr(space, "fetch_artifacts", fake_fetch)
    monkeypatch.setattr(space, "serve", lambda: calls.setdefault("served", True) and 0)


def test_main_downloads_with_env_then_serves(monkeypatch, tmp_project):
    calls: dict = {}
    _patch(monkeypatch, tmp_project, FetchOutcome(True, ""), calls)
    monkeypatch.setenv("STACKTAGGER_MODELS_REPO", "o/models")
    monkeypatch.setenv("STACKTAGGER_MODELS_REVISION", "sha1")

    assert space.main() == 0

    models, kw = calls["fetch"]
    assert "minilm_linear" in models
    assert kw["repo_id"] == "o/models" and kw["revision"] == "sha1" and kw["similarity"] is True
    assert calls["served"]


def test_failed_download_still_serves_in_degraded_mode(monkeypatch, tmp_project, caplog):
    calls: dict = {}
    _patch(monkeypatch, tmp_project, FetchOutcome(False, "téléchargement impossible"), calls)
    monkeypatch.delenv("STACKTAGGER_MODELS_REPO", raising=False)

    with caplog.at_level(logging.WARNING, logger="stacktagger.api.space"):
        assert space.main() == 0

    assert calls["served"]
    assert calls["fetch"][1]["repo_id"] is None
    assert "continuing with local models" in caplog.text


# --- Render (T26): $PORT and strict startup ----------------------------------------------------


@pytest.fixture(autouse=True)
def _restore_logging():
    """``space.main`` configures the root and uvicorn loggers: undo it after each test."""
    names = ("", *UVICORN_LOGGERS, UVICORN_ACCESS_LOGGER)
    loggers = [logging.getLogger(name) for name in names]
    saved = [(lg, list(lg.handlers), lg.propagate, lg.disabled, lg.level) for lg in loggers]
    yield
    for lg, handlers, propagate, disabled, level in saved:
        lg.handlers[:] = handlers
        lg.propagate, lg.disabled = propagate, disabled
        lg.setLevel(level)


@pytest.fixture(autouse=True)
def _no_deployment_env(monkeypatch):
    """The developer's own shell must not leak into these tests."""
    for name in (space.PORT_ENV, space.REQUIRE_HEALTHY_ENV, "STACKTAGGER_MODELS_REVISION"):
        monkeypatch.delenv(name, raising=False)


def _record_serve(monkeypatch, calls: dict) -> None:
    def fake_serve(**kwargs):
        calls["served"] = kwargs
        return 0

    monkeypatch.setattr(space, "serve", fake_serve)


def test_port_is_passed_to_the_server(monkeypatch, tmp_project):
    calls: dict = {}
    _patch(monkeypatch, tmp_project, FetchOutcome(True, ""), calls)
    _record_serve(monkeypatch, calls)
    monkeypatch.setenv("PORT", "12345")

    assert space.main() == 0
    assert calls["served"] == {"port": 12345, "require_healthy": False}


def test_port_env_reaches_uvicorn(monkeypatch, tmp_project):
    calls: dict = {}
    _patch(monkeypatch, tmp_project, FetchOutcome(True, ""), calls)
    monkeypatch.setattr(space, "serve", api_main.main)
    monkeypatch.setattr(api_main, "load_config", lambda: tmp_project)
    monkeypatch.setattr(api_main.uvicorn, "run", lambda app, **kw: calls.update(uvicorn=kw))
    monkeypatch.setenv("PORT", "12345")

    assert space.main() == 0
    assert calls["uvicorn"]["port"] == 12345


@pytest.mark.parametrize("value", ["abc", "0", "65536", "-1", "80.5"])
def test_invalid_port_exits_with_1_and_a_clear_message(monkeypatch, tmp_project, caplog, value):
    calls: dict = {}
    _patch(monkeypatch, tmp_project, FetchOutcome(True, ""), calls)
    monkeypatch.setenv("PORT", value)

    with caplog.at_level(logging.ERROR, logger="stacktagger.api.space"):
        assert space.main() == 1

    assert "served" not in calls and "fetch" not in calls
    assert "PORT" in caplog.text and value in caplog.text


def test_invalid_strict_flag_exits_with_1(monkeypatch, tmp_project, caplog):
    calls: dict = {}
    _patch(monkeypatch, tmp_project, FetchOutcome(True, ""), calls)
    monkeypatch.setenv("STACKTAGGER_REQUIRE_HEALTHY", "yes")

    assert space.main() == 1
    assert "served" not in calls
    assert "STACKTAGGER_REQUIRE_HEALTHY" in caplog.text


def test_strict_mode_is_passed_to_the_server(monkeypatch, tmp_project):
    calls: dict = {}
    _patch(monkeypatch, tmp_project, FetchOutcome(True, ""), calls)
    _record_serve(monkeypatch, calls)
    monkeypatch.setenv("STACKTAGGER_REQUIRE_HEALTHY", "1")
    monkeypatch.setenv("STACKTAGGER_MODELS_REPO", "o/models")
    monkeypatch.setenv("STACKTAGGER_MODELS_REVISION", "sha1")

    assert space.main() == 0
    assert calls["served"] == {"port": None, "require_healthy": True}


def test_strict_mode_refuses_an_unpinned_revision_before_serving(monkeypatch, tmp_project, caplog):
    calls: dict = {}
    _patch(monkeypatch, tmp_project, FetchOutcome(True, ""), calls)
    monkeypatch.setenv("STACKTAGGER_REQUIRE_HEALTHY", "1")
    monkeypatch.setenv("STACKTAGGER_MODELS_REPO", "o/models")

    assert space.main() == 1
    assert "served" not in calls and "fetch" not in calls
    assert "Démarrage refusé" in caplog.text and "révision non épinglée" in caplog.text


def test_strict_mode_refuses_a_failed_download(monkeypatch, tmp_project, caplog):
    calls: dict = {}
    _patch(monkeypatch, tmp_project, FetchOutcome(False, "téléchargement impossible"), calls)
    monkeypatch.setenv("STACKTAGGER_REQUIRE_HEALTHY", "1")
    monkeypatch.setenv("STACKTAGGER_MODELS_REPO", "o/models")
    monkeypatch.setenv("STACKTAGGER_MODELS_REVISION", "sha1")

    assert space.main() == 1
    assert "served" not in calls
    assert "Démarrage refusé" in caplog.text and "téléchargement impossible" in caplog.text


def test_strict_mode_with_mounted_models_skips_the_download_and_serves(monkeypatch, tmp_project):
    calls: dict = {}
    _patch(monkeypatch, tmp_project, FetchOutcome(False, "dépôt non configuré"), calls)
    _record_serve(monkeypatch, calls)
    monkeypatch.setenv("STACKTAGGER_REQUIRE_HEALTHY", "1")
    monkeypatch.setenv("STACKTAGGER_MODELS_REPO", "")

    assert space.main() == 0
    assert calls["served"]["require_healthy"] is True
