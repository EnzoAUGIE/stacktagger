"""Space entry point (T24): download, then serve; a failed download never stops the startup."""

from __future__ import annotations

import logging

from stacktagger.api import space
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
