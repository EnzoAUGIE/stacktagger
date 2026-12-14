"""Hub exchange (T24): download at startup and publication, with fake clients (no network).

Seam: ``fetch_artifacts`` / ``publish_artifacts`` / ``deploy_space`` with injected downloader and
API objects.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

from stacktagger import hub
from stacktagger.hub import (
    artifact_patterns,
    build_model_card,
    deploy_space,
    fetch_artifacts,
    list_artifacts,
    list_revision_files,
    publish_artifacts,
)


class FakeApi:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def create_repo(self, **kwargs) -> None:
        self.calls.append(("create_repo", kwargs))

    def upload_folder(self, **kwargs) -> None:
        self.calls.append(("upload_folder", kwargs))


def _fill(cfg) -> None:
    models = cfg.paths.models_dir
    for rel in (
        "naive/naive.json",
        "tfidf_linear/pipeline.joblib",
        "similarity_index/index.json",
        "distilbert/distilbert.json",
        "distilbert/checkpoints/seed-42/checkpoint.json",
        "naive/x.tmp",
    ):
        path = models / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


def test_patterns_follow_the_served_models(tmp_project):
    assert artifact_patterns(tmp_project, ["naive", "minilm_linear"], similarity=True) == [
        "naive/*",
        "minilm_linear/*",
        "similarity_index/*",
    ]
    assert artifact_patterns(tmp_project, ["naive"], similarity=False) == ["naive/*"]


def test_fetch_without_repo_skips_the_hub(tmp_project, caplog):
    def boom(**_):
        raise AssertionError("must not download")

    for repo in (None, ""):
        outcome = fetch_artifacts(
            tmp_project, ["naive"], similarity=True, repo_id=repo, revision=None, downloader=boom
        )
        assert not outcome.ok and "non configuré" in outcome.reason


def test_fetch_calls_snapshot_download_with_patterns_and_revision(tmp_project):
    seen: dict = {}
    outcome = fetch_artifacts(
        tmp_project,
        ["naive", "minilm_linear"],
        similarity=True,
        repo_id="o/models",
        revision="abc123",
        downloader=lambda **kw: seen.update(kw),
    )
    assert outcome.ok
    assert seen["repo_id"] == "o/models"
    assert seen["repo_type"] == "model"
    assert seen["revision"] == "abc123"
    assert seen["local_dir"] == str(tmp_project.paths.models_dir)
    assert seen["allow_patterns"] == ["naive/*", "minilm_linear/*", "similarity_index/*"]
    assert "*/checkpoints/*" in seen["ignore_patterns"]


def test_fetch_warns_when_the_revision_is_not_pinned(tmp_project, caplog):
    seen: dict = {}
    with caplog.at_level(logging.WARNING, logger="stacktagger.hub"):
        fetch_artifacts(
            tmp_project,
            ["naive"],
            similarity=False,
            repo_id="o/m",
            revision=None,
            downloader=lambda **kw: seen.update(kw),
        )
    assert seen["revision"] == "main"
    assert "pin a commit SHA" in caplog.text


def test_fetch_failure_is_degraded_not_fatal_and_logs_no_secret(tmp_project, caplog):
    def fail(**_):
        raise OSError("401 Unauthorized for url")

    with caplog.at_level(logging.WARNING, logger="stacktagger.hub"):
        outcome = fetch_artifacts(
            tmp_project, ["naive"], similarity=True, repo_id="o/m", revision="r", downloader=fail
        )
    assert not outcome.ok and outcome.reason == "téléchargement impossible"
    assert "OSError" in caplog.text


def test_fetch_without_huggingface_hub_is_degraded(tmp_project, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # import raises ImportError
    outcome = fetch_artifacts(tmp_project, ["naive"], similarity=True, repo_id="o/m", revision="r")
    assert not outcome.ok and "huggingface_hub" in outcome.reason


def test_list_artifacts_excludes_checkpoints_tmp_and_unlisted_models(tmp_project):
    _fill(tmp_project)
    files = list_artifacts(tmp_project, ["naive", "tfidf_linear"], similarity=True)
    rel = {f.relative_to(tmp_project.paths.models_dir).as_posix() for f in files}
    assert rel == {
        "naive/naive.json",
        "tfidf_linear/pipeline.joblib",
        "similarity_index/index.json",
    }
    with_bert = list_artifacts(tmp_project, ["distilbert"], similarity=False)
    assert [f.name for f in with_bert] == ["distilbert.json"]  # never the checkpoints


def test_publish_dry_run_touches_nothing(tmp_project):
    _fill(tmp_project)
    api = FakeApi()
    files = publish_artifacts(
        tmp_project, ["naive"], similarity=True, repo_id="o/m", push=False, api=api
    )
    assert len(files) == 2 and api.calls == []


def test_publish_push_creates_the_repo_and_uploads_models_then_card(tmp_project):
    _fill(tmp_project)
    api = FakeApi()
    publish_artifacts(
        tmp_project, ["naive"], similarity=True, repo_id="o/m", private=True, push=True, api=api
    )
    names = [name for name, _ in api.calls]
    assert names == ["create_repo", "upload_folder", "upload_folder"]
    create = api.calls[0][1]
    assert create["repo_id"] == "o/m" and create["private"] is True and create["exist_ok"] is True
    models_upload = api.calls[1][1]
    assert models_upload["allow_patterns"] == ["naive/*", "similarity_index/*"]
    assert "*/checkpoints/*" in models_upload["ignore_patterns"]
    assert api.calls[2][1]["allow_patterns"] == ["README.md"]


def test_model_card_numbers_come_from_the_metrics_json(report_project):
    cfg = report_project
    card = build_model_card(cfg, ["naive", "tfidf_linear"], repo_id="o/m")
    assert card.startswith("---\n")
    assert "| naive |" in card and "| tfidf_linear |" in card
    import json

    micro = json.loads((cfg.paths.metrics_dir / "naive.json").read_text())["classification"][
        "micro_f1"
    ]
    assert f"{micro:.3f}" in card
    # a model without metrics file is n/d, never an invented number
    assert "| ghost | n/d | n/d | n/d | n/d |" in build_model_card(cfg, ["ghost"], repo_id="o/m")


def test_deploy_space_dry_run_then_push(tmp_path):
    folder = tmp_path / "space"
    (folder / "src").mkdir(parents=True)
    (folder / "Dockerfile").write_text("FROM x")
    (folder / "src" / "a.py").write_text("")
    api = FakeApi()
    assert deploy_space(folder, "o/s", push=False, api=api) == ["Dockerfile", "src/a.py"]
    assert api.calls == []
    deploy_space(folder, "o/s", push=True, api=api)
    create, upload = api.calls[0][1], api.calls[1][1]
    assert create["repo_type"] == "space" and create["space_sdk"] == "docker"
    assert create["exist_ok"] is True
    assert upload["folder_path"] == str(folder) and upload["repo_type"] == "space"


def test_hub_code_never_reads_or_names_a_token():
    for path in (Path(hub.__file__), *Path(hub.__file__).parent.glob("api/space.py")):
        text = path.read_text(encoding="utf-8")
        assert "HF_TOKEN" not in text and "get_token" not in text and "login(" not in text


@pytest.mark.parametrize("name", ["STACKTAGGER_MODELS_REPO", "STACKTAGGER_MODELS_REVISION"])
def test_env_variable_names_are_stable(name):
    assert name in (hub.MODELS_REPO_ENV, hub.MODELS_REVISION_ENV)


@pytest.mark.parametrize(
    ("backend", "ignored", "kept"),
    [
        (
            "onnx",
            ["*/encoder/model.safetensors", "*/encoder/pytorch_model.bin"],
            "*/encoder/onnx/*",
        ),
        ("torch", ["*/encoder/onnx/*"], "*/encoder/model.safetensors"),
    ],
)
def test_fetch_skips_the_files_of_the_other_backend(tmp_project, backend, ignored, kept):
    cfg = tmp_project.model_copy(
        update={"encoder": tmp_project.encoder.model_copy(update={"backend": backend})}
    )
    seen: dict = {}
    fetch_artifacts(
        cfg,
        ["minilm_linear"],
        similarity=False,
        repo_id="o/m",
        revision="r",
        downloader=lambda **kw: seen.update(kw),
    )
    assert set(ignored) <= set(seen["ignore_patterns"])
    assert kept not in seen["ignore_patterns"]
    assert "*/checkpoints/*" in seen["ignore_patterns"]


def test_list_revision_files_is_a_read_only_listing():
    class Api:
        def list_repo_files(self, **kwargs):
            self.kwargs = kwargs
            return ["a", "b"]

    api = Api()
    assert list_revision_files("o/m", "abc", api=api) == ["a", "b"]
    assert api.kwargs == {"repo_id": "o/m", "repo_type": "model", "revision": "abc"}
