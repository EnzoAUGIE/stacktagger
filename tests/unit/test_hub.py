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


# --- v2 generation: everything lives under ``v2/`` of the same repository (T28) ----------------


@pytest.fixture
def v2(tmp_project):
    from tests.fixtures.reports_v2.builders import v2_config

    return v2_config(tmp_project)


def test_subfolder_is_empty_in_v1_and_the_generation_name_in_v2(tmp_project, v2):
    assert hub.hub_subfolder(tmp_project) == ""
    assert hub.hub_subfolder(v2) == "v2"


def test_v2_publish_goes_to_the_v2_folder_and_leaves_the_root_card_alone(v2):
    _fill(v2)
    api = FakeApi()
    files = publish_artifacts(v2, ["naive"], similarity=True, repo_id="o/m", push=True, api=api)
    assert [name for name, _ in api.calls] == ["create_repo", "upload_folder", "upload_folder"]
    models_upload, card_upload = api.calls[1][1], api.calls[2][1]
    assert models_upload["path_in_repo"] == "v2"
    assert models_upload["folder_path"] == str(v2.paths.models_dir)
    assert models_upload["allow_patterns"] == ["naive/*", "similarity_index/*"]
    assert (
        card_upload["path_in_repo"] == "v2"
    )  # the card lands at v2/README.md, never at /README.md
    assert card_upload["allow_patterns"] == ["README.md"]
    assert {f.relative_to(v2.paths.models_dir).as_posix() for f in files} == {
        "naive/naive.json",
        "similarity_index/index.json",
    }


def test_v1_publish_calls_are_unchanged_by_the_v2_support(tmp_project):
    _fill(tmp_project)
    api = FakeApi()
    publish_artifacts(tmp_project, ["naive"], similarity=True, repo_id="o/m", push=True, api=api)
    for _, call in api.calls[1:]:
        assert "path_in_repo" not in call


def test_v2_dry_run_never_imports_the_hub_client(v2, monkeypatch):
    _fill(v2)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    files = publish_artifacts(v2, ["naive"], similarity=True, repo_id="o/m", push=False)
    assert files and all(v2.paths.models_dir in f.parents for f in files)


def test_v2_fetch_asks_for_the_v2_prefix_and_downloads_next_to_models_v2(v2):
    seen: dict = {}
    outcome = fetch_artifacts(
        v2,
        ["naive", "minilm_linear"],
        similarity=True,
        repo_id="o/models",
        revision="abc123",
        downloader=lambda **kw: seen.update(kw),
    )
    assert outcome.ok
    assert seen["allow_patterns"] == ["v2/naive/*", "v2/minilm_linear/*", "v2/similarity_index/*"]
    assert seen["local_dir"] == str(v2.paths.models_dir.parent)
    assert "*/checkpoints/*" in seen["ignore_patterns"]


def test_v2_model_card_uses_the_v2_metrics_and_cards(v2, tmp_project):
    import json

    metrics = v2.paths.metrics_dir / "naive.json"
    metrics.parent.mkdir(parents=True)
    metrics.write_text(
        json.dumps(
            {
                "classification": {"micro_f1": 0.4321, "macro_f1": 0.3},
                "ranking": {"precision_at_1": 0.2, "recall_at_3": 0.1},
            }
        ),
        encoding="utf-8",
    )
    cards = v2.root / "docs" / "model_cards"
    cards.mkdir(parents=True)
    (cards / "naive_v2.md").write_text("# Naive v2\n\ncarte v2\n", encoding="utf-8")
    (cards / "naive.md").write_text("# Naive v1\n\ncarte v1\n", encoding="utf-8")
    card = build_model_card(v2, ["naive"], repo_id="o/m")
    assert "0.432" in card and "carte v2" in card and "carte v1" not in card
    assert "test récent" in card


def _export_onnx(cfg) -> None:
    folder = cfg.paths.models_dir / "minilm_linear" / "encoder" / "onnx"
    folder.mkdir(parents=True)
    for name in ("model.onnx", "onnx_encoder.json"):
        (folder / name).write_bytes(b"x")


def test_v2_onnx_publication_goes_to_the_v2_folder(v2):
    _export_onnx(v2)
    api = FakeApi()
    api.upload_folder = lambda **kw: (
        api.calls.append(("upload_folder", kw)) or type("Commit", (), {"oid": "f" * 40})
    )
    outcome = hub.publish_onnx(v2, repo_id="o/m", push=True, api=api)
    [(_, call)] = api.calls
    assert call["path_in_repo"] == "v2"
    assert call["folder_path"] == str(v2.paths.models_dir)
    assert outcome.commit_sha == "f" * 40


def test_v2_onnx_files_are_prefixed_in_the_repository_only(v2, tmp_project):
    local = hub.onnx_artifacts(v2)
    assert hub.onnx_repo_files(v2) == [f"v2/{name}" for name in local]
    assert hub.onnx_repo_files(tmp_project) == hub.onnx_artifacts(tmp_project)


def test_the_v2_script_lists_only_models_v2_paths_in_its_dry_run(v2, monkeypatch, caplog):
    import importlib.util

    from tests.conftest import REPO_ROOT

    _fill(v2)
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(v2.root / "configs" / "config_v2.yaml"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # a dry run never imports it
    spec = importlib.util.spec_from_file_location(
        "publish_models_hf_v2", REPO_ROOT / "scripts" / "publish_models_hf.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    with caplog.at_level(logging.INFO):
        assert script.main([]) == 0
    listed = [r.getMessage().strip() for r in caplog.records if r.getMessage().startswith("  ")]
    assert listed and all(line.startswith("models/v2/") for line in listed)
    assert not any("checkpoints" in line for line in listed)
