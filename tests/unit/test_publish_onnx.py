"""Publication of the ONNX encoder alone (``--onnx``, ``--verify-revision``), with a fake Hub."""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from stacktagger.config import Config
from stacktagger.hub import publish_artifacts, publish_onnx
from tests.conftest import REPO_ROOT

SHA = "a" * 40
META = "minilm_linear/encoder/onnx/onnx_encoder.json"
GRAPH = "minilm_linear/encoder/onnx/model.onnx"


class FakeApi:
    def __init__(self, files: list[str] | None = None) -> None:
        self.files = files or []
        self.calls: list[tuple[str, dict]] = []

    def upload_folder(self, **kwargs):
        self.calls.append(("upload_folder", kwargs))
        return SimpleNamespace(oid=SHA)

    def list_repo_files(self, **kwargs):
        self.calls.append(("list_repo_files", kwargs))
        return self.files


@pytest.fixture
def exported(tmp_project: Config) -> Config:
    """``tmp_project`` with both graphs exported (dummy bytes)."""
    folder = tmp_project.paths.models_dir / "minilm_linear" / "encoder" / "onnx"
    folder.mkdir(parents=True)
    for name in ("model.onnx", "model_int8.onnx", "onnx_encoder.json"):
        (folder / name).write_bytes(b"x")
    return tmp_project


def _relative(cfg: Config, files) -> set[str]:
    return {f.relative_to(cfg.paths.models_dir).as_posix() for f in files}


def test_dry_run_lists_the_two_files_without_hub_client_or_network(exported, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # any import would fail
    api = FakeApi()
    outcome = publish_onnx(exported, repo_id="o/m", api=api)
    assert _relative(exported, outcome.files) == {META, GRAPH}
    assert outcome.commit_sha is None and api.calls == []


def test_push_uploads_only_the_metadata_and_the_configured_graph(exported):
    api = FakeApi()
    outcome = publish_onnx(exported, repo_id="o/m", push=True, api=api)
    [(name, call)] = api.calls
    assert name == "upload_folder"
    assert sorted(call["allow_patterns"]) == sorted([META, GRAPH])
    assert call["repo_id"] == "o/m" and call["repo_type"] == "model"
    assert call["folder_path"] == str(exported.paths.models_dir)
    assert call["commit_message"] == "Ajout de l'encodeur ONNX de minilm_linear (T26)"
    assert outcome.commit_sha == SHA


def test_publishing_before_the_export_says_how_to_export(tmp_project):
    with pytest.raises(FileNotFoundError, match="make export-onnx"):
        publish_onnx(tmp_project, repo_id="o/m")


@pytest.fixture
def script(exported, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(exported.root / "configs" / "config.yaml"))
    spec = importlib.util.spec_from_file_location(
        "publish_models_hf_onnx", REPO_ROOT / "scripts" / "publish_models_hf.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_onnx_is_a_dry_run_by_default(script, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with caplog.at_level(logging.INFO):
        assert script.main(["--onnx"]) == 0
    assert META in caplog.text and GRAPH in caplog.text
    assert "model_int8" not in caplog.text
    assert "STACKTAGGER_MODELS_REVISION" not in caplog.text


def test_script_onnx_push_prints_the_revision_to_pin(script, monkeypatch, caplog):
    api = FakeApi()
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: api))
    with caplog.at_level(logging.INFO):
        assert script.main(["--onnx", "--push"]) == 0
    assert f"STACKTAGGER_MODELS_REVISION: {SHA}" in caplog.text
    assert f"value: {SHA}" in caplog.text
    assert [name for name, _ in api.calls] == ["upload_folder"]


@pytest.mark.parametrize(("files", "code"), [([META, GRAPH], 0), ([META], 1), ([], 1)])
def test_script_verify_revision_checks_the_onnx_files(script, monkeypatch, files, code):
    api = FakeApi(files)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: api))
    assert script.main(["--verify-revision", SHA]) == code
    [(name, call)] = api.calls  # read only
    assert name == "list_repo_files" and call["revision"] == SHA


def test_script_verify_revision_never_uploads_even_with_push(script, monkeypatch):
    api = FakeApi([META, GRAPH])
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: api))
    assert script.main(["--verify-revision", SHA, "--onnx", "--push"]) == 0
    assert [name for name, _ in api.calls] == ["list_repo_files"]


# --- full publication (without --onnx) ---------------------------------------------------------


class FullPublishApi(FakeApi):
    """Records what ``upload_folder`` would send, filtered with the Hub client's own rules."""

    def __init__(self) -> None:
        super().__init__()
        self.uploaded: set[str] = set()

    def create_repo(self, **kwargs):
        self.calls.append(("create_repo", kwargs))

    def upload_folder(self, **kwargs):
        from huggingface_hub.utils import filter_repo_objects

        root = Path(kwargs["folder_path"])
        files = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
        self.uploaded |= set(
            filter_repo_objects(
                files,
                allow_patterns=kwargs.get("allow_patterns"),
                ignore_patterns=kwargs.get("ignore_patterns"),
            )
        )
        return super().upload_folder(**kwargs)


@pytest.mark.parametrize("selected", ["model.onnx", "model_int8.onnx"])
def test_full_publication_never_uploads_the_rejected_graph(exported, selected):
    onnx = exported.encoder.onnx.model_copy(update={"file": selected})
    cfg = exported.model_copy(
        update={"encoder": exported.encoder.model_copy(update={"onnx": onnx})}
    )
    rejected = ({"model.onnx", "model_int8.onnx"} - {selected}).pop()
    folder = "minilm_linear/encoder/onnx"
    (cfg.paths.models_dir / folder / "model.onnx.bak").write_bytes(b"x")  # any stray file
    kept = {f"{folder}/onnx_encoder.json", f"{folder}/{selected}"}

    dry_run = publish_artifacts(cfg, ["minilm_linear"], similarity=False, repo_id="o/m")
    assert _relative(cfg, dry_run) == kept

    api = FullPublishApi()
    publish_artifacts(cfg, ["minilm_linear"], similarity=False, repo_id="o/m", push=True, api=api)
    assert {name for name in api.uploaded if name.startswith(folder)} == kept
    assert f"{folder}/{rejected}" not in api.uploaded
