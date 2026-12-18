"""The prepared (not applied) Render patch for the v2 generation."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCH = REPO_ROOT / "deploy" / "render" / "render_v2.patch"
RENDER_YAML = REPO_ROOT / "render.yaml"
DOCKERFILE = REPO_ROOT / "deploy" / "render" / "api.Dockerfile"
EXPECTED_FILES = {"render.yaml", "deploy/render/api.Dockerfile"}


def _patch_text() -> str:
    return PATCH.read_text(encoding="utf-8")


def _touched_files() -> set[str]:
    return set(re.findall(r"^diff --git a/(\S+) b/\S+$", _patch_text(), flags=re.MULTILINE))


def test_the_patch_touches_only_render_yaml_and_the_api_dockerfile():
    assert _touched_files() == EXPECTED_FILES


def test_the_patch_sets_the_v2_config_and_a_revision_placeholder():
    text = _patch_text()
    assert "+      - key: STACKTAGGER_CONFIG" in text
    assert "/app/configs/config_v2.yaml" in text
    assert re.search(r"^\+\s+value: \"<SHA_V2", text, flags=re.MULTILINE)
    assert "+        - reports/v2/metrics/**" in text


def test_the_patch_copies_the_v2_metrics_into_the_image():
    assert re.search(
        r"^\+COPY --chown=10001:10001 reports/v2/metrics/ \./reports/v2/metrics/$",
        _patch_text(),
        flags=re.MULTILINE,
    )


def test_the_patch_applies_to_the_current_files(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    work = tmp_path / "repo"
    for rel in EXPECTED_FILES:
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(RENDER_YAML, work / "render.yaml")
    shutil.copy(DOCKERFILE, work / "deploy/render/api.Dockerfile")
    # ``git apply --check`` works outside a repository; if the files are already patched
    # (after Enzo applied it), the check is meaningless and skipped.
    if "config_v2.yaml" in RENDER_YAML.read_text(encoding="utf-8"):
        pytest.skip("the patch has already been applied")
    result = subprocess.run(
        ["git", "apply", "--check", str(PATCH)], cwd=work, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_applied_to_a_copy_the_blueprint_stays_valid_and_consistent(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    if "config_v2.yaml" in RENDER_YAML.read_text(encoding="utf-8"):
        pytest.skip("the patch has already been applied")
    work = tmp_path / "repo"
    (work / "deploy" / "render").mkdir(parents=True)
    shutil.copy(RENDER_YAML, work / "render.yaml")
    shutil.copy(DOCKERFILE, work / "deploy/render/api.Dockerfile")
    subprocess.run(["git", "apply", str(PATCH)], cwd=work, check=True, capture_output=True)
    blueprint = yaml.safe_load((work / "render.yaml").read_text(encoding="utf-8"))
    api = next(s for s in blueprint["services"] if s["name"] == "stacktagger-api")
    env = {item["key"]: item["value"] for item in api["envVars"]}
    assert env["STACKTAGGER_CONFIG"] == "/app/configs/config_v2.yaml"
    assert env["STACKTAGGER_MODELS_REVISION"].startswith("<SHA_V2")
    assert "reports/v2/metrics/**" in api["buildFilter"]["paths"]
    assert "reports/v2/metrics/" in (work / "deploy/render/api.Dockerfile").read_text(
        encoding="utf-8"
    )


def test_a_blueprint_that_declares_config_v2_makes_the_image_copy_the_v2_metrics():
    """Holds before the patch (vacuous) and after Enzo applied it."""
    if "config_v2.yaml" in RENDER_YAML.read_text(encoding="utf-8"):
        assert "reports/v2/metrics/" in DOCKERFILE.read_text(encoding="utf-8")


def test_the_deployment_guide_documents_the_switch_to_v2():
    guide = (REPO_ROOT / "docs" / "deployment.md").read_text(encoding="utf-8")
    assert "Passage à la génération v2" in guide
    assert "git apply --check deploy/render/render_v2.patch" in guide
