"""Docker configuration guards (T12): Dockerfiles, compose, .dockerignore and the CI docker job.

Static checks only (no Docker daemon needed): the files are read as text or parsed as YAML.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
API_DOCKERFILE = ROOT / "docker" / "api.Dockerfile"
APP_DOCKERFILE = ROOT / "docker" / "app.Dockerfile"
COMPOSE = ROOT / "docker-compose.yml"
DOCKERIGNORE = ROOT / ".dockerignore"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

FORBIDDEN_IN_CONTEXT = ("data", "models", "mlruns", ".env", "notebooks", ".claude", ".git")


def _instructions(dockerfile: Path) -> list[str]:
    """Dockerfile instructions with line continuations joined and comments dropped."""
    lines = [
        line
        for line in dockerfile.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]
    return [i.strip() for i in re.split(r"(?<!\\)\n", "\n".join(lines)) if i.strip()]


def _compose() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def _service(name: str) -> dict[str, Any]:
    return _compose()["services"][name]


def _ci_job(name: str) -> dict[str, Any]:
    return yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"][name]


# --- .dockerignore ------------------------------------------------------------------------


def _dockerignore_rules() -> list[str]:
    return [
        line.strip()
        for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_dockerignore_is_an_allow_list():
    assert _dockerignore_rules()[0] == "*"


@pytest.mark.parametrize("path", FORBIDDEN_IN_CONTEXT)
def test_dockerignore_never_reincludes_private_or_heavy_paths(path):
    reincluded = [r[1:].strip("/") for r in _dockerignore_rules() if r.startswith("!")]
    assert not any(r == path or r.startswith(f"{path}/") for r in reincluded)


# --- Dockerfiles --------------------------------------------------------------------------


@pytest.mark.parametrize("dockerfile", [API_DOCKERFILE, APP_DOCKERFILE], ids=["api", "app"])
def test_dockerfile_runs_as_non_root_with_healthcheck_and_exec_cmd(dockerfile):
    instructions = _instructions(dockerfile)
    users = [i.split()[1] for i in instructions if i.startswith("USER ")]
    assert users, "no USER instruction"
    assert users[-1] not in {"root", "0"}
    assert any(i.startswith("HEALTHCHECK ") for i in instructions)
    cmds = [i for i in instructions if i.startswith("CMD ")]
    assert cmds and cmds[-1].startswith("CMD [")


@pytest.mark.parametrize("dockerfile", [API_DOCKERFILE, APP_DOCKERFILE], ids=["api", "app"])
def test_dockerfile_never_copies_data_models_or_reports(dockerfile):
    copies = [i for i in _instructions(dockerfile) if i.startswith("COPY ")]
    for copy in copies:
        sources = [s for s in copy.split()[1:-1] if not s.startswith("--")]
        assert not any(
            s.strip("./").split("/")[0] in {"models", "data", "reports", "mlruns"} for s in sources
        ), copy


def test_api_image_is_offline_and_installs_cpu_torch():
    text = API_DOCKERFILE.read_text(encoding="utf-8")
    for env in ("HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "TOKENIZERS_PARALLELISM=false"):
        assert env in text
    assert "https://download.pytorch.org/whl/cpu" in text
    assert "uv export --frozen" in text
    assert "torch.version.cuda is None" in text
    assert "PYTHONWARNINGS=" in text  # #25: resource_tracker lines filtered at shutdown


def test_app_image_has_no_models_dir():
    assert "MODELS_DIR" not in APP_DOCKERFILE.read_text(encoding="utf-8")


# --- docker-compose.yml -------------------------------------------------------------------


def test_api_service_mounts_models_and_reports_read_only():
    api = _service("api")
    assert set(api["volumes"]) == {"./models:/app/models:ro", "./reports:/app/reports:ro"}
    assert api["init"] is True
    assert api["restart"] == "unless-stopped"
    assert api["ports"] == ["8000:8000"]


def test_app_service_talks_to_the_api_and_only_mounts_reports():
    app = _service("app")
    assert app["environment"]["API_URL"] == "http://api:8000"
    assert "MODELS_DIR" not in app["environment"]
    assert app["volumes"] == ["./reports:/app/reports:ro"]
    assert app["depends_on"]["api"]["condition"] == "service_healthy"
    assert app["ports"] == ["8501:8501"]


def test_mlflow_service_is_behind_a_profile():
    mlflow = _service("mlflow")
    assert mlflow["profiles"] == ["mlflow"]
    assert mlflow["ports"] == ["5000:5000"]
    assert "./mlruns:/app/mlruns" in mlflow["volumes"]


# --- CI -----------------------------------------------------------------------------------


def _builds() -> list[dict[str, Any]]:
    return [
        step["with"]
        for step in _ci_job("docker")["steps"]
        if step.get("uses", "").startswith("docker/build-push-action")
    ]


def test_docker_job_builds_both_images_without_push():
    builds = [b for b in _builds() if "file" in b]
    assert {b["file"] for b in builds} == {"docker/api.Dockerfile", "docker/app.Dockerfile"}
    assert all(b["push"] is False for b in builds)
    assert all(b["cache-from"].startswith("type=gha") for b in builds)


def test_docker_job_builds_the_two_space_images_without_push_from_the_staged_contexts():
    builds = [b for b in _builds() if "file" not in b]  # the Dockerfile is in the context
    assert {b["context"] for b in builds} == {
        "${{ runner.temp }}/hf_spaces/api",
        "${{ runner.temp }}/hf_spaces/ui",
    }
    assert all(b["push"] is False and b["load"] is True for b in builds)
    runs = "\n".join(step.get("run", "") for step in _ci_job("docker")["steps"])
    assert 'deploy_hf_spaces.sh stage "$RUNNER_TEMP/hf_spaces"' in runs
    assert "STACKTAGGER_MODELS_REPO=" in runs and "7860" in runs
    assert "HF_TOKEN" not in CI_WORKFLOW.read_text(encoding="utf-8")


def test_docker_job_checks_degraded_health_without_models():
    runs = "\n".join(step.get("run", "") for step in _ci_job("docker")["steps"])
    assert "--init" in runs
    assert "/models" not in runs
    assert "'degraded'" in runs


def test_test_job_does_not_install_dl():
    syncs = [s["run"] for s in _ci_job("test")["steps"] if s.get("run", "").startswith("uv sync")]
    assert syncs and all("--extra dl" not in s for s in syncs)


# --- Installations with hashes, wheels only (Sonar S8541, S8544) -----------------------------

HASHED_DOCKERFILES = [
    "docker/api.Dockerfile",
    "docker/app.Dockerfile",
    "deploy/render/api.Dockerfile",
    "deploy/render/ui.Dockerfile",
    "deploy/hf_space_api/Dockerfile",
    "deploy/hf_space_ui/Dockerfile",
]


@pytest.mark.parametrize("dockerfile", HASHED_DOCKERFILES)
def test_dependencies_are_installed_from_the_lock_hashes_and_wheels_only(dockerfile):
    text = (ROOT / dockerfile).read_text(encoding="utf-8")
    assert "--no-hashes" not in text
    assert "--require-hashes" in text
    assert "--no-build" in text


@pytest.mark.parametrize("dockerfile", HASHED_DOCKERFILES)
def test_every_uv_pip_install_forbids_building_from_source(dockerfile):
    text = (ROOT / dockerfile).read_text(encoding="utf-8").replace("\\\n", " ")
    installs = [line for line in text.splitlines() if "uv pip install" in line]
    assert installs
    assert all("--no-build" in line for line in installs)
