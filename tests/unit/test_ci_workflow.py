"""CI workflow (T11): the test job installs the app extra for the Streamlit tests, never dl.

Seam: ``.github/workflows/ci.yml`` parsed as YAML.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
import yaml

CI_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"


def _sync_commands(job: str) -> list[str]:
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"][job]["steps"]
    return [step["run"] for step in steps if step.get("run", "").startswith("uv sync")]


def test_test_job_installs_the_app_and_serve_extras_but_not_dl():
    assert _sync_commands("test") == [
        "uv sync --locked --no-build --extra dev --extra app --extra serve"
    ]


@pytest.mark.parametrize("job", ["lint", "regression"])
def test_lint_and_regression_jobs_keep_the_dev_extra_only(job):
    assert _sync_commands(job) == ["uv sync --locked --no-build --extra dev"]


def test_ci_has_exactly_the_five_jobs():
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    assert set(workflow["jobs"]) == {"lint", "test", "regression", "docker", "render"}


def _uses() -> list[str]:
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    return [s["uses"] for j in workflow["jobs"].values() for s in j["steps"] if "uses" in s]


def test_every_action_is_pinned_by_full_sha_with_version_comment():
    import re

    lines = [ln for ln in CI_WORKFLOW.read_text(encoding="utf-8").splitlines() if "uses:" in ln]
    assert len(lines) == len(_uses()) > 0
    for line in lines:
        assert re.search(r"uses: [\w./-]+@[0-9a-f]{40}\s+#\s*v\d", line), line


def test_workflow_permissions_are_read_only():
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    assert workflow["permissions"] == {"contents": "read"}


def test_dependabot_watches_github_actions_monthly():
    config = yaml.safe_load((CI_WORKFLOW.parents[1] / "dependabot.yml").read_text(encoding="utf-8"))
    updates = {u["package-ecosystem"]: u for u in config["updates"]}
    assert updates["github-actions"]["schedule"]["interval"] == "monthly"
    assert updates["github-actions"]["directory"] == "/"


# --- render job (T26) --------------------------------------------------------------------------


def _render_job() -> tuple[list[dict], str]:
    steps = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["render"]["steps"]
    return steps, "\n".join(step.get("run", "") for step in steps)


def test_render_job_builds_both_render_images_without_push():
    steps, _ = _render_job()
    builds = [s["with"] for s in steps if s.get("uses", "").startswith("docker/build-push-action")]
    assert {b["file"] for b in builds} == {
        "deploy/render/api.Dockerfile",
        "deploy/render/ui.Dockerfile",
    }
    assert all(b["push"] is False and b["load"] is True for b in builds)
    assert {b["cache-from"] for b in builds} == {
        "type=gha,scope=render-api",
        "type=gha,scope=render-ui",
    }


def test_render_job_smoke_tests_without_any_network_access():
    _, runs = _render_job()
    containers = [ln for ln in runs.splitlines() if "docker run" in ln and "--name" in ln]
    assert len(containers) == 4
    assert all("--network none" in ln for ln in containers)
    assert "'torch', 'transformers', 'sentence_transformers'" in runs
    assert "degraded" in runs and "docker exec render-api" in runs


def test_render_job_requires_the_strict_startup_to_fail():
    _, runs = _render_job()
    assert '[ "$code" != "0" ]' in runs
    assert "grep -q 'Démarrage refusé'" in runs


def test_render_job_serves_predict_from_fake_models_in_strict_mode():
    _, runs = _render_job()
    assert "python -m tests.fixtures.build_smoke_models" in runs
    assert "smoke_models:/app/models:ro" in runs
    assert "/predict'" in runs and "s == 'ok'" in runs


@pytest.mark.parametrize("job", ["lint", "test", "regression", "render"])
def test_every_uv_sync_refuses_to_build_from_source(job):
    commands = _sync_commands(job)
    assert commands
    assert all("--locked" in c and "--no-build" in c for c in commands)


# --- couverture et garde-fou de dérive (T29) ---------------------------------------------------


def test_test_job_fails_under_95_percent_coverage():
    steps = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["test"]["steps"]
    runs = [s["run"] for s in steps if s.get("run", "").startswith("uv run --no-sync pytest")]
    assert runs == [
        "uv run --no-sync pytest -q --cov=stacktagger --cov-report=term-missing"
        " --cov-report=xml --cov-fail-under=95"
    ]
    pyproject = tomllib.loads((CI_WORKFLOW.parents[2] / "pyproject.toml").read_text("utf-8"))
    assert pyproject["tool"]["coverage"]["report"]["fail_under"] == 95


def test_ci_does_not_run_the_drift_guard():
    text = CI_WORKFLOW.read_text(encoding="utf-8")
    assert "drift_guard" not in text
    assert "drift_recent" not in text
