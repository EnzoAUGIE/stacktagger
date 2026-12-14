"""CI workflow (T11): the test job installs the app extra for the Streamlit tests, never dl.

Seam: ``.github/workflows/ci.yml`` parsed as YAML.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

CI_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"


def _sync_commands(job: str) -> list[str]:
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"][job]["steps"]
    return [step["run"] for step in steps if step.get("run", "").startswith("uv sync")]


def test_test_job_installs_the_app_extra_but_not_dl():
    assert _sync_commands("test") == ["uv sync --locked --extra dev --extra app"]


@pytest.mark.parametrize("job", ["lint", "regression"])
def test_lint_and_regression_jobs_keep_the_dev_extra_only(job):
    assert _sync_commands(job) == ["uv sync --locked --extra dev"]


def test_ci_has_exactly_the_four_jobs():
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    assert set(workflow["jobs"]) == {"lint", "test", "regression", "docker"}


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
