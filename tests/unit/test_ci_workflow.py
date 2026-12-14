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
