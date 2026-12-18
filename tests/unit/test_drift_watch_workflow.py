"""Workflow ``drift-watch`` (T29.7): scheduled monitoring, never blocking for pull requests."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "drift-watch.yml"


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps() -> list[dict]:
    return [s for job in _workflow()["jobs"].values() for s in job["steps"]]


def _runs() -> list[str]:
    return [s["run"] for s in _steps() if "run" in s]


def test_triggers_are_exactly_schedule_and_manual_dispatch():
    wf = _workflow()
    triggers = wf.get("on", wf.get(True))
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert len(triggers["schedule"]) == 1 and triggers["schedule"][0]["cron"]
    assert not triggers["workflow_dispatch"]  # no inputs


def test_permissions_are_read_only():
    assert _workflow()["permissions"] == {"contents": "read"}


def test_every_action_is_pinned_by_sha_with_version_comment():
    lines = [ln for ln in WORKFLOW.read_text(encoding="utf-8").splitlines() if "uses:" in ln]
    assert len(lines) == 2
    for line in lines:
        assert re.search(r"uses: [\w./-]+@[0-9a-f]{40}\s+#\s*v\d", line), line


def test_jobs_have_a_timeout_and_nothing_hides_a_failure():
    wf = _workflow()
    assert all("timeout-minutes" in job for job in wf["jobs"].values())
    assert "continue-on-error" not in WORKFLOW.read_text(encoding="utf-8")


def test_no_secret_and_no_expression_interpolation_in_commands():
    assert "secrets." not in WORKFLOW.read_text(encoding="utf-8")
    assert all("${{" not in run for run in _runs())


def test_runs_the_guard_module_which_exists():
    assert "uv run --no-sync python -m stacktagger.drift_guard" in _runs()
    assert (ROOT / "src" / "stacktagger" / "drift_guard.py").is_file()


def test_installs_the_base_dependencies_without_the_dl_extra():
    syncs = [run for run in _runs() if run.startswith("uv sync")]
    assert syncs == ["uv sync --locked --no-build"]
    assert "--extra" not in syncs[0]


def test_does_not_re_evaluate_any_model():
    text = WORKFLOW.read_text(encoding="utf-8")
    for forbidden in ("make drift", "stacktagger.drift ", "stacktagger.evaluate", "make evaluate"):
        assert forbidden not in text


def test_checkout_does_not_persist_credentials():
    checkout = next(s for s in _steps() if s.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"] == {"persist-credentials": False}
