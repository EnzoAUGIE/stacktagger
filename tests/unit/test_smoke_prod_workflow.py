"""Workflow ``smoke-prod`` (T29.3): nightly + manual, no secret, minimal permissions."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "smoke-prod.yml"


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


def test_permissions_are_minimal():
    assert _workflow()["permissions"] == {"contents": "read"}


def test_every_action_is_pinned_by_sha_with_version_comment():
    lines = [ln for ln in WORKFLOW.read_text(encoding="utf-8").splitlines() if "uses:" in ln]
    assert lines
    for line in lines:
        assert re.search(r"uses: [\w./-]+@[0-9a-f]{40}\s+#\s*v\d", line), line


def test_jobs_have_a_timeout():
    assert all("timeout-minutes" in job for job in _workflow()["jobs"].values())


def test_no_secret_and_no_expression_interpolation():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "secrets." not in text
    assert all("${{" not in run for run in _runs())


def test_calls_render_over_https_with_the_known_title_and_an_existing_module():
    (run,) = _runs()
    assert "--base-url https://stacktagger-api.onrender.com" in run
    assert '--title "How do I merge two dictionaries in Python?"' in run
    assert "--expect-tag python" in run and "--wake-budget 180" in run
    assert "stacktagger.smoke_prod" in run
    assert (ROOT / "src" / "stacktagger" / "smoke_prod.py").is_file()


def test_runs_without_installing_the_project():
    assert not any("uv " in run or "pip " in run for run in _runs())


def test_checkout_does_not_persist_credentials():
    checkout = next(s for s in _steps() if s.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"] == {"persist-credentials": False}
