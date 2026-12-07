"""Guards of the M1 non-regression gate: the floor cannot be lowered, the CI job runs it."""

from __future__ import annotations

from pathlib import Path

import yaml

from stacktagger.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
REGRESSION_TEST = REPO_ROOT / "tests" / "integration" / "test_tfidf_linear_regression.py"
FLOOR = 0.58  # value agreed for T05/T13; raising it is allowed, lowering it is not


def test_regression_floor_is_not_weakened():
    assert load_config().regression.min_val_micro_f1 >= FLOOR


def test_m1_regression_test_carries_the_regression_marker():
    assert "@pytest.mark.regression" in REGRESSION_TEST.read_text(encoding="utf-8")


def test_ci_regression_job_runs_the_marker_without_the_dl_extra():
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    commands = [step.get("run", "") for step in workflow["jobs"]["regression"]["steps"]]
    assert any("pytest" in c and "-m regression" in c for c in commands)
    assert not any("--extra dl" in c for c in commands)


def test_ci_regression_job_runs_offline_from_hugging_face():
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    assert workflow["jobs"]["regression"].get("env", {}).get("HF_HUB_OFFLINE") == "1"
