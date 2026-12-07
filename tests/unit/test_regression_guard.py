"""Guards of the M1 non-regression gate: the floor cannot be lowered, the CI job runs it."""

from __future__ import annotations

import re
import shlex
import tomllib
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


STREAMLIT_IMPORT = re.compile(r"^\s*(import|from) streamlit\b", flags=re.MULTILINE)
PYTEST_OPTIONS_WITH_VALUE = {"-m", "-k", "-p", "-c", "-o", "--rootdir"}


def _regression_pytest_targets(workflow_text: str) -> list[Path]:
    """Paths the regression job's pytest collects (pyproject ``testpaths`` when none given)."""
    workflow = yaml.safe_load(workflow_text)
    commands = [step.get("run", "") for step in workflow["jobs"]["regression"]["steps"]]
    tokens = shlex.split(next(c for c in commands if "pytest" in c))
    args = tokens[tokens.index("pytest") + 1 :]
    targets: list[str] = []
    skip_value = False
    for arg in args:
        if skip_value:
            skip_value = False
        elif arg in PYTEST_OPTIONS_WITH_VALUE:
            skip_value = True
        elif not arg.startswith("-"):
            targets.append(arg)
    if not targets:
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        targets = pyproject["tool"]["pytest"]["ini_options"]["testpaths"]
    return [REPO_ROOT / t for t in targets]


def _collected_files(targets: list[Path]) -> list[Path]:
    files: list[Path] = []
    for target in targets:
        files += sorted(target.rglob("test_*.py")) if target.is_dir() else [target]
    return files


def test_ci_regression_job_does_not_collect_tests_needing_the_app_extra():
    # Bug fixed in 3772c82: a bare `pytest -m regression` collected every test file,
    # Streamlit ones included, while this job does not install the app extra.
    files = _collected_files(_regression_pytest_targets(CI_WORKFLOW.read_text(encoding="utf-8")))
    assert REGRESSION_TEST in files
    assert all(f.is_file() for f in files), files
    needs_app = [f for f in files if STREAMLIT_IMPORT.search(f.read_text(encoding="utf-8"))]
    assert not needs_app, needs_app
