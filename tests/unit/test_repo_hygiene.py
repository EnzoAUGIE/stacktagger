"""Guard against .gitignore patterns that hide source files (regression: unanchored ``models/``)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


@pytest.fixture(scope="module", autouse=True)
def _require_git_checkout() -> None:
    if _git("rev-parse", "--is-inside-work-tree").returncode != 0:
        pytest.skip("not inside a git checkout")


def test_source_package_models_is_not_ignored() -> None:
    result = _git("check-ignore", "src/stacktagger/models/base.py")
    assert result.returncode != 0, f"ignored by: {result.stdout.strip()}"


def test_no_python_source_or_test_file_is_ignored() -> None:
    files = [
        p.relative_to(ROOT).as_posix()
        for top in ("src", "tests")
        for p in (ROOT / top).rglob("*.py")
        if "__pycache__" not in p.parts
    ]
    result = _git("check-ignore", *files)
    assert result.returncode == 1, f"ignored source files:\n{result.stdout}"


def test_artifact_directories_are_still_ignored_at_root() -> None:
    for path in ("models/x/model.pkl", "data/processed/splits.json", "mlruns/0/meta.yaml"):
        assert _git("check-ignore", path).returncode == 0, path
