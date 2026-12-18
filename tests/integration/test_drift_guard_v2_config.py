"""Drift guard in generation v2 with the real configs (config_v2.yaml inheritance) on fixtures."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from stacktagger.config import load_config
from stacktagger.drift_guard import check_drift, main

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "drift_guard"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Real config files, fixture reports: nothing under the real reports/ is read."""
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    for name in ("config.yaml", "config_v2.yaml", "serving.yaml"):
        shutil.copy(REPO / "configs" / name, root / "configs" / name)
    shutil.copytree(FIXTURES / "reports", root / "reports")
    config = root / "configs" / "config.yaml"
    text = config.read_text(encoding="utf-8")
    assert "guarded_generation: v1" in text
    config.write_text(text.replace("guarded_generation: v1", "guarded_generation: v2"))
    return root


def test_v2_guard_resolves_the_real_config_v2_paths(project):
    verdict = check_drift(load_config(project / "configs" / "config.yaml"))
    assert verdict.generation == "v2"
    assert verdict.sources == (
        "reports/v2/metrics/minilm_linear_test_v1.json#classification.micro_f1",
        "reports/v2/metrics/minilm_linear.json#classification.micro_f1",
    )
    assert (verdict.reference_micro_f1, verdict.recent_micro_f1) == (0.80, 0.74)


def test_v2_guard_cli_exits_with_the_drift_verdict(project):
    # fixture drop = 6 points, real X = 4 points (configs/config.yaml): drift, exit code 1
    assert main(["--config", str(project / "configs" / "config.yaml")]) == 1
