"""Render deployment (T26): static checks of serving.yaml, Dockerfiles and render.yaml.

No Docker daemon and no network: the files are read as text or parsed as YAML.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
RENDER_DIR = ROOT / "deploy" / "render"
SERVING = RENDER_DIR / "serving.yaml"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# --- serving.yaml and .dockerignore -----------------------------------------------------------


def test_serving_yaml_only_differs_from_the_repository_one_by_the_documented_keys():
    repo, render = _yaml(ROOT / "configs" / "serving.yaml"), _yaml(SERVING)
    differing = {k for k in repo.keys() | render.keys() if repo.get(k) != render.get(k)}
    # cors_origins is empty on both sides today: the demo calls the API from its server side.
    assert differing == {"models", "port"}
    assert render["port"] == 10000
    assert render["cors_origins"] == []


def test_render_serves_only_published_models():
    render = _yaml(SERVING)
    published = _load_script("publish_models_hf").DEFAULT_MODELS
    assert set(render["models"]) <= set(published)
    assert "distilbert" not in render["models"]
    assert render["default_model"] in render["models"]


@pytest.mark.parametrize(
    "rule",
    [
        "!deploy/render/",
        "!reports/metrics/",
        "!reports/val_metrics.json",
        "!reports/similarity.json",
    ],
)
def test_dockerignore_allows_what_the_render_images_copy(rule):
    assert rule in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
