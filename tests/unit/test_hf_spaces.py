"""Hugging Face Spaces (T24): static checks of the Dockerfiles, staging, scripts in dry run."""

from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
API_DIR = ROOT / "deploy" / "hf_space_api"
UI_DIR = ROOT / "deploy" / "hf_space_ui"
DEPLOY_SCRIPT = ROOT / "scripts" / "deploy_hf_spaces.sh"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _instructions(dockerfile: Path) -> list[str]:
    lines = [
        line
        for line in dockerfile.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]
    return [i.strip() for i in re.split(r"(?<!\\)\n", "\n".join(lines)) if i.strip()]


def _front_matter(readme: Path) -> dict:
    text = readme.read_text(encoding="utf-8")
    return yaml.safe_load(text.split("---")[1])


@pytest.mark.parametrize("space", [API_DIR, UI_DIR], ids=["api", "ui"])
def test_space_readme_declares_a_docker_space_on_7860(space):
    meta = _front_matter(space / "README.md")
    assert meta["sdk"] == "docker" and meta["app_port"] == 7860


@pytest.mark.parametrize("space", [API_DIR, UI_DIR], ids=["api", "ui"])
def test_space_dockerfile_is_uid_1000_port_7860_and_copies_no_models_or_data(space):
    instructions = _instructions(space / "Dockerfile")
    assert [i for i in instructions if i.startswith("USER ")][-1] == "USER 1000"
    assert "EXPOSE 7860" in instructions
    assert any(i.startswith("HEALTHCHECK ") and "7860" in i for i in instructions)
    for copy in (i for i in instructions if i.startswith("COPY ")):
        sources = [s for s in copy.split()[1:-1] if not s.startswith("--")]
        assert not any(s.strip("./").split("/")[0] in {"models", "data", "mlruns"} for s in sources)
    text = (space / "Dockerfile").read_text(encoding="utf-8")
    assert "HF_TOKEN" not in text


def test_api_space_downloads_models_and_stays_cpu_only():
    text = (API_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "HF_HUB_OFFLINE" not in "\n".join(_instructions(API_DIR / "Dockerfile"))  # downloads
    assert "https://download.pytorch.org/whl/cpu" in text
    assert "torch.version.cuda is None" in text
    assert 'CMD ["python", "-m", "stacktagger.api.space"]' in text
    assert "STACKTAGGER_MODELS_REPO=EnzoAUGIE/stacktagger-models" in text


def test_api_space_builder_stage_matches_the_main_image():
    def builder(path: Path) -> str:
        text = path.read_text(encoding="utf-8")
        body = text[text.index("ARG UV_VERSION") : text.index("# --- Étage 2")]
        return body.strip()

    assert builder(API_DIR / "Dockerfile") == builder(ROOT / "docker" / "api.Dockerfile")


def test_ui_space_is_light_and_points_to_the_api_space():
    text = (UI_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "API_URL=https://enzoaugie-stacktagger-api.hf.space" in text
    assert "--server.port=7860" in text and "--server.address=0.0.0.0" in text
    assert "'torch', 'mlflow', 'sklearn'" in text  # build fails if heavy packages sneak in


def test_space_serving_yaml_only_differs_by_the_documented_keys():
    repo = yaml.safe_load((ROOT / "configs" / "serving.yaml").read_text(encoding="utf-8"))
    space = yaml.safe_load((API_DIR / "serving.yaml").read_text(encoding="utf-8"))
    differing = {k for k in repo.keys() | space.keys() if repo.get(k) != space.get(k)}
    assert differing == {"models", "port", "cors_origins"}
    assert space["port"] == 7860
    assert "distilbert" not in space["models"]
    assert space["cors_origins"] == ["https://enzoaugie-stacktagger.hf.space"]
    assert space["default_model"] in space["models"]


@pytest.mark.parametrize("space", [API_DIR, UI_DIR], ids=["api", "ui"])
def test_space_readme_is_marked_as_the_paid_alternative(space):
    """T26: Spaces now answer 402; the free deployment is on Render."""
    body = (space / "README.md").read_text(encoding="utf-8").split("---", 2)[2]
    assert "Alternative payante" in body and "402" in body
    assert "docs/deployment.md" in body and "Render" in body


def test_stage_builds_exactly_what_each_space_receives(tmp_path):
    out = tmp_path / "hf"
    subprocess.run(["bash", str(DEPLOY_SCRIPT), "stage", str(out)], check=True, capture_output=True)
    for space in ("api", "ui"):
        for name in ("Dockerfile", "README.md", "pyproject.toml", "uv.lock", "src"):
            assert (out / space / name).exists(), (space, name)
        assert (out / space / "reports" / "metrics").is_dir()
        assert (out / space / "reports" / "val_metrics.json").is_file()
        assert not (out / space / "models").exists() and not (out / space / "data").exists()
    assert (out / "ui" / "app" / "streamlit_app.py").is_file()
    serving = yaml.safe_load((out / "api" / "configs" / "serving.yaml").read_text())
    assert serving["port"] == 7860
    assert (out / "api" / "configs" / "config.yaml").is_file()
    files = [p.name for p in out.rglob("*") if p.is_file()]
    assert not any(n.endswith(".pyc") or n.startswith(".env") for n in files)
    assert not [p for p in out.rglob("__pycache__")]
    assert not [f for f in files if f.endswith((".joblib", ".safetensors", ".npy"))]


def test_deploy_script_usage_error_and_no_secret_handling():
    result = subprocess.run(["bash", str(DEPLOY_SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 2 and "usage" in result.stderr
    text = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    assert text.count("set -euo pipefail") == 1 and "set -x" not in text
    assert "HF_TOKEN" not in text.replace("la variable HF_TOKEN de son propre", "")


def test_publish_script_defaults_to_dry_run_without_distilbert(tmp_project, monkeypatch, caplog):
    import logging

    script = _load_script("publish_models_hf")
    published: dict = {}

    def fake_publish(cfg, models, **kw):
        published.update(models=list(models), **kw)
        return []

    monkeypatch.setattr(script, "load_config", lambda: tmp_project)
    monkeypatch.setattr(script, "publish_artifacts", fake_publish)
    with caplog.at_level(logging.INFO):
        script.main([])
    assert published["push"] is False and published["repo_id"] == "EnzoAUGIE/stacktagger-models"
    assert published["models"] == ["minilm_linear", "tfidf_linear", "naive"]
    script.main(["--push", "--with-distilbert", "--private"])
    assert published["push"] is True and published["private"] is True
    assert published["models"][-1] == "distilbert"


def test_upload_helper_is_a_dry_run_unless_push(tmp_path, monkeypatch):
    helper = _load_script("_hf_upload_space")
    (tmp_path / "Dockerfile").write_text("FROM x")
    seen: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        helper, "deploy_space", lambda folder, sid, push: seen.append((sid, push)) or ["Dockerfile"]
    )
    assert helper.main(["o/s=" + str(tmp_path)]) == 0
    assert helper.main(["--push", "o/s=" + str(tmp_path)]) == 0
    assert seen == [("o/s", False), ("o/s", True)]
    with pytest.raises(SystemExit):
        helper.main(["o/s=/does/not/exist"])


def test_published_models_match_api_space_serving_config():
    script = _load_script("publish_models_hf")
    serving = yaml.safe_load((API_DIR / "serving.yaml").read_text(encoding="utf-8"))
    assert serving["models"] == script.DEFAULT_MODELS
