"""Render deployment (T26): static checks of serving.yaml, Dockerfiles and render.yaml.

No Docker daemon and no network: the files are read as text or parsed as YAML.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from stacktagger import app_client

ROOT = Path(__file__).resolve().parents[2]
RENDER_DIR = ROOT / "deploy" / "render"
SERVING = RENDER_DIR / "serving.yaml"
API_DOCKERFILE = RENDER_DIR / "api.Dockerfile"
UI_DOCKERFILE = RENDER_DIR / "ui.Dockerfile"
BLUEPRINT = ROOT / "render.yaml"
SERVICES = {"stacktagger-api": "/health", "stacktagger-ui": "/_stcore/health"}


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _instructions(dockerfile: Path) -> list[str]:
    """Dockerfile instructions with line continuations joined and comments dropped."""
    lines = [
        line
        for line in dockerfile.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]
    return [i.strip() for i in re.split(r"(?<!\\)\n", "\n".join(lines)) if i.strip()]


def _env(dockerfile: Path) -> dict[str, str]:
    """``KEY=value`` pairs of the ``ENV`` instructions."""
    pairs: dict[str, str] = {}
    for instruction in _instructions(dockerfile):
        if instruction.startswith("ENV "):
            pairs.update(re.findall(r'(\w+)=("[^"]*"|\S+)', instruction))
    return pairs


def _copy_sources(dockerfile: Path) -> list[str]:
    return [
        source
        for copy in _instructions(dockerfile)
        if copy.startswith("COPY ") and "--from=" not in copy
        for source in copy.split()[1:-1]
        if not source.startswith("--")
    ]


# --- serving.yaml and .dockerignore -----------------------------------------------------------


def test_serving_yaml_only_differs_from_the_repository_one_by_the_documented_keys():
    repo, render = _yaml(ROOT / "configs" / "serving.yaml"), _yaml(SERVING)
    differing = {k for k in repo.keys() | render.keys() if repo.get(k) != render.get(k)}
    # cors_origins is empty on both sides today: the demo calls the API from its server side.
    assert differing == {"models", "port", "max_batch_titles"}
    assert render["port"] == 10000
    assert render["cors_origins"] == []


def test_render_serves_minilm_and_naive_with_at_most_100_titles_per_batch():
    render = _yaml(SERVING)
    assert render["models"] == ["minilm_linear", "naive"]
    assert render["max_batch_titles"] == 100
    assert render["batch_chunk_size"] == 64
    assert _yaml(ROOT / "configs" / "serving.yaml")["max_batch_titles"] == 1000


def test_blueprint_disables_tfidf_linear_explicitly():
    assert _env_vars("stacktagger-api")["STACKTAGGER_ENABLE_TFIDF"]["value"] == "0"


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
        "!reports/drift_recent.json",
        "!reports/v2/metrics/",
        "!reports/v2/val_metrics.json",
        "!reports/v2/threshold_curve.json",
        "!configs/",
    ],
)
def test_dockerignore_allows_what_the_render_images_copy(rule):
    assert rule in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()


# --- api.Dockerfile -----------------------------------------------------------------------------


def test_api_image_installs_the_serve_extra_without_torch():
    code = "\n".join(_instructions(API_DOCKERFILE))
    assert "uv export --frozen --no-dev --extra serve" in code
    assert "--extra dl" not in code and "download.pytorch.org" not in code
    assert "'torch', 'transformers', 'sentence_transformers'" in code  # build guard
    assert "uv pip check" in code


def test_api_image_import_guard_only_names_existing_modules():
    """Depends on the onnx lot of T26 for ``stacktagger.models.encoder_onnx``."""
    code = "\n".join(_instructions(API_DOCKERFILE))
    modules = re.findall(r"\bstacktagger(?:\.\w+)+", code.split("PYTHONPATH=/build/src")[1])
    assert "stacktagger.models.encoder_onnx" in modules
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    assert not missing


def test_api_image_runs_as_non_root_and_downloads_the_models_at_startup():
    instructions = _instructions(API_DOCKERFILE)
    assert [i for i in instructions if i.startswith("USER ")][-1] == "USER 10001"
    assert 'CMD ["python", "-m", "stacktagger.api.space"]' in instructions
    env = _env(API_DOCKERFILE)
    assert env["STACKTAGGER_ENCODER_BACKEND"] == "onnx"
    assert env["STACKTAGGER_REQUIRE_HEALTHY"] == "1"
    assert env["STACKTAGGER_MODELS_REPO"] == "EnzoAUGIE/stacktagger-models"
    assert env["PORT"] == "10000"
    assert "STACKTAGGER_MODELS_REVISION" not in env  # pinned in render.yaml only
    assert "HF_HUB_OFFLINE" not in env
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert env[name] == "1"
    # tokenizers (Rust, rayon) in one thread, and at most two glibc malloc arenas.
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    assert env["RAYON_NUM_THREADS"] == "1"
    assert env["MALLOC_ARENA_MAX"] == "2"
    # A fixed mmap threshold: glibc gives the activations of an inference back to the system.
    assert env["MALLOC_MMAP_THRESHOLD_"] == "131072"
    onnx = _yaml(ROOT / "configs" / "config.yaml")["encoder"]["onnx"]
    assert onnx["max_batch_tokens"] == 1024 and onnx["cpu_mem_arena"] is False
    assert _yaml(ROOT / "configs" / "config.yaml")["encoder"]["onnx"]["intra_op_threads"] == 1


def test_api_image_healthcheck_reads_the_port():
    [check] = [i for i in _instructions(API_DOCKERFILE) if i.startswith("HEALTHCHECK ")]
    assert "os.environ['PORT']" in check and "/health" in check


@pytest.mark.parametrize("path", [API_DOCKERFILE, UI_DOCKERFILE], ids=["api", "ui"])
def test_render_images_never_copy_models_data_or_secrets(path):
    for source in _copy_sources(path):
        parts = source.strip("./").split("/")
        assert parts[0] not in {"models", "data", "mlruns"}, source
        assert not parts[-1].startswith(".env") and source not in {".", "./"}
    assert "HF_TOKEN" not in path.read_text(encoding="utf-8")


# --- ui.Dockerfile ------------------------------------------------------------------------------


def test_ui_image_is_light_and_non_root():
    instructions = _instructions(UI_DOCKERFILE)
    code = "\n".join(instructions)
    assert [i for i in instructions if i.startswith("USER ")][-1] == "USER 10001"
    assert "'torch', 'mlflow', 'sklearn'" in code  # build fails if heavy packages sneak in
    assert "--only-group ui" in code  # closure of streamlit alone, not the base dependencies
    assert "--extra dl" not in code


def test_ui_image_listens_on_port_with_exec_and_keeps_xsrf():
    instructions = _instructions(UI_DOCKERFILE)
    [cmd] = [i for i in instructions if i.startswith("CMD ")]
    assert cmd.startswith('CMD ["sh", "-c", "exec streamlit run app/streamlit_app.py')
    assert "--server.port=${PORT}" in cmd and "--server.address=0.0.0.0" in cmd
    assert "enableXsrfProtection" not in "\n".join(instructions)
    [check] = [i for i in instructions if i.startswith("HEALTHCHECK ")]
    assert "os.environ['PORT']" in check and "/_stcore/health" in check


def test_ui_image_hides_tracebacks_and_has_no_default_api_url():
    env = _env(UI_DOCKERFILE)
    assert env["STREAMLIT_CLIENT_SHOW_ERROR_DETAILS"] == "none"
    assert env["PORT"] == "10000"
    assert env["REPORTS_DIR"] == "/app/reports"
    assert "API_URL" not in env
    assert "ShowErrorDetailsConfigOptions" in UI_DOCKERFILE.read_text(encoding="utf-8")


# --- render.yaml ---------------------------------------------------------------------------------


def _services() -> dict[str, dict[str, Any]]:
    return {s["name"]: s for s in _yaml(BLUEPRINT)["services"]}


def _env_vars(name: str) -> dict[str, dict[str, Any]]:
    return {v["key"]: v for v in _services()[name]["envVars"]}


def test_blueprint_declares_two_free_docker_web_services():
    services = _services()
    assert set(services) == set(SERVICES)
    assert "previews" not in _yaml(BLUEPRINT)
    for name, service in services.items():
        assert service["type"] == "web" and service["runtime"] == "docker", name
        assert service["plan"] == "free"
        assert service["branch"] == "main"
        assert service["autoDeployTrigger"] == "checksPass"
        assert "autoDeploy" not in service and "previews" not in service
        assert service["healthCheckPath"] == SERVICES[name]
        assert service["dockerContext"] == "."
        assert (ROOT / service["dockerfilePath"]).is_file()


def test_blueprint_pins_the_models_revision():
    env = _env_vars("stacktagger-api")
    assert env["STACKTAGGER_MODELS_REPO"]["value"] == "EnzoAUGIE/stacktagger-models"
    assert re.fullmatch(r"[0-9a-f]{40}", env["STACKTAGGER_MODELS_REVISION"]["value"])


def test_blueprint_asks_for_the_public_api_url():
    assert _env_vars("stacktagger-ui")["API_URL"] == {"key": "API_URL", "sync": False}


def test_ui_service_shows_the_reports_of_the_generation_served_by_the_api():
    ui = _env_vars("stacktagger-ui")
    api = _env_vars("stacktagger-api")
    assert set(ui) == {"API_URL", "STACKTAGGER_CONFIG"}
    assert ui["STACKTAGGER_CONFIG"]["value"] == api["STACKTAGGER_CONFIG"]["value"]
    assert "STACKTAGGER_CONFIG" not in _env(UI_DOCKERFILE)  # set by render.yaml only
    paths = _services()["stacktagger-ui"]["buildFilter"]["paths"]
    assert "configs/**" in paths
    assert "reports/v2/threshold_curve.json" in paths


def test_ui_image_copies_every_report_and_config_the_served_generation_reads():
    from stacktagger.app_reports import served_reports_from_config

    value = _env_vars("stacktagger-ui")["STACKTAGGER_CONFIG"]["value"]
    config = ROOT / Path(value).relative_to("/app")
    served = served_reports_from_config(config)
    copied = " ".join(_instructions(UI_DOCKERFILE))
    needed = [config, config.parent / "config.yaml", served.metrics_dir, served.val_metrics]
    needed.append(served.drift_report)
    assert served.threshold_curve is not None
    needed.append(served.threshold_curve)
    for path in needed:
        assert path.exists(), path
        assert f"{path.relative_to(ROOT).as_posix()}" in copied, path


def test_blueprint_holds_no_secret_value():
    for name in SERVICES:
        for key, variable in _env_vars(name).items():
            if re.search(r"TOKEN|KEY|SECRET|PASSWORD", key):
                assert "value" not in variable, key
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", BLUEPRINT.read_text(encoding="utf-8"))


# --- measured report ------------------------------------------------------------------------------


def _measured() -> dict[str, Any]:
    return json.loads((ROOT / "reports" / "render_local.json").read_text(encoding="utf-8"))


def test_the_measured_configuration_meets_the_memory_criterion():
    report, script = _measured(), _load_script("measure_render")
    assert report["result"] == script.evaluate_criterion(report["passes"])
    assert report["result"]["met"] is True
    served = _yaml(SERVING)["models"]
    assert len({p["container_id"] for p in report["passes"]}) == 3
    for one_pass in report["passes"]:
        assert one_pass["health"]["models_loaded"] == served
        batch = one_pass["largest_batch"]
        assert batch["n_titles_answered"] == batch["n_titles"]
        assert one_pass["largest_batch"]["title_chars"][0] >= 290
        assert one_pass["dense_batch"]["n_titles_answered"] == one_pass["dense_batch"]["n_titles"]


def test_the_demo_waits_longer_than_the_largest_file_measured_under_the_limits_of_render():
    slowest = max(p["largest_batch"]["seconds"] for p in _measured()["passes"])
    assert slowest < app_client.FILE_TIMEOUT_S


def test_the_limit_of_render_was_checked_with_a_dense_file_of_that_size():
    check = _measured()["limit_check"]
    dense = check["dense_file"]
    assert dense["n_titles"] == _yaml(SERVING)["max_batch_titles"]
    assert dense["n_titles_answered"] == dense["n_titles"]
    assert check["oom_killed"] is False
    assert dense["seconds"] < app_client.FILE_TIMEOUT_S


# --- documented figures --------------------------------------------------------------------------

MEASURED = re.compile(r"(?<![\w.,])(\d+\.\d+) (MiB|ms|s)\b")
SOURCES = ("render_local.json", "onnx_parity.json")


def _numbers(value: Any) -> set[float]:
    if isinstance(value, dict):
        return set().union(*map(_numbers, value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*map(_numbers, value)) if value else set()
    return {float(value)} if isinstance(value, int | float) else set()


def _render_section() -> str:
    text = (ROOT / "docs" / "deployment.md").read_text(encoding="utf-8")
    return text.split("\n## Render (T26)\n")[1].split("\n## ")[0]


@pytest.mark.parametrize("document", ["deployment", "adr"])
def test_every_measured_figure_of_the_docs_comes_from_a_report(document):
    if document == "deployment":
        text = _render_section()
    else:
        text = (ROOT / "docs" / "adr" / "0006-render-et-onnx.md").read_text(encoding="utf-8")
    known: set[float] = set()
    for name in SOURCES:
        known |= _numbers(json.loads((ROOT / "reports" / name).read_text(encoding="utf-8")))
    cited = [float(number) for number, _unit in MEASURED.findall(text)]
    assert cited
    assert sorted(set(cited) - known) == []
