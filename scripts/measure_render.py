"""Measure the Render images under the limits of the free plan (T26), into a JSON report.

    make measure-render     # builds the two images, then writes reports/render_local.json

The API container runs with ``--memory=512m --memory-swap=512m --cpus=0.1 -e PORT=10000`` and the
local ``models/`` mounted read only: nothing is downloaded from the Hub. Recorded: time until
``/health`` is ``ok``, peak memory (``memory.peak`` of the cgroup, and ``docker stats``),
``OOMKilled``, latency of ``/predict``, ``/predict/compare`` and ``/similar``, then the largest
batch of titles (with ``/health`` probed meanwhile), and a smoke test of the UI image against this API. If the peak reaches the
target, or the service does not come up, the API is measured again without ``tfidf_linear``.

Titles are the examples of the demo, never a Split. Only the containers and the network created
here are stopped and removed.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import platform
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from stacktagger.config import Config, load_config

ROOT = Path(__file__).resolve().parents[1]
MEMORY_LIMIT = "512m"
CPUS = "0.1"
CONTAINER_PORT = 10000
TARGET_PEAK_MIB = 450.0
STARTUP_TIMEOUT_S = 900.0
REQUEST_TIMEOUT_S = 600.0
HEALTH_PROBE_TIMEOUT_S = 5.0  # Render's health check timeout
HEALTH_PROBE_INTERVAL_S = 5.0
MIB = 1024 * 1024
SERVING = ROOT / "deploy" / "render" / "serving.yaml"
UNITS = {"B": 1, "KiB": 1024, "MiB": MIB, "GiB": 1024 * MIB}

logger = logging.getLogger("measure_render")

# Run inside a second, unlimited container of the UI image: a full script run of the demo
# against the measured API, then a click on "Suggérer".
UI_SMOKE = """
import json
from streamlit.testing.v1 import AppTest

def texts(elements):
    return [str(e.value) for e in elements]

at = AppTest.from_file("app/streamlit_app.py", default_timeout=600).run()
status = texts(at.sidebar.success) + texts(at.sidebar.warning)
at.text_input(key="title").set_value("How to parse JSON in Python with requests?")
at = at.button(key="suggest").click().run()
print(json.dumps({
    "exceptions": len(at.exception),
    "errors": texts(at.error),
    "status": status,
    "models_shown": [m[5:].split(" :")[0] for m in texts(at.markdown) if m.startswith("#### ")],
}))
"""


def docker(*args: str, check: bool = True) -> str:
    result = subprocess.run(["docker", *args], capture_output=True, text=True, check=False)
    if check and result.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def to_mib(n_bytes: float) -> float:
    return round(n_bytes / MIB, 1)


def parse_size(text: str) -> float:
    """``"123.4MiB"`` (``docker stats``) in bytes."""
    match = re.fullmatch(r"([\d.]+)\s*([KMG]?i?B)", text.strip())
    if not match:
        raise ValueError(f"unexpected size {text!r}")
    return float(match.group(1)) * UNITS[match.group(2)]


class StatsSampler(threading.Thread):
    """Polls ``docker stats`` for one container; each call takes about a second or two."""

    def __init__(self, name: str) -> None:
        super().__init__(daemon=True)
        self.container = name
        self.samples: list[float] = []
        self._done = threading.Event()
        self._elapsed = 0.0

    def run(self) -> None:
        start = time.perf_counter()
        while not self._done.is_set():
            out = docker(
                "stats", "--no-stream", "--format", "{{.MemUsage}}", self.container, check=False
            )
            if out:
                usage = parse_size(out.split("/")[0])
                if usage:
                    self.samples.append(usage)
            self._done.wait(1.0)
        self._elapsed = time.perf_counter() - start

    def stop(self) -> dict[str, Any]:
        self._done.set()
        self.join()
        return {
            "max_mib": to_mib(max(self.samples)) if self.samples else None,
            "n_samples": len(self.samples),
            "mean_interval_s": (
                round(self._elapsed / len(self.samples), 2) if self.samples else None
            ),
        }


def memory_peak_mib(name: str) -> float | None:
    out = docker("exec", name, "cat", "/sys/fs/cgroup/memory.peak", check=False)
    return to_mib(int(out)) if out.isdigit() else None


def memory_stat_mib(name: str) -> dict[str, float]:
    """``anon`` (not reclaimable without swap) and ``file`` (page cache) of the cgroup."""
    out = docker("exec", name, "cat", "/sys/fs/cgroup/memory.stat", check=False)
    values = dict(line.split() for line in out.splitlines())
    return {key: to_mib(int(values[key])) for key in ("anon", "file") if key in values}


class HealthProbe(threading.Thread):
    """``/health`` every ``HEALTH_PROBE_INTERVAL_S``, failing after Render's probe timeout."""

    def __init__(self, url: str) -> None:
        super().__init__(daemon=True)
        self.url = url
        self.durations: list[float] = []
        self.failures = 0
        self._done = threading.Event()

    def run(self) -> None:
        while not self._done.is_set():
            start = time.perf_counter()
            try:
                with urllib.request.urlopen(self.url, timeout=HEALTH_PROBE_TIMEOUT_S):
                    self.durations.append(time.perf_counter() - start)
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                self.failures += 1
            self._done.wait(HEALTH_PROBE_INTERVAL_S)

    def stop(self) -> dict[str, Any]:
        self._done.set()
        self.join()
        return {
            "timeout_s": HEALTH_PROBE_TIMEOUT_S,
            "n_ok": len(self.durations),
            "n_failed": self.failures,
            "max_ok_ms": round(max(self.durations) * 1000.0, 1) if self.durations else None,
        }


def state(name: str) -> dict[str, Any]:
    return json.loads(docker("inspect", "--format", "{{json .State}}", name))


def request(url: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as response:
        return response.status, json.load(response)


def wait_for_health(name: str, base_url: str, start: float) -> tuple[float | None, dict | None]:
    """Seconds from ``docker run`` to the first ``/health`` answer, and that answer."""
    while time.perf_counter() - start < STARTUP_TIMEOUT_S:
        if not state(name)["Running"]:
            return None, None
        try:
            _, health = request(f"{base_url}/health")
            return round(time.perf_counter() - start, 1), health
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(1.0)
    return None, None


def measure_route(
    url: str, bodies: list[dict[str, Any]], n_warmup: int, n_runs: int
) -> dict[str, Any]:
    """p50 / p95 of sequential, back to back requests (client side, and ``latency_ms``)."""
    for i in range(n_warmup):
        request(url, bodies[i % len(bodies)])
    client, server = [], []
    for i in range(n_runs):
        start = time.perf_counter()
        _, payload = request(url, bodies[i % len(bodies)])
        client.append((time.perf_counter() - start) * 1000.0)
        if "latency_ms" in payload:
            server.append(payload["latency_ms"])
    result: dict[str, Any] = {"client_ms": percentiles(client)}
    if server:
        result["server_latency_ms"] = percentiles(server)
    return result


def percentiles(values: list[float]) -> dict[str, float]:
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50": round(float(p50), 1), "p95": round(float(p95), 1)}


def demo_examples() -> list[str]:
    """``EXAMPLES`` of the Streamlit demo, read without running the app."""
    tree = ast.parse((ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "EXAMPLES":  # type: ignore[attr-defined]
            return ast.literal_eval(node.value)
    raise RuntimeError("EXAMPLES not found in app/streamlit_app.py")


def run_command(name: str, image: str, models_dir: str, port: int, extra: list[str]) -> list[str]:
    """``docker run`` arguments. No Docker HEALTHCHECK: Render probes over HTTP, from outside,
    while the image's check would start a Python process inside the measured cgroup.
    """
    return [
        "run",
        "-d",
        "--init",
        "--no-healthcheck",
        "--name",
        name,
        f"--memory={MEMORY_LIMIT}",
        f"--memory-swap={MEMORY_LIMIT}",
        f"--cpus={CPUS}",
        "-e",
        f"PORT={CONTAINER_PORT}",
        "-e",
        "STACKTAGGER_MODELS_REPO=",
        "-v",
        f"{models_dir}:/app/models:ro",
        *extra,
        "-p",
        f"127.0.0.1:{port}:{CONTAINER_PORT}",
        image,
    ]


def smoke_ui(ui_image: str, api_name: str, network: str) -> dict[str, Any]:
    """UI server under the free plan limits, and one scripted session against the API."""
    name = f"render-measure-ui-{os.getpid()}"
    api_url = f"http://{api_name}:{CONTAINER_PORT}"
    limits = [f"--memory={MEMORY_LIMIT}", f"--memory-swap={MEMORY_LIMIT}", f"--cpus={CPUS}"]
    start = time.perf_counter()
    docker(
        "run", "-d", "--init", "--no-healthcheck", "--name", name, "--network", network, *limits,
        "-e", f"PORT={CONTAINER_PORT}", "-e", f"API_URL={api_url}", ui_image,
    )  # fmt: skip
    try:
        probe = (
            "import urllib.request as u; "
            f"u.urlopen('http://127.0.0.1:{CONTAINER_PORT}/_stcore/health', timeout=5)"
        )
        seconds = None
        while time.perf_counter() - start < STARTUP_TIMEOUT_S and state(name)["Running"]:
            if subprocess.run(["docker", "exec", name, "python", "-c", probe], capture_output=True,
                              check=False).returncode == 0:  # fmt: skip
                seconds = round(time.perf_counter() - start, 1)
                break
            time.sleep(1.0)
        report: dict[str, Any] = {
            "health_seconds": seconds,
            "memory_peak_mib_server_without_session": memory_peak_mib(name),
            "oom_killed": state(name)["OOMKilled"],
        }
        session = docker(
            "run", "--rm", "--network", network, "-e", f"API_URL={api_url}", ui_image,
            "python", "-c", UI_SMOKE,
        )  # fmt: skip
        report["scripted_session"] = json.loads(session.splitlines()[-1])
        return report
    finally:
        docker("rm", "-f", name, check=False)


def measure_api(
    cfg: Config, args: argparse.Namespace, *, models: list[str] | None, with_ui: bool
) -> dict[str, Any]:
    """One container of the API; ``models`` overrides the list of the Render ``serving.yaml``."""
    name = f"render-measure-api-{os.getpid()}"
    network = f"render-measure-{os.getpid()}"
    latency = cfg.evaluation.latency
    base_url = f"http://127.0.0.1:{args.port}"
    titles = demo_examples()
    serving = yaml.safe_load(SERVING.read_text(encoding="utf-8"))
    models_dir = str(cfg.paths.models_dir)

    with tempfile.TemporaryDirectory(dir=ROOT / "reports") as tmp:
        extra = ["--network", network]
        if models is not None:
            override = Path(tmp) / "serving.yaml"
            override.write_text(yaml.safe_dump({**serving, "models": models}), encoding="utf-8")
            override.chmod(0o644)
            extra += ["-v", f"{override}:/app/configs/serving.yaml:ro"]
        command = run_command(name, args.image, models_dir, args.port, extra)
        portable = "docker " + " ".join(command).replace(str(ROOT), "$PWD")
        docker("network", "create", network)
        report: dict[str, Any] = {
            "models": models or serving["models"],
            "command": portable,
        }
        sampler = StatsSampler(name)
        try:
            start = time.perf_counter()
            docker(*command)
            sampler.start()
            seconds, health = wait_for_health(name, base_url, start)
            report["health_seconds"] = seconds
            report["health"] = health
            if health is not None and health["status"] == "ok":
                report["memory_peak_mib_after_startup"] = memory_peak_mib(name)
                one = [{"title": t} for t in titles]
                for key, route in (
                    ("predict", "/predict"),
                    ("predict_compare", "/predict/compare"),
                    ("similar", "/similar"),
                ):
                    logger.info("latency of %s", route)
                    report[key] = measure_route(
                        base_url + route, one, latency.n_warmup, latency.n_runs
                    )
                report["memory_peak_mib_after_requests"] = memory_peak_mib(name)
                n_titles = serving["max_batch_titles"]
                batch = [titles[i % len(titles)] for i in range(n_titles)]
                logger.info("batch of %d titles", n_titles)
                probe = HealthProbe(f"{base_url}/health")
                batch_start = time.perf_counter()
                probe.start()
                try:
                    status, _ = request(f"{base_url}/predict/batch", {"titles": batch})
                except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
                    status = f"{type(exc).__name__}"
                report["largest_batch"] = {
                    "n_titles": n_titles,
                    "status": status,
                    "seconds": round(time.perf_counter() - batch_start, 1),
                    "health_probe_meanwhile": probe.stop(),
                }
                report["memory_peak_mib"] = memory_peak_mib(name)
                report["memory_stat_mib_after_batch"] = memory_stat_mib(name)
                if with_ui and state(name)["Running"]:
                    logger.info("smoke test of the UI")
                    report["ui"] = smoke_ui(args.ui_image, name, network)
            final = state(name)
            report["running_at_the_end"] = final["Running"]
            report["oom_killed"] = final["OOMKilled"]
            logs = subprocess.run(
                ["docker", "logs", name], capture_output=True, text=True, check=False
            )
            text = logs.stdout + logs.stderr
            report["hub_download_skipped"] = "Hub download skipped" in text
            report["inconsistent_version_warning"] = "InconsistentVersionWarning" in text
        finally:
            report["docker_stats"] = sampler.stop() if sampler.ident else None
            docker("rm", "-f", name, check=False)
            docker("network", "rm", network, check=False)
    return report


def meets_target(report: dict[str, Any]) -> bool:
    peak = report.get("memory_peak_mib")
    return peak is not None and peak < TARGET_PEAK_MIB and not report["oom_killed"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", default="stacktagger-render-api:local")
    parser.add_argument("--ui-image", default="stacktagger-render-ui:local")
    parser.add_argument("--port", type=int, default=CONTAINER_PORT, help="host port")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "render_local.json")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()

    variants = {"three_models": measure_api(cfg, args, models=None, with_ui=True)}
    if not meets_target(variants["three_models"]):
        served = [m for m in variants["three_models"]["models"] if m != "tfidf_linear"]
        variants["without_tfidf_linear"] = measure_api(cfg, args, models=served, with_ui=False)

    server = json.loads(docker("version", "--format", "{{json .Server}}"))
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "scripts/measure_render.py",
        "machine": {
            "platform": platform.platform(),
            "arch": platform.machine(),
            "cpu_count": os.cpu_count(),
            "docker_server": f"{server['Version']} {server['Os']}/{server['Arch']}",
        },
        "images": {
            key: {
                "tag": tag,
                "id": docker("image", "inspect", "--format", "{{.Id}}", tag),
            }
            for key, tag in (("api", args.image), ("ui", args.ui_image))
        },
        "limits": {"memory": MEMORY_LIMIT, "memory_swap": MEMORY_LIMIT, "cpus": float(CPUS)},
        "target_peak_mib": TARGET_PEAK_MIB,
        "latency_protocol": {
            "n_warmup": cfg.evaluation.latency.n_warmup,
            "n_runs": cfg.evaluation.latency.n_runs,
            "requests": "sequential, back to back, titles of the demo examples",
        },
        "memory_method": "memory_peak_mib: /sys/fs/cgroup/memory.peak (page cache included); "
        "docker_stats: polled docker stats (inactive file cache excluded). 1 MiB = 1048576 bytes.",
        "variants": variants,
        "target_met": {name: meets_target(v) for name, v in variants.items()},
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("written: %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
