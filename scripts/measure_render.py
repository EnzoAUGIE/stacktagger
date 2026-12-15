"""Measure the Render images under the limits of the free plan (T26), into a JSON report.

    make measure-render     # builds the two images, then writes reports/render_local.json

The configuration deployed on Render is measured in 3 independent passes, each in a new API
container run with ``--memory=512m --memory-swap=512m --cpus=0.1 -e PORT=10000`` and the local
``models/`` mounted read only: nothing is downloaded from the Hub. Recorded per pass: time until
``/health`` is ``ok``, peak memory (``memory.peak`` of the cgroup, and ``docker stats``), anonymous
memory, OOM kills, latency of ``/predict``, ``/predict/compare`` and ``/similar``, then the largest
file of long English titles (with ``/health`` probed meanwhile), one batch of dense punctuation
titles (the most tokens a title can hold), two such files at the same time and one file over the
limit. The first pass also runs a smoke test of the UI image against its API. The criterion and the figures of the two first
runs (3 models, and without ``tfidf_linear``) are kept in the same report.

Latencies use the examples of the demo and files use generated titles, never a Split. Only the containers and the network created
here are stopped and removed.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import math
import os
import platform
import random
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import requests
import yaml

from stacktagger.config import Config, load_config

ROOT = Path(__file__).resolve().parents[1]
MEMORY_LIMIT = "512m"
CPUS = "0.1"
CONTAINER_PORT = 10000
N_PASSES = 3
ANON_MAX_MIB = 400.0  # criterion: anonymous memory below, on every pass
PEAK_MAX_MIB = 480.0  # criterion: memory.peak below, on PEAK_MIN_PASSES passes at least
PEAK_MIN_PASSES = 2
STARTUP_TIMEOUT_S = 900.0
REQUEST_TIMEOUT_S = 1800.0
HEALTH_PROBE_TIMEOUT_S = 5.0  # Render's health check timeout
HEALTH_PROBE_INTERVAL_S = 5.0
MIB = 1024 * 1024
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1"})  # the measured API is only published here
TITLE_CHARS = 299  # longest titles of the measured files (the API accepts 300)
DENSE_TITLES = 64  # one full chunk of the service
CONCURRENT_TITLES = 32  # dense titles of each of the two simultaneous files
ENGLISH_WORDS = (
    "how to parse the response of a request when value is missing from list and return it "
    "in python without error"
).split()
DENSE_PATTERN = "!?#+.-;:"  # one token per character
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


def local_url(url: str) -> str:
    """Return ``url`` if it is an http(s) URL on this machine, else raise ``ValueError``.

    The script only talks to the container it started, published on the loopback interface: any
    other host is refused instead of being requested.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or parts.hostname not in LOCAL_HOSTS:
        raise ValueError(
            f"URL refused: {url!r}. Only http(s) URLs on {', '.join(sorted(LOCAL_HOSTS))} are allowed."
        )
    return url


def path_under(path: Path, root: Path) -> Path:
    """Resolve ``path`` (symlinks and ``..`` included) and require it to be inside ``root``."""
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Path refused: {str(path)!r} resolves outside {root}.")
    return resolved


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


def oom_kill_events(name: str) -> int | None:
    """``oom_kill`` of the cgroup ``memory.events``: also counts a killed child process."""
    out = docker("exec", name, "cat", "/sys/fs/cgroup/memory.events", check=False)
    values = dict(line.split() for line in out.splitlines())
    return int(values["oom_kill"]) if "oom_kill" in values else None


def post_titles_file(base_url: str, titles: list[str]) -> tuple[int, Any]:
    """Upload one title per line to ``/predict/file``, like the demo."""
    response = requests.post(
        local_url(f"{base_url}/predict/file"),
        files={"file": ("titles.txt", "\n".join(titles).encode("utf-8"), "text/plain")},
        timeout=REQUEST_TIMEOUT_S,
    )
    return response.status_code, response.json()


class HealthProbe(threading.Thread):
    """``/health`` every ``HEALTH_PROBE_INTERVAL_S``, failing after Render's probe timeout."""

    def __init__(self, url: str) -> None:
        super().__init__(daemon=True)
        self.url = local_url(url)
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
    req = urllib.request.Request(local_url(url), data=data, headers={"Content-Type": "application/json"})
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


def english_titles(n: int) -> list[str]:
    """``n`` long titles of English words, the same at every call."""
    titles = []
    for i in range(n):
        words, title = random.Random(i), "How"
        while len(title) < TITLE_CHARS - 9:
            title += " " + words.choice(ENGLISH_WORDS)
        titles.append(title[:TITLE_CHARS].strip())
    return titles


def dense_titles(n: int) -> list[str]:
    """``n`` long titles of punctuation: more tokens than the encoder keeps."""
    text = DENSE_PATTERN * (TITLE_CHARS // len(DENSE_PATTERN) + 2)
    return [text[i % len(DENSE_PATTERN) :][:TITLE_CHARS] for i in range(n)]


def timed_file(base_url: str, titles: list[str]) -> dict[str, Any]:
    """One file to ``/predict/file``: status (or error name), titles answered and duration."""
    start = time.perf_counter()
    try:
        status, payload = post_titles_file(base_url, titles)
    except (requests.RequestException, ValueError) as exc:
        status, payload = type(exc).__name__, {}
    return {
        "route": "/predict/file",
        "n_titles": len(titles),
        "n_titles_answered": payload.get("n_titles"),
        "title_chars": [min(map(len, titles)), max(map(len, titles))],
        "status": status,
        "seconds": round(time.perf_counter() - start, 1),
    }


def concurrent_files(base_url: str, titles: list[str]) -> dict[str, Any]:
    """The same file sent twice at the same time."""
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        files = list(pool.map(timed_file, [base_url] * 2, [titles] * 2))
    return {
        "n_files": len(files),
        "n_titles_each": len(titles),
        "statuses": [f["status"] for f in files],
        "seconds": round(time.perf_counter() - start, 1),
    }


def record_memory(name: str, stage: str, memory: dict, peaks: dict) -> None:
    memory[stage] = memory_stat_mib(name)
    peaks[stage] = memory_peak_mib(name)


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
        "-e",
        "STACKTAGGER_ENABLE_TFIDF=0",  # as in render.yaml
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
    # Container-to-container traffic on a private Docker network created for the run, never routed.
    api_url = f"http://{api_name}:{CONTAINER_PORT}"  # NOSONAR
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


def measure_dense_file(args: argparse.Namespace, n_titles: int) -> dict[str, Any]:
    """One file of ``n_titles`` dense titles in a new API container, as configured on Render."""
    name = f"render-measure-api-{os.getpid()}"
    base_url = f"http://127.0.0.1:{args.port}"
    command = run_command(name, args.image, str(load_config().paths.models_dir), args.port, [])
    report: dict[str, Any] = {"command": "docker " + " ".join(command).replace(str(ROOT), "$PWD")}
    sampler = StatsSampler(name)
    try:
        start = time.perf_counter()
        docker(*command)
        report["container_id"] = docker("inspect", "--format", "{{.Id}}", name)[:12]
        sampler.start()
        report["health_seconds"], report["health"] = wait_for_health(name, base_url, start)
        if report["health"] is not None and report["health"]["status"] == "ok":
            logger.info("file of %d dense titles", n_titles)
            report["dense_file"] = timed_file(base_url, dense_titles(n_titles))
        report["memory_peak_mib"] = memory_peak_mib(name)
        report["memory_stat_mib"] = memory_stat_mib(name)
        report["oom_kill_events"] = oom_kill_events(name)
        report["oom_killed"] = state(name)["OOMKilled"]
    finally:
        report["docker_stats"] = sampler.stop() if sampler.ident else None
        docker("rm", "-f", name, check=False)
    return report


def measure_api(cfg: Config, args: argparse.Namespace, *, with_ui: bool) -> dict[str, Any]:
    """One pass: a new API container, as configured in the image and in ``render.yaml``."""
    name = f"render-measure-api-{os.getpid()}"
    network = f"render-measure-{os.getpid()}"
    latency = cfg.evaluation.latency
    base_url = f"http://127.0.0.1:{args.port}"
    titles = demo_examples()
    max_titles = yaml.safe_load(SERVING.read_text(encoding="utf-8"))["max_batch_titles"]
    command = run_command(
        name, args.image, str(cfg.paths.models_dir), args.port, ["--network", network]
    )
    report: dict[str, Any] = {"command": "docker " + " ".join(command).replace(str(ROOT), "$PWD")}
    memory: dict[str, dict[str, float]] = {}
    peaks: dict[str, float | None] = {}
    docker("network", "create", network)
    sampler = StatsSampler(name)
    try:
        start = time.perf_counter()
        docker(*command)
        report["container_id"] = docker("inspect", "--format", "{{.Id}}", name)[:12]
        sampler.start()
        seconds, health = wait_for_health(name, base_url, start)
        report["health_seconds"] = seconds
        report["health"] = health
        if health is not None and health["status"] == "ok":
            record_memory(name, "after_startup", memory, peaks)
            one = [{"title": t} for t in titles]
            for key, route in (
                ("predict", "/predict"),
                ("predict_compare", "/predict/compare"),
                ("similar", "/similar"),
            ):
                logger.info("latency of %s", route)
                report[key] = measure_route(base_url + route, one, latency.n_warmup, latency.n_runs)
            record_memory(name, "after_requests", memory, peaks)
            batch = english_titles(max_titles)
            logger.info("file of %d titles", max_titles)
            probe = HealthProbe(f"{base_url}/health")
            probe.start()
            report["largest_batch"] = timed_file(base_url, batch)
            report["largest_batch"]["health_probe_meanwhile"] = probe.stop()
            record_memory(name, "after_batch", memory, peaks)
            if state(name)["Running"]:
                logger.info("file of %d dense titles", DENSE_TITLES)
                report["dense_batch"] = timed_file(base_url, dense_titles(DENSE_TITLES))
                record_memory(name, "after_dense", memory, peaks)
            if state(name)["Running"]:
                logger.info("two files of %d dense titles at once", CONCURRENT_TITLES)
                report["concurrent_batches"] = concurrent_files(
                    base_url, dense_titles(CONCURRENT_TITLES)
                )
                record_memory(name, "after_concurrent", memory, peaks)
            report["memory_peak_mib"] = memory_peak_mib(name)
            if state(name)["Running"]:
                status, payload = post_titles_file(base_url, [*batch, batch[0]])
                report["over_limit_file"] = {
                    "n_titles": max_titles + 1,
                    "status": status,
                    "detail": payload.get("detail"),
                }
                report["oom_kill_events"] = oom_kill_events(name)
            if with_ui and state(name)["Running"]:
                logger.info("smoke test of the UI")
                report["ui"] = smoke_ui(args.ui_image, name, network)
        report["memory_stat_mib"] = memory
        report["memory_peak_mib_by_stage"] = peaks
        anon = [sample["anon"] for sample in memory.values() if "anon" in sample]
        report["memory_anon_max_mib"] = max(anon) if anon else None
        final = state(name)
        report["running_at_the_end"] = final["Running"]
        report["oom_killed"] = final["OOMKilled"]
        logs = subprocess.run(["docker", "logs", name], capture_output=True, text=True, check=False)
        text = logs.stdout + logs.stderr
        report["hub_download_skipped"] = "Hub download skipped" in text
        report["inconsistent_version_warning"] = "InconsistentVersionWarning" in text
    finally:
        report["docker_stats"] = sampler.stop() if sampler.ident else None
        docker("rm", "-f", name, check=False)
        docker("network", "rm", network, check=False)
    return report


def _files_answered(one_pass: dict[str, Any]) -> bool:
    """Every file of the pass was answered 200: long titles, dense ones and concurrent ones."""
    statuses = [one_pass.get(key, {}).get("status") for key in ("largest_batch", "dense_batch")]
    statuses += one_pass.get("concurrent_batches", {}).get("statuses", [None])
    return all(status == 200 for status in statuses)


def evaluate_criterion(passes: list[dict[str, Any]]) -> dict[str, Any]:
    """No OOM and anon under target on all ``N_PASSES``, peak under target on most of them."""
    completed = [p for p in passes if _files_answered(p)]
    without_oom = [p for p in completed if not p["oom_killed"] and p.get("oom_kill_events") == 0]
    anon = [p for p in completed if (p.get("memory_anon_max_mib") or math.inf) < ANON_MAX_MIB]
    peak = [p for p in completed if (p.get("memory_peak_mib") or math.inf) < PEAK_MAX_MIB]
    return {
        "passes_completed": len(completed),
        "passes_without_oom": len(without_oom),
        "passes_anon_below_target": len(anon),
        "passes_peak_below_target": len(peak),
        "met": len(passes) == N_PASSES
        and len(without_oom) == len(anon) == N_PASSES
        and len(peak) >= PEAK_MIN_PASSES,
    }


def build_history(
    previous: dict[str, Any] | None, first_run: dict[str, Any] | None
) -> dict[str, Any]:
    """Peaks and ``/predict/compare`` p50 of the two first runs (3 models, without TF-IDF).

    ``previous`` is the report being replaced: its ``history`` is carried over, or (first
    migration) its variants are the second run and ``first_run`` the first one.
    """
    if previous and "history" in previous:
        return previous["history"]
    if not (previous and "variants" in previous and first_run):
        raise ValueError("no history to keep: the reports of the two first runs are needed")
    return {
        "runs": [
            {
                "generated_at": run["generated_at"],
                "variants": {
                    name: {
                        "models": variant["models"],
                        "memory_peak_mib": variant["memory_peak_mib"],
                        "predict_compare_client_p50_ms": variant["predict_compare"]["client_ms"][
                            "p50"
                        ],
                        "oom_killed": variant["oom_killed"],
                    }
                    for name, variant in run["variants"].items()
                },
            }
            for run in (first_run, previous)
        ]
    }


def read_report(path: Path) -> dict[str, Any] | None:
    path = path_under(path, ROOT)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", default="stacktagger-render-api:local")
    parser.add_argument("--ui-image", default="stacktagger-render-ui:local")
    parser.add_argument("--port", type=int, default=CONTAINER_PORT, help="host port")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "render_local.json")
    parser.add_argument(
        "--dense-file",
        type=int,
        metavar="N",
        help="only measure one file of N dense titles, stored under the key 'limit_check'",
    )
    args = parser.parse_args(argv)
    try:
        args.output = path_under(args.output, ROOT / "reports")
    except ValueError as error:
        parser.error(f"--output: {error}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.dense_file:
        report = json.loads(args.output.read_text(encoding="utf-8"))
        report["limit_check"] = {
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "image": args.image,
            "image_id": docker("image", "inspect", "--format", "{{.Id}}", args.image),
            "limits": report["limits"],
            "protocol": f"one /predict/file of {args.dense_file} dense titles of {TITLE_CHARS} "
            "characters, one new API container, same command as the passes",
        } | measure_dense_file(args, args.dense_file)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        logger.info("written: %s", args.output)
        return 0
    cfg = load_config()
    history = build_history(
        read_report(args.output), read_report(ROOT / "reports" / "render_local_run1.json")
    )

    passes = []
    for number in range(1, N_PASSES + 1):
        logger.info("pass %d of %d", number, N_PASSES)
        passes.append({"pass": number} | measure_api(cfg, args, with_ui=number == 1))

    server = json.loads(docker("version", "--format", "{{json .Server}}"))
    report = {
        "schema_version": 2,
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
        "criterion": {
            "n_passes": N_PASSES,
            "oom": "none on any pass (State.OOMKilled and memory.events oom_kill)",
            "anon_below_mib_every_pass": ANON_MAX_MIB,
            "peak_below_mib": PEAK_MAX_MIB,
            "peak_min_passes": PEAK_MIN_PASSES,
        },
        "latency_protocol": {
            "n_warmup": cfg.evaluation.latency.n_warmup,
            "n_runs": cfg.evaluation.latency.n_runs,
            "requests": "sequential, back to back, titles of the demo examples",
        },
        "batch_protocol": {
            "largest_batch": f"max_batch_titles English titles of up to {TITLE_CHARS} characters",
            "dense_batch": f"{DENSE_TITLES} punctuation titles of {TITLE_CHARS} characters "
            "(not max_batch_titles: too slow at this CPU)",
            "concurrent_batches": f"two files of {CONCURRENT_TITLES} dense titles at once",
            "route": "/predict/file, one .txt file",
        },
        "memory_method": "memory_peak_mib: /sys/fs/cgroup/memory.peak (page cache included); "
        "docker_stats: polled docker stats (inactive file cache excluded); anon: memory.stat read "
        "after startup, after the latency requests and after each file stage (maximum of these, not "
        "a continuous peak). 1 MiB = 1048576 bytes.",
        "passes": passes,
        "result": evaluate_criterion(passes),
        "history": history,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("written: %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
