"""Smoke test of the deployed API (T29): wake-up via ``/health``, then one ``/predict``.

Standard library only: the scheduled ``smoke-prod`` workflow runs it with the runner's system
Python, without installing the project. The base URL is a deployment setting passed by the
workflow (``--base-url``), never hard-coded here. Exit code 0 when everything is correct, 1
otherwise; failures are reported as GitHub ``::error::`` annotations on stdout (the workflow
command protocol, not logging).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

RETRYABLE_STATUSES = frozenset({502, 503, 504})
DEFAULT_WAKE_BUDGET_S = 180.0
HEALTH_INTERVAL_S = 10.0
HEALTH_REQUEST_TIMEOUT_S = 30.0
PREDICT_REQUEST_TIMEOUT_S = 60.0
TOP_K = 5
EXPECTED_RANK = 3  # the expected tag must be among the first three suggested


@dataclass(frozen=True)
class SmokeResult:
    ok: bool
    step: str
    detail: str
    default_model: str = ""


class _Retry(Exception):
    """The server is not ready yet (cold start): try again."""


def _request(
    url: str, *, opener: Callable[..., Any], timeout: float, body: dict[str, Any] | None = None
) -> tuple[int, bytes]:
    """One HTTP call; an HTTP error status is returned, a network failure raises ``_Retry``."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {} if body is None else {"Content-Type": "application/json"}
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with opener(request, timeout=timeout) as response:
            return int(response.status), bytes(response.read())
    except urllib.error.HTTPError as exc:
        return int(exc.code), b""
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise _Retry(f"{type(exc).__name__}: {exc}") from exc


def _health_once(base_url: str, opener: Callable[..., Any], timeout: float) -> SmokeResult:
    """One ``/health`` attempt; raises ``_Retry`` for a state worth waiting for."""
    status, raw = _request(f"{base_url}/health", opener=opener, timeout=timeout)
    if status in RETRYABLE_STATUSES:
        raise _Retry(f"HTTP {status}")
    if status != 200:
        return SmokeResult(False, "health", f"HTTP {status} inattendu")
    try:
        payload = json.loads(raw)
        state, model = payload["status"], payload["default_model"]
        loaded, similarity = payload["models_loaded"], payload["similarity_available"]
    except (ValueError, KeyError, TypeError) as exc:
        return SmokeResult(False, "health", f"réponse invalide ({type(exc).__name__})")
    if state == "degraded":
        raise _Retry("statut degraded")
    if state != "ok":
        return SmokeResult(False, "health", f"statut inattendu : {state!r}")
    if not isinstance(loaded, list) or model not in loaded:
        return SmokeResult(False, "health", f"modèle par défaut {model!r} non chargé")
    if not isinstance(similarity, bool):
        return SmokeResult(False, "health", "similarity_available n'est pas un booléen")
    return SmokeResult(True, "health", f"ok, modèle par défaut {model}", default_model=model)


def wait_healthy(
    base_url: str,
    *,
    budget_s: float,
    interval_s: float,
    request_timeout_s: float,
    opener: Callable[..., Any] = urllib.request.urlopen,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> SmokeResult:
    """Poll ``/health`` every ``interval_s`` until it is healthy or ``budget_s`` is spent."""
    start = clock()
    last = "aucune tentative"
    while True:
        try:
            return _health_once(base_url, opener, request_timeout_s)
        except _Retry as exc:
            last = str(exc)
            logger.info("health pas prêt : %s", last)
        if clock() - start + interval_s > budget_s:
            return SmokeResult(False, "health", f"pas prêt après {budget_s:.0f} s ({last})")
        sleep(interval_s)


def _check_tags(tags: object, expected_tag: str) -> str | None:
    """The reason why ``tags`` is not a correct Suggestion, or ``None``."""
    if not isinstance(tags, list) or len(tags) != TOP_K:
        return f"{TOP_K} tags attendus"
    scores: list[float] = []
    for item in tags:
        if not isinstance(item, dict) or not isinstance(item.get("tag"), str):
            return "entrée de tag invalide"
        score = item.get("score")
        if isinstance(score, bool) or not isinstance(score, int | float) or not 0 <= score <= 1:
            return "score hors de [0, 1]"
        if not isinstance(item.get("above_threshold"), bool):
            return "above_threshold n'est pas un booléen"
        scores.append(float(score))
    if scores != sorted(scores, reverse=True):
        return "scores non triés par ordre décroissant"
    if expected_tag not in [item["tag"] for item in tags[:EXPECTED_RANK]]:
        return f"tag attendu {expected_tag!r} absent du top {EXPECTED_RANK}"
    return None


def check_predict(
    base_url: str,
    title: str,
    expected_tag: str,
    *,
    default_model: str,
    top_k: int = TOP_K,
    request_timeout_s: float = PREDICT_REQUEST_TIMEOUT_S,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> SmokeResult:
    """One ``POST /predict`` and the checks of its answer (schema, model, ranking, tag)."""
    try:
        status, raw = _request(
            f"{base_url}/predict",
            opener=opener,
            timeout=request_timeout_s,
            body={"title": title, "top_k": top_k},
        )
    except _Retry as exc:
        return SmokeResult(False, "predict", f"appel impossible ({exc})")
    if status != 200:
        return SmokeResult(False, "predict", f"HTTP {status}")
    try:
        payload = json.loads(raw)
        model, tags = payload["model"], payload["tags"]
    except (ValueError, KeyError, TypeError) as exc:
        return SmokeResult(False, "predict", f"réponse invalide ({type(exc).__name__})")
    if model != default_model:
        return SmokeResult(False, "predict", f"modèle {model!r} au lieu de {default_model!r}")
    problem = _check_tags(tags, expected_tag)
    if problem is not None:
        return SmokeResult(False, "predict", problem)
    return SmokeResult(True, "predict", f"ok, {expected_tag!r} dans le top {EXPECTED_RANK}")


def _escape(text: str) -> str:
    """Escape a workflow-command payload (``%``, CR, LF) per the GitHub protocol."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _annotate(result: SmokeResult) -> None:
    """GitHub workflow command: shown at the top of the run page."""
    sys.stdout.write(f"::error::{_escape(f'{result.step} : {result.detail}')}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke test of the deployed StackTagger API.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--expect-tag", required=True)
    parser.add_argument("--wake-budget", type=float, default=DEFAULT_WAKE_BUDGET_S)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    base_url = args.base_url.rstrip("/")

    health = wait_healthy(
        base_url,
        budget_s=args.wake_budget,
        interval_s=HEALTH_INTERVAL_S,
        request_timeout_s=HEALTH_REQUEST_TIMEOUT_S,
    )
    logger.info("%s : %s", health.step, health.detail)
    if not health.ok:
        _annotate(health)
        return 1
    predict = check_predict(
        base_url,
        args.title,
        args.expect_tag,
        default_model=health.default_model,
    )
    logger.info("%s : %s", predict.step, predict.detail)
    if not predict.ok:
        _annotate(predict)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
