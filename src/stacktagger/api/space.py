"""Entry point of the deployed API (T24, T26): download the models, then serve the API.

``python -m stacktagger.api.space``, used by the Hugging Face Space and by the Render service.
By default a failed or skipped download does not stop the startup: the API starts in Degraded
mode (``/health`` answers ``degraded``).

Environment (deployment settings, documented exception to rule 6 like ``API_URL``):

- ``PORT``: overrides the port of ``serving.yaml`` (set by Render);
- ``STACKTAGGER_REQUIRE_HEALTHY`` (``1`` / ``0``, default ``0``): strict mode, the process exits
  with a non-zero code instead of serving an incomplete deployment.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from stacktagger.api.dependencies import load_serving_config
from stacktagger.api.logging import configure_json_logging
from stacktagger.api.main import STARTUP_REFUSED
from stacktagger.api.main import main as serve
from stacktagger.config import load_config
from stacktagger.hub import MODELS_REPO_ENV, MODELS_REVISION_ENV, fetch_artifacts

PORT_ENV = "PORT"
REQUIRE_HEALTHY_ENV = "STACKTAGGER_REQUIRE_HEALTHY"

logger = logging.getLogger("stacktagger.api.space")


def _read_port(value: str | None) -> int | None:
    """``$PORT`` as an integer in 1..65535, ``None`` when unset or empty."""
    if not value:
        return None
    if not (value.isascii() and value.isdigit() and 1 <= int(value) <= 65535):
        raise ValueError(f"{PORT_ENV} must be an integer between 1 and 65535, got {value!r}")
    return int(value)


def _read_flag(value: str | None) -> bool:
    """``$STACKTAGGER_REQUIRE_HEALTHY``: ``1`` or ``0``, unset or empty meaning ``0``."""
    if value not in (None, "", "0", "1"):
        raise ValueError(f"{REQUIRE_HEALTHY_ENV} must be 1 or 0, got {value!r}")
    return value == "1"


def main() -> int:
    cfg = load_config()
    serving = load_serving_config(cfg)
    configure_json_logging(serving.log_level)
    try:
        port = _read_port(os.environ.get(PORT_ENV))
        require_healthy = _read_flag(os.environ.get(REQUIRE_HEALTHY_ENV))
    except ValueError as exc:
        logger.error("%s : %s", STARTUP_REFUSED, exc)
        return 1
    repo_id = os.environ.get(MODELS_REPO_ENV)
    revision = os.environ.get(MODELS_REVISION_ENV)
    if require_healthy and repo_id and not revision:
        logger.error(
            "%s : révision non épinglée, renseignez %s avec le SHA d'un commit de %s",
            STARTUP_REFUSED,
            MODELS_REVISION_ENV,
            repo_id,
        )
        return 1
    outcome = fetch_artifacts(
        cfg,
        serving.models,
        similarity=serving.similarity,
        repo_id=repo_id,
        revision=revision,
    )
    if not outcome.ok:
        if require_healthy and repo_id:  # without a repository, the models are mounted
            logger.error("%s : modèles non téléchargés (%s)", STARTUP_REFUSED, outcome.reason)
            return 1
        logger.warning("Models not downloaded (%s): continuing with local models", outcome.reason)
    options: dict[str, Any] = {}
    if port is not None or require_healthy:
        options = {"port": port, "require_healthy": require_healthy}
    return serve(**options)


if __name__ == "__main__":
    raise SystemExit(main())
