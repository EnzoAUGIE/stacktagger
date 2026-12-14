"""Entry point of the Hugging Face API Space (T24): download the models, then serve the API.

``python -m stacktagger.api.space``. A failed or skipped download does not stop the startup:
the API starts in Degraded mode (``/health`` answers ``degraded``).
"""

from __future__ import annotations

import logging
import os

from stacktagger.api.dependencies import load_serving_config
from stacktagger.api.logging import configure_json_logging
from stacktagger.api.main import main as serve
from stacktagger.config import load_config
from stacktagger.hub import MODELS_REPO_ENV, MODELS_REVISION_ENV, fetch_artifacts

logger = logging.getLogger("stacktagger.api.space")


def main() -> int:
    cfg = load_config()
    serving = load_serving_config(cfg)
    configure_json_logging(serving.log_level)
    outcome = fetch_artifacts(
        cfg,
        serving.models,
        similarity=serving.similarity,
        repo_id=os.environ.get(MODELS_REPO_ENV),
        revision=os.environ.get(MODELS_REVISION_ENV),
    )
    if not outcome.ok:
        logger.warning("Models not downloaded (%s): continuing with local models", outcome.reason)
    return serve()


if __name__ == "__main__":
    raise SystemExit(main())
