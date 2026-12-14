"""Publish the served models to a Hugging Face model repository (T24).

Dry run by default (lists files, no network). ``--push`` uploads. Never run by CI.
No token is read here: ``huggingface_hub`` uses the credentials the user set up themselves.

    uv run python scripts/publish_models_hf.py                    # dry run
    uv run python scripts/publish_models_hf.py --push             # publish
    uv run python scripts/publish_models_hf.py --push --with-distilbert
"""

from __future__ import annotations

import argparse
import logging

from stacktagger.config import load_config
from stacktagger.hub import publish_artifacts

DEFAULT_REPO_ID = "EnzoAUGIE/stacktagger-models"
DEFAULT_MODELS = ["minilm_linear", "tfidf_linear", "naive"]
logger = logging.getLogger("publish_models_hf")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--push", action="store_true", help="really upload (default: dry run)")
    parser.add_argument("--private", action="store_true")
    parser.add_argument(
        "--with-distilbert",
        action="store_true",
        help="also publish distilbert (heavier; checkpoints never included)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    models = DEFAULT_MODELS + (["distilbert"] if args.with_distilbert else [])
    files = publish_artifacts(
        cfg,
        models,
        similarity=True,
        repo_id=args.repo_id,
        private=args.private,
        push=args.push,
    )
    total = sum(f.stat().st_size for f in files)
    mode = "publié" if args.push else "essai à blanc (rien n'est envoyé)"
    logger.info("%s : %d fichiers, %.1f Mo vers %s", mode, len(files), total / 1e6, args.repo_id)
    for path in files:
        logger.info("  %s", path.relative_to(cfg.paths.models_dir).as_posix())
    if args.push:
        logger.info("https://huggingface.co/%s", args.repo_id)
    return 0 if files else 1


if __name__ == "__main__":
    raise SystemExit(main())
