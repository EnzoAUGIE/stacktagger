"""Publish the served models to a Hugging Face model repository (T24).

Dry run by default (lists files, no network). ``--push`` uploads. Never run by CI.
No token is read here: ``huggingface_hub`` uses the credentials the user set up themselves.

    uv run python scripts/publish_models_hf.py                    # dry run
    uv run python scripts/publish_models_hf.py --push             # publish
    uv run python scripts/publish_models_hf.py --push --with-distilbert

Generation v2 (T28) goes to the ``v2/`` folder of the same repository; dry run unless ``--push``
(only Enzo pushes):

    STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python scripts/publish_models_hf.py

ONNX encoder alone (T26, after ``make export-onnx``); ``--verify-revision`` only reads the Hub:

    uv run python scripts/publish_models_hf.py --onnx             # dry run
    uv run python scripts/publish_models_hf.py --onnx --push      # prints the SHA to pin
    uv run python scripts/publish_models_hf.py --verify-revision <SHA>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from stacktagger.config import Config, load_config
from stacktagger.hub import (
    MODELS_REVISION_ENV,
    list_revision_files,
    onnx_repo_files,
    publish_artifacts,
    publish_onnx,
)

DEFAULT_REPO_ID = "EnzoAUGIE/stacktagger-models"
DEFAULT_MODELS = ["minilm_linear", "tfidf_linear", "naive"]
logger = logging.getLogger("publish_models_hf")


def _shown(cfg: Config, path: Path) -> str:
    """v1 files are shown relative to ``models/``; v2 ones from the root (``models/v2/...``)."""
    return path.relative_to(cfg.root if cfg.generation != "v1" else cfg.paths.models_dir).as_posix()


def _verify_revision(cfg: Config, repo_id: str, revision: str) -> int:
    present = set(list_revision_files(repo_id, revision))
    missing = [name for name in onnx_repo_files(cfg) if name not in present]
    for name in missing:
        logger.error("absent de la révision %s : %s", revision, name)
    if not missing:
        logger.info("la révision %s contient l'encodeur ONNX", revision)
    return 1 if missing else 0


def _publish_onnx(cfg: Config, repo_id: str, push: bool) -> int:
    outcome = publish_onnx(cfg, repo_id=repo_id, push=push)
    mode = "publié" if push else "essai à blanc (rien n'est envoyé)"
    total = sum(f.stat().st_size for f in outcome.files)
    logger.info(
        "%s : %d fichiers, %.1f Mo vers %s", mode, len(outcome.files), total / 1e6, repo_id
    )
    for path in outcome.files:
        logger.info("  %s", _shown(cfg, path))
    if outcome.commit_sha:
        logger.info("%s: %s", MODELS_REVISION_ENV, outcome.commit_sha)
        logger.info("à recopier dans render.yaml, sous la clé %s :", MODELS_REVISION_ENV)
        logger.info("        value: %s", outcome.commit_sha)
    return 0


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
    parser.add_argument("--onnx", action="store_true", help="publish the ONNX encoder alone")
    parser.add_argument(
        "--verify-revision",
        metavar="SHA",
        help="check that a revision holds the ONNX encoder (read only)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    if args.verify_revision:
        return _verify_revision(cfg, args.repo_id, args.verify_revision)
    if args.onnx:
        return _publish_onnx(cfg, args.repo_id, args.push)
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
        logger.info("  %s", _shown(cfg, path))
    if args.push:
        logger.info("https://huggingface.co/%s", args.repo_id)
    return 0 if files else 1


if __name__ == "__main__":
    raise SystemExit(main())
