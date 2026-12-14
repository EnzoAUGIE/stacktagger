"""Upload staged Space folders (used by deploy_hf_spaces.sh). Dry run unless ``--push``.

Arguments: ``--push`` (optional), then ``<space_id>=<folder>`` pairs. No token is read here.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from stacktagger.hub import deploy_space

logger = logging.getLogger("hf_upload_space")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--push", action="store_true")
    parser.add_argument("targets", nargs="+", help="<space_id>=<folder>")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for target in args.targets:
        space_id, _, folder = target.partition("=")
        if not folder or not Path(folder).is_dir():
            parser.error(f"invalid target {target!r}")
        files = deploy_space(Path(folder), space_id, push=args.push)
        verb = "envoyé" if args.push else "essai à blanc (rien n'est envoyé)"
        logger.info("%s : %d fichiers vers le Space %s", verb, len(files), space_id)
        logger.info("https://huggingface.co/spaces/%s", space_id)
    if args.push:
        logger.info("Les Spaces construisent leur image : suivre les logs sur la page du Space.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
