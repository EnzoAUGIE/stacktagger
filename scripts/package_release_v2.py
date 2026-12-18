"""Build the v2 release zips in ``dist/`` and print the ``gh release create`` command (T28).

It never runs ``gh`` and never pushes: Enzo runs the printed command (annexe B of ``PLAN.md``).

    STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python scripts/package_release_v2.py
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from pathlib import Path

from stacktagger.config import load_config
from stacktagger.release import RELEASE_MODELS, build_release_zip

DEFAULT_OUT = Path("dist")
RELEASE_TAG = "v2.0.0"
logger = logging.getLogger("package_release_v2")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=list(RELEASE_MODELS))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    zips = []
    for model in args.models:
        try:
            zips.append(build_release_zip(cfg, model, args.out))
        except FileNotFoundError as exc:
            logger.error("%s", exc)
            return 1
    command = ["gh", "release", "create", RELEASE_TAG, *map(str, zips)]
    sys.stdout.write("À lancer par Enzo (non exécuté ici) :\n" + shlex.join(command) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
