"""Guard the dev extra: notebook tests import nbformat, so it must be declared, not transitive."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _dev_extra_names() -> set[str]:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    specs = project["optional-dependencies"]["dev"]
    return {re.split(r"[\s\[<>=!~;]", spec, maxsplit=1)[0].lower() for spec in specs}


def test_nbformat_is_declared_in_dev_extra() -> None:
    assert "nbformat" in _dev_extra_names()
