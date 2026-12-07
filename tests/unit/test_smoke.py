"""Smoke test: the package is importable."""

import stacktagger


def test_package_exposes_a_version_string():
    assert isinstance(stacktagger.__version__, str)
