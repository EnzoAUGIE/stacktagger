"""Backtracking-free regexes keep the exact behaviour of the former ones (Sonar S8786).

Seams: ``stacktagger.export_experiments._N_SEEDS`` and ``scripts/create_issues.HEADER``.
The former patterns are written out below as the independent reference.
"""

from __future__ import annotations

import importlib.util
import re
import time

import pytest

from stacktagger.export_experiments import _N_SEEDS
from tests.conftest import REPO_ROOT

OLD_N_SEEDS = re.compile(r"(\d+)\s+seeds")
OLD_HEADER = re.compile(r"^### (T\d{2}) — (.+?) · (MUST|SHOULD|COULD)(?: · (.+))?$")


@pytest.fixture(scope="module")
def header():
    path = REPO_ROOT / "scripts" / "create_issues.py"
    spec = importlib.util.spec_from_file_location("create_issues", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HEADER


N_SEEDS_INPUTS = [
    "3 seeds",
    "moyenne sur 12 seeds",
    "12\n seeds",
    "x12 seeds",
    "3seeds",
    "seeds 3",
    "3 \t seeds et 5 seeds",
    "",
    "1 2 3 seeds",
    "007 seeds",
    "3 seeders",
]

HEADER_INPUTS = [
    "### T00 — Scaffolding du repo · MUST · rôle : architecte",
    "### T01 — Chargement · MUST · lot A",
    "### T04 — M0 baseline · SHOULD",
    "### T20 — Stretch · COULD · lot F",
    "### T20 — Titre avec · point médian · COULD · lot F",
    "### T20 — Titre · MUST · lot A · COULD",
    "### T20 — Titre · NEVER · lot A",
    "### T2 — court · MUST",
    "### T20 —  · MUST",
    "### T20 — Titre · MUST ·",
    "## T20 — Titre · MUST",
    "",
]


@pytest.mark.parametrize("text", N_SEEDS_INPUTS)
def test_n_seeds_same_match_as_before(text):
    old, new = OLD_N_SEEDS.search(text), _N_SEEDS.search(text)
    assert (new.group(1) if new else None) == (old.group(1) if old else None)


@pytest.mark.parametrize("line", HEADER_INPUTS)
def test_header_same_groups_as_before(header, line):
    old, new = OLD_HEADER.match(line), header.match(line)
    assert (new.groups() if new else None) == (old.groups() if old else None)


def test_pathological_inputs_stay_fast(header):
    start = time.perf_counter()
    _N_SEEDS.search("1" * 50_000 + " seed")
    header.match("### T00 — " + " · MUST" * 5_000 + "x")
    header.match("### T00 — " + "a" * 50_000)
    assert time.perf_counter() - start < 1.0
