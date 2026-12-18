"""Committed v2 split report against the committed drift report (artifact test)."""

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLIT_REPORT = REPO_ROOT / "reports" / "v2" / "split_v2.json"
DRIFT_REPORT = REPO_ROOT / "reports" / "drift_recent.json"

pytestmark = pytest.mark.skipif(not SPLIT_REPORT.exists(), reason="split_v2.json not built yet")


@pytest.fixture(scope="module")
def split_report() -> dict:
    return json.loads(SPLIT_REPORT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def drift_dataset() -> dict:
    return json.loads(DRIFT_REPORT.read_text(encoding="utf-8"))["dataset"]


def test_negatives_are_all_the_out_of_space_recent_questions(split_report, drift_dataset):
    assert split_report["totals"]["recent_negative"] == drift_dataset["n_out_of_space"]


def test_labelled_recent_questions_are_all_in_the_split(split_report, drift_dataset):
    assert split_report["totals"]["recent_labelled"] == drift_dataset["n_labelled"]


def test_test_part_has_no_historical_question(split_report):
    assert split_report["composition"]["test"]["historical"] == 0


def test_every_part_has_labelled_questions_and_negatives(split_report):
    for part, composition in split_report["composition"].items():
        assert composition["recent_labelled"] > 0, part
        assert composition["recent_negative"] > 0, part


def test_test_part_carries_no_per_label_count(split_report):
    assert set(split_report["test"]) == {"n_questions", "n_labels_present"}
