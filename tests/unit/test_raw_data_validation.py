"""Validation of the two raw CSV files of ``data/raw`` (T29.4), read-only.

Each assertion states a fact checked on the real files. The sha256 pins make any modification
of ``data/raw`` visible: the posts hash is pinned here, the recent hash comes from the one-shot
drift report (``reports/drift_recent.json``), which recorded it when the file was opened.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from stacktagger.data.load import RAW_COLUMNS
from stacktagger.data.recent import RECENT_COLUMNS, load_recent, normalize_tag

ROOT = Path(__file__).resolve().parents[2]
POSTS = ROOT / "data" / "raw" / "stackoverflow_posts.csv"
RECENT = ROOT / "data" / "raw" / "stackoverflow_questions.csv"
DRIFT_REPORT = ROOT / "reports" / "drift_recent.json"

POSTS_SHA256 = "574c65bce6f1a9f4e67a6af42fd5c67aefebcd8cb54ab35eec90d74aa73fef30"
UTF8_BOM = b"\xef\xbb\xbf"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def posts() -> pd.DataFrame:
    return pd.read_csv(POSTS, keep_default_na=False)


@pytest.fixture(scope="module")
def recent_rows() -> list[list[str]]:
    with RECENT.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle, delimiter=";"))


@pytest.fixture(scope="module")
def drift() -> dict:
    return json.loads(DRIFT_REPORT.read_text(encoding="utf-8"))


# --- stackoverflow_posts.csv (long format, comma, no BOM) ---------------------------------------


def test_posts_file_is_unchanged():
    assert _sha256(POSTS) == POSTS_SHA256


def test_posts_has_no_bom_and_decodes_as_strict_utf8():
    raw = POSTS.read_bytes()
    assert not raw.startswith(UTF8_BOM)
    raw.decode("utf-8")


def test_posts_is_comma_separated_with_the_exact_columns():
    header = POSTS.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == list(RAW_COLUMNS)
    assert tuple(pd.read_csv(POSTS, nrows=0).columns) == RAW_COLUMNS


def test_posts_row_and_question_counts(posts):
    assert len(posts) == 9999
    assert posts["post_id"].nunique() == 4609


def test_posts_ids_are_integers_and_positions_are_between_0_and_4(posts):
    for column in ("post_id", "tag_id", "tag_position"):
        assert pd.api.types.is_integer_dtype(posts[column]), column
    assert posts["tag_position"].between(0, 4).all()


def test_posts_titles_are_non_empty_and_unique_per_post(posts):
    assert (posts["title"].str.strip() != "").all()
    assert posts.groupby("post_id")["title"].nunique().eq(1).all()


def test_posts_have_one_to_five_tags_with_unique_positions(posts):
    sizes = posts.groupby("post_id").size()
    assert sizes.between(1, 5).all()
    assert not posts.duplicated(["post_id", "tag_position"]).any()
    assert not posts.duplicated(["post_id", "tag_name"]).any()


def test_posts_positions_are_not_always_contiguous(posts):
    """149 posts have a gap (25 start at 1, 5 at 2): the position cannot be used as a rank."""
    first = posts.groupby("post_id")["tag_position"].min().value_counts().to_dict()
    assert first == {0: 4579, 1: 25, 2: 5}
    contiguous = posts.groupby("post_id")["tag_position"].apply(
        lambda s: sorted(s) == list(range(len(s)))
    )
    assert int((~contiguous).sum()) == 149


def test_posts_tag_name_and_tag_id_are_a_bijection(posts):
    assert posts.groupby("tag_name")["tag_id"].nunique().eq(1).all()
    assert posts.groupby("tag_id")["tag_name"].nunique().eq(1).all()


def test_posts_tags_are_non_empty_lowercase_without_whitespace(posts):
    tags = posts["tag_name"]
    assert (tags != "").all()
    assert (tags == tags.str.lower()).all()
    assert not tags.str.contains(r"\s").any()


def test_posts_null_tag_is_a_string_and_never_a_nan(posts):
    assert not posts["tag_name"].isna().any()
    assert (posts["tag_name"] == "null").sum() == 4
    assert (pd.read_csv(POSTS)["tag_name"].isna()).sum() == 4  # the default NaN parsing eats it


# --- stackoverflow_questions.csv (wide format, semicolon, BOM) ----------------------------------


def test_recent_file_is_unchanged(drift):
    assert _sha256(RECENT) == drift["protocol"]["recent_csv_sha256"]


def test_recent_starts_with_a_bom_and_decodes_as_strict_utf8_sig():
    raw = RECENT.read_bytes()
    assert raw.startswith(UTF8_BOM)
    raw.decode("utf-8-sig")


def test_recent_header_is_exact(recent_rows):
    assert tuple(recent_rows[0]) == RECENT_COLUMNS
    assert ";".join(recent_rows[0]) == "question;tag1;tag2;tag3;tag4;tag5"


def test_recent_every_row_has_six_fields(recent_rows):
    assert len(recent_rows) == 4001
    assert {len(row) for row in recent_rows} == {6}


def test_recent_questions_are_non_empty(recent_rows):
    assert all(row[0].strip() for row in recent_rows[1:])


def test_recent_tags_are_non_empty_after_normalisation_and_without_inner_whitespace(recent_rows):
    for row in recent_rows[1:]:
        tags = [normalize_tag(cell) for cell in row[1:]]
        non_empty = [t for t in tags if t]
        assert 2 <= len(non_empty) <= 5, row
        assert tags[: len(non_empty)] == non_empty, row  # filled cells form a prefix
        assert not any(any(c.isspace() for c in t) for t in non_empty), row


def test_recent_tags_are_already_normalised(recent_rows):
    """The normalisation changes no cell of this file (drift report: n_tags_normalized = 0)."""
    cells = [cell for row in recent_rows[1:] for cell in row[1:] if cell]
    assert all(normalize_tag(cell) == cell for cell in cells)


def test_recent_null_tag_is_kept_as_a_string(recent_rows, drift):
    cells = [cell for row in recent_rows[1:] for cell in row[1:]]
    assert cells.count("null") == drift["dataset"]["n_null_tag"] == 1
    loaded, _ = load_recent(RECENT)
    assert sum(tag == "null" for tags in loaded["tags"] for tag in tags) == 1


def test_load_recent_drops_exactly_the_recorded_empty_questions(drift):
    loaded, stats = load_recent(RECENT)
    assert stats.n_rows == drift["dataset"]["n_rows"] == 4000
    assert stats.n_empty_questions == drift["dataset"]["n_empty_questions"]
    assert len(loaded) == stats.n_rows - stats.n_empty_questions
    assert stats.has_bom is True
