"""Tests for the recent-questions loader (seam: ``load_recent`` and ``normalize_tag``)."""

from pathlib import Path

import pytest

from stacktagger.data.recent import (
    RECENT_SOURCE,
    load_recent,
    normalize_tag,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "mini_questions.csv"
BOM = b"\xef\xbb\xbf"


@pytest.fixture
def loaded():
    return load_recent(FIXTURE)


def _tags_of(df, title):
    return df.loc[df["title"] == title, "tags"].iloc[0]


def test_bom_is_not_part_of_the_first_column(loaded):
    df, stats = loaded
    assert list(df.columns) == ["post_id", "title", "tags", "source"]
    assert stats.has_bom is True
    assert not any("﻿" in title for title in df["title"])
    assert df["title"].iloc[0] == "How do I parse JSON in Java"


def test_file_without_bom_is_read_identically(tmp_path, loaded):
    plain = tmp_path / "plain.csv"
    plain.write_bytes(FIXTURE.read_bytes().removeprefix(BOM))
    df_plain, stats_plain = load_recent(plain)
    df, _ = loaded
    assert stats_plain.has_bom is False
    assert df_plain.equals(df)


def test_semicolon_inside_quoted_question_is_kept(loaded):
    df, _ = loaded
    assert 'a "b"; c' in set(df["title"])
    assert _tags_of(df, 'a "b"; c') == ["python"]


def test_empty_cells_are_dropped_never_nan(loaded):
    df, _ = loaded
    for tags in df["tags"]:
        assert all(isinstance(tag, str) and tag != "" for tag in tags)
    assert _tags_of(df, "Why does php fail") == ["php"]


def test_null_tag_is_kept_as_a_string(loaded):
    df, _ = loaded
    assert _tags_of(df, "Null pointer question") == ["null", "java"]


def test_tags_are_lowercased_stripped_and_hyphenated(loaded):
    df, stats = loaded
    assert _tags_of(df, "Capitalised tag question") == ["python", "sorting"]
    assert _tags_of(df, "Padded tag question") == ["c#", ".net"]
    assert _tags_of(df, "Visual studio debugging") == ["visual-studio", "c#"]
    assert stats.n_tags_normalized == 3


def test_duplicate_tags_are_removed_in_order(loaded):
    df, stats = loaded
    assert _tags_of(df, "Duplicate tags") == ["java"]
    assert stats.n_duplicate_tags == 1


def test_post_ids_are_r_prefixed_row_ranks(loaded):
    df, _ = loaded
    ids = list(df["post_id"])
    assert len(set(ids)) == len(ids)
    assert ids[0] == "r-1"
    # Row 10 (empty question) is dropped but the ranks of the following rows are kept.
    assert "r-10" not in ids
    assert ids[-2:] == ["r-11", "r-12"]


def test_source_is_recent(loaded):
    df, _ = loaded
    assert set(df["source"]) == {RECENT_SOURCE} == {"recent"}


def test_numeric_question_stays_a_string(loaded):
    df, _ = loaded
    row = df.loc[df["post_id"] == "r-11"].iloc[0]
    assert row["title"] == "1234"
    assert isinstance(row["title"], str)


def test_empty_question_is_dropped_and_counted(loaded):
    df, stats = loaded
    assert stats.n_empty_questions == 1
    assert stats.n_rows == 12
    assert len(df) == 11


def test_question_without_tags_is_kept_and_counted(loaded):
    df, stats = loaded
    assert _tags_of(df, "Question without tags") == []
    assert stats.n_without_tags == 1


def test_wrong_separator_raises(tmp_path):
    path = tmp_path / "comma.csv"
    path.write_text("question,tag1,tag2,tag3,tag4,tag5\nhello,a,,,,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        load_recent(path)


def test_missing_column_raises(tmp_path):
    path = tmp_path / "short.csv"
    path.write_text("question;tag1;tag2\nhello;a;\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tag3"):
        load_recent(path)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Python", "python"),
        ("  c#  ", "c#"),
        ("visual studio", "visual-studio"),
        ("visual \t  studio", "visual-studio"),
        ("asp.net-mvc", "asp.net-mvc"),
        ("c++", "c++"),
        ("null", "null"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_normalize_tag(raw, expected):
    assert normalize_tag(raw) == expected
