"""Tests of ``data.load.load_raw`` on tests/fixtures/mini_posts.csv.

Hand-computed expectations: 30 rows, 12 questions, 1 "null" tag row (question 2002570).
"""

import logging

import pandas as pd
import pytest

from stacktagger.data.load import load_raw


def test_load_raw_keeps_null_tag_as_a_string(mini_csv_path):
    df = load_raw(mini_csv_path)
    null_rows = df[df["tag_name"] == "null"]
    assert len(null_rows) == 1
    assert null_rows["post_id"].item() == 2002570
    assert not df.isna().any().any()


def test_load_raw_returns_expected_columns_and_dtypes(mini_csv_path):
    df = load_raw(mini_csv_path)
    assert len(df) == 30
    assert df["post_id"].nunique() == 12
    for col in ("post_id", "tag_id", "tag_position"):
        assert df[col].dtype == "int64"
    for col in ("title", "tag_name"):
        assert pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object
        assert all(isinstance(v, str) for v in df[col])


def test_load_raw_missing_column_raises_and_lists_it(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("post_id,tag_name,tag_id,title\n1,c#,9,hello\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tag_position"):
        load_raw(bad)


def test_load_raw_logs_counts(mini_csv_path, caplog):
    with caplog.at_level(logging.INFO, logger="stacktagger.data.load"):
        load_raw(mini_csv_path)
    assert "30 rows" in caplog.text
    assert "12 questions" in caplog.text
