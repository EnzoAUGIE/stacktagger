"""Tests of ``data.load.load_raw`` on tests/fixtures/mini_posts.csv.

Hand-computed expectations: 30 rows, 12 questions, 1 "null" tag row (question 2002570).
"""

import json
import logging

import numpy as np
import pandas as pd
import pytest

from stacktagger.data.load import load_raw, load_split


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


def _write_split_project(cfg, post_ids, splits, extra=None):
    """Write a tiny dataset/labels/splits triple under ``cfg`` (labels: java, php)."""
    for path in (cfg.paths.dataset, cfg.paths.labels, cfg.paths.splits):
        path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "post_id": post_ids,
            "title": [f"title {i}" for i in range(len(post_ids))],
            "tags": [["java"], ["php", "java"], ["rust"]][: len(post_ids)],
            "labels": [["java"], ["java", "php"], []][: len(post_ids)],
        }
    ).to_parquet(cfg.paths.dataset)
    cfg.paths.labels.write_text(json.dumps({"labels": ["java", "php"]}), encoding="utf-8")
    cfg.paths.splits.write_text(json.dumps({**splits, **(extra or {})}), encoding="utf-8")


def test_load_split_keeps_integer_ids_as_int64(tmp_project):
    _write_split_project(tmp_project, [11, 12, 13], {"train": [13, 11], "val": [12], "test": []})
    split = load_split(tmp_project, "train")
    assert split.post_ids.dtype == np.int64
    assert split.post_ids.tolist() == [13, 11]
    assert split.titles == ["title 2", "title 0"]


def test_load_split_accepts_string_ids_in_order(tmp_project):
    ids = ["1987528", "r-12", "r-7"]
    _write_split_project(
        tmp_project, ids, {"train": ["r-7", "1987528"], "val": ["r-12"], "test": []}
    )
    split = load_split(tmp_project, "train")
    assert split.post_ids.tolist() == ["r-7", "1987528"]
    assert split.titles == ["title 2", "title 0"]


def test_a_question_without_label_gives_a_null_row(tmp_project):
    ids = ["a", "b", "r-3"]
    _write_split_project(tmp_project, ids, {"train": ["r-3", "b"], "val": ["a"], "test": []})
    split = load_split(tmp_project, "train")
    assert split.Y.tolist() == [[0, 0], [1, 1]]


def test_load_split_ignores_the_extra_keys_of_a_v2_splits_file(tmp_project):
    _write_split_project(
        tmp_project,
        ["a", "b", "c"],
        {"train": ["a"], "val": ["b"], "test": ["c"]},
        extra={"seed": 42, "composition": {"train": {"historical": 1}}, "negative_split": "x"},
    )
    assert load_split(tmp_project, "test").post_ids.tolist() == ["c"]
