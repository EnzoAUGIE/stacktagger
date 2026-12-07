"""Tests of ``build_dataset`` and the load_* readers on tests/fixtures/mini_posts.csv.

Hand-computed expectations for the mini CSV with ``labels.top_k = 5``:
- 30 rows, 12 questions, 16 distinct tags, 1 ``null`` row (question 2002570);
- label space (count desc, name asc): c# 7, .net 4, asp.net-mvc 3, string 3, c++ 2
  (the 3-3 tie is broken by name);
- question 1987531 (ruby-on-rails, list, select) is out of the label space:
  11 labelled questions, 1 out of space.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from stacktagger.data.load import load_dataset, load_labels, load_split
from stacktagger.data.make_dataset import build_dataset

EXPECTED_LABELS = ["c#", ".net", "asp.net-mvc", "string", "c++"]


def test_build_dataset_writes_the_three_artifacts(tmp_project):
    build_dataset(tmp_project)
    assert tmp_project.paths.dataset.exists()
    assert tmp_project.paths.labels.exists()
    assert tmp_project.paths.splits.exists()


def test_summary_matches_hand_computed_counts(tmp_project):
    summary = build_dataset(tmp_project)
    assert summary.n_rows == 30
    assert summary.n_questions == 12
    assert summary.n_tags == 16
    assert summary.n_null_rows == 1
    assert summary.n_labelled == 11
    assert summary.n_out_of_space == 1
    assert sum(summary.split_sizes.values()) == 11
    assert set(summary.split_sizes) == {"train", "val", "test"}


def test_dataset_parquet_keeps_every_question_including_out_of_space(tmp_project):
    build_dataset(tmp_project)
    df = pd.read_parquet(tmp_project.paths.dataset)
    assert len(df) == 12
    assert list(df.columns) == ["post_id", "title", "tags", "labels"]
    out = df[df["post_id"] == 1987531].iloc[0]
    assert list(out["labels"]) == []
    assert "null" in list(df[df["post_id"] == 2002570].iloc[0]["tags"])


def test_labels_json_content(tmp_project):
    build_dataset(tmp_project)
    payload = json.loads(tmp_project.paths.labels.read_text(encoding="utf-8"))
    assert payload["top_k"] == 5
    assert payload["labels"] == EXPECTED_LABELS
    assert payload["counts"] == {"c#": 7, ".net": 4, "asp.net-mvc": 3, "string": 3, "c++": 2}
    assert load_labels(tmp_project) == EXPECTED_LABELS


def test_splits_json_contains_only_labelled_questions(tmp_project):
    build_dataset(tmp_project)
    payload = json.loads(tmp_project.paths.splits.read_text(encoding="utf-8"))
    assert payload["seed"] == 42
    assert payload["ratios"] == {"train": 0.7, "val": 0.15, "test": 0.15}
    ids = payload["train"] + payload["val"] + payload["test"]
    assert len(ids) == len(set(ids)) == 11
    assert 1987531 not in ids  # Question hors espace absente du split


def test_second_run_gives_byte_identical_splits(tmp_project):
    build_dataset(tmp_project)
    first = tmp_project.paths.splits.read_bytes()
    build_dataset(tmp_project)
    assert tmp_project.paths.splits.read_bytes() == first


def test_load_dataset_returns_the_parquet_table(tmp_project):
    build_dataset(tmp_project)
    assert len(load_dataset(tmp_project)) == 12


def test_load_split_shapes_and_title_order_follow_post_ids(tmp_project):
    build_dataset(tmp_project)
    dataset = load_dataset(tmp_project).set_index("post_id")
    for name in ("train", "val", "test"):
        data = load_split(tmp_project, name)
        assert data.Y.shape == (len(data.post_ids), 5)
        assert data.Y.dtype == np.int8
        assert data.labels == EXPECTED_LABELS
        assert data.titles == [dataset.loc[p, "title"] for p in data.post_ids]
        for row, post_id in zip(data.Y, data.post_ids, strict=True):
            expected = [label in dataset.loc[post_id, "labels"] for label in EXPECTED_LABELS]
            assert row.astype(bool).tolist() == expected


def test_load_split_sizes_match_summary(tmp_project):
    summary = build_dataset(tmp_project)
    for name, size in summary.split_sizes.items():
        assert load_split(tmp_project, name).Y.shape[0] == size


def test_load_split_unknown_name_raises(tmp_project):
    build_dataset(tmp_project)
    with pytest.raises(ValueError, match="train"):
        load_split(tmp_project, "holdout")


def test_load_split_before_make_data_points_to_make_data(tmp_project):
    with pytest.raises(FileNotFoundError, match="make data"):
        load_split(tmp_project, "train")
