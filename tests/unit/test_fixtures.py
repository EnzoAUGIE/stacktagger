"""Tests of the shared fixtures (T13 skeleton): they are the base of every later test.

Hand-computed expectations for tests/fixtures/mini_posts.csv:
- 30 data rows, 12 questions.
- Question 2002570 carries the tag "null" at position 3 (4 rows).
- Tag counts per question: c# 7, .net 4, asp.net-mvc 3, string 3, c++ 2, others 1.
  Top-5 (frequency desc, then name asc): c#, .net, asp.net-mvc, string, c++.
- Question 1987740 is stored out of tag_position order (2, 0, 1).
- Question 1990001 has a title with leading, trailing and double spaces.
- Question 1987531 only has tags outside the top-5 (ruby-on-rails, list, select).
"""

import numpy as np
import pandas as pd


def _load(path):
    return pd.read_csv(path, keep_default_na=False)


def test_mini_csv_has_30_rows_and_12_questions(mini_csv_path):
    df = _load(mini_csv_path)
    assert list(df.columns) == ["post_id", "tag_name", "tag_id", "tag_position", "title"]
    assert len(df) == 30
    assert df["post_id"].nunique() == 12


def test_mini_csv_keeps_null_tag_as_a_string(mini_csv_path):
    df = _load(mini_csv_path)
    assert (df["tag_name"] == "null").sum() == 1
    assert df.loc[df["tag_name"] == "null", "post_id"].item() == 2002570
    assert not df.isna().any().any()
    # Documents why keep_default_na=False is mandatory.
    assert pd.read_csv(mini_csv_path)["tag_name"].isna().sum() == 1


def test_mini_csv_contains_the_special_tags(mini_csv_path):
    tags = set(_load(mini_csv_path)["tag_name"])
    assert {"c#", ".net", "c++", "asp.net-mvc"} <= tags


def test_mini_csv_has_a_quoted_title_with_commas(mini_csv_path):
    titles = set(_load(mini_csv_path)["title"])
    assert "Objective-C, How can i get the value of a UITextField?" in titles


def test_mini_csv_has_a_question_out_of_tag_position_order(mini_csv_path):
    positions = _load(mini_csv_path).query("post_id == 1987740")["tag_position"].tolist()
    assert positions == [2, 0, 1]


def test_mini_csv_has_a_title_with_irregular_spaces(mini_csv_path):
    title = _load(mini_csv_path).query("post_id == 1990001")["title"].iloc[0]
    assert title == "  How to  use C#   and .NET?  "


def test_mini_csv_has_a_question_with_only_rare_tags(mini_csv_path):
    df = _load(mini_csv_path)
    top5 = {"c#", ".net", "asp.net-mvc", "string", "c++"}
    counts = df.groupby("tag_name")["post_id"].nunique().sort_values(ascending=False)
    assert counts["c#"] == 7 and counts[".net"] == 4
    assert counts["asp.net-mvc"] == 3 and counts["string"] == 3 and counts["c++"] == 2
    assert counts.drop(list(top5)).max() == 1
    tags_of_rare = set(df.query("post_id == 1987531")["tag_name"])
    assert tags_of_rare == {"ruby-on-rails", "list", "select"}
    assert not tags_of_rare & top5


def test_tmp_project_points_every_path_under_tmp_path(tmp_project, tmp_path):
    assert tmp_project.root == tmp_path
    for value in tmp_project.paths.model_dump().values():
        if value is not None:  # optional paths of the v2 generation are unset in v1
            assert tmp_path in value.parents
    assert tmp_project.labels.top_k == 5
    assert tmp_project.mlflow.enabled is False
    assert tmp_project.seed == 42


def test_tmp_project_raw_csv_is_the_mini_csv(tmp_project, mini_csv_path):
    assert tmp_project.paths.raw_csv.read_bytes() == mini_csv_path.read_bytes()


def test_tmp_project_leaves_the_real_config_untouched(tmp_project, real_config):
    assert real_config.labels.top_k == 30
    assert real_config.mlflow.enabled is True
    assert tmp_project.paths.raw_csv != real_config.paths.raw_csv


def test_real_config_fixture_is_the_repository_config(real_config):
    assert real_config.seed == 42
    assert real_config.paths.raw_csv.exists()


def test_synthetic_multilabel_shapes_and_minimum_positives(synthetic_multilabel):
    titles, Y = synthetic_multilabel()
    assert len(titles) == 300
    assert Y.shape == (300, 6)
    assert set(np.unique(Y)) <= {0, 1}
    assert (Y.sum(axis=0) >= 20).all()


def test_synthetic_multilabel_is_deterministic_and_seed_sensitive(synthetic_multilabel):
    _, a = synthetic_multilabel(seed=3)
    _, b = synthetic_multilabel(seed=3)
    _, c = synthetic_multilabel(seed=4)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_synthetic_multilabel_honours_custom_sizes(synthetic_multilabel):
    titles, Y = synthetic_multilabel(n=120, n_labels=3, seed=1)
    assert len(titles) == 120 and Y.shape == (120, 3)
    assert (Y.sum(axis=0) >= 20).all()


def test_slow_marker_is_registered_and_deselected_by_default(pytestconfig):
    assert any(m.startswith("slow:") for m in pytestconfig.getini("markers"))
    assert "-m 'not slow'" in pytestconfig.getini("addopts") or "not slow" in str(
        pytestconfig.getini("addopts")
    )
