"""Tests of the pure long -> wide preprocessing, on tests/fixtures/mini_posts.csv.

Hand-computed expectations for the mini CSV (30 rows, 12 questions):
- Wide questions sorted by post_id: 1987528, 1987531, 1987538, 1987541, 1987589, 1987602,
  1987733, 1987740, 1988119, 1990001, 1992654, 2002570.
- 1987740 is stored in the order positions 2, 0, 1 and must come out as
  [c#, sql-server, asp.net-mvc].
- 2002570 tags: [.net, string, powershell, null] (the "null" tag is kept).
- 1990001 title "  How to  use C#   and .NET?  " becomes "How to use C# and .NET?".
- Question counts: c# 7, .net 4, asp.net-mvc 3, string 3, c++ 2, everything else 1.
  Top-5 = [c#, .net, asp.net-mvc, string, c++]; asp.net-mvc beats string on the tie (name asc).
- Question 1987531 (ruby-on-rails, list, select) is out of the label space: 11 labelled
  questions out of 12.
"""

import numpy as np
import pandas as pd
import pytest

from stacktagger.data.load import load_raw
from stacktagger.data.preprocess import (
    add_labels,
    binarize,
    clean_title,
    select_top_labels,
    to_wide,
)

TOP5 = ["c#", ".net", "asp.net-mvc", "string", "c++"]


@pytest.fixture
def wide(mini_csv_path):
    return to_wide(load_raw(mini_csv_path))


def _tags(wide, post_id):
    return wide.loc[wide["post_id"] == post_id, "tags"].item()


def test_clean_title_collapses_spaces_and_keeps_special_characters():
    assert clean_title("  How to  use C#   and .NET? ") == "How to use C# and .NET?"
    assert clean_title("C++ and asp.net-mvc") == "C++ and asp.net-mvc"


def test_clean_title_is_idempotent_on_a_clean_title():
    assert clean_title("Pure virtual method called") == "Pure virtual method called"


def test_to_wide_has_one_sorted_row_per_question(wide):
    assert list(wide.columns) == ["post_id", "title", "tags"]
    assert wide["post_id"].tolist() == [
        1987528,
        1987531,
        1987538,
        1987541,
        1987589,
        1987602,
        1987733,
        1987740,
        1988119,
        1990001,
        1992654,
        2002570,
    ]


def test_to_wide_orders_tags_by_tag_position(wide):
    assert _tags(wide, 1987740) == ["c#", "sql-server", "asp.net-mvc"]
    assert _tags(wide, 1987602) == ["c++", "c#"]


def test_to_wide_keeps_null_tag_and_special_characters(wide):
    assert _tags(wide, 2002570) == [".net", "string", "powershell", "null"]
    assert _tags(wide, 1987541) == ["c#", "c++"]


def test_to_wide_cleans_titles(wide):
    title = wide.loc[wide["post_id"] == 1990001, "title"].item()
    assert title == "How to use C# and .NET?"


def test_to_wide_rejects_a_post_with_two_different_titles():
    df = pd.DataFrame(
        {
            "post_id": [1, 1],
            "tag_name": ["a", "b"],
            "tag_id": [1, 2],
            "tag_position": [0, 1],
            "title": ["first title", "second title"],
        }
    )
    with pytest.raises(ValueError, match="1"):
        to_wide(df)


def test_select_top_labels_orders_by_frequency_then_name(wide):
    labels, counts = select_top_labels(wide, 5)
    assert labels == TOP5
    assert counts == {"c#": 7, ".net": 4, "asp.net-mvc": 3, "string": 3, "c++": 2}


def test_select_top_labels_breaks_ties_by_name(wide):
    labels, _ = select_top_labels(wide, 3)
    assert labels == ["c#", ".net", "asp.net-mvc"]


def test_add_labels_follows_label_order_and_keeps_every_question(wide):
    labelled = add_labels(wide, TOP5)
    assert len(labelled) == 12
    by_id = labelled.set_index("post_id")["labels"]
    assert by_id[1987602] == ["c#", "c++"]
    assert by_id[1987740] == ["c#", "asp.net-mvc"]
    assert by_id[2002570] == [".net", "string"]
    assert by_id[1987531] == []
    assert sum(len(v) > 0 for v in by_id) == 11


def test_binarize_matches_hand_computed_matrix():
    Y = binarize([["c#", "c++"], [], ["string"]], TOP5)
    assert Y.dtype == np.int8
    assert Y.tolist() == [[1, 0, 0, 0, 1], [0, 0, 0, 0, 0], [0, 0, 0, 1, 0]]


def test_binarize_empty_label_list_gives_a_row_of_zeros():
    assert binarize([[]], TOP5).tolist() == [[0, 0, 0, 0, 0]]
