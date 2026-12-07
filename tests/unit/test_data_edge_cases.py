"""Edge cases of T01 (load_raw, clean_title, to_wide, select_top_labels, add_labels, binarize).

Every expected value is a hand-written literal.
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

HEADER = "post_id,tag_name,tag_id,tag_position,title\n"


def _long(rows):
    return pd.DataFrame(rows, columns=["post_id", "tag_name", "tag_id", "tag_position", "title"])


# --- load_raw ---------------------------------------------------------------------------


def test_load_raw_csv_without_any_null_tag(tmp_path):
    path = tmp_path / "no_null.csv"
    path.write_text(HEADER + "1,c#,10,0,Hello\n1,.net,11,1,Hello\n2,php,12,0,Other\n", "utf-8")
    df = load_raw(path)
    assert len(df) == 3
    assert (df["tag_name"] == "null").sum() == 0
    assert not df.isna().any().any()


def test_load_raw_keeps_unicode_title_and_quoted_comma(tmp_path):
    path = tmp_path / "unicode.csv"
    path.write_text(HEADER + '1,c#,10,0,"Café, ünïcode 日本語 😀 en C#"\n', "utf-8")
    df = load_raw(path)
    assert df["title"].item() == "Café, ünïcode 日本語 😀 en C#"


def test_load_raw_header_only_gives_empty_frame(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text(HEADER, "utf-8")
    df = load_raw(path)
    assert len(df) == 0
    assert df["post_id"].dtype == "int64"


def test_load_raw_lists_all_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("post_id,tag_id\n1,2\n", "utf-8")
    with pytest.raises(ValueError) as exc:
        load_raw(path)
    for col in ("tag_name", "tag_position", "title"):
        assert col in str(exc.value)


def test_load_raw_ignores_extra_columns(tmp_path):
    path = tmp_path / "extra.csv"
    path.write_text(HEADER.strip() + ",extra\n1,c#,10,0,Hello,x\n", "utf-8")
    assert len(load_raw(path)) == 1


def test_load_raw_title_literal_null_stays_a_string(tmp_path):
    path = tmp_path / "nulltitle.csv"
    path.write_text(HEADER + "1,null,10,0,null\n", "utf-8")
    df = load_raw(path)
    assert df["title"].item() == "null"
    assert df["tag_name"].item() == "null"


def test_load_raw_non_integer_post_id_raises(tmp_path):
    path = tmp_path / "badint.csv"
    path.write_text(HEADER + "abc,c#,10,0,Hello\n", "utf-8")
    with pytest.raises(ValueError):
        load_raw(path)


def test_load_raw_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "absent.csv")


# --- clean_title ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Café ünïcode 日本語 😀", "Café ünïcode 日本語 😀"),
        ("  Café   日本語  ", "Café 日本語"),
        ("tab\tand\nnewline\r\nmix", "tab and newline mix"),
        ("non breaking space", "non breaking space"),
        ("", ""),
        ("   ", ""),
        ("C# C++ .NET asp.net-mvc", "C# C++ .NET asp.net-mvc"),
        ("MiXeD CaSe", "MiXeD CaSe"),
    ],
)
def test_clean_title_edge_cases(raw, expected):
    assert clean_title(raw) == expected


def test_clean_title_already_clean_is_returned_unchanged():
    title = "How do I convert a string to int in C#?"
    assert clean_title(title) == title
    assert clean_title(clean_title("  a   b ")) == "a b"


def test_clean_title_very_long_title():
    assert clean_title(("word " * 10000).strip() + "   ") == ("word " * 10000).strip()


# --- to_wide ----------------------------------------------------------------------------


def test_to_wide_keeps_unicode_title_and_collapses_it():
    wide = to_wide(_long([(1, "c#", 1, 0, "  Écrire  du C#  日本 ")]))
    assert wide["title"].item() == "Écrire du C# 日本"


def test_to_wide_empty_input_gives_empty_wide_frame():
    wide = to_wide(_long([]))
    assert len(wide) == 0
    assert list(wide.columns) == ["post_id", "title", "tags"]


def test_to_wide_titles_differing_only_by_whitespace_are_rejected():
    # Raw titles are compared before cleaning: they are different strings, so this is an error.
    df = _long([(1, "a", 1, 0, "same title"), (1, "b", 2, 1, "same  title")])
    with pytest.raises(ValueError):
        to_wide(df)


def test_to_wide_single_tag_question():
    wide = to_wide(_long([(5, "null", 9, 0, "t")]))
    assert wide["tags"].item() == ["null"]


def test_to_wide_does_not_mutate_its_input():
    df = _long([(2, "b", 2, 1, "t"), (2, "a", 1, 0, "t")])
    before = df.copy(deep=True)
    to_wide(df)
    pd.testing.assert_frame_equal(df, before)


# --- select_top_labels / add_labels / binarize ------------------------------------------


def _wide(tag_lists):
    return pd.DataFrame(
        {"post_id": range(len(tag_lists)), "title": "t", "tags": tag_lists},
    )


def test_select_top_labels_top_k_larger_than_vocabulary():
    labels, counts = select_top_labels(_wide([["b", "a"], ["a"]]), 10)
    assert labels == ["a", "b"]
    assert counts == {"a": 2, "b": 1}


def test_select_top_labels_top_k_zero_and_empty_frame():
    assert select_top_labels(_wide([["a"]]), 0) == ([], {})
    assert select_top_labels(_wide([]), 5) == ([], {})


def test_select_top_labels_counts_a_repeated_tag_once_per_question():
    labels, counts = select_top_labels(_wide([["a", "a"], ["b"], ["b"]]), 2)
    assert counts == {"b": 2, "a": 1}
    assert labels == ["b", "a"]


def test_select_top_labels_can_pick_the_null_tag():
    labels, counts = select_top_labels(_wide([["null"], ["null"], ["c#"]]), 1)
    assert labels == ["null"]
    assert counts == {"null": 2}


def test_add_labels_with_empty_label_space_keeps_all_questions():
    out = add_labels(_wide([["a"], ["b"]]), [])
    assert out["labels"].tolist() == [[], []]


def test_add_labels_does_not_mutate_input_and_ignores_unknown_labels():
    wide = _wide([["a", "b"]])
    out = add_labels(wide, ["b", "zzz", "a"])
    assert out["labels"].item() == ["b", "a"]
    assert "labels" not in wide.columns


def test_binarize_empty_inputs():
    assert binarize([], ["a", "b"]).shape == (0, 2)
    assert binarize([[]], []).shape == (1, 0)


def test_binarize_unknown_label_raises():
    with pytest.raises(KeyError):
        binarize([["zzz"]], ["a"])


def test_binarize_duplicate_label_in_row_stays_binary():
    Y = binarize([["a", "a"]], ["a", "b"])
    assert Y.tolist() == [[1, 0]]
    assert Y.dtype == np.int8
