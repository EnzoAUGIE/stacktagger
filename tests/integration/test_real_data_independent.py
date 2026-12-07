"""Independent cross-check of the real CSV with the stdlib ``csv`` module (no src/ code).

Documents the 681 (EDA) vs 682 distinct tags discrepancy: 682 with the ``null`` tag, 681 without.
"""

import csv
from collections import defaultdict

import pytest

from stacktagger.data.load import load_raw
from tests.conftest import REPO_ROOT

RAW = REPO_ROOT / "data" / "raw" / "stackoverflow_posts.csv"


@pytest.fixture(scope="module")
def rows():
    with RAW.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_stdlib_counts_match_expected(rows):
    assert len(rows) == 9999
    assert len({r["post_id"] for r in rows}) == 4609
    tags = {r["tag_name"] for r in rows}
    assert len(tags) == 682
    assert len(tags - {"null"}) == 681  # the EDA figure: counted without the null tag


def test_load_raw_agrees_with_stdlib_on_null_rows(rows):
    expected = sorted(int(r["post_id"]) for r in rows if r["tag_name"] == "null")
    df = load_raw(RAW)
    assert sorted(df.loc[df["tag_name"] == "null", "post_id"]) == expected
    assert len(expected) == 4


def test_top_30_labelled_count_with_stdlib(rows):
    per_post = defaultdict(set)
    for r in rows:
        per_post[r["post_id"]].add(r["tag_name"])
    counts = defaultdict(int)
    for tags in per_post.values():
        for t in tags:
            counts[t] += 1
    top = {t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:30]}
    assert sum(1 for tags in per_post.values() if tags & top) == 3573
