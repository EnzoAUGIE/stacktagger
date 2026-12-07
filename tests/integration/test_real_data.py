"""Figures checked on the real CSV; every expected value comes from docs/EDA_FINDINGS.md."""

from collections import Counter

import pytest

from stacktagger.config import load_config
from stacktagger.data.load import load_raw
from stacktagger.data.preprocess import add_labels, select_top_labels, to_wide
from tests.conftest import REAL_CONFIG_PATH

TOP_30 = {
    "c#": 505,
    "php": 469,
    "java": 361,
    "javascript": 268,
    "iphone": 248,
    "python": 233,
    ".net": 232,
    "asp.net": 229,
    "jquery": 221,
    "c++": 190,
    "html": 163,
    "mysql": 155,
    "sql": 135,
    "objective-c": 119,
    "asp.net-mvc": 110,
    "c": 106,
    "ruby-on-rails": 105,
    "css": 100,
    "android": 98,
    "sql-server": 90,
    "wpf": 86,
    "django": 71,
    "ruby": 68,
    "ajax": 62,
    "vb.net": 61,
    "xml": 61,
    "regex": 59,
    "database": 56,
    "apache-flex": 55,
    "actionscript-3": 55,
}


@pytest.fixture(scope="module")
def raw(real_config_module):
    return load_raw(real_config_module.paths.raw_csv)


@pytest.fixture(scope="module")
def real_config_module():
    return load_config(REAL_CONFIG_PATH)


@pytest.fixture(scope="module")
def wide(raw):
    return to_wide(raw)


@pytest.fixture(scope="module")
def labelled(wide, real_config_module):
    labels, counts = select_top_labels(wide, real_config_module.labels.top_k)
    return labels, counts, add_labels(wide, labels)


def test_raw_shape(raw):
    assert len(raw) == 9999
    assert raw["post_id"].nunique() == 4609
    # EDA_FINDINGS says 681, but it counted with pandas' default NaN handling, which drops the
    # "null" tag. tag_id has 682 distinct values, so 682 is right once "null" is kept.
    assert raw["tag_name"].nunique() == 682
    assert raw["tag_id"].nunique() == 682


def test_null_tag_is_kept(raw, wide):
    assert (raw["tag_name"] == "null").sum() == 4
    with_null = wide[wide["tags"].map(lambda tags: "null" in tags)]
    assert len(with_null) == 4
    assert 2002570 in with_null["post_id"].tolist()


def test_tags_per_question_distribution(wide):
    dist = Counter(len(tags) for tags in wide["tags"])
    assert dict(dist) == {1: 1323, 2: 1727, 3: 1104, 4: 365, 5: 90}


def test_top_30_set_and_counts(labelled):
    labels, counts, _ = labelled
    assert len(labels) == 30
    assert labels[0] == "c#"
    assert set(labels) == set(TOP_30)
    assert counts == TOP_30


def test_questions_etiquetees_et_hors_espace(labelled):
    _, _, data = labelled
    has_label = data["labels"].map(len) > 0
    assert has_label.sum() == 3573
    assert (~has_label).sum() == 1036


def test_label_totals_and_distribution(labelled):
    _, counts, data = labelled
    sizes = data["labels"].map(len)
    assert sizes.sum() == 4771 == sum(counts.values())
    assert dict(Counter(sizes[sizes > 0])) == {1: 2540, 2: 890, 3: 123, 4: 18, 5: 2}
