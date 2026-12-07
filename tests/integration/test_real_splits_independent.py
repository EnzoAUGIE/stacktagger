"""Independent re-check of the real split: raw ``csv``/``json`` only, no ``stacktagger`` readers.

Expected values come from the CSV itself (counted here with the stdlib) and from the
ADR 0001 / 0002 rules, not from the code under test.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict

import pytest

from tests.conftest import REPO_ROOT

NAMES = ("train", "val", "test")


def _build(tmp_path_factory, seed: int | None = None):
    from stacktagger.config import load_config
    from stacktagger.data.make_dataset import build_dataset
    from tests.conftest import REAL_CONFIG_PATH

    out = tmp_path_factory.mktemp("proc")
    cfg = load_config(REAL_CONFIG_PATH)
    paths = cfg.paths.model_copy(
        update={
            "dataset": out / "dataset.parquet",
            "labels": out / "labels.json",
            "splits": out / "splits.json",
        }
    )
    update = {"paths": paths}
    if seed is not None:
        update["seed"] = seed
    cfg = cfg.model_copy(update=update)
    build_dataset(cfg)
    return cfg


@pytest.fixture(scope="module")
def tags_by_question():
    path = REPO_ROOT / "data" / "raw" / "stackoverflow_posts.csv"
    tags: dict[str, set[str]] = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tags[row["post_id"]].add(row["tag_name"])
    return tags


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return _build(tmp_path_factory)


@pytest.fixture(scope="module")
def splits(built):
    return json.loads(built.paths.splits.read_text(encoding="utf-8"))


def test_expected_label_space_from_raw_csv(built, tags_by_question):
    counts = Counter(t for s in tags_by_question.values() for t in s)
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:30]
    payload = json.loads(built.paths.labels.read_text(encoding="utf-8"))
    assert payload["labels"] == [t for t, _ in top]
    assert payload["counts"] == dict(top)


def test_null_tag_is_not_in_label_space_but_question_is_kept(built, tags_by_question):
    # "null" only occurs on 4 questions: far below the Top-30 threshold (55).
    payload = json.loads(built.paths.labels.read_text(encoding="utf-8"))
    assert "null" not in payload["labels"]
    assert sum("null" in s for s in tags_by_question.values()) == 4
    assert len(tags_by_question) == 4609


def test_splits_json_reread_has_expected_schema(splits):
    assert splits["seed"] == 42
    assert splits["ratios"] == {"train": 0.7, "val": 0.15, "test": 0.15}
    assert set(splits) == {"seed", "ratios", *NAMES}
    for name in NAMES:
        ids = splits[name]
        assert all(isinstance(i, int) for i in ids)
        assert ids == sorted(ids)
        assert len(ids) == len(set(ids))


def test_split_union_equals_labelled_questions_computed_from_csv(built, splits, tags_by_question):
    counts = Counter(t for s in tags_by_question.values() for t in s)
    space = {t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:30]}
    labelled = {int(p) for p, s in tags_by_question.items() if s & space}
    assert len(labelled) == 3573
    union = [i for n in NAMES for i in splits[n]]
    assert len(union) == len(set(union)) == 3573
    assert set(union) == labelled


def test_every_label_present_in_every_split_counted_from_csv(built, splits, tags_by_question):
    labels = json.loads(built.paths.labels.read_text(encoding="utf-8"))["labels"]
    for name in NAMES:
        seen = {t for p in splits[name] for t in tags_by_question[str(p)]}
        assert set(labels) <= seen, f"{name} lacks {sorted(set(labels) - seen)}"


def test_per_label_split_proportions_are_close_to_70_15_15(built, splits, tags_by_question):
    labels = json.loads(built.paths.labels.read_text(encoding="utf-8"))["labels"]
    totals = {n: Counter(t for p in splits[n] for t in tags_by_question[str(p)]) for n in NAMES}
    for label in labels:
        n = sum(totals[s][label] for s in NAMES)
        # Iterative stratification keeps each tag within a few examples of its quota.
        assert abs(totals["train"][label] - 0.70 * n) <= 4, label
        assert abs(totals["val"][label] - 0.15 * n) <= 4, label
        assert abs(totals["test"][label] - 0.15 * n) <= 4, label


def test_label_space_does_not_depend_on_seed_or_split(tmp_path_factory, built):
    # ADR 0001: Top-30 is fixed on all 4 609 questions BEFORE the split, so the test set
    # never influences the label space. Changing the seed changes the split only.
    other = _build(tmp_path_factory, seed=7)
    a = json.loads(built.paths.labels.read_text(encoding="utf-8"))
    b = json.loads(other.paths.labels.read_text(encoding="utf-8"))
    assert a == b
    sa = json.loads(built.paths.splits.read_text(encoding="utf-8"))
    sb = json.loads(other.paths.splits.read_text(encoding="utf-8"))
    assert sb["seed"] == 7
    assert any(sa[n] != sb[n] for n in NAMES)
    assert sorted(sum((sa[n] for n in NAMES), [])) == sorted(sum((sb[n] for n in NAMES), []))


def test_rebuild_with_same_seed_is_byte_identical(tmp_path_factory, built):
    again = _build(tmp_path_factory)
    assert again.paths.splits.read_bytes() == built.paths.splits.read_bytes()
    assert again.paths.labels.read_bytes() == built.paths.labels.read_bytes()
