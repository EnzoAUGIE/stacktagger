"""Tests for the v2 dataset and split (seam: ``build_dataset_v2``, ``main``)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from stacktagger.config import load_config
from stacktagger.data.load import load_dataset, load_split
from stacktagger.data.make_dataset_v2 import build_dataset_v2, main
from stacktagger.data.preprocess import add_labels, binarize
from stacktagger.data.recent import load_recent
from stacktagger.data.split import random_split, stratified_split
from tests.fixtures.v2_project import build_v2_project, recent_csv_text


@pytest.fixture
def v2(tmp_project):
    return build_v2_project(tmp_project)


def _splits(cfg) -> dict:
    return json.loads(cfg.paths.splits.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _recent_categories(cfg):
    labels = json.loads(cfg.paths.labels.read_text(encoding="utf-8"))["labels"]
    recent, _ = load_recent(cfg.paths.recent_csv)
    recent = add_labels(recent, labels)
    labelled = recent[recent["labels"].map(len) > 0]
    negatives = recent[recent["labels"].map(len) == 0]
    return labels, labelled, negatives


def test_parts_are_disjoint_and_cover_the_recent_and_v1_split_questions(v2):
    build_dataset_v2(v2)
    splits, v1 = _splits(v2), json.loads(load_config(v2.base_config).paths.splits.read_text())
    parts = [set(splits[name]) for name in ("train", "val", "test")]
    assert not parts[0] & parts[1] and not parts[0] & parts[2] and not parts[1] & parts[2]
    _, labelled, negatives = _recent_categories(v2)
    recent_ids = set(labelled["post_id"]) | set(negatives["post_id"])
    all_ids = set().union(*parts)
    assert all_ids == recent_ids | {str(i) for k in ("train", "val") for i in v1[k]}


def test_test_is_recent_only_with_labelled_and_negatives(v2):
    build_dataset_v2(v2)
    test_ids = _splits(v2)["test"]
    _, labelled, negatives = _recent_categories(v2)
    assert test_ids and all(i.startswith("r-") for i in test_ids)
    assert set(test_ids) & set(labelled["post_id"])
    assert set(test_ids) & set(negatives["post_id"])
    v1 = json.loads(load_config(v2.base_config).paths.splits.read_text())
    assert not set(test_ids) & {str(i) for i in v1["test"]}


def test_train_and_val_contain_the_v1_train_and_val(v2):
    build_dataset_v2(v2)
    splits = _splits(v2)
    v1 = json.loads(load_config(v2.base_config).paths.splits.read_text())
    for name in ("train", "val"):
        assert {str(i) for i in v1[name]} <= set(splits[name])


def test_each_negative_is_in_exactly_one_part_split_by_random_split(v2):
    build_dataset_v2(v2)
    splits = _splits(v2)
    _, _, negatives = _recent_categories(v2)
    expected = random_split(
        negatives["post_id"].to_numpy(),
        {"train": v2.split.train, "val": v2.split.val, "test": v2.split.test},
        v2.seed,
    )
    for name, ids in expected.items():
        assert set(ids.tolist()) == set(splits[name]) & set(negatives["post_id"])
    counts = [len(set(splits[n]) & set(negatives["post_id"])) for n in ("train", "val", "test")]
    assert sum(counts) == len(negatives)


def test_labelled_questions_keep_the_stratified_split_whatever_the_negatives(tmp_project):
    cfg = build_v2_project(tmp_project, n_negatives=30)
    build_dataset_v2(cfg)
    labels, labelled, _ = _recent_categories(cfg)
    Y = binarize(labelled["labels"].tolist(), labels)
    ratios = {"train": cfg.split.train, "val": cfg.split.val, "test": cfg.split.test}
    expected = stratified_split(labelled["post_id"].to_numpy(), Y, ratios, cfg.seed)
    splits = _splits(cfg)
    for name, ids in expected.items():
        assert set(ids.tolist()) == set(splits[name]) & set(labelled["post_id"])
    # same labelled split with a different number of Negatives in the file
    other = build_v2_project(tmp_project, n_negatives=21)
    build_dataset_v2(other)
    again = _splits(other)
    for name, ids in expected.items():
        assert set(ids.tolist()) == set(again[name]) & set(labelled["post_id"])


def test_historical_out_of_space_questions_stay_out_of_the_split(v2):
    build_dataset_v2(v2)
    in_split = set().union(*(set(_splits(v2)[n]) for n in ("train", "val", "test")))
    dataset = load_dataset(v2)
    historical_out = dataset[
        (dataset["source"] == "historical") & (dataset["labels"].map(len) == 0)
    ]
    assert len(historical_out) > 0
    assert not in_split & set(historical_out["post_id"])


def test_dataset_v2_holds_both_sources_with_str_ids_and_empty_labels_for_negatives(v2):
    build_dataset_v2(v2)
    dataset = load_dataset(v2)
    assert list(dataset.columns) == ["post_id", "title", "tags", "labels", "source"]
    assert dataset["post_id"].map(type).eq(str).all()
    assert set(dataset["source"]) == {"historical", "recent"}
    negatives = dataset[(dataset["source"] == "recent") & (dataset["labels"].map(len) == 0)]
    assert len(negatives) == 30
    assert load_split(v2, "test").Y.sum(axis=1).min() == 0  # a Negative row is all zeros


def test_the_split_is_identical_from_one_run_to_the_next(v2):
    build_dataset_v2(v2)
    first = v2.paths.splits.read_bytes()
    build_dataset_v2(v2)
    assert v2.paths.splits.read_bytes() == first


def test_labels_json_is_a_byte_for_byte_copy_of_v1(v2):
    build_dataset_v2(v2)
    assert v2.paths.labels.read_bytes() == load_config(v2.base_config).paths.labels.read_bytes()


def test_v1_files_are_left_untouched(v2):
    base = load_config(v2.base_config)
    files = [base.paths.dataset, base.paths.labels, base.paths.splits]
    before = [(_sha(p), p.stat().st_mtime_ns) for p in files]
    build_dataset_v2(v2)
    assert [(_sha(p), p.stat().st_mtime_ns) for p in files] == before


def test_no_report_file_is_read(v2, monkeypatch):
    drift_report = v2.paths.drift_report
    drift_report.parent.mkdir(parents=True, exist_ok=True)
    drift_report.write_text("{}", encoding="utf-8")
    read: list[Path] = []
    real_read_text, real_read_bytes = Path.read_text, Path.read_bytes
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **k: (read.append(self), real_read_text(self, *a, **k))[1],
    )
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self, *a, **k: (read.append(self), real_read_bytes(self, *a, **k))[1],
    )
    build_dataset_v2(v2)
    assert read, "the spy saw no read at all"
    assert not [p for p in read if "reports" in p.relative_to(v2.root).parts]


def test_split_report_has_composition_hashes_and_no_per_label_test_counts(v2):
    summary = build_dataset_v2(v2)
    report = json.loads(v2.paths.split_report.read_text(encoding="utf-8"))
    assert report["seed"] == v2.seed
    assert report["ratios"] == {"train": 0.7, "val": 0.15, "test": 0.15}
    splits = _splits(v2)
    for part in ("train", "val", "test"):
        comp = report["composition"][part]
        assert sum(comp.values()) == len(splits[part])
        assert comp == summary.composition[part]
        assert set(report["sha256"][part]) == {"historical", "recent_labelled", "recent_negative"}
    assert report["composition"]["test"]["historical"] == 0
    assert "label_counts" in report["train"] and "label_counts" in report["val"]
    assert set(report["test"]) == {"n_questions", "n_labels_present"}
    assert "label_counts" not in json.dumps(report["test"])
    assert report["totals"]["recent_negative"] == 30
    assert report["totals"]["recent_labelled"] == 40
    assert "random_split" in report["methods"]["recent_negative"]
    assert "stratified" in report["methods"]["recent_labelled"]


def test_split_report_sha256_hashes_the_sorted_ids_of_each_list(v2):
    build_dataset_v2(v2)
    report = json.loads(v2.paths.split_report.read_text(encoding="utf-8"))
    _, _, negatives = _recent_categories(v2)
    test_negatives = sorted(set(_splits(v2)["test"]) & set(negatives["post_id"]))
    expected = hashlib.sha256("\n".join(test_negatives).encode("utf-8")).hexdigest()
    assert report["sha256"]["test"]["recent_negative"] == expected


def test_summary_counts_titles_shared_between_test_and_train_or_val(tmp_project):
    cfg = build_v2_project(tmp_project)
    rows = recent_csv_text(["x"], 0, 0).splitlines()[:1]
    labels = json.loads(load_config(cfg.base_config).paths.labels.read_text())["labels"]
    rows += [f"same title;{labels[i % len(labels)]};;;;" for i in range(40)]
    rows += ["same title;zzz-novel;;;;" for _ in range(30)]
    cfg.paths.recent_csv.write_bytes(b"\xef\xbb\xbf" + "\n".join(rows).encode("utf-8"))
    summary = build_dataset_v2(cfg)
    assert summary.n_duplicate_titles > 0


def test_too_few_negatives_to_fill_every_part_is_an_error(tmp_project):
    cfg = build_v2_project(tmp_project, n_negatives=2)
    with pytest.raises(ValueError):
        build_dataset_v2(cfg)


def test_a_v1_config_is_refused(tmp_project):
    with pytest.raises(ValueError, match="no base"):
        build_dataset_v2(tmp_project)


def test_main_builds_the_v2_artifacts_from_the_config_in_the_environment(v2, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(v2.root / "configs" / "config_v2.yaml"))
    main()
    assert v2.paths.splits.exists() and v2.paths.dataset.exists() and v2.paths.split_report.exists()


def test_dataset_ids_are_all_distinct(v2):
    build_dataset_v2(v2)
    assert load_dataset(v2)["post_id"].is_unique


# --- invariants of the split (the controls that raise RuntimeError) ------------------------------


def _categories():
    return {
        "train": {"historical": ["1"], "recent_labelled": ["r-1"], "recent_negative": ["r-2"]},
        "val": {"historical": ["2"], "recent_labelled": ["r-3"], "recent_negative": ["r-4"]},
        "test": {"historical": [], "recent_labelled": ["r-5"], "recent_negative": ["r-6"]},
    }


def _check(categories, **overrides):
    import pandas as pd

    from stacktagger.data.make_dataset_v2 import _check as check

    recent = pd.DataFrame({"post_id": [f"r-{i}" for i in range(1, 7)]})
    args = {"historical_out_of_space": set(), "v1_test": {"99"}} | overrides
    check(categories, recent, args["historical_out_of_space"], args["v1_test"])


def test_the_valid_composition_passes_the_invariants():
    _check(_categories())


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c["val"]["recent_labelled"].append("r-1"), "disjoint"),
        (lambda c: c["train"]["recent_labelled"].remove("r-1"), "exactly one part"),
        (lambda c: c["test"]["historical"].append("7"), "recent questions only"),
        (
            lambda c: (
                c["test"]["recent_negative"].clear() or c["val"]["recent_negative"].append("r-6")
            ),
            "Negative",
        ),
    ],
)
def test_a_broken_split_raises_a_runtime_error(mutate, message):
    categories = _categories()
    mutate(categories)
    with pytest.raises(RuntimeError, match=message):
        _check(categories)


def test_a_v1_test_question_in_train_or_val_raises():
    with pytest.raises(RuntimeError, match="v1 Test"):
        _check(_categories(), v1_test={"1"})


def test_a_historical_out_of_space_question_in_the_split_raises():
    with pytest.raises(RuntimeError, match="out-of-space"):
        _check(_categories(), historical_out_of_space={"2"})
