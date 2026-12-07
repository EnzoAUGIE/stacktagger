"""Split checks on the real CSV (outputs redirected to ``tmp_path``)."""

from __future__ import annotations

import json
from itertools import combinations

import pandas as pd
import pytest

from stacktagger.data.load import load_split
from stacktagger.data.make_dataset import build_dataset

NAMES = ("train", "val", "test")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from stacktagger.config import load_config
    from tests.conftest import REAL_CONFIG_PATH

    out = tmp_path_factory.mktemp("processed")
    cfg = load_config(REAL_CONFIG_PATH)
    paths = cfg.paths.model_copy(
        update={
            "dataset": out / "dataset.parquet",
            "labels": out / "labels.json",
            "splits": out / "splits.json",
        }
    )
    cfg = cfg.model_copy(update={"paths": paths})
    summary = build_dataset(cfg)
    return cfg, summary


def test_no_post_id_shared_between_splits(built):
    cfg, _ = built
    ids = {n: set(load_split(cfg, n).post_ids.tolist()) for n in NAMES}
    for a, b in combinations(NAMES, 2):
        assert not ids[a] & ids[b], f"{a} and {b} share post_ids"


def test_union_is_exactly_the_3573_labelled_questions(built):
    cfg, summary = built
    payload = json.loads(cfg.paths.splits.read_text(encoding="utf-8"))
    union = payload["train"] + payload["val"] + payload["test"]
    assert len(union) == len(set(union)) == 3573
    assert summary.n_labelled == 3573
    dataset = pd.read_parquet(cfg.paths.dataset)
    labelled = set(dataset.loc[dataset["labels"].map(len) > 0, "post_id"].tolist())
    assert set(union) == labelled


def test_each_of_the_30_labels_is_present_in_every_split(built):
    cfg, _ = built
    for name in NAMES:
        data = load_split(cfg, name)
        assert data.Y.shape[1] == 30
        assert (data.Y.sum(axis=0) > 0).all(), f"label missing from {name}"


def test_split_sizes_within_one_point_of_70_15_15(built):
    cfg, summary = built
    for name, ratio in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        assert abs(summary.split_sizes[name] / 3573 - ratio) <= 0.01


def test_dataset_and_labels_artifacts(built):
    cfg, _ = built
    assert len(pd.read_parquet(cfg.paths.dataset)) == 4609
    payload = json.loads(cfg.paths.labels.read_text(encoding="utf-8"))
    assert len(payload["labels"]) == 30
    assert payload["counts"]["c#"] == 505
