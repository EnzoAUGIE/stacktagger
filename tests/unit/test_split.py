"""Split tests: Question-level, disjoint, deterministic, every Label in every Split."""

from __future__ import annotations

import math

import numpy as np
import pytest

from stacktagger.data.split import random_split, stratified_split

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


@pytest.fixture
def data(synthetic_multilabel):
    _, Y = synthetic_multilabel(n=300, n_labels=6, seed=0)
    post_ids = np.arange(1000, 1000 + len(Y), dtype=np.int64)
    return post_ids, Y


def test_parts_are_disjoint_and_cover_all_questions(data):
    post_ids, Y = data
    parts = stratified_split(post_ids, Y, RATIOS, seed=42)
    assert set(parts) == {"train", "val", "test"}
    assert not set(parts["train"]) & set(parts["val"])
    assert not set(parts["train"]) & set(parts["test"])
    assert not set(parts["val"]) & set(parts["test"])
    union = np.concatenate([parts["train"], parts["val"], parts["test"]])
    assert sorted(union.tolist()) == post_ids.tolist()


def test_sizes_follow_ratios_within_two_percent(data):
    post_ids, Y = data
    parts = stratified_split(post_ids, Y, RATIOS, seed=42)
    for name, ratio in RATIOS.items():
        assert abs(len(parts[name]) / len(post_ids) - ratio) <= 0.02


def test_ids_are_sorted(data):
    post_ids, Y = data
    shuffled = np.random.default_rng(1).permutation(len(post_ids))
    parts = stratified_split(post_ids[shuffled], Y[shuffled], RATIOS, seed=42)
    for ids in parts.values():
        assert ids.tolist() == sorted(ids.tolist())


def test_every_label_present_in_every_part(data):
    post_ids, Y = data
    parts = stratified_split(post_ids, Y, RATIOS, seed=42)
    row_of = {int(p): i for i, p in enumerate(post_ids)}
    for ids in parts.values():
        rows = [row_of[int(p)] for p in ids]
        assert (Y[rows].sum(axis=0) > 0).all()


def test_deterministic_for_fixed_seed_and_different_across_seeds(data):
    post_ids, Y = data
    a = stratified_split(post_ids, Y, RATIOS, seed=42)
    b = stratified_split(post_ids, Y, RATIOS, seed=42)
    c = stratified_split(post_ids, Y, RATIOS, seed=7)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert any(not np.array_equal(a[k], c[k]) for k in a)


def test_length_mismatch_raises(data):
    post_ids, Y = data
    with pytest.raises(ValueError, match="length"):
        stratified_split(post_ids[:-1], Y, RATIOS, seed=42)


def test_duplicate_post_ids_raise(data):
    post_ids, Y = data
    dup = post_ids.copy()
    dup[1] = dup[0]
    with pytest.raises(ValueError, match="duplicate"):
        stratified_split(dup, Y, RATIOS, seed=42)


# --- random_split (Negatives of the v2 split, no stratification) ---------------------------


@pytest.fixture
def ids():
    return np.array([f"r-{i}" for i in range(1, 201)])


def test_random_split_parts_are_disjoint_and_cover_all_ids(ids):
    parts = random_split(ids, RATIOS, seed=42)
    assert set(parts) == {"train", "val", "test"}
    union = np.concatenate(list(parts.values()))
    assert len(set(union.tolist())) == len(union)
    assert sorted(union.tolist()) == sorted(ids.tolist())


def test_random_split_sizes_follow_the_two_step_shuffle_split_convention(ids):
    n = len(ids)
    n_rest = math.ceil((RATIOS["val"] + RATIOS["test"]) * n)
    n_test = math.ceil(RATIOS["test"] / (RATIOS["val"] + RATIOS["test"]) * n_rest)
    parts = random_split(ids, RATIOS, seed=42)
    assert len(parts["train"]) == n - n_rest
    assert len(parts["test"]) == n_test
    assert len(parts["val"]) == n_rest - n_test


def test_random_split_is_deterministic_for_a_fixed_seed(ids):
    a, b, c = (random_split(ids, RATIOS, seed=s) for s in (42, 42, 7))
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert any(not np.array_equal(a[k], c[k]) for k in a)


def test_random_split_parts_are_sorted_and_independent_of_the_input_order(ids):
    shuffled = ids[np.random.default_rng(3).permutation(len(ids))]
    parts = random_split(ids, RATIOS, seed=42)
    for part in parts.values():
        assert part.tolist() == sorted(part.tolist())
    # the draw depends on the position of each id: a permuted input is a different draw
    assert any(
        not np.array_equal(parts[k], random_split(shuffled, RATIOS, seed=42)[k]) for k in parts
    )


def test_random_split_ratios_not_summing_to_one_raise(ids):
    with pytest.raises(ValueError, match="sum to 1"):
        random_split(ids, {"train": 0.8, "val": 0.15, "test": 0.15}, seed=42)


def test_random_split_duplicate_ids_raise(ids):
    dup = ids.copy()
    dup[1] = dup[0]
    with pytest.raises(ValueError, match="duplicate"):
        random_split(dup, RATIOS, seed=42)


def test_random_split_with_too_few_ids_raises_instead_of_an_empty_part():
    with pytest.raises(ValueError):
        random_split(np.array(["r-1", "r-2"]), RATIOS, seed=42)


def test_random_split_leaves_stratified_split_untouched(data):
    post_ids, Y = data
    before = stratified_split(post_ids, Y, RATIOS, seed=42)
    random_split(post_ids, RATIOS, seed=42)
    after = stratified_split(post_ids, Y, RATIOS, seed=42)
    assert all(np.array_equal(before[k], after[k]) for k in before)
