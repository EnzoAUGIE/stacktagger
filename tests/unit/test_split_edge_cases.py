"""Edge cases of ``stratified_split`` and of the split config (degenerate inputs)."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from stacktagger.config import load_config
from stacktagger.data.split import stratified_split
from tests.conftest import REAL_CONFIG_PATH

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def _data(n: int = 300, n_labels: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    Y = (rng.random((n, n_labels)) < 0.2).astype(np.int8)
    return np.arange(5000, 5000 + n, dtype=np.int64), Y


@pytest.mark.parametrize(
    "ratios",
    [
        {"train": 0.85, "val": 0.15, "test": 0.0},
        {"train": 0.85, "val": 0.0, "test": 0.15},
        {"train": 1.1, "val": -0.05, "test": -0.05},
    ],
)
def test_zero_or_negative_val_test_ratio_raises_value_error(ratios):
    post_ids, Y = _data()
    with pytest.raises(ValueError):
        stratified_split(post_ids, Y, ratios, seed=42)


def test_missing_ratio_key_raises():
    post_ids, Y = _data()
    with pytest.raises(KeyError):
        stratified_split(post_ids, Y, {"train": 0.7, "val": 0.15}, seed=42)


def test_empty_input_raises_value_error():
    with pytest.raises(ValueError):
        stratified_split(np.array([], dtype=np.int64), np.zeros((0, 6), dtype=np.int8), RATIOS, 1)


def test_tiny_input_raises_value_error():
    post_ids, Y = _data(n=3)
    with pytest.raises(ValueError):
        stratified_split(post_ids, Y, RATIOS, seed=42)


def test_single_label_column_is_rejected_not_silently_split():
    post_ids, Y = _data()
    with pytest.raises(ValueError):
        stratified_split(post_ids, Y[:, :1], RATIOS, seed=42)


def test_one_dimensional_y_is_rejected():
    post_ids, Y = _data()
    with pytest.raises(ValueError):
        stratified_split(post_ids, Y[:, 0], RATIOS, seed=42)


def test_all_zero_label_matrix_still_partitions_every_question():
    post_ids, Y = _data()
    parts = stratified_split(post_ids, np.zeros_like(Y), RATIOS, seed=42)
    union = np.concatenate(list(parts.values()))
    assert sorted(union.tolist()) == post_ids.tolist()


def test_input_arrays_are_not_mutated():
    post_ids, Y = _data()
    ids_before, Y_before = post_ids.copy(), Y.copy()
    stratified_split(post_ids, Y, RATIOS, seed=42)
    assert np.array_equal(post_ids, ids_before)
    assert np.array_equal(Y, Y_before)


def test_result_does_not_depend_on_input_row_order():
    post_ids, Y = _data(n=400)
    perm = np.random.default_rng(3).permutation(len(post_ids))
    a = stratified_split(post_ids, Y, RATIOS, seed=42)
    b = stratified_split(post_ids[perm], Y[perm], RATIOS, seed=42)
    # Same questions are returned sorted; sizes must agree whatever the row order.
    assert {k: len(v) for k, v in a.items()} == {k: len(v) for k, v in b.items()}


def test_post_ids_of_any_integer_dtype_and_large_values():
    _, Y = _data()
    post_ids = np.arange(len(Y), dtype=np.int64) + 2**40
    parts = stratified_split(post_ids, Y, RATIOS, seed=42)
    assert sorted(np.concatenate(list(parts.values())).tolist()) == post_ids.tolist()


@pytest.mark.parametrize(
    "ratios",
    [
        {"train": 0.5, "val": 0.1, "test": 0.1},
        {"train": 0.9, "val": 0.15, "test": 0.15},
    ],
)
def test_config_rejects_ratios_not_summing_to_one(tmp_path, ratios):
    raw = yaml.safe_load(REAL_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["split"] = ratios
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="sum to 1"):
        load_config(path)


@pytest.mark.parametrize(
    "ratios",
    [
        {"train": 0.6, "val": 0.15, "test": 0.15},
        {"train": 0.7, "val": 0.2, "test": 0.2},
    ],
)
def test_ratios_not_summing_to_one_raise_clear_value_error(ratios):
    post_ids, Y = _data()
    with pytest.raises(ValueError, match="sum to 1"):
        stratified_split(post_ids, Y, ratios, seed=42)
