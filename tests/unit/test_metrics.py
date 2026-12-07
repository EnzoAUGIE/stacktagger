"""Metrics on hand-computed toy cases (3 labels, 2 questions) and threshold tuning."""

from __future__ import annotations

import numpy as np
import pytest

from stacktagger.metrics import (
    apply_thresholds,
    bootstrap_ci,
    classification_metrics,
    optimize_thresholds,
    precision_at_k,
    precision_at_k_upper_bound,
    ranking_metrics,
    recall_at_k,
    threshold_grid,
)

LABELS = ["t0", "t1", "t2"]
Y_TRUE = np.array([[1, 0, 1], [0, 1, 0]])
SCORES = np.array([[0.9, 0.2, 0.4], [0.8, 0.7, 0.1]])
THRESHOLDS = np.array([0.5, 0.5, 0.5])
# Y_pred = [[1,0,0],[1,1,0]] ; TP=2, FP=1, FN=1
Y_PRED = np.array([[1, 0, 0], [1, 1, 0]])


def test_apply_thresholds_uses_greater_or_equal_per_tag():
    pred = apply_thresholds(SCORES, THRESHOLDS)
    assert pred.dtype == np.int8
    assert pred.tolist() == Y_PRED.tolist()
    # A score equal to its threshold is predicted.
    assert apply_thresholds(np.array([[0.5, 0.5]]), np.array([0.5, 0.6])).tolist() == [[1, 0]]


def test_classification_metrics_toy_case():
    m = classification_metrics(Y_TRUE, Y_PRED, LABELS)
    assert m["micro_f1"] == pytest.approx(2 / 3, abs=1e-9)
    assert m["macro_f1"] == pytest.approx(5 / 9, abs=1e-9)
    assert m["samples_f1"] == pytest.approx(2 / 3, abs=1e-9)
    assert m["hamming_loss"] == pytest.approx(1 / 3, abs=1e-9)
    assert m["per_tag_f1"] == {
        "t0": pytest.approx(2 / 3, abs=1e-9),
        "t1": pytest.approx(1.0, abs=1e-9),
        "t2": pytest.approx(0.0, abs=1e-9),
    }


def test_precision_and_recall_at_k_toy_case():
    assert precision_at_k(Y_TRUE, SCORES, 1) == pytest.approx(0.5, abs=1e-9)
    assert precision_at_k(Y_TRUE, SCORES, 3) == pytest.approx(0.5, abs=1e-9)
    assert recall_at_k(Y_TRUE, SCORES, 3) == pytest.approx(1.0, abs=1e-9)
    assert recall_at_k(Y_TRUE, SCORES, 1) == pytest.approx(0.5 * (0.5 + 0.0), abs=1e-9)


def test_ranking_metrics_toy_case():
    m = ranking_metrics(Y_TRUE, SCORES)
    assert m["precision_at_1"] == pytest.approx(0.5, abs=1e-9)
    assert m["precision_at_3"] == pytest.approx(0.5, abs=1e-9)
    assert m["recall_at_3"] == pytest.approx(1.0, abs=1e-9)
    assert m["lrap"] == pytest.approx(0.75, abs=1e-9)


def test_score_ties_favour_lowest_label_index():
    # All scores equal: the stable sort keeps index 0 first, which is not the true label.
    assert precision_at_k(np.array([[0, 0, 1]]), np.array([[0.5, 0.5, 0.5]]), 1) == 0.0


def test_recall_at_k_ignores_questions_without_label():
    y = np.array([[1, 0], [0, 0]])
    s = np.array([[0.9, 0.1], [0.9, 0.1]])
    assert recall_at_k(y, s, 1) == pytest.approx(1.0, abs=1e-9)


def test_threshold_grid_has_no_float_artefacts_and_includes_bounds(real_config):
    grid = threshold_grid(real_config)
    assert grid[0] == 0.05
    assert grid[-1] == 0.95
    assert len(grid) == 91
    assert np.all(np.diff(grid) > 0)
    assert all(v == round(float(v), 6) for v in grid)


Y_VAL = np.array([[1], [1], [0], [0]])
S_VAL = np.array([[0.9], [0.62], [0.47], [0.1]])


def test_optimize_thresholds_picks_smallest_best_threshold_on_coarse_grid():
    grid = np.round(np.arange(0.05, 0.95 + 1e-9, 0.05), 6)
    assert optimize_thresholds(Y_VAL, S_VAL, grid, default=0.5).tolist() == [0.5]


def test_optimize_thresholds_on_fine_grid():
    grid = np.round(np.arange(0.05, 0.95 + 1e-9, 0.01), 6)
    assert optimize_thresholds(Y_VAL, S_VAL, grid, default=0.5).tolist() == [0.48]


def test_optimize_thresholds_falls_back_to_default_without_positive():
    grid = np.array([0.1, 0.5, 0.9])
    assert optimize_thresholds(
        np.zeros((3, 1)), np.array([[0.2], [0.5], [0.8]]), grid, 0.42
    ).tolist() == [0.42]


def test_optimize_thresholds_falls_back_to_default_when_best_f1_is_zero():
    grid = np.array([0.1, 0.5, 0.9])
    # The only positive has a score below the whole grid: every F1 is 0.
    y = np.array([[1], [0]])
    s = np.array([[0.01], [0.95]])
    assert optimize_thresholds(y, s, grid, 0.42).tolist() == [0.42]


def test_optimize_thresholds_is_independent_per_tag():
    grid = np.array([0.2, 0.5, 0.8])
    y = np.array([[1, 1], [0, 0]])
    s = np.array([[0.9, 0.4], [0.1, 0.1]])
    assert optimize_thresholds(y, s, grid, 0.5).tolist() == [0.2, 0.2]
    s2 = np.array([[0.9, 0.4], [0.6, 0.1]])
    assert optimize_thresholds(y, s2, grid, 0.5).tolist() == [0.8, 0.2]


def test_bootstrap_ci_perfect_prediction_is_degenerate():
    assert bootstrap_ci(Y_TRUE, Y_TRUE, n_resamples=50, confidence=0.95, seed=1) == (1.0, 1.0)


def test_bootstrap_ci_is_deterministic_and_ordered():
    rng = np.random.default_rng(0)
    y = (rng.random((80, 4)) < 0.3).astype(int)
    p = (rng.random((80, 4)) < 0.3).astype(int)
    a = bootstrap_ci(y, p, n_resamples=200, confidence=0.95, seed=7)
    b = bootstrap_ci(y, p, n_resamples=200, confidence=0.95, seed=7)
    assert a == b
    assert a[0] <= a[1]
    assert bootstrap_ci(y, p, 200, 0.95, seed=8) != a


def test_bootstrap_ci_contains_point_estimate_on_realistic_data():
    rng = np.random.default_rng(3)
    y = (rng.random((300, 5)) < 0.3).astype(int)
    p = np.where(rng.random(y.shape) < 0.8, y, 1 - y)
    point = classification_metrics(y, p, list("abcde"))["micro_f1"]
    low, high = bootstrap_ci(y, p, n_resamples=500, confidence=0.95, seed=0)
    assert low <= point <= high


def test_precision_at_k_upper_bound_caps_each_question_at_k_true_labels():
    # 1, 2 and 4 true labels with k = 3 -> (1 + 2 + 3) / 3 / 3 questions = 2/3
    Y = np.zeros((3, 5), dtype=np.int8)
    Y[0, :1] = 1
    Y[1, :2] = 1
    Y[2, :4] = 1
    assert precision_at_k_upper_bound(Y, 3) == pytest.approx(2 / 3)


def test_precision_at_k_upper_bound_is_reached_by_a_perfect_ranking():
    Y = np.array([[1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
    scores = Y.astype(float)
    assert precision_at_k(Y, scores, 3) == pytest.approx(precision_at_k_upper_bound(Y, 3))
    assert precision_at_k_upper_bound(Y, 3) == pytest.approx(1 / 3)


def test_precision_at_k_upper_bound_of_zero_question_is_zero():
    assert precision_at_k_upper_bound(np.zeros((0, 4), dtype=np.int8), 3) == 0.0


def test_precision_at_k_upper_bound_rejects_k_below_one():
    with pytest.raises(ValueError):
        precision_at_k_upper_bound(np.ones((2, 3), dtype=np.int8), 0)
