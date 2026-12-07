"""Second toy case (4 labels, 3 questions) and edge cases for metrics, recomputed by hand."""

from __future__ import annotations

import numpy as np
import pytest

from stacktagger.metrics import (
    apply_thresholds,
    bootstrap_ci,
    classification_metrics,
    optimize_thresholds,
    precision_at_k,
    ranking_metrics,
    recall_at_k,
)

LABELS = ["a", "b", "c", "d"]
Y_TRUE = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]])
Y_PRED = np.array([[1, 0, 0, 0], [0, 1, 1, 1], [0, 0, 0, 0]])
SCORES = np.array([[0.9, 0.1, 0.3, 0.2], [0.1, 0.8, 0.6, 0.2], [0.3, 0.2, 0.1, 0.25]])


def test_classification_metrics_second_toy_case():
    # Per tag: a TP1 -> 1 ; b TP1 FN1 -> 2/3 ; c TP1 -> 1 ; d FP1 FN1 -> 0.
    # micro: TP=3 FP=1 FN=2 -> 6/9 ; macro = (1 + 2/3 + 1 + 0)/4 = 2/3
    # samples: Q1 2/3 ; Q2 4/5 ; Q3 0 -> 22/45 ; hamming = 3 errors / 12 cells
    m = classification_metrics(Y_TRUE, Y_PRED, LABELS)
    assert m["micro_f1"] == pytest.approx(2 / 3, abs=1e-9)
    assert m["macro_f1"] == pytest.approx(2 / 3, abs=1e-9)
    assert m["samples_f1"] == pytest.approx(22 / 45, abs=1e-9)
    assert m["hamming_loss"] == pytest.approx(0.25, abs=1e-9)
    assert m["per_tag_f1"]["b"] == pytest.approx(2 / 3, abs=1e-9)
    assert m["per_tag_f1"]["d"] == 0.0


def test_ranking_metrics_second_toy_case():
    # P@1: 1,1,0 -> 2/3 ; P@2: 1/2, 1, 1/2 -> 2/3 ; R@2: 1/2, 1, 1 -> 5/6
    # LRAP: Q1 (1 + 2/4)/2 = 3/4 ; Q2 1 ; Q3 1/2 -> 3/4
    m = ranking_metrics(Y_TRUE, SCORES)
    assert m["precision_at_1"] == pytest.approx(2 / 3, abs=1e-9)
    assert precision_at_k(Y_TRUE, SCORES, 2) == pytest.approx(2 / 3, abs=1e-9)
    assert recall_at_k(Y_TRUE, SCORES, 2) == pytest.approx(5 / 6, abs=1e-9)
    assert m["lrap"] == pytest.approx(0.75, abs=1e-9)


def test_precision_at_k_divides_by_k_so_it_is_capped_by_the_number_of_true_labels():
    y = np.array([[1, 0, 0, 0, 0]])
    s = np.array([[0.9, 0.5, 0.4, 0.3, 0.2]])
    assert precision_at_k(y, s, 3) == pytest.approx(1 / 3, abs=1e-9)  # upper bound: 1 true / k


def test_precision_and_recall_at_k_reject_k_above_the_number_of_labels():
    y = np.array([[1, 1, 1]])
    s = np.array([[0.3, 0.2, 0.1]])
    with pytest.raises(ValueError, match="k=5"):
        precision_at_k(y, s, 5)
    with pytest.raises(ValueError, match="k=5"):
        recall_at_k(y, s, 5)


def test_recall_at_k_is_zero_when_no_question_has_a_label():
    assert recall_at_k(np.zeros((2, 3)), np.array([[0.1, 0.2, 0.3]] * 2), 3) == 0.0


def test_classification_metrics_without_any_positive_does_not_crash_and_is_zero():
    m = classification_metrics(np.zeros((2, 2)), np.zeros((2, 2)), ["x", "y"])
    assert m["micro_f1"] == 0.0 and m["macro_f1"] == 0.0 and m["hamming_loss"] == 0.0


def test_apply_thresholds_extremes():
    s = np.array([[0.0, 1.0]])
    assert apply_thresholds(s, np.array([0.0, 1.0])).tolist() == [[1, 1]]
    assert apply_thresholds(np.zeros((0, 2)), np.array([0.5, 0.5])).shape == (0, 2)


def test_optimize_thresholds_plateau_picks_the_smallest_threshold():
    grid = np.array([0.2, 0.4, 0.6, 0.8])
    # F1 = 1 for every threshold in (0.1, 0.9]: the smallest one wins.
    assert optimize_thresholds(
        np.array([[1], [0]]), np.array([[0.9], [0.1]]), grid, 0.5
    ).tolist() == [0.2]


def test_optimize_thresholds_score_equal_to_grid_value_counts_as_predicted():
    # y=[1,0], s=[0.5,0.5]: at 0.5 both predicted -> F1 = 2/3 > 0, so 0.5 is chosen (not default).
    t = optimize_thresholds(np.array([[1], [0]]), np.array([[0.5], [0.5]]), np.array([0.5]), 0.9)
    assert t.tolist() == [0.5]


def test_optimize_thresholds_all_positive_tag_goes_to_lowest_useful_threshold():
    grid = np.array([0.1, 0.3, 0.5])
    y = np.array([[1], [1], [1]])
    s = np.array([[0.6], [0.35], [0.2]])
    assert optimize_thresholds(y, s, grid, 0.5).tolist() == [0.1]


def test_optimize_thresholds_does_not_modify_its_inputs():
    y, s = np.array([[1, 0], [0, 1]]), np.array([[0.7, 0.2], [0.1, 0.9]])
    y0, s0 = y.copy(), s.copy()
    optimize_thresholds(y, s, np.array([0.3, 0.6]), 0.5)
    assert (y == y0).all() and (s == s0).all()


def test_bootstrap_ci_single_question_is_its_own_f1():
    # One question: every resample is that question. TP=1, pred=2, true=1 -> 2/3.
    low, high = bootstrap_ci(np.array([[1, 0]]), np.array([[1, 1]]), 20, 0.95, seed=0)
    assert low == pytest.approx(2 / 3, abs=1e-9)
    assert high == pytest.approx(2 / 3, abs=1e-9)


def test_bootstrap_ci_without_any_positive_is_zero_not_nan():
    z = np.zeros((5, 3))
    assert bootstrap_ci(z, z, 20, 0.95, seed=0) == (0.0, 0.0)


def test_bootstrap_ci_narrower_confidence_gives_nested_interval():
    rng = np.random.default_rng(11)
    y = (rng.random((120, 4)) < 0.3).astype(int)
    p = np.where(rng.random(y.shape) < 0.75, y, 1 - y)
    lo95, hi95 = bootstrap_ci(y, p, 400, 0.95, seed=5)
    lo50, hi50 = bootstrap_ci(y, p, 400, 0.50, seed=5)
    assert lo95 <= lo50 <= hi50 <= hi95
    assert 0.0 <= lo95 <= hi95 <= 1.0


def test_bootstrap_ci_is_unaffected_by_global_numpy_seed():
    rng = np.random.default_rng(2)
    y = (rng.random((50, 3)) < 0.4).astype(int)
    p = (rng.random((50, 3)) < 0.4).astype(int)
    np.random.seed(1)
    a = bootstrap_ci(y, p, 100, 0.95, seed=9)
    np.random.seed(2)
    assert bootstrap_ci(y, p, 100, 0.95, seed=9) == a


@pytest.mark.parametrize("k", [0, -1])
def test_ranking_at_k_rejects_non_positive_k(k):
    y = np.array([[1, 0, 1]])
    s = np.array([[0.9, 0.2, 0.5]])
    with pytest.raises(ValueError, match="k="):
        precision_at_k(y, s, k)
    with pytest.raises(ValueError, match="k="):
        recall_at_k(y, s, k)


def test_ranking_at_k_accepts_k_equal_to_the_number_of_labels():
    y = np.array([[1, 0, 1]])
    s = np.array([[0.9, 0.2, 0.5]])
    assert precision_at_k(y, s, 3) == pytest.approx(2 / 3, abs=1e-9)
    assert recall_at_k(y, s, 3) == pytest.approx(1.0, abs=1e-9)
