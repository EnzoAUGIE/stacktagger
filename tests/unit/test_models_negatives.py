"""Models and metrics on rows without any label (the Negatives of the v2 split).

The tests pin what a Negative changes: the models still fit, the per-tag thresholds go up, and
the metrics that mean something only for labelled questions (``samples_f1``, P@k, LRAP) are
distorted, which is why v2 reports them on the labelled questions only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stacktagger.metrics import (
    apply_thresholds,
    classification_metrics,
    optimize_thresholds,
    ranking_metrics,
    threshold_grid,
)
from stacktagger.models.base import predict_tags
from stacktagger.models.context import ModelContext
from stacktagger.models.minilm_linear import MiniLMLinearModel
from stacktagger.models.naive import NaiveModel
from stacktagger.models.tfidf_linear import TfidfLinearModel
from tests.fixtures.fake_encoder import FakeEncoder

LABELS = ["c#", "python", "jquery", "c"]
KEYWORDS = {"c#": "c#", "python": "django", "jquery": "jquery", "c": "malloc"}
FILLER = ["how", "to", "fix", "error", "list", "loop"]


@pytest.fixture
def context(tmp_project) -> ModelContext:
    return ModelContext.from_config(tmp_project)


def _labelled(n: int, seed: int, tag: str) -> tuple[list[str], np.ndarray]:
    """``n`` titles: half carry the keyword of ``tag`` (and its label), half of ``c#``."""
    rng = np.random.default_rng(seed)
    titles, Y = [], np.zeros((n, len(LABELS)), dtype=np.int8)
    for i in range(n):
        chosen = tag if i % 2 else "c#"
        Y[i, LABELS.index(chosen)] = 1
        titles.append(" ".join([*rng.choice(FILLER, size=3), KEYWORDS[chosen], f"q{seed}-{i}"]))
    return titles, Y


def _negatives(n: int, seed: int) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    titles = [" ".join([*rng.choice(FILLER, size=4), f"neg{seed}-{i}"]) for i in range(n)]
    return titles, np.zeros((n, len(LABELS)), dtype=np.int8)


@pytest.fixture
def mixed():
    """Train and Val with labelled questions and Negatives (all-zero rows)."""
    parts = []
    for seed, n in ((1, 80), (2, 40)):
        titles, Y = _labelled(n, seed, "python")
        n_titles, n_Y = _negatives(n // 2, seed + 10)
        parts.append((titles + n_titles, np.vstack([Y, n_Y])))
    (X_train, Y_train), (X_val, Y_val) = parts
    return X_train, Y_train, X_val, Y_val


def test_naive_fits_and_predicts_with_null_rows(context, mixed):
    X_train, Y_train, X_val, Y_val = mixed
    model = NaiveModel(LABELS, {"keyword_rule": True, "keyword_score": 1.0}, 0, context=context)
    model.fit(X_train, Y_train, X_val, Y_val)
    assert model.predict_proba(["django list"]).shape == (1, len(LABELS))
    assert predict_tags(model, ["fix error loop"]).shape == (1, len(LABELS))


def test_naive_priors_fall_when_negatives_are_added(context, mixed):
    X_train, Y_train, X_val, Y_val = mixed
    params = {"keyword_rule": False, "keyword_score": 1.0}
    labelled_only = ~(Y_train.sum(axis=1) == 0)
    with_negatives = NaiveModel(LABELS, params, 0, context=context).fit(
        X_train, Y_train, X_val, Y_val
    )
    without = NaiveModel(LABELS, params, 0, context=context).fit(
        [x for x, keep in zip(X_train, labelled_only, strict=True) if keep],
        Y_train[labelled_only],
        X_val,
        Y_val,
    )
    probe = ["something else"]
    lower, higher = with_negatives.predict_proba(probe), without.predict_proba(probe)
    assert (lower <= higher).all() and (lower < higher).any()


def test_tfidf_linear_fits_a_mini_grid_with_null_rows(context, mixed):
    params = {
        "lowercase": True,
        "word": {"ngram_range": [1, 2], "sublinear_tf": True, "min_df": 1},
        "char": {"analyzer": "char_wb", "ngram_range": [2, 4], "min_df": 1, "sublinear_tf": True},
        "search": {"classifiers": ["logreg", "linear_svc_calibrated"], "C": [1.0]},
        "class_weight": "balanced",
        "max_iter": 2000,
        "n_jobs": 1,
        "top_features": 5,
    }
    model = TfidfLinearModel(LABELS, params, seed=0, context=context).fit(*mixed)
    scores = model.predict_proba(["django list", "fix error loop"])
    assert scores.shape == (2, len(LABELS))
    assert ((scores >= 0) & (scores <= 1)).all()


def test_minilm_linear_fits_with_null_rows_and_a_fake_encoder(context, mixed):
    X_train, Y_train, X_val, Y_val = mixed
    context.dataset_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"title": X_train + X_val}).to_parquet(context.dataset_path)
    params = {
        "encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "batch_size": 8,
        "normalize_embeddings": True,
        "search": {"C": [1.0]},
        "class_weight": "balanced",
        "max_iter": 2000,
    }
    model = MiniLMLinearModel(LABELS, params, 0, context=context, encoder=FakeEncoder())
    model.fit(X_train, Y_train, X_val, Y_val)
    scores = model.predict_proba(["django list", "fix error loop"])
    assert scores.shape == (2, len(LABELS))
    assert model.thresholds is not None and len(model.thresholds) == len(LABELS)


def test_thresholds_are_higher_or_equal_when_high_scoring_negatives_are_added(real_config):
    grid = threshold_grid(real_config)
    scores = np.array([[0.9], [0.8], [0.7], [0.3]])
    Y = np.array([[1], [1], [0], [0]])
    base = optimize_thresholds(Y, scores, grid, default=0.5)
    # Negatives that score as high as the positives can only add false positives.
    scores_neg = np.vstack([scores, [[0.85], [0.82], [0.81]]])
    Y_neg = np.vstack([Y, np.zeros((3, 1), dtype=int)])
    with_negatives = optimize_thresholds(Y_neg, scores_neg, grid, default=0.5)
    assert with_negatives[0] >= base[0]
    assert with_negatives[0] > base[0]  # constructed so that it strictly rises


def test_a_tag_without_positive_keeps_the_default_threshold_with_negatives_only(real_config):
    grid = threshold_grid(real_config)
    thresholds = optimize_thresholds(
        np.zeros((5, 2), dtype=int), np.full((5, 2), 0.9), grid, default=0.5
    )
    assert thresholds.tolist() == [0.5, 0.5]


def test_samples_f1_scores_zero_on_a_correct_empty_prediction():
    """Distortion: an empty prediction on a Negative is right but counts 0 in samples-F1."""
    Y = np.zeros((3, 2), dtype=int)
    assert classification_metrics(Y, Y, ["a", "b"])["samples_f1"] == 0.0


def test_ranking_metrics_on_a_null_row_are_p1_zero_and_lrap_one():
    """Distortion: whatever the model does, P@1 = 0 on a Negative while LRAP = 1 (sklearn)."""
    Y = np.zeros((1, 4), dtype=int)
    scores = np.array([[0.9, 0.1, 0.1, 0.1]])
    metrics = ranking_metrics(Y, scores)
    assert metrics["precision_at_1"] == 0.0
    assert metrics["precision_at_3"] == 0.0
    assert metrics["lrap"] == 1.0


def test_micro_f1_on_negatives_only_counts_false_positives(real_config):
    Y = np.zeros((4, 2), dtype=int)
    Y_pred = apply_thresholds(np.array([[0.9, 0.1]] * 4), np.array([0.5, 0.5]))
    # no positive anywhere: every prediction is a false positive, micro-F1 is 0
    assert classification_metrics(Y, Y_pred, ["a", "b"])["micro_f1"] == 0.0


def test_pos_weight_has_no_division_by_zero_with_null_rows(real_config):
    torch = pytest.importorskip("torch")
    from stacktagger.models.distilbert import DistilBertModel

    params = {**real_config.models["distilbert"], "use_pos_weight": True}
    model = DistilBertModel(LABELS, params, seed=0)
    Y = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
    weight = model._pos_weight(Y)
    assert torch.isfinite(weight).all()
    assert weight.tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])  # (4-2)/2 ; 1 for no positive
