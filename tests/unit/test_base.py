"""``TagModel`` contract helpers and the contract suite shared by every model."""

from __future__ import annotations

import json

import numpy as np
import pytest

from stacktagger.models.base import (
    TagModel,
    load_labels_and_thresholds,
    predict_tags,
    save_labels_and_thresholds,
)
from tests.fixtures.fake_models import ConstantModel, KeywordModel

LABELS = ["c#", "python", "java"]

# Lots B and C only add their model class here.
MODEL_CLASSES = [ConstantModel, KeywordModel]


@pytest.fixture(params=MODEL_CLASSES, ids=lambda c: c.__name__)
def fitted_model(request):
    Y = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 1], [0, 0, 1]])
    X = ["a c# question", "python tips", "c# and java", "java only"]
    return request.param(LABELS, {}, 42).fit(X, Y, X, Y)


def test_model_satisfies_tag_model_protocol(fitted_model):
    assert isinstance(fitted_model, TagModel)


def test_predict_proba_shape_and_range(fitted_model):
    scores = fitted_model.predict_proba(["c# is fun", "nothing", "python and java"])
    assert scores.shape == (3, len(LABELS))
    assert scores.min() >= 0.0 and scores.max() <= 1.0


def test_predict_proba_empty_input_has_zero_rows(fitted_model):
    assert fitted_model.predict_proba([]).shape == (0, len(LABELS))


def test_save_load_round_trip_preserves_scores(fitted_model, tmp_path):
    texts = ["c# is fun", "python and java"]
    fitted_model.save(tmp_path / "m")
    reloaded = type(fitted_model).load(tmp_path / "m")
    assert reloaded.labels == LABELS
    np.testing.assert_allclose(reloaded.thresholds, fitted_model.thresholds, atol=1e-6)
    np.testing.assert_allclose(
        reloaded.predict_proba(texts), fitted_model.predict_proba(texts), atol=1e-6
    )


def test_predict_tags_applies_per_tag_thresholds():
    model = KeywordModel(LABELS, {}, 0)
    model.thresholds = np.array([0.5, 0.5, 2.0])  # java can never be predicted
    pred = predict_tags(model, ["c# and java", "python"])
    assert pred.tolist() == [[1, 0, 0], [0, 1, 0]]


def test_predict_tags_may_be_empty_without_fallback():
    model = KeywordModel(LABELS, {}, 0)
    assert predict_tags(model, ["nothing relevant"]).sum() == 0


def test_labels_thresholds_round_trip(tmp_path):
    save_labels_and_thresholds(tmp_path / "d", LABELS, np.array([0.1, 0.5, 0.9]))
    labels, thresholds = load_labels_and_thresholds(tmp_path / "d")
    assert labels == LABELS
    np.testing.assert_allclose(thresholds, [0.1, 0.5, 0.9], atol=1e-6)


def test_labels_thresholds_with_inconsistent_lengths_raises(tmp_path):
    (tmp_path / "labels_thresholds.json").write_text(
        json.dumps({"labels": LABELS, "thresholds": [0.5]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Inconsistent"):
        load_labels_and_thresholds(tmp_path)


def test_check_labels_aligned_accepts_identical_labels_and_reports_differences():
    from stacktagger.models.base import check_labels_aligned

    check_labels_aligned(["a", "b"], ["a", "b"])
    with pytest.raises(ValueError, match=r"'b'.*'c'|'c'.*'b'"):
        check_labels_aligned(["a", "b"], ["a", "c"])
    with pytest.raises(ValueError, match="order"):
        check_labels_aligned(["a", "b"], ["b", "a"])
    with pytest.raises(ValueError, match="2 labels.*3"):
        check_labels_aligned(["a", "b"], ["a", "b", "c"])
