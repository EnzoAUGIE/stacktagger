"""M1 ``TfidfLinearModel``: word + char TF-IDF, linear OvR head, per-tag thresholds on Val."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from stacktagger.models import tfidf_linear
from stacktagger.models.base import TagModel, predict_tags
from stacktagger.models.context import ModelContext
from stacktagger.models.registry import get_model_class
from stacktagger.models.tfidf_linear import WORD_TOKEN_PATTERN, TfidfLinearModel

LABELS = ["c#", "python", "jquery", "c"]
KEYWORDS = {"c#": "c#", "python": "django", "jquery": "jquery", "c": "malloc"}
FILLER = ["how", "to", "fix", "error", "with", "list", "loop", "string", "file", "value"]


def _params(classifiers: list[str] | None = None, C: list[float] | None = None) -> dict:
    return {
        "lowercase": True,
        "word": {"ngram_range": [1, 2], "sublinear_tf": True, "min_df": 1},
        "char": {"analyzer": "char_wb", "ngram_range": [2, 4], "min_df": 1, "sublinear_tf": True},
        "search": {"classifiers": classifiers or ["logreg"], "C": C or [1.0]},
        "class_weight": "balanced",
        "max_iter": 2000,
        "n_jobs": 1,
        "top_features": 5,
    }


def _synthetic(n: int, seed: int) -> tuple[list[str], np.ndarray]:
    """Titles made of filler words plus the keyword of each positive label."""
    rng = np.random.default_rng(seed)
    Y = (rng.random((n, len(LABELS))) < 0.3).astype(np.int8)
    Y[np.arange(n), rng.integers(0, len(LABELS), size=n)] = 1  # at least one tag per title
    titles = []
    for row in Y:
        words = list(rng.choice(FILLER, size=4))
        words += [KEYWORDS[tag] for tag, y in zip(LABELS, row, strict=True) if y]
        rng.shuffle(words)
        titles.append(" ".join(words))
    return titles, Y


@pytest.fixture
def context(tmp_project) -> ModelContext:
    return ModelContext.from_config(tmp_project)


@pytest.fixture
def data() -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    X_train, Y_train = _synthetic(120, seed=1)
    X_val, Y_val = _synthetic(60, seed=2)
    return X_train, Y_train, X_val, Y_val


def _fitted(context, data, params: dict | None = None) -> TfidfLinearModel:
    return TfidfLinearModel(LABELS, params or _params(), seed=0, context=context).fit(*data)


# --- tokenization keeps punctuated tags ---------------------------------------------------------


@pytest.mark.parametrize("token", ["c#", "c++", ".net", "asp.net-mvc", "c", "objective-c"])
def test_word_token_pattern_keeps_punctuated_tags(token):
    analyzer = TfidfVectorizer(token_pattern=WORD_TOKEN_PATTERN, lowercase=True).build_analyzer()
    assert token in analyzer(f"Question about {token.upper()} today")


def test_word_token_pattern_splits_on_separators_and_drops_trailing_dot():
    analyzer = TfidfVectorizer(token_pattern=WORD_TOKEN_PATTERN).build_analyzer()
    assert analyzer("c#/.net (c++), in c.") == ["c#", ".net", "c++", "in", "c"]


# --- contract ----------------------------------------------------------------------------------


def test_tfidf_linear_honours_the_tag_model_contract(context, data):
    model = _fitted(context, data)
    assert isinstance(model, TagModel)
    assert model.name == "tfidf_linear"
    scores = model.predict_proba(["django view", "", "!!!"])
    assert scores.shape == (3, len(LABELS))
    assert ((scores >= 0) & (scores <= 1)).all()
    assert model.predict_proba([]).shape == (0, len(LABELS))


def test_tfidf_linear_learns_the_keyword_of_each_label(context, data):
    model = _fitted(context, data)
    predicted = predict_tags(model, ["fix malloc loop", "django string", "jquery value"])
    assert predicted.tolist() == [[0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]]


def test_registry_resolves_tfidf_linear():
    assert get_model_class("tfidf_linear") is TfidfLinearModel


def test_tfidf_module_never_loads_the_config():
    assert "load_config" not in vars(tfidf_linear)


def test_thresholds_come_from_the_context_grid_or_default(context, data):
    model = _fitted(context, data)
    allowed = set(context.threshold_grid) | {context.default_threshold}
    assert model.thresholds.shape == (len(LABELS),)
    assert set(model.thresholds.tolist()) <= allowed


@pytest.mark.filterwarnings("ignore:Label not 2 is present in all training examples")
def test_label_constant_in_train_does_not_break_the_head(context, data):
    X_train, Y_train, X_val, Y_val = data
    Y_train = Y_train.copy()
    Y_train[:, 2] = 0
    model = TfidfLinearModel(LABELS, _params(), seed=0, context=context)
    model.fit(X_train, Y_train, X_val, Y_val)
    assert model.predict_proba(["jquery"]).shape == (1, len(LABELS))


# --- context guard rails -----------------------------------------------------------------------


def test_fit_without_context_raises_a_value_error_naming_model_context(data):
    model = TfidfLinearModel(LABELS, _params(), seed=0)
    with pytest.raises(ValueError, match="ModelContext"):
        model.fit(*data)


def test_save_then_load_without_context_predicts_identically(context, data, tmp_path):
    model = _fitted(context, data)
    titles = ["django malloc", "c# jquery", "nothing", ""]
    model.save(tmp_path / "m1")

    reloaded = TfidfLinearModel.load(tmp_path / "m1")

    assert reloaded.context is None
    assert reloaded.labels == LABELS
    assert np.allclose(reloaded.predict_proba(titles), model.predict_proba(titles), atol=1e-6)
    assert np.array_equal(reloaded.thresholds, model.thresholds)
    assert np.array_equal(predict_tags(reloaded, titles), predict_tags(model, titles))
