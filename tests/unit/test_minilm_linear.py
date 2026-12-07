"""M3 ``MiniLMLinearModel``: cached frozen MiniLM embeddings + OvR LogisticRegression.

A deterministic fake encoder replaces ``sentence_transformers`` in every fast test.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from stacktagger.data.load import load_split
from stacktagger.data.make_dataset import build_dataset
from stacktagger.models.context import ModelContext
from stacktagger.models.minilm_linear import (
    MiniLMLinearModel,
    build_embeddings_cache,
    load_dataset_titles,
)

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
VOCAB = ["c#", "django", "jquery", "malloc", "how", "to", "fix", "error", "list", "loop"]


class FakeEncoder:
    """Bag of known words, L2-normalized, plus a tiny constant so no vector is all zeros."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        vectors = np.full((len(texts), len(VOCAB)), 1e-3, dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                if word in VOCAB:
                    vectors[i, VOCAB.index(word)] += 1.0
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def context(tmp_project) -> ModelContext:
    return ModelContext.from_config(tmp_project)


TITLES = ["how to fix c# error", "django list", "jquery loop", "django list", "malloc error"]


def _cache(context, titles=TITLES, encoder=ENCODER, normalize=True, encode=None):
    return build_embeddings_cache(
        titles,
        encode or FakeEncoder(),
        context.embeddings_path,
        encoder=encoder,
        normalize=normalize,
    )


# --- embeddings cache ----------------------------------------------------------------------------


def test_cache_is_written_at_the_context_embeddings_path(context):
    assert not context.embeddings_path.exists()
    _cache(context)
    assert context.embeddings_path.exists()
    meta = json.loads(context.embeddings_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["encoder"] == ENCODER
    assert meta["normalize_embeddings"] is True
    assert meta["n_rows"] == len(TITLES)


def test_cache_has_one_row_per_question_in_dataset_order(context):
    embeddings = _cache(context)
    assert embeddings.shape == (len(TITLES), len(VOCAB))
    assert np.allclose(embeddings, FakeEncoder()(TITLES))
    assert np.allclose(np.load(context.embeddings_path), embeddings)


def test_second_call_reuses_the_cache_without_encoding(context):
    _cache(context)
    encode = FakeEncoder()
    embeddings = _cache(context, encode=encode)
    assert encode.calls == []
    assert embeddings.shape == (len(TITLES), len(VOCAB))


@pytest.mark.parametrize(
    "change",
    [
        {"encoder": "another/encoder"},
        {"normalize": False},
        {"titles": [*TITLES[:-1], "a different title"]},
        {"titles": TITLES[:-1]},
    ],
)
def test_cache_is_rebuilt_when_encoder_normalize_or_titles_change(context, change):
    _cache(context)
    encode = FakeEncoder()
    embeddings = _cache(context, encode=encode, **change)
    assert len(encode.calls) == 1
    titles = change.get("titles", TITLES)
    assert embeddings.shape[0] == len(titles)
    meta = json.loads(context.embeddings_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["n_rows"] == len(titles)


def test_cache_is_rebuilt_when_the_npy_file_is_missing(context):
    _cache(context)
    context.embeddings_path.unlink()
    encode = FakeEncoder()
    _cache(context, encode=encode)
    assert len(encode.calls) == 1


# --- dataset titles ------------------------------------------------------------------------------


def test_dataset_titles_are_read_in_parquet_row_order(context):
    context.dataset_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"post_id": [3, 1, 2], "title": ["c", "a", "b"], "labels": [[], [], []]})
    frame.to_parquet(context.dataset_path)
    assert load_dataset_titles(context.dataset_path) == ["c", "a", "b"]


def test_missing_dataset_raises_file_not_found_with_make_data_hint(context):
    with pytest.raises(FileNotFoundError, match="make data"):
        load_dataset_titles(context.dataset_path)


# --- fit builds the cache from the context ------------------------------------------------------

PARAMS = {
    "encoder": ENCODER,
    "batch_size": 8,
    "normalize_embeddings": True,
    "search": {"C": [1.0]},
    "class_weight": "balanced",
    "max_iter": 2000,
}


def _model(labels, context=None) -> MiniLMLinearModel:
    model = MiniLMLinearModel(labels, PARAMS, seed=0, context=context)
    model._encode = FakeEncoder()
    return model


def test_fit_caches_every_dataset_question_at_the_context_path(tmp_project, context):
    build_dataset(tmp_project)
    train, val = load_split(tmp_project, "train"), load_split(tmp_project, "val")
    n_questions = len(pd.read_parquet(context.dataset_path))

    _model(train.labels, context).fit(train.titles, train.Y, val.titles, val.Y)

    assert context.embeddings_path.is_relative_to(tmp_project.root)
    assert np.load(context.embeddings_path).shape == (n_questions, len(VOCAB))


def test_fit_without_dataset_raises_file_not_found_with_make_data_hint(context):
    Y = np.array([[1, 0], [0, 1]])
    with pytest.raises(FileNotFoundError, match="make data"):
        _model(["a", "b"], context).fit(["x", "y"], Y, ["x", "y"], Y)
