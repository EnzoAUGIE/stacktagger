"""M3 ``MiniLMLinearModel``: cached frozen MiniLM embeddings + OvR LogisticRegression.

A deterministic fake encoder replaces ``sentence_transformers`` in every fast test.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from stacktagger.data.load import load_split
from stacktagger.data.make_dataset import build_dataset
from stacktagger.models import minilm_linear
from stacktagger.models.base import TagModel, predict_tags
from stacktagger.models.context import ModelContext
from stacktagger.models.minilm_linear import (
    MiniLMLinearModel,
    build_embeddings_cache,
    load_dataset_titles,
)
from stacktagger.models.registry import get_model_class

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


# --- the model ---------------------------------------------------------------------------------

LABELS = ["c#", "python", "jquery", "c"]
KEYWORDS = {"c#": "c#", "python": "django", "jquery": "jquery", "c": "malloc"}
FILLER = ["how", "to", "fix", "error", "list", "loop"]


def _synthetic(n: int, seed: int) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    Y = (rng.random((n, len(LABELS))) < 0.3).astype(np.int8)
    Y[np.arange(n), rng.integers(0, len(LABELS), size=n)] = 1
    titles = []
    for i, row in enumerate(Y):
        keywords = [KEYWORDS[tag] for tag, y in zip(LABELS, row, strict=True) if y]
        titles.append(" ".join([*rng.choice(FILLER, size=3), *keywords, f"q{seed}-{i}"]))
    return titles, Y


@pytest.fixture
def data(context) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    """Synthetic Train / Val whose titles make up the dataset of the context."""
    X_train, Y_train = _synthetic(120, seed=1)
    X_val, Y_val = _synthetic(60, seed=2)
    context.dataset_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"title": X_train + X_val}).to_parquet(context.dataset_path)
    return X_train, Y_train, X_val, Y_val


def _fitted(context, data) -> MiniLMLinearModel:
    return _model(LABELS, context).fit(*data)


def test_minilm_linear_honours_the_tag_model_contract(context, data):
    model = _fitted(context, data)
    assert isinstance(model, TagModel)
    assert model.name == "minilm_linear"
    scores = model.predict_proba(["django list", "", "!!!"])
    assert scores.shape == (3, len(LABELS))
    assert ((scores >= 0) & (scores <= 1)).all()
    assert model.predict_proba([]).shape == (0, len(LABELS))


def test_minilm_linear_learns_the_keyword_of_each_label(context, data):
    model = _fitted(context, data)
    predicted = predict_tags(model, ["fix malloc loop", "django list", "jquery error"])
    assert predicted.tolist() == [[0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]]


def test_thresholds_come_from_the_context_grid_or_default(context, data):
    model = _fitted(context, data)
    allowed = set(context.threshold_grid) | {context.default_threshold}
    assert model.thresholds.shape == (len(LABELS),)
    assert set(model.thresholds.tolist()) <= allowed


def test_fit_only_encodes_titles_missing_from_the_cache(context, data):
    X_train, Y_train, X_val, Y_val = data
    model = _model(LABELS, context)
    model.fit(X_train, Y_train, [*X_val[:-1], "django list unseen title"], Y_val)
    # first call: the whole dataset (cache); second call: the one title absent from it
    assert model._encode.calls[1] == ["django list unseen title"]
    assert len(model._encode.calls) == 2


def test_duplicate_titles_share_their_cached_embedding(context, data):
    X_train, Y_train, X_val, Y_val = data
    model = _model(LABELS, context)
    model.fit([*X_train, X_train[0]], np.vstack([Y_train, Y_train[:1]]), X_val, Y_val)
    assert len(model._encode.calls) == 1


def test_search_covers_every_configured_c(context, data):
    params = {**PARAMS, "search": {"C": [0.3, 3.0]}}
    model = MiniLMLinearModel(LABELS, params, seed=0, context=context)
    model._encode = FakeEncoder()
    model.fit(*data)
    assert [(r["classifier"], r["C"]) for r in model.search_results_] == [
        ("logreg", 0.3),
        ("logreg", 3.0),
    ]


def test_registry_resolves_minilm_linear():
    assert get_model_class("minilm_linear") is MiniLMLinearModel


def test_minilm_module_never_loads_the_config():
    assert "load_config" not in vars(minilm_linear)


# --- context guard rails -----------------------------------------------------------------------


def test_fit_without_context_raises_a_value_error_naming_model_context(data):
    with pytest.raises(ValueError, match="ModelContext"):
        _model(LABELS).fit(*data)


def test_save_then_load_without_context_predicts_identically(context, data, tmp_path):
    model = _fitted(context, data)
    titles = ["django malloc", "c# jquery", "nothing", ""]
    model.save(tmp_path / "m3")

    reloaded = MiniLMLinearModel.load(tmp_path / "m3")
    reloaded._encode = FakeEncoder()

    assert reloaded.context is None
    assert reloaded.device == "cpu"
    assert reloaded.labels == LABELS
    assert np.allclose(reloaded.predict_proba(titles), model.predict_proba(titles), atol=1e-6)
    assert np.array_equal(reloaded.thresholds, model.thresholds)
    assert np.array_equal(predict_tags(reloaded, titles), predict_tags(model, titles))
    saved = json.loads((tmp_path / "m3" / "minilm.json").read_text(encoding="utf-8"))
    assert saved["params"]["encoder"] == ENCODER


# --- no dl extra -------------------------------------------------------------------------------

# A finder that makes the ``dl`` packages unimportable, as when the extra is not installed.
_WITHOUT_DL = """
import sys

class BlockDl:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {{"torch", "transformers", "sentence_transformers"}}:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
        return None

sys.meta_path.insert(0, BlockDl())
from stacktagger.models.minilm_linear import MiniLMLinearModel
assert "torch" not in sys.modules and "sentence_transformers" not in sys.modules
model = MiniLMLinearModel(["a"], {params!r}, 0)
try:
    model._encode(["a title"])
except ImportError as exc:
    print(exc)
"""


def test_module_imports_and_instantiates_without_the_dl_extra():
    result = subprocess.run(
        [sys.executable, "-c", _WITHOUT_DL.format(params=PARAMS)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "uv sync --extra dl" in result.stdout


@pytest.mark.slow
def test_real_encoder_gives_normalized_384_dimensional_embeddings(monkeypatch):
    pytest.importorskip("sentence_transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    model = MiniLMLinearModel(LABELS, {**PARAMS, "batch_size": 2}, seed=0)
    embeddings = model._encode(["How to parse JSON in c#", "django ORM", "jquery ajax"])
    assert embeddings.shape == (3, 384)
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)


# --- limits and errors (added by QA) -------------------------------------------------------------


def test_cache_is_rebuilt_when_its_metadata_file_is_missing(context):
    _cache(context)
    context.embeddings_path.with_suffix(".json").unlink()
    encode = FakeEncoder()
    _cache(context, encode=encode)
    assert len(encode.calls) == 1
    assert context.embeddings_path.with_suffix(".json").exists()


def test_cache_keeps_unicode_titles_in_order(context):
    titles = ["Ünïcödé django", "日本語 jquery", "☕ malloc", ""]
    embeddings = _cache(context, titles=titles)
    assert np.allclose(embeddings, FakeEncoder()(titles))
    encode = FakeEncoder()
    _cache(context, titles=titles, encode=encode)
    assert encode.calls == []


@pytest.mark.parametrize("call", ["predict_proba", "save"])
def test_using_an_unfitted_model_is_rejected(tmp_path, call):
    model = _model(LABELS)
    args = {"predict_proba": (["title"],), "save": (tmp_path / "m3",)}[call]
    with pytest.raises(ValueError, match="fitted"):
        getattr(model, call)(*args)


def test_load_rejects_inconsistent_labels_thresholds_file(context, data, tmp_path):
    _fitted(context, data).save(tmp_path / "m3")
    lt_path = tmp_path / "m3" / "labels_thresholds.json"
    payload = json.loads(lt_path.read_text(encoding="utf-8"))
    payload["thresholds"] = payload["thresholds"][:-1]
    lt_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Inconsistent"):
        MiniLMLinearModel.load(tmp_path / "m3")
