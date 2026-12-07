"""M1 ``TfidfLinearModel``: word + char TF-IDF, linear OvR head, per-tag thresholds on Val."""

from __future__ import annotations

import json

import mlflow
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from stacktagger import train as train_module
from stacktagger.data.make_dataset import build_dataset
from stacktagger.models import tfidf_linear
from stacktagger.models.base import TagModel, predict_tags
from stacktagger.models.context import ModelContext
from stacktagger.models.registry import get_model_class
from stacktagger.models.tfidf_linear import WORD_TOKEN_PATTERN, TfidfLinearModel
from stacktagger.tracking import mlflow_run, tracking_uri
from stacktagger.train import train_model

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
    assert model.top_features()["jquery"] == []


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


# --- hyperparameter search on Val ---------------------------------------------------------------


def test_fit_evaluates_every_classifier_and_c_candidate(context, data):
    params = _params(classifiers=["logreg", "linear_svc_calibrated"], C=[0.3, 3.0])
    model = _fitted(context, data, params)
    assert [(r["classifier"], r["C"]) for r in model.search_results_] == [
        ("logreg", 0.3),
        ("logreg", 3.0),
        ("linear_svc_calibrated", 0.3),
        ("linear_svc_calibrated", 3.0),
    ]
    best_f1 = max(r["val_micro_f1"] for r in model.search_results_)
    assert model.best_["val_micro_f1"] == best_f1


def test_search_keeps_the_first_candidate_on_a_tie(context, data):
    X_train, Y_train, X_val, Y_val = data
    features = tfidf_linear.build_features(_params())
    F_train, F_val = features.fit_transform(X_train), features.transform(X_val)
    found = tfidf_linear.search_linear_head(
        F_train,
        Y_train,
        F_val,
        Y_val,
        [("logreg", 1.0), ("logreg", 1.0)],
        _params(),
        np.asarray(context.threshold_grid),
        context.default_threshold,
    )
    assert len(found.results) == 2
    assert found.results[0]["val_micro_f1"] == found.results[1]["val_micro_f1"]
    assert found.best is found.results[0]


def test_unknown_classifier_is_rejected_with_an_explicit_message(context, data):
    with pytest.raises(ValueError, match="knn"):
        _fitted(context, data, _params(classifiers=["knn"]))


def test_save_writes_the_search_results(context, data, tmp_path):
    model = _fitted(context, data, _params(C=[0.3, 3.0]))
    model.save(tmp_path / "m1")
    saved = json.loads((tmp_path / "m1" / "search_results.json").read_text(encoding="utf-8"))
    assert saved["results"] == model.search_results_
    assert saved["best"] == model.best_


def test_save_then_load_keeps_a_calibrated_svc_head(context, data, tmp_path):
    model = _fitted(context, data, _params(classifiers=["linear_svc_calibrated"]))
    assert model.best_["classifier"] == "linear_svc_calibrated"
    titles = ["django malloc", "c# jquery", "nothing"]
    model.save(tmp_path / "m1")

    reloaded = TfidfLinearModel.load(tmp_path / "m1")

    assert reloaded.context is None
    assert np.allclose(reloaded.predict_proba(titles), model.predict_proba(titles), atol=1e-6)
    assert np.array_equal(reloaded.thresholds, model.thresholds)
    assert np.array_equal(predict_tags(reloaded, titles), predict_tags(model, titles))


def test_fit_reads_no_file_so_it_cannot_reach_the_test_split(context, data):
    # The context points to a project where `make data` was never run: fit only sees its
    # Train and Val arguments.
    assert not context.dataset_path.exists()
    _fitted(context, data)


# --- explainability -----------------------------------------------------------------------------


@pytest.mark.parametrize("classifier", ["logreg", "linear_svc_calibrated"])
def test_top_features_json_lists_sorted_prefixed_features_per_label(
    context, data, tmp_path, classifier
):
    model = _fitted(context, data, _params(classifiers=[classifier]))
    model.save(tmp_path / "m1")
    top = json.loads((tmp_path / "m1" / "top_features.json").read_text(encoding="utf-8"))

    assert list(top) == LABELS
    for entries in top.values():
        assert len(entries) == 5
        weights = [entry["weight"] for entry in entries]
        assert weights == sorted(weights, reverse=True)
        assert all(entry["feature"][:2] in {"w:", "c:"} for entry in entries)


@pytest.mark.parametrize("classifier", ["logreg", "linear_svc_calibrated"])
def test_discriminant_word_leads_the_word_features_of_its_tag(context, data, classifier):
    model = _fitted(context, data, _params(classifiers=[classifier]))
    top = model.top_features()
    for tag, keyword in KEYWORDS.items():
        words = [entry["feature"] for entry in top[tag] if entry["feature"].startswith("w:")]
        assert words[0] == f"w:{keyword}", (tag, top[tag])


def test_top_features_survive_save_and_load(context, data, tmp_path):
    model = _fitted(context, data)
    model.save(tmp_path / "m1")
    assert TfidfLinearModel.load(tmp_path / "m1").top_features() == model.top_features()


# --- end to end through train_model -------------------------------------------------------------


@pytest.fixture
def m1_project(tmp_project):
    """Mini project with a small logreg-only search (the mini CSV is too small for CV)."""
    build_dataset(tmp_project)
    models = {**tmp_project.models, "tfidf_linear": _params(C=[0.3, 1.0])}
    return tmp_project.model_copy(update={"models": models})


def test_train_model_reads_only_train_and_val(m1_project, monkeypatch):
    requested: list[str] = []
    real = train_module.load_split

    def spy(cfg, name):
        requested.append(name)
        return real(cfg, name)

    monkeypatch.setattr(train_module, "load_split", spy)
    train_model("tfidf_linear", m1_project)
    assert sorted(requested) == ["train", "val"]


def test_fit_logs_the_search_to_the_active_mlflow_run(tmp_project, data):
    cfg = tmp_project.model_copy(
        update={"mlflow": tmp_project.mlflow.model_copy(update={"enabled": True})}
    )
    model = TfidfLinearModel(
        LABELS, _params(C=[0.3, 1.0]), seed=0, context=ModelContext.from_config(cfg)
    )
    with mlflow_run(cfg, "train-tfidf_linear") as run:
        model.fit(*data)
        run_id = run.info.run_id

    client = mlflow.MlflowClient(tracking_uri=tracking_uri(cfg))
    metrics = client.get_run(run_id).data.metrics
    assert set(metrics) == {"search/logreg_C0.3/val_micro_f1", "search/logreg_C1.0/val_micro_f1"}
    assert metrics["search/logreg_C0.3/val_micro_f1"] == model.search_results_[0]["val_micro_f1"]


def test_fit_logs_the_top_features_to_the_active_mlflow_run(tmp_project, data):
    cfg = tmp_project.model_copy(
        update={"mlflow": tmp_project.mlflow.model_copy(update={"enabled": True})}
    )
    model = TfidfLinearModel(LABELS, _params(), seed=0, context=ModelContext.from_config(cfg))
    with mlflow_run(cfg, "train-tfidf_linear") as run:
        model.fit(*data)
        run_id = run.info.run_id

    logged = mlflow.artifacts.load_dict(f"runs:/{run_id}/top_features.json")
    assert logged == model.top_features()


def test_fit_without_active_mlflow_run_logs_nothing(context, data):
    assert mlflow.active_run() is None
    _fitted(context, data)
    assert mlflow.active_run() is None


# --- limits and errors (added by QA) -------------------------------------------------------------


def test_unicode_and_punctuation_only_titles_get_valid_scores(context, data):
    model = _fitted(context, data)
    scores = model.predict_proba(["Ünïcödé 日本語 ☕", "...", "   ", "c#" * 500])
    assert scores.shape == (4, len(LABELS))
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()


def test_tag_without_positive_in_val_gets_the_default_threshold(context, data):
    X_train, Y_train, X_val, Y_val = data
    Y_val = Y_val.copy()
    Y_val[:, 1] = 0
    model = TfidfLinearModel(LABELS, _params(), seed=0, context=context)
    model.fit(X_train, Y_train, X_val, Y_val)
    assert model.thresholds[1] == context.default_threshold


@pytest.mark.parametrize("call", ["predict_proba", "top_features", "save"])
def test_using_an_unfitted_model_is_rejected(tmp_path, call):
    model = TfidfLinearModel(LABELS, _params(), seed=0)
    args = {"predict_proba": (["title"],), "top_features": (), "save": (tmp_path / "m1",)}[call]
    with pytest.raises(ValueError, match="fitted"):
        getattr(model, call)(*args)


def test_search_without_candidates_is_rejected(context, data):
    X_train, Y_train, X_val, Y_val = data
    features = tfidf_linear.build_features(_params())
    with pytest.raises(ValueError, match="at least one candidate"):
        tfidf_linear.search_linear_head(
            features.fit_transform(X_train),
            Y_train,
            features.transform(X_val),
            Y_val,
            [],
            _params(),
            np.asarray(context.threshold_grid),
            context.default_threshold,
        )


def test_load_rejects_inconsistent_labels_thresholds_file(context, data, tmp_path):
    _fitted(context, data).save(tmp_path / "m1")
    lt_path = tmp_path / "m1" / "labels_thresholds.json"
    payload = json.loads(lt_path.read_text(encoding="utf-8"))
    payload["labels"] = [*payload["labels"], "extra"]
    lt_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Inconsistent"):
        TfidfLinearModel.load(tmp_path / "m1")
