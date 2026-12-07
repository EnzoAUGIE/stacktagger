"""M0 ``NaiveModel``: Train frequencies + tag-name keyword rule, per-tag thresholds tuned on Val."""

from __future__ import annotations

import json

import numpy as np
import pytest

from stacktagger.data.make_dataset import build_dataset
from stacktagger.models import naive
from stacktagger.models.base import TagModel, predict_tags
from stacktagger.models.context import ModelContext
from stacktagger.models.naive import NaiveModel
from stacktagger.models.registry import get_model_class
from stacktagger.train import train_model

LABELS = ["c#", "c", "java", "javascript", "sql", "mysql", ".net", "ruby-on-rails"]
PARAMS = {"keyword_rule": True, "keyword_score": 1.0}


@pytest.fixture
def context(tmp_project) -> ModelContext:
    return ModelContext.from_config(tmp_project)


def _data() -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    X_train = [
        "How to sort a list in c#",
        "Pointer arithmetic in c",
        "Java generics question",
        "javascript closures explained",
        "sql join on two tables",
        "mysql index is slow",
        "What is new in .net 4",
        "ruby on rails routes",
        "c# and .net events",
        "java streams",
    ]
    Y_train = np.zeros((len(X_train), len(LABELS)), dtype=np.int8)
    for i, cols in enumerate([[0], [1], [2], [3], [4], [5], [6], [7], [0, 6], [2]]):
        Y_train[i, cols] = 1
    X_val = [
        "Delegates in c#",
        "malloc in c",
        "java threads",
        "javascript events",
        "sql group by",
        "mysql replication",
        ".net garbage collector",
        "ruby-on-rails migrations",
    ]
    Y_val = np.eye(len(LABELS), dtype=np.int8)
    return X_train, Y_train, X_val, Y_val


def _fitted(context: ModelContext, params: dict | None = None) -> NaiveModel:
    model = NaiveModel(LABELS, params or PARAMS, seed=0, context=context)
    return model.fit(*_data())


# --- contract ----------------------------------------------------------------------------------


def test_naive_model_honours_the_tag_model_contract(context):
    model = _fitted(context)
    assert isinstance(model, TagModel)
    assert model.name == "naive"
    scores = model.predict_proba(["anything at all", "java"])
    assert scores.shape == (2, len(LABELS))
    assert ((scores >= 0) & (scores <= 1)).all()
    assert model.predict_proba([]).shape == (0, len(LABELS))


def test_registry_resolves_naive_to_naive_model():
    assert get_model_class("naive") is NaiveModel


def test_naive_module_never_loads_the_config():
    assert "load_config" not in vars(naive)


# --- context guard rails -----------------------------------------------------------------------


def test_fit_without_context_raises_a_value_error_naming_model_context():
    model = NaiveModel(LABELS, PARAMS, seed=0)
    with pytest.raises(ValueError, match="ModelContext"):
        model.fit(*_data())


def test_save_then_load_without_context_predicts_identically(context, tmp_path):
    model = _fitted(context)
    titles = ["c# generics", "nothing relevant", "mysql and sql", "ruby on rails app", ""]
    model.save(tmp_path / "naive")

    reloaded = NaiveModel.load(tmp_path / "naive")

    assert reloaded.context is None
    assert reloaded.labels == LABELS
    assert np.allclose(reloaded.predict_proba(titles), model.predict_proba(titles), atol=1e-6)
    assert np.array_equal(reloaded.thresholds, model.thresholds)
    assert np.array_equal(predict_tags(reloaded, titles), predict_tags(model, titles))


# --- training ----------------------------------------------------------------------------------


def test_thresholds_come_from_the_context_grid_or_default(context):
    model = _fitted(context)
    allowed = set(context.threshold_grid) | {context.default_threshold}
    assert model.thresholds.shape == (len(LABELS),)
    assert set(model.thresholds.tolist()) <= allowed


def test_tag_without_positive_in_val_gets_the_default_threshold(context):
    X_train, Y_train, X_val, Y_val = _data()
    Y_val[:, 7] = 0
    model = NaiveModel(LABELS, PARAMS, seed=0, context=context).fit(X_train, Y_train, X_val, Y_val)
    assert model.thresholds[7] == context.default_threshold


def test_scores_are_train_frequencies_without_keyword(context):
    model = _fitted(context)
    # 10 Train questions: c# appears twice, java twice, every other tag once
    expected = np.array([0.2, 0.1, 0.2, 0.1, 0.1, 0.1, 0.2, 0.1])
    assert np.allclose(model.predict_proba(["unrelated title"])[0], expected)


def test_keyword_rule_disabled_gives_priors_only(context):
    model = _fitted(context, {"keyword_rule": False, "keyword_score": 1.0})
    scores = model.predict_proba(["c# java mysql"])
    assert np.allclose(scores[0], model.predict_proba(["unrelated"])[0])


def test_missing_params_are_rejected_with_an_explicit_message():
    with pytest.raises(ValueError, match="keyword_score"):
        NaiveModel(LABELS, {"keyword_rule": True}, seed=0)


def test_keyword_score_comes_from_params(context):
    model = _fitted(context, {"keyword_rule": True, "keyword_score": 0.8})
    assert model.predict_proba(["java"])[0, LABELS.index("java")] == pytest.approx(0.8)


# --- keyword detection respects # + . - ---------------------------------------------------------


def _detected(model: NaiveModel, title: str) -> set[str]:
    scores = model.predict_proba([title])[0]
    return {tag for tag, score in zip(LABELS, scores, strict=True) if score == 1.0}


@pytest.mark.parametrize(
    ("title", "present", "absent"),
    [
        ("Events in C#", {"c#"}, {"c"}),
        ("Pointers in C", {"c"}, {"c#"}),
        ("Learning objective-c", set(), {"c"}),
        ("Java or JavaScript?", {"java", "javascript"}, set()),
        ("Closures in javascript", {"javascript"}, {"java"}),
        ("mysql replication lag", {"mysql"}, {"sql"}),
        ("Plain SQL query", {"sql"}, {"mysql"}),
        ("asp.net page lifecycle", set(), {".net"}),
        ("What is .NET?", {".net"}, set()),
        ("Testing in Ruby on Rails", {"ruby-on-rails"}, set()),
        ("ruby-on-rails, again", {"ruby-on-rails"}, set()),
        ("Is it C.", {"c"}, set()),
    ],
)
def test_keyword_detection_respects_punctuated_tags(context, title, present, absent):
    detected = _detected(_fitted(context), title)
    assert present <= detected
    assert not absent & detected


# --- end to end through the registry ------------------------------------------------------------


def test_train_model_trains_naive_through_the_registry(tmp_project):
    build_dataset(tmp_project)
    meta = train_model("naive", tmp_project)
    model_dir = tmp_project.paths.models_dir / "naive"
    assert (model_dir / "labels_thresholds.json").exists()
    saved = json.loads((model_dir / "naive.json").read_text(encoding="utf-8"))
    assert saved["params"] == tmp_project.models["naive"]
    assert 0.0 <= meta["val"]["classification"]["micro_f1"] <= 1.0


# --- limits and errors (added by QA) -------------------------------------------------------------


@pytest.mark.parametrize("title", ["", "!!! ??? ...", "   ", "Ünïcödé 日本語 ☕"])
def test_titles_without_any_tag_name_score_the_train_priors(context, title):
    model = _fitted(context)
    expected = np.array([0.2, 0.1, 0.2, 0.1, 0.1, 0.1, 0.2, 0.1])
    assert np.allclose(model.predict_proba([title])[0], expected)


def test_save_before_fit_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="fitted"):
        NaiveModel(LABELS, PARAMS, seed=0).save(tmp_path / "naive")


def test_load_rejects_inconsistent_labels_thresholds_file(context, tmp_path):
    _fitted(context).save(tmp_path / "naive")
    lt_path = tmp_path / "naive" / "labels_thresholds.json"
    payload = json.loads(lt_path.read_text(encoding="utf-8"))
    payload["thresholds"] = payload["thresholds"][:-1]
    lt_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Inconsistent"):
        NaiveModel.load(tmp_path / "naive")
