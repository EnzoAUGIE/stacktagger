"""T10 ``TaggingService``: startup loading, Degraded mode, Suggestions and models info.

Seam: ``TaggingService`` (``from_config`` with an injected loader, or its constructor).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from stacktagger.api.dependencies import (
    ModelNotLoadedError,
    ServingConfig,
    SimilarityUnavailableError,
    TaggingService,
)
from stacktagger.api.uploads import PayloadTooLargeError, UploadLimits
from stacktagger.data.make_dataset import build_dataset
from stacktagger.metrics import apply_thresholds
from stacktagger.models.registry import ModelUnavailableError, UnknownModelError
from stacktagger.search.similarity import INDEX_META_FILE, SimilarityIndex
from stacktagger.train import train_model
from tests.fixtures.fake_encoder import FakeEncoder
from tests.fixtures.fake_models import ConstantModel, KeywordModel

LABELS = ["c#", "python", "jquery", "java", "php", "sql", "c"]
TITLE = "How to call a python script from c#"
LIMITS = UploadLimits(max_bytes=2_000_000, max_titles=1000)


def _keyword() -> KeywordModel:
    model = KeywordModel(LABELS, {}, 0)
    model.thresholds = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 2.0])  # "c" never above
    return model


def _constant() -> ConstantModel:
    model = ConstantModel(LABELS, {}, 0)
    model.frequencies = np.array([0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01])
    model.thresholds = np.full(len(LABELS), 0.25)
    return model


def _serving(models: list[str], default: str = "minilm_linear", **kw) -> ServingConfig:
    base = {"similarity": True, "host": "127.0.0.1", "port": 8000, "log_level": "INFO"}
    base |= {"max_upload_bytes": 2_000_000, "max_batch_titles": 1000, "batch_chunk_size": 64}
    return ServingConfig(models=models, default_model=default, **{**base, **kw})


def _service(tmp_path: Path, models: dict, unavailable: dict | None = None, **kw):
    return TaggingService(
        models,
        unavailable or {},
        default_model=kw.pop("default_model", "minilm_linear"),
        served=kw.pop("served", [*models, *(unavailable or {})]),
        index=kw.pop("index", None),
        models_dir=tmp_path / "models",
        metrics_dir=tmp_path / "reports" / "metrics",
        default_k=kw.pop("default_k", 5),
        limits=kw.pop("limits", LIMITS),
        similarity_enabled=kw.pop("similarity_enabled", True),
    )


# --- startup loading and Degraded mode -----------------------------------------------------------


def test_missing_or_unavailable_models_are_reported_and_the_service_starts(tmp_project):
    def loader(name, cfg):
        if name == "distilbert":
            raise ModelUnavailableError("needs `uv sync --extra dl`")
        if name == "naive":
            raise FileNotFoundError("models/naive not found")
        return {"minilm_linear": _keyword(), "tfidf_linear": _constant()}[name]

    serving = _serving(["minilm_linear", "tfidf_linear", "distilbert", "naive"], similarity=False)
    service = TaggingService.from_config(tmp_project, serving, loader=loader)

    health = service.health()
    assert health.status == "degraded"
    assert health.models_loaded == ["minilm_linear", "tfidf_linear"]
    assert set(health.models_unavailable) == {"distilbert", "naive"}
    assert health.models_unavailable == {
        "distilbert": "dépendance manquante (extra dl)",
        "naive": "artefact introuvable",
    }


def test_any_loading_error_puts_the_model_in_degraded_mode(tmp_project, caplog):
    def loader(name, cfg):
        raise RuntimeError("corrupted artefact")

    service = TaggingService.from_config(
        tmp_project, _serving(["minilm_linear"], similarity=False), loader=loader
    )
    assert service.health().models_unavailable == {"minilm_linear": "échec du chargement"}
    assert "RuntimeError: corrupted artefact" in caplog.text


def test_real_loader_serves_a_trained_naive_model_without_distilbert(tmp_project):
    build_dataset(tmp_project)
    train_model("naive", tmp_project)

    serving = _serving(["naive", "distilbert"], default="naive", similarity=False)
    service = TaggingService.from_config(tmp_project, serving)

    health = service.health()
    assert health.models_loaded == ["naive"]
    assert list(health.models_unavailable) == ["distilbert"]
    assert service.suggest(TITLE, None, 3).model == "naive"


def test_similarity_index_is_loaded_with_the_minilm_encoder(tmp_project, tmp_path):
    encoder = FakeEncoder()
    minilm = _keyword()
    minilm.encoder = encoder
    minilm.params = {"encoder": tmp_project.models["minilm_linear"]["encoder"]}
    titles = ["django list", "jquery loop", "malloc error"]
    SimilarityIndex(
        encoder.encode(titles),
        [1, 2, 3],
        titles,
        [("python",)] * 3,
        encoder=encoder,
        encoder_name=minilm.params["encoder"],
    ).save(tmp_project.paths.similarity_index)

    service = TaggingService.from_config(
        tmp_project, _serving(["minilm_linear"]), loader=lambda name, cfg: minilm
    )

    assert service.health().similarity_available is True
    assert service.health().status == "ok"
    assert service.similar("django list", None).results[0].post_id == 1


def test_index_built_with_another_encoder_is_not_served(tmp_project, caplog):
    encoder = FakeEncoder()
    minilm = _keyword()
    minilm.encoder = encoder
    minilm.params = {"encoder": "some/other-encoder"}
    SimilarityIndex(
        np.eye(2),
        [1, 2],
        ["a b c", "d e f"],
        [("x",), ("y",)],
        encoder=encoder,
        encoder_name="sentence-transformers/all-MiniLM-L6-v2",
    ).save(tmp_project.paths.similarity_index)

    service = TaggingService.from_config(
        tmp_project, _serving(["minilm_linear"]), loader=lambda name, cfg: minilm
    )

    assert service.health().similarity_available is False
    assert service.health().status == "degraded"
    with pytest.raises(SimilarityUnavailableError, match="autre encodeur"):
        service.similar("a b c", 1)
    assert "some/other-encoder" in caplog.text


def test_a_corrupted_index_is_not_served_and_its_path_stays_in_the_logs(tmp_project, caplog):
    minilm = _keyword()
    minilm.encoder = FakeEncoder()
    minilm.params = {"encoder": "fake"}
    path = tmp_project.paths.similarity_index
    path.mkdir(parents=True)
    (path / INDEX_META_FILE).write_text("{not json", encoding="utf-8")

    service = TaggingService.from_config(
        tmp_project, _serving(["minilm_linear"]), loader=lambda name, cfg: minilm
    )

    assert service.health().similarity_available is False
    with pytest.raises(SimilarityUnavailableError) as excinfo:
        service.similar("a b c", 1)
    assert str(excinfo.value).endswith("index de similarité indisponible")
    assert str(path) not in str(excinfo.value)
    assert str(path) in caplog.text


def test_without_minilm_linear_similarity_is_unavailable(tmp_project):
    service = TaggingService.from_config(
        tmp_project,
        _serving(["tfidf_linear"], default="tfidf_linear"),
        loader=lambda name, cfg: _constant(),
    )
    assert service.health().similarity_available is False
    with pytest.raises(SimilarityUnavailableError, match="minilm_linear"):
        service.similar("django list", None)


# --- Suggestion -----------------------------------------------------------------------------------


def test_suggest_returns_top_k_tags_by_decreasing_score(tmp_path):
    service = _service(tmp_path, {"minilm_linear": _constant()})
    response = service.suggest(TITLE, "minilm_linear", 3)
    assert response.model == "minilm_linear"
    assert [t.tag for t in response.tags] == ["c#", "python", "jquery"]
    assert [t.score for t in response.tags] == pytest.approx([0.4, 0.3, 0.2])
    assert response.latency_ms >= 0


def test_above_threshold_follows_apply_thresholds(tmp_path):
    model = _keyword()
    service = _service(tmp_path, {"minilm_linear": model})
    response = service.suggest(TITLE, None, len(LABELS))
    expected = apply_thresholds(model.predict_proba([TITLE]), model.thresholds)[0]
    by_tag = {t.tag: t.above_threshold for t in response.tags}
    assert by_tag == {tag: bool(e) for tag, e in zip(LABELS, expected, strict=True)}
    assert by_tag["c"] is False  # score 1.0 but threshold 2.0


def test_suggestion_is_never_empty_even_with_no_tag_above_its_threshold(tmp_path):
    model = _constant()
    model.thresholds = np.full(len(LABELS), 0.99)
    response = _service(tmp_path, {"minilm_linear": model}).suggest("nothing", None, 5)
    assert len(response.tags) == 5
    assert not any(t.above_threshold for t in response.tags)


def test_top_k_larger_than_the_label_space_is_bounded(tmp_path):
    response = _service(tmp_path, {"minilm_linear": _constant()}).suggest(TITLE, None, 100)
    assert len(response.tags) == len(LABELS)


def test_default_model_falls_back_to_the_first_loaded_model(tmp_path):
    service = _service(
        tmp_path,
        {"tfidf_linear": _constant(), "naive": _keyword()},
        {"minilm_linear": "not trained"},
        served=["minilm_linear", "tfidf_linear", "distilbert", "naive"],
    )
    assert service.suggest(TITLE, None, 3).model == "tfidf_linear"


def test_unknown_model_lists_the_valid_names(tmp_path):
    service = _service(tmp_path, {"minilm_linear": _constant()})
    with pytest.raises(UnknownModelError, match="tfidf_linear"):
        service.suggest(TITLE, "gpt", 3)


def test_declared_but_unloaded_model_raises_model_not_loaded(tmp_path):
    service = _service(tmp_path, {"minilm_linear": _constant()}, {"distilbert": "no dl extra"})
    with pytest.raises(ModelNotLoadedError, match="no dl extra"):
        service.suggest(TITLE, "distilbert", 3)


def test_registry_model_not_enabled_in_serving_yaml_is_unknown_to_the_service(tmp_path):
    service = _service(tmp_path, {"minilm_linear": _constant()}, served=["minilm_linear"])
    with pytest.raises(UnknownModelError, match="distilbert"):
        service.suggest(TITLE, "distilbert", 3)


def test_no_model_loaded_at_all_raises_model_not_loaded(tmp_path):
    service = _service(tmp_path, {}, {"minilm_linear": "not trained"})
    with pytest.raises(ModelNotLoadedError):
        service.suggest(TITLE, None, 3)


def test_compare_returns_one_suggestion_per_loaded_model(tmp_path):
    service = _service(
        tmp_path,
        {"minilm_linear": _keyword(), "tfidf_linear": _constant()},
        {"distilbert": "absent"},
    )
    response = service.compare(TITLE, 2)
    assert [p.model for p in response.predictions] == ["minilm_linear", "tfidf_linear"]
    assert all(len(p.tags) == 2 for p in response.predictions)


def test_similar_without_index_raises_similarity_unavailable(tmp_path):
    with pytest.raises(SimilarityUnavailableError):
        _service(tmp_path, {"minilm_linear": _constant()}).similar("django list", 3)


def test_similar_uses_the_default_k(tmp_path):
    index = SimilarityIndex(
        np.eye(10),
        list(range(10)),
        [f"t{i}" for i in range(10)],
        [("x",)] * 10,
        encoder=FakeEncoder(),
        encoder_name="fake",
    )
    service = _service(tmp_path, {"minilm_linear": _constant()}, index=index, default_k=4)
    assert len(service.similar("t1", None).results) == 4
    assert len(service.similar("t1", 2).results) == 2


# --- models info ----------------------------------------------------------------------------------


def _metrics_json() -> dict:
    return {
        "classification": {"micro_f1": 0.61, "macro_f1": 0.55},
        "ranking": {"precision_at_1": 0.7, "recall_at_3": 0.8},
        "ops": {"latency_ms": {"single": {"p50": 1.5, "p95": 2.0}}},
    }


def test_models_info_reads_version_size_and_test_metrics(tmp_path):
    model_dir = tmp_path / "models" / "minilm_linear"
    model_dir.mkdir(parents=True)
    (model_dir / "train_meta.json").write_text(
        json.dumps({"trained_at": "2026-12-07T10:00:00+00:00"}), encoding="utf-8"
    )
    (model_dir / "weights.bin").write_bytes(b"\0" * 500_000)
    metrics_dir = tmp_path / "reports" / "metrics"
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "minilm_linear.json").write_text(json.dumps(_metrics_json()), encoding="utf-8")

    service = _service(tmp_path, {"minilm_linear": _constant()}, {"distilbert": "absent"})
    info = {m.name: m for m in service.models_info()}

    minilm = info["minilm_linear"]
    assert minilm.loaded is True
    assert minilm.version == "2026-12-07T10:00:00+00:00"
    assert minilm.size_mb == pytest.approx(0.5, abs=0.01)
    assert minilm.test_metrics == {
        "micro_f1": 0.61,
        "macro_f1": 0.55,
        "precision_at_1": 0.7,
        "recall_at_3": 0.8,
        "latency_p50_ms": 1.5,
    }
    distilbert = info["distilbert"]
    assert distilbert.loaded is False
    assert distilbert.version is None
    assert distilbert.size_mb is None
    assert distilbert.test_metrics is None


def test_models_info_size_excludes_the_training_checkpoints(tmp_path):
    model_dir = tmp_path / "models" / "distilbert"
    (model_dir / "checkpoints" / "seed-42").mkdir(parents=True)
    (model_dir / "weights.bin").write_bytes(b"\0" * 500_000)
    (model_dir / "checkpoints" / "seed-42" / "e0001.last.safetensors").write_bytes(b"\0" * 900_000)

    service = _service(tmp_path, {"distilbert": _constant()}, default_model="distilbert")
    service.checkpoints_dir = model_dir / "checkpoints"

    assert service.models_info()[0].size_mb == pytest.approx(0.5, abs=0.01)


# --- suggest_batch (T22) ---------------------------------------------------------------

BATCH_TITLES = [
    "How to call a python script from c#",
    "java stream filter",
    "php and sql join",
    "nothing relevant here at all",
]


class CountingModel(KeywordModel):
    """KeywordModel that records the size of every ``predict_proba`` call."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.calls: list[int] = []

    def predict_proba(self, texts):
        self.calls.append(len(texts))
        return super().predict_proba(texts)


def _counting() -> CountingModel:
    model = CountingModel(LABELS, {}, 0)
    model.thresholds = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 2.0])
    return model


def test_suggest_batch_calls_predict_proba_once_for_all_the_titles(tmp_path):
    model = _counting()
    service = _service(tmp_path, {"minilm_linear": model})
    service.suggest_batch(BATCH_TITLES, None, 3, source="json")
    assert model.calls == [len(BATCH_TITLES)]


def test_suggest_batch_gives_each_title_the_suggestion_of_suggest(tmp_path):
    service = _service(tmp_path, {"minilm_linear": _counting()})
    batch = service.suggest_batch(BATCH_TITLES, "minilm_linear", 4, source="file")
    assert batch.model == "minilm_linear" and batch.n_titles == 4
    assert [p.index for p in batch.predictions] == [0, 1, 2, 3]
    assert [p.title for p in batch.predictions] == BATCH_TITLES
    for prediction in batch.predictions:
        alone = service.suggest(prediction.title, "minilm_linear", 4)
        assert prediction.tags == alone.tags
    assert batch.latency_ms >= 0


def test_suggest_batch_ranks_ties_in_label_order_like_suggest(tmp_path):
    constant = _constant()
    service = _service(tmp_path, {"minilm_linear": constant})
    batch = service.suggest_batch(["abc", "def"], None, 7, source="json")
    alone = service.suggest("abc", None, 7)
    assert [t.tag for t in batch.predictions[1].tags] == [t.tag for t in alone.tags]


def test_suggest_batch_resolves_models_like_suggest(tmp_path):
    service = _service(
        tmp_path,
        {"minilm_linear": _constant()},
        {"distilbert": "absent"},
        served=["minilm_linear", "distilbert"],
    )
    with pytest.raises(ModelNotLoadedError):
        service.suggest_batch(["abc"], "distilbert", 3, source="json")
    with pytest.raises(UnknownModelError):
        service.suggest_batch(["abc"], "nope", 3, source="json")


def test_suggest_batch_refuses_more_titles_than_the_limit_before_predicting(tmp_path):
    model = _counting()
    service = _service(
        tmp_path,
        {"minilm_linear": model},
        limits=UploadLimits(max_bytes=1_000, max_titles=2),
    )
    with pytest.raises(PayloadTooLargeError):
        service.suggest_batch(["abc", "def", "ghi"], None, 3, source="json")
    assert model.calls == []


def test_suggest_batch_logs_counts_only_never_titles_or_tags(tmp_path, caplog):
    service = _service(tmp_path, {"minilm_linear": _counting()})
    with caplog.at_level("INFO", logger="stacktagger.api.dependencies"):
        service.suggest_batch(BATCH_TITLES, None, 3, source="file")
    (record,) = [r for r in caplog.records if getattr(r, "event", "") == "batch_prediction"]
    assert (record.model, record.n_titles, record.source) == ("minilm_linear", 4, "file")
    assert record.latency_ms >= 0
    assert not hasattr(record, "title") and not hasattr(record, "tags")
    for title in BATCH_TITLES:
        assert title not in caplog.text


def test_serving_config_exposes_the_upload_limits():
    serving = _serving(["minilm_linear"], max_upload_bytes=123, max_batch_titles=7)
    assert serving.upload_limits == UploadLimits(max_bytes=123, max_titles=7)


@pytest.mark.parametrize("key", ["max_upload_bytes", "max_batch_titles"])
def test_serving_config_limits_must_be_positive(key):
    with pytest.raises(ValueError, match=key):
        _serving(["minilm_linear"], **{key: 0})


def test_from_config_passes_the_serving_limits_to_the_service(tmp_project):
    serving = _serving(["naive"], default="naive", max_upload_bytes=500, max_batch_titles=3)
    service = TaggingService.from_config(tmp_project, serving, loader=lambda n, c: _constant())
    assert service.limits == UploadLimits(max_bytes=500, max_titles=3)


def test_from_config_hands_the_batch_chunk_size_to_the_service(tmp_project):
    serving = _serving(["naive"], default="naive", batch_chunk_size=5)
    service = TaggingService.from_config(tmp_project, serving, loader=lambda *_: _constant())
    assert service.batch_chunk_size == 5


def test_the_batch_chunk_size_must_be_positive():
    with pytest.raises(ValueError, match="batch_chunk_size"):
        _serving(["naive"], default="naive", batch_chunk_size=0)
