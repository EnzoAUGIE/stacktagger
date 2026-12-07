"""DistilBERT (M2) edge cases: invalid params, unfitted use, Val without positives, pos_weight,
corrupted artefacts and the end-to-end ``train_model`` path (Train and Val only)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from stacktagger.models import distilbert
from stacktagger.models.distilbert import DistilBertModel, _validate_params

LABELS = ["python", "java", "sql"]


@pytest.fixture
def params(real_config) -> dict:
    return dict(real_config.models["distilbert"])


# --- Fast: no torch needed --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("pretrained", ""),
        ("device", ""),
        ("pretrained", None),
        ("warmup_ratio", -0.1),
        ("learning_rate", True),
        ("seeds", [42, True]),
        ("seeds", 42),
        ("eval_batch_size", -1),
        ("early_stopping_patience", 1.5),
    ],
)
def test_validate_params_rejects_more_invalid_values_naming_the_key(params, key, value):
    params[key] = value
    with pytest.raises(ValueError, match=key):
        _validate_params(params)


def test_predict_proba_before_fit_raises_a_clear_error(params):
    model = DistilBertModel(LABELS, params, 42)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict_proba(["python list sort"])


def test_save_before_fit_raises_and_writes_nothing(params, tmp_path):
    model = DistilBertModel(LABELS, params, 42)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.save(tmp_path / "distilbert")
    assert not (tmp_path / "distilbert").exists()


def test_fit_without_context_fails_before_touching_the_data(params):
    # The guard must come first: even inconsistent inputs report the missing context.
    model = DistilBertModel(LABELS, params, 42)
    with pytest.raises(ValueError, match="ModelContext"):
        model.fit([], np.zeros((0, 1)), ["x"], np.zeros((3, 7)))


# --- Slow: tiny backbone, offline -------------------------------------------------------------


@pytest.fixture
def tiny_backbone(monkeypatch):
    """Replace the 66M-parameter backbone by a 1-layer DistilBERT (cached tokenizer, offline)."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    def load_tiny(pretrained: str, n_labels: int):
        tokenizer = transformers.AutoTokenizer.from_pretrained(pretrained)
        config = transformers.DistilBertConfig(
            vocab_size=tokenizer.vocab_size,
            n_layers=1,
            n_heads=2,
            dim=32,
            hidden_dim=64,
            num_labels=n_labels,
            problem_type="multi_label_classification",
        )
        return tokenizer, transformers.DistilBertForSequenceClassification(config)

    monkeypatch.setattr(distilbert, "_load_backbone", load_tiny)


@pytest.fixture
def context(tmp_project):
    from stacktagger.models.context import ModelContext

    return ModelContext.from_config(tmp_project)


@pytest.fixture
def slow_params(params) -> dict:
    return {**params, "max_epochs": 1, "seeds": [42], "batch_size": 8, "device": "cpu"}


def _data(n: int, offset: int = 0) -> tuple[list[str], np.ndarray]:
    titles, rows = [], []
    for i in range(offset, offset + n):
        row = np.zeros(len(LABELS), dtype=np.int8)
        row[i % len(LABELS)] = 1
        titles.append(f"question {i} about {LABELS[i % len(LABELS)]}")
        rows.append(row)
    return titles, np.array(rows)


@pytest.mark.slow
def test_val_without_positives_stops_early_and_uses_the_default_threshold(
    tiny_backbone, slow_params, context
):
    # Val has no positive at all: micro-F1 is 0 at every epoch, so with patience 1 the second
    # epoch is not a strict improvement and training stops there, keeping epoch 1.
    params = {**slow_params, "max_epochs": 5, "early_stopping_patience": 1}
    X_train, Y_train = _data(24)
    X_val, _ = _data(9, offset=100)
    Y_val = np.zeros((len(X_val), len(LABELS)), dtype=np.int8)

    model = DistilBertModel(LABELS, params, 42, context=context)
    model.fit(X_train, Y_train, X_val, Y_val)

    assert [e["epoch"] for e in model.history] == [1, 2]
    assert model.seed_results["per_seed"][0]["best_epoch"] == 1
    assert model.thresholds.tolist() == [context.default_threshold] * len(LABELS)


@pytest.mark.slow
def test_pos_weight_with_a_tag_absent_from_train_still_trains_and_predicts(
    tiny_backbone, slow_params, context
):
    params = {**slow_params, "use_pos_weight": True}
    X_train, Y_train = _data(24)
    Y_train[:, 2] = 0  # 'sql' has no positive in Train: its pos_weight must stay finite
    X_val, Y_val = _data(9, offset=100)

    model = DistilBertModel(LABELS, params, 42, context=context)
    model.fit(X_train, Y_train, X_val, Y_val)

    assert np.isfinite(model.history[0]["train_loss"])
    texts = ["Comment trier une liste en Python ? éàü 日本語 🐍", "c# .net " * 200, "   "]
    scores = model.predict_proba(texts)
    assert scores.shape == (3, len(LABELS))
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()


@pytest.mark.slow
def test_load_rejects_inconsistent_labels_thresholds(tiny_backbone, slow_params, context, tmp_path):
    X_train, Y_train = _data(24)
    X_val, Y_val = _data(9, offset=100)
    model = DistilBertModel(LABELS, slow_params, 42, context=context)
    model.fit(X_train, Y_train, X_val, Y_val)
    model.save(tmp_path / "m")

    path = tmp_path / "m" / "labels_thresholds.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["thresholds"] = payload["thresholds"][:-1]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="labels_thresholds"):
        DistilBertModel.load(tmp_path / "m")


@pytest.mark.slow
def test_train_model_end_to_end_reads_only_train_and_val(tiny_backbone, tmp_project, monkeypatch):
    from stacktagger import train as train_module
    from stacktagger.data.make_dataset import build_dataset

    build_dataset(tmp_project)
    small = {
        **tmp_project.models["distilbert"],
        "max_epochs": 1,
        "seeds": [42],
        "batch_size": 16,
        "device": "cpu",
    }
    cfg = tmp_project.model_copy(update={"models": {**tmp_project.models, "distilbert": small}})

    requested: list[str] = []
    real = train_module.load_split

    def spy(c, name):
        requested.append(name)
        return real(c, name)

    monkeypatch.setattr(train_module, "load_split", spy)
    meta = train_module.train_model("distilbert", cfg)

    assert sorted(requested) == ["train", "val"]
    model_dir = cfg.paths.models_dir / "distilbert"
    on_disk = json.loads((model_dir / "train_meta.json").read_text(encoding="utf-8"))
    assert on_disk == meta
    assert on_disk["train_device"] == "cpu"
    assert 0.0 <= on_disk["val"]["classification"]["micro_f1"] <= 1.0
    for name in ("seeds.json", "history.json", "distilbert.json", "labels_thresholds.json"):
        assert (model_dir / name).is_file()
    reloaded = DistilBertModel.load(model_dir)
    assert reloaded.context is None
    saved = json.loads((model_dir / "labels_thresholds.json").read_text(encoding="utf-8"))
    assert reloaded.labels == saved["labels"]


@pytest.mark.slow
def test_fit_raises_a_clear_error_when_no_epoch_gives_a_finite_val_micro_f1(
    tiny_backbone, slow_params, context, monkeypatch
):
    # A NaN Val micro-F1 never beats the initial -inf, so no epoch is kept as the best one.
    def nan_metrics(*args, **kwargs):
        return {"micro_f1": float("nan")}

    monkeypatch.setattr(distilbert, "classification_metrics", nan_metrics)
    params = {**slow_params, "max_epochs": 2, "early_stopping_patience": 5}
    X_train, Y_train = _data(24)
    X_val, Y_val = _data(9, offset=100)

    model = DistilBertModel(LABELS, params, 42, context=context)
    with pytest.raises(RuntimeError, match=r"seed 42.*2 epoch.*\[nan, nan\]"):
        model.fit(X_train, Y_train, X_val, Y_val)


@pytest.mark.slow
def test_save_writes_safetensors_and_load_refuses_pickled_weights(
    tiny_backbone, slow_params, context, tmp_path
):
    # load must never route weights through torch.load: a pickled .bin alone is rejected.
    import torch
    from safetensors.torch import load_file

    X_train, Y_train = _data(24)
    X_val, Y_val = _data(9, offset=100)
    model = DistilBertModel(LABELS, slow_params, 42, context=context)
    model.fit(X_train, Y_train, X_val, Y_val)
    model.save(tmp_path / "m")

    hf_dir = tmp_path / "m" / "hf"
    assert (hf_dir / "model.safetensors").is_file()
    assert not (hf_dir / "pytorch_model.bin").exists()

    weights = load_file(hf_dir / "model.safetensors")
    torch.save(weights, hf_dir / "pytorch_model.bin")
    (hf_dir / "model.safetensors").unlink()

    with pytest.raises(OSError):
        DistilBertModel.load(tmp_path / "m")
