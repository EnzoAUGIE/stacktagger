"""DistilBERT (M2): pure building blocks without torch, training and persistence in ``@slow``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from stacktagger.models import distilbert
from stacktagger.models.distilbert import (
    DistilBertModel,
    EarlyStopping,
    _validate_params,
    aggregate_seeds,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_SOURCE = REPO_ROOT / "src" / "stacktagger" / "models" / "distilbert.py"


@pytest.fixture
def params(real_config) -> dict:
    return dict(real_config.models["distilbert"])


# --- Early stopping ---------------------------------------------------------------------------


def test_early_stopping_stops_after_patience_epochs_without_strict_improvement():
    stopper = EarlyStopping(patience=2)
    # epoch 1 and 2 improve, 3 ties (not strict), 4 is worse -> stop after epoch 4
    assert stopper.update(0.50) is True
    assert stopper.update(0.60) is True
    assert stopper.update(0.60) is True
    assert stopper.update(0.55) is False
    assert stopper.best_epoch == 2
    assert stopper.best_score == 0.60


def test_early_stopping_resets_its_counter_on_improvement():
    stopper = EarlyStopping(patience=2)
    assert [stopper.update(s) for s in (0.4, 0.3, 0.5, 0.45, 0.6)] == [True] * 5
    assert stopper.best_epoch == 5


def test_early_stopping_reports_improvement_of_the_last_update():
    stopper = EarlyStopping(patience=1)
    stopper.update(0.4)
    assert stopper.improved is True
    stopper.update(0.4)
    assert stopper.improved is False


def test_early_stopping_rejects_a_non_positive_patience():
    with pytest.raises(ValueError, match="patience"):
        EarlyStopping(patience=0)


# --- Multi-seed aggregation -------------------------------------------------------------------


def test_aggregate_seeds_gives_mean_and_sample_std_of_val_micro_f1():
    results = [
        {"seed": 42, "val_micro_f1": 0.5},
        {"seed": 43, "val_micro_f1": 0.6},
        {"seed": 44, "val_micro_f1": 0.7},
    ]
    summary = aggregate_seeds(results)
    # worked by hand: mean 0.6, sample std sqrt((0.01 + 0 + 0.01) / 2) = 0.1
    assert summary["mean"] == pytest.approx(0.6)
    assert summary["std"] == pytest.approx(0.1)
    assert summary["per_seed"] == results


def test_aggregate_seeds_with_a_single_seed_has_zero_std():
    summary = aggregate_seeds([{"seed": 42, "val_micro_f1": 0.42}])
    assert summary["mean"] == pytest.approx(0.42)
    assert summary["std"] == 0.0


def test_aggregate_seeds_rejects_an_empty_list():
    with pytest.raises(ValueError, match="seed"):
        aggregate_seeds([])


# --- Parameter validation ---------------------------------------------------------------------


def test_validate_params_accepts_the_real_config(params):
    assert _validate_params(params) == params


def test_validate_params_rejects_a_missing_key(params):
    del params["max_length"]
    with pytest.raises(ValueError, match="max_length"):
        _validate_params(params)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_length", "48"),
        ("batch_size", 0),
        ("learning_rate", "fast"),
        ("use_pos_weight", "yes"),
        ("seeds", []),
        ("seeds", [42, "43"]),
        ("max_epochs", True),
    ],
)
def test_validate_params_rejects_an_invalid_value(params, key, value):
    params[key] = value
    with pytest.raises(ValueError, match=key):
        _validate_params(params)


def test_constructor_validates_params(params):
    del params["seeds"]
    with pytest.raises(ValueError, match="seeds"):
        DistilBertModel(["a", "b"], params, 42)


# --- Context guard and light import -----------------------------------------------------------


def test_fit_without_context_raises_a_value_error_naming_model_context(params):
    model = DistilBertModel(["a", "b"], params, 42)
    Y = np.array([[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="ModelContext"):
        model.fit(["x", "y"], Y, ["x", "y"], Y)


def test_module_imports_and_guards_fit_without_torch_or_transformers():
    # A meta path finder rather than ``sys.modules['torch'] = None``: SciPy (imported by
    # scikit-learn) probes ``sys.modules['torch']`` and crashes on a ``None`` entry.
    code = (
        "import sys\n"
        "class BlockDL:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in {'torch', 'transformers'}:\n"
        "            raise ImportError(f'blocked: {name}')\n"
        "sys.meta_path.insert(0, BlockDL())\n"
        "import numpy as np\n"
        "from stacktagger.config import load_config\n"
        "from stacktagger.models.distilbert import DistilBertModel\n"
        "params = load_config().models['distilbert']\n"
        "model = DistilBertModel(['a', 'b'], params, 42)\n"
        "Y = np.array([[1, 0], [0, 1]])\n"
        "try:\n"
        "    model.fit(['x', 'y'], Y, ['x', 'y'], Y)\n"
        "except ValueError as exc:\n"
        "    assert 'ModelContext' in str(exc)\n"
        "else:\n"
        "    raise SystemExit('fit did not raise')\n"
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT
    )
    assert result.returncode == 0, result.stderr


def test_module_neither_loads_the_config_nor_defines_its_own_threshold_grid():
    source = MODULE_SOURCE.read_text(encoding="utf-8")
    for forbidden in ("load_config", "_threshold_grid", "grid_start"):
        assert forbidden not in source
    assert "load_config" not in vars(distilbert)


# --- MLflow curves ----------------------------------------------------------------------------


def _entry(epoch: int, seed: int = 42) -> dict:
    return {
        "seed": seed,
        "epoch": epoch,
        "train_loss": 1.0 / epoch,
        "val_micro_f1": 0.1 * epoch,
        "train_pass_s": 2.0,
        "epoch_time_s": 2.5,
        "steps": 10,
    }


def test_log_epoch_logs_the_curves_by_seed_with_the_epoch_as_step(tmp_project):
    import mlflow

    from stacktagger.tracking import mlflow_run, tracking_uri

    cfg = tmp_project.model_copy(
        update={"mlflow": tmp_project.mlflow.model_copy(update={"enabled": True})}
    )
    with mlflow_run(cfg, "train-distilbert") as run:
        for epoch in (1, 2, 3):
            distilbert._log_epoch(_entry(epoch))
        distilbert._log_epoch(_entry(1, seed=43))
        run_id = run.info.run_id

    client = mlflow.MlflowClient(tracking_uri=tracking_uri(cfg))
    history = client.get_metric_history(run_id, "seed42.val_micro_f1")
    assert [(m.step, m.value) for m in history] == [(1, 0.1), (2, 0.2), (3, pytest.approx(0.3))]
    assert len(client.get_metric_history(run_id, "seed42.train_loss")) == 3
    assert len(client.get_metric_history(run_id, "seed42.epoch_time_s")) == 3
    assert len(client.get_metric_history(run_id, "seed43.val_micro_f1")) == 1


def test_log_epoch_without_an_active_run_is_a_no_op(tmp_path, monkeypatch):
    import mlflow

    monkeypatch.chdir(tmp_path)  # an implicit run would create ./mlruns here
    assert mlflow.active_run() is None
    distilbert._log_epoch(_entry(1))
    assert mlflow.active_run() is None
    assert not (tmp_path / "mlruns").exists()


# --- Training, prediction and persistence (torch, slow) ---------------------------------------

KEYWORDS = ("python", "java", "sql")
SLOW_LABELS = list(KEYWORDS)


def _synthetic(n: int, offset: int = 0) -> tuple[list[str], np.ndarray]:
    """Titles holding the keyword of their label(s); every label has positives."""
    titles, rows = [], []
    for i in range(offset, offset + n):
        row = np.zeros(len(KEYWORDS), dtype=np.int8)
        row[i % len(KEYWORDS)] = 1
        if i % 4 == 0:
            row[(i + 1) % len(KEYWORDS)] = 1
        words = [k for k, on in zip(KEYWORDS, row, strict=True) if on]
        titles.append(f"how to fix error {i} in my {' and '.join(words)} code")
        rows.append(row)
    return titles, np.array(rows)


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
def slow_params(params) -> dict:
    return {**params, "max_epochs": 1, "seeds": [42], "batch_size": 8, "device": "cpu"}


@pytest.fixture
def context(tmp_project):
    from stacktagger.models.context import ModelContext

    return ModelContext.from_config(tmp_project)


def _fitted(params, context) -> DistilBertModel:
    X_train, Y_train = _synthetic(32)
    X_val, Y_val = _synthetic(12, offset=100)
    model = DistilBertModel(SLOW_LABELS, params, 42, context=context)
    return model.fit(X_train, Y_train, X_val, Y_val)


@pytest.mark.slow
def test_fit_then_predict_proba_honours_the_contract(tiny_backbone, slow_params, context):
    from stacktagger.models.base import TagModel

    model = _fitted(slow_params, context)
    texts = ["python list sort", "java stream", "", "!!!"]
    scores = model.predict_proba(texts)
    assert isinstance(model, TagModel)
    assert scores.shape == (4, len(SLOW_LABELS))
    assert scores.dtype == np.float64
    assert ((scores >= 0) & (scores <= 1)).all()
    assert model.predict_proba([]).shape == (0, len(SLOW_LABELS))
    assert model.device == "cpu"


@pytest.mark.slow
def test_fit_and_predict_on_mps_return_float64_scores(tiny_backbone, slow_params, context):
    # Regression: casting to float64 before leaving the MPS device raised
    # "RuntimeError: Undefined type Double" (MPS has no float64).
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available on this machine")
    model = _fitted({**slow_params, "device": "mps"}, context)
    scores = model.predict_proba(["python list sort", "java stream"])
    assert model.device == "mps"
    assert scores.dtype == np.float64
    assert scores.shape == (2, len(SLOW_LABELS))


@pytest.mark.slow
def test_tuned_thresholds_come_from_the_context_grid(tiny_backbone, slow_params, context):
    model = _fitted(slow_params, context)
    allowed = set(context.threshold_grid) | {context.default_threshold}
    assert model.thresholds.shape == (len(SLOW_LABELS),)
    assert set(model.thresholds.tolist()) <= allowed


@pytest.mark.slow
def test_save_load_round_trip_without_context_predicts_the_same(
    tiny_backbone, slow_params, context, tmp_path
):
    from stacktagger.models.base import predict_tags

    model = _fitted(slow_params, context)
    texts = ["python list sort", "java stream api", "sql join two tables", ""]
    model.save(tmp_path / "distilbert")

    reloaded = DistilBertModel.load(tmp_path / "distilbert")
    assert reloaded.context is None
    assert reloaded.device == "cpu"
    assert reloaded.labels == SLOW_LABELS
    assert np.allclose(reloaded.predict_proba(texts), model.predict_proba(texts), atol=1e-6)
    assert np.array_equal(reloaded.thresholds, model.thresholds)
    assert np.array_equal(predict_tags(reloaded, texts), predict_tags(model, texts))
    for name in ("seeds.json", "history.json", "distilbert.json", "labels_thresholds.json"):
        assert (tmp_path / "distilbert" / name).is_file()


@pytest.mark.slow
def test_history_has_one_entry_per_epoch_and_seed(tiny_backbone, slow_params, context):
    params = {**slow_params, "max_epochs": 2, "early_stopping_patience": 5, "seeds": [42, 43]}
    model = _fitted(params, context)
    assert [(e["seed"], e["epoch"]) for e in model.history] == [(42, 1), (42, 2), (43, 1), (43, 2)]
    for entry in model.history:
        assert entry["epoch_time_s"] > 0
        assert np.isfinite(entry["train_loss"])
        assert 0.0 <= entry["val_micro_f1"] <= 1.0


@pytest.mark.slow
def test_with_two_seeds_the_best_one_is_kept(tiny_backbone, slow_params, context):
    from sklearn.metrics import f1_score

    from stacktagger.models.base import predict_tags

    params = {**slow_params, "seeds": [42, 43]}
    X_val, Y_val = _synthetic(12, offset=100)
    model = _fitted(params, context)

    per_seed = model.seed_results["per_seed"]
    assert [r["seed"] for r in per_seed] == [42, 43]
    best = max(per_seed, key=lambda r: r["val_micro_f1"])
    assert model.best_seed == best["seed"]
    kept_f1 = f1_score(Y_val, predict_tags(model, X_val), average="micro", zero_division=0)
    assert kept_f1 == pytest.approx(best["val_micro_f1"])


# --- EarlyStopping state (checkpoints) ----------------------------------------------------------


def test_early_stopping_state_dict_round_trips_and_continues_identically():
    scores = [0.4, 0.5, 0.45, 0.44, 0.43]
    reference = EarlyStopping(patience=2)
    verdicts = [reference.update(s) for s in scores]

    first = EarlyStopping(patience=2)
    for s in scores[:3]:
        first.update(s)
    restored = EarlyStopping(patience=2)
    restored.load_state_dict(first.state_dict())
    assert [*[True] * 3, *[restored.update(s) for s in scores[3:]]] == verdicts
    assert (restored.best_epoch, restored.best_score) == (2, 0.5)


def test_early_stopping_state_is_json_serialisable():
    import json

    stopper = EarlyStopping(patience=2)
    assert json.loads(json.dumps(stopper.state_dict()))["bad_epochs"] == 0
    stopper.update(0.3)
    assert json.loads(json.dumps(stopper.state_dict())) == {
        "best_score": 0.3,
        "best_epoch": 1,
        "bad_epochs": 0,
        "epoch": 1,
    }


def test_resume_without_a_checkpoints_directory_raises_a_value_error(params, real_config):
    import dataclasses

    from stacktagger.models.context import ModelContext

    context = dataclasses.replace(ModelContext.from_config(real_config), checkpoints_dir=None)
    model = DistilBertModel(["a"], params, 42, context=context)
    with pytest.raises(ValueError, match="checkpoints"):
        model.fit(["x"], np.zeros((1, 1)), ["y"], np.zeros((1, 1)), resume=True)


def test_distilbert_declares_resume_support():
    assert DistilBertModel.supports_resume is True
