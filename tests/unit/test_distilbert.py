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
