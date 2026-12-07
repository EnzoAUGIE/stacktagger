"""Non-regression of M1 on the real Split: Val micro-F1 >= ``regression.min_val_micro_f1``.

The real dataset and Split are rebuilt from the versioned CSV under ``tmp_path`` (same config,
same seed). Trains on Train, tunes on Val, never reads Test and never writes to ``models/``.
Run with ``uv run pytest -q -m regression`` (CI job ``regression``); also selected by ``-m slow``.
Needs neither the ``dl`` extra nor any Hugging Face download.
"""

from __future__ import annotations

import pytest

from stacktagger.config import load_config
from stacktagger.data.load import load_split
from stacktagger.data.make_dataset import build_dataset
from stacktagger.metrics import apply_thresholds, classification_metrics
from stacktagger.models.registry import create_model


@pytest.mark.slow
@pytest.mark.regression
def test_tfidf_linear_val_micro_f1_stays_above_the_regression_floor(tmp_path):
    cfg = load_config()
    processed = cfg.paths.model_copy(
        update={
            "dataset": tmp_path / "dataset.parquet",
            "labels": tmp_path / "labels.json",
            "splits": tmp_path / "splits.json",
            "models_dir": tmp_path / "models",
        }
    )
    cfg = cfg.model_copy(update={"paths": processed})
    build_dataset(cfg)
    train, val = load_split(cfg, "train"), load_split(cfg, "val")
    model = create_model("tfidf_linear", cfg, train.labels)

    model.fit(train.titles, train.Y, val.titles, val.Y)

    predicted = apply_thresholds(model.predict_proba(val.titles), model.thresholds)
    micro_f1 = classification_metrics(val.Y, predicted, val.labels)["micro_f1"]
    assert micro_f1 >= cfg.regression.min_val_micro_f1
