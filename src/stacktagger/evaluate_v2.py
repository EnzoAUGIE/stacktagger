"""Single opening of the v2 recent Test (``make evaluate-v2``).

Run once, at the very end, as ``python -m stacktagger.evaluate_v2`` with
``STACKTAGGER_CONFIG=configs/config_v2.yaml``. For each of the four models it writes three files
in ``reports/v2/metrics/``:

* ``<m>.json``: the v2 model on the labelled questions of the recent Test (``split: test_recent``);
* ``<m>_v1_on_test_recent.json``: the v1 model on **the same** questions, in the same opening;
* ``<m>_test_v1.json``: the v2 model on the v1 Test (informative, already consulted).

The metrics of the recent Test are computed on its labelled questions only. The Negatives of the
Test (questions without any label of the space) give the out-of-space false-positive rate, in
``extra.out_of_space_test``, for v1 and v2 on the same questions. The Negatives come from the split
file: the recent CSV is never read here. There is no ``--force``: a second run is refused.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from stacktagger.config import Config, load_base_config, load_config, set_global_seed, setup_logging
from stacktagger.data.load import SplitData, load_split
from stacktagger.evaluate import evaluate_model, write_metrics
from stacktagger.metrics import (
    apply_thresholds,
    bootstrap_rate_ci,
    labelled_mask,
    out_of_space_metrics,
)
from stacktagger.models.base import TagModel
from stacktagger.models.registry import (
    ModelUnavailableError,
    UnknownModelError,
    available_models,
    load_model,
)
from stacktagger.tracking import log_metrics, log_split_metrics, mlflow_run

logger = logging.getLogger(__name__)

TEST_RECENT = "test_recent"
TEST_V1 = "test_v1"
INFORMATIVE_NOTE = "informatif, déjà consulté"


class TestAlreadyOpenedError(RuntimeError):
    """An output file already exists: the recent Test has been opened (single opening)."""

    __test__ = False  # not a pytest class, despite its name


def output_paths(cfg: Config, name: str) -> tuple[Path, Path, Path]:
    """``(v2 on test_recent, v1 on test_recent, v2 on Test v1)`` files of model ``name``."""
    out = cfg.paths.metrics_dir
    return (
        out / f"{name}.json",
        out / f"{name}_v1_on_test_recent.json",
        out / f"{name}_test_v1.json",
    )


def _subset(data: SplitData, mask: np.ndarray) -> SplitData:
    return SplitData(
        post_ids=data.post_ids[mask],
        titles=[title for title, keep in zip(data.titles, mask, strict=True) if keep],
        Y=data.Y[mask],
        labels=data.labels,
    )


def _ids_sha256(post_ids: np.ndarray) -> str:
    return hashlib.sha256("\n".join(sorted(str(i) for i in post_ids)).encode("utf-8")).hexdigest()


def _recent_extra(
    model: TagModel,
    result: dict[str, Any],
    labelled: SplitData,
    negatives: SplitData,
    cfg: Config,
    generation: str,
) -> dict[str, Any]:
    """Extra block of a ``test_recent`` file: composition, macro-F1 readings, Negatives rate."""
    support = labelled.Y.sum(axis=0)
    per_tag = result["classification"]["per_tag_f1"]
    present = [tag for tag, n in zip(labelled.labels, support, strict=True) if n > 0]
    Y_pred = apply_thresholds(model.predict_proba(negatives.titles), model.thresholds)
    boot = cfg.evaluation.bootstrap
    low, high = bootstrap_rate_ci(
        Y_pred.sum(axis=1) > 0, boot.n_resamples, boot.confidence, cfg.seed
    )
    return {
        "generation": generation,
        "test_part": "labelled",
        "test_composition": {
            "n_labelled": len(labelled.titles),
            "n_negative": len(negatives.titles),
        },
        "macro_f1_present_labels": float(np.mean([per_tag[tag] for tag in present])),
        "n_present_labels": len(present),
        "per_tag_support": {tag: int(n) for tag, n in zip(labelled.labels, support, strict=True)},
        "out_of_space_test": {
            **out_of_space_metrics(Y_pred, negatives.labels),
            "rate_ci95": [low, high],
            "n_resamples": boot.n_resamples,
            "confidence": boot.confidence,
        },
        "out_of_space_post_ids_sha256": _ids_sha256(negatives.post_ids),
    }


def evaluate_v2(cfg: Config, *, load: Callable[[str, Config], TagModel] = load_model) -> list[Path]:
    """Open the recent Test once and write the 12 metrics files; return their paths.

    Raises:
        ValueError: ``cfg`` is not a v2 config, or the Test lacks labelled questions or Negatives.
        TestAlreadyOpenedError: an output file already exists (nothing is written).
        FileNotFoundError: a model is missing (no Test data has been read at that point).
    """
    if cfg.base_config is None:
        raise ValueError(
            "evaluate_v2 needs the v2 config (STACKTAGGER_CONFIG=configs/config_v2.yaml)"
        )
    names = available_models()
    targets = {name: output_paths(cfg, name) for name in names}
    existing = [path for paths in targets.values() for path in paths if path.exists()]
    if existing:
        raise TestAlreadyOpenedError(
            f"The recent Test was already opened: {existing[0]} exists (single opening, no --force)"
        )
    base = load_base_config(cfg)
    models_v2 = {name: load(name, cfg) for name in names}
    models_v1 = {name: load(name, base) for name in names}

    test_v2, test_v1 = load_split(cfg, "test"), load_split(base, "test")
    mask = labelled_mask(test_v2.Y)
    if not mask.any() or mask.all():
        raise ValueError(
            "The v2 Test needs labelled questions and Negatives "
            f"(got {int(mask.sum())} labelled, {int((~mask).sum())} Negatives)"
        )
    labelled, negatives = _subset(test_v2, mask), _subset(test_v2, ~mask)

    results: dict[Path, dict[str, Any]] = {}
    for name in names:
        path_v2, path_v1, path_test_v1 = targets[name]
        with mlflow_run(cfg, f"eval-v2-{name}", tags={"model": name, "stage": "eval-v2"}) as run:
            for path, model, model_cfg, generation in (
                (path_v2, models_v2[name], cfg, "v2"),
                (path_v1, models_v1[name], base, "v1"),
            ):
                result = evaluate_model(
                    model, labelled, model_cfg, model_cfg.paths.models_dir / name, TEST_RECENT
                )
                result["extra"] = _recent_extra(model, result, labelled, negatives, cfg, generation)
                results[path] = result
            informative = evaluate_model(
                models_v2[name], test_v1, cfg, cfg.paths.models_dir / name, TEST_V1
            )
            informative["extra"] = {"informative": True, "note": INFORMATIVE_NOTE}
            results[path_test_v1] = informative
            run_id = run.info.run_id if run is not None else None
            for path in targets[name]:
                results[path]["mlflow_run_id"] = run_id
            v2_result = results[path_v2]
            log_split_metrics(
                run,
                {"classification": v2_result["classification"], "ranking": v2_result["ranking"]},
                TEST_RECENT,
            )
            log_metrics(
                run,
                {
                    "out_of_space_test": {
                        "rate": v2_result["extra"]["out_of_space_test"]["rate_any_prediction"]
                    }
                },
            )
        logger.info(
            "Evaluated %s on the recent Test: micro_f1=%.4f",
            name,
            results[path_v2]["classification"]["micro_f1"],
        )

    for result in results.values():  # a serialisation error must not leave a partial opening
        json.dumps(result)
    for path, result in results.items():  # written only once everything is computed
        write_metrics(result, path)
    return list(results)


def main() -> int:
    """CLI entry point; 1 if the Test was already opened or something is missing."""
    setup_logging()
    cfg = load_config()
    set_global_seed(cfg.seed)
    try:
        written = evaluate_v2(cfg, load=load_model)
    except TestAlreadyOpenedError as exc:
        logger.error("Test récent déjà ouvert : %s", exc)
        return 1
    except (ValueError, FileNotFoundError, UnknownModelError, ModelUnavailableError) as exc:
        logger.error("Évaluation v2 impossible : %s", exc)
        return 1
    logger.info("%d fichiers écrits dans %s", len(written), cfg.paths.metrics_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
