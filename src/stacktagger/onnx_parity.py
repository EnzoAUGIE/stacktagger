"""Parity between the ONNX and torch sentence encoders, measured on Val (T26).

``python -m stacktagger.onnx_parity`` (``make onnx-parity``) encodes the Val titles with torch,
ONNX fp32 and ONNX int8, keeps the head and thresholds of ``minilm_linear`` unchanged, and writes
``paths.onnx_parity``: embedding gaps, micro-F1, Tag-overlap@k of the similar questions and
single-title latency. The int8 graph is selected only if its micro-F1 stays within
``encoder.onnx.max_micro_f1_delta`` of torch; an fp32 graph outside that bound means the export
is wrong and nothing is written. The Test split is never read.

For the v2 generation Val mixes labelled questions, Negatives (no label) and recent questions the
similarity index (a copy of the v1 one) does not contain. The micro-F1, which is the criterion,
covers the whole Val (both encoders see the same questions); the Tag-overlap@k covers the Val
questions present in the index only, and the report says how many.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np

from stacktagger.config import Config, load_config, set_global_seed, setup_logging
from stacktagger.data.load import load_split
from stacktagger.export.onnx_export import ONNX_FILE, ONNX_INT8_FILE
from stacktagger.metrics import apply_thresholds, classification_metrics
from stacktagger.models.encoder import SentenceEncoder, TextEncoder
from stacktagger.models.encoder_onnx import ONNX_DIR, OnnxEncoder
from stacktagger.models.minilm_linear import ENCODER_DIR, MiniLMLinearModel
from stacktagger.search.similarity import SimilarityIndex

logger = logging.getLogger(__name__)

PARITY_SPLIT = "val"
REPORT_SCHEMA_VERSION = 1
TRAIN_META_FILE = "train_meta.json"
VERSIONED_PACKAGES = ("onnxruntime", "torch", "transformers", "sentence-transformers", "tokenizers")
_BOUND_EPSILON = 1e-12  # the bound is inclusive despite float rounding


class ParityError(RuntimeError):
    """The fp32 graph does not reproduce torch: the export is wrong."""


@dataclass(frozen=True)
class Decision:
    quantize: bool
    selected_file: str
    reason: str


def decide(fp32_delta: float, int8_delta: float | None, max_delta: float) -> Decision:
    """Which graph to serve, from the micro-F1 gaps (ONNX - torch) on Val.

    Raises:
        ParityError: if the fp32 graph is out of tolerance.
    """
    bound = max_delta + _BOUND_EPSILON
    if abs(fp32_delta) > bound:
        raise ParityError(
            f"ROUGE: the fp32 micro-F1 differs from torch by {fp32_delta:+.6f} "
            f"(maximum {max_delta}); nothing is decided."
        )
    if int8_delta is None:
        return Decision(False, ONNX_FILE, "no int8 graph exported")
    if abs(int8_delta) <= bound:
        return Decision(True, ONNX_INT8_FILE, f"int8 |micro-F1 delta| <= {max_delta}")
    return Decision(False, ONNX_FILE, f"int8 |micro-F1 delta| > {max_delta}")


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


def tag_overlap(
    index: SimilarityIndex, queries: np.ndarray, rows: np.ndarray, k: int
) -> tuple[float, np.ndarray]:
    """Query the stored index with ``queries`` (one per indexed question ``rows``).

    Returns the mean share of the ``k`` neighbours, the question itself excluded, that have a Tag
    in common with it, and the neighbour rows ``(len(rows), k)``.
    """
    scores = _unit(queries) @ index.embeddings.T
    scores[np.arange(len(rows)), rows] = -np.inf
    neighbours = np.argsort(-scores, axis=1, kind="stable")[:, : min(k, index.n - 1)]
    shares = [
        np.mean([bool(set(index.tags[row]) & set(index.tags[n])) for n in found])
        for row, found in zip(rows, neighbours, strict=True)
    ]
    return float(np.mean(shares)), neighbours


def _indexed_questions(
    index: SimilarityIndex, post_ids: list[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Positions in ``post_ids`` of the questions present in ``index``, and their index rows.

    Ids may be ``int`` (v1) or ``str`` (v2: ``"1987528"`` or ``"r-12"``); an id that is not an
    integer, or that the index does not contain, is left out.
    """
    known = set(index.post_ids)
    positions = [
        i
        for i, post_id in enumerate(post_ids)
        if str(post_id).isdecimal() and int(post_id) in known
    ]
    rows = index.rows_of([post_ids[i] for i in positions])
    return np.array(positions, dtype=np.int64), rows


def _latency_p50_ms(encoder: TextEncoder, titles: list[str], cfg: Config) -> float:
    lat = cfg.evaluation.latency
    for i in range(lat.n_warmup):
        encoder.encode([titles[i % len(titles)]])
    times = []
    for i in range(lat.n_runs):
        start = time.perf_counter()
        encoder.encode([titles[i % len(titles)]])
        times.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times))


def _versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for package in VERSIONED_PACKAGES:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = None
    return found


def _train_meta_micro_f1(cfg: Config) -> float | None:
    path = cfg.paths.models_dir / MiniLMLinearModel.name / TRAIN_META_FILE
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["val"]["classification"]["micro_f1"]


def run_parity(
    cfg: Config,
    *,
    torch_encoder: TextEncoder,
    fp32_encoder: TextEncoder,
    int8_encoder: TextEncoder | None = None,
) -> dict[str, Any]:
    """Compare the ONNX encoders with torch on Val and write ``paths.onnx_parity``.

    Raises:
        ParityError: if the fp32 graph is out of tolerance (nothing is written).
        ValueError: if the model, the data and the index do not describe the same project.
    """
    val = load_split(cfg, PARITY_SPLIT)
    model = MiniLMLinearModel.load(cfg.paths.models_dir / MiniLMLinearModel.name)
    if model.labels != val.labels:
        raise ValueError("The labels of minilm_linear differ from those of the processed data")
    index = SimilarityIndex.load(cfg.paths.similarity_index, torch_encoder)
    positions, rows = _indexed_questions(index, val.post_ids.tolist())
    k = cfg.search.k

    def evaluate_encoder(encoder: TextEncoder) -> dict[str, Any]:
        embeddings = encoder.encode(val.titles)
        predictions = apply_thresholds(model.head.predict_proba(embeddings), model.thresholds)
        share, neighbours = tag_overlap(index, embeddings[positions], rows, k)
        return {
            "embeddings": embeddings,
            "predictions": predictions,
            "micro_f1": classification_metrics(val.Y, predictions, val.labels)["micro_f1"],
            "tag_overlap": share,
            "neighbours": neighbours,
            "latency": _latency_p50_ms(encoder, val.titles, cfg),
        }

    reference = evaluate_encoder(torch_encoder)

    def compare(encoder: TextEncoder, file: str) -> dict[str, Any]:
        result = evaluate_encoder(encoder)
        cosines = (_unit(result["embeddings"]) * _unit(reference["embeddings"])).sum(axis=1)
        agreement = [
            len(set(a) & set(b)) / len(a)
            for a, b in zip(reference["neighbours"], result["neighbours"], strict=True)
        ]
        identical = (result["predictions"] == reference["predictions"]).all(axis=1)
        return {
            "file": file,
            "embeddings": {
                "max_abs_diff": float(np.abs(result["embeddings"] - reference["embeddings"]).max()),
                "min_cosine": float(cosines.min()),
                "mean_cosine": float(cosines.mean()),
            },
            "micro_f1": {
                "torch": reference["micro_f1"],
                "onnx": result["micro_f1"],
                "delta": result["micro_f1"] - reference["micro_f1"],
            },
            "identical_prediction_rate": float(identical.mean()),
            f"tag_overlap_at_{k}": {
                "torch": reference["tag_overlap"],
                "onnx": result["tag_overlap"],
                "delta": result["tag_overlap"] - reference["tag_overlap"],
                "neighbour_agreement": float(np.mean(agreement)),
            },
            "encode_latency_ms": {"torch": reference["latency"], "onnx": result["latency"]},
        }

    fp32 = compare(fp32_encoder, ONNX_FILE)
    int8 = None if int8_encoder is None else compare(int8_encoder, ONNX_INT8_FILE)
    max_delta = cfg.encoder.onnx.max_micro_f1_delta
    decision = decide(
        fp32["micro_f1"]["delta"], None if int8 is None else int8["micro_f1"]["delta"], max_delta
    )
    params = cfg.models[MiniLMLinearModel.name]
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": PARITY_SPLIT,
        "n_questions": len(val.titles),
        "val_composition": {
            "n_labelled": int((val.Y.sum(axis=1) > 0).sum()),
            "n_without_label": int((val.Y.sum(axis=1) == 0).sum()),
        },
        "tag_overlap_n_questions": len(positions),
        "encoder": {
            "name": params["encoder"],
            "batch_size": params["batch_size"],
            "normalize_embeddings": params["normalize_embeddings"],
            "onnx_intra_op_threads": cfg.encoder.onnx.intra_op_threads,
        },
        "versions": _versions(),
        "machine": {
            "platform": platform.platform(),
            "arch": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "criterion": {"metric": "micro_f1", "max_delta": max_delta},
        "reference": {"train_meta_val_micro_f1": _train_meta_micro_f1(cfg)},
        "variants": {"fp32": fp32, "int8": int8},
        "decision": asdict(decision),
    }
    path = cfg.paths.onnx_parity
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Parity written to %s: serve %s (%s)", path, decision.selected_file, decision.reason
    )
    return report


def default_encoders(cfg: Config) -> tuple[TextEncoder, TextEncoder, TextEncoder | None]:
    """Torch, fp32 and (if exported) int8 encoders of the local ``minilm_linear``, offline."""
    params = cfg.models[MiniLMLinearModel.name]
    options = {"batch_size": params["batch_size"], "normalize": params["normalize_embeddings"]}
    directory = cfg.paths.models_dir / MiniLMLinearModel.name / ENCODER_DIR

    def onnx(file: str) -> OnnxEncoder:
        return OnnxEncoder.load(
            directory,
            onnx_file=file,
            intra_op_threads=cfg.encoder.onnx.intra_op_threads,
            **options,
        )

    has_int8 = (directory / ONNX_DIR / ONNX_INT8_FILE).is_file()
    return (
        SentenceEncoder.load(directory, device="cpu", **options),
        onnx(ONNX_FILE),
        onnx(ONNX_INT8_FILE) if has_int8 else None,
    )


def main() -> int:
    """CLI entry point (``make onnx-parity``)."""
    cfg = load_config()
    setup_logging()
    set_global_seed(cfg.seed)
    torch_encoder, fp32_encoder, int8_encoder = default_encoders(cfg)
    try:
        run_parity(
            cfg,
            torch_encoder=torch_encoder,
            fp32_encoder=fp32_encoder,
            int8_encoder=int8_encoder,
        )
    except ParityError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
