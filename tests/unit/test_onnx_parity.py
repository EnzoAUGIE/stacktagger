"""ONNX / torch parity protocol, with fake encoders (no torch, no ONNX)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from stacktagger import onnx_parity
from stacktagger.config import Config, load_config
from stacktagger.models.encoder import SentenceEncoder
from stacktagger.models.encoder_onnx import OnnxEncoder
from stacktagger.models.minilm_linear import MiniLMLinearModel
from stacktagger.onnx_parity import ParityError, decide, run_parity, tag_overlap
from stacktagger.search.similarity import SimilarityIndex
from tests.conftest import REAL_CONFIG_PATH
from tests.fixtures.fake_encoder import FakeEncoder
from tests.fixtures.fake_onnx_encoder import write_fake_onnx_encoder

LABELS = ["c#", "django", "jquery"]
TITLES = [f"{LABELS[i % 3]} how to fix error {'list' if i % 2 else 'loop'}" for i in range(24)]
VAL_IDS = list(range(12, 24))


class NoisyEncoder(FakeEncoder):
    """A broken export: vectors unrelated to the torch ones."""

    def encode(self, texts: list[str]) -> np.ndarray:
        rng = np.random.default_rng(1)
        vectors = rng.normal(size=(len(texts), len(self.vocab))).astype(np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def project(tmp_project: Config) -> Config:
    """Processed data (12 Train, 12 Val), a fitted minilm_linear and its similarity index."""
    paths = tmp_project.paths
    Y = np.eye(3, dtype=np.int8)[np.arange(24) % 3]
    paths.dataset.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "post_id": range(24),
            "title": TITLES,
            "tags": [[LABELS[i % 3]] for i in range(24)],
            "labels": [[LABELS[i % 3]] for i in range(24)],
        }
    ).to_parquet(paths.dataset)
    paths.labels.write_text(json.dumps({"labels": LABELS}), encoding="utf-8")
    paths.splits.write_text(
        json.dumps({"train": list(range(12)), "val": VAL_IDS, "test": []}), encoding="utf-8"
    )

    encoder = FakeEncoder()
    model = MiniLMLinearModel(LABELS, tmp_project.models["minilm_linear"], 0, encoder=encoder)
    model.head = OneVsRestClassifier(LogisticRegression(C=10.0)).fit(encoder.encode(TITLES), Y)
    model.thresholds = np.full(3, 0.5)
    model.save(paths.models_dir / "minilm_linear")
    SimilarityIndex(
        encoder.encode(TITLES),
        list(range(24)),
        TITLES,
        [(LABELS[i % 3],) for i in range(24)],
        encoder=encoder,
        encoder_name=tmp_project.models["minilm_linear"]["encoder"],
    ).save(paths.similarity_index)
    return tmp_project


def _run(cfg, fp32=None, int8=None) -> dict:
    return run_parity(
        cfg,
        torch_encoder=FakeEncoder(),
        fp32_encoder=fp32 or FakeEncoder(),
        int8_encoder=int8,
    )


def test_identical_encoders_have_zero_deltas_and_quantize(project):
    report = _run(project, int8=FakeEncoder())
    for name in ("fp32", "int8"):
        variant = report["variants"][name]
        assert variant["embeddings"]["max_abs_diff"] == 0.0
        assert variant["embeddings"]["min_cosine"] == pytest.approx(1.0)
        assert variant["micro_f1"]["delta"] == 0.0
        assert variant["identical_prediction_rate"] == 1.0
        assert variant["tag_overlap_at_5"]["delta"] == 0.0
        assert variant["tag_overlap_at_5"]["neighbour_agreement"] == 1.0
    assert report["decision"]["quantize"] is True
    assert report["decision"]["selected_file"] == "model_int8.onnx"


def test_a_noisy_int8_encoder_is_rejected(project):
    report = _run(project, int8=NoisyEncoder())
    assert report["variants"]["int8"]["micro_f1"]["delta"] < -0.002
    assert report["variants"]["int8"]["identical_prediction_rate"] < 1.0
    assert report["decision"]["quantize"] is False
    assert report["decision"]["selected_file"] == "model.onnx"


def test_without_an_int8_graph_fp32_is_selected(project):
    report = _run(project)
    assert report["variants"]["int8"] is None
    assert report["decision"] == {
        "quantize": False,
        "selected_file": "model.onnx",
        "reason": report["decision"]["reason"],
    }


@pytest.mark.parametrize(
    ("delta", "quantize"),
    [(0.002, True), (-0.002, True), (0.654 - 0.652, True), (0.0021, False), (-0.0021, False)],
)
def test_the_tolerance_bound_is_inclusive(delta, quantize):
    assert decide(0.0, delta, 0.002).quantize is quantize


def test_a_failing_fp32_export_stops_and_writes_nothing(project):
    with pytest.raises(ParityError, match="fp32"):
        _run(project, fp32=NoisyEncoder(), int8=FakeEncoder())
    assert not project.paths.onnx_parity.exists()


def test_only_the_val_split_is_read(project, monkeypatch):
    seen: list[str] = []
    real = onnx_parity.load_split

    def spy(cfg, name):
        seen.append(name)
        return real(cfg, name)

    monkeypatch.setattr(onnx_parity, "load_split", spy)
    report = _run(project)
    assert seen == ["val"]
    assert report["split"] == "val" and report["n_questions"] == len(VAL_IDS)


def test_the_parity_module_never_imports_evaluate():
    code = (
        "import sys, stacktagger.onnx_parity;"
        "print('stacktagger.evaluate' in sys.modules, 'torch' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "False"]


def test_tag_overlap_never_counts_the_question_itself():
    vectors = np.eye(4, dtype=np.float32)
    index = SimilarityIndex(
        vectors,
        [1, 2, 3, 4],
        ["a", "b", "c", "d"],
        [("a",), ("b",), ("c",), ("d",)],
        encoder=FakeEncoder(),
        encoder_name="fake",
    )
    share, neighbours = tag_overlap(index, vectors, np.arange(4), k=2)
    assert share == 0.0  # only the question itself shares its tag
    assert all(row not in found for row, found in enumerate(neighbours))


def test_report_is_complete_and_written(project):
    meta = project.paths.models_dir / "minilm_linear" / "train_meta.json"
    meta.write_text(json.dumps({"val": {"classification": {"micro_f1": 0.5}}}), encoding="utf-8")
    report = _run(project, int8=FakeEncoder())

    assert json.loads(project.paths.onnx_parity.read_text(encoding="utf-8")) == report
    assert set(report) == {
        "schema_version",
        "generated_at",
        "split",
        "n_questions",
        "encoder",
        "versions",
        "machine",
        "criterion",
        "reference",
        "variants",
        "decision",
    }
    assert report["criterion"] == {"metric": "micro_f1", "max_delta": 0.002}
    assert report["reference"] == {"train_meta_val_micro_f1": 0.5}
    assert set(report["versions"]) == {
        "onnxruntime",
        "torch",
        "transformers",
        "sentence-transformers",
        "tokenizers",
    }
    fp32 = report["variants"]["fp32"]
    assert fp32["file"] == "model.onnx"
    assert fp32["encode_latency_ms"]["torch"] >= 0 and fp32["encode_latency_ms"]["onnx"] >= 0


def test_main_reports_red_when_fp32_fails(project, monkeypatch, caplog):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(project.root / "configs" / "config.yaml"))
    monkeypatch.setattr(
        onnx_parity, "default_encoders", lambda cfg: (FakeEncoder(), NoisyEncoder(), None)
    )
    monkeypatch.setattr(onnx_parity, "setup_logging", lambda: None)
    assert onnx_parity.main() == 1
    assert "ROUGE" in caplog.text


def test_main_succeeds_with_a_faithful_export(project, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(project.root / "configs" / "config.yaml"))
    monkeypatch.setattr(
        onnx_parity, "default_encoders", lambda cfg: (FakeEncoder(), FakeEncoder(), None)
    )
    monkeypatch.setattr(onnx_parity, "setup_logging", lambda: None)
    assert onnx_parity.main() == 0
    assert project.paths.onnx_parity.is_file()


REAL_REPORT = Path(load_config(REAL_CONFIG_PATH).paths.onnx_parity)


@pytest.mark.skipif(not REAL_REPORT.exists(), reason="parity not run yet (make onnx-parity)")
def test_the_configured_graph_is_the_one_the_parity_selected():
    cfg = load_config(REAL_CONFIG_PATH)
    report = json.loads(REAL_REPORT.read_text(encoding="utf-8"))
    assert report["split"] == "val"
    assert report["criterion"]["max_delta"] == cfg.encoder.onnx.max_micro_f1_delta
    assert report["decision"]["selected_file"] == cfg.encoder.onnx.file
    selected = "int8" if report["decision"]["quantize"] else "fp32"
    assert (
        abs(report["variants"][selected]["micro_f1"]["delta"])
        <= cfg.encoder.onnx.max_micro_f1_delta
    )


def test_default_encoders_are_the_local_torch_and_onnx_ones(project):
    directory = project.paths.models_dir / "minilm_linear" / "encoder"
    write_fake_onnx_encoder(directory)

    torch_encoder, fp32, int8 = onnx_parity.default_encoders(project)

    assert isinstance(torch_encoder, SentenceEncoder) and torch_encoder.local_files_only
    assert torch_encoder.device == "cpu"
    assert isinstance(fp32, OnnxEncoder) and fp32.onnx_file == "model.onnx"
    assert int8 is None

    write_fake_onnx_encoder(directory, onnx_file="model_int8.onnx")
    assert onnx_parity.default_encoders(project)[2].onnx_file == "model_int8.onnx"
