"""ONNX export of the sentence encoder.

The logic (checks, metadata, atomic write) is tested with an injected exporter, without torch;
one test runs the real exporter on a tiny locally built encoder (skipped without the ``dl`` extra).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from stacktagger.export.onnx_export import ExportResult, SourceInfo, export_encoder
from stacktagger.models.encoder import SentenceEncoder
from stacktagger.models.encoder_onnx import OnnxEncoder
from tests.conftest import REPO_ROOT
from tests.fixtures.fake_onnx_encoder import write_fake_graph, write_tokenizer

GOOD = SourceInfo(
    modules=("Transformer", "Pooling", "Normalize"),
    pooling_mode="mean",
    dim=4,
    max_seq_length=16,
    do_lower_case=False,
)


class FakeExporter:
    name = "fake"

    def __init__(self, info: SourceInfo = GOOD, *, fail: bool = False) -> None:
        self.info = info
        self.fail = fail
        self.offline: str | None = None

    def inspect(self, encoder_dir: Path) -> SourceInfo:
        self.offline = os.environ.get("HF_HUB_OFFLINE")
        return self.info

    def export(self, target: Path, opset: int) -> None:
        write_fake_graph(target, dim=self.info.dim)
        if self.fail:
            raise RuntimeError("boom")

    def versions(self) -> dict[str, str]:
        return {"fake": "1.0"}


@pytest.fixture
def encoder_dir(tmp_path) -> Path:
    write_tokenizer(tmp_path / "encoder" / "tokenizer.json")
    return tmp_path / "encoder"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _meta(encoder_dir: Path) -> dict:
    return json.loads((encoder_dir / "onnx" / "onnx_encoder.json").read_text(encoding="utf-8"))


def test_export_writes_both_graphs_and_complete_metadata(encoder_dir):
    result = export_encoder(
        encoder_dir,
        opset=17,
        quantize=True,
        exporter=FakeExporter(),
        source_encoder="org/model",
    )

    assert result.fp32 == encoder_dir / "onnx" / "model.onnx"
    assert result.int8 == encoder_dir / "onnx" / "model_int8.onnx"
    meta = _meta(encoder_dir)
    assert meta == result.metadata
    assert meta["schema_version"] == 1
    assert meta["source_encoder"] == "org/model"
    assert (meta["dim"], meta["max_seq_length"], meta["opset"]) == (4, 16, 17)
    assert meta["pooling"] == "mean" and meta["normalize_in_graph"] is False
    assert meta["inputs"] == ["input_ids", "attention_mask", "token_type_ids"]
    assert meta["output"] == "last_hidden_state"
    assert meta["files"] == {"fp32": "model.onnx", "int8": "model_int8.onnx"}
    assert meta["sha256"] == {"fp32": _sha(result.fp32), "int8": _sha(result.int8)}
    assert meta["exporter"] == {"name": "fake", "versions": {"fake": "1.0"}}
    assert meta["exported_at"].endswith("Z")
    for name in ("model.onnx", "model_int8.onnx"):
        encoder = OnnxEncoder.load(encoder_dir, onnx_file=name, batch_size=2, normalize=True)
        assert encoder.encode(["django", "jquery loop"]).shape == (2, 4)


def test_export_without_quantization_drops_a_stale_int8_graph(encoder_dir):
    export_encoder(encoder_dir, opset=17, quantize=True, exporter=FakeExporter())
    result = export_encoder(encoder_dir, opset=17, quantize=False, exporter=FakeExporter())
    assert result.int8 is None
    assert not (encoder_dir / "onnx" / "model_int8.onnx").exists()
    assert _meta(encoder_dir)["files"] == {"fp32": "model.onnx", "int8": None}


def test_export_runs_offline_and_restores_the_environment(encoder_dir, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    exporter = FakeExporter()
    export_encoder(encoder_dir, opset=17, quantize=False, exporter=exporter)
    assert exporter.offline == "1"
    assert "HF_HUB_OFFLINE" not in os.environ


@pytest.mark.parametrize(
    "change",
    [
        {"pooling_mode": "cls"},
        {"modules": ("Transformer", "Pooling")},
        {"do_lower_case": True},
    ],
)
def test_export_refuses_an_encoder_the_onnx_pipeline_cannot_reproduce(encoder_dir, change):
    info = SourceInfo(**(GOOD.__dict__ | change))
    with pytest.raises(ValueError):
        export_encoder(encoder_dir, opset=17, quantize=False, exporter=FakeExporter(info))
    assert not (encoder_dir / "onnx").exists()


def test_a_failed_export_keeps_the_previous_one_and_leaves_no_temporary_file(encoder_dir):
    export_encoder(encoder_dir, opset=17, quantize=False, exporter=FakeExporter())
    before = sorted(p.name for p in encoder_dir.rglob("*"))
    previous = _sha(encoder_dir / "onnx" / "model.onnx")
    with pytest.raises(RuntimeError):
        export_encoder(encoder_dir, opset=17, quantize=False, exporter=FakeExporter(fail=True))
    assert sorted(p.name for p in encoder_dir.rglob("*")) == before
    assert _sha(encoder_dir / "onnx" / "model.onnx") == previous


def test_export_of_a_missing_directory_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        export_encoder(tmp_path / "absent", opset=17, quantize=False, exporter=FakeExporter())


@pytest.mark.parametrize(("argv", "quantize"), [([], True), (["--no-quantize"], False)])
def test_script_exports_the_minilm_encoder_of_the_config(monkeypatch, argv, quantize):
    spec = importlib.util.spec_from_file_location(
        "export_onnx_script", REPO_ROOT / "scripts" / "export_onnx.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    seen: dict = {}

    def fake_export(encoder_dir, **options):
        seen.update(options, encoder_dir=encoder_dir)
        return ExportResult(encoder_dir, encoder_dir / "model.onnx", None, {})

    monkeypatch.setattr(script, "export_encoder", fake_export)

    assert script.main(argv) == 0
    assert seen["quantize"] is quantize
    assert seen["opset"] == 17
    assert seen["encoder_dir"].parts[-3:] == ("models", "minilm_linear", "encoder")
    assert seen["source_encoder"] == "sentence-transformers/all-MiniLM-L6-v2"


def _tiny_encoder(directory: Path, words: list[str]) -> Path:
    """A 2-layer BERT ``Transformer -> mean Pooling -> Normalize``, built without network."""
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer
    from transformers import BertConfig, BertModel, BertTokenizerFast

    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    bert_dir = directory / "bert"
    bert_dir.mkdir(parents=True)
    (bert_dir / "vocab.txt").write_text("\n".join(special + words) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(bert_dir / "vocab.txt")).save_pretrained(bert_dir)
    config = BertConfig(
        vocab_size=len(special) + len(words),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    BertModel(config).save_pretrained(bert_dir)
    transformer = Transformer(str(bert_dir), max_seq_length=12)
    pooling = Pooling(transformer.get_embedding_dimension(), pooling_mode="mean")
    modules = [transformer, pooling, Normalize()]
    SentenceTransformer(modules=modules, device="cpu").save(str(directory / "st"))
    return directory / "st"


def test_real_export_matches_the_torch_encoder(tmp_path):
    pytest.importorskip("sentence_transformers")
    words = ["how", "to", "fix", "error", "django", "list", "c", "#"]
    directory = _tiny_encoder(tmp_path, words)
    titles = ["How to fix error", "  C# list  ", "django " * 30, "unknownword"]

    result = export_encoder(directory, opset=17, quantize=False)

    assert result.metadata["max_seq_length"] == 12 and result.metadata["dim"] == 32
    torch_encoder = SentenceEncoder.load(directory, batch_size=4, normalize=True)
    onnx_encoder = OnnxEncoder.load(directory, onnx_file="model.onnx", batch_size=4, normalize=True)
    np.testing.assert_allclose(onnx_encoder.encode(titles), torch_encoder.encode(titles), atol=1e-5)
