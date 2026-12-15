"""``SentenceEncoder`` against a fake ``sentence_transformers`` module (no torch, no network)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from stacktagger.models.encoder import (
    EncoderRuntime,
    SentenceEncoder,
    TextEncoder,
    load_encoder,
)
from stacktagger.models.encoder_onnx import OnnxEncoder
from tests.fixtures.fake_encoder import (
    FakeEncoder,
    FakeSentenceTransformer,
    install_fake_sentence_transformers,
)
from tests.fixtures.fake_onnx_encoder import write_fake_onnx_encoder


@pytest.fixture
def fake_st(monkeypatch) -> type[FakeSentenceTransformer]:
    return install_fake_sentence_transformers(monkeypatch)


def test_both_adapters_satisfy_the_text_encoder_protocol():
    assert isinstance(SentenceEncoder("x", batch_size=1, normalize=True), TextEncoder)
    assert isinstance(FakeEncoder(), TextEncoder)


def test_model_is_loaded_lazily_on_first_encode_only(fake_st):
    encoder = SentenceEncoder("hub/id", batch_size=4, normalize=True)
    assert fake_st.instances == []
    encoder.encode(["a"])
    encoder.encode(["b"])
    assert len(fake_st.instances) == 1
    assert fake_st.instances[0].model_name_or_path == "hub/id"
    assert fake_st.instances[0].local_files_only is False


def test_encode_forwards_batch_size_and_normalize_and_returns_float32(fake_st):
    encoder = SentenceEncoder("hub/id", batch_size=7, normalize=False)
    out = encoder.encode(["django list", "jquery"])
    call = fake_st.instances[0].encode_calls[0]
    assert call["sentences"] == ["django list", "jquery"]
    assert call["batch_size"] == 7
    assert call["normalize_embeddings"] is False
    assert out.dtype == np.float32
    assert np.allclose(out, FakeEncoder().encode(["django list", "jquery"]))


def test_device_is_exposed_after_loading(fake_st):
    encoder = SentenceEncoder("hub/id", batch_size=1, normalize=True)
    assert encoder.device is None
    encoder.encode(["a"])
    assert encoder.device == "fake-device"


def test_save_delegates_to_the_sentence_transformer(fake_st, tmp_path):
    SentenceEncoder("hub/id", batch_size=1, normalize=True).save(tmp_path / "enc")
    assert fake_st.instances[0].saved_to == [str(tmp_path / "enc")]
    assert (tmp_path / "enc" / "config.json").exists()


def test_load_is_offline_lazy_and_on_cpu(fake_st, tmp_path):
    (tmp_path / "enc").mkdir()
    encoder = SentenceEncoder.load(tmp_path / "enc", batch_size=2, normalize=True)
    assert fake_st.instances == []
    encoder.encode(["a"])
    st = fake_st.instances[0]
    assert st.model_name_or_path == str(tmp_path / "enc")
    assert st.local_files_only is True
    assert st.device == "cpu"


def test_load_of_a_missing_directory_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing"):
        SentenceEncoder.load(tmp_path / "missing", batch_size=1, normalize=True)


_WITHOUT_DL = """
import sys

class BlockDl:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"torch", "transformers", "sentence_transformers"}:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, BlockDl())
from stacktagger.models.encoder import SentenceEncoder
assert "torch" not in sys.modules and "sentence_transformers" not in sys.modules
try:
    SentenceEncoder("hub/id", batch_size=1, normalize=True).encode(["a title"])
except ImportError as exc:
    print(exc)
"""


def test_module_imports_without_the_dl_extra_and_explains_how_to_install_it():
    result = subprocess.run(
        [sys.executable, "-c", _WITHOUT_DL], capture_output=True, text=True, check=True
    )
    assert "uv sync --extra dl" in result.stdout


def _load(directory, backend: str, **runtime):
    return load_encoder(
        directory,
        runtime=EncoderRuntime(backend=backend, **runtime),
        batch_size=3,
        normalize=True,
    )


def test_default_runtime_is_torch(tmp_project):
    assert EncoderRuntime().backend == "torch"
    runtime = EncoderRuntime.from_config(tmp_project)
    assert runtime == EncoderRuntime(
        backend=tmp_project.encoder.backend,
        onnx_file=tmp_project.encoder.onnx.file,
        intra_op_threads=tmp_project.encoder.onnx.intra_op_threads,
        max_batch_tokens=tmp_project.encoder.onnx.max_batch_tokens,
        cpu_mem_arena=tmp_project.encoder.onnx.cpu_mem_arena,
    )


def test_load_encoder_torch_is_the_offline_sentence_encoder(fake_st, tmp_path):
    encoder = _load(tmp_path, "torch")
    assert isinstance(encoder, SentenceEncoder)
    assert encoder.local_files_only is True and encoder.device == "cpu"
    assert encoder.batch_size == 3


def test_load_encoder_onnx_builds_an_onnx_encoder(tmp_path):
    directory = write_fake_onnx_encoder(tmp_path / "encoder", onnx_file="model_int8.onnx")
    bounds = {"max_batch_tokens": 99, "cpu_mem_arena": False}
    encoder = _load(directory, "onnx", onnx_file="model_int8.onnx", intra_op_threads=2, **bounds)
    assert isinstance(encoder, OnnxEncoder)
    assert (encoder.onnx_file, encoder.batch_size, encoder.intra_op_threads) == (
        "model_int8.onnx",
        3,
        2,
    )
    assert (encoder.max_batch_tokens, encoder.cpu_mem_arena) == (99, False)


@pytest.mark.parametrize("backend", ["torch", "onnx"])
def test_load_encoder_of_a_missing_directory_raises_file_not_found(tmp_path, backend):
    with pytest.raises(FileNotFoundError):
        _load(tmp_path / "absent", backend, onnx_file="model.onnx")


def test_load_encoder_rejects_an_unknown_backend(tmp_path):
    with pytest.raises(ValueError, match="tensorflow"):
        _load(tmp_path, "tensorflow")


def test_load_encoder_onnx_requires_the_graph_name(tmp_path):
    with pytest.raises(ValueError, match="onnx_file"):
        _load(tmp_path, "onnx")


def test_importing_the_encoder_module_loads_neither_torch_nor_onnxruntime():
    code = (
        "import sys, stacktagger.models.encoder as e, stacktagger.models.encoder_onnx;"
        "print([m for m in ('torch', 'onnxruntime', 'tokenizers') if m in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
