"""``SentenceEncoder`` against a fake ``sentence_transformers`` module (no torch, no network)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from stacktagger.models.encoder import SentenceEncoder, TextEncoder
from tests.fixtures.fake_encoder import (
    FakeEncoder,
    FakeSentenceTransformer,
    install_fake_sentence_transformers,
)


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
