"""``OnnxEncoder`` on a tiny generated ONNX graph (no torch, no network)."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from stacktagger.models.encoder import TextEncoder
from stacktagger.models.encoder_onnx import OnnxEncoder
from tests.fixtures.fake_onnx_encoder import VOCAB, embedding_table, write_fake_onnx_encoder

DIM = 4


def _load(directory, **overrides) -> OnnxEncoder:
    options = {"onnx_file": "model.onnx", "batch_size": 8, "normalize": True} | overrides
    return OnnxEncoder.load(directory, **options)


def _mean_of(*words: str) -> np.ndarray:
    """Expected pooled vector: the mean of the table rows of ``[CLS] words [SEP]``."""
    ids = [VOCAB.index(w) for w in ("[CLS]", *words, "[SEP]")]
    return embedding_table(DIM)[ids].mean(axis=0)


@pytest.fixture
def encoder_dir(tmp_path):
    return write_fake_onnx_encoder(tmp_path / "encoder", dim=DIM)


def test_satisfies_the_text_encoder_protocol_on_cpu(encoder_dir):
    encoder = _load(encoder_dir)
    assert isinstance(encoder, TextEncoder)
    assert encoder.device == "cpu"


def test_shape_and_dtype_and_empty_input(encoder_dir):
    encoder = _load(encoder_dir)
    assert encoder.encode([]).shape == (0, DIM)
    out = encoder.encode(["django list", "jquery"])
    assert out.shape == (2, DIM) and out.dtype == np.float32
    assert encoder.encode([]).dtype == np.float32


def test_masked_mean_pooling_matches_an_independent_reference(encoder_dir):
    encoder = _load(encoder_dir, normalize=False)
    out = encoder.encode(["Django LIST", "how to fix error"])
    assert np.allclose(out[0], _mean_of("django", "list"), atol=1e-6)
    assert np.allclose(out[1], _mean_of("how", "to", "fix", "error"), atol=1e-6)


def test_padding_does_not_change_the_vector(encoder_dir):
    encoder = _load(encoder_dir)
    alone = encoder.encode(["django"])[0]
    batched = encoder.encode(["django", "how to fix error list loop"])[0]
    assert np.allclose(alone, batched, atol=1e-6)


def test_truncation_uses_max_seq_length_of_the_metadata(tmp_path):
    directory = write_fake_onnx_encoder(tmp_path / "encoder", dim=DIM, max_seq_length=4)
    out = _load(directory, normalize=False).encode(["django list loop jquery"])
    assert np.allclose(out[0], _mean_of("django", "list"), atol=1e-6)


def test_normalize_gives_unit_vectors_and_otherwise_leaves_the_mean(encoder_dir):
    normalized = _load(encoder_dir).encode(["django list"])[0]
    assert np.linalg.norm(normalized) == pytest.approx(1.0, abs=1e-6)
    mean = _mean_of("django", "list")
    assert np.allclose(normalized, mean / np.linalg.norm(mean), atol=1e-6)
    raw = _load(encoder_dir, normalize=False).encode(["django list"])[0]
    assert np.linalg.norm(raw) != pytest.approx(1.0, abs=1e-3)


def test_order_is_preserved_across_batches(encoder_dir):
    titles = ["django", "jquery loop", "malloc", "how to fix error", "list"]
    batched = _load(encoder_dir, batch_size=2).encode(titles)
    one_by_one = np.vstack([_load(encoder_dir).encode([t]) for t in titles])
    assert np.allclose(batched, one_by_one, atol=1e-6)


def test_only_the_inputs_declared_by_the_graph_are_fed(tmp_path):
    directory = write_fake_onnx_encoder(
        tmp_path / "encoder", dim=DIM, inputs=("input_ids", "attention_mask")
    )
    assert _load(directory).encode(["django"]).shape == (1, DIM)


@pytest.mark.parametrize("missing", ["tokenizer.json", "onnx/model.onnx", "onnx/onnx_encoder.json"])
def test_a_missing_file_raises_at_load_time(encoder_dir, missing):
    (encoder_dir / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing.split("/")[-1]):
        _load(encoder_dir)


def test_missing_directory_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        _load(tmp_path / "absent")


@pytest.mark.parametrize("module", ["onnxruntime", "tokenizers"])
def test_missing_runtime_explains_how_to_install_it(encoder_dir, monkeypatch, module):
    encoder = _load(encoder_dir)  # loading stays possible: nothing is imported yet
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError, match="uv sync --extra serve"):
        encoder.encode(["django"])


def test_session_options_limit_threads(encoder_dir, monkeypatch):
    import onnxruntime

    seen: dict = {}
    real = onnxruntime.InferenceSession

    def spy(path, sess_options=None, providers=None):
        seen.update(
            intra=sess_options.intra_op_num_threads,
            inter=sess_options.inter_op_num_threads,
            providers=providers,
        )
        return real(path, sess_options=sess_options, providers=providers)

    monkeypatch.setattr(onnxruntime, "InferenceSession", spy)
    _load(encoder_dir, intra_op_threads=3).encode(["django"])
    assert seen == {"intra": 3, "inter": 1, "providers": ["CPUExecutionProvider"]}


def test_save_copies_the_tokenizer_and_the_onnx_folder(encoder_dir, tmp_path):
    encoder = _load(encoder_dir)
    encoder.save(tmp_path / "copy")
    reloaded = _load(tmp_path / "copy")
    assert np.allclose(reloaded.encode(["django"]), encoder.encode(["django"]))
    encoder.save(encoder_dir)  # saving onto itself is a no-op, not an error
    assert np.allclose(_load(encoder_dir).encode(["django"]), encoder.encode(["django"]))


_SERVE_WITHOUT_DL = """
import sys

import stacktagger.api.main
import stacktagger.api.space
import stacktagger.models.encoder_onnx
from stacktagger.config import load_config
from stacktagger.models.registry import load_model

cfg = load_config()
assert cfg.encoder.backend == "onnx"
for name in ("minilm_linear", "naive"):
    load_model(name, cfg).predict_proba(["how to fix django"])
print([m for m in ("torch", "transformers", "sentence_transformers") if m in sys.modules])
"""


def test_serving_minilm_with_onnx_never_imports_torch(tmp_project):
    """E10: imports of the API, then real artefacts loaded with the ONNX backend."""
    from stacktagger.models.context import ModelContext
    from stacktagger.models.minilm_linear import MiniLMLinearModel
    from stacktagger.models.naive import NaiveModel

    labels = ["django", "jquery"]
    Y = np.array([[1, 0], [0, 1]] * 4)
    titles = ["django list", "jquery loop"] * 4
    directory = write_fake_onnx_encoder(tmp_project.root / "source")
    minilm = MiniLMLinearModel(
        labels,
        tmp_project.models["minilm_linear"],
        seed=0,
        encoder=_load(directory),
    )
    minilm.head = OneVsRestClassifier(LogisticRegression()).fit(minilm.encoder.encode(titles), Y)
    minilm.thresholds = np.full(2, 0.5)
    minilm.save(tmp_project.paths.models_dir / "minilm_linear")
    context = ModelContext.from_config(tmp_project)
    naive = NaiveModel(labels, tmp_project.models["naive"], seed=0, context=context)
    naive.fit(titles, Y, titles, Y)
    naive.save(tmp_project.paths.models_dir / "naive")

    env = os.environ | {
        "STACKTAGGER_CONFIG": str(tmp_project.root / "configs" / "config.yaml"),
        "STACKTAGGER_ENCODER_BACKEND": "onnx",
    }
    result = subprocess.run(
        [sys.executable, "-c", _SERVE_WITHOUT_DL],
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "[]"
