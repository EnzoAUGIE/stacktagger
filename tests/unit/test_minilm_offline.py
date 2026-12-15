"""#25: ``minilm_linear`` saves its sentence encoder and reloads it offline.

Fast tests use a fake ``sentence_transformers`` module; one test builds a tiny real encoder
locally (skipped without the ``dl`` extra); the ``@slow`` one checks the trained artefact.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stacktagger.models.context import ModelContext
from stacktagger.models.encoder import EncoderRuntime, SentenceEncoder
from stacktagger.models.encoder_onnx import OnnxEncoder
from stacktagger.models.minilm_linear import ENCODER_DIR, MiniLMLinearModel
from tests.fixtures.fake_encoder import install_fake_sentence_transformers
from tests.fixtures.fake_onnx_encoder import write_fake_onnx_encoder

HUB_ID = "sentence-transformers/all-MiniLM-L6-v2"
PARAMS = {
    "encoder": HUB_ID,
    "batch_size": 8,
    "normalize_embeddings": True,
    "search": {"C": [1.0]},
    "class_weight": "balanced",
    "max_iter": 2000,
}
LABELS = ["c#", "python", "jquery"]
KEYWORDS = ["c#", "django", "jquery"]
TITLES = ["django list", "how to fix c# error", "jquery loop", "nothing at all"]


def _data(n: int, offset: int) -> tuple[list[str], np.ndarray]:
    Y = np.zeros((n, len(LABELS)), dtype=np.int8)
    Y[np.arange(n), np.arange(n) % len(LABELS)] = 1
    titles = [f"{KEYWORDS[i % len(LABELS)]} how to fix error q{offset + i}" for i in range(n)]
    return titles, Y


@pytest.fixture
def context(tmp_project) -> ModelContext:
    return ModelContext.from_config(tmp_project)


def _fit(context: ModelContext, encoder: SentenceEncoder | None = None) -> MiniLMLinearModel:
    X_train, Y_train = _data(30, 0)
    X_val, Y_val = _data(15, 100)
    context.dataset_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"title": X_train + X_val}).to_parquet(context.dataset_path)
    model = MiniLMLinearModel(LABELS, PARAMS, seed=0, context=context, encoder=encoder)
    return model.fit(X_train, Y_train, X_val, Y_val)


@pytest.fixture
def offline_hf_home(tmp_path, monkeypatch) -> Path:
    """Offline Hugging Face settings with an empty cache: any download would fail."""
    hf_home = tmp_path / "hf_home"
    hf_home.mkdir()
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    return hf_home


def test_save_writes_the_encoder_directory(context, tmp_path, monkeypatch):
    fake_st = install_fake_sentence_transformers(monkeypatch)
    _fit(context).save(tmp_path / "m3")
    assert (tmp_path / "m3" / ENCODER_DIR).is_dir()
    assert fake_st.instances[0].saved_to == [str(tmp_path / "m3" / ENCODER_DIR)]


def test_load_uses_the_saved_encoder_offline_on_cpu(
    context, tmp_path, monkeypatch, offline_hf_home
):
    fake_st = install_fake_sentence_transformers(monkeypatch)
    model = _fit(context)
    expected = model.predict_proba(TITLES)
    model.save(tmp_path / "m3")
    fake_st.instances.clear()

    reloaded = MiniLMLinearModel.load(tmp_path / "m3")
    scores = reloaded.predict_proba(TITLES)

    [st] = fake_st.instances
    assert st.model_name_or_path == str(tmp_path / "m3" / ENCODER_DIR)
    assert st.local_files_only is True
    assert st.device == "cpu"
    assert reloaded.device == "cpu"
    assert np.allclose(scores, expected, atol=1e-6)
    assert list(offline_hf_home.iterdir()) == []


def test_load_without_encoder_directory_warns_and_falls_back_to_the_hub_id(
    context, tmp_path, monkeypatch, caplog
):
    fake_st = install_fake_sentence_transformers(monkeypatch)
    model = _fit(context)
    model.save(tmp_path / "m3")
    # An artefact trained before #25 has no encoder/ directory.
    for f in (tmp_path / "m3" / ENCODER_DIR).iterdir():
        f.unlink()
    (tmp_path / "m3" / ENCODER_DIR).rmdir()
    fake_st.instances.clear()

    with caplog.at_level(logging.WARNING, logger="stacktagger.models.minilm_linear"):
        reloaded = MiniLMLinearModel.load(tmp_path / "m3")
    reloaded.predict_proba(TITLES)

    assert any(r.levelno == logging.WARNING and ENCODER_DIR in r.message for r in caplog.records)
    [st] = fake_st.instances
    assert st.model_name_or_path == HUB_ID
    assert st.local_files_only is False
    assert st.device == "cpu"


def _tiny_sentence_transformer(directory: Path) -> Path:
    """A 2-layer, 32-dim BERT sentence encoder built locally, without any network access."""
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
    from transformers import BertConfig, BertModel, BertTokenizerFast

    words = sorted({w for t in TITLES + _data(45, 0)[0] for w in t.split()})
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    bert_dir = directory / "bert"
    bert_dir.mkdir(parents=True)
    vocab_file = bert_dir / "vocab.txt"
    vocab_file.write_text("\n".join(special + words) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(vocab_file)).save_pretrained(bert_dir)
    config = BertConfig(
        vocab_size=len(special) + len(words),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    BertModel(config).save_pretrained(bert_dir)
    transformer = Transformer(str(bert_dir), max_seq_length=32)
    pooling = Pooling(transformer.get_embedding_dimension(), pooling_mode="mean")
    st_dir = directory / "st"
    SentenceTransformer(modules=[transformer, pooling], device="cpu").save(str(st_dir))
    return st_dir


def test_tiny_real_encoder_round_trips_offline(context, tmp_path, offline_hf_home):
    pytest.importorskip("sentence_transformers")
    source = _tiny_sentence_transformer(tmp_path / "tiny")
    encoder = SentenceEncoder(source, batch_size=4, normalize=True, device="cpu")
    model = _fit(context, encoder)
    model.save(tmp_path / "m3")

    reloaded = MiniLMLinearModel.load(tmp_path / "m3")

    assert np.allclose(reloaded.encoder.encode(TITLES), model.encoder.encode(TITLES), atol=1e-6)
    assert np.allclose(reloaded.predict_proba(TITLES), model.predict_proba(TITLES), atol=1e-6)
    assert list(offline_hf_home.iterdir()) == []


@pytest.mark.slow
def test_trained_artefact_predicts_offline(real_config, tmp_path, monkeypatch):
    pytest.importorskip("sentence_transformers")
    from stacktagger.models.registry import load_model

    if not (real_config.paths.models_dir / "minilm_linear" / ENCODER_DIR).is_dir():
        pytest.skip("models/minilm_linear/encoder absent: réentraîner minilm_linear")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    model = load_model("minilm_linear", real_config)
    scores = model.predict_proba(["How to parse JSON in c#"])
    assert scores.shape == (1, len(model.labels))


def _onnx_artefact(context, path: Path, monkeypatch) -> MiniLMLinearModel:
    """A minilm_linear artefact whose ``encoder/`` is a fake ONNX encoder."""
    encoder = OnnxEncoder.load(
        write_fake_onnx_encoder(path.parent / "onnx_source"),
        onnx_file="model.onnx",
        batch_size=8,
        normalize=True,
    )
    model = _fit(context, encoder)
    model.save(path)
    return model


def test_load_with_the_onnx_runtime_predicts_like_the_fitted_model(context, tmp_path, monkeypatch):
    model = _onnx_artefact(context, tmp_path / "m3", monkeypatch)
    runtime = EncoderRuntime(backend="onnx", onnx_file="model.onnx")

    reloaded = MiniLMLinearModel.load(tmp_path / "m3", runtime=runtime)

    assert isinstance(reloaded.encoder, OnnxEncoder)
    assert reloaded.device == "cpu"
    scores = reloaded.predict_proba(TITLES)
    assert scores.shape == (len(TITLES), len(LABELS))
    assert np.allclose(scores, model.predict_proba(TITLES), atol=1e-6)


def test_onnx_runtime_without_encoder_directory_never_falls_back_to_the_hub(
    context, tmp_path, monkeypatch
):
    _onnx_artefact(context, tmp_path / "m3", monkeypatch)
    shutil.rmtree(tmp_path / "m3" / ENCODER_DIR)
    with pytest.raises(FileNotFoundError):
        MiniLMLinearModel.load(
            tmp_path / "m3", runtime=EncoderRuntime(backend="onnx", onnx_file="model.onnx")
        )


def test_the_default_runtime_stays_torch(context, tmp_path, monkeypatch):
    install_fake_sentence_transformers(monkeypatch)
    _fit(context).save(tmp_path / "m3")
    assert isinstance(MiniLMLinearModel.load(tmp_path / "m3").encoder, SentenceEncoder)
