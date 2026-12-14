"""A tiny ONNX sentence encoder written on the fly: no torch, no network, no versioned binary.

The graph is one embedding lookup (``last_hidden_state[b, t] = table[input_ids[b, t]]``), so the
expected vector of a title is easy to compute independently: the mean of the rows of its tokens.
The padding row is deliberately large, so that pooling that ignored the attention mask would show.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

VOCAB = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "c",
    "#",
    "django",
    "jquery",
    "malloc",
    "how",
    "to",
    "fix",
    "error",
    "list",
    "loop",
]
DEFAULT_INPUTS = ("input_ids", "attention_mask", "token_type_ids")


def embedding_table(dim: int) -> np.ndarray:
    """One deterministic row per word of ``VOCAB`` (the padding row is far from the others)."""
    table = np.random.default_rng(0).normal(size=(len(VOCAB), dim)).astype(np.float32)
    table[0] = 100.0
    return table


def write_fake_graph(path: Path, *, dim: int = 4, inputs: Sequence[str] = DEFAULT_INPUTS) -> None:
    """Write the ONNX lookup graph declaring ``inputs``."""
    graph = helper.make_graph(
        [helper.make_node("Gather", ["table", "input_ids"], ["last_hidden_state"], axis=0)],
        "fake_encoder",
        [helper.make_tensor_value_info(name, TensorProto.INT64, ["b", "t"]) for name in inputs],
        [helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["b", "t", dim])],
        initializer=[numpy_helper.from_array(embedding_table(dim), "table")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


def write_tokenizer(path: Path) -> None:
    """Write a minimal BERT-like ``tokenizer.json`` over ``VOCAB``."""
    tokenizer = Tokenizer(
        models.WordPiece({word: i for i, word in enumerate(VOCAB)}, unk_token="[UNK]")
    )
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))


def write_fake_onnx_encoder(
    directory: Path,
    *,
    onnx_file: str = "model.onnx",
    dim: int = 4,
    max_seq_length: int = 16,
    inputs: Sequence[str] = DEFAULT_INPUTS,
) -> Path:
    """Write a complete ``encoder/`` directory (tokenizer, graph, metadata) and return it."""
    directory = Path(directory)
    write_tokenizer(directory / "tokenizer.json")
    write_fake_graph(directory / "onnx" / onnx_file, dim=dim, inputs=inputs)
    (directory / "onnx" / "onnx_encoder.json").write_text(
        json.dumps({"schema_version": 1, "dim": dim, "max_seq_length": max_seq_length}),
        encoding="utf-8",
    )
    return directory
