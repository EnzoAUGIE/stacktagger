"""ONNX Runtime adapter of ``TextEncoder``: no torch, no sentence-transformers (T26).

It reproduces the pipeline of the exported sentence-transformers model: BERT tokenization
(``tokenizer.json``) truncated to the ``max_seq_length`` recorded at export time, transformer,
masked mean pooling, then L2 normalization. ``onnxruntime`` and ``tokenizers`` (extra ``serve``)
are imported on the first ``encode``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

ONNX_DIR = "onnx"
ONNX_META_FILE = "onnx_encoder.json"
TOKENIZER_FILE = "tokenizer.json"
SERVE_HINT = "run `uv sync --extra serve`"
OUTPUT_NAME = "last_hidden_state"


class OnnxEncoder:
    """``TextEncoder`` running ``onnx/<onnx_file>`` of an encoder directory on CPU."""

    device = "cpu"

    def __init__(
        self,
        directory: Path,
        *,
        onnx_file: str,
        batch_size: int,
        normalize: bool,
        max_seq_length: int,
        dim: int,
        intra_op_threads: int = 1,
    ) -> None:
        self.directory = Path(directory)
        self.onnx_file = onnx_file
        self.batch_size = batch_size
        self.normalize = normalize
        self.max_seq_length = max_seq_length
        self.dim = dim
        self.intra_op_threads = intra_op_threads
        self._session: Any = None
        self._tokenizer: Any = None

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        onnx_file: str,
        batch_size: int,
        normalize: bool,
        intra_op_threads: int = 1,
    ) -> OnnxEncoder:
        """Encoder of the directory ``path``; the files are checked now, loaded on first use.

        Raises:
            FileNotFoundError: if the tokenizer, the graph or its metadata is missing.
        """
        path = Path(path)
        meta_path = path / ONNX_DIR / ONNX_META_FILE
        for required in (path / TOKENIZER_FILE, path / ONNX_DIR / onnx_file, meta_path):
            if not required.is_file():
                raise FileNotFoundError(
                    f"{required} not found. Export the encoder with `make export-onnx`."
                )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(
            path,
            onnx_file=onnx_file,
            batch_size=batch_size,
            normalize=normalize,
            max_seq_length=meta["max_seq_length"],
            dim=meta["dim"],
            intra_op_threads=intra_op_threads,
        )

    def _loaded(self) -> tuple[Any, Any]:
        if self._session is None:
            try:
                import onnxruntime
                from tokenizers import Tokenizer
            except ImportError as exc:
                raise ImportError(
                    f"OnnxEncoder needs onnxruntime and tokenizers: {SERVE_HINT}."
                ) from exc
            tokenizer = Tokenizer.from_file(str(self.directory / TOKENIZER_FILE))
            tokenizer.enable_truncation(max_length=self.max_seq_length)
            # Longest of the batch; the padded positions are excluded by the attention mask.
            tokenizer.enable_padding()
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = self.intra_op_threads
            options.inter_op_num_threads = 1
            self._session = onnxruntime.InferenceSession(
                str(self.directory / ONNX_DIR / self.onnx_file),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._tokenizer = tokenizer
        return self._session, self._tokenizer

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embeddings of ``texts``, float32, shape ``(len(texts), dim)``, in input order."""
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.concatenate(
            [
                self._encode_batch(texts[start : start + self.batch_size])
                for start in range(0, len(texts), self.batch_size)
            ]
        )

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        session, tokenizer = self._loaded()
        encodings = tokenizer.encode_batch(texts)
        features = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
        }
        feeds = {node.name: features[node.name] for node in session.get_inputs()}
        hidden = session.run([OUTPUT_NAME], feeds)[0]
        mask = features["attention_mask"][..., None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        if self.normalize:
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = pooled / np.clip(norms, 1e-12, None)
        return pooled.astype(np.float32)

    def save(self, path: Path) -> None:
        """Copy ``tokenizer.json`` and ``onnx/`` into the directory ``path``."""
        path = Path(path)
        if path.resolve() == self.directory.resolve():
            return
        path.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.directory / TOKENIZER_FILE, path / TOKENIZER_FILE)
        shutil.copytree(self.directory / ONNX_DIR, path / ONNX_DIR, dirs_exist_ok=True)
