"""ONNX Runtime adapter of ``TextEncoder``: no torch, no sentence-transformers (T26).

It reproduces the pipeline of the exported sentence-transformers model: BERT tokenization
(``tokenizer.json``) truncated to the ``max_seq_length`` recorded at export time, transformer,
masked mean pooling, then L2 normalization. ``onnxruntime`` and ``tokenizers`` (extra ``serve``)
are imported on the first ``encode``.
"""

from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Iterator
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
        max_batch_tokens: int | None = None,
        cpu_mem_arena: bool = True,
    ) -> None:
        self.directory = Path(directory)
        self.onnx_file = onnx_file
        self.batch_size = batch_size
        self.normalize = normalize
        self.max_seq_length = max_seq_length
        self.dim = dim
        self.intra_op_threads = intra_op_threads
        self.max_batch_tokens = max_batch_tokens
        self.cpu_mem_arena = cpu_mem_arena
        # One inference at a time: concurrent requests must not add up their activations.
        self._inference = threading.Lock()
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
        max_batch_tokens: int | None = None,
        cpu_mem_arena: bool = True,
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
            max_batch_tokens=max_batch_tokens,
            cpu_mem_arena=cpu_mem_arena,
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
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = self.intra_op_threads
            options.inter_op_num_threads = 1
            options.enable_cpu_mem_arena = self.cpu_mem_arena
            self._session = onnxruntime.InferenceSession(
                str(self.directory / ONNX_DIR / self.onnx_file),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._tokenizer = tokenizer
        return self._session, self._tokenizer

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embeddings of ``texts``, float32, shape ``(len(texts), dim)``, in input order.

        Consecutive titles share an inference while they are at most ``batch_size`` and their
        padded size (titles x longest one, in tokens) stays within ``max_batch_tokens``: the
        memory of an inference grows with that size. A longer title runs alone.
        """
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        _, tokenizer = self._loaded()
        encodings = tokenizer.encode_batch(texts)
        return np.concatenate([self._infer(group) for group in self._groups(encodings)])

    def _groups(self, encodings: list[Any]) -> Iterator[list[Any]]:
        group: list[Any] = []
        longest = 0
        for encoding in encodings:
            length = max(longest, len(encoding.ids))
            full = len(group) == self.batch_size or (
                self.max_batch_tokens is not None
                and (len(group) + 1) * length > self.max_batch_tokens
            )
            if group and full:
                yield group
                group, length = [], len(encoding.ids)
            group.append(encoding)
            longest = length
        yield group

    def _infer(self, encodings: list[Any]) -> np.ndarray:
        session, _ = self._loaded()
        # Zero padding up to the longest title, excluded from the pooling by the attention mask.
        shape = (len(encodings), max(len(e.ids) for e in encodings))
        features = {
            name: np.zeros(shape, dtype=np.int64)
            for name in ("input_ids", "attention_mask", "token_type_ids")
        }
        for row, encoding in enumerate(encodings):
            length = len(encoding.ids)
            features["input_ids"][row, :length] = encoding.ids
            features["attention_mask"][row, :length] = encoding.attention_mask
            features["token_type_ids"][row, :length] = encoding.type_ids
        feeds = {node.name: features[node.name] for node in session.get_inputs()}
        with self._inference:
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
