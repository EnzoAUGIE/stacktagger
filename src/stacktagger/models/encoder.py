"""Sentence encoder seam: ``TextEncoder`` and its ``sentence-transformers`` adapter.

``load_encoder`` picks the adapter of an ``EncoderRuntime``: sentence-transformers (torch) or ONNX
Runtime (``models.encoder_onnx``). ``sentence_transformers`` (and therefore torch) is imported
lazily, on the first ``encode`` or ``save``: this module imports and instantiates without the
``dl`` extra.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from stacktagger.config import Config

DL_HINT = "run `uv sync --extra dl`"


@runtime_checkable
class TextEncoder(Protocol):
    """Turns titles into dense vectors and can persist itself to a directory."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embeddings of ``texts``, float32, shape ``(len(texts), dim)``."""
        ...

    def save(self, path: Path) -> None:
        """Write everything needed to reload the encoder offline into the directory ``path``."""
        ...


class SentenceEncoder:
    """``TextEncoder`` backed by a ``sentence_transformers.SentenceTransformer``.

    ``source`` is a Hugging Face Hub identifier or a local directory written by ``save``.
    The underlying model is loaded on first use; ``device`` is ``None`` until then when no
    device was requested (sentence-transformers picks one).
    """

    def __init__(
        self,
        source: str | Path,
        *,
        batch_size: int,
        normalize: bool,
        device: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.source = source
        self.batch_size = batch_size
        self.normalize = normalize
        self.device = device
        self.local_files_only = local_files_only
        self._model: Any = None

    @classmethod
    def load(
        cls, path: Path, *, batch_size: int, normalize: bool, device: str = "cpu"
    ) -> SentenceEncoder:
        """Encoder saved in ``path``, reloaded strictly offline (lazily, on first use).

        Raises:
            FileNotFoundError: if ``path`` is not a directory.
        """
        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError(f"Encoder directory {path} not found.")
        return cls(
            path, batch_size=batch_size, normalize=normalize, device=device, local_files_only=True
        )

    def _loaded(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    f"SentenceEncoder needs sentence-transformers: {DL_HINT}."
                ) from exc
            self._model = SentenceTransformer(
                str(self.source), device=self.device, local_files_only=self.local_files_only
            )
            self.device = str(self._model.device)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embeddings of ``texts`` as a float32 array ``(len(texts), dim)``."""
        return np.asarray(
            self._loaded().encode(
                list(texts),
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def save(self, path: Path) -> None:
        """Save the sentence-transformers model (weights, tokenizer, pooling) into ``path``."""
        self._loaded().save(str(path))


@dataclass(frozen=True)
class EncoderRuntime:
    """How the sentence encoder is executed; the default is the torch behaviour."""

    backend: Literal["torch", "onnx"] = "torch"
    onnx_file: str | None = None
    intra_op_threads: int = 1
    max_batch_tokens: int | None = None  # padded tokens of one inference; None: no bound
    cpu_mem_arena: bool = True

    @classmethod
    def from_config(cls, cfg: Config) -> EncoderRuntime:
        """Runtime of the ``encoder`` section of the config."""
        return cls(
            backend=cfg.encoder.backend,
            onnx_file=cfg.encoder.onnx.file,
            intra_op_threads=cfg.encoder.onnx.intra_op_threads,
            max_batch_tokens=cfg.encoder.onnx.max_batch_tokens,
            cpu_mem_arena=cfg.encoder.onnx.cpu_mem_arena,
        )


def load_encoder(
    directory: Path, *, runtime: EncoderRuntime, batch_size: int, normalize: bool
) -> TextEncoder:
    """Encoder saved in ``directory``, run by ``runtime`` (offline, on CPU, loaded lazily).

    Raises:
        FileNotFoundError: if ``directory`` or a file required by the backend is missing.
        ValueError: if the backend is unknown, or ``onnx`` without ``onnx_file``.
    """
    if runtime.backend == "torch":
        return SentenceEncoder.load(
            directory, batch_size=batch_size, normalize=normalize, device="cpu"
        )
    if runtime.backend != "onnx":
        raise ValueError(f"Unknown encoder backend {runtime.backend!r}; expected torch or onnx")
    if runtime.onnx_file is None:
        raise ValueError("The onnx backend needs onnx_file")
    from stacktagger.models.encoder_onnx import OnnxEncoder

    return OnnxEncoder.load(
        directory,
        onnx_file=runtime.onnx_file,
        batch_size=batch_size,
        normalize=normalize,
        intra_op_threads=runtime.intra_op_threads,
        max_batch_tokens=runtime.max_batch_tokens,
        cpu_mem_arena=runtime.cpu_mem_arena,
    )
