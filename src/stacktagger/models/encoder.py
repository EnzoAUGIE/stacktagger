"""Sentence encoder seam: ``TextEncoder`` and its ``sentence-transformers`` adapter.

``sentence_transformers`` (and therefore torch) is imported lazily, on the first ``encode`` or
``save``: this module imports and instantiates without the ``dl`` extra.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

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
