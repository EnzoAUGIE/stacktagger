"""Deterministic encoders for tests: no torch, no network.

- ``FakeEncoder``: a ``TextEncoder`` (bag of known words).
- ``FakeSentenceTransformer`` + ``install_fake_sentence_transformers``: a fake
  ``sentence_transformers`` module to exercise ``SentenceEncoder`` without the ``dl`` extra.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

VOCAB = ["c#", "django", "jquery", "malloc", "how", "to", "fix", "error", "list", "loop"]
FAKE_ENCODER_FILE = "fake_encoder.json"


class FakeEncoder:
    """Bag of known words, L2-normalized, plus a tiny constant so no vector is all zeros.

    ``calls`` records every batch passed to ``encode``.
    """

    def __init__(self, vocab: list[str] | None = None) -> None:
        self.vocab = list(vocab or VOCAB)
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        vectors = np.full((len(texts), len(self.vocab)), 1e-3, dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                if word in self.vocab:
                    vectors[i, self.vocab.index(word)] += 1.0
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / FAKE_ENCODER_FILE).write_text(json.dumps({"vocab": self.vocab}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> FakeEncoder:
        payload = json.loads((path / FAKE_ENCODER_FILE).read_text(encoding="utf-8"))
        return cls(payload["vocab"])


class FakeSentenceTransformer:
    """Stand-in for ``sentence_transformers.SentenceTransformer`` backed by ``FakeEncoder``.

    Records every instance (construction arguments, ``encode`` and ``save`` calls) in
    ``instances``; ``encode`` returns float64 so callers' float32 conversion is observable.
    """

    instances: list[FakeSentenceTransformer] = []

    def __init__(
        self, model_name_or_path: str, device: str | None = None, local_files_only: bool = False
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.device = device or "fake-device"
        self.local_files_only = local_files_only
        self.encode_calls: list[dict[str, Any]] = []
        self.saved_to: list[str] = []
        FakeSentenceTransformer.instances.append(self)

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        self.encode_calls.append({"sentences": list(sentences), **kwargs})
        return FakeEncoder().encode(list(sentences)).astype(np.float64)

    def save(self, path: str) -> None:
        self.saved_to.append(path)
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "config.json").write_text("{}", encoding="utf-8")


def install_fake_sentence_transformers(monkeypatch: Any) -> type[FakeSentenceTransformer]:
    """Put a fake ``sentence_transformers`` module in ``sys.modules`` for one test."""
    FakeSentenceTransformer.instances = []
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return FakeSentenceTransformer
