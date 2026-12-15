"""Export of the sentence encoder of ``minilm_linear`` to ONNX (T26).

Only the transformer goes into the graph; pooling and normalization are done by
``models.encoder_onnx.OnnxEncoder``, so the export refuses any other sentence-transformers
pipeline than ``Transformer -> mean Pooling -> Normalize``. Everything runs offline from a local
encoder directory. torch and sentence-transformers (extra ``dl``) are imported by the default
exporter only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol

from stacktagger.models.encoder_onnx import ONNX_DIR, ONNX_META_FILE, OUTPUT_NAME

logger = logging.getLogger(__name__)

ONNX_FILE = "model.onnx"
ONNX_INT8_FILE = "model_int8.onnx"
META_SCHEMA_VERSION = 1
EXPECTED_MODULES = ("Transformer", "Pooling", "Normalize")
INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")


@dataclass(frozen=True)
class SourceInfo:
    """What the exported pipeline must reproduce, read from the loaded source model."""

    modules: tuple[str, ...]
    pooling_mode: str
    dim: int
    max_seq_length: int
    do_lower_case: bool


class Exporter(Protocol):
    """Loads a sentence-transformers directory and writes its transformer as an ONNX graph."""

    name: str

    def inspect(self, encoder_dir: Path) -> SourceInfo:
        """Load the model of ``encoder_dir`` and describe it."""
        ...

    def export(self, target: Path, opset: int) -> None:
        """Write the transformer of the inspected model to ``target``."""
        ...

    def versions(self) -> dict[str, str]:
        """Versions of the packages that produced the graph."""
        ...


@dataclass(frozen=True)
class ExportResult:
    onnx_dir: Path
    fp32: Path
    int8: Path | None
    metadata: dict[str, Any]


class TorchScriptExporter:
    """``torch.onnx.export`` through TorchScript (``dynamo=False``: no ``onnxscript`` needed)."""

    name = "torch.onnx.export"

    def __init__(self) -> None:
        self._model: Any = None

    def inspect(self, encoder_dir: Path) -> SourceInfo:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(str(encoder_dir), device="cpu", local_files_only=True)
        self._model = model
        modules = tuple(type(module).__name__ for module in model)
        return SourceInfo(
            modules=modules,
            pooling_mode=str(getattr(model[1], "pooling_mode", "")) if len(modules) > 1 else "",
            dim=int(model.get_embedding_dimension()),
            max_seq_length=int(model.max_seq_length),
            do_lower_case=bool(getattr(model[0], "do_lower_case", False)),
        )

    def export(self, target: Path, opset: int) -> None:
        import torch

        transformer = self._model[0].auto_model
        # The eager attention traces the mask as plain operations, valid for any batch.
        transformer.set_attn_implementation("eager")

        class LastHiddenState(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.transformer = transformer

            def forward(self, input_ids, attention_mask, token_type_ids):
                return self.transformer(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    return_dict=True,
                ).last_hidden_state

        input_ids = torch.ones((2, 8), dtype=torch.long)
        attention_mask = torch.ones((2, 8), dtype=torch.long)
        attention_mask[1, 4:] = 0  # a padded row, so that the mask is part of the trace
        dynamic = {0: "batch", 1: "sequence"}
        torch.onnx.export(
            LastHiddenState().eval(),
            (input_ids, attention_mask, torch.zeros((2, 8), dtype=torch.long)),
            str(target),
            input_names=list(INPUT_NAMES),
            output_names=[OUTPUT_NAME],
            dynamic_axes={name: dict(dynamic) for name in (*INPUT_NAMES, OUTPUT_NAME)},
            opset_version=opset,
            dynamo=False,
        )

    def versions(self) -> dict[str, str]:
        return {
            package: version(package)
            for package in ("torch", "transformers", "sentence-transformers", "onnx")
        }


@contextmanager
def _offline_hub() -> Iterator[None]:
    previous = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if previous is None:
            del os.environ["HF_HUB_OFFLINE"]
        else:
            os.environ["HF_HUB_OFFLINE"] = previous


def _check(info: SourceInfo) -> None:
    if info.modules != EXPECTED_MODULES or info.pooling_mode != "mean":
        raise ValueError(
            f"Unsupported encoder: modules {list(info.modules)} with pooling "
            f"{info.pooling_mode!r}; expected {list(EXPECTED_MODULES)} with mean pooling."
        )
    if info.do_lower_case:
        raise ValueError("Unsupported encoder: do_lower_case is not reproduced by tokenizer.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replace_directory(source: Path, target: Path) -> None:
    """Move ``source`` to ``target``, replacing a previous ``target``."""
    if not target.exists():
        source.rename(target)
        return
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".onnx-old-") as trash:
        target.rename(Path(trash) / target.name)
        source.rename(target)


def _quantize(source: Path, target: Path) -> None:
    """Dynamic int8 quantization of the weights (the int8 candidate of the parity)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(source), str(target), weight_type=QuantType.QInt8)


def export_encoder(
    encoder_dir: Path,
    *,
    opset: int,
    quantize: bool,
    exporter: Exporter | None = None,
    source_encoder: str | None = None,
) -> ExportResult:
    """Write ``<encoder_dir>/onnx/``: fp32 graph, int8 candidate and ``onnx_encoder.json``.

    The folder is built aside and then renamed, so a failed export keeps the previous one.
    ``source_encoder`` is the Hub identifier recorded in the metadata.

    Raises:
        FileNotFoundError: if ``encoder_dir`` is not a directory.
        ValueError: if the pipeline of the encoder is not supported.
    """
    import onnx

    encoder_dir = Path(encoder_dir)
    if not encoder_dir.is_dir():
        raise FileNotFoundError(f"Encoder directory {encoder_dir} not found.")
    exporter = exporter or TorchScriptExporter()
    with _offline_hub():
        info = exporter.inspect(encoder_dir)
        _check(info)
        staging = Path(tempfile.mkdtemp(dir=encoder_dir, prefix=".onnx-new-"))
        try:
            fp32 = staging / ONNX_FILE
            exporter.export(fp32, opset)
            files = {"fp32": ONNX_FILE, "int8": None}
            if quantize:
                _quantize(fp32, staging / ONNX_INT8_FILE)
                files["int8"] = ONNX_INT8_FILE
            metadata = {
                "schema_version": META_SCHEMA_VERSION,
                "source_encoder": source_encoder,
                "dim": info.dim,
                "max_seq_length": info.max_seq_length,
                "pooling": info.pooling_mode,
                "normalize_in_graph": False,
                "inputs": [i.name for i in onnx.load(str(fp32)).graph.input],
                "output": OUTPUT_NAME,
                "opset": opset,
                "files": files,
                "sha256": {kind: _sha256(staging / name) for kind, name in files.items() if name},
                "exporter": {"name": exporter.name, "versions": exporter.versions()},
                "exported_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            (staging / ONNX_META_FILE).write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
            staging.chmod(0o755)  # mkdtemp is owner-only; the folder is mounted in containers
            _replace_directory(staging, encoder_dir / ONNX_DIR)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    onnx_dir = encoder_dir / ONNX_DIR
    logger.info("Encoder exported to %s", onnx_dir)
    return ExportResult(
        onnx_dir=onnx_dir,
        fp32=onnx_dir / ONNX_FILE,
        int8=onnx_dir / ONNX_INT8_FILE if quantize else None,
        metadata=metadata,
    )
