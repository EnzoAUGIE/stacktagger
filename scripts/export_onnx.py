"""Export the MiniLM encoder of ``minilm_linear`` to ONNX (T26, ``make export-onnx``).

Offline, from ``models/minilm_linear/encoder/``; needs the ``dl`` and ``serve`` extras.

    uv run python scripts/export_onnx.py                 # fp32 and int8 candidate
    uv run python scripts/export_onnx.py --no-quantize   # fp32 only
"""

from __future__ import annotations

import argparse

from stacktagger.config import load_config, setup_logging
from stacktagger.export.onnx_export import export_encoder
from stacktagger.models.minilm_linear import ENCODER_DIR, MiniLMLinearModel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-quantize", action="store_true", help="skip the int8 candidate")
    args = parser.parse_args(argv)

    cfg = load_config()
    setup_logging()
    name = MiniLMLinearModel.name
    export_encoder(
        cfg.paths.models_dir / name / ENCODER_DIR,
        opset=cfg.encoder.onnx.opset,
        quantize=not args.no_quantize,
        source_encoder=cfg.models[name]["encoder"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
