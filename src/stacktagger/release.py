"""Release zips of the v2 models: ``AUGIE_Enzo_stacktagger_<model>_v2.zip``.

Each zip holds the model folder of ``models/v2`` (training checkpoints and temporary files left
out), its model card as ``MODEL_CARD.md`` and the metrics of the recent Test and of the Test v1.
Built by ``scripts/package_release_v2.py``, which only prints the ``gh release create`` command.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

from stacktagger.config import Config

logger = logging.getLogger(__name__)

RELEASE_MODELS = ("naive", "tfidf_linear", "minilm_linear", "distilbert")
ZIP_TEMPLATE = "AUGIE_Enzo_stacktagger_{model}_{generation}.zip"
CARD_ENTRY = "MODEL_CARD.md"
_FIXED_DATE = (1980, 1, 1, 0, 0, 0)  # zip epoch: the archive depends on content only


def _model_files(model_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in model_dir.rglob("*")
        if path.is_file()
        and "checkpoints" not in path.relative_to(model_dir).parts
        and path.suffix != ".tmp"
    )


def _require(path: Path, what: str, model: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{what} of {model} not found: {path}")
    return path


def build_release_zip(cfg: Config, model: str, out_dir: Path) -> Path:
    """Write the release zip of ``model`` into ``out_dir`` and return its path.

    Raises:
        FileNotFoundError: the model folder, its model card or one of its two metrics files is
            missing (no zip is written).
    """
    model_dir = cfg.paths.models_dir / model
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model folder of {model} not found: {model_dir}")
    generation = cfg.generation
    card = _require(
        cfg.root / "docs" / "model_cards" / f"{model}_{generation}.md", "model card", model
    )
    metrics = [
        _require(cfg.paths.metrics_dir / f"{model}.json", "recent Test metrics", model),
        _require(cfg.paths.metrics_dir / f"{model}_test_v1.json", "Test v1 metrics", model),
    ]
    entries = {
        f"{model}/{path.relative_to(model_dir).as_posix()}": path
        for path in _model_files(model_dir)
    }
    if not entries:
        raise FileNotFoundError(f"model folder of {model} is empty: {model_dir}")
    entries[CARD_ENTRY] = card
    entries.update({f"metrics/{path.name}": path for path in metrics})

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / ZIP_TEMPLATE.format(model=model, generation=generation)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=_FIXED_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, entries[name].read_bytes())
    logger.info("Release zip written: %s (%d files)", target, len(entries))
    return target
