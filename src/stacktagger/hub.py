"""Hugging Face Hub exchange of the served artefacts (T24, T26): download at startup, publication.

``huggingface_hub`` is imported lazily (it ships with the ``dl`` extra, not with CI's). This
module never reads, names or logs a token: ``huggingface_hub`` finds the user's own credentials
(or the Space secret) by itself.

Environment (deployment settings, documented exception to rule 6 like ``API_URL``):
``STACKTAGGER_MODELS_REPO`` (empty or unset: no download, local ``models/`` is used) and
``STACKTAGGER_MODELS_REVISION`` (a commit SHA is recommended).
"""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stacktagger.config import Config
from stacktagger.models.encoder_onnx import ONNX_DIR, ONNX_META_FILE
from stacktagger.models.minilm_linear import ENCODER_DIR, MiniLMLinearModel

logger = logging.getLogger(__name__)

MODELS_REPO_ENV = "STACKTAGGER_MODELS_REPO"
MODELS_REVISION_ENV = "STACKTAGGER_MODELS_REVISION"
DEFAULT_REVISION = "main"
# Never published nor downloaded: training checkpoints (T21) and temporary files.
IGNORE_PATTERNS = ["*/checkpoints/*", "checkpoints/*", "*.tmp"]
# Encoder files that the other backend never reads, hence never downloads (T26).
BACKEND_IGNORE_PATTERNS = {
    "onnx": [f"*/{ENCODER_DIR}/model.safetensors", f"*/{ENCODER_DIR}/pytorch_model.bin"],
    "torch": [f"*/{ENCODER_DIR}/{ONNX_DIR}/*"],
}
MODEL_CARD_FILE = "README.md"
ONNX_COMMIT_MESSAGE = "Ajout de l'encodeur ONNX de minilm_linear (T26)"


def hub_subfolder(cfg: Config) -> str:
    """Folder of the models repository holding this generation: none for v1, ``v2`` for v2."""
    return "" if cfg.generation == "v1" else cfg.generation


def _in_repo(cfg: Config, name: str) -> str:
    """Path of ``name`` (relative to ``models_dir``) in the repository."""
    sub = hub_subfolder(cfg)
    return f"{sub}/{name}" if sub else name


def _upload_options(cfg: Config) -> dict[str, str]:
    """``path_in_repo`` of the uploads: only passed for a sub-folder, so v1 calls are unchanged."""
    sub = hub_subfolder(cfg)
    return {"path_in_repo": sub} if sub else {}


def _similarity_dir(cfg: Config) -> str:
    """Name of the similarity index folder relative to ``models_dir``."""
    try:
        return cfg.paths.similarity_index.relative_to(cfg.paths.models_dir).as_posix()
    except ValueError:
        return cfg.paths.similarity_index.name


def artifact_patterns(cfg: Config, models: Sequence[str], *, similarity: bool) -> list[str]:
    """``allow_patterns`` of the given models (and of the similarity index) under ``models/``."""
    patterns = [f"{name}/*" for name in models]
    if similarity:
        patterns.append(f"{_similarity_dir(cfg)}/*")
    return patterns


@dataclass(frozen=True)
class FetchOutcome:
    ok: bool
    reason: str  # short and client-safe


def fetch_artifacts(
    cfg: Config,
    models: Sequence[str],
    *,
    similarity: bool,
    repo_id: str | None,
    revision: str | None,
    downloader: Callable[..., Any] | None = None,
) -> FetchOutcome:
    """Download the served artefacts into ``models_dir``; never raises (Degraded mode instead).

    Without ``repo_id`` nothing is downloaded (local mode: ``models/`` is mounted or already
    filled). For the v2 generation the files live under ``v2/`` of the repository and are
    written next to ``models_dir`` (``models/v2/...``).
    """
    if not repo_id:
        logger.info("%s not set: Hub download skipped, using local models", MODELS_REPO_ENV)
        return FetchOutcome(ok=False, reason="dépôt de modèles non configuré")
    if not revision:
        logger.warning(
            "%s not set: following %r, pin a commit SHA for reproducible deployments",
            MODELS_REVISION_ENV,
            DEFAULT_REVISION,
        )
    if downloader is None:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            logger.warning("huggingface_hub is not installed: Hub download skipped")
            return FetchOutcome(ok=False, reason="huggingface_hub absent")
        downloader = snapshot_download
    sub = hub_subfolder(cfg)
    local_dir = cfg.paths.models_dir.parent if sub else cfg.paths.models_dir
    try:
        downloader(
            repo_id=repo_id,
            repo_type="model",
            revision=revision or DEFAULT_REVISION,
            local_dir=str(local_dir),
            allow_patterns=[
                _in_repo(cfg, pattern)
                for pattern in artifact_patterns(cfg, models, similarity=similarity)
            ],
            ignore_patterns=IGNORE_PATTERNS + BACKEND_IGNORE_PATTERNS[cfg.encoder.backend],
        )
    except Exception as exc:  # network, 404, auth...: the API must still start
        logger.warning("Hub download of %s failed: %s: %s", repo_id, type(exc).__name__, exc)
        return FetchOutcome(ok=False, reason="téléchargement impossible")
    logger.info("Artefacts of %s downloaded into %s", repo_id, cfg.paths.models_dir)
    return FetchOutcome(ok=True, reason="")


# --- Publication ---------------------------------------------------------------------------


def _unpublished_onnx(cfg: Config) -> list[str]:
    """Files of the ONNX folder that no publication may upload (paths under ``models/``).

    Everything but what ``onnx_artifacts`` names: in particular the graph rejected by the parity
    check (``make export-onnx`` leaves it next to the selected one).
    """
    root = cfg.paths.models_dir
    folder = root / MiniLMLinearModel.name / ENCODER_DIR / ONNX_DIR
    wanted = set(onnx_artifacts(cfg))
    names = (p.relative_to(root).as_posix() for p in folder.rglob("*") if p.is_file())
    return sorted(name for name in names if name not in wanted)


def list_artifacts(cfg: Config, models: Sequence[str], *, similarity: bool) -> list[Path]:
    """Files under ``models_dir`` that a publication of ``models`` would upload (sorted)."""
    root = cfg.paths.models_dir
    folders = list(models) + ([_similarity_dir(cfg)] if similarity else [])
    unpublished = set(_unpublished_onnx(cfg))
    files: list[Path] = []
    for folder in folders:
        for path in (root / folder).rglob("*"):
            parts = path.relative_to(root).parts
            if (
                path.is_file()
                and "checkpoints" not in parts
                and path.suffix != ".tmp"
                and "/".join(parts) not in unpublished
            ):
                files.append(path)
    return sorted(files)


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def build_model_card(cfg: Config, models: Sequence[str], *, repo_id: str) -> str:
    """``README.md`` of the models repository.

    Written from ``docs/model_cards/<model>.md`` and ``reports/metrics/<model>.json`` only: every
    number is copied from a JSON file generated by the code. For v2 the cards are
    ``<model>_v2.md`` and the metrics are those of the labelled questions of the recent Test.
    """
    cards_dir = cfg.root / "docs" / "model_cards"
    suffix = "" if cfg.generation == "v1" else f"_{cfg.generation}"
    metrics_title = (
        "## Métriques sur le Test"
        if cfg.generation == "v1"
        else "## Métriques sur le test récent (questions étiquetées)"
    )
    lines = [
        "---",
        "library_name: scikit-learn",
        "pipeline_tag: text-classification",
        "tags:",
        "  - multi-label-classification",
        "  - stack-overflow",
        "  - tag-recommendation",
        "language: en",
        "---",
        "",
        "# StackTagger : modèles de recommandation de tags Stack Overflow",
        "",
        f"Dépôt `{repo_id}` : artefacts servis par l'API du projet StackTagger (PoC du cours "
        "EPF « From PoC to Prod »). Entrée : le titre d'une question ; sortie : des tags "
        "parmi les 30 plus fréquents. Les chiffres viennent de `reports/metrics/*.json`.",
        "",
        metrics_title,
        "",
        "| Modèle | micro-F1 | macro-F1 | P@1 | R@3 |",
        "|---|---|---|---|---|",
    ]
    for name in models:
        metrics = _read_json(cfg.paths.metrics_dir / f"{name}.json")
        if metrics is None:
            lines.append(f"| {name} | n/d | n/d | n/d | n/d |")
            continue
        classification = metrics.get("classification", {})
        ranking = metrics.get("ranking", {})
        cells = [
            classification.get("micro_f1"),
            classification.get("macro_f1"),
            ranking.get("precision_at_1"),
            ranking.get("recall_at_3"),
        ]
        lines.append(
            f"| {name} | " + " | ".join("n/d" if c is None else f"{c:.3f}" for c in cells) + " |"
        )
    for name in models:
        card = cards_dir / f"{name}{suffix}.md"
        if not card.exists():
            continue
        body = card.read_text(encoding="utf-8").rstrip().splitlines()
        lines += ["", "---", ""]
        lines += [("#" + line) if line.startswith("#") else line for line in body]
    return "\n".join(lines) + "\n"


def publish_artifacts(
    cfg: Config,
    models: Sequence[str],
    *,
    similarity: bool,
    repo_id: str,
    private: bool = False,
    push: bool = False,
    api: Any | None = None,
) -> list[Path]:
    """Upload the artefacts and the model card to a Hub model repository.

    Returns the files concerned. ``push=False`` is a dry run (no import of the Hub client, no
    network). ``api`` is a ``huggingface_hub.HfApi``-like object (injected in tests).
    """
    files = list_artifacts(cfg, models, similarity=similarity)
    if not push:
        return files
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(cfg.paths.models_dir),
        allow_patterns=artifact_patterns(cfg, models, similarity=similarity),
        ignore_patterns=IGNORE_PATTERNS + _unpublished_onnx(cfg),
        commit_message="Publication des modèles StackTagger",
        **_upload_options(cfg),
    )
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / MODEL_CARD_FILE).write_text(
            build_model_card(cfg, models, repo_id=repo_id), encoding="utf-8"
        )
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=tmp,
            allow_patterns=[MODEL_CARD_FILE],
            commit_message="Model card générée depuis docs/model_cards et reports/metrics",
            **_upload_options(cfg),
        )
    return files


def onnx_artifacts(cfg: Config) -> list[str]:
    """Paths, under ``models/``, of the ONNX files the API needs: metadata and configured graph."""
    folder = f"{MiniLMLinearModel.name}/{ENCODER_DIR}/{ONNX_DIR}"
    return [f"{folder}/{ONNX_META_FILE}", f"{folder}/{cfg.encoder.onnx.file}"]


def onnx_repo_files(cfg: Config) -> list[str]:
    """Paths of the ONNX files in the repository (under ``v2/`` for the v2 generation)."""
    return [_in_repo(cfg, name) for name in onnx_artifacts(cfg)]


@dataclass(frozen=True)
class PublishOutcome:
    files: list[Path]
    commit_sha: str | None  # None for a dry run


def publish_onnx(
    cfg: Config, *, repo_id: str, push: bool = False, api: Any | None = None
) -> PublishOutcome:
    """Add the ONNX encoder, and nothing else, to the existing model repository.

    ``push=False`` is a dry run (no import of the Hub client, no network).

    Raises:
        FileNotFoundError: if the encoder has not been exported.
    """
    names = onnx_artifacts(cfg)
    files = [cfg.paths.models_dir / name for name in names]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run `make export-onnx` first.")
    if not push:
        return PublishOutcome(files, None)
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(cfg.paths.models_dir),
        allow_patterns=names,
        commit_message=ONNX_COMMIT_MESSAGE,
        **_upload_options(cfg),
    )
    return PublishOutcome(files, commit.oid)


def list_revision_files(repo_id: str, revision: str, api: Any | None = None) -> list[str]:
    """Files of a revision of a model repository (read only)."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    return list(api.list_repo_files(repo_id=repo_id, repo_type="model", revision=revision))


def deploy_space(
    folder: Path,
    space_id: str,
    *,
    push: bool = False,
    api: Any | None = None,
) -> list[str]:
    """Create the Docker Space if it does not exist and upload ``folder`` to it.

    Returns the relative files of ``folder``. ``push=False`` is a dry run. No token is read
    here: the Hub client uses the user's own credentials.
    """
    files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    if not push:
        return files
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    api.create_repo(repo_id=space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(
        repo_id=space_id,
        repo_type="space",
        folder_path=str(folder),
        commit_message="Déploiement StackTagger",
    )
    return files
