"""Atomic, fingerprinted training checkpoints (standard library and NumPy only, no torch).

A checkpoint directory holds versioned files (``e0007.last.safetensors``...) and one commit point,
``checkpoint.json``, rewritten last through a temporary file and ``os.replace``. A crash at any
moment therefore leaves the previous checkpoint loadable: files not referenced by
``checkpoint.json`` are orphans and are garbage-collected after the next commit.

Tensor serialisation stays in the model: ``commit`` receives *writers* (``Path -> None``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
CHECKPOINT_FILE = "checkpoint.json"


class CheckpointError(ValueError):
    """Unreadable ``checkpoint.json``, unknown format version or missing referenced file."""


class CheckpointMismatchError(CheckpointError):
    """The checkpoint was written for another configuration, data or seed."""


def data_fingerprint(
    X_train: list[str], Y_train: np.ndarray, X_val: list[str], Y_val: np.ndarray
) -> str:
    """SHA-256 (hex) of a canonical JSON of the titles and label matrices, train then val."""
    payload = {
        "train": [list(X_train), np.asarray(Y_train).astype(np.int8).tolist()],
        "val": [list(X_val), np.asarray(Y_val).astype(np.int8).tolist()],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Checkpoint:
    """A committed checkpoint.

    Attributes:
        epoch: last completed epoch (1-based).
        finished: the seed is done (early stop or ``max_epochs``): nothing to train on resume.
        meta: JSON training state chosen by the model.
        files: role -> absolute path of the file holding it.
    """

    epoch: int
    finished: bool
    meta: dict[str, Any]
    files: dict[str, Path]


def _json_roundtrip(value: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(value))


def _fsync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class CheckpointStore:
    """Read and write the checkpoint of one training run (one directory)."""

    def __init__(self, directory: Path, fingerprint: dict[str, Any]) -> None:
        self.directory = Path(directory)
        self._fingerprint = _json_roundtrip(fingerprint)

    @property
    def _commit_path(self) -> Path:
        return self.directory / CHECKPOINT_FILE

    def _read(self) -> dict[str, Any] | None:
        if not self._commit_path.is_file():
            return None
        try:
            raw = json.loads(self._commit_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CheckpointError(f"Unreadable {self._commit_path}: {exc}") from exc
        if not isinstance(raw, dict) or raw.get("format_version") != FORMAT_VERSION:
            version = raw.get("format_version") if isinstance(raw, dict) else None
            raise CheckpointError(
                f"Unsupported checkpoint format_version {version!r} (expected {FORMAT_VERSION})"
            )
        return raw

    def load(self) -> Checkpoint | None:
        """Return the committed checkpoint, or ``None`` when there is none yet.

        Raises:
            CheckpointMismatchError: the fingerprint differs; the message lists the keys.
            CheckpointError: the commit file is unreadable, or a referenced file is missing.
        """
        raw = self._read()
        if raw is None:
            return None
        stored = raw.get("fingerprint")
        if stored != self._fingerprint:
            stored = stored if isinstance(stored, dict) else {}
            keys = sorted(
                key
                for key in set(stored) | set(self._fingerprint)
                if stored.get(key) != self._fingerprint.get(key)
            )
            raise CheckpointMismatchError(
                f"Checkpoint in {self.directory} is incompatible with the current run "
                f"(differing keys: {keys}). Nothing was deleted: restore the original "
                "configuration and data, or train without --resume."
            )
        try:
            files = {role: self.directory / name for role, name in raw["files"].items()}
            epoch, finished, meta = int(raw["epoch"]), bool(raw["finished"]), dict(raw["meta"])
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise CheckpointError(f"Malformed {self._commit_path}: {exc!r}") from exc
        missing = sorted(role for role, path in files.items() if not path.is_file())
        if missing:
            raise CheckpointError(f"Checkpoint file(s) missing in {self.directory}: {missing}")
        return Checkpoint(epoch=epoch, finished=finished, meta=meta, files=files)

    def commit(
        self,
        epoch: int,
        *,
        finished: bool,
        meta: dict[str, Any],
        writers: Mapping[str, Callable[[Path], None]],
        keep: Iterable[str] = (),
    ) -> Checkpoint:
        """Write a new checkpoint; ``checkpoint.json`` is replaced last (the commit point).

        Args:
            epoch: last completed epoch (1-based).
            finished: the seed is done.
            meta: JSON-serialisable training state.
            writers: role -> function writing that role's file at the given path.
            keep: roles carried over, unchanged, from the previous checkpoint.

        Raises:
            CheckpointError: a ``keep`` role is absent from the previous checkpoint.
        """
        keep = tuple(keep)
        previous = self._read() if keep else None
        previous_files = previous["files"] if previous else {}
        absent = [role for role in keep if role not in previous_files]
        if absent:
            raise CheckpointError(f"Cannot keep role(s) absent from the checkpoint: {absent}")

        self.directory.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {role: previous_files[role] for role in keep}
        for role, write in writers.items():
            final = f"e{epoch:04d}.{role}"
            tmp = self.directory / f"{final}.tmp"
            write(tmp)
            _fsync_path(tmp)
            os.replace(tmp, self.directory / final)
            files[role] = final

        document = {
            "format_version": FORMAT_VERSION,
            "fingerprint": self._fingerprint,
            "epoch": epoch,
            "finished": finished,
            "files": files,
            "meta": meta,
            "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        tmp_commit = self.directory / f"{CHECKPOINT_FILE}.tmp"
        with tmp_commit.open("w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_commit, self._commit_path)
        self._collect_garbage(set(files.values()))
        return Checkpoint(
            epoch=epoch,
            finished=finished,
            meta=_json_roundtrip(meta),
            files={role: self.directory / name for role, name in files.items()},
        )

    def _collect_garbage(self, referenced: set[str]) -> None:
        for path in self.directory.iterdir():
            if path.is_file() and path.name != CHECKPOINT_FILE and path.name not in referenced:
                path.unlink()

    def clear(self) -> None:
        """Remove the whole directory (no error when it does not exist)."""
        shutil.rmtree(self.directory, ignore_errors=True)


def dir_size_mb(path: Path, *, exclude: Path | None = None) -> float:
    """Size of the files under ``path`` in decimal MB (bytes / 1e6), skipping ``exclude``.

    Training checkpoints live inside the shipped model directory; they are not part of the
    shipped model, so callers pass the checkpoint directory as ``exclude``.
    """
    skipped = exclude.resolve() if exclude is not None else None
    total = 0
    for file in path.rglob("*"):
        if not file.is_file():
            continue
        if skipped is not None and skipped in file.resolve().parents:
            continue
        total += file.stat().st_size
    return total / 1_000_000
