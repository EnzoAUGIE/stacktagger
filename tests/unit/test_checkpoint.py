"""``CheckpointStore``: atomic commit, fingerprint, garbage collection (no torch needed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from stacktagger.models.checkpoint import (
    CHECKPOINT_FILE,
    Checkpoint,
    CheckpointError,
    CheckpointMismatchError,
    CheckpointStore,
    data_fingerprint,
    dir_size_mb,
)

FINGERPRINT = {"seed": 42, "params": {"max_epochs": 3}, "data": "abc"}


def _writer(content: str):
    def write(path: Path) -> None:
        path.write_text(content, encoding="utf-8")

    return write


def _names(directory: Path) -> set[str]:
    return {p.name for p in directory.iterdir()}


@pytest.fixture
def store(tmp_path: Path) -> CheckpointStore:
    return CheckpointStore(tmp_path / "seed-42", FINGERPRINT)


def test_load_is_none_without_checkpoint(store):
    assert store.load() is None


def test_commit_then_load_roundtrips_state_and_files(store):
    committed = store.commit(
        2, finished=False, meta={"history": [1, 2]}, writers={"last.bin": _writer("L2")}
    )
    loaded = store.load()
    assert isinstance(loaded, Checkpoint)
    assert (loaded.epoch, loaded.finished, loaded.meta) == (2, False, {"history": [1, 2]})
    assert loaded == committed
    assert loaded.files["last.bin"].name == "e0002.last.bin"
    assert loaded.files["last.bin"].read_text() == "L2"


def test_commit_garbage_collects_the_previous_epoch_files(store):
    store.commit(1, finished=False, meta={}, writers={"last.bin": _writer("L1")})
    store.commit(2, finished=False, meta={}, writers={"last.bin": _writer("L2")})
    assert _names(store.directory) == {CHECKPOINT_FILE, "e0002.last.bin"}


def test_keep_carries_a_role_over_from_the_previous_checkpoint(store):
    store.commit(
        1, finished=False, meta={}, writers={"last.bin": _writer("L1"), "best.bin": _writer("B1")}
    )
    store.commit(2, finished=False, meta={}, writers={"last.bin": _writer("L2")}, keep=["best.bin"])
    loaded = store.load()
    assert loaded.files["best.bin"].name == "e0001.best.bin"
    assert loaded.files["best.bin"].read_text() == "B1"
    assert loaded.files["last.bin"].read_text() == "L2"


def test_finished_checkpoint_keeps_only_best(store):
    store.commit(
        3, finished=False, meta={}, writers={"last.bin": _writer("L"), "best.bin": _writer("B")}
    )
    store.commit(4, finished=True, meta={}, writers={}, keep=["best.bin"])
    loaded = store.load()
    assert loaded.finished and set(loaded.files) == {"best.bin"}
    assert _names(store.directory) == {CHECKPOINT_FILE, "e0003.best.bin"}


def test_keep_of_an_unknown_role_is_refused(store):
    with pytest.raises(CheckpointError, match="best.bin"):
        store.commit(1, finished=False, meta={}, writers={}, keep=["best.bin"])


def test_crash_while_writing_leaves_the_previous_checkpoint_loadable(store):
    store.commit(1, finished=False, meta={"n": 1}, writers={"last.bin": _writer("L1")})

    def crash(path: Path) -> None:
        path.write_text("partial")
        raise RuntimeError("power cut")

    with pytest.raises(RuntimeError):
        store.commit(2, finished=False, meta={"n": 2}, writers={"last.bin": crash})

    loaded = store.load()
    assert loaded.epoch == 1 and loaded.meta == {"n": 1}
    assert loaded.files["last.bin"].read_text() == "L1"

    # the orphan of the crashed attempt is removed by the next successful commit
    store.commit(2, finished=False, meta={"n": 2}, writers={"last.bin": _writer("L2")})
    assert _names(store.directory) == {CHECKPOINT_FILE, "e0002.last.bin"}


def test_mismatching_fingerprint_is_refused_and_deletes_nothing(store):
    store.commit(1, finished=False, meta={}, writers={"last.bin": _writer("L1")})
    other = CheckpointStore(store.directory, {**FINGERPRINT, "seed": 7, "data": "zzz"})
    with pytest.raises(CheckpointMismatchError, match=r"\['data', 'seed'\]"):
        other.load()
    assert _names(store.directory) == {CHECKPOINT_FILE, "e0001.last.bin"}


def test_mismatch_is_a_checkpoint_error(store):
    assert issubclass(CheckpointMismatchError, CheckpointError)


def test_unknown_format_version_is_refused(store):
    store.commit(1, finished=False, meta={}, writers={})
    path = store.directory / CHECKPOINT_FILE
    doc = json.loads(path.read_text())
    doc["format_version"] = 99
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="format_version"):
        store.load()


def test_unreadable_commit_file_is_refused(store):
    store.directory.mkdir(parents=True)
    (store.directory / CHECKPOINT_FILE).write_text("{not json")
    with pytest.raises(CheckpointError, match="Unreadable"):
        store.load()


def test_missing_referenced_file_is_refused(store):
    committed = store.commit(1, finished=False, meta={}, writers={"last.bin": _writer("L")})
    committed.files["last.bin"].unlink()
    with pytest.raises(CheckpointError, match=r"last\.bin"):
        store.load()


def test_malformed_commit_file_is_refused(store):
    store.commit(1, finished=False, meta={}, writers={})
    path = store.directory / CHECKPOINT_FILE
    doc = json.loads(path.read_text())
    del doc["epoch"]
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="Malformed"):
        store.load()


def test_clear_removes_the_directory_and_tolerates_absence(store):
    store.clear()
    store.commit(1, finished=False, meta={}, writers={"last.bin": _writer("L")})
    store.clear()
    assert not store.directory.exists()


def test_data_fingerprint_changes_with_titles_and_labels_only():
    Y = np.array([[1, 0], [0, 1]])
    base = data_fingerprint(["a b c", "d e f"], Y, ["g h i"], Y[:1])
    assert base == data_fingerprint(["a b c", "d e f"], Y.astype(np.int64), ["g h i"], Y[:1])
    assert base != data_fingerprint(["a b c", "d e F"], Y, ["g h i"], Y[:1])
    assert base != data_fingerprint(["a b c", "d e f"], Y[::-1], ["g h i"], Y[:1])
    assert base != data_fingerprint(["a b c", "d e f"], Y, ["g h i"], Y[1:])


def test_dir_size_excludes_the_checkpoints_subfolder(tmp_path):
    (tmp_path / "model.bin").write_bytes(b"x" * 1000)
    ckpt = tmp_path / "checkpoints" / "seed-1"
    ckpt.mkdir(parents=True)
    (ckpt / "big.bin").write_bytes(b"y" * 5000)
    assert dir_size_mb(tmp_path) == pytest.approx(0.006)
    assert dir_size_mb(tmp_path, exclude=tmp_path / "checkpoints") == pytest.approx(0.001)
