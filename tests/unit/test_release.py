"""Release zips of the v2 models (seam: ``build_release_zip``), built under ``tmp_path``."""

from __future__ import annotations

import runpy
import sys
import zipfile
from pathlib import Path

import pytest

from stacktagger.release import RELEASE_MODELS, build_release_zip
from tests.conftest import REPO_ROOT
from tests.fixtures.reports_v2.builders import v2_config


@pytest.fixture
def v2(tmp_project):
    cfg = v2_config(tmp_project)
    model = cfg.paths.models_dir / "naive"
    for rel in ("naive.json", "labels_thresholds.json", "sub/x.bin", "checkpoints/seed-42/last.pt"):
        (model / rel).parent.mkdir(parents=True, exist_ok=True)
        (model / rel).write_bytes(rel.encode())
    (model / "stale.tmp").write_bytes(b"tmp")
    other = cfg.paths.models_dir / "tfidf_linear"
    other.mkdir(parents=True)
    (other / "pipeline.joblib").write_bytes(b"other")
    cfg.paths.metrics_dir.mkdir(parents=True)
    for name in ("naive.json", "naive_test_v1.json"):
        (cfg.paths.metrics_dir / name).write_text(f'{{"file": "{name}"}}', encoding="utf-8")
    card = cfg.root / "docs" / "model_cards" / "naive_v2.md"
    card.parent.mkdir(parents=True)
    card.write_text("# Naive v2\n", encoding="utf-8")
    return cfg


def _names(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as zf:
        return zf.namelist()


def test_the_zip_is_named_after_the_model_and_the_generation(v2, tmp_path):
    out = build_release_zip(v2, "naive", tmp_path / "dist")
    assert out == tmp_path / "dist" / "AUGIE_Enzo_stacktagger_naive_v2.zip"
    assert out.is_file()


def test_the_zip_holds_the_model_the_card_and_the_two_metrics_files(v2, tmp_path):
    names = _names(build_release_zip(v2, "naive", tmp_path))
    assert sorted(names) == sorted(
        [
            "naive/labels_thresholds.json",
            "naive/naive.json",
            "naive/sub/x.bin",
            "MODEL_CARD.md",
            "metrics/naive.json",
            "metrics/naive_test_v1.json",
        ]
    )


def test_checkpoints_temporary_files_and_other_models_are_excluded(v2, tmp_path):
    names = _names(build_release_zip(v2, "naive", tmp_path))
    assert not [n for n in names if "checkpoints" in n or n.endswith(".tmp")]
    assert not [n for n in names if "tfidf_linear" in n]


def test_the_card_content_is_the_v2_model_card(v2, tmp_path):
    with zipfile.ZipFile(build_release_zip(v2, "naive", tmp_path)) as zf:
        assert zf.read("MODEL_CARD.md") == b"# Naive v2\n"
        assert zf.read("metrics/naive_test_v1.json") == b'{"file": "naive_test_v1.json"}'


@pytest.mark.parametrize(
    "missing",
    [
        "docs/model_cards/naive_v2.md",
        "reports/v2/metrics/naive.json",
        "reports/v2/metrics/naive_test_v1.json",
    ],
)
def test_a_missing_element_raises_and_leaves_no_zip(v2, tmp_path, missing):
    (v2.root / missing).unlink()
    out_dir = tmp_path / "dist"
    with pytest.raises(FileNotFoundError, match="naive"):
        build_release_zip(v2, "naive", out_dir)
    assert not list(out_dir.glob("*.zip")) if out_dir.exists() else True


def test_a_missing_model_directory_raises(v2, tmp_path):
    with pytest.raises(FileNotFoundError):
        build_release_zip(v2, "distilbert", tmp_path)


def test_the_zip_is_byte_identical_from_one_build_to_the_next(v2, tmp_path):
    first = build_release_zip(v2, "naive", tmp_path / "a").read_bytes()
    second = build_release_zip(v2, "naive", tmp_path / "b").read_bytes()
    assert first == second


def test_entries_are_sorted(v2, tmp_path):
    names = _names(build_release_zip(v2, "naive", tmp_path))
    assert names == sorted(names)


def test_release_models_are_the_four_registry_models():
    assert set(RELEASE_MODELS) == {"naive", "tfidf_linear", "minilm_linear", "distilbert"}


def test_the_script_prints_the_gh_command_without_running_it(v2, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(v2.root / "configs" / "config_v2.yaml"))
    monkeypatch.setattr(
        sys, "argv", ["package_release_v2.py", "--models", "naive", "--out", str(tmp_path / "dist")]
    )
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(REPO_ROOT / "scripts" / "package_release_v2.py"), run_name="__main__")
    assert exit_info.value.code == 0
    printed = capsys.readouterr().out
    assert "gh release create v2.0.0" in printed
    assert "AUGIE_Enzo_stacktagger_naive_v2.zip" in printed
