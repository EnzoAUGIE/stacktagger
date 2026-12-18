"""Val metrics export (T11): strict copy of ``models/<name>/train_meta.json`` into one file.

Seams: ``collect_val_metrics(models_dir)``, ``build_summary``, ``main()`` via
``$STACKTAGGER_CONFIG``.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from stacktagger import export_val
from stacktagger.export_val import build_summary, collect_val_metrics

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_CONFIG = REPO_ROOT / "configs" / "config.yaml"

# Non-round values: any rounding or recomputation would break strict equality.
TRAIN_META = {
    "model": "tfidf_linear",
    "trained_at": "2026-11-30T12:34:56+00:00",
    "train_time_s": 12.345678901,
    "train_device": "cpu",
    "seed": 42,
    "params": {"C": 3.0},
    "n_train": 2473,
    "n_val": 530,
    "val": {
        "classification": {
            "micro_f1": 0.6123456789012345,
            "macro_f1": 0.5987654321098765,
            "samples_f1": 0.5555555555555556,
            "hamming_loss": 0.027777777777777776,
            "per_tag_f1": {"python": 0.7, "c#": 0.6},
        },
        "ranking": {
            "precision_at_1": 0.6603773584905661,
            "precision_at_3": 0.31132075471698117,
            "recall_at_3": 0.7106918238993711,
            "lrap": 0.7012345678901234,
        },
    },
    "mlflow_run_id": "abc",
}

SEEDS = {
    "mean": 0.6405666794574844,
    "std": 0.0033578167614507952,
    "per_seed": [{"seed": 42, "best_epoch": 10, "val_micro_f1": 0.64}],
}


def _write_model(models_dir: Path, name: str, meta: dict, seeds: dict | None = None) -> Path:
    model_dir = models_dir / name
    model_dir.mkdir(parents=True)
    (model_dir / "train_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if seeds is not None:
        (model_dir / export_val.SEEDS_FILE).write_text(json.dumps(seeds), encoding="utf-8")
    return model_dir


def test_values_are_copied_exactly_without_per_tag_f1(tmp_path):
    _write_model(tmp_path, "tfidf_linear", TRAIN_META)

    entry = collect_val_metrics(tmp_path)["tfidf_linear"]

    expected_classification = dict(TRAIN_META["val"]["classification"])
    del expected_classification["per_tag_f1"]
    assert entry["classification"] == expected_classification
    assert entry["ranking"] == TRAIN_META["val"]["ranking"]
    assert entry["n_val"] == 530
    assert entry["trained_at"] == "2026-11-30T12:34:56+00:00"
    assert entry["train_time_s"] == 12.345678901
    assert entry["train_device"] == "cpu"
    assert entry["seeds"] is None


def test_missing_keys_become_null(tmp_path):
    _write_model(tmp_path, "naive", {"model": "naive"})

    entry = collect_val_metrics(tmp_path)["naive"]

    assert entry == {
        "trained_at": None,
        "n_val": None,
        "classification": None,
        "ranking": None,
        "train_time_s": None,
        "train_device": None,
        "seeds": None,
    }


def test_seeds_are_copied_from_train_meta_first(tmp_path):
    from_meta = {**SEEDS, "mean": 0.6111111111111112}
    _write_model(tmp_path, "distilbert", {**TRAIN_META, "seeds": from_meta}, seeds=SEEDS)

    assert collect_val_metrics(tmp_path)["distilbert"]["seeds"] == from_meta


def test_seeds_fall_back_to_the_seeds_file(tmp_path):
    _write_model(tmp_path, "distilbert", TRAIN_META, seeds=SEEDS)

    assert collect_val_metrics(tmp_path)["distilbert"]["seeds"] == SEEDS


def test_unreadable_train_meta_is_skipped_with_a_warning(tmp_path, caplog):
    _write_model(tmp_path, "tfidf_linear", TRAIN_META)
    broken = tmp_path / "naive"
    broken.mkdir()
    (broken / "train_meta.json").write_text("{not json", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="stacktagger.export_val"):
        models = collect_val_metrics(tmp_path)

    assert list(models) == ["tfidf_linear"]
    assert any("naive" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def test_models_are_sorted_by_name_and_dirs_without_train_meta_ignored(tmp_path):
    for name in ["tfidf_linear", "distilbert", "naive"]:
        _write_model(tmp_path, name, TRAIN_META)
    (tmp_path / "similarity_index").mkdir()

    assert list(collect_val_metrics(tmp_path)) == ["distilbert", "naive", "tfidf_linear"]


def test_missing_models_dir_gives_no_model(tmp_path):
    assert collect_val_metrics(tmp_path / "absent") == {}


def test_summary_envelope_is_versioned_and_marked_val():
    summary = build_summary({"naive": {"n_val": 1}})
    assert summary["schema_version"] == 1
    assert summary["split"] == "val"
    assert summary["models"] == {"naive": {"n_val": 1}}
    assert summary["generated_at"].endswith("Z")
    assert "train_meta.json" in summary["source"]


# --- main() through $STACKTAGGER_CONFIG ----------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    raw = yaml.safe_load(REAL_CONFIG.read_text(encoding="utf-8"))
    config_path = tmp_path / "configs" / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(config_path))
    return tmp_path


def test_main_writes_the_summary_from_the_configured_paths(project):
    _write_model(project / "models", "tfidf_linear", TRAIN_META)

    assert export_val.main([]) == 0

    target = project / "reports" / "val_metrics.json"
    text = target.read_text(encoding="utf-8")
    assert text.endswith("\n")
    written = json.loads(text)
    assert written["schema_version"] == 1
    expected = TRAIN_META["val"]["classification"]["micro_f1"]
    assert written["models"]["tfidf_linear"]["classification"]["micro_f1"] == expected


def test_main_without_models_keeps_the_existing_file_and_returns_0(project, capfd):
    target = project / "reports" / "val_metrics.json"
    target.parent.mkdir(parents=True)
    target.write_text('{"keep": true}\n', encoding="utf-8")

    # main() calls setup_logging(force=True), which replaces caplog's handler: read stderr.
    assert export_val.main([]) == 0

    assert target.read_text(encoding="utf-8") == '{"keep": true}\n'
    assert "WARNING stacktagger.export_val" in capfd.readouterr().err


def test_module_does_not_import_torch_nor_distilbert():
    code = (
        "import sys, stacktagger.export_val; "
        "bad = [m for m in ('torch', 'stacktagger.models.distilbert') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_evaluate_target_also_exports_val_metrics():
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    start = makefile.index(next(line for line in makefile if line.startswith("evaluate:")))
    recipe = makefile[start + 1 : start + 3]
    assert any("stacktagger.export_val" in line for line in recipe)
    assert any(line.startswith("val-summary:") for line in makefile)


def test_committed_val_metrics_covers_the_four_models():
    summary = json.loads((REPO_ROOT / "reports" / "val_metrics.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == 1
    assert set(summary["models"]) == {"naive", "tfidf_linear", "minilm_linear", "distilbert"}
    assert summary["models"]["distilbert"]["seeds"] is not None
    assert all("per_tag_f1" not in entry["classification"] for entry in summary["models"].values())


# --- Val broken down by labelled / out-of-space questions (v2, T28) -----------------------------

VAL_LABELLED = {
    "n": 1100,
    "classification": {
        "micro_f1": 0.6234567890123456,
        "macro_f1": 0.5,
        "samples_f1": 0.6,
        "hamming_loss": 0.03,
        "per_tag_f1": {"python": 0.7},
    },
    "ranking": {"precision_at_1": 0.66, "precision_at_3": 0.31, "recall_at_3": 0.71, "lrap": 0.7},
}
VAL_OUT_OF_SPACE = {
    "n_questions": 253,
    "rate_any_prediction": 0.1234567890123,
    "mean_predicted_labels": 0.15,
    "top_predicted_tags": [{"tag": "python", "n_questions": 12}],
}


def test_labelled_and_out_of_space_sections_are_copied_without_per_tag_f1(tmp_path):
    meta = {**TRAIN_META, "val_labelled": VAL_LABELLED, "val_out_of_space": VAL_OUT_OF_SPACE}
    _write_model(tmp_path, "tfidf_linear", meta)

    entry = collect_val_metrics(tmp_path)["tfidf_linear"]

    expected = {**VAL_LABELLED, "classification": dict(VAL_LABELLED["classification"])}
    del expected["classification"]["per_tag_f1"]
    assert entry["val_labelled"] == expected
    assert entry["val_out_of_space"] == VAL_OUT_OF_SPACE


def test_v1_entries_keep_their_schema_without_the_new_sections(tmp_path):
    _write_model(tmp_path, "tfidf_linear", TRAIN_META)
    entry = collect_val_metrics(tmp_path)["tfidf_linear"]
    assert "val_labelled" not in entry and "val_out_of_space" not in entry


def test_the_v2_subdirectory_of_models_is_not_taken_for_a_model(tmp_path):
    _write_model(tmp_path, "naive", TRAIN_META)
    _write_model(tmp_path / "v2", "naive", TRAIN_META)
    assert list(collect_val_metrics(tmp_path)) == ["naive"]
