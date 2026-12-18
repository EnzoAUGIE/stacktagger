"""Single opening of the v2 recent Test (seam: ``evaluate_v2``, ``main``), with fake models.

Models are injected through ``load``: the v1 fake predicts every label (threshold 0), the v2 fake
is a keyword model, so the two generations differ on the Negatives.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from stacktagger import evaluate_v2 as module
from stacktagger.config import load_base_config
from stacktagger.data.load import SplitData, load_labels, load_split
from stacktagger.data.make_dataset_v2 import build_dataset_v2
from stacktagger.evaluate_v2 import TestAlreadyOpenedError, evaluate_v2, main
from stacktagger.metrics import labelled_mask
from stacktagger.models.registry import available_models
from tests.fixtures.fake_models import KeywordModel
from tests.fixtures.v2_project import build_v2_project

NOTE = "informatif, déjà consulté"


class _Loader:
    """``load(name, cfg)`` returning one fake model per (name, generation), kept for checks."""

    def __init__(self) -> None:
        self.models: dict[tuple[str, str], KeywordModel] = {}

    def __call__(self, name: str, cfg):
        model = KeywordModel(load_labels(cfg), {}, 0)
        if cfg.generation == "v1":
            model.thresholds = np.zeros(len(model.labels))  # predicts every label
        self.models[(name, cfg.generation)] = model
        return model


@pytest.fixture
def v2(tmp_project):
    cfg = build_v2_project(tmp_project, negative_keyword="string", n_used_labels=3)
    build_dataset_v2(cfg)
    return cfg


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _paths(cfg):
    out = []
    for name in available_models():
        out += [
            cfg.paths.metrics_dir / f"{name}.json",
            cfg.paths.metrics_dir / f"{name}_v1_on_test_recent.json",
            cfg.paths.metrics_dir / f"{name}_test_v1.json",
        ]
    return out


def _negative_ids(cfg) -> list[str]:
    test = load_split(cfg, "test")
    return sorted(
        str(i) for i, keep in zip(test.post_ids, labelled_mask(test.Y), strict=True) if not keep
    )


def test_twelve_files_are_written_and_returned(v2):
    written = evaluate_v2(v2, load=_Loader())
    assert sorted(written) == sorted(_paths(v2))
    assert len(written) == 12 and all(p.is_file() for p in written)


def test_test_v1_files_carry_the_exact_informative_mention(v2):
    evaluate_v2(v2, load=_Loader())
    for name in available_models():
        result = _read(v2.paths.metrics_dir / f"{name}_test_v1.json")
        assert result["split"] == "test_v1"
        assert result["extra"] == {"informative": True, "note": NOTE}
        assert result["n_samples"] == len(load_split(load_base_config(v2), "test").titles)


def test_recent_files_cover_the_labelled_questions_and_the_negatives(v2):
    evaluate_v2(v2, load=_Loader())
    test = load_split(v2, "test")
    mask = labelled_mask(test.Y)
    for name in available_models():
        for file, generation in ((f"{name}.json", "v2"), (f"{name}_v1_on_test_recent.json", "v1")):
            result = _read(v2.paths.metrics_dir / file)
            assert result["split"] == "test_recent"
            assert result["n_samples"] == int(mask.sum())
            extra = result["extra"]
            assert extra["generation"] == generation
            assert extra["test_part"] == "labelled"
            assert extra["test_composition"] == {
                "n_labelled": int(mask.sum()),
                "n_negative": int((~mask).sum()),
            }
            assert extra["out_of_space_test"]["n_questions"] == int((~mask).sum())


def test_out_of_space_rate_matches_a_hand_built_case(v2):
    evaluate_v2(v2, load=_Loader())
    test = load_split(v2, "test")
    negatives = [t for t, keep in zip(test.titles, labelled_mask(test.Y), strict=True) if not keep]
    flagged = sum("string" in t for t in negatives)
    assert 0 < flagged < len(negatives)
    v2_oos = _read(v2.paths.metrics_dir / "naive.json")["extra"]["out_of_space_test"]
    v1_oos = _read(v2.paths.metrics_dir / "naive_v1_on_test_recent.json")["extra"][
        "out_of_space_test"
    ]
    assert v2_oos["rate_any_prediction"] == pytest.approx(flagged / len(negatives))
    assert v2_oos["top_predicted_tags"] == [{"tag": "string", "n_questions": flagged}]
    assert v1_oos["rate_any_prediction"] == 1.0  # the v1 fake predicts every label
    low, high = v2_oos["rate_ci95"]
    assert low <= v2_oos["rate_any_prediction"] <= high
    boot = v2.evaluation.bootstrap
    assert (v2_oos["n_resamples"], v2_oos["confidence"]) == (boot.n_resamples, boot.confidence)


def test_both_generations_are_compared_on_the_same_negatives(v2):
    evaluate_v2(v2, load=_Loader())
    expected = hashlib.sha256("\n".join(_negative_ids(v2)).encode("utf-8")).hexdigest()
    for name in available_models():
        for file in (f"{name}.json", f"{name}_v1_on_test_recent.json"):
            assert (
                _read(v2.paths.metrics_dir / file)["extra"]["out_of_space_post_ids_sha256"]
                == expected
            )


def test_macro_f1_on_present_labels_ignores_an_absent_label(v2):
    evaluate_v2(v2, load=_Loader())
    test = load_split(v2, "test")
    support = test.Y[labelled_mask(test.Y)].sum(axis=0)
    assert (support == 0).any() and (support > 0).any()  # two labels never occur in the recent test
    result = _read(v2.paths.metrics_dir / "naive.json")
    extra, per_tag = result["extra"], result["classification"]["per_tag_f1"]
    assert extra["n_present_labels"] == int((support > 0).sum())
    assert extra["per_tag_support"] == dict(zip(test.labels, support.tolist(), strict=True))
    present = [per_tag[t] for t, n in zip(test.labels, support, strict=True) if n > 0]
    assert extra["macro_f1_present_labels"] == pytest.approx(sum(present) / len(present))


def test_a_second_call_raises_and_writes_nothing(v2):
    evaluate_v2(v2, load=_Loader())
    before = {p: p.read_bytes() for p in _paths(v2)}
    with pytest.raises(TestAlreadyOpenedError):
        evaluate_v2(v2, load=_Loader())
    assert {p: p.read_bytes() for p in _paths(v2)} == before


def test_a_single_existing_output_is_enough_to_refuse_and_nothing_is_read(v2, monkeypatch):
    existing = v2.paths.metrics_dir / "distilbert_test_v1.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module, "load_split", pytest.fail)
    with pytest.raises(TestAlreadyOpenedError):
        evaluate_v2(v2, load=_Loader())
    assert [p for p in _paths(v2) if p.exists()] == [existing]


def test_a_model_loading_error_prevents_any_test_read(v2, monkeypatch):
    requested = []
    monkeypatch.setattr(module, "load_split", lambda *a, **k: requested.append(a) or pytest.fail())

    def broken(name, cfg):
        raise FileNotFoundError(f"{name} not trained")

    with pytest.raises(FileNotFoundError):
        evaluate_v2(v2, load=broken)
    assert requested == []
    assert not [p for p in _paths(v2) if p.exists()]


def test_a_serialisation_error_late_in_the_run_writes_nothing(v2, monkeypatch):
    real = module._recent_extra
    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        extra = real(*args, **kwargs)
        if len(calls) == len(available_models()) * 2:  # last model, v1 on the recent Test
            extra["bad"] = object()
        return extra

    monkeypatch.setattr(module, "_recent_extra", flaky)
    with pytest.raises(TypeError):
        evaluate_v2(v2, load=_Loader())
    assert not [p for p in _paths(v2) if p.exists()]


def test_the_recent_csv_is_never_read(v2, monkeypatch):
    from stacktagger.data import recent

    monkeypatch.setattr(recent, "load_recent", pytest.fail)
    v2.paths.recent_csv.unlink()
    evaluate_v2(v2, load=_Loader())  # works without the CSV: Negatives come from the split
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "stacktagger.data.recent" not in imported


@pytest.mark.parametrize("keep", ["labelled", "negatives"])
def test_a_test_without_both_populations_is_an_error(v2, monkeypatch, keep):
    real = module.load_split

    def one_population(cfg, name):
        data = real(cfg, name)
        if name != "test" or cfg.generation != "v2":
            return data
        mask = labelled_mask(data.Y) if keep == "labelled" else ~labelled_mask(data.Y)
        return SplitData(
            data.post_ids[mask],
            [t for t, m in zip(data.titles, mask, strict=True) if m],
            data.Y[mask],
            data.labels,
        )

    monkeypatch.setattr(module, "load_split", one_population)
    with pytest.raises(ValueError, match="Negative|labelled"):
        evaluate_v2(v2, load=_Loader())
    assert not [p for p in _paths(v2) if p.exists()]


def test_thresholds_are_not_retuned(v2):
    loader = _Loader()
    evaluate_v2(v2, load=loader)
    assert np.all(loader.models[("naive", "v2")].thresholds == 0.5)
    assert np.all(loader.models[("naive", "v1")].thresholds == 0.0)


def test_v1_metrics_are_neither_read_nor_rewritten(v2, monkeypatch):
    base = load_base_config(v2)
    sentinel = base.paths.metrics_dir / "naive.json"
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_text('{"sentinel": true}', encoding="utf-8")
    before = (sentinel.read_bytes(), sentinel.stat().st_mtime_ns)
    read: list[Path] = []
    real = Path.read_text
    monkeypatch.setattr(
        Path, "read_text", lambda self, *a, **k: (read.append(self), real(self, *a, **k))[1]
    )
    evaluate_v2(v2, load=_Loader())
    assert (sentinel.read_bytes(), sentinel.stat().st_mtime_ns) == before
    assert sentinel not in read


def test_one_mlflow_run_per_model_is_opened(v2, monkeypatch):
    from contextlib import contextmanager

    names = []

    @contextmanager
    def spy(cfg, run_name, tags=None):
        names.append(run_name)
        yield None

    monkeypatch.setattr(module, "mlflow_run", spy)
    evaluate_v2(v2, load=_Loader())
    assert sorted(names) == sorted(f"eval-v2-{n}" for n in available_models())


def test_main_returns_0_then_1_when_the_test_was_already_opened(v2, monkeypatch, capsys):
    loader = _Loader()
    monkeypatch.setattr(module, "load_config", lambda: v2)
    monkeypatch.setattr(module, "setup_logging", lambda: None)
    monkeypatch.setattr(module, "load_model", loader)
    assert main() == 0
    assert main() == 1


def test_main_refuses_a_v1_config(tmp_project, monkeypatch):
    monkeypatch.setattr(module, "load_config", lambda: tmp_project)
    monkeypatch.setattr(module, "setup_logging", lambda: None)
    assert main() == 1
