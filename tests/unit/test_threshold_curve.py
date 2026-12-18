"""Val-only curve of the global threshold (issue #42). Seam: ``compute_curves`` / ``main``."""

from __future__ import annotations

import json

import numpy as np
import pytest

from stacktagger import threshold_curve as module
from stacktagger.data.load import SplitData, load_split
from stacktagger.metrics import apply_thresholds
from stacktagger.threshold_curve import CurveConfigError, compute_curves, curve_grid, write_outputs
from tests.fixtures.fake_models import KeywordModel
from tests.fixtures.v2_project import build_v2_project


@pytest.fixture
def v2(tmp_project):
    from stacktagger.config import load_config
    from stacktagger.data.make_dataset_v2 import build_dataset_v2

    cfg = build_v2_project(tmp_project, negative_keyword="python")
    build_dataset_v2(load_config(cfg.root / "configs" / "config_v2.yaml"))
    return load_config(cfg.root / "configs" / "config_v2.yaml")


def _keyword_loader(name, cfg):
    labels = load_split(cfg, "val").labels
    return KeywordModel(labels, {}, 0)


def test_the_grid_comes_from_the_configuration(v2):
    assert curve_grid(v2) == [round(0.05 * i, 2) for i in range(1, 20)]


def test_only_the_val_split_is_ever_loaded(v2, monkeypatch):
    seen: list[str] = []
    real = module.load_split

    def spy(cfg, name):
        seen.append(name)
        return real(cfg, name)

    monkeypatch.setattr(module, "load_split", spy)
    compute_curves(v2, load=_keyword_loader)
    assert seen == ["val"]


def test_each_point_matches_a_hand_computation_on_val(v2):
    val = load_split(v2, "val")
    model = _keyword_loader("naive", v2)
    document = compute_curves(v2, load=_keyword_loader)
    assert document["split"] == "val" and document["n_val"] == len(val.titles)

    scores = np.asarray(model.predict_proba(val.titles))
    mask = val.Y.sum(axis=1) > 0
    point = document["models"]["naive"]["points"][9]  # threshold 0.5
    assert point["threshold"] == 0.5
    pred = apply_thresholds(scores, np.full(scores.shape[1], 0.5))
    tp = int((pred[mask] & val.Y[mask]).sum())
    expected_f1 = 2 * tp / (int(pred[mask].sum()) + int(val.Y[mask].sum()))
    assert point["micro_f1_labelled"] == pytest.approx(expected_f1)
    assert point["out_of_space_rate"] == pytest.approx(float((pred[~mask].sum(axis=1) > 0).mean()))


def test_a_higher_threshold_never_predicts_more_out_of_space_tags(v2):
    class Graded(KeywordModel):
        def predict_proba(self, titles):
            base = super().predict_proba(titles)
            return base * np.linspace(0.3, 0.9, base.shape[1])

    document = compute_curves(
        v2, load=lambda name, cfg: Graded(load_split(cfg, "val").labels, {}, 0)
    )
    rates = [p["out_of_space_rate"] for p in document["models"]["naive"]["points"]]
    assert rates == sorted(rates, reverse=True)


def test_a_missing_model_is_skipped_but_none_at_all_is_an_error(v2):
    def only_naive(name, cfg):
        if name != "naive":
            raise FileNotFoundError(name)
        return _keyword_loader(name, cfg)

    assert list(compute_curves(v2, load=only_naive)["models"]) == ["naive"]
    with pytest.raises(FileNotFoundError):
        compute_curves(v2, load=lambda name, cfg: (_ for _ in ()).throw(FileNotFoundError(name)))


def test_outputs_are_written_to_the_configured_paths(v2):
    json_path, figure_path = write_outputs(v2, compute_curves(v2, load=_keyword_loader))
    assert json_path == v2.paths.threshold_curve and figure_path == v2.paths.threshold_curve_figure
    document = json.loads(json_path.read_text(encoding="utf-8"))
    assert document["schema_version"] == 1 and list(document["models"])
    assert figure_path.read_bytes().startswith(b"\x89PNG")


def test_missing_output_paths_are_a_configuration_error(tmp_project):
    document = {"models": {}}
    with pytest.raises(CurveConfigError):
        write_outputs(tmp_project, document)


def test_split_data_is_not_modified_by_the_curve(v2):
    before = load_split(v2, "val")
    compute_curves(v2, load=_keyword_loader)
    after = load_split(v2, "val")
    assert isinstance(after, SplitData)
    assert np.array_equal(before.Y, after.Y) and before.titles == after.titles
