"""Tests of the v1 / v2 comparative report (seam: ``render``, ``write_report``, ``main``)."""

from __future__ import annotations

import json

import pytest

from stacktagger import report_v2 as module
from stacktagger.drift import propose_max_drop
from stacktagger.report_v2 import MARKERS, V1_MENTION, load_sources, main, render, write_report
from tests.fixtures.reports_v2 import builders as fx


@pytest.fixture
def cfg(tmp_project):
    config = fx.v2_config(tmp_project)
    fx.write_reports_v2(config)
    return config


def _f(value: float) -> str:
    return f"{value:.3f}"


def test_every_block_is_present_exactly_once(cfg):
    text = render(cfg)
    for marker in MARKERS:
        assert text.count(f"<!-- BEGIN:{marker} -->") == 1
        assert text.count(f"<!-- END:{marker} -->") == 1


def test_split_table_shows_the_composition(cfg):
    text = render(cfg)
    assert "| test | 0 | 348 | 254 | 602 |" in text
    assert "| train | 2504 | 1613 | 1183 | 5300 |" in text
    assert "| total | 3034 | 2310 | 1690 | 7034 |" in text


def test_val_block_shows_the_tuning_objective_and_the_breakdown(cfg):
    text = render(cfg)
    val = fx._val_metrics()["models"]["minilm_linear"]
    assert _f(val["classification"]["micro_f1"]) in text
    assert _f(val["val_labelled"]["classification"]["micro_f1"]) in text
    assert _f(val["val_out_of_space"]["rate_any_prediction"]) in text
    assert "objectif de réglage" in text


def test_test_recent_block_compares_v1_and_v2_on_the_labelled_questions(cfg):
    text = render(cfg)
    for model in fx.MODELS:
        v1, v2 = fx.MEASURES[model]["v1_recent"], fx.MEASURES[model]["v2_recent"]
        assert f"{_f(v1[0])} [{v1[1][0]:.3f} ; {v1[1][1]:.3f}]" in text
        assert f"{_f(v2[0])} [{v2[1][0]:.3f} ; {v2[1][1]:.3f}]" in text
        assert f"{v2[0] - v1[0]:+.3f}" in text
    assert "n = 348" in text


def test_ci_overlap_column_is_computed_from_the_intervals(cfg):
    text = render(cfg)
    # tfidf_linear: v1 [0.495, 0.575] and v2 [0.560, 0.636] share [0.560, 0.575]
    assert "| tfidf_linear | 0.534 [0.495 ; 0.575] | 0.598 [0.560 ; 0.636] | +0.064 | oui |" in text


def test_ci_overlap_column_says_no_for_disjoint_intervals(cfg):
    path = cfg.paths.metrics_dir / "naive.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["robustness"]["micro_f1_ci95"] = [0.60, 0.70]  # v1 naive is [0.340, 0.441]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert "| non |" in render(cfg)


def test_macro_f1_is_given_on_30_labels_and_on_present_labels(cfg):
    text = render(cfg)
    extra = fx._recent_extra("minilm_linear", "v2")
    assert f"{_f(extra['macro_f1_present_labels'])} ({fx.N_PRESENT} labels)" in text
    assert _f(fx.MEASURES["minilm_linear"]["v2_recent"][2]) in text
    assert "macro-F1 (labels présents)" in text and "macro-F1 (30 labels)" in text


def test_test_v1_block_marks_the_title_and_every_row_informative(cfg):
    text = render(cfg)
    start = text.index("<!-- BEGIN:test-v1-informative -->")
    block = text[start : text.index("<!-- END:test-v1-informative -->")]
    assert "## 4. Test v1 (informatif, déjà consulté)" in text
    rows = [line for line in block.splitlines() if line.startswith("| ") and "---" not in line]
    data_rows = [row for row in rows if not row.startswith("| Modèle")]
    assert len(data_rows) == len(fx.MODELS)
    assert all(row.rstrip().endswith("| informatif, déjà consulté |") for row in data_rows)


def test_out_of_space_block_compares_both_generations_on_the_same_negatives(cfg):
    text = render(cfg)
    for model in fx.MODELS:
        for generation in ("v1", "v2"):
            rate, ci, _, _ = fx.OUT_OF_SPACE[model][generation]
            assert f"{_f(rate)} [{ci[0]:.3f} ; {ci[1]:.3f}]" in text
    assert "n = 254" in text
    assert fx.NEGATIVES_SHA in text
    assert "python (20)" in text  # top predicted tags of the first model, v1


def test_out_of_space_block_recalls_the_t27_aggregate_as_not_comparable(cfg):
    text = render(cfg)
    assert "agrégat T27 sur tout le jeu récent, non comparable" in text
    assert _f(fx._drift()["models"]["minilm_linear"]["out_of_space"]["rate_any_prediction"]) in text


def test_report_without_drift_file_skips_the_aggregate(cfg):
    cfg.paths.drift_report.unlink()
    assert "non comparable" not in render(cfg)


def test_different_negatives_between_v1_and_v2_raise(cfg):
    path = cfg.paths.metrics_dir / "naive_v1_on_test_recent.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["extra"]["out_of_space_post_ids_sha256"] = "cd" * 32
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="same Negatives"):
        load_sources(cfg)


def test_guard_v2_computes_x_from_the_v2_confidence_intervals(cfg):
    text = render(cfg)
    m = fx.PRODUCTION
    reference, recent = fx.MEASURES[m]["v2_test_v1"][1], fx.MEASURES[m]["v2_recent"][1]
    expected = propose_max_drop(reference, recent)
    # by hand: h_ref = 0.0275, h_recent = 0.0380, hypot = 0.04691 -> 5 points
    assert expected == 5.0
    assert "| X v2 (points) | 5 |" in text
    assert f"{reference[0]:.3f} ; {reference[1]:.3f}" in text
    drop = 100 * (fx.MEASURES[m]["v2_test_v1"][0] - fx.MEASURES[m]["v2_recent"][0])
    assert f"| {drop:.2f} |" in text
    assert "| Verdict mécanique | dans X v2 |" in text
    x_config = f"{cfg.drift.max_micro_f1_drop_points:.0f}"
    assert f"| Rappel : X de `configs/config.yaml` (points) | {x_config} |" in text


def test_guard_v2_verdict_flips_beyond_x(cfg):
    path = cfg.paths.metrics_dir / "minilm_linear.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["classification"]["micro_f1"] = 0.30
    path.write_text(json.dumps(data), encoding="utf-8")
    assert "| Verdict mécanique | au-delà de X v2 |" in render(cfg)


def test_caveats_contain_the_exact_v1_mention_the_negatives_size_and_the_asymmetry(cfg):
    text = render(cfg)
    assert V1_MENTION in text
    assert V1_MENTION.startswith("Les questions du test récent v2, étiquetées et négatives")
    assert "254 Négatifs" in text
    assert "questions hors espace du jeu historique restent hors du split" in text


def test_adr_0005_block_applies_the_criterion_without_concluding(cfg):
    text = render(cfg)
    block = text[text.index("<!-- BEGIN:adr-0005 -->") :]
    # v1 [0.497, 0.567] and v2 [0.563, 0.639] overlap, so P@1 then R@3 then latency decide
    assert "recouverts" in block and "non recouverts" not in block
    assert "| P@1 | 0.581 | 0.641 | v2 |" in block
    assert "| Latence p50, 1 titre (ms) | 5.4 | 5.7 | v1 |" in block
    assert "décision : ADR 0007, à décider par Enzo." in block


def test_the_report_never_recommends(cfg):
    assert "recommand" not in render(cfg).lower()


def test_render_is_idempotent(cfg):
    first = render(cfg)
    second = render(cfg)
    assert first == second


def test_write_report_writes_the_markdown_and_three_figures(cfg):
    path = write_report(cfg)
    assert path == cfg.paths.comparison_report
    assert path.read_text(encoding="utf-8") == render(cfg)
    for name in module.FIGURES.values():
        figure = cfg.paths.figures_dir / name
        assert figure.is_file() and figure.stat().st_size > 1000
        assert f"({'../' * 0}figures/{name})" in path.read_text(encoding="utf-8")


def test_write_report_does_not_touch_the_v1_report(cfg):
    base_report = cfg.base_config.parent.parent / "reports" / "comparison.md"
    base_report.parent.mkdir(parents=True, exist_ok=True)
    base_report.write_text("v1 report", encoding="utf-8")
    write_report(cfg)
    assert base_report.read_text(encoding="utf-8") == "v1 report"


def test_main_returns_1_when_an_input_is_missing(cfg, monkeypatch):
    (cfg.paths.metrics_dir / "naive.json").unlink()
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "setup_logging", lambda: None)
    assert main([]) == 1


def test_main_writes_the_report(cfg, monkeypatch):
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "setup_logging", lambda: None)
    assert main([]) == 0
    assert cfg.paths.comparison_report.is_file()
