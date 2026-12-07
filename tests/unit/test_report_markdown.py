"""``report.render_markdown``: content of ``comparison.md`` on the hand-written fixtures (T15).

Expected strings are computed by hand from ``tests/fixtures/reports`` (round numbers).
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from stacktagger.report import MARKERS, load_sources, render_markdown

SECTION_TITLES = [
    "## 1. Données du split",
    "## 2. Résultats sur le Test",
    "## 3. Val vs Test : malédiction du gagnant",
    "## 4. Significativité",
    "## 5. F1 par tag",
    "## 6. Qualité vs latence",
    "## 7. Plafond de P@3",
    "## 8. Recommandation",
    "## 9. DistilBERT : entraînement",
    "## 10. Recherche de questions similaires",
    "## 11. Analyse d'erreurs",
    "## 12. Précisions de mesure",
]


@pytest.fixture
def sources(report_project):
    return load_sources(report_project)


@pytest.fixture
def report_path(report_project) -> Path:
    return report_project.paths.comparison_report


@pytest.fixture
def figures(report_project) -> dict[str, Path]:
    figures_dir = report_project.paths.figures_dir
    return {
        "f1_bars": figures_dir / "comparison_f1_bars.png",
        "per_tag": figures_dir / "comparison_per_tag_f1.png",
        "quality_latency": figures_dir / "comparison_quality_latency.png",
        "curves": figures_dir / "distilbert_training_curves.png",
    }


def _block(markdown: str, marker: str) -> str:
    match = re.search(
        rf"<!-- BEGIN:{marker} -->\n(.*?)<!-- END:{marker} -->", markdown, flags=re.DOTALL
    )
    assert match, marker
    return match.group(1)


def _render(sources, figures, report_path) -> str:
    return render_markdown(sources, figures, report_path)


def test_sections_come_in_order(sources, figures, report_path):
    markdown = _render(sources, figures, report_path)
    positions = [markdown.find(title) for title in SECTION_TITLES]
    assert -1 not in positions, [
        t for t, p in zip(SECTION_TITLES, positions, strict=True) if p == -1
    ]
    assert positions == sorted(positions)


def test_markers_are_paired_once(sources, figures, report_path):
    markdown = _render(sources, figures, report_path)
    for marker in MARKERS:
        assert markdown.count(f"<!-- BEGIN:{marker} -->") == 1, marker
        assert markdown.count(f"<!-- END:{marker} -->") == 1, marker
        assert markdown.index(f"<!-- BEGIN:{marker} -->") < markdown.index(f"<!-- END:{marker} -->")


def test_no_placeholder_leaks_into_the_report(sources, figures, report_path):
    markdown = _render(sources, figures, report_path)
    assert not re.search(r"\b(None|nan|NaN)\b", markdown)
    assert "{" not in markdown and "}" not in markdown


def test_results_table_has_one_row_per_model_sorted_by_micro_f1(sources, figures, report_path):
    block = _block(_render(sources, figures, report_path), "test-results")
    rows = [line for line in block.splitlines() if re.match(r"\| M\d ", line)]
    assert [row.split("|")[1].strip().split()[1] for row in rows] == [
        "tfidf_linear",
        "minilm_linear",
        "distilbert",
        "naive",
    ]
    assert "**0.620** [0.580, 0.660]" in block
    assert "0.600 [0.560, 0.640]" in block
    assert "M3 minilm_linear (recommandé)" in block
    assert "M1 tfidf_linear (repli)" in block
    assert "n = 100" in block


def test_results_block_says_the_lowest_hamming_is_misleading(sources, figures, report_path):
    block = _block(_render(sources, figures, report_path), "test-results")
    assert "**0.030**" in block  # naive, lowest Hamming loss
    assert "Le Hamming loss le plus bas est celui de M0 naive" in block


def test_val_test_block_compares_gaps_to_the_naive_gap(sources, figures, report_path):
    block = _block(_render(sources, figures, report_path), "val-test")
    assert "écart relatif à M0" in block
    assert "-0.020" in block  # naive is better on Test
    assert "+0.035" in block  # tfidf_linear relative to naive
    assert "0.640 ± 0.010" in block  # distilbert seeds
    tfidf_line = next(line for line in block.splitlines() if line.startswith("- M1"))
    assert "même ordre" in tfidf_line
    minilm_line = next(line for line in block.splitlines() if line.startswith("- M3"))
    assert "dépasse" in minilm_line
    assert "surtout M2 distilbert la dépassent" in block


def test_val_test_block_flags_an_order_not_explained_by_the_val_choices(
    sources, figures, report_path
):
    block = _block(_render(sources, figures, report_path), "val-test")
    assert "ne suit pas" in block
    candidates = {**sources.val_candidates, "minilm_linear": 12, "distilbert": 20}
    block = _block(
        _render(dataclasses.replace(sources, val_candidates=candidates), figures, report_path),
        "val-test",
    )
    assert "ne suit pas" not in block
    assert "suit le nombre de choix faits sur Val" in block


def test_recommendation_argues_on_test_only(sources, figures, report_path):
    block = _block(_render(sources, figures, report_path), "recommendation")
    assert "`minilm_linear`" in block and "`tfidf_linear`" in block
    assert "0005" in block
    assert "IC95 se recouvrent" in block
    assert "tfidf_linear est légèrement devant (0.620 contre 0.600" in block
    assert "P@1" in block and "R@3" in block
    assert "×8.0" in block  # latency 40 ms vs 5 ms
    assert "×2.2" in block  # size 88 MB vs 40 MB
    assert "Non vérifié" not in block
    assert "Val" not in block.split("Argumentaire")[1].split("Conclusion")[0]


def test_recommendation_flags_facts_not_supported_by_the_data(sources, figures, report_path):
    tfidf = sources.test["tfidf_linear"]
    changed = {
        **tfidf,
        "ranking": {**tfidf["ranking"], "precision_at_1": 0.9},
        "robustness": {**tfidf["robustness"], "micro_f1_ci95": [0.65, 0.7]},
    }
    sources = dataclasses.replace(sources, test={**sources.test, "tfidf_linear": changed})
    block = _block(_render(sources, figures, report_path), "recommendation")
    assert block.count("Non vérifié") >= 2
    assert "ne se recouvrent pas" in block


def test_recommendation_without_a_test_report_is_explained(sources, figures, report_path):
    test = {k: v for k, v in sources.test.items() if k != "minilm_linear"}
    markdown = _render(dataclasses.replace(sources, test=test), figures, report_path)
    assert "minilm_linear" in _block(markdown, "recommendation")
    assert "rapport de Test" in _block(markdown, "recommendation")


def test_significance_suggests_a_paired_bootstrap_without_citing_an_issue(
    sources, figures, report_path
):
    markdown = _render(sources, figures, report_path)
    section = markdown[markdown.index("## 4. Significativité") : markdown.index("## 5. F1 par tag")]
    assert "piste d'amélioration : bootstrap apparié" in section
    assert not re.search(r"#\d+", section)


def test_distilbert_section_shows_experiments_with_the_mean_criterion(
    sources, figures, report_path
):
    markdown = _render(sources, figures, report_path)
    section = markdown.split("## 9.")[1].split("## 10.")[0]
    assert "0.640 ± 0.010" in section
    assert "issues/8" in section
    assert "moyenne" in section
    assert "0.660" in section  # best seed of a non-retained configuration, shown not chosen


def test_missing_optional_sources_are_replaced_by_a_sentence(sources, figures, report_path):
    sources = dataclasses.replace(
        sources, val={}, history=None, experiments=None, similarity=None, split_stats=None
    )
    figures = {k: v for k, v in figures.items() if k != "curves"}
    markdown = _render(sources, figures, report_path)
    assert "make val-summary" in markdown
    assert "history.json absent" in markdown
    assert "make data" in markdown
    assert "issue #8" in markdown and "0.635" not in markdown
    assert "make index" in markdown
    assert not re.search(r"\b(None|nan|NaN)\b", markdown)
    assert "{" not in markdown


def test_split_and_ceiling_sections_use_split_stats(sources, figures, report_path):
    from stacktagger.report import SplitStats

    stats = SplitStats(
        n_train=700, n_val=90, n_test=100, labels_per_question_test=1.2, p_at_k_ceiling=0.4
    )
    markdown = _render(dataclasses.replace(sources, split_stats=stats), figures, report_path)
    assert "| 700 | 90 | 100 |" in markdown
    ceiling = markdown.split("## 7.")[1].split("## 8.")[0]
    assert "0.400" in ceiling
    assert "0.875" in ceiling  # minilm_linear P@3 0.35 / 0.4


def test_figure_links_are_relative_to_the_report(sources, figures, report_path):
    markdown = _render(sources, figures, report_path)
    assert "](figures/comparison_f1_bars.png)" in markdown
    assert "](figures/distilbert_training_curves.png)" in markdown
    assert str(report_path.parent) not in markdown


def test_error_analysis_block_lists_the_insights(sources, figures, report_path):
    markdown = _render(sources, figures, report_path)
    block = _block(markdown, "error-analysis")
    for text in ("Premier enseignement factice.", "Troisième enseignement factice."):
        assert f"- {text}" in block
    section = markdown.split("## 11.")[1].split("## 12.")[0]
    assert "](figures/error_confusions.png)" not in block
    assert "02_error_analysis.ipynb" in section


def test_error_analysis_section_without_its_json(sources, figures, report_path):
    markdown = _render(dataclasses.replace(sources, error_analysis=None), figures, report_path)
    assert "<!-- BEGIN:error-analysis -->" not in markdown
    section = markdown.split("## 11.")[1].split("## 12.")[0]
    assert "make error-analysis" in section


def test_results_block_defines_every_metric_of_the_table(sources, figures, report_path):
    block = _block(_render(sources, figures, report_path), "test-results")
    legend = block.split("Lecture des colonnes")[1]
    for term in ("micro-F1", "macro-F1", "samples-F1", "Hamming", "P@k", "R@k", "LRAP", "IC95"):
        assert f"{term} :" in legend, term
    training = next(line for line in legend.splitlines() if line.startswith("- Entraînement"))
    assert "non comparable" in training and "embeddings" in training


@pytest.mark.parametrize("marker", ["val-test", "recommendation"])
def test_gap_tables_say_gaps_come_from_unrounded_values(sources, figures, report_path, marker):
    block = _block(_render(sources, figures, report_path), marker)
    assert "Écarts calculés sur les valeurs non arrondies des JSON" in block


def test_recommendation_does_not_compare_training_times(sources, figures, report_path):
    # minilm_linear's train_time_s is the head alone with cached embeddings: not comparable.
    block = _block(_render(sources, figures, report_path), "recommendation")
    assert "Entraînement" not in block
    assert "entraînement" not in block


def _latency_line(sources, figures, report_path) -> str:
    block = _block(_render(sources, figures, report_path), "recommendation")
    return next(line for line in block.splitlines() if line.startswith("- (c)"))


def test_latency_argument_never_blames_n_jobs(sources, figures, report_path):
    # OneVsRestClassifier.predict_proba does not parallelise: n_jobs only affects fit.
    latency = _latency_line(sources, figures, report_path)
    assert "n_jobs: -1" not in latency
    assert "parallélisation" not in latency
    assert latency.count("n_jobs") == latency.count("`n_jobs` n'agit que sur l'ajustement (`fit`)")


def test_ovr_predict_proba_does_not_parallelise(monkeypatch):
    # Ground truth behind the test above: a calibrated OvR head with n_jobs=-1 never goes
    # through joblib.Parallel at prediction time, so n_jobs cannot explain the latency.
    import numpy as np
    from sklearn import multiclass
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import LinearSVC

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4))
    Y = np.column_stack([X[:, 0] > 0, X[:, 1] > 0]).astype(int)
    head = multiclass.OneVsRestClassifier(CalibratedClassifierCV(LinearSVC()), n_jobs=-1)
    head.fit(X, Y)

    def _no_parallel(*args, **kwargs):
        raise AssertionError("joblib.Parallel used at prediction time")

    monkeypatch.setattr(multiclass, "Parallel", _no_parallel)
    assert head.predict_proba(X[:3]).shape == (3, 2)


def test_latency_argument_explains_the_calibrated_head(sources, figures, report_path):
    latency = _latency_line(sources, figures, report_path)
    assert "plus rapide" in latency
    # tfidf_linear fixture: 3 labels, retained classifier linear_svc_calibrated.
    assert "pour chacun des 3 tags, un `CalibratedClassifierCV`" in latency
    assert "un classifieur calibré par pli de validation croisée" in latency
    assert "séquentiellement" in latency
    assert "repose d'abord sur le classement" in latency


def test_latency_argument_without_retained_calibrated_head_gives_no_cause(
    sources, figures, report_path
):
    sources = dataclasses.replace(sources, retained_classifier={})
    latency = _latency_line(sources, figures, report_path)
    assert "plus rapide" in latency
    assert "CalibratedClassifierCV" not in latency
    assert "n_jobs" not in latency


def test_val_choices_count_distilbert_configurations_not_epochs(sources, figures, report_path):
    block = _block(_render(sources, figures, report_path), "val-test")
    choices = next(line for line in block.splitlines() if line.startswith("Choix faits sur Val"))
    # 3 configurations in the experiments fixture, 3 seeds, 13 epochs in the history fixture.
    assert "M2 distilbert : 3 configurations × 3 seeds" in choices
    assert "13 epochs évaluées" in choices
    assert "Configurations comparées" not in block


def test_an_order_broken_only_by_distilbert_is_called_fragile(sources, figures, report_path):
    candidates = {"naive": 1, "tfidf_linear": 2, "minilm_linear": 4, "distilbert": 3}
    sources = dataclasses.replace(sources, val_candidates=candidates)
    block = _block(_render(sources, figures, report_path), "val-test")
    assert "ne suit pas" in block
    assert "Ce constat est fragile : il ne tient que par M2 distilbert" in block
