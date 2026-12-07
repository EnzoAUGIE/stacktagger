"""Derived facts of the comparative report (T15), on the hand-written fixtures.

Expected values are computed by hand from ``tests/fixtures/reports`` (round numbers).
Seams: the pure functions behind every comparative sentence of ``comparison.md``.
"""

from __future__ import annotations

import dataclasses

import pytest

from stacktagger.report import (
    _best_by,
    _ci_overlap,
    _noise_assessment,
    _order_follows_candidates,
    _overlap_matrix,
    _recommendation_facts,
    _val_test_gaps,
    load_sources,
)


@pytest.fixture
def sources(report_project):
    return load_sources(report_project)


def test_val_test_gaps_are_signed_and_sorted_increasingly(sources):
    gaps = _val_test_gaps(sources)
    assert [g.model for g in gaps] == ["naive", "tfidf_linear", "minilm_linear", "distilbert"]
    by_model = {g.model: g for g in gaps}
    assert by_model["naive"].gap == pytest.approx(-0.02)  # better on Test than on Val
    assert by_model["tfidf_linear"].gap == pytest.approx(0.015)
    assert by_model["minilm_linear"].gap == pytest.approx(0.06)
    assert by_model["distilbert"].gap == pytest.approx(0.07)  # best seed
    assert by_model["distilbert"].seeds_mean_gap == pytest.approx(0.06)
    assert by_model["tfidf_linear"].seeds_mean_gap is None


def test_gap_relative_to_naive_subtracts_the_naive_gap(sources):
    by_model = {g.model: g for g in _val_test_gaps(sources)}
    assert by_model["naive"].relative == pytest.approx(0.0)
    assert by_model["tfidf_linear"].relative == pytest.approx(0.035)
    assert by_model["distilbert"].relative == pytest.approx(0.09)


def test_gaps_need_both_val_and_test(sources):
    sources = dataclasses.replace(sources, val={})
    assert _val_test_gaps(sources) == []


def test_relative_gap_is_none_without_naive(sources):
    val = {k: v for k, v in sources.val.items() if k != "naive"}
    gaps = _val_test_gaps(dataclasses.replace(sources, val=val))
    assert all(g.relative is None for g in gaps)
    assert _noise_assessment(gaps) is None


def test_noise_assessment_compares_each_gap_to_the_naive_gap(sources):
    noise = _noise_assessment(_val_test_gaps(sources))
    assert noise.noise == pytest.approx(0.02)
    verdicts = {v.model: v for v in noise.verdicts}
    assert "naive" not in verdicts
    assert verdicts["tfidf_linear"].exceeds is False
    assert verdicts["tfidf_linear"].ratio == pytest.approx(0.75)
    assert verdicts["minilm_linear"].exceeds is True
    assert verdicts["distilbert"].ratio == pytest.approx(3.5)
    assert noise.largest == "distilbert"


def test_gap_order_versus_number_of_val_candidates(sources):
    follows, by_gap, by_candidates = _order_follows_candidates(
        _val_test_gaps(sources), sources.val_candidates
    )
    # distilbert 3 configurations, minilm_linear 4 C, tfidf_linear 10: the orders differ.
    assert follows is False
    assert by_gap == ["naive", "tfidf_linear", "minilm_linear", "distilbert"]
    assert by_candidates == ["naive", "distilbert", "minilm_linear", "tfidf_linear"]

    candidates = {**sources.val_candidates, "minilm_linear": 12, "distilbert": 20}
    follows, _, _ = _order_follows_candidates(_val_test_gaps(sources), candidates)
    assert follows is True


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0.58, 0.66), (0.56, 0.64), True),
        ((0.44, 0.54), (0.58, 0.66), False),
        ((0.44, 0.54), (0.54, 0.62), True),  # touching intervals overlap
        ((0.58, 0.66), (0.44, 0.54), False),
    ],
)
def test_ci_overlap(a, b, expected):
    assert _ci_overlap(a, b) is expected


def test_overlap_matrix_on_the_fixtures(sources):
    matrix = _overlap_matrix(sources)
    assert matrix[("tfidf_linear", "minilm_linear")] is True
    assert matrix[("naive", "distilbert")] is True
    assert matrix[("naive", "tfidf_linear")] is False
    assert matrix[("minilm_linear", "naive")] is False


def test_overlap_matrix_is_none_without_ci(sources):
    test = {**sources.test, "naive": {**sources.test["naive"], "robustness": {}}}
    matrix = _overlap_matrix(dataclasses.replace(sources, test=test))
    assert matrix[("naive", "tfidf_linear")] is None


def test_best_by_metric_direction(sources):
    assert _best_by(sources, ("classification", "micro_f1"), higher_is_better=True) == (
        "tfidf_linear"
    )
    assert _best_by(sources, ("ranking", "precision_at_1"), True) == "minilm_linear"
    assert _best_by(sources, ("classification", "hamming_loss"), False) == "naive"
    assert _best_by(sources, ("ops", "model_size_mb"), False) == "naive"
    assert _best_by(sources, ("ops", "missing"), True) is None


def test_recommendation_facts_follow_the_test_reports(sources):
    facts = _recommendation_facts(sources)
    assert (facts.recommended, facts.fallback) == ("minilm_linear", "tfidf_linear")
    assert facts.micro_leader == "tfidf_linear"
    assert facts.micro_diff == pytest.approx(0.02)
    assert facts.ci_overlap is True
    assert facts.ranking_leaders == {
        "precision_at_1": "minilm_linear",
        "recall_at_3": "minilm_linear",
    }
    assert facts.faster == "minilm_linear"
    assert facts.latency_ratio == pytest.approx(8.0)  # 40 ms vs 5 ms
    assert facts.larger == "minilm_linear"
    assert facts.size_ratio == pytest.approx(2.2)  # 88 MB vs 40 MB


def test_recommendation_facts_report_a_reversed_ranking(sources):
    tfidf = sources.test["tfidf_linear"]
    ranking = {**tfidf["ranking"], "precision_at_1": 0.9}
    test = {**sources.test, "tfidf_linear": {**tfidf, "ranking": ranking}}
    facts = _recommendation_facts(dataclasses.replace(sources, test=test))
    assert facts.ranking_leaders["precision_at_1"] == "tfidf_linear"


def test_recommendation_facts_need_both_models(sources):
    assert _recommendation_facts(dataclasses.replace(sources, fallback=None)) is None
    test = {k: v for k, v in sources.test.items() if k != "minilm_linear"}
    assert _recommendation_facts(dataclasses.replace(sources, test=test)) is None
