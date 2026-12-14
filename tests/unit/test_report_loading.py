"""``report.load_sources``: every report input read from the paths of the config (T15).

Seam: ``load_sources(cfg)`` on ``report_project`` (hand-written JSON under ``tmp_path``).
"""

from __future__ import annotations

import json
import logging

import pytest
import yaml

from stacktagger.data import make_dataset
from stacktagger.report import load_sources

MODELS = ["distilbert", "minilm_linear", "naive", "tfidf_linear"]


def _edit_json(path, edit) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_all_sources_are_read(report_project):
    sources = load_sources(report_project)

    assert list(sources.test) == MODELS
    assert sources.test["tfidf_linear"]["classification"]["micro_f1"] == 0.62
    assert sorted(sources.val) == MODELS
    assert sources.similarity["tag_overlap_at_k"] == 0.6
    assert len(sources.history) == 13
    assert sources.experiments["configs"][1]["retained"] is True
    assert len(sources.error_analysis["insights"]) == 3
    assert sources.warnings == ()


def test_recommended_and_fallback_come_from_serving_yaml(report_project):
    sources = load_sources(report_project)
    assert (sources.recommended, sources.fallback) == ("minilm_linear", "tfidf_linear")

    serving = yaml.safe_load(report_project.paths.serving.read_text(encoding="utf-8"))
    serving["models"] = ["distilbert", "naive", "minilm_linear"]
    serving["default_model"] = "distilbert"
    report_project.paths.serving.write_text(yaml.safe_dump(serving), encoding="utf-8")

    sources = load_sources(report_project)
    assert (sources.recommended, sources.fallback) == ("distilbert", "naive")


def test_fallback_skips_serving_models_without_a_test_report(report_project):
    (report_project.paths.metrics_dir / "tfidf_linear.json").unlink()
    assert load_sources(report_project).fallback == "distilbert"


def test_batch_key_is_built_from_the_latency_batch_size(report_project):
    assert load_sources(report_project).batch_key == "batch_32"


def test_search_budgets_are_counted_from_the_config(report_project):
    candidates = load_sources(report_project).val_candidates
    assert candidates["naive"] == 1
    assert candidates["tfidf_linear"] == 10  # 2 classifiers x 5 C
    assert candidates["minilm_linear"] == 4
    assert candidates["distilbert"] == 3  # configurations of distilbert_experiments.json


def test_distilbert_evaluated_epochs_are_read_from_the_history(report_project):
    assert load_sources(report_project).val_epochs == 13  # rows of history.json


def test_distilbert_candidates_are_unknown_without_the_experiments(report_project):
    report_project.paths.distilbert_experiments.unlink()
    assert "distilbert" not in load_sources(report_project).val_candidates


def test_distilbert_candidates_without_history_use_best_epoch_plus_patience(report_project):
    (report_project.paths.models_dir / "distilbert" / "history.json").unlink()
    sources = load_sources(report_project)
    assert sources.history is None
    assert sources.val_epochs == (1 + 3) + (2 + 3) + (1 + 3)


def test_unreadable_or_unknown_version_report_is_skipped_with_a_warning(report_project, caplog):
    (report_project.paths.metrics_dir / "naive.json").write_text("{not json", encoding="utf-8")
    _edit_json(
        report_project.paths.metrics_dir / "distilbert.json",
        lambda d: d.update(schema_version=2),
    )
    with caplog.at_level(logging.WARNING):
        sources = load_sources(report_project)

    assert list(sources.test) == ["minilm_linear", "tfidf_linear"]
    assert any("naive.json" in w for w in sources.warnings)
    assert any("distilbert.json" in w for w in sources.warnings)
    assert "naive.json" in caplog.text


def test_optional_sources_missing_give_none_without_exception(report_project):
    paths = report_project.paths
    for path in (
        paths.val_metrics,
        paths.similarity_report,
        paths.error_analysis,
        paths.distilbert_experiments,
        paths.models_dir / "distilbert" / "history.json",
    ):
        path.unlink()

    sources = load_sources(report_project)

    assert sources.val == {}
    assert sources.similarity is None
    assert sources.history is None
    assert sources.experiments is None
    assert sources.error_analysis is None
    assert sources.split_stats is None


def test_val_metrics_of_unknown_version_is_ignored(report_project):
    _edit_json(report_project.paths.val_metrics, lambda d: d.update(schema_version=9))
    sources = load_sources(report_project)
    assert sources.val == {}
    assert any("val_metrics.json" in w for w in sources.warnings)


def test_no_test_report_gives_empty_test(report_project):
    for path in report_project.paths.metrics_dir.glob("*.json"):
        path.unlink()
    assert load_sources(report_project).test == {}


@pytest.mark.parametrize(
    ("key", "value"),
    [("n_samples", 99), ("labels", ["python", "c#"]), ("split", "val")],
)
def test_inconsistent_test_reports_raise_a_visible_warning(report_project, key, value):
    _edit_json(report_project.paths.metrics_dir / "naive.json", lambda d: d.update({key: value}))
    warnings = load_sources(report_project).warnings
    assert any(key in w for w in warnings), warnings


def test_retained_experiment_must_match_the_val_seeds_mean(report_project):
    def edit(data):
        data["configs"][1]["mean"] = 0.7

    _edit_json(report_project.paths.distilbert_experiments, edit)
    warnings = load_sources(report_project).warnings
    assert any("distilbert_experiments.json" in w for w in warnings), warnings


def test_split_stats_are_computed_from_data_processed(report_project, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(report_project.root / "configs" / "config.yaml"))
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    make_dataset.main()

    sources = load_sources(report_project)
    stats = sources.split_stats
    splits = json.loads(report_project.paths.splits.read_text(encoding="utf-8"))

    assert (stats.n_train, stats.n_val, stats.n_test) == tuple(
        len(splits[name]) for name in ("train", "val", "test")
    )
    assert 0 < stats.p_at_k_ceiling <= 1
    # The fixtures report 100 Test questions, the mini split has far fewer.
    assert any("n_test" in w for w in sources.warnings), sources.warnings


def test_log_message_is_neutralised_but_the_report_warning_is_kept(caplog):
    from stacktagger import report

    warnings: list[str] = []
    message = "a.json illisible\nFAKE ERROR forged\r\x1b[31m tab\there é → ok"
    with caplog.at_level(logging.WARNING, logger=report.logger.name):
        report._warn(warnings, message)

    assert warnings == [message]  # comparison.md keeps the original text
    record = caplog.records[-1]
    logged = record.getMessage()
    assert "\n" not in logged and "\r" not in logged and "\x1b" not in logged
    assert "\\n" in logged and "\\r" in logged and "\\x1b" in logged
    assert "é → ok" in logged  # printable non-ASCII characters are untouched
    assert record.args == (record.args[0],) and record.msg == "%s"
