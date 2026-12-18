"""Tests for the drift report rendering (seam: render_*, replace_block, main)."""

import json

import pytest

from stacktagger import drift_report
from stacktagger.drift import run_drift
from stacktagger.drift_report import (
    EDA_MARKER,
    render_eda_block,
    render_markdown,
    replace_block,
)
from tests.conftest import RECENT_LABELS
from tests.fixtures.fake_models import KeywordModel

HEADING = "5. Jeu récent"
EDA_TEXT = "# EDA\n\n## 1. Structure\n\ncontenu `éè` intact\n\n## 4. Baseline\n\nfin\n"


@pytest.fixture
def report(recent_project):
    return run_drift(recent_project, load=lambda n, c: KeywordModel(RECENT_LABELS, {}, 0))


def test_markdown_shows_the_numbers_of_the_json(report):
    md = render_markdown(report)
    naive = report["models"]["naive"]
    assert f"{naive['recent']['micro_f1']:.3f}" in md  # 0.889
    low, high = naive["recent"]["micro_f1_ci95"]
    assert f"[{low:.3f} ; {high:.3f}]" in md
    assert f"{naive['reference_v1_test']['micro_f1']:.3f}" in md
    assert f"{naive['delta']['drop_points']:+.2f}" in md
    assert f"{naive['recent']['macro_f1_all_labels']:.3f}" in md
    assert f"{naive['recent']['macro_f1_present_labels']:.3f}" in md
    assert f"{naive['out_of_space']['rate_any_prediction']:.3f}" in md
    assert report["protocol"]["recent_csv_sha256"] in md
    assert f"**X proposé : {report['guard']['proposed_max_drop_points']:g} points" in md
    assert "Alternatives écartées" in md


def test_markdown_marks_unsupported_labels_and_lists_tag_changes(report):
    md = render_markdown(report)
    ruby_row = next(line for line in md.splitlines() if line.startswith("| `ruby` | 0 |"))
    assert "→ —" in ruby_row
    assert "`ruby`" in md.split("Tags du Top-30 v1 disparus")[1].split("####")[0]
    assert "`rust`" in md  # emerging tag


def test_eda_block_has_raw_figures_and_no_model_metric(report):
    block = "\n".join(render_eda_block(report))
    dataset = report["dataset"]
    assert str(dataset["n_distinct_tags"]) in block
    assert f"{dataset['tags_per_question_mean']:.2f}" in block
    assert "reports/drift_recent.json" in block
    assert "micro-F1" not in block
    for row in report["label_frequencies"]:
        assert f"`{row['tag']}`" in block


def test_rendering_is_deterministic(report):
    assert render_markdown(report) == render_markdown(json.loads(json.dumps(report)))
    assert render_eda_block(report) == render_eda_block(json.loads(json.dumps(report)))


def test_replace_block_appends_when_markers_are_absent():
    out = replace_block(EDA_TEXT, EDA_MARKER, ["a", "b"], heading=HEADING)
    assert out.startswith(EDA_TEXT.rstrip("\n"))
    assert out.endswith(
        "\n\n## 5. Jeu récent\n\n<!-- BEGIN:recent-dataset -->\na\nb\n<!-- END:recent-dataset -->\n"
    )


def test_replace_block_replaces_only_the_block_and_is_idempotent():
    once = replace_block(EDA_TEXT, EDA_MARKER, ["a"], heading=HEADING)
    twice = replace_block(once, EDA_MARKER, ["a"], heading=HEADING)
    assert twice == once
    changed = replace_block(once, EDA_MARKER, ["new", "lines"], heading=HEADING)
    assert changed == once.replace("\na\n", "\nnew\nlines\n")
    assert changed.startswith(EDA_TEXT.rstrip("\n"))
    assert changed.count("BEGIN:recent-dataset") == 1


def test_replace_block_rejects_unbalanced_markers():
    with pytest.raises(ValueError, match="markers"):
        replace_block("x\n<!-- BEGIN:recent-dataset -->\n", EDA_MARKER, ["a"], heading=HEADING)


def test_main_writes_md_and_updates_eda_without_the_csv(report, recent_project, monkeypatch):
    recent_project.paths.recent_csv.unlink()  # the renderer must not need the dataset
    recent_project.paths.eda_findings.parent.mkdir(parents=True, exist_ok=True)
    recent_project.paths.eda_findings.write_text(EDA_TEXT, encoding="utf-8")
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(recent_project.root / "configs" / "config.yaml"))
    assert drift_report.main() == 0
    first_md = recent_project.paths.drift_report_md.read_text(encoding="utf-8")
    first_eda = recent_project.paths.eda_findings.read_text(encoding="utf-8")
    assert first_md == render_markdown(report)
    assert first_eda.startswith(EDA_TEXT.rstrip("\n"))
    assert drift_report.main() == 0
    assert recent_project.paths.drift_report_md.read_text(encoding="utf-8") == first_md
    assert recent_project.paths.eda_findings.read_text(encoding="utf-8") == first_eda


def test_main_returns_1_without_the_json_report(recent_project, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(recent_project.root / "configs" / "config.yaml"))
    assert drift_report.main() == 1
    assert not recent_project.paths.drift_report_md.exists()
