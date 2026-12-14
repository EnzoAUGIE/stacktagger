"""DistilBERT experiments of issue #8 exported to ``reports/distilbert_experiments.json`` (T15).

Seams: ``parse_experiments(body)`` (pure), ``main()`` with ``fetch_comments`` replaced (no
network, no ``gh``).
"""

from __future__ import annotations

import json

import pytest

from stacktagger import export_experiments
from stacktagger.export_experiments import parse_experiments

BODY = """Expériences DistilBERT sur val (moyenne ± écart-type, 3 seeds) — critère fixé à \
l'avance : la moyenne.
| Config | Moyenne | Meilleure seed | Durée |
|---|---|---|---|
| 10 epochs, lr 5e-5 | 0,6200 ± 0,0100 | 0,6300 | 500 s |
| **25 epochs, patience 3, lr 5e-5 (retenue)** | **0,6400 ± 0,0100** | 0,6500 | 800 s |
| 25 epochs, lr 1e-4, pos_weight | 0,6350 ± 0,0200 | 0,6600 | 900 s |
Référence : autre modèle = 0,7000 en 9 s."""

COMMENT = {
    "body": BODY,
    "html_url": "https://github.com/owner/repo/issues/8#issuecomment-1",
    "created_at": "2026-01-01T00:00:00Z",
}


def test_parse_reads_every_configuration_with_french_decimals():
    parsed = parse_experiments(BODY)
    assert parsed["n_seeds"] == 3
    assert parsed["decimals"] == 4
    assert parsed["criterion_text"] == "critère fixé à l'avance : la moyenne."
    assert parsed["configs"] == [
        {
            "config": "10 epochs, lr 5e-5",
            "mean": 0.62,
            "std": 0.01,
            "best_seed_val_micro_f1": 0.63,
            "duration_s": 500.0,
            "retained": False,
        },
        {
            "config": "25 epochs, patience 3, lr 5e-5",
            "mean": 0.64,
            "std": 0.01,
            "best_seed_val_micro_f1": 0.65,
            "duration_s": 800.0,
            "retained": True,
        },
        {
            "config": "25 epochs, lr 1e-4, pos_weight",
            "mean": 0.635,
            "std": 0.02,
            "best_seed_val_micro_f1": 0.66,
            "duration_s": 900.0,
            "retained": False,
        },
    ]


@pytest.mark.parametrize(
    "body",
    [
        "no table here",
        BODY.replace(" (retenue)", ""),  # no retained configuration
        BODY.replace("(moyenne ± écart-type, 3 seeds)", "(moyenne)"),  # number of seeds unknown
    ],
)
def test_parse_rejects_an_unusable_comment(body):
    with pytest.raises(ValueError):
        parse_experiments(body)


@pytest.fixture
def project(report_project, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(report_project.root / "configs" / "config.yaml"))
    report_project.paths.distilbert_experiments.unlink()
    return report_project


def test_main_writes_the_experiments_with_their_source(project, monkeypatch):
    monkeypatch.setattr(
        export_experiments, "fetch_comments", lambda issue: [{"body": "x"}, COMMENT]
    )

    assert export_experiments.main([]) == 0

    data = json.loads(project.paths.distilbert_experiments.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["source"] == {
        "issue": 8,
        "comment_url": COMMENT["html_url"],
        "comment_created_at": COMMENT["created_at"],
    }
    assert data["criterion"] == "mean_val_micro_f1_over_seeds"
    assert [c["retained"] for c in data["configs"]] == [False, True, False]


def test_main_refuses_a_retained_mean_that_differs_from_val_metrics(project, monkeypatch, capsys):
    comment = {**COMMENT, "body": BODY.replace("**0,6400 ± 0,0100**", "**0,6500 ± 0,0100**")}
    monkeypatch.setattr(export_experiments, "fetch_comments", lambda issue: [comment])

    assert export_experiments.main([]) == 1

    assert not project.paths.distilbert_experiments.exists()
    # main() calls setup_logging(force=True), which replaces caplog's handler: read stderr.
    assert "0.65" in capsys.readouterr().err


def test_main_without_a_parsable_comment_writes_nothing(project, monkeypatch):
    monkeypatch.setattr(export_experiments, "fetch_comments", lambda issue: [{"body": "x"}])
    assert export_experiments.main([]) == 1
    assert not project.paths.distilbert_experiments.exists()


def test_main_reports_a_gh_failure_without_traceback(project, monkeypatch, capsys):
    def failing(issue):
        raise export_experiments.subprocess.CalledProcessError(1, ["gh"], stderr="HTTP 502")

    monkeypatch.setattr(export_experiments, "fetch_comments", failing)
    assert export_experiments.main([]) == 1
    assert "HTTP 502" in capsys.readouterr().err
    assert not project.paths.distilbert_experiments.exists()


def test_fetch_comments_calls_gh_api_on_the_issue(monkeypatch):
    calls = []

    class Done:
        stdout = json.dumps([COMMENT])

    def fake_run(args, **kwargs):
        calls.append(args)
        return Done()

    monkeypatch.setattr(export_experiments.subprocess, "run", fake_run)
    assert export_experiments.fetch_comments(8) == [COMMENT]
    assert calls == [["gh", "api", "repos/{owner}/{repo}/issues/8/comments"]]


@pytest.mark.parametrize("bad", ["8; rm -rf /", "-1", "0", "8.5", " 8", "../8", "", "٣", "9" * 12])
def test_issue_number_must_be_a_strict_positive_integer(bad, capsys):
    with pytest.raises(SystemExit):
        export_experiments.main(["--issue", bad])
    assert "issue number" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["8; id", 0, -3, True, "x"])
def test_fetch_comments_refuses_anything_but_an_integer_issue(bad, monkeypatch):
    def fake_run(*args, **kwargs):
        raise AssertionError("gh must not be called")

    monkeypatch.setattr(export_experiments.subprocess, "run", fake_run)
    with pytest.raises(Exception, match="issue number"):
        export_experiments.fetch_comments(bad)


def test_gh_is_called_with_an_argument_list_and_no_shell(monkeypatch):
    seen = {}

    class Done:
        stdout = "[]"

    def fake_run(args, **kwargs):
        seen.update(args=args, **kwargs)
        return Done()

    monkeypatch.setattr(export_experiments.subprocess, "run", fake_run)
    export_experiments.fetch_comments(12)
    assert isinstance(seen["args"], list) and seen["shell"] is False
