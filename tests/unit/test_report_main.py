"""``python -m stacktagger.report`` (``make report``, end of ``make evaluate``) (T15).

Seam: ``main()`` reading ``$STACKTAGGER_CONFIG`` (``report_project`` under ``tmp_path``).
"""

from __future__ import annotations

import ast
from pathlib import Path

from stacktagger import report

REPO_ROOT = Path(__file__).resolve().parents[2]


def _use_project(monkeypatch, project) -> None:
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(project.root / "configs" / "config.yaml"))


def test_main_writes_the_report_and_its_figures(report_project, monkeypatch):
    _use_project(monkeypatch, report_project)

    assert report.main([]) == 0

    text = report_project.paths.comparison_report.read_text(encoding="utf-8")
    assert text.startswith("# Rapport comparatif des modèles")
    for name in report.FIGURES.values():
        assert (report_project.paths.figures_dir / name).is_file(), name


def test_main_is_idempotent(report_project, monkeypatch):
    _use_project(monkeypatch, report_project)
    report.main([])
    first = report_project.paths.comparison_report.read_text(encoding="utf-8")
    report.main([])
    assert report_project.paths.comparison_report.read_text(encoding="utf-8") == first


def test_main_without_test_report_writes_nothing(report_project, monkeypatch, capsys):
    for path in report_project.paths.metrics_dir.glob("*.json"):
        path.unlink()
    _use_project(monkeypatch, report_project)

    assert report.main([]) == 0

    assert not report_project.paths.comparison_report.exists()
    # main() calls setup_logging(force=True), which replaces caplog's handler: read stderr.
    assert "WARNING" in capsys.readouterr().err


def _recipe(target: str) -> list[str]:
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    start = makefile.index(next(line for line in makefile if line.startswith(f"{target}:")))
    recipe = []
    for line in makefile[start + 1 :]:
        if not line.startswith("\t"):
            break
        recipe.append(line)
    return recipe


def test_evaluate_regenerates_the_report_after_the_val_export():
    recipe = _recipe("evaluate")
    export = next(i for i, line in enumerate(recipe) if "stacktagger.export_val" in line)
    build = next(i for i, line in enumerate(recipe) if "stacktagger.report" in line)
    assert export < build


def test_report_target_runs_the_module():
    assert any("python -m stacktagger.report" in line for line in _recipe("report"))


def test_report_module_holds_no_float_literal():
    tree = ast.parse((REPO_ROOT / "src" / "stacktagger" / "report.py").read_text("utf-8"))
    floats = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, float)
    ]
    assert floats == []
