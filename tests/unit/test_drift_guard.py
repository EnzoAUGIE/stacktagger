"""Drift guard (T29.5): tested on fixtures only, never on the real reports (decision 3)."""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import pytest

from stacktagger import drift_guard
from stacktagger.config import load_config
from stacktagger.drift_guard import GuardConfigError, check_drift, main

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "drift_guard"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    target = tmp_path / "repo"
    shutil.copytree(FIXTURES, target)
    return target


def _cfg_path(root: Path) -> Path:
    return root / "configs" / "config.yaml"


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def _set_json(path: Path, value: object, *keys: str) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    node = payload
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    path.write_text(json.dumps(payload), encoding="utf-8")


def _v1_recent(root: Path, value: float) -> None:
    _set_json(
        root / "reports" / "drift_recent.json",
        value,
        "models",
        "minilm_linear",
        "recent",
        "micro_f1",
    )


def _guard_v2(root: Path) -> None:
    _edit(_cfg_path(root), "guarded_generation: v1", "guarded_generation: v2")


# --- verdict ------------------------------------------------------------------------------------


def test_drop_exactly_equal_to_x_is_within_tolerance(root):
    verdict = check_drift(load_config(_cfg_path(root)))  # 0.75 - 0.71 = 4 points, X = 4
    assert verdict.ok and verdict.drop_points == 4.0 and verdict.max_drop_points == 4.0


def test_drop_above_x_by_a_hundredth_of_a_point_is_a_drift(root):
    _v1_recent(root, 0.7099)
    verdict = check_drift(load_config(_cfg_path(root)))
    assert not verdict.ok and verdict.drop_points == 4.01


def test_a_gain_is_within_tolerance(root):
    _v1_recent(root, 0.80)
    verdict = check_drift(load_config(_cfg_path(root)))
    assert verdict.ok and verdict.drop_points == -5.0


def test_v1_reads_the_test_metrics_and_the_drift_report_with_the_right_keys(root):
    verdict = check_drift(load_config(_cfg_path(root)))
    assert (verdict.generation, verdict.model) == ("v1", "minilm_linear")
    assert (verdict.reference_micro_f1, verdict.recent_micro_f1) == (0.75, 0.71)
    assert verdict.sources == (
        "reports/metrics/minilm_linear.json#classification.micro_f1",
        "reports/drift_recent.json#models.minilm_linear.recent.micro_f1",
    )


def test_v2_reads_the_two_v2_metric_files_but_x_from_the_main_config(root):
    _guard_v2(root)
    verdict = check_drift(load_config(_cfg_path(root)))  # config_v2 itself says X = 99
    assert (verdict.generation, verdict.reference_micro_f1, verdict.recent_micro_f1) == (
        "v2",
        0.80,
        0.74,
    )
    assert verdict.sources == (
        "reports/v2/metrics/minilm_linear_test_v1.json#classification.micro_f1",
        "reports/v2/metrics/minilm_linear.json#classification.micro_f1",
    )
    assert verdict.max_drop_points == 4.0 and verdict.drop_points == 6.0 and not verdict.ok


def test_message_gives_values_sources_x_and_verdict_in_french(root):
    text = check_drift(load_config(_cfg_path(root))).message()
    for part in ("0.7500", "0.7100", "X = 4", "dans la tolérance", "reports/drift_recent.json"):
        assert part in text
    _v1_recent(root, 0.5)
    assert "dérive au-delà de la tolérance" in check_drift(load_config(_cfg_path(root))).message()


def test_a_report_outside_the_root_is_shown_with_its_full_path(root, tmp_path):
    outside = tmp_path / "elsewhere.json"
    shutil.copy(root / "reports" / "drift_recent.json", outside)
    _edit(_cfg_path(root), "reports/drift_recent.json", str(outside))
    assert check_drift(load_config(_cfg_path(root))).sources[1].startswith(str(outside))


# --- configuration and report problems ----------------------------------------------------------


def test_x_not_set_is_a_config_error(root):
    _edit(_cfg_path(root), "max_micro_f1_drop_points: 4", "max_micro_f1_drop_points: null")
    with pytest.raises(GuardConfigError, match="X non fixé : voir T29.0"):
        check_drift(load_config(_cfg_path(root)))


def test_missing_drift_section_is_a_config_error(root):
    text = _cfg_path(root).read_text(encoding="utf-8")
    start, end = text.index("drift:"), text.index("models: {}")
    _cfg_path(root).write_text(text[:start] + text[end:], encoding="utf-8")
    with pytest.raises(GuardConfigError, match="X non fixé"):
        check_drift(load_config(_cfg_path(root)))


def test_unknown_generation_is_rejected_by_the_config_schema(root):
    _edit(_cfg_path(root), "guarded_generation: v1", "guarded_generation: v3")
    with pytest.raises(ValueError, match="guarded_generation"):
        load_config(_cfg_path(root))


def test_v2_without_a_config_v2_path_is_a_config_error(root):
    _guard_v2(root)
    _edit(_cfg_path(root), "  config_v2: configs/config_v2.yaml\n", "")
    with pytest.raises(GuardConfigError, match="config_v2 absent"):
        check_drift(load_config(_cfg_path(root)))


@pytest.mark.parametrize("breakage", ["missing", "invalid"])
def test_v2_with_an_unusable_config_v2_is_a_config_error(root, breakage):
    _guard_v2(root)
    target = root / "configs" / "config_v2.yaml"
    if breakage == "missing":
        target.unlink()
    else:
        target.write_text("seed: 1\n", encoding="utf-8")
    with pytest.raises(GuardConfigError, match="config v2 illisible"):
        check_drift(load_config(_cfg_path(root)))


def test_missing_report_file_is_a_config_error(root):
    (root / "reports" / "drift_recent.json").unlink()
    with pytest.raises(GuardConfigError, match="rapport de dérive introuvable"):
        check_drift(load_config(_cfg_path(root)))


def test_missing_drift_report_path_is_a_config_error(root):
    _edit(_cfg_path(root), "  drift_report: reports/drift_recent.json\n", "")
    with pytest.raises(GuardConfigError, match="chemin de rapport de dérive absent"):
        check_drift(load_config(_cfg_path(root)))


@pytest.mark.parametrize(("content", "message"), [("{broken", "illisible"), ("[1]", "objet JSON")])
def test_unreadable_report_is_a_config_error(root, content, message):
    (root / "reports" / "drift_recent.json").write_text(content, encoding="utf-8")
    with pytest.raises(GuardConfigError, match=message):
        check_drift(load_config(_cfg_path(root)))


def test_missing_key_is_a_config_error(root):
    path = root / "reports" / "drift_recent.json"
    path.write_text(json.dumps({"models": {"naive": {}}}), encoding="utf-8")
    with pytest.raises(GuardConfigError, match=r"clé models\.minilm_linear\.recent\.micro_f1"):
        check_drift(load_config(_cfg_path(root)))


def test_key_through_a_non_object_is_a_config_error(root):
    path = root / "reports" / "drift_recent.json"
    path.write_text(json.dumps({"models": []}), encoding="utf-8")
    with pytest.raises(GuardConfigError, match="clé"):
        check_drift(load_config(_cfg_path(root)))


@pytest.mark.parametrize("value", ["0.7", None, True])
def test_non_numeric_micro_f1_is_a_config_error(root, value):
    _v1_recent(root, value)  # type: ignore[arg-type]
    with pytest.raises(GuardConfigError, match="pas un nombre"):
        check_drift(load_config(_cfg_path(root)))


@pytest.mark.parametrize(
    ("generation", "relative", "expected"),
    [
        ("v1", "reports/metrics/minilm_linear.json", "test"),
        ("v2", "reports/v2/metrics/minilm_linear_test_v1.json", "test_v1"),
        ("v2", "reports/v2/metrics/minilm_linear.json", "test_recent"),
    ],
)
def test_unexpected_split_is_a_config_error(root, generation, relative, expected):
    if generation == "v2":
        _guard_v2(root)
    _set_json(root / relative, "val", "split")
    with pytest.raises(GuardConfigError, match=f"au lieu de '{expected}'"):
        check_drift(load_config(_cfg_path(root)))


@pytest.mark.parametrize("content", ["models: [a]\n", "- a\n", "default_model: [unclosed\n"])
def test_unreadable_serving_file_is_a_config_error(root, content):
    (root / "configs" / "serving.yaml").write_text(content, encoding="utf-8")
    with pytest.raises(GuardConfigError, match="default_model illisible"):
        check_drift(load_config(_cfg_path(root)))


def test_missing_serving_file_is_a_config_error(root):
    (root / "configs" / "serving.yaml").unlink()
    with pytest.raises(GuardConfigError, match="default_model illisible"):
        check_drift(load_config(_cfg_path(root)))


# --- main ---------------------------------------------------------------------------------------


def _run(root: Path) -> int:
    return main(["--config", str(_cfg_path(root))])


def test_main_returns_0_with_a_notice_within_tolerance(root, capsys, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert _run(root) == 0
    expected = check_drift(load_config(_cfg_path(root))).message()
    assert capsys.readouterr().out == (f"::notice title=Dérive de minilm_linear (v1)::{expected}\n")


def test_main_returns_1_with_an_error_annotation_on_drift(root, capsys, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    _v1_recent(root, 0.5)
    assert _run(root) == 1
    expected = check_drift(load_config(_cfg_path(root))).message()
    assert capsys.readouterr().out == f"::error title=Dérive de minilm_linear (v1)::{expected}\n"


def test_main_returns_2_on_a_config_error(root, capsys):
    (root / "reports" / "drift_recent.json").unlink()
    assert _run(root) == 2
    out = capsys.readouterr().out
    assert out.startswith("::error title=Garde-fou de dérive::") and "introuvable" in out


def test_main_returns_2_when_the_config_file_does_not_exist(root, capsys):
    assert main(["--config", str(root / "configs" / "nope.yaml")]) == 2
    assert "configuration introuvable" in capsys.readouterr().out


def test_main_returns_2_when_the_config_file_is_invalid(root, capsys):
    _cfg_path(root).write_text("seed: 1\n", encoding="utf-8")
    assert _run(root) == 2
    assert "configuration invalide" in capsys.readouterr().out


def test_main_appends_a_markdown_table_to_the_job_summary(root, tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    summary.write_text("# Avant\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert _run(root) == 0
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("# Avant\n| Mesure | Valeur |")
    for row in ("| Génération | v1 |", "| Modèle | minilm_linear |", "| X (points) | 4 |"):
        assert row in text
    assert "0.7500" in text and "0.7100" in text and "dans la tolérance" in text


def test_main_summary_states_a_drift_and_is_absent_without_the_variable(
    root, tmp_path, monkeypatch
):
    _v1_recent(root, 0.5)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert _run(root) == 1
    assert "dérive au-delà de X" in summary.read_text(encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", "")
    assert _run(root) == 1  # an empty variable writes nothing and does not crash


def test_main_does_not_write_anything_else_in_the_repository(root, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    before = sorted(p.relative_to(root) for p in root.rglob("*"))
    _run(root)
    assert sorted(p.relative_to(root) for p in root.rglob("*")) == before


# --- purity -------------------------------------------------------------------------------------


def test_module_imports_no_model_no_data_module_and_no_pandas():
    tree = ast.parse(Path(drift_guard.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert "stacktagger.config" in imported
    roots = {name.split(".")[0] for name in imported}
    assert not roots & {"pandas", "numpy", "torch", "csv"}
    assert not [m for m in imported if m.startswith(("stacktagger.models", "stacktagger.data"))]


def test_annotations_escape_percent_and_line_breaks(capsys):
    from stacktagger.drift_guard import _annotate

    _annotate("error", "a%b", "x\r\ny")
    assert capsys.readouterr().out == "::error title=a%25b::x%0D%0Ay\n"
