"""Drift guard (T29.5): is the micro-F1 drop of the served model within the tolerance X?

A monitoring tool run by the scheduled ``drift-watch`` workflow, never by the blocking CI. It
only reads JSON reports (and the v2 config when the guarded generation is ``v2``): it never
evaluates a model and never opens a dataset. X comes from ``configs/config.yaml``
(``drift.max_micro_f1_drop_points``), not from the report it checks, so the guard cannot
validate itself.

Exit code: 0 within tolerance, 1 drift beyond X, 2 configuration or report problem.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from stacktagger.config import Config, load_config

logger = logging.getLogger(__name__)

SUMMARY_ENV_VAR = "GITHUB_STEP_SUMMARY"
DROP_DECIMALS = 6  # an exact tie (drop == X) must not be broken by float noise


class GuardConfigError(ValueError):
    """X, the generation, a report or one of its keys is missing or inconsistent."""


@dataclass(frozen=True)
class DriftVerdict:
    generation: str
    model: str
    reference_micro_f1: float
    recent_micro_f1: float
    drop_points: float
    max_drop_points: float
    sources: tuple[str, str]
    ok: bool

    def message(self) -> str:
        outcome = "dans la tolérance" if self.ok else "dérive au-delà de la tolérance"
        return (
            f"{self.model} ({self.generation}) : micro-F1 de référence "
            f"{self.reference_micro_f1:.4f} ({self.sources[0]}), micro-F1 récent "
            f"{self.recent_micro_f1:.4f} ({self.sources[1]}), baisse de "
            f"{self.drop_points:.2f} points pour un maximum X = {self.max_drop_points:g} : "
            f"{outcome}."
        )


def _required(path: Path | None, what: str) -> Path:
    if path is None:
        raise GuardConfigError(f"chemin de {what} absent de la configuration")
    return path


def _read_json(path: Path, what: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise GuardConfigError(f"{what} introuvable : {path}") from exc
    except ValueError as exc:
        raise GuardConfigError(f"{what} illisible : {path}") from exc
    if not isinstance(payload, dict):
        raise GuardConfigError(f"{what} n'est pas un objet JSON : {path}")
    return payload


def _pick(payload: dict[str, Any], keys: tuple[str, ...], path: Path) -> Any:
    node: Any = payload
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            raise GuardConfigError(f"clé {'.'.join(keys)} absente de {path}")
        node = node[key]
    return node


def _micro_f1(path: Path, keys: tuple[str, ...], what: str, split: str | None) -> float:
    payload = _read_json(path, what)
    if split is not None and payload.get("split") != split:
        raise GuardConfigError(f"{path} : split {payload.get('split')!r} au lieu de {split!r}")
    value = _pick(payload, keys, path)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise GuardConfigError(f"{'.'.join(keys)} de {path} n'est pas un nombre")
    return float(value)


def _label(path: Path, keys: tuple[str, ...], root: Path) -> str:
    try:
        shown = path.relative_to(root)
    except ValueError:
        shown = path
    return f"{shown}#{'.'.join(keys)}"


def _served_model(cfg: Config) -> str:
    try:
        serving = yaml.safe_load(cfg.paths.serving.read_text(encoding="utf-8"))
        return str(serving["default_model"])
    except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise GuardConfigError(f"default_model illisible dans {cfg.paths.serving}") from exc


def check_drift(cfg: Config) -> DriftVerdict:
    """Compare the reference and the recent micro-F1 of the served model with X."""
    if cfg.drift is None or cfg.drift.max_micro_f1_drop_points is None:
        raise GuardConfigError("X non fixé : voir T29.0 (drift.max_micro_f1_drop_points)")
    max_drop = float(cfg.drift.max_micro_f1_drop_points)
    generation = cfg.drift.guarded_generation
    model = _served_model(cfg)

    if generation == "v2":
        if cfg.paths.config_v2 is None:
            raise GuardConfigError("paths.config_v2 absent : génération v2 impossible")
        try:
            cfg_v2 = load_config(cfg.paths.config_v2)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise GuardConfigError(f"config v2 illisible : {cfg.paths.config_v2}") from exc
        ref_path = cfg_v2.paths.metrics_dir / f"{model}_test_v1.json"
        ref_keys = ("classification", "micro_f1")
        reference = _micro_f1(ref_path, ref_keys, "métriques v2 (test v1)", "test_v1")
        recent_path = cfg_v2.paths.metrics_dir / f"{model}.json"
        recent_keys = ref_keys
        recent = _micro_f1(recent_path, recent_keys, "métriques v2", "test_recent")
        root = cfg_v2.root
    else:  # "v1": the config schema only admits v1 and v2
        ref_path = cfg.paths.metrics_dir / f"{model}.json"
        ref_keys = ("classification", "micro_f1")
        reference = _micro_f1(ref_path, ref_keys, "métriques v1", "test")
        recent_path = _required(cfg.paths.drift_report, "rapport de dérive")
        recent_keys = ("models", model, "recent", "micro_f1")
        recent = _micro_f1(recent_path, recent_keys, "rapport de dérive", None)
        root = cfg.root

    drop = round(100 * (reference - recent), DROP_DECIMALS)
    return DriftVerdict(
        generation=generation,
        model=model,
        reference_micro_f1=reference,
        recent_micro_f1=recent,
        drop_points=drop,
        max_drop_points=max_drop,
        sources=(_label(ref_path, ref_keys, root), _label(recent_path, recent_keys, root)),
        ok=drop <= max_drop,
    )


def _write_summary(verdict: DriftVerdict) -> None:
    target = os.environ.get(SUMMARY_ENV_VAR)
    if not target:
        return
    rows = [
        ("Génération", verdict.generation),
        ("Modèle", verdict.model),
        ("micro-F1 de référence", f"{verdict.reference_micro_f1:.4f}"),
        ("micro-F1 récent", f"{verdict.recent_micro_f1:.4f}"),
        ("Baisse (points)", f"{verdict.drop_points:.2f}"),
        ("X (points)", f"{verdict.max_drop_points:g}"),
        ("Sources", f"`{verdict.sources[0]}` ; `{verdict.sources[1]}`"),
        ("Verdict", "dans la tolérance" if verdict.ok else "dérive au-delà de X"),
    ]
    lines = ["| Mesure | Valeur |", "| --- | --- |", *(f"| {k} | {v} |" for k, v in rows)]
    with open(target, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _escape(text: str) -> str:
    """Escape a workflow-command payload (``%``, CR, LF) per the GitHub protocol."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _annotate(level: str, title: str, message: str) -> None:
    """GitHub workflow command: shown at the top of the run page."""
    sys.stdout.write(f"::{level} title={_escape(title)}::{_escape(message)}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Drift guard on the served model (reports only).")
    parser.add_argument("--config", type=Path, default=None, help="config.yaml (default: project)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        verdict = check_drift(load_config(args.config))
    except FileNotFoundError as exc:
        verdict = None
        problem = f"configuration introuvable : {exc.filename}"
    except GuardConfigError as exc:
        verdict = None
        problem = str(exc)
    except (ValueError, KeyError, TypeError) as exc:
        verdict = None
        problem = f"configuration invalide : {exc!r}"
    if verdict is None:
        logger.error("garde-fou de dérive : %s", problem)
        _annotate("error", "Garde-fou de dérive", problem)
        return 2
    message = verdict.message()
    title = f"Dérive de {verdict.model} ({verdict.generation})"
    if verdict.ok:
        logger.info(message)
        _annotate("notice", title, message)
    else:
        logger.error(message)
        _annotate("error", title, message)
    _write_summary(verdict)
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    sys.exit(main())
