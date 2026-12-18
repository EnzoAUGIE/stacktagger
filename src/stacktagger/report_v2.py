"""Comparative report v1 / v2: ``python -m stacktagger.report_v2`` (``make report-v2``).

Reads JSON only, written by the code: ``reports/v2/metrics/*.json`` (12 files), the v1 Test
reports (``reports/metrics``), ``reports/v2/val_metrics.json``, ``reports/v2/split_v2.json``,
``reports/drift_recent.json`` (T27 aggregate) and ``configs/serving.yaml`` (production model).
Writes ``reports/v2/comparison.md`` and three figures. It states facts and applies the criteria
of the ADRs mechanically; it never concludes (the decision is ADR 0007, Enzo's).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from stacktagger.config import Config, load_base_config, load_config, setup_logging
from stacktagger.drift import propose_max_drop
from stacktagger.models.registry import available_models
from stacktagger.report import _block, _ci_overlap, _fmt, _table

logger = logging.getLogger(__name__)

MARKERS = (
    "split-v2",
    "val-v2",
    "test-recent",
    "test-v1-informative",
    "out-of-space",
    "per-tag",
    "guard-v2",
    "caveats",
    "adr-0005",
)
FIGURES = {  # file names under paths.figures_dir
    "micro_f1": "v2_micro_f1_ci.png",
    "per_tag": "v2_per_tag_f1_delta.png",
    "out_of_space": "v2_out_of_space_rate.png",
}
FIGURE_DPI = 120
INFORMATIVE = "informatif, déjà consulté"
V1_MENTION = (
    "Les questions du test récent v2, étiquetées et négatives, ont été évaluées par les modèles v1 "
    "lors de T27 (mesure de dérive, agrégats sur l'ensemble du jeu récent seulement). "
    "L'inclusion des négatifs a été décidée après lecture du taux agrégé de faux positifs hors "
    "espace de T27 ; aucun autre choix v2 (split, hyperparamètres, seuils, seed) n'a été réglé "
    "sur ces chiffres."
)
ASYMMETRY = (
    "Seules les questions hors espace du jeu récent sont des Négatifs : les questions hors espace "
    "du jeu historique restent hors du split, comme en v1. Un modèle v2 peut apprendre un "
    "raccourci de style (« formulation récente sans tag connu, donc aucun tag ») que ce protocole "
    "ne permet pas de mesurer."
)
DECISION_NOTE = "décision : ADR 0007, à décider par Enzo."
MICRO = ("classification", "micro_f1")
CI95 = ("robustness", "micro_f1_ci95")
P50 = ("ops", "latency_ms", "single", "p50")
_TOP_TAGS_SHOWN = 10


@dataclass(frozen=True)
class V2Sources:
    """Every JSON the report reads, loaded once."""

    models: list[str]
    production: str
    x_v1: float | None
    v2: dict[str, dict[str, Any]]  # <m>.json: v2 on the labelled recent Test
    v1: dict[str, dict[str, Any]]  # <m>_v1_on_test_recent.json: v1 on the same questions
    test_v1_v2: dict[str, dict[str, Any]]  # <m>_test_v1.json (informative)
    test_v1_v1: dict[str, dict[str, Any]]  # reports/metrics/<m>.json (v1 on the Test v1)
    val: dict[str, Any]
    split: dict[str, Any]
    drift: dict[str, Any] | None


def _get(data: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def _read(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `make evaluate-v2` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _ci(data: dict[str, Any]) -> tuple[float, float]:
    low, high = _get(data, *CI95)
    return float(low), float(high)


def _fmt_ci(ci: tuple[float, float] | list[float]) -> str:
    return f"[{ci[0]:.3f} ; {ci[1]:.3f}]"


def _signed(value: float, spec: str = "+.3f") -> str:
    return format(value, spec)


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def load_sources(cfg: Config) -> V2Sources:
    """Load the inputs of ``cfg`` (the v2 config).

    Raises:
        ValueError: ``cfg`` is not the v2 config, or both generations were not scored on the same
            Negatives.
        FileNotFoundError: an expected JSON file is missing.
    """
    base = load_base_config(cfg)
    models = available_models()
    metrics = cfg.paths.metrics_dir
    v2 = {m: _read(metrics / f"{m}.json") for m in models}
    v1 = {m: _read(metrics / f"{m}_v1_on_test_recent.json") for m in models}
    for m in models:
        sha_v1 = _get(v1[m], "extra", "out_of_space_post_ids_sha256")
        sha_v2 = _get(v2[m], "extra", "out_of_space_post_ids_sha256")
        if sha_v1 != sha_v2:
            raise ValueError(
                f"{m}: v1 and v2 were not scored on the same Negatives ({sha_v1} != {sha_v2})"
            )
    drift = _read(cfg.paths.drift_report) if cfg.paths.drift_report.is_file() else None
    serving = yaml.safe_load(cfg.paths.serving.read_text(encoding="utf-8"))
    return V2Sources(
        models=models,
        production=serving["default_model"],
        x_v1=base.drift.max_micro_f1_drop_points if base.drift else None,
        v2=v2,
        v1=v1,
        test_v1_v2={m: _read(metrics / f"{m}_test_v1.json") for m in models},
        test_v1_v1={m: _read(base.paths.metrics_dir / f"{m}.json") for m in models},
        val=_read(cfg.paths.val_metrics),
        split=_read(cfg.paths.split_report),
        drift=drift,
    )


# --- markdown ----------------------------------------------------------------------------


def _header(cfg: Config, s: V2Sources) -> list[str]:
    paths = {
        "metrics": _rel(cfg.paths.metrics_dir, cfg.root),
        "val": _rel(cfg.paths.val_metrics, cfg.root),
        "split": _rel(cfg.paths.split_report, cfg.root),
        "drift": _rel(cfg.paths.drift_report, cfg.root),
    }
    lines = [
        "# Rapport comparatif v1 / v2",
        "",
        "> Généré par `make report-v2` (`python -m stacktagger.report_v2`) à partir des seuls JSON "
        "produits par le code. Ne pas éditer à la main. Les métriques du test récent portent sur "
        "ses **questions étiquetées** ; les Négatifs du test ne servent qu'au taux de faux "
        "positifs hors espace. Aucun « micro-F1 global » mêlant les deux n'est publié.",
        "",
        "Sources :",
        "",
    ]
    for m in s.models:
        lines.append(
            f"- `{paths['metrics']}/{m}*.json` : généré le {s.v2[m].get('generated_at')}, "
            f"commit `{s.v2[m].get('git_commit')}`"
        )
    lines += [
        f"- `{paths['val']}`, `{paths['split']}`, `{paths['drift']}` (agrégat T27), "
        "`reports/metrics/*.json` (Test v1), `configs/serving.yaml` (modèle de production : "
        f"`{s.production}`)",
    ]
    return lines


def _section_split(s: V2Sources) -> list[str]:
    comp, totals = s.split["composition"], s.split["totals"]
    rows = [
        [
            part,
            *(str(comp[part][c]) for c in ("historical", "recent_labelled", "recent_negative")),
            str(sum(comp[part].values())),
        ]
        for part in ("train", "val", "test")
    ]
    rows.append(
        ["total", *(str(totals[c]) for c in ("historical", "recent_labelled", "recent_negative")),
         str(sum(totals.values()))]
    )  # fmt: skip
    body = [
        *_table(["Part", "Historique", "Récent étiqueté", "Négatif", "Total"], rows),
        "",
        f"Seed {s.split['seed']}, ratios {s.split['ratios']}. Méthodes :",
        "",
        *(f"- {name} : {method}" for name, method in s.split["methods"].items()),
    ]
    return ["## 1. Split v2", "", *_block("split-v2", body)]


def _section_val(s: V2Sources) -> list[str]:
    rows = []
    for m in s.models:
        entry = s.val["models"][m]
        labelled, oos = entry["val_labelled"], entry["val_out_of_space"]
        rows.append(
            [
                m,
                _fmt(_get(entry, *MICRO)),
                f"{_fmt(_get(labelled, *MICRO))} (n = {labelled['n']})",
                f"{_fmt(oos['rate_any_prediction'])} (n = {oos['n_questions']})",
            ]
        )
    body = [
        "Val sert au réglage (seuils par tag, arrêt anticipé, seed) : ces chiffres ne sont pas un "
        "argument de comparaison. Le micro-F1 de la Val mixte (étiquetées et Négatifs) est "
        "l'objectif de réglage ; les autres colonnes la ventilent.",
        "",
        *_table(
            [
                "Modèle",
                "micro-F1 Val mixte (objectif de réglage)",
                "micro-F1 Val étiquetées",
                "Taux de faux positifs hors espace (Val)",
            ],
            rows,
        ),
    ]
    return ["## 2. Validation v2", "", *_block("val-v2", body)]


def _micro(d: dict[str, Any]) -> float:
    return float(_get(d, *MICRO))


def _section_test_recent(s: V2Sources) -> list[str]:
    n = s.v2[s.models[0]]["n_samples"]
    micro_rows, other_rows = [], []
    for m in s.models:
        a, b = s.v1[m], s.v2[m]
        overlap = _ci_overlap(_ci(a), _ci(b))
        micro_rows.append(
            [
                m,
                f"{_fmt(_micro(a))} {_fmt_ci(_ci(a))}",
                f"{_fmt(_micro(b))} {_fmt_ci(_ci(b))}",
                _signed(_micro(b) - _micro(a)),
                "oui" if overlap else "non",
            ]
        )
        other_rows.append(
            [
                m,
                f"{_fmt(_get(a, 'classification', 'macro_f1'))} → "
                f"{_fmt(_get(b, 'classification', 'macro_f1'))}",
                f"{_fmt(_get(a, 'extra', 'macro_f1_present_labels'))} → "
                f"{_fmt(_get(b, 'extra', 'macro_f1_present_labels'))} "
                f"({_get(b, 'extra', 'n_present_labels')} labels)",
                f"{_fmt(_get(a, 'ranking', 'precision_at_1'))} → "
                f"{_fmt(_get(b, 'ranking', 'precision_at_1'))}",
                f"{_fmt(_get(a, 'ranking', 'recall_at_3'))} → "
                f"{_fmt(_get(b, 'ranking', 'recall_at_3'))}",
            ]
        )
    body = [
        f"Questions étiquetées du test récent : n = {n}. Mêmes questions pour v1 et v2.",
        "",
        *_table(
            [
                "Modèle",
                "micro-F1 v1 [IC95]",
                "micro-F1 v2 [IC95]",
                "écart v2 − v1",
                "IC95 recouverts",
            ],
            micro_rows,
        ),
        "",
        "Autres métriques (v1 → v2). Le macro-F1 est donné en deux lectures : sur les 30 labels "
        "(un label absent du test compte 0) et sur les labels présents dans le test.",
        "",
        *_table(
            ["Modèle", "macro-F1 (30 labels)", "macro-F1 (labels présents)", "P@1", "R@3"],
            other_rows,
        ),
    ]
    return ["## 3. Test récent (questions étiquetées)", "", *_block("test-recent", body)]


def _section_test_v1(s: V2Sources) -> list[str]:
    rows = []
    for m in s.models:
        a, b = s.test_v1_v1[m], s.test_v1_v2[m]
        rows.append(
            [
                m,
                f"{_fmt(_micro(a))} {_fmt_ci(_ci(a))}",
                f"{_fmt(_micro(b))} {_fmt_ci(_ci(b))}",
                _signed(_micro(b) - _micro(a)),
                INFORMATIVE,
            ]
        )
    body = [
        f"**Test v1 : {INFORMATIVE}.** Ce Test a déjà servi à l'évaluation de v1 ; le score de v2 "
        "n'y est qu'un contrôle de non-régression, jamais un argument de choix.",
        "",
        *_table(
            ["Modèle", "micro-F1 v1 [IC95]", "micro-F1 v2 [IC95]", "écart v2 − v1", "Statut"], rows
        ),
    ]
    return [f"## 4. Test v1 ({INFORMATIVE})", "", *_block("test-v1-informative", body)]


def _top_tags(result: dict[str, Any]) -> str:
    top = result["extra"]["out_of_space_test"]["top_predicted_tags"][:_TOP_TAGS_SHOWN]
    return ", ".join(f"{t['tag']} ({t['n_questions']})" for t in top) or MISSING_TOP


MISSING_TOP = "—"


def _section_out_of_space(s: V2Sources) -> list[str]:
    n = s.v2[s.models[0]]["extra"]["out_of_space_test"]["n_questions"]
    rows, detail, aggregate = [], [], []
    for m in s.models:
        a, b = s.v1[m]["extra"]["out_of_space_test"], s.v2[m]["extra"]["out_of_space_test"]
        rows.append(
            [
                m,
                f"{_fmt(a['rate_any_prediction'])} {_fmt_ci(a['rate_ci95'])}",
                f"{_fmt(b['rate_any_prediction'])} {_fmt_ci(b['rate_ci95'])}",
                _signed(100 * (b["rate_any_prediction"] - a["rate_any_prediction"]), "+.1f"),
                f"{_fmt(a['mean_predicted_labels'])} → {_fmt(b['mean_predicted_labels'])}",
            ]
        )
        detail.append([m, _top_tags(s.v1[m]), _top_tags(s.v2[m])])
        if s.drift is not None:
            rate = _get(s.drift, "models", m, "out_of_space", "rate_any_prediction")
            aggregate.append([m, _fmt(rate)])
    body = [
        f"Négatifs du test récent : n = {n}, **les mêmes pour v1 et v2** (empreinte "
        f"`{s.v2[s.models[0]]['extra']['out_of_space_post_ids_sha256']}` identique dans les deux "
        "fichiers). Une prédiction non vide y est un faux positif hors espace.",
        "",
        *_table(
            [
                "Modèle",
                "Taux v1 [IC95]",
                "Taux v2 [IC95]",
                "écart v2 − v1 (points)",
                "Labels prédits en moyenne (v1 → v2)",
            ],
            rows,
        ),
        "",
        "Les 10 labels les plus prédits sur ces Négatifs (nombre de questions) :",
        "",
        *_table(["Modèle", "v1", "v2"], detail),
    ]
    if aggregate:
        body += [
            "",
            "Rappel du taux agrégé de T27 (`reports/drift_recent.json`) : **agrégat T27 sur tout "
            "le jeu récent, non comparable** aux taux ci-dessus (autre population, v1 seul).",
            "",
            *_table(["Modèle", "Taux agrégé T27 (v1)"], aggregate),
        ]
    return ["## 5. Faux positifs hors espace (Négatifs du test)", "", *_block("out-of-space", body)]


def _section_per_tag(s: V2Sources) -> list[str]:
    labels = s.v2[s.models[0]]["labels"]
    support = s.v2[s.models[0]]["extra"]["per_tag_support"]
    rows = []
    for tag in labels:
        row = [tag, str(support[tag])]
        for m in s.models:
            a = _get(s.v1[m], "classification", "per_tag_f1", tag)
            b = _get(s.v2[m], "classification", "per_tag_f1", tag)
            row.append(MISSING_TOP if support[tag] == 0 else f"{_fmt(a)} → {_fmt(b)}")
        rows.append(row)
    body = [
        "F1 par tag sur les questions étiquetées du test récent (v1 → v2). Un tag sans question "
        "dans le test n'a pas de F1 (—).",
        "",
        *_table(["Tag", "Support", *s.models], rows),
    ]
    return ["## 6. F1 par tag (test récent)", "", *_block("per-tag", body)]


def guard_v2(s: V2Sources) -> dict[str, float | tuple[float, float]]:
    """X v2 from the v2 CIs of the production model, with its two half-widths and the drop."""
    m = s.production
    reference, recent = _ci(s.test_v1_v2[m]), _ci(s.v2[m])
    return {
        "reference_ci": reference,
        "recent_ci": recent,
        "half_width_reference": (reference[1] - reference[0]) / 2,
        "half_width_recent": (recent[1] - recent[0]) / 2,
        "x_v2": propose_max_drop(reference, recent),
        "drop_points": 100 * (_micro(s.test_v1_v2[m]) - _micro(s.v2[m])),
    }


def _section_guard(s: V2Sources) -> list[str]:
    g = guard_v2(s)
    verdict = "dans X v2" if g["drop_points"] <= g["x_v2"] else "au-delà de X v2"
    x_v1 = _fmt(s.x_v1, ".0f") if s.x_v1 is not None else MISSING_TOP
    body = [
        f"Modèle de production : `{s.production}` (`configs/serving.yaml`). Méthode de T27 "
        "appliquée aux IC v2 : X v2 = ceil(100 × √(h_ref² + h_récent²)) points, où h_ref est la "
        "demi-largeur de l'IC95 du micro-F1 de v2 sur le Test v1 "
        f"({INFORMATIVE}) et h_récent celle de l'IC95 de v2 sur les questions étiquetées du test "
        "récent.",
        "",
        *_table(
            ["Grandeur", "Valeur"],
            [
                ["IC95 micro-F1 v2 sur le Test v1", _fmt_ci(g["reference_ci"])],
                ["IC95 micro-F1 v2 sur le test récent", _fmt_ci(g["recent_ci"])],
                ["h_ref", f"{g['half_width_reference']:.4f}"],
                ["h_récent", f"{g['half_width_recent']:.4f}"],
                ["X v2 (points)", f"{g['x_v2']:.0f}"],
                [
                    "Baisse v2 observée (Test v1 − test récent, points)",
                    f"{g['drop_points']:.2f}",
                ],
                ["Verdict mécanique", verdict],
                ["Rappel : X v1 (`configs/config.yaml`, points)", x_v1],
            ],
        ),
    ]
    return ["## 7. Seuil de dérive X v2", "", *_block("guard-v2", body)]


def _section_caveats(s: V2Sources) -> list[str]:
    n = s.split["composition"]["test"]["recent_negative"]
    body = [
        f"- {V1_MENTION}",
        f"- Le test récent compte {n} Négatifs : l'IC95 du taux de faux positifs hors espace est "
        "large ; l'écart v1 / v2 est donné en points, sans test de significativité ajouté.",
        f"- {ASYMMETRY}",
        "- Le test récent ne contient que la part test des questions étiquetées récentes : l'IC95 "
        "du micro-F1 y est plus large que celui de T27 (tout le jeu récent), donc X v2 peut être "
        "plus grand que X v1.",
        "- Le micro-F1 de Val v2 mêle étiquetées et Négatifs : c'est l'objectif de réglage, pas "
        "un résultat. P@k, LRAP et samples-F1 ne sont publiés que sur les étiquetées.",
    ]
    return ["## 8. Limites et mentions", "", *_block("caveats", body)]


def _section_adr(s: V2Sources) -> list[str]:
    m = s.production
    a, b = s.v1[m], s.v2[m]
    overlap = _ci_overlap(_ci(a), _ci(b))

    def leader(path: tuple[str, ...], higher: bool) -> str:
        va, vb = _get(a, *path), _get(b, *path)
        if va == vb:
            return "égalité"
        return "v2" if (vb > va) == higher else "v1"

    def row(label: str, path: tuple[str, ...], higher: bool, spec: str = ".3f") -> list[str]:
        return [label, _fmt(_get(a, *path), spec), _fmt(_get(b, *path), spec), leader(path, higher)]

    rows = [
        row("micro-F1", MICRO, True),
        row("P@1", ("ranking", "precision_at_1"), True),
        row("R@3", ("ranking", "recall_at_3"), True),
        row("Latence p50, 1 titre (ms)", P50, False, ".3g"),
    ]
    body = [
        f"Critère de l'ADR 0005 appliqué au modèle de production `{m}`, v1 contre v2, sur les "
        "questions étiquetées du test récent : (1) IC95 du micro-F1 ; (2) s'ils se recouvrent, "
        "P@1 puis R@3 ; (3) puis la latence ; s'ils ne se recouvrent pas, le micro-F1 décide.",
        "",
        f"IC95 du micro-F1 : v1 {_fmt_ci(_ci(a))}, v2 {_fmt_ci(_ci(b))} : "
        f"{'recouverts' if overlap else 'non recouverts'}.",
        "",
        *_table(["Critère", "v1", "v2", "avantage"], rows),
        "",
        f"Application mécanique, sans conclusion : {DECISION_NOTE}",
    ]
    return ["## 9. Critère de l'ADR 0005, appliqué mécaniquement", "", *_block("adr-0005", body)]


def render(
    cfg: Config, sources: V2Sources | None = None, *, report_path: Path | None = None
) -> str:
    """Full ``comparison.md`` of the v2 config ``cfg``; figure links are relative to the report."""
    s = sources or load_sources(cfg)
    report_path = report_path or cfg.paths.comparison_report

    def link(label: str, name: str) -> str:
        target = os.path.relpath(cfg.paths.figures_dir / name, report_path.parent)
        return f"![{label}]({Path(target).as_posix()})"

    figures = [
        link(label, name)
        for label, name in (
            ("micro-F1 v1 / v2", FIGURES["micro_f1"]),
            ("F1 par tag, v2 − v1", FIGURES["per_tag"]),
            ("faux positifs hors espace", FIGURES["out_of_space"]),
        )
    ]
    sections = [
        _header(cfg, s),
        _section_split(s),
        _section_val(s),
        [*_section_test_recent(s), "", figures[0], "", figures[1]],
        _section_test_v1(s),
        [*_section_out_of_space(s), "", figures[2]],
        _section_per_tag(s),
        _section_guard(s),
        _section_caveats(s),
        _section_adr(s),
    ]
    return "\n\n".join("\n".join(lines) for lines in sections) + "\n"


# --- figures -----------------------------------------------------------------------------


def _save(fig: Any, path: Path) -> Path:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _figure_micro_f1(s: V2Sources, path: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    panels = (
        (axes[0], "Test récent (étiquetées)", s.v1, s.v2),
        (axes[1], f"Test v1 ({INFORMATIVE})", s.test_v1_v1, s.test_v1_v2),
    )
    x = np.arange(len(s.models))
    for ax, title, first, second in panels:
        for offset, label, data in ((-0.2, "v1", first), (0.2, "v2", second)):
            micro = [_micro(data[m]) for m in s.models]
            err = np.array(
                [
                    [v - _ci(data[m])[0], _ci(data[m])[1] - v]
                    for v, m in zip(micro, s.models, strict=True)
                ]
            ).T
            ax.bar(x + offset, micro, 0.4, yerr=err, capsize=4, label=label)
        ax.set_xticks(x, s.models, rotation=15)
        ax.set_title(title)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("micro-F1 (IC95)")
    axes[0].legend()
    return _save(fig, path)


def _figure_per_tag(s: V2Sources, path: Path) -> Path:
    import matplotlib.pyplot as plt

    m = s.production
    support = s.v2[m]["extra"]["per_tag_support"]
    tags = [t for t in s.v2[m]["labels"] if support[t] > 0]
    delta = [
        _get(s.v2[m], "classification", "per_tag_f1", t)
        - _get(s.v1[m], "classification", "per_tag_f1", t)
        for t in tags
    ]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.3 * len(tags) + 1)))
    ax.barh(tags, delta, color=["tab:green" if d >= 0 else "tab:red" for d in delta])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("F1 v2 − F1 v1 (test récent, étiquetées)")
    ax.set_title(f"Écart de F1 par tag, {m}")
    return _save(fig, path)


def _figure_out_of_space(s: V2Sources, path: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(s.models))
    for offset, label, data in ((-0.2, "v1", s.v1), (0.2, "v2", s.v2)):
        oos = [data[m]["extra"]["out_of_space_test"] for m in s.models]
        rate = [o["rate_any_prediction"] for o in oos]
        err = np.array(
            [[r - o["rate_ci95"][0], o["rate_ci95"][1] - r] for r, o in zip(rate, oos, strict=True)]
        ).T
        ax.bar(x + offset, rate, 0.4, yerr=err, capsize=4, label=label)
    ax.set_xticks(x, s.models, rotation=15)
    ax.set_ylabel("taux de faux positifs hors espace (IC95)")
    ax.set_title("Négatifs du test récent : questions avec au moins un tag prédit")
    ax.set_ylim(0, 1)
    ax.legend()
    return _save(fig, path)


def make_figures(s: V2Sources, figures_dir: Path) -> dict[str, Path]:
    """Write the three figures under ``figures_dir``."""
    import matplotlib

    matplotlib.use("Agg")
    figures_dir.mkdir(parents=True, exist_ok=True)
    return {
        "micro_f1": _figure_micro_f1(s, figures_dir / FIGURES["micro_f1"]),
        "per_tag": _figure_per_tag(s, figures_dir / FIGURES["per_tag"]),
        "out_of_space": _figure_out_of_space(s, figures_dir / FIGURES["out_of_space"]),
    }


def write_report(cfg: Config) -> Path:
    """Write the figures then ``paths.comparison_report`` of the v2 config."""
    sources = load_sources(cfg)
    make_figures(sources, cfg.paths.figures_dir)
    path = cfg.paths.comparison_report
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(cfg, sources), encoding="utf-8")
    logger.info("v1 / v2 comparative report written to %s", path)
    return path


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (``make report-v2``); 1 if an input is missing or inconsistent."""
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    setup_logging()
    try:
        write_report(load_config())
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Rapport v2 impossible : %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
