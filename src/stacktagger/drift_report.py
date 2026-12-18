"""Renders ``reports/drift_recent.json`` into ``reports/drift_recent.md`` and the EDA block.

``python -m stacktagger.drift_report`` (``make drift-report``). It reads the JSON only: never the
recent CSV nor the models. Every number comes from the report; scores use 3 decimals, as in
``report.py``. Rendering is deterministic: two runs give the same bytes.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any

from stacktagger.config import load_config, setup_logging

logger = logging.getLogger(__name__)

EDA_MARKER = "recent-dataset"
EDA_HEADING = "5. Jeu récent (stackoverflow_questions.csv)"
MISSING = "—"
JSON_SOURCE = "reports/drift_recent.json"
_GUARD_METHOD_FR = (
    "Méthode : X = ceil(100 × √(h_v1² + h_récent²)) points de micro-F1 pour le modèle de "
    "production, où h_v1 et h_récent sont les demi-largeurs des IC95 bootstrap du Test v1 et du "
    "jeu récent (échantillons indépendants, même protocole). Une baisse plus grande dépasse le "
    "bruit d'échantillonnage des deux mesures."
)
_GENERATED = "Généré par `make drift-report` depuis `reports/drift_recent.json`, ne pas éditer"


def _fmt(value: float | None, spec: str = ".3f") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return MISSING
    return format(value, spec)


def _pct(share: float) -> str:
    return f"{100 * share:.1f} %"


def _signed(value: float, spec: str = "+.1f") -> str:
    return format(value, spec)


def _ci(ci: list[float]) -> str:
    return f"[{ci[0]:.3f} ; {ci[1]:.3f}]"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _header(report: dict[str, Any]) -> str:
    return f"{_GENERATED} (mesure du {report['generated_at']}, commit {report['git_commit']})."


def _dataset_table(report: dict[str, Any]) -> list[str]:
    d = report["dataset"]
    hist = report["historical_reference"]
    hist_tags = d["tags_per_question_hist"]
    rows = [
        ["Lignes de données lues", str(d["n_rows"])],
        ["Questions retenues", str(d["n_questions"])],
        ["Questions écartées (titre vide)", str(d["n_empty_questions"])],
        ["BOM UTF-8 présent", "oui" if d["has_bom"] else "non"],
        ["Tags distincts", str(d["n_distinct_tags"])],
        ["Tags distincts hors `null`", str(d["n_distinct_tags_without_null"])],
        ["Affectations de tags", str(d["n_tag_assignments"])],
        ["Tags par question (moyenne)", f"{d['tags_per_question_mean']:.2f}"],
        [
            "Tags par question (répartition 0 à 5)",
            " · ".join(f"{k} → {v}" for k, v in hist_tags.items()),
        ],
        ["Occurrences du tag `null`", str(d["n_null_tag"])],
        ["Tags modifiés par la normalisation", str(d["n_tags_normalized"])],
        ["Doublons de tags supprimés", str(d["n_duplicate_tags"])],
        [
            "Titre, caractères (moyenne · médiane · min · max)",
            _summary(d["title_chars"]),
        ],
        ["Titre, mots (moyenne · médiane · min · max)", _summary(d["title_words"])],
        ["Titres en double dans le jeu récent", str(d["n_duplicate_titles_within"])],
        [
            f"Titres communs avec le jeu historique ({hist['n_questions']} questions)",
            str(d["n_titles_common_with_historical"]),
        ],
        [
            "Titres communs, sans tenir compte de la casse",
            str(d["n_titles_common_with_historical_casefold"]),
        ],
        ["Questions avec au moins un tag du Top-30 v1", str(d["n_labelled"])],
        ["Questions sans aucun tag du Top-30 v1 (hors espace)", str(d["n_out_of_space"])],
        [
            "Labels du Top-30 par question étiquetée (moyenne)",
            f"{d['labels_per_labelled_question_mean']:.2f}",
        ],
        [
            "Labels du Top-30 par question étiquetée (répartition)",
            " · ".join(f"{k} → {v}" for k, v in d["labels_per_question_hist"].items()),
        ],
    ]
    return _table(["Indicateur", "Valeur"], rows)


def _summary(stats: dict[str, float]) -> str:
    return " · ".join(f"{stats[k]:.1f}" for k in ("mean", "median", "min", "max"))


def _frequency_table(report: dict[str, Any]) -> list[str]:
    rows = [
        [
            f"`{row['tag']}`",
            str(row["historical_count"]),
            _pct(row["historical_share"]),
            str(row["recent_count"]),
            _pct(row["recent_share"]),
            _signed(row["delta_share_points"]),
        ]
        for row in report["label_frequencies"]
    ]
    header = [
        "Tag",
        "Historique (questions)",
        "Historique (part)",
        "Récent (questions)",
        "Récent (part)",
        "Écart (points)",
    ]
    return _table(header, rows)


def _tag_list(tags: list[str]) -> str:
    return ", ".join(f"`{tag}`" for tag in tags) if tags else "aucun"


def _vocabulary_lines(report: dict[str, Any]) -> list[str]:
    emerging = report["emerging_tags"]
    overlap = report["recent_top30_overlap"]
    n_recent = report["dataset"]["n_questions"]
    return [
        "#### Tags du Top-30 v1 disparus (aucune question récente)",
        "",
        _tag_list(report["disappeared_labels"]) + ".",
        "",
        f"#### Tags émergents ({len(emerging)} premiers, absents du jeu historique)",
        "",
        *_table(
            ["Tag", "Questions récentes", f"Part sur {n_recent} questions"],
            [
                [f"`{row['tag']}`", str(row["recent_count"]), _pct(row["recent_share"])]
                for row in emerging
            ],
        ),
        "",
        "#### Top-30 du jeu récent contre Top-30 v1",
        "",
        f"- Tags communs : {overlap['n_common']}.",
        f"- Seulement dans le Top-30 récent : {_tag_list(overlap['recent_only'])}.",
        f"- Seulement dans le Top-30 v1 : {_tag_list(overlap['historical_only'])}.",
    ]


def render_eda_block(report: dict[str, Any]) -> list[str]:
    """Raw figures of the recent dataset (no model metrics) for ``docs/EDA_FINDINGS.md``."""
    return [
        f"{_header(report)} Source des chiffres : `{JSON_SOURCE}`.",
        "",
        "### Chiffres bruts",
        "",
        *_dataset_table(report),
        "",
        "### Fréquence des 30 tags dans les deux jeux",
        "",
        "Part = questions portant le tag / questions du jeu.",
        "",
        *_frequency_table(report),
        "",
        "### Vocabulaire",
        "",
        *_vocabulary_lines(report),
    ]


def _model_names(report: dict[str, Any]) -> list[str]:
    return list(report["models"])


def _comparison_tables(report: dict[str, Any]) -> list[str]:
    rows = []
    quality = []
    for name, section in report["models"].items():
        recent, ref, delta = section["recent"], section["reference_v1_test"], section["delta"]
        rows.append(
            [
                f"`{name}`",
                f"{_fmt(ref['micro_f1'])} {_ci(ref['micro_f1_ci95'])}",
                f"{_fmt(recent['micro_f1'])} {_ci(recent['micro_f1_ci95'])}",
                _signed(delta["drop_points"], ".2f"),
            ]
        )
        quality.append(
            [
                f"`{name}`",
                f"{_fmt(ref['macro_f1'])} → {_fmt(recent['macro_f1_all_labels'])}",
                f"{_fmt(recent['macro_f1_present_labels'])} ({recent['n_present_labels']} labels)",
                f"{_fmt(ref['precision_at_1'])} → {_fmt(recent['precision_at_1'])}",
                f"{_fmt(ref['recall_at_3'])} → {_fmt(recent['recall_at_3'])}",
                f"{_fmt(recent['precision_at_3'])} / {_fmt(recent['precision_at_3_upper_bound'])}",
                _fmt(recent["empty_prediction_rate"]),
            ]
        )
    return [
        *_table(
            ["Modèle", "micro-F1 Test v1 [IC95]", "micro-F1 jeu récent [IC95]", "Baisse (points)"],
            rows,
        ),
        "",
        "Une baisse négative est une hausse. Mêmes seuils par tag que sur le Test v1.",
        "",
        *_table(
            [
                "Modèle",
                "macro-F1 v1 → récent (30 labels)",
                "macro-F1 récent (labels présents)",
                "P@1 v1 → récent",
                "R@3 v1 → récent",
                "P@3 récent / plafond",
                "Prédictions vides",
            ],
            quality,
        ),
    ]


def _out_of_space_table(report: dict[str, Any]) -> list[str]:
    rows = []
    for name, section in report["models"].items():
        out = section["out_of_space"]
        top = ", ".join(f"`{t['tag']}` ({t['n_questions']})" for t in out["top_predicted_tags"])
        rows.append(
            [
                f"`{name}`",
                str(out["n_questions"]),
                _fmt(out["rate_any_prediction"]),
                _fmt(out["mean_predicted_labels"]),
                top or MISSING,
            ]
        )
    return _table(
        [
            "Modèle",
            "Questions hors espace",
            "Part avec au moins un tag prédit",
            "Tags prédits (moyenne)",
            "Tags les plus prédits (questions)",
        ],
        rows,
    )


def _per_tag_table(report: dict[str, Any]) -> list[str]:
    names = _model_names(report)
    any_model = report["models"][names[0]]
    support = any_model["recent"]["per_tag_support"]
    rows = []
    for tag in support:
        row = [f"`{tag}`", str(support[tag])]
        for name in names:
            section = report["models"][name]
            before = section["reference_v1_test"]["per_tag_f1"][tag]
            after = section["recent"]["per_tag_f1"][tag]
            row.append(f"{_fmt(before)} → {_fmt(after)}")
        rows.append(row)
    return _table(["Tag", "Support récent", *(f"`{n}`" for n in names)], rows)


def _guard_lines(report: dict[str, Any]) -> list[str]:
    guard = report["guard"]
    x = guard["proposed_max_drop_points"]
    rows = [
        [
            f"`{name}`",
            _fmt(info["combined_half_width"], ".4f"),
            _signed(info["observed_drop_points"], ".2f"),
            "oui" if info["within_proposed"] else "non",
        ]
        for name, info in guard["models"].items()
    ]
    std = guard["seed_std_val_distilbert"]
    lines = [
        _GUARD_METHOD_FR,
        "",
        f"- Modèle de production : `{guard['model']}`.",
        f"- Demi-largeur de l'IC95 du Test v1 : {guard['half_width_v1']:.4f}.",
        f"- Demi-largeur de l'IC95 du jeu récent : {guard['half_width_recent']:.4f}.",
        f"- Demi-largeur combinée : {guard['combined_half_width']:.4f}.",
        f"- **X proposé : {x:g} points de micro-F1.**",
        "",
        *_table(
            [
                "Modèle",
                "Demi-largeur combinée",
                "Baisse observée (points)",
                f"Baisse ≤ {x:g} points",
            ],
            rows,
        ),
        "",
    ]
    if std is not None:
        lines += [
            f"Information : l'écart-type entre seeds de la configuration DistilBERT retenue, "
            f"mesuré sur Val, vaut {std:.4f}, contre une demi-largeur combinée de "
            f"{guard['combined_half_width']:.4f} pour `{guard['model']}`. Il n'entre pas dans X.",
            "",
        ]
    lines += [
        "Alternatives écartées :",
        "",
        "- « baisse observée + marge » : le seuil se validerait lui-même ;",
        "- un nombre rond arbitraire : rien dans les données ne le justifie ;",
        "- un bootstrap apparié : impossible, les deux échantillons sont disjoints.",
        "",
        "X est une proposition. Il est validé par Enzo avant d'être écrit dans "
        "`configs/config.yaml` (`drift.max_micro_f1_drop_points`).",
    ]
    return lines


def _limits_lines(report: dict[str, Any]) -> list[str]:
    n_test = next(iter(report["models"].values()))["reference_v1_test"]["n_samples"]
    n_labelled = report["dataset"]["n_labelled"]
    return [
        "- Le jeu récent contient les questions du futur Test v2 : les modèles v1 les "
        "ont évaluées ici, en agrégats seulement. Aucun choix v2 n'est réglé sur ces chiffres.",
        f"- Le Test v1 compte {n_test} questions, le jeu récent étiqueté {n_labelled} : les deux "
        "intervalles n'ont pas la même largeur.",
        "- La distribution des labels diffère entre les jeux (fréquences) : micro-F1 et "
        "macro-F1 ne mesurent pas exactement la même chose.",
        "- P@3 est plafonné par le nombre de labels par question (colonne « plafond »).",
        "- Les tags hors Top-30 v1 ne comptent ni comme vrais positifs ni comme faux négatifs.",
    ]


def render_markdown(report: dict[str, Any]) -> str:
    """Full ``reports/drift_recent.md`` text."""
    protocol = report["protocol"]
    boot = protocol["bootstrap"]
    d = report["dataset"]
    lines = [
        "# Dérive des modèles v1 sur le jeu récent",
        "",
        _header(report),
        "",
        "## 1. Protocole",
        "",
        f"- Fichier : `{protocol['recent_csv']}` (sha256 `{protocol['recent_csv_sha256']}`), "
        "lecture seule, ouvert une seule fois.",
        f"- Espace de labels : {protocol['label_space']}.",
        f"- Seuils : {protocol['thresholds']}.",
        f"- Référence : {protocol['reference']}.",
        f"- Bootstrap : {boot['n_resamples']} tirages, confiance {boot['confidence']}, "
        f"seed {boot['seed']}.",
        f"- Modèles : {', '.join(f'`{m}`' for m in protocol['models'])}.",
        f"- Questions récentes : {d['n_questions']}, dont {d['n_labelled']} avec au moins un tag "
        f"du Top-30 v1 (mesure) et {d['n_out_of_space']} sans (faux positifs hors espace).",
        "",
        "## 2. Test v1 contre jeu récent",
        "",
        *_comparison_tables(report),
        "",
        "## 3. Faux positifs hors espace",
        "",
        "Questions sans aucun tag du Top-30 v1 : tout tag prédit est un faux positif.",
        "",
        *_out_of_space_table(report),
        "",
        "## 4. F1 par tag (Test v1 → jeu récent)",
        "",
        f"{MISSING} : label sans question récente (support 0).",
        "",
        *_per_tag_table(report),
        "",
        "## 5. Fréquence des 30 tags dans les deux jeux",
        "",
        *_frequency_table(report),
        "",
        *_vocabulary_lines(report),
        "",
        "## 6. Proposition du seuil X du test de dérive",
        "",
        *_guard_lines(report),
        "",
        "## 7. Limites",
        "",
        *_limits_lines(report),
        "",
    ]
    return "\n".join(lines)


def replace_block(text: str, marker: str, lines: list[str], *, heading: str) -> str:
    """Replace the ``<!-- BEGIN:marker -->`` block of ``text``, or append it under ``heading``.

    Idempotent: applying it twice gives the same text.

    Raises:
        ValueError: if only one of the two markers is present.
    """
    begin, end = f"<!-- BEGIN:{marker} -->", f"<!-- END:{marker} -->"
    block = "\n".join([begin, *lines, end])
    start, stop = text.find(begin), text.find(end)
    if start < 0 and stop < 0:
        return text.rstrip("\n") + f"\n\n## {heading}\n\n{block}\n"
    if start < 0 or stop < start:
        raise ValueError(f"Unbalanced markers for {marker!r}")
    return text[:start] + block + text[stop + len(end) :]


def main() -> int:
    """CLI entry point (``make drift-report``): 1 when the JSON report does not exist."""
    setup_logging()
    cfg = load_config()
    paths = cfg.paths
    if paths.drift_report is None or paths.drift_report_md is None or paths.eda_findings is None:
        raise ValueError("paths.drift_report, drift_report_md and eda_findings must be configured")
    if not paths.drift_report.exists():
        logger.error("%s not found. Run `make drift` first.", paths.drift_report)
        return 1
    report = json.loads(paths.drift_report.read_text(encoding="utf-8"))
    paths.drift_report_md.parent.mkdir(parents=True, exist_ok=True)
    paths.drift_report_md.write_text(render_markdown(report), encoding="utf-8")
    eda = paths.eda_findings.read_text(encoding="utf-8")
    paths.eda_findings.write_text(
        replace_block(eda, EDA_MARKER, render_eda_block(report), heading=EDA_HEADING),
        encoding="utf-8",
    )
    logger.info("Wrote %s and updated %s", paths.drift_report_md, paths.eda_findings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
