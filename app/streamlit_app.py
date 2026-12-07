"""StackTagger Streamlit demo (T11): rendering only.

Talks to the API through ``stacktagger.app_client`` and reads the versioned reports through
``stacktagger.app_reports``; both are called as module attributes so tests can monkeypatch
them. No number is written here: every figure comes from the API or from ``REPORTS_DIR``.
Run with ``make app``.
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from stacktagger import app_client, app_reports
from stacktagger.app_client import (
    ApiClient,
    ApiError,
    ApiUnavailableError,
    HealthStatus,
    ModelSuggestion,
)

TAB_LABELS = ["Suggérer des tags", "Questions similaires", "Comparaison des modèles"]
EXAMPLES = [
    "How to parse JSON in Python with requests?",
    "jQuery ajax call returns undefined",
    "Segmentation fault when using malloc in C",
    "How to center a div with CSS?",
]
TITLE_LENGTH_ERROR = "titre de 3 à 300 caractères"
DEFAULT_TOP_K = 5
MAX_TOP_K = 10
DEFAULT_K = 5
MAX_K = 20
REFERENCE_MODEL = "distilbert"  # latency reference of the recommendation box
VAL_UNAVAILABLE = "val indisponible (reports/val_metrics.json absent : lancez make val-summary)"
WINNERS_CURSE = (
    "Malédiction du gagnant : choisir la configuration et les seuils sur Val gonfle le score "
    "Val ; le Test, jamais utilisé pour régler, donne l'estimation honnête."
)


def _show_api_error(exc: ApiError) -> None:
    if exc.status_code == 422:
        st.error(f"Requête refusée : {TITLE_LENGTH_ERROR}.")
    elif exc.status_code == 503:
        st.error(exc.detail)
    else:
        st.error(f"Erreur de l'API (HTTP {exc.status_code}) : {exc.detail}")


def render_sidebar(client: ApiClient) -> HealthStatus | None:
    """API status (never cached: it must reflect the API right now)."""
    st.sidebar.header("API")
    st.sidebar.caption(client.base_url)
    try:
        health = client.health()
    except ApiUnavailableError as exc:
        st.sidebar.error(str(exc))
        st.sidebar.code("make serve")
        st.sidebar.code("docker compose up")
        return None
    except ApiError as exc:
        st.sidebar.error(f"/health en erreur (HTTP {exc.status_code}) : {exc.detail}")
        return None
    if health.degraded:
        st.sidebar.warning(f"Statut : {health.status}")
    else:
        st.sidebar.success(f"Statut : {health.status}")
    st.sidebar.markdown("**Modèles chargés** : " + (", ".join(health.models_loaded) or "aucun"))
    for name, reason in health.models_unavailable.items():
        st.sidebar.markdown(f"**{name}** indisponible : {reason}")
    similarity = "disponible" if health.similarity_available else "indisponible"
    st.sidebar.markdown(f"**Recherche de similarité** : {similarity}")
    return health


def _set_title(example: str) -> None:
    st.session_state["title"] = example


def _render_suggestion(suggestion: ModelSuggestion, recommended: bool) -> None:
    badge = " :green-badge[recommandé]" if recommended else ""
    st.markdown(f"#### {suggestion.model}{badge}")
    st.caption(f"latence : {suggestion.latency_ms:.1f} ms")
    predicted = [t.tag for t in suggestion.tags if t.above_threshold]
    if predicted:
        st.markdown("**Prédiction : " + ", ".join(predicted) + "**")
    else:
        st.markdown("aucun tag n'atteint son seuil")
    table = pd.DataFrame(
        {
            "Tag": [t.tag for t in suggestion.tags],
            "Score": [t.score for t in suggestion.tags],
            "atteint son seuil": [t.above_threshold for t in suggestion.tags],
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn(
                "Score", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "atteint son seuil": st.column_config.CheckboxColumn("atteint son seuil"),
        },
    )


def render_suggest_tab(client: ApiClient, recommended: str) -> None:
    st.text_input("Titre de la question", key="title")
    columns = st.columns(len(EXAMPLES))
    for column, example in zip(columns, EXAMPLES, strict=True):
        column.button(example, on_click=_set_title, args=(example,), key=f"example-{example}")
    top_k = st.slider("Nombre de tags (top_k)", 1, MAX_TOP_K, DEFAULT_TOP_K, key="top_k")
    if not st.button("Suggérer", type="primary", key="suggest"):
        return
    try:
        suggestions = client.compare(st.session_state.get("title", ""), top_k)
    except ApiUnavailableError as exc:
        st.error(str(exc))
        return
    except ApiError as exc:
        _show_api_error(exc)
        return
    ordered = app_client.order_for_display(suggestions, recommended=recommended)
    for i, (column, suggestion) in enumerate(zip(st.columns(len(ordered)), ordered, strict=True)):
        with column:
            _render_suggestion(suggestion, recommended=i == 0 and suggestion.model == recommended)


def render_similar_tab(client: ApiClient) -> None:
    title = st.text_input("Titre de la question", key="similar_title")
    k = st.slider("Nombre de questions (k)", 1, MAX_K, DEFAULT_K, key="k")
    if not st.button("Chercher", type="primary", key="search"):
        return
    try:
        results = client.similar(title, k)
    except ApiUnavailableError as exc:
        st.error(str(exc))
        return
    except ApiError as exc:
        if exc.status_code == 503:
            st.warning(f"Recherche de similarité indisponible : {exc.detail}")
        else:
            _show_api_error(exc)
        return
    table = pd.DataFrame(
        {
            "Titre": [r.title for r in results],
            "Tags": [", ".join(r.tags) for r in results],
            "Score": [r.score for r in results],
            "Lien": [r.url for r in results],
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        column_config={"Lien": st.column_config.LinkColumn("Lien")},
    )


def _quality_latency_chart(comparison: app_reports.Comparison, recommended: str) -> alt.Chart:
    points = pd.DataFrame(
        [
            {
                "Modèle": m.model,
                "Latence p50 (ms)": m.latency_p50_ms,
                "micro-F1 Test": m.micro_f1,
                "IC95 bas": m.micro_f1_ci95[0] if m.micro_f1_ci95 else m.micro_f1,
                "IC95 haut": m.micro_f1_ci95[1] if m.micro_f1_ci95 else m.micro_f1,
                "Recommandé": m.model == recommended,
            }
            for m in comparison.models
            if m.latency_p50_ms is not None and m.micro_f1 is not None
        ]
    )
    base = alt.Chart(points).encode(
        x=alt.X("Latence p50 (ms):Q", scale=alt.Scale(type="log")),
    )
    bars = base.mark_rule().encode(y="IC95 bas:Q", y2="IC95 haut:Q")
    dots = base.mark_circle(size=120).encode(
        y=alt.Y("micro-F1 Test:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("Recommandé:N"),
        tooltip=["Modèle", "Latence p50 (ms)", "micro-F1 Test", "IC95 bas", "IC95 haut"],
    )
    labels = base.mark_text(align="left", dx=8).encode(y="micro-F1 Test:Q", text="Modèle:N")
    return bars + dots + labels


def _recommendation_text(comparison: app_reports.Comparison, recommended: str) -> str | None:
    rec = app_reports.recommend(comparison, recommended)
    if rec is None:
        return None
    lines = [f"**Modèle recommandé : {rec.model}** (micro-F1 Test {rec.test_micro_f1:.3f}"]
    if rec.ci95 is not None:
        lines[0] += f", IC95 [{rec.ci95[0]:.3f}, {rec.ci95[1]:.3f}]"
    lines[0] += ")."
    reference = next((m for m in comparison.models if m.model == REFERENCE_MODEL), None)
    if (
        rec.model != REFERENCE_MODEL
        and rec.latency_p50_ms is not None
        and reference is not None
        and reference.latency_p50_ms is not None
    ):
        lines.append(
            f"Latence p50 : {rec.latency_p50_ms:.3g} ms, contre "
            f"{reference.latency_p50_ms:.3g} ms pour {REFERENCE_MODEL}."
        )
    if not comparison.val_available:
        lines.append(VAL_UNAVAILABLE)
    elif rec.val_micro_f1 is None or rec.val_test_drop is None:
        lines.append(f"val indisponible pour {rec.model} : relancez make val-summary")
    else:
        lines.append(
            f"Val → Test : micro-F1 {rec.val_micro_f1:.3f} sur Val, {rec.test_micro_f1:.3f} "
            f"sur Test (écart {rec.val_test_drop:+.3f})."
        )
        if rec.best_val_model is not None:
            lines.append(f"Meilleur modèle sur Val : {rec.best_val_model}.")
        lines.append(WINNERS_CURSE)
    return "\n\n".join(lines)


def render_comparison_tab(reports_dir: Path, recommended: str) -> None:
    comparison = app_reports.load_comparison(reports_dir)
    if comparison.empty:
        st.info(f"Aucun rapport trouvé dans {reports_dir} : lancez make evaluate")
        return
    for warning in comparison.warnings:
        st.caption(warning)
    if comparison.models:
        st.dataframe(app_reports.comparison_table(comparison), hide_index=True)
        st.altair_chart(_quality_latency_chart(comparison, recommended))
        for m in comparison.models:
            if m.val_seeds_mean is not None and m.val_seeds_std is not None:
                st.caption(
                    f"{m.model} : micro-F1 Val moyen sur les seeds "
                    f"{m.val_seeds_mean:.3f} ± {m.val_seeds_std:.3f}"
                )
    similarity = comparison.similarity
    if similarity is not None:
        st.subheader("Recherche de similarité")
        latency = (
            f", latence p50 {similarity.query_latency_p50_ms:.3g} ms"
            if similarity.query_latency_p50_ms is not None
            else ""
        )
        st.markdown(
            f"tag-overlap@{similarity.k} : {similarity.tag_overlap_at_k:.3f} sur "
            f"{similarity.n_indexed} questions indexées{latency} (encodeur {similarity.encoder})."
        )
    text = _recommendation_text(comparison, recommended)
    if text is not None:
        st.info(text)


def main() -> None:
    st.set_page_config(page_title="StackTagger", layout="wide")
    st.title("StackTagger")
    client = app_client.client_from_env()
    health = render_sidebar(client)
    recommended = health.default_model if health else app_reports.RECOMMENDED_MODEL
    suggest, similar, comparison = st.tabs(TAB_LABELS)
    with suggest:
        render_suggest_tab(client, recommended)
    with similar:
        render_similar_tab(client)
    with comparison:
        render_comparison_tab(app_reports.reports_dir_from_env(), recommended)


main()
