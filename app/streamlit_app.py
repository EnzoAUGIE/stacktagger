"""StackTagger Streamlit demo (T11): rendering only.

Talks to the API through ``stacktagger.app_client`` and reads the versioned reports through
``stacktagger.app_reports``; both are called as module attributes so tests can monkeypatch
them. No number is written here: every figure comes from the API or from ``REPORTS_DIR``.
Run with ``make app``.
"""

from __future__ import annotations

import logging

import altair as alt
import pandas as pd
import streamlit as st

from stacktagger import app_client, app_reports
from stacktagger.app_client import (
    API_WAKING_MESSAGE,
    ApiClient,
    ApiError,
    ApiUnavailableError,
    ApiWakingError,
    BatchSuggestion,
    HealthStatus,
    ModelSuggestion,
)

logger = logging.getLogger("stacktagger.streamlit_app")

TAB_LABELS = [
    "Suggérer des tags",
    "Questions similaires",
    "Comparaison des modèles",
    "Prédiction par fichier",
]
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
FILE_ERROR_STATUSES = (413, 415, 422)  # the API writes a readable detail (limits included)
CALIBRATED_LABEL = "Seuils calibrés (recommandé)"
GLOBAL_LABEL = "Seuil global"
THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.95
THRESHOLD_STEP = 0.05
THRESHOLD_DEFAULT = 0.5
THRESHOLD_HELP = (
    "Un seuil plus haut propose moins de tags et moins de faux positifs, mais fait manquer "
    "plus de tags."
)
ALL_MODELS_LABEL = "Tous les modèles (comparaison)"
DOCS_LABEL = "Documentation de l'API"
DEFAULT_MODEL_LABEL = "modèle par défaut de l'API"
FILE_BATCH_KEY = "file_batch"  # last result, kept across the reruns of the download buttons
VAL_UNAVAILABLE = "val indisponible (reports/val_metrics.json absent : lancez make val-summary)"
WINNERS_CURSE = (
    "Malédiction du gagnant : choisir la configuration et les seuils sur Val gonfle le score "
    "Val ; le Test, jamais utilisé pour régler, donne l'estimation honnête."
)


THRESHOLD_CURVE_UNAVAILABLE = (
    "Courbe du seuil global indisponible (reports/v2/threshold_curve.json absent : "
    "lancez make threshold-curve-v2)."
)
WAKING_SPINNER = "L'API se réveille, environ 1 min…"
UNEXPECTED_ERROR = (
    "Une erreur inattendue s'est produite. Rechargez la page ou réessayez dans un instant."
)


def _show_api_error(exc: ApiError) -> None:
    if exc.status_code == 422:
        st.error(f"Requête refusée : {TITLE_LENGTH_ERROR}.")
    elif exc.status_code == 503:
        st.error(exc.detail)
    else:
        st.error(f"Erreur de l'API (HTTP {exc.status_code}) : {exc.detail}")


def _show_api_waking() -> None:
    """Hint and retry button; a click reruns the script, which calls /health again."""
    st.sidebar.info(API_WAKING_MESSAGE)
    st.sidebar.button("Réessayer", key="retry-api")


def render_sidebar(client: ApiClient) -> HealthStatus | None:
    """API status (never cached: it must reflect the API right now)."""
    st.sidebar.header("API")
    st.sidebar.caption(client.base_url)
    st.sidebar.markdown(f"[{DOCS_LABEL}]({client.base_url}/docs)")
    try:
        with st.sidebar, st.spinner(WAKING_SPINNER):
            health = client.health()
    except ApiWakingError:
        _show_api_waking()
        return None
    except ApiUnavailableError as exc:
        st.sidebar.error(str(exc))
        st.sidebar.code("make serve")
        st.sidebar.code("docker compose up")
        _show_api_waking()
        return None
    except ApiError as exc:
        st.sidebar.error(f"/health en erreur (HTTP {exc.status_code}) : {exc.detail}")
        _show_api_waking()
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


def _threshold_controls(key: str) -> float | None:
    """Mode radio and, in global mode only, the slider; ``None`` = calibrated per-tag thresholds."""
    mode = st.radio(
        "Seuils de décision",
        [CALIBRATED_LABEL, GLOBAL_LABEL],
        key=f"{key}_threshold_mode",
        horizontal=True,
    )
    if mode != GLOBAL_LABEL:
        return None
    value = st.slider(
        "Seuil global",
        THRESHOLD_MIN,
        THRESHOLD_MAX,
        THRESHOLD_DEFAULT,
        THRESHOLD_STEP,
        key=f"{key}_threshold",
    )
    st.caption(THRESHOLD_HELP)
    return round(float(value), 2)


def _threshold_caption(mode: str, used: float | None) -> str | None:
    if mode != "global" or used is None:
        return None
    return f"seuil global : {used:.2f} pour tous les tags"


def _set_title(example: str) -> None:
    st.session_state["title"] = example


def _render_suggestion(suggestion: ModelSuggestion, recommended: bool) -> None:
    badge = " :green-badge[recommandé]" if recommended else ""
    st.markdown(f"#### {suggestion.model}{badge}")
    st.caption(f"latence : {suggestion.latency_ms:.1f} ms")
    threshold_caption = _threshold_caption(suggestion.threshold_mode, suggestion.threshold_used)
    if threshold_caption:
        st.caption(threshold_caption)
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


def _suggest_model_choices(health: HealthStatus | None, recommended: str) -> list[str]:
    """``ALL_MODELS_LABEL`` then every loaded model (from /health), the recommended one first."""
    loaded = [name for name in _file_model_choices(health, recommended) if name is not None]
    return [ALL_MODELS_LABEL, *loaded]


def render_suggest_tab(client: ApiClient, recommended: str, health: HealthStatus | None) -> None:
    st.text_input("Titre de la question", key="title")
    columns = st.columns(len(EXAMPLES))
    for column, example in zip(columns, EXAMPLES, strict=True):
        column.button(example, on_click=_set_title, args=(example,), key=f"example-{example}")
    choices = _suggest_model_choices(health, recommended)
    model = st.selectbox(
        "Modèle",
        choices,
        index=choices.index(recommended) if recommended in choices else 0,
        format_func=lambda name: f"{name} (recommandé)" if name == recommended else name,
        key="suggest_model",
    )
    top_k = st.slider("Nombre de tags (top_k)", 1, MAX_TOP_K, DEFAULT_TOP_K, key="top_k")
    threshold = _threshold_controls("suggest")
    if not st.button("Suggérer", type="primary", key="suggest"):
        return
    title = st.session_state.get("title", "")
    try:
        if model == ALL_MODELS_LABEL:
            suggestions = client.compare(title, top_k, threshold=threshold)
        else:
            suggestions = [client.predict(title, top_k, model=model, threshold=threshold)]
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


def _file_model_choices(health: HealthStatus | None, recommended: str) -> list[str | None]:
    """Loaded models, the recommended one first; ``None`` = the API default (health unknown)."""
    if health is None or not health.models_loaded:
        return [None]
    loaded = list(health.models_loaded)
    return sorted(loaded, key=lambda name: name != recommended)


def _batch_table(batch: BatchSuggestion) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Titre": [p.title for p in batch.predictions],
            "Prédiction": [
                ", ".join(p.predicted) or "aucun tag n'atteint son seuil" for p in batch.predictions
            ],
            "Suggestion": [
                ", ".join(f"{t.tag} ({t.score:.2f})" for t in p.tags) for p in batch.predictions
            ],
        }
    )


def render_file_tab(client: ApiClient, recommended: str, health: HealthStatus | None) -> None:
    """Upload a .csv / .txt of titles, show each title's Prediction and Suggestion."""
    uploaded = st.file_uploader(
        "Fichier de titres (.csv avec une colonne title, ou .txt, un titre par ligne)",
        type=["csv", "txt"],
        key="titles_file",
    )
    st.download_button(
        "Télécharger un exemple",
        app_client.example_csv(EXAMPLES),
        file_name="titles_example.csv",
        mime="text/csv",
        key="download_example",
    )
    model = st.selectbox(
        "Modèle",
        _file_model_choices(health, recommended),
        format_func=lambda name: DEFAULT_MODEL_LABEL if name is None else name,
        key="file_model",
    )
    top_k = st.slider("Nombre de tags (top_k)", 1, MAX_TOP_K, DEFAULT_TOP_K, key="file_top_k")
    threshold = _threshold_controls("file")
    if st.button("Prédire", type="primary", key="predict_file"):
        st.session_state.pop(FILE_BATCH_KEY, None)
        if uploaded is None:
            st.warning("Choisissez d'abord un fichier.")
        else:
            try:
                st.session_state[FILE_BATCH_KEY] = client.predict_file(
                    uploaded.name,
                    uploaded.getvalue(),
                    model=model,
                    top_k=top_k,
                    threshold=threshold,
                )
            except ApiUnavailableError as exc:
                st.error(str(exc))
            except ApiError as exc:
                if exc.status_code in FILE_ERROR_STATUSES:
                    st.error(exc.detail)
                else:
                    _show_api_error(exc)
    batch = st.session_state.get(FILE_BATCH_KEY)
    if batch is None:
        return
    st.caption(
        f"modèle : {batch.model} · {batch.n_titles} titres · latence du lot : "
        f"{batch.latency_ms:.1f} ms"
    )
    threshold_caption = _threshold_caption(batch.threshold_mode, batch.threshold_used)
    if threshold_caption:
        st.caption(threshold_caption)
    st.dataframe(_batch_table(batch), hide_index=True)
    st.download_button(
        "Télécharger les résultats (CSV)",
        app_client.results_to_csv(batch),
        file_name="stacktagger_results.csv",
        mime="text/csv",
        key="download_results",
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


def _score_text(score: app_reports.Score | None) -> str:
    if score is None:
        return app_reports.MISSING
    text = f"{score.micro_f1:.3f}"
    if score.ci95 is not None:
        text += f" [{score.ci95[0]:.3f}, {score.ci95[1]:.3f}]"
    return text


def _rate_text(rate: app_reports.Rate | None) -> str:
    if rate is None:
        return app_reports.MISSING
    text = f"{rate.rate:.3f}"
    if rate.ci95 is not None:
        text += f" [{rate.ci95[0]:.3f}, {rate.ci95[1]:.3f}]"
    return text


def _render_evolution(evolution: app_reports.Evolution | None, generation: str) -> None:
    st.subheader(f"Évolution v1 → {generation} et dérive")
    if evolution is None:
        st.caption("Rapports de dérive et de comparaison v1 indisponibles : rien à afficher.")
        return
    st.markdown(
        f"micro-F1 de **{evolution.model}** (IC95) :\n\n"
        f"- v1 sur test v1 : {_score_text(evolution.v1_on_v1_test)}\n"
        f"- {generation} sur test v1 : {_score_text(evolution.v2_on_v1_test)} "
        "(informatif, test déjà consulté)\n"
        f"- v1 sur test récent : {_score_text(evolution.v1_on_recent)}\n"
        f"- {generation} sur test récent : {_score_text(evolution.v2_on_recent)}"
    )
    if evolution.served_max_drop_points is not None and evolution.served_drop_points is not None:
        within = evolution.served_drop_points <= evolution.served_max_drop_points
        st.markdown(
            f"**Garde-fou {generation} (génération servie)** : seuil X = "
            f"{evolution.served_max_drop_points:g} points, baisse observée "
            f"{evolution.served_drop_points:.2f} points (test v1 − test récent), "
            + ("dans la tolérance." if within else "au-delà de la tolérance.")
        )
    if evolution.v1_observed_drop_points is not None and evolution.v1_max_drop_points is not None:
        st.markdown(
            f"Garde-fou v1 (pour mémoire) : seuil X = {evolution.v1_max_drop_points:g} points, "
            f"baisse observée {evolution.v1_observed_drop_points:.1f} points."
        )
    if evolution.recent_n_questions is not None:
        st.caption(f"Jeu récent : {evolution.recent_n_questions} questions.")


def _render_out_of_space(rows: list[app_reports.OutOfSpace], generation: str) -> None:
    if not rows:
        return
    n = next((r.n_questions for r in rows if r.n_questions is not None), None)
    st.markdown(
        "**Faux positifs hors vocabulaire** (questions hors des 30 tags, test récent"
        + (f", n = {n}" if n is not None else "")
        + ") : part des questions pour lesquelles un tag est prédit."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Modèle": [r.model for r in rows],
                "v1 [IC95]": [_rate_text(r.v1) for r in rows],
                f"{generation} [IC95]": [_rate_text(r.v2) for r in rows],
            }
        ),
        hide_index=True,
    )


def _curve_chart(points: pd.DataFrame, column: str) -> alt.Chart:
    return (
        alt.Chart(points)
        .mark_line(point=True)
        .encode(
            x=alt.X("Seuil global:Q", scale=alt.Scale(zero=False)),
            y=alt.Y(f"{column}:Q"),
            color="Modèle:N",
            tooltip=list(points.columns),
        )
    )


def _render_threshold_curve(served: app_reports.ServedReports) -> None:
    st.subheader("Effet du seuil global (Val)")
    curve = app_reports.load_threshold_curve(served)
    if curve is None:
        st.caption(THRESHOLD_CURVE_UNAVAILABLE)
        return
    st.caption(
        f"Calculé sur Val uniquement ({curve.n_labelled} questions étiquetées, "
        f"{curve.n_out_of_space} hors vocabulaire), jamais sur le test : un seuil plus haut "
        "réduit les faux positifs hors vocabulaire mais fait manquer des tags."
    )
    st.altair_chart(_curve_chart(curve.points, app_reports.CURVE_COLUMNS[2]))
    st.altair_chart(_curve_chart(curve.points, app_reports.CURVE_COLUMNS[3]))


def render_comparison_tab(served: app_reports.ServedReports, recommended: str) -> None:
    comparison = app_reports.load_comparison(served)
    if comparison.empty:
        st.info(f"Aucun rapport trouvé dans {served.root} : lancez make evaluate")
        return
    for warning in comparison.warnings:
        st.caption(warning)
    if comparison.generation != app_reports.DEFAULT_GENERATION:
        st.markdown(
            f"**Génération {comparison.generation}, {app_reports.split_label(comparison.split)}**"
        )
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
    elif comparison.similarity_note is not None:
        st.subheader("Recherche de similarité")
        st.caption(comparison.similarity_note)
    text = _recommendation_text(comparison, recommended)
    if text is not None:
        st.info(text)
    if comparison.generation != app_reports.DEFAULT_GENERATION:
        _render_evolution(app_reports.load_evolution(served, recommended), comparison.generation)
        _render_out_of_space(app_reports.load_out_of_space(served), comparison.generation)
        _render_threshold_curve(served)


def _render_page() -> None:
    st.set_page_config(page_title="StackTagger", layout="wide")
    st.title("StackTagger")
    client = app_client.client_from_env()
    health = render_sidebar(client)
    recommended = health.default_model if health else app_reports.RECOMMENDED_MODEL
    suggest, similar, comparison, by_file = st.tabs(TAB_LABELS)
    with suggest:
        render_suggest_tab(client, recommended, health)
    with similar:
        render_similar_tab(client)
    with comparison:
        try:
            served = app_reports.served_reports_from_env()
        except ValueError as exc:
            st.error(str(exc))
        else:
            render_comparison_tab(served, recommended)
    with by_file:
        render_file_tab(client, recommended, health)


def main() -> None:
    """Render the page; an unexpected error is logged and never shown as a Python traceback."""
    try:
        _render_page()
    except Exception:  # Streamlit's own control flow exceptions derive from BaseException
        logger.exception("unexpected error in the demo")
        st.error(UNEXPECTED_ERROR)
        st.button("Réessayer", key="retry-error")


main()
