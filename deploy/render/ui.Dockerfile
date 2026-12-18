# syntax=docker/dockerfile:1
# Image du service Render « démo » (T26) : légère, sans torch, utilisateur non root, écoute sur
# $PORT. Seuls streamlit, pyyaml et leurs dépendances sont installés, aux versions de uv.lock (contraintes).
# La démo parle à l'API via API_URL (render.yaml, aucune valeur par défaut ici) et lit les
# rapports de la génération servie : STACKTAGGER_CONFIG (render.yaml, comme l'API) désigne la
# config qui en donne les chemins ; sans elle, REPORTS_DIR (v1, copié dans l'image). Contexte de build : la racine du dépôt.

ARG UV_VERSION=0.12.19
ARG PYTHON_IMAGE=python:3.11-slim

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# --- Étage 1 : construction du venv -------------------------------------------------------
FROM ${PYTHON_IMAGE} AS builder

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /build
COPY pyproject.toml uv.lock ./
COPY src/ ./src/

RUN uv venv --python /usr/local/bin/python3.11 /opt/venv

RUN --mount=type=cache,target=/root/.cache/uv \
    set -eu; \
    # Fermeture de streamlit seule (groupe ui de pyproject.toml) : versions et hashes du lock,
    # roues seulement (--no-build), aucun script de build n'est exécuté.
    uv export --frozen --only-group ui --no-emit-project --no-annotate --no-header \
        -o /tmp/req.txt >/dev/null; \
    uv pip install --python /opt/venv/bin/python --no-deps --no-build --require-hashes \
        -r /tmp/req.txt; \
    uv pip check --python /opt/venv/bin/python; \
    # Garde-fous : ni torch, ni mlflow, ni scikit-learn ; les modules de la démo s'importent ;
    # la valeur qui masque les traces (STREAMLIT_CLIENT_SHOW_ERROR_DETAILS) est acceptée.
    /opt/venv/bin/python -c "import importlib.util as u, sys; heavy = [m for m in ('torch', 'mlflow', 'sklearn') if u.find_spec(m)]; sys.exit(f'paquets lourds présents : {heavy}' if heavy else 0)"; \
    PYTHONPATH=/build/src /opt/venv/bin/python -c "import stacktagger.app_client, stacktagger.app_reports"; \
    /opt/venv/bin/python -c "from streamlit.config import ShowErrorDetailsConfigOptions as options; assert 'none' in [o.value for o in options]"

# --- Étage 2 : image d'exécution ----------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin user

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=10001:10001 src/ ./src/
COPY --chown=10001:10001 app/ ./app/
COPY --chown=10001:10001 configs/config.yaml configs/config_v2.yaml ./configs/
COPY --chown=10001:10001 reports/metrics/ ./reports/metrics/
COPY --chown=10001:10001 reports/val_metrics.json reports/similarity.json reports/drift_recent.json ./reports/
COPY --chown=10001:10001 reports/v2/metrics/ ./reports/v2/metrics/
COPY --chown=10001:10001 reports/v2/val_metrics.json reports/v2/threshold_curve.json ./reports/v2/

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    REPORTS_DIR=/app/reports \
    PORT=10000 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_CLIENT_SHOW_ERROR_DETAILS=none

USER 10001
EXPOSE 10000

# Utilisé en local et en CI (Render suit healthCheckPath).
HEALTHCHECK --interval=10s --timeout=10s --start-period=180s --retries=3 \
    CMD ["python", "-c", "import os, sys, urllib.request as u; sys.exit(0 if u.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/_stcore/health', timeout=8).status == 200 else 1)"]

# Forme exec ; "exec" remplace le shell pour que SIGTERM atteigne Streamlit. XSRF reste activé
# (pas d'iframe sur Render).
CMD ["sh", "-c", "exec streamlit run app/streamlit_app.py --server.port=${PORT} --server.address=0.0.0.0"]
