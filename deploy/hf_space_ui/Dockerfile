# syntax=docker/dockerfile:1
# Image du Space Hugging Face « démo » (T24) : légère, sans torch, uid 1000, port 7860.
# Seuls streamlit et ses dépendances sont installés, aux versions de uv.lock (contraintes).
# La démo parle à l'API via API_URL (Space API) et lit REPORTS_DIR (copié dans l'image).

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
    # Garde-fous : ni torch, ni mlflow, ni scikit-learn ; les modules de la démo s'importent.
    /opt/venv/bin/python -c "import importlib.util as u, sys; heavy = [m for m in ('torch', 'mlflow', 'sklearn') if u.find_spec(m)]; sys.exit(f'paquets lourds présents : {heavy}' if heavy else 0)"; \
    PYTHONPATH=/build/src /opt/venv/bin/python -c "import stacktagger.app_client, stacktagger.app_reports"

# --- Étage 2 : image d'exécution ----------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

# Hugging Face exécute les Spaces Docker sous l'uid 1000.
RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin user

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=1000:1000 src/ ./src/
COPY --chown=1000:1000 app/ ./app/
COPY --chown=1000:1000 reports/ ./reports/

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    REPORTS_DIR=/app/reports \
    API_URL=https://enzoaugie-stacktagger-api.hf.space \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

USER 1000
EXPOSE 7860

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request as u; sys.exit(0 if u.urlopen('http://127.0.0.1:7860/_stcore/health', timeout=4).status == 200 else 1)"]

# XSRF désactivé : le Space est affiché dans un iframe de huggingface.co (upload de fichier).
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.enableXsrfProtection=false"]
