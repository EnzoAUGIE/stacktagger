# syntax=docker/dockerfile:1
# Image de la démo Streamlit (T12) : légère, sans torch, utilisateur non root.
# Seuls streamlit et ses dépendances sont installés, aux versions de uv.lock (contraintes).
# La démo parle à l'API via API_URL et ne lit que REPORTS_DIR (reports/ monté en lecture seule).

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
    uv export --frozen --no-dev --extra app --no-emit-project --no-hashes --no-annotate \
        --no-header -o /tmp/constraints.txt >/dev/null; \
    uv pip install --python /opt/venv/bin/python --constraint /tmp/constraints.txt streamlit; \
    uv pip check --python /opt/venv/bin/python; \
    # Garde-fous : ni torch, ni mlflow, ni scikit-learn ; les modules de la démo s'importent.
    /opt/venv/bin/python -c "import importlib.util as u, sys; heavy = [m for m in ('torch', 'mlflow', 'sklearn') if u.find_spec(m)]; sys.exit(f'paquets lourds présents : {heavy}' if heavy else 0)"; \
    PYTHONPATH=/build/src /opt/venv/bin/python -c "import stacktagger.app_client, stacktagger.app_reports"

# --- Étage 2 : image d'exécution ----------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin stacktagger

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY src/ ./src/
COPY app/ ./app/

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    REPORTS_DIR=/app/reports \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

USER stacktagger
EXPOSE 8501

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request as u; sys.exit(0 if u.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status == 200 else 1)"]

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
