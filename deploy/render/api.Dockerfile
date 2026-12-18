# syntax=docker/dockerfile:1
# Image du service Render « API » (T26) : extra serve (ONNX Runtime), sans torch, transformers ni
# sentence-transformers. Utilisateur non root, écoute sur $PORT. Aucun modèle ni donnée dans
# l'image : les modèles sont téléchargés au démarrage depuis le Hub (stacktagger.api.space) à la
# révision épinglée par STACKTAGGER_MODELS_REVISION (render.yaml), et un déploiement incomplet
# échoue (STACKTAGGER_REQUIRE_HEALTHY=1). Contexte de build : la racine du dépôt.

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
    # 1. Paquets exacts du lock (base + extra serve) avec leurs hashes, sans modifier le lock ni
    #    résoudre ; roues seulement (--no-build), aucun script de build n'est exécuté.
    uv export --frozen --no-dev --extra serve --no-emit-project --no-annotate \
        --no-header -o /tmp/req.txt >/dev/null; \
    uv pip install --python /opt/venv/bin/python --no-deps --no-build --require-hashes \
        -r /tmp/req.txt; \
    uv pip check --python /opt/venv/bin/python; \
    # 2. Garde-fous : aucun paquet torch, et les modules servis s'importent.
    /opt/venv/bin/python -c "import importlib.util as u, sys; heavy = [m for m in ('torch', 'transformers', 'sentence_transformers') if u.find_spec(m)]; sys.exit(f'paquets lourds présents : {heavy}' if heavy else 0)"; \
    PYTHONPATH=/build/src /opt/venv/bin/python -c "import stacktagger.api.space, stacktagger.models.encoder_onnx, onnxruntime, tokenizers"

# --- Étage 2 : image d'exécution ----------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin user \
    && mkdir -p /app/models \
    && chown -R 10001:10001 /app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=10001:10001 src/ ./src/
COPY --chown=10001:10001 configs/ ./configs/
COPY --chown=10001:10001 deploy/render/serving.yaml ./configs/serving.yaml
# Métriques lues par GET /models.
COPY --chown=10001:10001 reports/metrics/ ./reports/metrics/
COPY --chown=10001:10001 reports/v2/metrics/ ./reports/v2/metrics/

# Pas de HF_HUB_OFFLINE (téléchargement au démarrage) ni de révision par défaut (render.yaml).
# STACKTAGGER_MODELS_REPO="" saute le téléchargement (modèles montés dans /app/models).
# Un thread par bibliothèque de calcul : le plan Free de Render n'a que 0,1 CPU.
# MALLOC_MMAP_THRESHOLD_ fixe : glibc rend au système les gros tampons d'une inférence.
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app/src \
    STACKTAGGER_CONFIG=/app/configs/config.yaml \
    STACKTAGGER_ENCODER_BACKEND=onnx \
    STACKTAGGER_MODELS_REPO=EnzoAUGIE/stacktagger-models \
    STACKTAGGER_REQUIRE_HEALTHY=1 \
    PORT=10000 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TOKENIZERS_PARALLELISM=false \
    RAYON_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=131072 \
    HF_HOME=/tmp/hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONWARNINGS=ignore::UserWarning:multiprocessing.resource_tracker

USER 10001
EXPOSE 10000

# Utilisé en local et en CI (Render suit healthCheckPath). Démarrage lent à 0,1 CPU.
HEALTHCHECK --interval=10s --timeout=10s --start-period=600s --retries=3 \
    CMD ["python", "-c", "import os, sys, urllib.request as u; sys.exit(0 if u.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/health', timeout=8).status == 200 else 1)"]

CMD ["python", "-m", "stacktagger.api.space"]
