# syntax=docker/dockerfile:1
# Image du Space Hugging Face « API » (T24) : même étage builder que docker/api.Dockerfile
# (torch CPU), runtime uid 1000, port 7860. Contexte de build produit par
# scripts/deploy_hf_spaces.sh stage : jamais de models/ ni de data/. Les modèles sont
# téléchargés au démarrage depuis le Hub (stacktagger.api.space) ; sans eux : mode dégradé.
#
# Torch CPU sans toucher à uv.lock ni à pyproject.toml (méthode A, voir docs/deployment.md) :
# on exporte le lock, on retire torch et ses paquets CUDA, on installe torch (même version que
# le lock) depuis l'index CPU de PyTorch, puis le reste depuis PyPI, sans résolution (--no-deps).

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

RUN uv venv --python /usr/local/bin/python3.11 /opt/venv

RUN --mount=type=cache,target=/root/.cache/uv \
    set -eu; \
    # 1. Paquets exacts du lock (base + extra dl), avec leurs hashes, sans modifier le lock.
    uv export --frozen --no-dev --extra dl --no-emit-project --no-annotate \
        --no-header -o /tmp/req.txt >/dev/null; \
    # 2. Version de torch dérivée du lock (échec explicite si absente).
    TORCH_REQ="$(grep -E '^torch==' /tmp/req.txt | cut -d' ' -f1)"; \
    if [ -z "$TORCH_REQ" ]; then echo "torch introuvable dans uv.lock" >&2; exit 1; fi; \
    # 3. Retrait de torch et de ses dépendances CUDA (triton, nvidia-*, cuda-*) : une entrée
    #    occupe plusieurs lignes (ligne du paquet, puis ses --hash en retrait).
    awk '/^[^[:space:]]/ {skip = ($0 ~ /^(torch|triton)==/ || $0 ~ /^(nvidia-|cuda-)/)} !skip' \
        /tmp/req.txt > /tmp/req-cpu.txt; \
    # 4. Torch CPU depuis l'index PyTorch ; "==X.Y.Z" accepte "X.Y.Z+cpu" (PEP 440). Roues
    #    seulement (--no-build). EXCEPTION : pas de --require-hashes, car le lock ne contient que
    #    les hashes des roues CUDA de PyPI, pas ceux des roues +cpu de l'index PyTorch.
    uv pip install --python /opt/venv/bin/python --no-deps --no-build \
        --index-url https://download.pytorch.org/whl/cpu "$TORCH_REQ"; \
    # 5. Le reste depuis PyPI, aux versions et aux hashes du lock, roues seulement.
    uv pip install --python /opt/venv/bin/python --no-deps --no-build --require-hashes \
        -r /tmp/req-cpu.txt; \
    # 6. Garde-fous : dépendances cohérentes, torch sans CUDA, aucun paquet CUDA installé.
    uv pip check --python /opt/venv/bin/python; \
    /opt/venv/bin/python -c "import torch, sys; sys.exit(0 if torch.version.cuda is None else 'torch CUDA installé')"; \
    if uv pip list --python /opt/venv/bin/python --format freeze \
        | grep -iE '^(nvidia-|cuda-|triton==)'; then \
        echo "paquet CUDA présent dans l'image" >&2; exit 1; \
    fi

# --- Étage 2 : image d'exécution ----------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

# Hugging Face exécute les Spaces Docker sous l'uid 1000.
RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin user \
    && mkdir -p /app/models \
    && chown -R 1000:1000 /app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=1000:1000 src/ ./src/
COPY --chown=1000:1000 configs/ ./configs/
COPY --chown=1000:1000 reports/ ./reports/

# Pas de HF_HUB_OFFLINE : les modèles sont téléchargés au démarrage. STACKTAGGER_MODELS_REPO=""
# saute le téléchargement (modèles montés dans /app/models). Le dépôt est public : aucun jeton.
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app/src \
    STACKTAGGER_CONFIG=/app/configs/config.yaml \
    STACKTAGGER_MODELS_REPO=EnzoAUGIE/stacktagger-models \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/tmp/hf \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONWARNINGS=ignore::UserWarning:multiprocessing.resource_tracker

USER 1000
EXPOSE 7860

HEALTHCHECK --interval=10s --timeout=5s --start-period=180s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request as u; sys.exit(0 if u.urlopen('http://127.0.0.1:7860/health', timeout=4).status == 200 else 1)"]

CMD ["python", "-m", "stacktagger.api.space"]
