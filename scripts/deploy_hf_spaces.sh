#!/usr/bin/env bash
# Déploiement des deux Spaces Hugging Face Docker (T24). À lancer par Enzo uniquement.
#
#   bash scripts/deploy_hf_spaces.sh stage [dossier]   # construit les contextes, sans réseau
#   bash scripts/deploy_hf_spaces.sh dry-run [dossier] # stage + liste de ce qui serait envoyé
#   bash scripts/deploy_hf_spaces.sh push [dossier]    # crée les Spaces s'ils n'existent pas
#                                                      # et envoie (upload_folder) : réseau
#
# Le jeton n'est jamais lu ici : huggingface_hub utilise la connexion de l'utilisateur
# (hf auth login, faite par lui) ou la variable HF_TOKEN de son propre environnement.
set -euo pipefail

API_SPACE="${API_SPACE:-EnzoAUGIE/stacktagger-api}"
UI_SPACE="${UI_SPACE:-EnzoAUGIE/stacktagger}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ACTION="${1:-}"
OUT="${2:-$ROOT/build/hf_spaces}"

usage() {
  echo "usage : bash scripts/deploy_hf_spaces.sh {stage|dry-run|push} [dossier]" >&2
  exit 2
}

copy_common() { # $1 = dossier cible
  mkdir -p "$1/reports"
  cp "$ROOT/pyproject.toml" "$ROOT/uv.lock" "$1/"
  cp -R "$ROOT/src" "$1/src"
  cp -R "$ROOT/reports/metrics" "$1/reports/metrics"
  cp "$ROOT/reports/val_metrics.json" "$ROOT/reports/similarity.json" "$1/reports/"
}

stage() {
  rm -rf "$OUT"
  mkdir -p "$OUT/api" "$OUT/ui"
  # API : config + serving.yaml du Space (port 7860, CORS limité à la démo)
  cp "$ROOT/deploy/hf_space_api/Dockerfile" "$ROOT/deploy/hf_space_api/README.md" "$OUT/api/"
  copy_common "$OUT/api"
  mkdir -p "$OUT/api/configs"
  cp "$ROOT/configs/config.yaml" "$OUT/api/configs/config.yaml"
  cp "$ROOT/deploy/hf_space_api/serving.yaml" "$OUT/api/configs/serving.yaml"
  # Démo
  cp "$ROOT/deploy/hf_space_ui/Dockerfile" "$ROOT/deploy/hf_space_ui/README.md" "$OUT/ui/"
  copy_common "$OUT/ui"
  cp -R "$ROOT/app" "$OUT/ui/app"
  find "$OUT" -name __pycache__ -type d -prune -exec rm -rf {} +
  find "$OUT" -name '*.pyc' -delete
  echo "contextes prêts : $OUT/api et $OUT/ui"
}

upload() { # $1 = push|dry
  local flag=""
  [[ "$1" = "push" ]] && flag="--push"
  (cd "$ROOT" && PYTHONPATH="$ROOT/src" uv run python "$ROOT/scripts/_hf_upload_space.py" $flag \
    "$API_SPACE=$OUT/api" "$UI_SPACE=$OUT/ui")
}

case "$ACTION" in
  stage) stage ;;
  dry-run) stage; upload dry ;;
  push) stage; upload push ;;
  *) usage ;;
esac
