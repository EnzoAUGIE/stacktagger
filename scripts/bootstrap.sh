#!/usr/bin/env bash
# Bootstrap du repo StackTagger + installation de claude-dev-squad.
# Usage : ./scripts/bootstrap.sh [dossier_cible] [--private] [--no-github]
#   dossier_cible : par défaut ~/code/stacktagger
#   SQUAD_DIR     : chemin du kit claude-dev-squad (défaut ~/tools/claude-dev-squad)
set -euo pipefail

KIT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="$HOME/code/stacktagger"
VISIBILITY="--public"
GITHUB=1
for arg in "$@"; do
  case "$arg" in
    --private)   VISIBILITY="--private" ;;
    --no-github) GITHUB=0 ;;
    -*)          echo "Option inconnue : $arg" >&2; exit 1 ;;
    *)           TARGET="$arg" ;;
  esac
done
SQUAD="${SQUAD_DIR:-$HOME/tools/claude-dev-squad}"

ok()   { printf '\033[32m✔\033[0m %s\n' "$*"; }
warn() { printf '\033[33m⚠\033[0m %s\n' "$*"; }
die()  { printf '\033[31m✘\033[0m %s\n' "$*" >&2; exit 1; }

# 1. Prérequis ------------------------------------------------------------------
for bin in git uv jq; do
  command -v "$bin" >/dev/null || die "$bin manquant → brew install $bin"
done
if [[ "$GITHUB" = 1 ]]; then
  command -v gh >/dev/null || die "gh manquant → brew install gh && gh auth login"
  gh auth status >/dev/null 2>&1 || die "gh non connecté → gh auth login"
fi
[[ -x "$SQUAD/install.sh" ]] || die "claude-dev-squad introuvable dans $SQUAD → git clone https://github.com/EnzoAUGIE/claude-dev-squad.git $SQUAD"
[[ "$(uname -m)" = "arm64" ]] || warn "Terminal non arm64 ($(uname -m)) : ouvre un terminal natif (pas sous Rosetta) pour que PyTorch utilise MPS."
[[ -e "$TARGET" ]] && die "$TARGET existe déjà : choisis un autre dossier ou supprime-le."

# 2. Copie du kit ----------------------------------------------------------------
mkdir -p "$TARGET"
cp "$KIT_DIR/CLAUDE.md" "$KIT_DIR/PROMPT_LANCEMENT.md" "$KIT_DIR/.gitignore" "$TARGET/"
cp -R "$KIT_DIR/docs" "$KIT_DIR/data" "$KIT_DIR/scripts" "$TARGET/"
cat > "$TARGET/README.md" <<'EOF'
# StackTagger

Recommandation multi-label de tags Stack Overflow à partir du titre d'une question.
PoC du cours EPF « From PoC to Prod ». **En construction** : voir `docs/PRD.md`.
EOF
ok "Kit copié dans $TARGET"

cd "$TARGET"
git init -q -b main
git add -A
git commit -qm "chore: kit de démarrage StackTagger (PRD, tickets, EDA, données)"
ok "Dépôt git initialisé"

# 3. claude-dev-squad -------------------------------------------------------------
"$SQUAD/install.sh" "$TARGET"
# Notre CLAUDE.md contient déjà toutes les sections attendues par les agents.
rm -f "$TARGET/CLAUDE.dev-squad.md"

# Autoriser les commandes du projet (le deny sur git push / rm -rf / .env reste en place).
SETTINGS="$TARGET/.claude/settings.json"
if [[ -f "$SETTINGS" ]]; then
  tmp="$(mktemp)"
  jq '.permissions.allow += [
        "Bash(uv run:*)", "Bash(uv sync:*)", "Bash(uv add:*)", "Bash(uv lock:*)",
        "Bash(make:*)", "Bash(gh issue:*)", "Bash(gh run:*)",
        "Bash(docker compose:*)", "Bash(docker build:*)", "Bash(docker images:*)"
      ] | .permissions.allow |= unique' "$SETTINGS" > "$tmp" && mv "$tmp" "$SETTINGS"
  ok "Permissions projet ajoutées à .claude/settings.json"
fi

git add -A
git commit -qm "chore: installation de claude-dev-squad"
ok "claude-dev-squad installé"

# 4. GitHub -----------------------------------------------------------------------
if [[ "$GITHUB" = 1 ]]; then
  gh repo create "$(basename "$TARGET")" $VISIBILITY --source . --remote origin --push \
    --description "PoC → Prod : recommandation de tags Stack Overflow (TF-IDF vs DistilBERT, FastAPI, MLflow, Docker)"
  ok "Repo GitHub créé et poussé"
fi

cat <<EOF

Étapes suivantes :
  cd $TARGET
  python3 scripts/create_issues.py --dry-run   # aperçu
  python3 scripts/create_issues.py             # crée labels, milestones et 21 issues
  npx skills@latest add mattpocock/skills      # Claude Code · Project · Copy
  .claude/scripts/link-pocock-skills.sh
  claude                                       # accepte la confiance du dossier
  > /setup-matt-pocock-skills                  # issue tracker : GitHub
  > (puis la phase 1 de PROMPT_LANCEMENT.md)
EOF
