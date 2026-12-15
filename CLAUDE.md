# CLAUDE.md — Contexte partagé par tous les agents (StackTagger)

## Projet
- Nom : StackTagger
- Description : PoC du cours EPF « From PoC to Prod ». Recommandation multi-label de tags Stack Overflow à partir du titre d'une question, avec comparaison d'un modèle Data Science (TF-IDF + linéaire) et d'un modèle Deep Learning (DistilBERT), industrialisée (MLflow, FastAPI, Streamlit, Docker, CI).
- Stack : Python 3.11 (uv), pandas, scikit-learn, iterative-stratification, PyTorch + transformers + sentence-transformers, MLflow, FastAPI + Pydantic v2, Streamlit, pytest, ruff, Docker, GitHub Actions
- Abonnement : Pro
- **Sources de vérité :** `docs/PRD.md` (quoi), `docs/TICKETS.md` (découpage T00–T20 + dépendances), `docs/EDA_FINDINGS.md` (chiffres réels des données). Les lire avant de planifier.

## Commandes
| Action | Commande |
|--------|----------|
| Installer | `make setup` (= `uv sync --extra dl --extra app --extra serve --extra dev`) |
| Données | `make data` |
| Entraîner | `make train-baseline` · `make train-bert` |
| Évaluer | `make evaluate` (→ `reports/`) |
| Lancer | `make serve` (API :8000) · `make app` (Streamlit :8501) · `make mlflow` (:5000) |
| Tests | `uv run pytest -q` (rapide) · `uv run pytest -q -m slow` (non-régression M1) |
| Couverture | `uv run pytest --cov=stacktagger --cov-report=term-missing` |
| Lint | `uv run ruff check .` |
| Format | `uv run ruff format .` |
| Docker | `docker compose up --build` |

> Tant que T00 n'est pas fait, ces commandes n'existent pas encore : T00 doit les créer exactement sous ces noms.

## Structure
```
src/stacktagger/
  config.py        lecture de configs/config.yaml
  data/            load, preprocess (long → large), split (stratifié multi-label), make_dataset
  models/          base (Protocol TagModel), naive, tfidf_linear, distilbert, minilm_linear, registry
  search/          similarity (index MiniLM des titres)
  metrics.py  train.py  evaluate.py  report.py
  api/             main, schemas, dependencies, logging (FastAPI)
  export/          onnx_export (stretch)
app/               streamlit_app.py
configs/           config.yaml, serving.yaml
data/raw/          stackoverflow_posts.csv (versionné)   data/processed/ (gitignoré)
models/            artefacts entraînés (gitignoré)
reports/           comparison.md, metrics/*.json, figures/ (VERSIONNÉS : ce sont des livrables)
notebooks/         01_eda, 02_error_analysis, 03_bertopic, colab_train_distilbert
tests/             unit/, integration/, fixtures/ (mini CSV, modèles factices)
docker/  docker-compose.yml  .github/workflows/ci.yml  Makefile  pyproject.toml
```

## Règles métier non négociables
1. **Ne jamais inventer de chiffres.** Tout résultat cité (README, rapport, model card) vient d'un `reports/metrics/*.json` généré par le code.
2. **Le test set ne sert qu'à l'évaluation finale.** Hyperparamètres, seuils et early stopping se règlent sur val.
3. **Un seul split** (`data/processed/splits.json`), fait au niveau `post_id`, partagé par tous les modèles.
4. Charger le CSV avec `pd.read_csv(path, keep_default_na=False)` : le tag `null` existe.
5. Ne pas supprimer `# + . -` dans le prétraitement (`c#`, `c++`, `.net`, `asp.net-mvc`).
6. Aucun chemin ni hyperparamètre en dur : tout passe par `configs/config.yaml`. Seed globale (random, numpy, torch) issue de la config.
7. Tout modèle implémente `TagModel` (`models/base.py`) et s'enregistre dans `models/registry.py`.

## Environnement
- Machine : MacBook Air **M2, 16 Go**. **Python 3.11 arm64 natif via uv** : ne pas utiliser l'Anaconda x86 (Rosetta) installé sur la machine, ni `pip install` global. Toujours passer par `uv run …` / `uv add …`.
- Deep Learning : device auto `cuda` → `mps` → `cpu`. Repli GPU : `notebooks/colab_train_distilbert.ipynb`.
- Connexion parfois limitée (forfait mobile) : réutiliser le cache Hugging Face ; torch **CPU** dans les images Docker.
- La CI n'installe pas l'extra `dl` ; les tests de l'API utilisent des **modèles factices** (`tests/fixtures/`).

## Conventions
- Langue du code et des docstrings : anglais. Langue des commits, du README et des docs : français.
- Commits : Conventional Commits (`feat:`, `fix:`, `test:`, `refactor:`, `docs:`, `ci:`, `chore:`), référençant le ticket : `feat(T05): ...`.
- Type hints partout ; `logging` (JSON dans l'API), jamais de `print` dans `src/`.
- Chaque module exécutable expose `main()` (`python -m stacktagger.<module>`) ; le Makefile est l'interface officielle.
- Branches : `feat/Txx-slug` (ou `feat/<lot>` avec `/parallel`). Un lot parallèle ne touche que ses propres fichiers.
- Tout bug corrigé ajoute le test qui l'aurait détecté.

## Fichiers de coordination de l'équipe d'agents
| Fichier | Écrit par | Lu par |
|---------|-----------|--------|
| `TEAM.md` | chef-de-projet | orchestrateur (`/squad`), Enzo |
| `PLAN.md` | architecte | développeur, testeur, relecteur |
| `TEST_REPORT.md` | testeur (`STATUT: VERT/ROUGE`) | développeur, relecteur |
| `REVIEW.md` | relecteur (`VERDICT: APPROUVE/CHANGEMENTS`) | développeur, Enzo |

Ces fichiers sont ignorés par git.

## À ne jamais faire
- Pousser (`git push`) ou merger sur `main` : c'est Enzo qui merge et pousse.
- Lire ou afficher `.env` ou des secrets.
- Supprimer ou affaiblir un test (ou baisser un seuil de non-régression) pour qu'il passe.
- Committer `data/processed/`, `models/`, `mlruns/`, `.env` ou des caches.
- Toucher à `data/raw/stackoverflow_posts.csv`.

## Agent skills

### Issue tracker

Les tickets vivent dans les GitHub Issues de `EnzoAUGIE/stacktagger` (CLI `gh`). Voir `docs/agents/issue-tracker.md`.
Les issues T00–T20 ont été créées depuis docs/TICKETS.md ; les GitHub Issues font foi pour le statut, docs/TICKETS.md reste la spec de référence.

### Triage labels

Vocabulaire par défaut : `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. Voir `docs/agents/triage-labels.md`.

### Domain docs

Single-context : un `CONTEXT.md` et `docs/adr/` à la racine. Voir `docs/agents/domain.md`.
