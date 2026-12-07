# PRD — StackTagger : recommandation de tags Stack Overflow (PoC → Prod)

**Cours :** EPF — From PoC to Prod · **Auteur :** Enzo Augié · **Version :** 1.0 (2026-11-25)
**Données :** `data/raw/stackoverflow_posts.csv` (voir `docs/EDA_FINDINGS.md`)

---

## 1. Contexte et problème

Sur un forum technique, une question mal taguée est mal routée : elle n'atteint pas les experts, reste sans réponse ou crée des doublons. Le but est de **suggérer automatiquement les tags pertinents à partir du seul titre**, au moment où l'utilisateur tape sa question.

**Consigne du cours :** réaliser un PoC à partir du fichier fourni, avec **au moins 2 modèles NLP** : un modèle « Data Science » classique et un modèle « Deep Learning » (type BERT). Le livrable est un **repo GitHub**.

**Angle « From PoC to Prod » :** le PoC doit déjà montrer les briques d'industrialisation (pipeline reproductible, tracking, API, conteneurs, tests, CI, monitoring envisagé) et **justifier par les chiffres** quel modèle passerait en production.

## 2. Objectifs et non-objectifs

### Objectifs (MUST)
1. Pipeline de données reproductible : CSV long → table large (1 ligne par question), filtrage top-30, split stratifié multi-label **au niveau question**.
2. **M1, baseline Data Science :** TF-IDF (mots + caractères) + classifieur linéaire One-vs-Rest, seuils optimisés par tag.
3. **M2, Deep Learning :** DistilBERT fine-tuné en multi-label.
4. Évaluation comparative unique (même split, mêmes métriques) avec un rapport généré automatiquement.
5. Tracking des expériences avec MLflow.
6. API FastAPI qui sert les modèles.
7. Démo Streamlit qui compare les modèles côte à côte.
8. Docker + docker-compose, tests pytest, CI GitHub Actions.
9. README complet : architecture, résultats, limites, feuille de route PoC → Prod.

### Objectifs (SHOULD)
10. **M0, baseline naïve** (tags les plus fréquents / règle par mots-clés) pour donner un plancher.
11. **M3, embeddings** : sentence-transformers `all-MiniLM-L6-v2` + LogisticRegression OvR (modèle intermédiaire).
12. **Recherche de questions similaires** (détection de doublons) avec les embeddings MiniLM et la similarité cosinus.
13. Analyse d'erreurs et explicabilité (coefficients TF-IDF par tag ; exemples mal classés).
14. Model card par modèle.

### Objectifs (COULD, stretch)
15. Export **ONNX** + quantization dynamique INT8 de DistilBERT : mesure du gain de latence et de taille (argument « prod »).
16. Topic modeling **BERTopic** dans un notebook d'exploration.
17. Logging des prédictions + détection de dérive simulée (Evidently ou statistiques maison) dans un notebook.

### Non-objectifs
- Pas de scraping de nouvelles données Stack Overflow.
- Pas de déploiement cloud réel (seulement documenté dans la feuille de route).
- Pas de prédiction sur les 651 tags rares (hors top-30).
- Pas d'authentification sur l'API.

## 3. Utilisateurs et user stories

| # | En tant que… | je veux… | afin de… |
|---|---|---|---|
| US1 | utilisateur du forum | voir 3 à 5 tags suggérés pendant que je tape mon titre | taguer vite et correctement |
| US2 | utilisateur du forum | voir les questions déjà posées qui ressemblent à la mienne | éviter un doublon |
| US3 | data scientist | relancer tout le pipeline en une commande et retrouver mes runs dans MLflow | reproduire et comparer |
| US4 | product owner / jury | voir un tableau comparatif chiffré des modèles (qualité, latence, taille, coût) | décider quoi mettre en prod |
| US5 | ingénieur MLOps | lancer l'API et la démo avec `docker compose up` | déployer simplement |
| US6 | développeur | que la CI bloque une régression de qualité ou un test cassé | garder un `main` sain |

## 4. Données

- Source : `data/raw/stackoverflow_posts.csv`, 9 999 lignes, 4 609 questions, 681 tags (détails dans `docs/EDA_FINDINGS.md`).
- **Chargement :** `pd.read_csv(..., keep_default_na=False)`, sinon le tag réel `null` devient NaN.
- **Transformation :** grouper par `post_id`, trier par `tag_position` → colonnes `post_id`, `title`, `tags` (liste ordonnée).
- **Espace de labels :** les **30 tags les plus fréquents** (paramètre `labels.top_k: 30` dans la config). On ne garde que les tags du top-30 ; les questions sans aucun tag du top-30 sont exclues de l'entraînement et de l'évaluation (3 573 questions conservées), mais **restent dans l'index de recherche de similarité**.
- **Split :** 70 / 15 / 15 (train / val / test), **stratification itérative multi-label** (`iterative-stratification`, `MultilabelStratifiedShuffleSplit`), `seed = 42`, fait **au niveau question** pour éviter toute fuite. Les ids de chaque split sont sauvegardés dans `data/processed/splits.json` et **partagés par tous les modèles**.
- **Prétraitement :** minimal et identique pour tous les modèles (strip, normalisation des espaces). **Ne pas** supprimer `#`, `+`, `.`, `-`, sinon on détruit `c#`, `c++`, `.net`, `asp.net-mvc`. Mise en minuscules pour M1 seulement.
- Le jeu de **test n'est utilisé qu'une fois**, pour le rapport final ; tout réglage se fait sur val.

## 5. Modèles

| Id | Nom | Description | Priorité |
|---|---|---|---|
| M0 | `naive` | Prédit les k tags les plus fréquents du train, plus une règle par mots-clés (le nom du tag présent dans le titre) | SHOULD |
| M1 | `tfidf_linear` | `FeatureUnion` TF-IDF mots (1-2, sublinear) + `char_wb` (2-5, min_df=2) → OneVsRest(LogisticRegression, `class_weight="balanced"`). Recherche d'hyperparamètres (C, n-grammes, LR vs LinearSVC calibré) sur val, avec un budget de recherche raisonnable. **Seuil optimisé par tag** sur val (maximise le F1 de chaque tag). | MUST |
| M2 | `distilbert` | `distilbert-base-uncased`, tête de classification multi-label (`problem_type="multi_label_classification"`, BCEWithLogits), max_length 48, lr 5e-5 (à régler), batch 32, 6–10 epochs, early stopping sur le micro-F1 de val, warmup 10 %, weight decay 0,01, seed fixe. `pos_weight` optionnel contre le déséquilibre. Détection automatique du device : `cuda` → `mps` (Apple Silicon) → `cpu`. Seuils par tag optimisés sur val. | MUST |
| M3 | `minilm_linear` | `sentence-transformers/all-MiniLM-L6-v2` (embeddings figés) → OvR LogisticRegression | SHOULD |

**Contrat commun** (`src/stacktagger/models/base.py`) :

```python
class TagModel(Protocol):
    name: str
    def fit(self, X_train, Y_train, X_val, Y_val) -> "TagModel": ...
    def predict_proba(self, texts: list[str]) -> np.ndarray   # shape (n, n_labels)
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> "TagModel": ...
```

Chaque modèle sauvegarde avec lui ses seuils par tag et la liste ordonnée des labels.

## 6. Évaluation

Les métriques sont calculées par `src/stacktagger/evaluate.py`, sur le même split test, pour tous les modèles :

| Catégorie | Métriques |
|---|---|
| Classification (seuils par tag) | micro-F1 (**métrique principale**), macro-F1, samples-F1, Hamming loss, F1 par tag |
| Ranking (top-k, sans seuil) | Precision@1, Precision@3, Recall@3, LRAP (`label_ranking_average_precision_score`) |
| Ops | latence p50 / p95 (ms) pour 1 titre et pour un batch de 32, sur CPU ; taille sur disque (Mo) ; temps d'entraînement (s) ; device utilisé |
| Robustesse | intervalle de confiance à 95 % par bootstrap (1 000 tirages) sur le micro-F1 du test |

**Sorties :**
- `reports/metrics/<model>.json`
- `reports/comparison.md` (tableau généré) + `reports/figures/` (barres micro-F1/macro-F1, F1 par tag, latence vs qualité, heatmap de co-occurrence, courbes d'entraînement de M2)
- Tout est loggé dans MLflow (expérience `stacktagger`).

**Critères de succès** (calibrés sur l'EDA, où la baseline éclair atteint 0,586) :
- M1 : micro-F1 test **≥ 0,58** (seuil verrouillé dans le test de non-régression).
- M2 : rapporté honnêtement. Objectif ≥ M1 + 0,03 ; s'il n'est pas atteint, le README explique pourquoi (taille du jeu, titres courts) et en tire une recommandation de mise en prod argumentée.
- Chaque modèle : P@1 ≥ 0,60.

## 7. Recherche de questions similaires (SHOULD)

- Indexer **les 4 609 titres** (y compris hors top-30) avec MiniLM ; embeddings normalisés L2 et stockés en `.npy`, avec les métadonnées (post_id, titre, tags).
- Requête : cosinus via produit scalaire NumPy, top-k (5 par défaut) avec score. FAISS est optionnel, mais inutile à cette échelle (à documenter comme évolution).
- Évaluation qualitative, plus une petite métrique automatique : pour chaque question test, la part des k voisins qui partagent au moins 1 tag (« tag-overlap@5 »).

## 8. API (FastAPI)

`src/stacktagger/api/` — les modèles sont chargés au démarrage depuis `models/` (registre simple via `configs/serving.yaml`). Schémas Pydantic v2.

| Méthode | Route | Description |
|---|---|---|
| GET | `/health` | `{"status":"ok"}` + modèles chargés |
| GET | `/models` | liste des modèles : nom, version, métriques test clés, taille |
| POST | `/predict` | body `{"title": str, "model": "tfidf_linear"\|"distilbert"\|..., "top_k": 5}` → `{"model", "tags":[{"tag","score","above_threshold"}], "latency_ms"}` |
| POST | `/predict/compare` | même body sans `model` → prédictions de tous les modèles chargés |
| POST | `/similar` | `{"title": str, "k": 5}` → questions proches avec score et tags |

**Règles :**
- Validation : titre de 3 à 300 caractères, sinon 422.
- Modèle inconnu → 404 avec un message clair.
- Logs JSON structurés (requête, modèle, latence, tags renvoyés), utiles pour le monitoring futur.
- Si DistilBERT n'est pas entraîné / présent, l'API démarre quand même avec les modèles disponibles (mode dégradé, signalé dans `/health`).
- Documentation OpenAPI automatique (`/docs`).

## 9. Démo (Streamlit)

`app/streamlit_app.py`, qui appelle l'API (URL configurable par variable d'environnement `API_URL`) :
1. **Onglet « Suggérer des tags » :** champ titre + exemples pré-remplis ; tableau côte à côte des modèles (tags, scores en barres, latence).
2. **Onglet « Questions similaires »**.
3. **Onglet « Comparaison des modèles » :** lit `reports/metrics/*.json` et affiche le tableau et les graphiques.

## 10. Architecture et stack technique

```
CSV brut ─▶ data/make_dataset ─▶ processed/ (parquet + splits.json)
                                     │
             ┌───────────────┬───────┴───────┬────────────────┐
             ▼               ▼               ▼                ▼
        M0 naive      M1 tfidf_linear  M2 distilbert   M3 minilm + index similarité
             └───────────────┴──── evaluate ─┴────────────────┘
                                     │  (MLflow + reports/)
                                     ▼
                       models/ ─▶ API FastAPI ─▶ Streamlit
```

- **Python 3.11**, gestion des dépendances avec **uv** (`pyproject.toml` + `uv.lock`) ; groupes d'extras : `dl` (torch, transformers, sentence-transformers), `app` (streamlit), `dev` (pytest, ruff, mypy optionnel), `extra` (bertopic, onnxruntime, optimum).
- Machine de dev : **MacBook Air M2, 16 Go**. Python **arm64 natif** obligatoire (pas d'Anaconda sous Rosetta), sinon le backend MPS de PyTorch est inutilisable. Le fine-tuning de DistilBERT doit tourner sur MPS en quelques minutes ; un notebook `notebooks/colab_train_distilbert.ipynb` sert de solution de repli GPU.
- Configuration centralisée dans `configs/config.yaml` (chemins, top_k, seed, hyperparamètres), lue via un petit module `config.py`. Aucun chemin en dur.
- CLI : `python -m stacktagger.<module>` + **Makefile** (voir §12).
- Package installable : `src/stacktagger/`.

### Arborescence cible

```
stacktagger/
├── README.md  CLAUDE.md  Makefile  pyproject.toml  uv.lock  .gitignore  .env.example
├── configs/            config.yaml  serving.yaml
├── data/raw/           stackoverflow_posts.csv  (versionné, 712 Ko)
├── data/processed/     (gitignoré, régénérable)
├── docs/               PRD.md  EDA_FINDINGS.md  TICKETS.md  architecture.md  model_cards/
├── notebooks/          01_eda.ipynb  02_error_analysis.ipynb  03_bertopic.ipynb  colab_train_distilbert.ipynb
├── src/stacktagger/
│   ├── config.py
│   ├── data/           load.py  preprocess.py  split.py  make_dataset.py
│   ├── models/         base.py  naive.py  tfidf_linear.py  distilbert.py  minilm_linear.py  registry.py
│   ├── search/         similarity.py
│   ├── train.py  evaluate.py  report.py  metrics.py
│   ├── export/         onnx_export.py        (stretch)
│   └── api/            main.py  schemas.py  dependencies.py  logging.py
├── app/                streamlit_app.py
├── models/             (gitignoré ; artefacts entraînés)
├── reports/            comparison.md  metrics/  figures/   (versionnés : ce sont des livrables)
├── tests/              unit/  integration/  fixtures/
├── docker/             api.Dockerfile  app.Dockerfile
├── docker-compose.yml
└── .github/workflows/  ci.yml
```

## 11. Qualité, tests, CI

- **ruff** (lint + format), type hints partout, docstrings courtes en anglais.
- **Tests unitaires :** chargement (`null` conservé), conversion long → large, filtrage top-k, split (pas de fuite de `post_id` entre splits, toutes les classes présentes dans chaque split), métriques (cas jouets calculés à la main), contrat `TagModel` (shape, save/load aller-retour), optimisation des seuils, similarité.
- **Tests d'intégration :** API via `TestClient` avec des **modèles factices légers** (fixtures), donc sans dépendance à torch dans la CI ; codes 200/404/422 ; mode dégradé.
- **Test de non-régression :** entraîne M1 sur le vrai split (moins de 30 s) et vérifie micro-F1 val ≥ seuil défini dans la config. Marqué `@pytest.mark.slow`, exécuté en CI.
- Couverture visée **≥ 80 %** sur `src/` hors `models/distilbert.py`.
- **CI GitHub Actions** (`.github/workflows/ci.yml`), sur push et PR :
  1. `lint` : `ruff check` + `ruff format --check`
  2. `test` : uv + pytest (sans l'extra `dl`) + rapport de couverture
  3. `docker` : build des images (sans push)
- Workflow : 1 ticket = 1 GitHub Issue = 1 branche `feat/Txx-slug` (ou 1 branche par lot avec `/parallel`). Les agents committent en local ; ils ne poussent jamais (bloqué par `.claude/settings.json` de claude-dev-squad). **Enzo merge** (`git merge --no-ff`) après `STATUT: VERT` + `VERDICT: APPROUVE`, puis pousse ; la CI tourne sur `main`. Le message de merge contient `Closes #n` pour fermer l'issue.

## 12. Commandes (Makefile)

| Cible | Action |
|---|---|
| `make setup` | `uv sync --extra dl --extra app --extra dev` + affiche la disponibilité de MPS (l'extra `extra`, lourd, s'installe à part via `make setup-extra`) |
| `make data` | génère `data/processed/` + `splits.json` |
| `make train-baseline` | entraîne M0, M1 (+ M3) |
| `make train-bert` | entraîne M2 (MPS/CUDA/CPU) |
| `make index` | construit l'index de similarité |
| `make evaluate` | évalue tous les modèles disponibles sur test → `reports/` |
| `make all` | data → train → index → evaluate |
| `make mlflow` | `mlflow ui` sur le port 5000 |
| `make serve` | API sur le port 8000 |
| `make app` | Streamlit sur le port 8501 |
| `make test` / `make lint` | tests / lint |
| `make docker` | `docker compose up --build` |
| `make export-onnx` | stretch |

## 13. Docker

- `docker/api.Dockerfile` : multi-stage, `python:3.11-slim`, **torch CPU uniquement** (index PyTorch CPU) pour limiter la taille de l'image, utilisateur non-root, `HEALTHCHECK` sur `/health`.
- `docker/app.Dockerfile` : Streamlit léger.
- `docker-compose.yml` : `api` (8000, `models/` et `reports/` montés en lecture seule), `app` (8501, `API_URL=http://api:8000`), `mlflow` (5000) optionnel via un profil.

## 14. Documentation

- **README.md (en français)** : pitch, démo (GIF ou capture), quickstart en 5 commandes, architecture (schéma Mermaid), données, modèles, **tableau de résultats** (repris de `reports/comparison.md`), recommandation de mise en prod argumentée, limites, feuille de route, structure du repo, crédits (données Stack Overflow, licence CC BY-SA).
- **Feuille de route PoC → MVP → Prod** dans le README :
  - **MVP :** API conteneurisée + modèle choisi, avec logs.
  - **Prod :** déploiement (Cloud Run / Kubernetes), model registry MLflow, monitoring (latence, distribution des scores, dérive des données), boucle de feedback (tags corrigés par l'utilisateur → réentraînement), A/B test, optimisation ONNX/INT8, extension à plus de tags et au corps des questions.
- `docs/model_cards/<model>.md` : usage prévu, données, métriques, limites, biais (données de 2009 : technologies datées, comme Flex ou l'iPhone de l'époque).
- Le code et les docstrings sont en anglais ; README et docs en français.

## 15. Risques et parades

| Risque | Parade |
|---|---|
| Petit jeu de données → BERT ne bat pas la baseline | Early stopping, seuils par tag, plusieurs seeds (3) et moyenne ± écart-type ; conclusion argumentée dans le README |
| Déséquilibre des classes | `class_weight`, `pos_weight`, macro-F1 rapporté, seuils par tag |
| Fuite de données (format long) | Split au niveau `post_id`, test dédié |
| Tag `null` perdu | `keep_default_na=False` + test |
| Tokenisation des tags spéciaux (`c#`, `.net`) | Pas de suppression de ponctuation ; n-grammes de caractères pour M1 |
| Python x86 sous Rosetta → MPS indisponible | uv + Python arm64 natif ; vérification `torch.backends.mps.is_available()` dans `make setup` |
| CI lente (torch) | La CI n'installe pas l'extra `dl` ; les tests API utilisent des modèles factices |
| Bande passante limitée (forfait mobile) | Téléchargement des modèles HF une seule fois (cache `~/.cache/huggingface`) ; image Docker torch CPU |

## 16. Définition de « terminé »

- [ ] `make all` passe de bout en bout depuis un clone neuf (DistilBERT compris, sur MPS ou CPU).
- [ ] `reports/comparison.md` contient au moins M1 et M2 (et M0/M3 si réalisés), avec toutes les métriques du §6.
- [ ] `docker compose up --build` → API `/docs` et démo Streamlit fonctionnelles.
- [ ] CI verte sur `main`.
- [ ] README complet avec résultats réels (aucun chiffre inventé ou placeholder).
- [ ] Tous les tickets MUST fermés ; SHOULD faits ou listés comme limites.
