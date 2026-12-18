# Découpage en tickets — StackTagger

> À transformer en GitHub Issues : 1 issue par ticket, labels `priority:must|should|could`, `lot:*`, `role:*`.
> Les issues sont créées par `scripts/create_issues.py` (à lancer par Enzo, avec `gh`).
> Les dépendances indiquent ce qui peut tourner **en parallèle** (avec Claude Pro, 2 développeurs en parallèle au maximum, d'où les phases de `PROMPT_LANCEMENT.md`).
> Chaque ticket ou lot = 1 branche, développée → testée (`STATUT: VERT`) → relue (`VERDICT: APPROUVE`) ; Enzo merge et pousse.

## Graphe de dépendances

```
T00 ─▶ T01 ─▶ T02 ─┬─▶ T03 ─┬─▶ T04 (M0)
                   │        ├─▶ T05 (M1) ──────────┐
                   │        ├─▶ T06 (M3) ─┐        │
                   │        └─▶ T07 (M2) ─┤        │
                   ├─▶ T09 (index sim.)   │        │
                   └─▶ T14 (EDA nb)       ▼        ▼
          T10 (API, sur modèles factices) ─▶ T11 (Streamlit) ─▶ T12 (Docker)
          T13 (CI) dès T00 ; complétée au fil de l'eau
          T15 (rapport) après T05+T07 ─▶ T16 (erreurs) ─▶ T17 (README, cards)
          Stretch : T18 (ONNX, après T07) · T19 (BERTopic) · T20 (dérive)
```

**Lots parallélisables après T02 :**
- **Lot B** : modèles classiques (T03 → T04, T05, T06)
- **Lot C** : Deep Learning (T07, T08)
- **Lot D** : serving (T09, T10, T11, T12)
- **Lot E** : qualité (T13), en continu
- **Lot F** : docs/analyses (T14, T15, T16, T17)

---

### T00 — Scaffolding du repo · MUST · rôle : architecte
- `pyproject.toml` (uv, Python 3.11, extras `dl`, `app`, `dev`, `extra`), arborescence du PRD §10, `configs/config.yaml`, `src/stacktagger/config.py`, Makefile (toutes les cibles, en stubs si besoin), `.gitignore`, `.env.example`, ruff configuré, `docs/architecture.md` (choix + contrat `TagModel`).
- **Critères :** `make setup && make lint && make test` passent (avec 1 test trivial) ; `python -c "import stacktagger"` fonctionne.

### T01 — Chargement + prétraitement · MUST · lot A
- `data/load.py` (`keep_default_na=False`), `data/preprocess.py` (long → large, tags triés par `tag_position`, nettoyage minimal sans casser `c#`/`.net`), filtrage top-k.
- **Critères :** 4 609 questions ; tag `null` présent ; 3 573 questions après top-30 ; tests unitaires.

### T02 — Split stratifié + dataset · MUST · lot A
- `data/split.py` (MultilabelStratifiedShuffleSplit 70/15/15, seed config), `data/make_dataset.py` → `data/processed/{dataset.parquet, splits.json, labels.json}` ; cible `make data`.
- **Critères :** aucun `post_id` partagé entre splits (test) ; chaque tag présent dans les 3 splits ; distribution des labels loggée.

### T03 — Métriques, évaluation, contrat modèle · MUST · lot B
- `models/base.py` (Protocol `TagModel`), `metrics.py` (micro/macro/samples-F1, Hamming, P@1, P@3, R@3, LRAP, bootstrap IC95), optimisation des seuils par tag, mesure de latence p50/p95 et de taille, `evaluate.py` + `registry.py`, intégration MLflow.
- **Anti-conflits pour la phase parallèle :** `registry.py` déclare **d'avance** les 4 modèles (`naive`, `tfidf_linear`, `minilm_linear`, `distilbert`) avec des imports paresseux, et `configs/config.yaml` contient déjà toutes leurs sections d'hyperparamètres. Les lots B et C n'ont ainsi qu'à créer leurs propres fichiers.
- **Critères :** tests sur des cas jouets calculés à la main ; `reports/metrics/<model>.json` au schéma documenté.

### T04 — M0 baseline naïve · SHOULD · lot B
- Tags les plus fréquents + règle « nom du tag présent dans le titre ».
- **Critères :** passe par `evaluate` ; sert de plancher dans le rapport.

### T05 — M1 TF-IDF + linéaire · MUST · lot B
- `models/tfidf_linear.py` : FeatureUnion mots+caractères, OvR LR (et LinearSVC calibré à comparer), recherche d'hyperparamètres sur val (budget limité), seuils par tag, explicabilité (top features par tag exportées en JSON).
- **Critères :** micro-F1 val ≥ 0,58 ; sauvegarde/chargement aller-retour ; run MLflow ; `make train-baseline`.

### T06 — M3 MiniLM + LR · SHOULD · lot B
- Embeddings `all-MiniLM-L6-v2` mis en cache dans `data/processed/embeddings.npy`, OvR LR, seuils par tag.
- **Critères :** évalué par le même pipeline ; embeddings réutilisés par T09.

### T07 — M2 DistilBERT fine-tuné · MUST · lot C
- `models/distilbert.py` : HF `AutoModelForSequenceClassification` (multi-label), boucle Trainer ou PyTorch pure, device auto cuda/mps/cpu, early stopping, seeds, courbes de loss/F1 loggées dans MLflow, seuils par tag, 3 seeds → moyenne ± écart-type ; `make train-bert`.
- **Critères :** s'entraîne sur M2/MPS en moins de 15 min ; `predict_proba` conforme au contrat ; modèle sauvegardé dans `models/distilbert/`.

### T08 — Notebook Colab de secours · SHOULD · lot C
- `notebooks/colab_train_distilbert.ipynb` : clone du repo, `make data`, entraînement sur GPU, téléchargement de l'artefact.
- **Critères :** exécutable de bout en bout sur Colab (cellules documentées).

### T09 — Index de similarité · SHOULD · lot D
- `search/similarity.py` : index des 4 609 titres (MiniLM, L2-normalisé), `query(title, k)`, métrique tag-overlap@5 ; `make index`.
- **Critères :** requête en moins de 50 ms ; tests avec un mini-index fixture.

### T10 — API FastAPI · MUST · lot D
- Routes du PRD §8, schémas Pydantic, chargement des modèles au démarrage via `configs/serving.yaml`, mode dégradé, logs JSON, `make serve`.
- **Critères :** tests `TestClient` avec modèles factices (200/404/422, compare, similar, health dégradé) ; `/docs` OK.
- *Peut démarrer dès T03 (contrat) avec des modèles factices.*

### T11 — Démo Streamlit · MUST · lot D
- 3 onglets (PRD §9), exemples pré-remplis, gestion d'erreur si l'API est down ; `make app`.
- **Critères :** fonctionne contre l'API locale ; capture/GIF pour le README.

### T12 — Docker · MUST · lot D
- `docker/api.Dockerfile` (multi-stage, torch CPU, non-root, HEALTHCHECK), `docker/app.Dockerfile`, `docker-compose.yml` (profil `mlflow`) ; `make docker`.
- **Critères :** `docker compose up --build` → API saine + démo joignable ; taille de l'image API documentée.

### T13 — Tests & CI · MUST · lot E (rôle testeur)
- Squelette pytest dès T00 ; fixtures (mini CSV, modèles factices) ; test de non-régression `@slow` de M1 ; `.github/workflows/ci.yml` (lint, test + couverture, build docker) ; badge CI dans le README.
- **Critères :** CI verte ; couverture ≥ 80 % (hors distilbert.py).

### T14 — Notebook EDA · MUST · lot F
- `notebooks/01_eda.ipynb` : reproduit `docs/EDA_FINDINGS.md` + figures (distribution des tags, longueurs, heatmap de co-occurrence, couverture top-K).
- **Critères :** exécuté, figures sauvegardées dans `reports/figures/`.

### T15 — Rapport comparatif · MUST · lot F
- `report.py` → `reports/comparison.md` + figures (barres F1, F1 par tag, scatter latence vs micro-F1, courbes d'entraînement) ; `make evaluate` le régénère.
- **Critères :** chiffres issus des JSON de métriques, aucun chiffre en dur.

### T16 — Analyse d'erreurs & explicabilité · SHOULD · lot F
- `notebooks/02_error_analysis.ipynb` : confusions entre tags corrélés (c#/.net, javascript/jquery…), exemples où M1 et M2 divergent, top features TF-IDF.
- **Critères :** au moins 3 enseignements concrets, repris dans le README.

### T17 — README, model cards, feuille de route · MUST · lot F (rôle relecteur en revue finale)
- README complet (PRD §14), `docs/model_cards/*.md`, recommandation de mise en prod argumentée par les chiffres.
- **Critères :** quickstart testé depuis un clone neuf ; aucun placeholder.

### T18 — Export ONNX + INT8 · COULD
- `export/onnx_export.py`, benchmark latence/taille FP32 vs INT8, vérification d'écart de F1 < 1 point ; option `distilbert_onnx` dans l'API.

### T19 — BERTopic · COULD
- `notebooks/03_bertopic.ipynb` : thèmes découverts sans supervision, comparés aux tags.

### T20 — Logging & dérive simulée · COULD
- Les prédictions de l'API sont journalisées (JSONL) ; notebook de dérive (distribution des scores/longueurs : référence vs flux simulé).

## Phase 6 — exigences du cours (branche `feat/prof-requirements`)

> Issues GitHub : T21 = #26, T22 = #27, T23 = #28, T24 = #29, T25 = #30. Ordre : T21, T22 → T23, T24, T25.

### T21 — Checkpoints DistilBERT (best/last) et reprise d'entraînement · MUST
- Checkpoints dans `models/distilbert/checkpoints/seed-<n>/` (clé `paths.distilbert_checkpoints`, gitignorés, exclus de la taille du modèle livré) ; `CheckpointStore` atomique ; `--resume` et `make train-bert-resume`.
- **Critères :** reprise identique à un entraînement sans interruption (CPU, backbone minuscule) ; crash pendant l'écriture sans perte du checkpoint précédent ; configuration incompatible refusée explicitement.

### T22 — API : prédiction par lot (JSON) et par fichier (CSV/TXT) · MUST
- `POST /predict/batch` et `POST /predict/file` ; limites 2 Mo / 1000 titres dans `serving.yaml` ; codes 413, 415, 422 ; logs sans titre.
- **Critères :** tests `TestClient` (200, 404, 413, 415, 422, 503) ; un seul `predict_proba` par lot.

### T23 — Démo Streamlit : onglet « Prédiction par fichier » · MUST
- `ApiClient.predict_file`, `results_to_csv`, `example_csv` ; 4e onglet. Dépend de T22.
- **Critères :** tests client, contrat et `AppTest`.

### T24 — Déploiement sur deux Hugging Face Spaces Docker · MUST
- Spaces API et démo, téléchargement des modèles depuis le Hub, CORS, job CI sans push. Dépend de T22.
- **Critères :** voir l'issue #29.

### T25 — CI : actions épinglées par SHA, dependabot et corrections SonarCloud · MUST
- SHA complets, `permissions: contents: read`, dependabot, S5145, S8705, S930.
- **Critères :** voir l'issue #30.

### T26 — Déploiement gratuit sur Render avec encodeur MiniLM en ONNX Runtime · MUST
- `deploy/render/`, `render.yaml`, encodeur ONNX et parité sur Val, mesures sous 512 Mo et 0,1 CPU, job CI `render`, ADR 0006. Dépend de T24 et T25.
- **Critères :** voir l'issue #31.


## Phase 7 — jeu récent, modèles v2, automatisation des tests (branche `feat/dataset-recent`)

> Issues GitHub : T27 = #36, T28 = #37, T29 = #38. Ordre : T27, arrêt et validation d'Enzo, puis T28 et T29.

### T27 — Jeu récent : chargement et mesure de la dérive des modèles v1 · MUST
- Chargeur `data/recent.py` (`r-<n>`, source `recent`), addendum EDA, évaluation des 4 modèles v1 sur le jeu récent (Top-30, sans réentraînement), `reports/drift_recent.{json,md}`, proposition de X.
- **Critères :** voir l'issue #36. Jeu ouvert une seule fois.

### T28 — Modèles v2 (historique + récent), rapport v1/v2 et packaging préparé · MUST
- Split stratifié itératif 70/15/15, modèles dans `models/v2/`, MLflow `stacktagger-v2`, `reports/v2/`, brouillon ADR 0007, ONNX/Hub/zips/Render préparés sans exécution.
- **Critères :** voir l'issue #37. Démarre après le feu vert d'Enzo.

### T29 — Automatisation des tests · MUST
- Couverture 95 % en CI, workflow `smoke-prod`, validation des 2 CSV bruts, garde-fou de dérive, section README « Tests automatisés ».
- **Critères :** voir l'issue #38. Démarre après le feu vert d'Enzo.
