# StackTagger

[![CI](https://github.com/EnzoAUGIE/stacktagger/actions/workflows/ci.yml/badge.svg)](https://github.com/EnzoAUGIE/stacktagger/actions/workflows/ci.yml)

Vous tapez le titre d'une question Stack Overflow, StackTagger vous suggère ses tags et retrouve les questions déjà posées qui lui ressemblent.
Quatre modèles (une règle naïve, TF-IDF + linéaire, MiniLM + linéaire, DistilBERT fine-tuné) sont comparés sur le même Test, en qualité, latence, taille et coût.
C'est le PoC du cours EPF « From PoC to Prod », industrialisé : MLflow, API FastAPI, démo Streamlit, Docker et CI GitHub Actions.

## Démo

**En ligne (URL attendue, à confirmer après la création des services Render) : <https://stacktagger-ui.onrender.com>**

> Service gratuit : mise en veille après 15 min d'inactivité. Le premier chargement prend environ 1 min ou plus ; la démo affiche alors « L'API se réveille » et propose « Réessayer ». Déploiement : [`docs/deployment.md`](docs/deployment.md#render-t26).

| Suggérer des tags | Questions similaires | Comparaison des modèles |
|---|---|---|
| ![Onglet « Suggérer des tags »](docs/img/demo-tags.png) | ![Onglet « Questions similaires »](docs/img/demo-similaires.png) | ![Onglet « Comparaison des modèles »](docs/img/demo-comparaison.png) |

## Démarrage rapide

Prérequis : [uv](https://docs.astral.sh/uv/), `make` et `git`. Sur Mac Apple Silicon, uv installe un Python 3.11 arm64 natif (ADR 0003).

```bash
git clone https://github.com/EnzoAUGIE/stacktagger.git && cd stacktagger
make setup            # dépendances (extras dl, app, dev, serve)
make data             # data/processed/ : dataset, Top-30, split unique
make train-baseline   # entraîne naive, tfidf_linear et minilm_linear
make test             # tests rapides
```

Lancer la démo ensuite :

```bash
make index            # index de similarité MiniLM (après make train-baseline)
make serve            # API sur http://localhost:8000 (docs : /docs)
make app              # démo Streamlit sur http://localhost:8501 (dans un 2e terminal)
```

`make train-bert` (DistilBERT : 811.8 s sur GPU Apple pour les 3 seeds) <!-- source: reports/comparison.md#test-results (Entraînement) --> est optionnel : sans lui, l'API sert les trois autres modèles et signale DistilBERT en Mode dégradé. Les rapports de `reports/` sont versionnés : l'onglet de comparaison fonctionne dès le clone. `make evaluate` les régénère (sans aucun réglage sur le Test, voir plus bas) et `make help` liste toutes les cibles.

**Docker, en une commande :**

```bash
docker compose up --build
```

L'API (:8000) et la démo (:8501) tournent dans deux conteneurs ; `models/` et `reports/` sont montés en lecture seule. Sans modèles entraînés, l'API démarre quand même, en Mode dégradé. Détails, profil MLflow et dépannage : [`docs/deployment.md`](docs/deployment.md).

## Déploiement gratuit sur Render

Deux services web Docker décrits par `render.yaml` : l'API, avec l'encodeur MiniLM en ONNX Runtime (sans torch), et la démo. Sur Render, l'API sert `minilm_linear` et `naive` (`tfidf_linear` s'active par `STACKTAGGER_ENABLE_TFIDF=1`) et accepte 100 titres au plus par fichier. Le déploiement est lancé à la main par le propriétaire du compte. Pas à pas, mesures sous 512 Mo et dépannage : [`docs/deployment.md`](docs/deployment.md#render-t26) ; décision : [ADR 0006](docs/adr/0006-render-et-onnx.md).

## Alternative payante : Hugging Face Spaces

La création de ces Spaces renvoie désormais une erreur 402 ; ce qui suit vaut pour un compte payant.

Deux Spaces Docker : la démo Streamlit et l'API. Les liens sont **actifs après déploiement** (le déploiement est lancé à la main par le propriétaire du compte, jamais par la CI) :

- démo : <https://huggingface.co/spaces/EnzoAUGIE/stacktagger> ;
- API : <https://huggingface.co/spaces/EnzoAUGIE/stacktagger-api> (service : <https://enzoaugie-stacktagger-api.hf.space>, documentation : `/docs`).

Routes de l'API : `GET /health`, `GET /models`, `POST /predict`, `POST /predict/batch`, `POST /predict/file`, `POST /predict/compare`, `POST /similar`, `GET /docs`. Les modèles ne sont pas dans l'image : ils sont téléchargés au démarrage depuis le dépôt `EnzoAUGIE/stacktagger-models` (Mode dégradé si l'un manque ; DistilBERT n'est pas servi par défaut). Un Space sur CPU se met en veille : la première requête peut demander une à deux minutes.

Seuil réglable : les routes de prédiction acceptent un champ optionnel `threshold` (0 < t < 1, sinon 422). Absent, les seuils calibrés par tag s'appliquent (`threshold_mode: "calibrated"`, `threshold_used: null`) ; présent, ce seuil remplace tous les seuils par tag pour `above_threshold` (`threshold_mode: "global"`, `threshold_used: t`). Pour `/predict/file`, c'est un champ de formulaire. La courbe micro-F1 / faux positifs hors vocabulaire en fonction du seuil global se calcule sur Val v2 seulement (`make threshold-curve-v2` → `reports/v2/threshold_curve.json`).

```bash
API=https://enzoaugie-stacktagger-api.hf.space
curl $API/health
curl -X POST $API/predict -H 'Content-Type: application/json' \
  -d '{"title": "How to parse JSON in Python?", "top_k": 3}'
curl -X POST $API/predict/batch -H 'Content-Type: application/json' \
  -d '{"titles": ["How to merge two dictionaries in Python?", "jQuery ajax call returns undefined"], "top_k": 3}'
curl -X POST $API/predict/file -F 'file=@data/examples/titles_example.csv;type=text/csv' -F 'top_k=3'
curl -X POST $API/similar -H 'Content-Type: application/json' -d '{"title": "parse json python", "k": 3}'
```

Prérequis, commandes de publication et de déploiement, variables et limites : [`docs/deployment.md`](docs/deployment.md) (section « Hugging Face Spaces »).

## Prédiction par lot et par fichier (API)

L'API suggère les tags d'un **Lot de titres** (1 à 1000 titres) par JSON ou par fichier ; le modèle les reçoit par paquets de 64. Les limites (fichier de 2 Mo au plus, 1000 titres au plus en local, 100 sur Render) viennent de `serving.yaml` (`max_upload_bytes`, `max_batch_titles`, `batch_chunk_size`).

```bash
# JSON : {titles, model?, top_k}
curl -X POST http://localhost:8000/predict/batch \
  -H 'Content-Type: application/json' \
  -d '{"titles": ["How to merge two dictionaries in Python?", "Why does my C# async method never return?"], "top_k": 3}'

# Fichier : .csv (colonne `title`) ou .txt (un titre par ligne), UTF-8
curl -X POST http://localhost:8000/predict/file \
  -F 'file=@data/examples/titles_example.csv;type=text/csv' -F 'top_k=3' -F 'model=tfidf_linear'
```

La réponse (`model`, `n_titles`, `predictions: [{index, title, tags}]`, `latency_ms`) donne à chaque titre la même Suggestion qu'avec `/predict`. Erreurs : 413 (fichier, corps ou lot trop gros), 415 (extension ou type de contenu non pris en charge), 422 (fichier vide, encodage, titre hors de 3 à 300 caractères...), 404 et 503 comme `/predict`. Les logs n'écrivent jamais de titre ni de nom de fichier. Détails : [`docs/architecture.md`](docs/architecture.md) §12.

## Tests automatisés

[![smoke-prod](https://github.com/EnzoAUGIE/stacktagger/actions/workflows/smoke-prod.yml/badge.svg)](https://github.com/EnzoAUGIE/stacktagger/actions/workflows/smoke-prod.yml)
[![drift-watch](https://github.com/EnzoAUGIE/stacktagger/actions/workflows/drift-watch.yml/badge.svg)](https://github.com/EnzoAUGIE/stacktagger/actions/workflows/drift-watch.yml)

**Tests locaux.** `make test` lance les tests rapides, `make test-slow` ceux qui exigent les vraies données ou les vrais modèles (marqueur `slow`, exclus par défaut), `make cov` mesure la couverture avec un seuil de 95 % (`fail_under` dans `pyproject.toml`) et `make lint` enchaîne `ruff check` et `ruff format --check`. Le marqueur `regression` désigne la non-régression de M1 (TF-IDF), rejouée en CI.

**CI (`.github/workflows/ci.yml`).** Elle compte 5 jobs, sur chaque `push` et chaque pull request :

| Job | Ce qu'il garantit |
|---|---|
| `lint` | `ruff check` et `ruff format --check` passent. |
| `test` | La suite rapide passe avec une couverture d'au moins 95 % (`--cov-fail-under=95`), sans l'extra `dl` : les modèles lourds sont remplacés par des modèles factices (`tests/fixtures/`). |
| `regression` | M1 (TF-IDF) garde un micro-F1 Val au moins égal au seuil `regression.min_val_micro_f1`, sur un Split reconstruit depuis `data/raw`, hors ligne. |
| `docker` | Les images API et démo se construisent, tournent sans root, et l'API démarre sans modèles en Mode dégradé et s'arrête proprement. |
| `render` | Les images Render se construisent sans torch, refusent un démarrage strict sans modèles et servent `/predict` avec des modèles factices, sans réseau. |

Les actions sont épinglées par SHA et le jeton du workflow est en lecture seule. La CI teste le code, jamais l'état des rapports de dérive.

**Protection de `main`.** Lue en lecture seule avec `gh api repos/EnzoAUGIE/stacktagger/branches/main/protection` : les checks requis sont `lint`, `test`, `regression`, `docker` et `render`, avec une branche à jour exigée. `smoke-prod` et `drift-watch` n'en font pas partie, volontairement : un site distant en veille ou une dérive ne doivent pas bloquer une pull request.

**SonarCloud.** L'analyse automatique du dépôt porte sur la fiabilité et la sécurité du code, avec un Quality Gate. Elle n'est pas un check requis de `main` ; son statut se lit sur la pull request. Le paramétrage exact du Quality Gate est à confirmer par Enzo.

**`smoke-prod`.** Chaque nuit (03:17 UTC) et à la demande, le workflow `.github/workflows/smoke-prod.yml` interroge l'API déployée sur Render. Il attend que `/health` réponde `ok` pendant 180 s au plus (le plan Free met le service en veille), puis envoie un `POST /predict` avec un titre connu. Il échoue si le modèle par défaut n'est pas chargé, si la réponse n'a pas la forme attendue (5 tags, scores entre 0 et 1 triés par ordre décroissant, modèle servi égal au modèle par défaut) ou si le tag attendu n'est pas dans les 3 premiers. Il n'utilise aucun secret et n'a que la permission de lire le dépôt. Le code est dans `src/stacktagger/smoke_prod.py`, sans dépendance hors bibliothèque standard.

**Déploiement.** Render ne déploie un commit de `main` qu'une fois ses checks GitHub verts (`autoDeployTrigger: checksPass` dans `render.yaml`) : un commit qui casse la CI n'atteint pas la production.

**Validation des données.** `tests/unit/test_raw_data_validation.py` contrôle en lecture seule les deux CSV de `data/raw` : encodage, séparateur, colonnes, tags non vides et normalisés, tag `null` conservé comme chaîne, et empreinte sha256 de chaque fichier pour détecter toute modification. Chaque assertion énonce un fait vérifié sur le fichier réel.

**Surveillance de dérive (`drift-watch`).** Chaque nuit (03:43 UTC) et à la demande, le workflow `.github/workflows/drift-watch.yml` compare le micro-F1 du modèle servi sur le jeu récent à sa référence sur le Test. Il ne réévalue rien : il lit seulement `reports/drift_recent.json` et `reports/metrics/` (en v2 : `reports/v2/metrics/<m>.json` et `<m>_test_v1.json`). Le seuil X (baisse maximale en points de micro-F1) vient de `configs/config.yaml` (`drift.max_micro_f1_drop_points`), jamais du rapport contrôlé, et `drift.guarded_generation` choisit la génération gardée (`v1` ou `v2`). Le workflow n'est déclenché ni par un `push` ni par une pull request : il ne bloque aucune PR et ne tourne sur la branche par défaut qu'après le merge. Son résultat se lit de trois façons : le badge ci-dessus, l'annotation en tête de l'exécution et le tableau du résumé du job. Il est rouge tant que la baisse du modèle servi dépasse X : c'est le signal voulu, pas une panne. Les chiffres sont dans `reports/drift_recent.md`. En local, `uv run python -m stacktagger.drift_guard` affiche le même verdict (code de sortie 0 dans la tolérance, 1 en dérive, 2 en cas de configuration ou de rapport invalide) ; la cible `make drift-guard` lance la même commande.

## Architecture

```mermaid
flowchart LR
    csv[("data/raw/<br/>stackoverflow_posts.csv")] -->|make data| proc[("data/processed/<br/>Top-30 + split unique")]
    proc -->|"make train-baseline / train-bert"| models["4 modèles<br/>M0 naive · M1 tfidf_linear<br/>M2 distilbert · M3 minilm_linear"]
    models -->|make index| index[("index de similarité<br/>MiniLM")]
    models -->|make evaluate| evaluate["evaluate + export_val<br/>+ report"]
    evaluate --> reports[("reports/<br/>metrics/*.json<br/>comparison.md")]
    models --> api["API FastAPI :8000<br/>/predict · /similar · /health"]
    index --> api
    reports --> api
    api --> app["Démo Streamlit :8501"]
    reports --> app
    models -. runs .-> mlflow[("MLflow")]
    evaluate -. runs .-> mlflow
    subgraph ci["CI GitHub Actions (ci.yml)"]
        lint["lint"]
        test["test"]
        regression["regression"]
        docker["docker"]
    end
```

La CI lance cinq jobs à chaque push : `lint` (ruff check et format), `test` (pytest et couverture, avec des modèles factices, sans torch), `regression` (réentraîne M1 depuis `data/raw/` et vérifie que son micro-F1 Val reste au-dessus du seuil de non-régression) et `docker` (construit les deux images, puis les deux images des Spaces Hugging Face, sans push ; démarre l'API sans modèles et vérifie le Mode dégradé, l'arrêt propre et les logs JSON) et `render` (construit les deux images Render et les démarre sans réseau, avec et sans modèles factices). Interfaces : [`docs/architecture.md`](docs/architecture.md). Décisions : [`docs/adr/`](docs/adr/). Vocabulaire : [`CONTEXT.md`](CONTEXT.md).

## Données

Deux sources, toutes deux en lecture seule dans `data/raw/` et versionnées :

- le **jeu historique**, un extrait de questions Stack Overflow de 2009 (`stackoverflow_posts.csv`) : le **titre** de chaque question et ses tags ;
- le **jeu récent**, 4 000 questions récentes (`stackoverflow_questions.csv`), utilisé pour mesurer la dérive (ci-dessous) et pour entraîner la génération v2.

Chiffres de l'EDA historique ([`docs/EDA_FINDINGS.md`](docs/EDA_FINDINGS.md), reproduits par [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)) :

<!-- source: docs/EDA_FINDINGS.md#1, #2, #3 -->
- 9 999 lignes au format long (une ligne par couple question-tag), soit **4 609 questions**.
- Titres courts : 49,4 caractères et 8,1 mots en moyenne.
- 682 tags distincts (681 sans le tag `null`, qui existe vraiment), avec une très longue traîne.
- On ne prédit que le **Top-30** (ADR 0001) : il couvre 3 573 questions (77,5 %), avec 1,335 label par question en moyenne.
- Fort déséquilibre : de 505 occurrences pour `c#` à 55 pour `apache-flex` et `actionscript-3`.
- Un seul split stratifié multi-label au niveau de la question (ADR 0002), partagé par tous les modèles : 2504 questions de Train, 530 de Val, 539 de Test. <!-- source: reports/comparison.md#1 (n_train, n_val, n_test) -->

| Fréquence des tags | Couverture selon le Top-K | Co-occurrences |
|---|---|---|
| ![Fréquence des tags](reports/figures/eda_tag_frequency.png) | ![Couverture selon le Top-K](reports/figures/eda_topk_coverage.png) | ![Co-occurrences des tags](reports/figures/eda_cooccurrence_heatmap.png) |

### Jeu récent, négatifs et dérive

<!-- source: reports/drift_recent.json#dataset, #models, #recent_top30_overlap -->
- Le jeu récent compte 4 000 questions et 3 859 tags distincts (3,27 tags par question en moyenne), sans aucun titre commun avec le jeu historique. L'espace de labels reste le **Top-30** historique : 2 310 questions portent au moins un de ces labels (1,16 label par question), 1 690 n'en portent aucun.
- **Dérive mesurée sans réentraînement** (`make drift`, ouverture unique du jeu récent, `reports/drift_recent.json`, `reports/drift_recent.md`) : sur les 2 310 questions étiquetées, le micro-F1 du modèle recommandé `minilm_linear` passe de 0.616 sur le Test historique à 0.529 (IC95 [0.513, 0.545]), soit une baisse de 8,72 points. Les trois autres modèles baissent de 17,3 à 21,5 points (`naive` 18,1 ; `tfidf_linear` 21,5 ; `distilbert` 17,3). Détail par modèle et par tag dans le rapport.
- Cette baisse va de pair avec un net changement de la distribution des tags (cause non isolée par une mesure) : seuls 11 tags du Top-30 historique restent dans le Top-30 du jeu récent, `actionscript-3` et `apache-flex` ont disparu, et des tags absents de l'espace de labels émergent (`best-practices`, `advice`, `flutter`, `vs-code`, `rust`…).
- **Négatifs.** Les 1 690 questions récentes sans label du Top-30 sont intégrées au split v2 comme exemples négatifs (ensemble de labels vide), pour apprendre aux modèles qu'une question hors vocabulaire n'appelle parfois aucun tag. Sur ces questions, v1 prédit au moins un tag pour 44,7 % d'entre elles avec `minilm_linear` (taux de faux positifs hors vocabulaire, mesuré sur l'ensemble du jeu récent).
- **Split v2** (`reports/v2/split_v2.json`, seed 42, 70/15/15) : les questions étiquetées gardent le split stratifié, les négatifs sont répartis séparément au hasard. Le Train v2 compte 2 504 questions historiques, 1 613 récentes étiquetées et 1 183 négatifs ; la Val v2, 530, 349 et 253 ; le Test v2, uniquement du récent : 348 étiquetées et 254 négatifs (602 questions).
- Le **garde-fou de dérive** (`make drift-guard`, surveillance nocturne `drift-watch`) compare cette baisse au seuil X de `configs/config.yaml`, voir « Tests automatisés ». Le notebook [`notebooks/03_drift.ipynb`](notebooks/03_drift.ipynb) relit le rapport sans rien réévaluer (`make drift-notebook`). Résultats de la génération v2 : `reports/v2/comparison.md` ; décision à prendre dans l'[ADR 0007](docs/adr/0007-generation-v2-jeu-recent.md).

## Les 4 modèles

Tous implémentent le même contrat (`TagModel`) et règlent un seuil par tag sur la Val (ADR 0004).

| | Modèle | En une ligne | Model card |
|---|---|---|---|
| M0 | `naive` | Plancher : fréquence du tag dans le Train, portée à 1 si son nom apparaît dans le titre. | [naive](docs/model_cards/naive.md) |
| M1 | `tfidf_linear` | Baseline Data Science : TF-IDF mots + n-grammes de caractères, tête linéaire one-vs-rest. **Repli** en production. | [tfidf_linear](docs/model_cards/tfidf_linear.md) |
| M2 | `distilbert` | Deep Learning : `distilbert-base-uncased` fine-tuné en multi-label, 3 seeds, meilleure seed servie. | [distilbert](docs/model_cards/distilbert.md) |
| M3 | `minilm_linear` | Embeddings MiniLM figés + régression logistique. **Recommandé** en production. | [minilm_linear](docs/model_cards/minilm_linear.md) |

## Résultats sur le Test

Bloc recopié à l'identique de [`reports/comparison.md`](reports/comparison.md), généré par `make report` depuis `reports/metrics/*.json` (aucun chiffre écrit à la main) :

<!-- BEGIN:test-results -->
| Modèle | micro-F1 [IC95] | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP | Latence 1 titre p50 / p95 (ms) | Latence batch 32 p50 (ms) | Taille (Mo) | Entraînement (s, device) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 tfidf_linear (repli) | **0.621** [0.590, 0.655] | **0.613** | 0.551 | 0.030 | 0.662 | 0.317 | 0.725 | 0.714 | 42.5 / 47 | 45.2 | 41.5 | 9.7 (cpu) |
| M3 minilm_linear (recommandé) | 0.616 [0.589, 0.644] | 0.601 | 0.570 | 0.037 | **0.698** | **0.353** | **0.807** | **0.768** | 5.55 / 6.13 | 34.1 | 91.9 | 0.5 (mps:0) |
| M2 distilbert | 0.589 [0.555, 0.625] | 0.576 | **0.577** | 0.035 | 0.677 | 0.320 | 0.731 | 0.716 | 11 / 12.5 | 108 | 269 | 811.8 (mps) |
| M0 naive | 0.548 [0.512, 0.585] | 0.517 | 0.435 | **0.029** | 0.547 | 0.250 | 0.594 | 0.574 | **0.0181** / 0.0359 | **0.62** | **0.00342** | 0.0 (cpu) |

n = 539 questions de Test ; IC95 bootstrap (1000 tirages) ; latences mesurées sur `cpu`. En gras : meilleure valeur de chaque colonne (la plus basse pour Hamming, latences et taille). Trié par micro-F1 décroissant.

Lecture des colonnes :

- micro-F1 : F1 calculé sur toutes les paires (question, tag) à la fois ; c'est la métrique principale.
- macro-F1 : moyenne des F1 par tag ; chaque tag pèse autant, qu'il soit rare ou fréquent.
- samples-F1 : moyenne des F1 calculés question par question.
- Hamming : part des cases (question, tag) mal prédites ; plus bas = mieux.
- P@k : part de vrais tags parmi les k premiers tags du classement (k = 1 ou 3).
- R@k : part des vrais tags de la question retrouvés dans les k premiers (k = 3).
- LRAP : qualité de tout le classement ; 1 quand les vrais tags sont tous classés devant les autres.
- IC95 : intervalle de confiance à 95 % du micro-F1, par bootstrap des questions du Test.
- Entraînement : durée mesurée, non comparable d'un modèle à l'autre : total des 3 seeds pour distilbert, tête seule pour minilm_linear quand ses embeddings étaient en cache (calcul des embeddings non compté).

Le Hamming loss le plus bas est celui de M0 naive, qui n'a pas le meilleur micro-F1 : sur 30 tags, la plupart des cases valent 0, si bien qu'un modèle qui prédit peu de tags obtient un Hamming bas. Cette métrique ne départage pas les modèles.
<!-- END:test-results -->

![micro-F1 et macro-F1 Test, IC95](reports/figures/comparison_f1_bars.png)

Autres figures : [F1 par tag](reports/figures/comparison_per_tag_f1.png), [qualité vs latence](reports/figures/comparison_quality_latency.png), [courbes d'entraînement de DistilBERT](reports/figures/distilbert_training_curves.png).

**DistilBERT n'atteint pas l'objectif du PRD** (M1 + 0,03 en micro-F1 Test) : 0.589 contre 0.621 pour M1. <!-- source: reports/comparison.md#test-results --> Pistes d'explication, non démontrées : un Train de 2504 titres seulement, des titres très courts (8,1 mots en moyenne) et l'écart Val − Test le plus fort des 4 modèles (section suivante). <!-- source: reports/comparison.md#1 ; docs/EDA_FINDINGS.md#2 -->

### Val contre Test : la malédiction du gagnant

Chaque modèle a été réglé sur la Val (seuils, hyperparamètres, arrêt anticipé) : ses scores de Val sont donc optimistes, et la Val n'est pas un argument de comparaison. Ce que montre le rapport ([`reports/comparison.md`](reports/comparison.md), §3) : <!-- source: reports/comparison.md#val-test -->

- M0 `naive` ne fait aucune recherche d'hyperparamètres : son écart Val − Test de -0.023 (il est meilleur sur le Test) donne l'ordre de grandeur du bruit d'échantillonnage entre Val et Test : |écart M0| = 0.023.
- M1 `tfidf_linear` : écart +0.020, du même ordre que ce bruit.
- M3 `minilm_linear` (+0.038) et surtout M2 `distilbert` (+0.055) le dépassent. Le meilleur micro-F1 Val (M3, 0.654) n'est pas le meilleur sur le Test (M1, 0.621).
- Le rapport le signale explicitement : l'ordre des écarts **ne suit pas** l'ordre du nombre de configurations comparées sur la Val (1 pour M0, 3 pour M2, 4 pour M3, 10 pour M1). M2 (3 configurations × 3 seeds) choisit en plus, sur la Val, l'epoch par arrêt anticipé et la meilleure seed : son décompte sous-estime ses choix, mais le constat tient même sans M2, puisque M1 compare plus de configurations que M3 avec un écart plus petit. Le nombre de choix faits sur la Val n'explique donc pas seul ces écarts. Un seul tirage Val/Test donne un ordre de grandeur, pas un test.

## Recommandation de mise en production

**`minilm_linear` en production, `tfidf_linear` en repli** (`configs/serving.yaml`). Le critère a été fixé par Enzo et consigné dans l'[ADR 0005](docs/adr/0005-critere-de-recommandation-de-mise-en-prod.md) : on argumente sur le **Test seul** ; si le micro-F1 est statistiquement à égalité (IC95 qui se recouvrent), on départage par les métriques de classement liées à l'usage (suggérer 3 tags : P@1, puis R@3), puis par la latence ; la taille est un compromis assumé. Chiffres repris du bloc `recommendation` de [`reports/comparison.md`](reports/comparison.md) (§8) : <!-- source: reports/comparison.md#recommendation -->

- **Qualité** : statistiquement à égalité. Les IC95 du micro-F1 se recouvrent ([0.589, 0.644] pour minilm_linear, [0.590, 0.655] pour tfidf_linear). **tfidf_linear est légèrement devant en micro-F1** (0.621 contre 0.616, écart 0.005) et en macro-F1 (0.613 contre 0.601) : on le dit, mais cet écart n'est pas significatif.
- **Classement** (ce que voit l'utilisateur) : P@1 0.698 contre 0.662, R@3 0.807 contre 0.725, à l'avantage de minilm_linear. Le premier tag suggéré est plus souvent juste, et les 3 premiers couvrent davantage les vrais tags.
- **Latence** : minilm_linear est ×7.7 plus rapide en p50 sur 1 titre (5.55 ms contre 42.5 ms, sur CPU). Cause structurelle : la tête de tfidf_linear (classifieur retenu `linear_svc_calibrated`) contient, pour chacun des 30 tags, un `CalibratedClassifierCV` (un classifieur calibré par pli de validation croisée), tous évalués séquentiellement à chaque appel ; `n_jobs` n'agit que sur l'ajustement (`fit`), pas sur la prédiction. Le départage repose d'abord sur le classement ; la latence ne vient qu'ensuite.
- **Taille** : minilm_linear est ×2.2 plus volumineux (91.9 Mo contre 41.5 Mo), dont 91.8 Mo pour l'encodeur pré-entraîné embarqué. C'est le compromis assumé.
- **Coût** (qualitatif) : les deux tournent sur CPU, sans GPU, dans la même image Docker. minilm_linear dépend d'un encodeur pré-entraîné à embarquer et à suivre ; tfidf_linear n'a besoin que de scikit-learn et s'entraîne en 9.7 s sur CPU, ce qui en fait un bon repli. DistilBERT coûte le plus cher (269 Mo, 811.8 s d'entraînement sur GPU Apple pour les 3 seeds, 108 ms pour un batch de 32 sur CPU) pour un micro-F1 Test plus bas. <!-- source: reports/comparison.md#test-results -->

## Enseignements de l'analyse d'erreurs

Bloc recopié à l'identique de [`reports/comparison.md`](reports/comparison.md), rédigé par le code du notebook [`notebooks/02_error_analysis.ipynb`](notebooks/02_error_analysis.ipynb) (`make error-analysis`), qui relit les modèles sauvegardés et le Test en lecture seule :

<!-- BEGIN:error-analysis -->
- Prédictions vides : naive ne propose aucun tag pour 48.1 % des questions du Test, distilbert pour 11.5 %. Toutes les questions du Test portent au moins un tag du Top-30 : chaque prédiction vide est donc un oubli. Sur ces questions, prendre le 1er tag du classement donnerait un tag juste dans 21.0 % des cas pour distilbert (15.1 % pour naive). À retenir : une règle « au moins un tag » récupérerait une partie de ces oublis, mais elle doit être réglée sur Val, pour tous les modèles (ADR 0004, feuille de route).
- minilm_linear et distilbert prédisent des ensembles de tags différents pour 358 questions sur 539. Ensemble exact : les deux justes sur 109, seulement minilm_linear sur 55, seulement distilbert sur 106, aucun des deux sur 269 (exactitude de l'ensemble : 30.4 % pour minilm_linear, 39.9 % pour distilbert). Une question est « juste » quand l'ensemble de tags prédit est exactement l'ensemble vrai. distilbert a la meilleure exactitude de l'ensemble malgré un micro-F1 Test plus bas (0.589 contre 0.616) : il trouve plus souvent tous les tags d'une question sans en ajouter, tandis que minilm_linear a un meilleur F1 sur l'ensemble des paires (question, tag) mais se trompe plus souvent d'au moins un tag par question. À retenir : le classement des modèles dépend de la métrique ; pour suggérer des tags que l'utilisateur valide un par un, micro-F1 et classement priment sur l'ensemble exact.
- « A pris pour B » : sur une même question, le tag A est vrai mais non prédit, et le tag B, du même groupe de tags corrélés, est prédit à tort. Confusion de ce type la plus fréquente : minilm_linear prend « php » pour « sql » sur 6 questions (8.5 % du support de « php »). Sur l'ensemble des groupes corrélés, ces confusions concernent 30 cas pour minilm_linear et 12 pour naive. À retenir : une partie des erreurs consiste à remplacer un tag par un voisin plutôt qu'à se tromper de sujet ; un titre court départage mal ces voisins (piste : le corps des questions, feuille de route).
- Dans le Top-30, la corrélation de Spearman entre la fréquence d'un tag dans le Train et son F1 Test vaut au plus 0.21 en valeur absolue (minilm_linear) ; elle est comprise entre 0.03 et 0.06 pour les autres modèles. Aucune de ces corrélations n'est significative au seuil de 5 % (p ≥ 0.26, n = 30 tags). À retenir : rien n'indique ici que la fréquence d'un tag dans le Train explique ses erreurs ; avec si peu de tags, c'est une absence de preuve, pas la preuve d'une absence d'effet.
- Les n-grammes de caractères représentent en moyenne 51.7 % des 20 features de plus fort poids de tfidf_linear par tag (exemples : c# → 'c:c#', .net → 'c: .n', asp.net → 'c:asp'). À retenir : une bonne part des signaux de tfidf_linear sont des fragments de mots, dont certains (comme ceux de c# ou .net) n'existent que parce que le prétraitement conserve # + . -.

Contrôle : micro-F1 recalculés depuis les modèles sauvegardés identiques aux rapports de Test pour 4 modèles sur 4 (539 questions, lecture seule, aucun réglage).
<!-- END:error-analysis -->

## Comment le projet a été construit

**Une équipe d'agents Claude Code** ([claude-dev-squad](PROMPT_LANCEMENT.md)), pilotée par Enzo. Rôles permanents (`.claude/agents/`) : **chef de projet** (propose la composition de l'équipe, `TEAM.md`), **architecte** (plan découpé en tâches, `PLAN.md`), **développeur** (un commit par tâche), **testeur** (`TEST_REPORT.md`, `STATUT: VERT/ROUGE`) et **relecteur** (`REVIEW.md`, `VERDICT: APPROUVE/CHANGEMENTS`), plus des rôles ad hoc selon la phase, comme le documentaliste qui a écrit ce README.

**Workflow** : 1 ticket = 1 GitHub Issue (T00–T20, issues #1 à #21) → 1 branche `feat/…` → tests (VERT) → revue (APPROUVE) → **merge humain** `git merge --no-ff` par Enzo, avec `Closes #n`. Les agents committent en local et ne poussent jamais. Les points non bloquants des revues sont consignés dans les issues #22 et #25.

**Décisions humaines clés**

- **Test : métriques de qualité figées dès la première évaluation, aucun réglage ensuite.** Les 4 rapports de Test viennent d'une évaluation finale (62f1453). Une seconde passe de `make evaluate` (6a9eef1), nécessaire après avoir embarqué l'encodeur MiniLM dans l'artefact, a redonné exactement les mêmes métriques de qualité ; seules ont changé les latences des 4 modèles, la taille de minilm_linear (encodeur désormais compris), son temps d'entraînement (tête seule, embeddings en cache) et les métadonnées (date, commit, run MLflow). L'analyse d'erreurs (T16) relit les mêmes prédictions sans rien modifier, et vérifie que les micro-F1 recalculés sont identiques aux rapports pour les 4 modèles.
- **Décision : s'en tenir à 2 expériences DistilBERT au-delà de la configuration initiale** (3 configurations, résultats dans l'[issue #8](https://github.com/EnzoAUGIE/stacktagger/issues/8)). Décision d'Enzo : budget décidé avant les expériences, consigné a posteriori dans l'[issue #8](https://github.com/EnzoAUGIE/stacktagger/issues/8#issuecomment-7491678054) (commentaire du 7 déc. 2026) ; budget de 2 expériences supplémentaires après la configuration initiale, critère fixé (moyenne du micro-F1 Val sur 3 seeds), arrêt quel que soit le résultat.
- **Le critère de choix entre ces configurations, fixé à l'avance** : la moyenne du micro-F1 Val sur 3 seeds, pas la meilleure seed. La configuration retenue (25 epochs, patience 3) a la meilleure moyenne (0.6406), alors que la meilleure seed isolée (0.6500) appartient à une autre configuration. <!-- source: reports/distilbert_experiments.json#configs -->
- **Le critère de mise en production** de l'[ADR 0005](docs/adr/0005-critere-de-recommandation-de-mise-en-prod.md) : Test seul, égalité statistique départagée par le classement puis la latence.

**Bugs réels attrapés en route** (par les tests, la revue ou une exécution réelle), chacun corrigé, avec un test qui l'aurait détecté ou, pour 306cdfb, un test rendu fiable :

| Bug | Preuve |
|---|---|
| Le motif non ancré `models/` du `.gitignore` ignorait aussi `src/stacktagger/models/` : `__init__.py`, `base.py` et `registry.py` n'étaient dans aucun commit. Ajout d'un test d'hygiène (`git check-ignore` sur `src/` et `tests/`). | 69e5ce9 |
| `make train-baseline` échouait avec MLflow activé : les F1 par tag devenaient des noms de métriques invalides (`val.classification.per_tag_f1.c#`). Premier correctif dans `train.py` (artefact JSON, noms assainis), mais il était incomplet : `evaluate.py` journalisait encore une métrique par tag sous un nom renommé (`c_plus_plus`), corrigé ensuite. | [#24](https://github.com/EnzoAUGIE/stacktagger/issues/24), fca8db9 puis 5ea2a04 |
| DistilBERT sur GPU Apple : la conversion en `float64` était évaluée côté MPS, qui ne gère pas ce type (`RuntimeError: Undefined type Double`). Conversion faite après le retour sur CPU. | eeab5db |
| Test de l'index de similarité instable entre ARM et x86 : les scores rechargés étaient comparés à l'égalité stricte, alors qu'ils diffèrent de quelques ulps selon la bibliothèque BLAS. Comparaison avec une tolérance. | 306cdfb |
| Logs uvicorn : lignes texte et access log en double avec l'événement JSON `request`. Après un premier correctif, le doublon revenait parce que le lifespan rétablissait la propagation de `uvicorn.access` ; il n'apparaissait qu'avec un vrai serveur uvicorn, et le test ajouté en démarre un. | 1598a81 puis c33eedd |
| Démo : une `API_URL` mal formée (sans schéma, ou `http://`) affichait une trace Python au lieu d'un message. Toute erreur `requests` devient une erreur lisible. | 1165150 |
| Job CI `regression` cassé : `pytest -m regression` collectait tous les fichiers de test, dont les tests Streamlit, alors que ce job n'installe pas l'extra `app`. Le job ne vise plus que le test de non-régression de M1 ; un test analyse désormais sa commande pytest et vérifie qu'elle ne collecte aucun test Streamlit. | 3772c82 puis cba99b8 |

## Limites connues

- **Données de 2009** : tags et vocabulaire de l'époque (`iphone`, `apache-flex`, `actionscript-3`) ; les technologies récentes sont absentes. Anglais seul.
- **Top-30 seulement** : 1 036 questions sur 4 609 n'ont aucun de ces tags et sont exclues de l'entraînement et de l'évaluation (elles restent dans l'index de similarité). <!-- source: docs/adr/0001-espace-de-labels-top-30.md ; docs/EDA_FINDINGS.md#3 -->
- **Titres seuls** : le corps des questions n'est pas utilisé.
- DistilBERT n'est pas reproductible au bit près sur MPS (non-déterminisme GPU malgré les seeds, vérifié depuis un clone neuf, voir issue #25) ; les modèles naive, tfidf_linear et minilm_linear le sont, ainsi que la recherche de similarité.
- **P@3 plafonné** : une question du Test porte en moyenne 1.343 labels ; même un classement parfait ne dépasse pas une P@3 de 0.443 sur ce Test. <!-- source: reports/comparison.md#7 -->
- **Petit Test** : 539 questions. D'où des IC95 larges (micro-F1 de minilm_linear : [0.589, 0.644]) et des écarts entre modèles souvent non significatifs. <!-- source: reports/metrics/*.json#n_samples ; reports/comparison.md#test-results -->
- **Recouvrement d'IC95 plutôt qu'un test apparié** : un bootstrap apparié (mêmes questions rééchantillonnées pour les deux modèles) serait plus juste.
- **Titres journalisés en clair** : chaque Suggestion écrit le champ `title` dans les logs JSON de l'API.
- **Code de sortie 143 à l'arrêt** (`docker stop`) : uvicorn relève le SIGTERM après un arrêt propre ; la CI accepte 0 ou 143, à condition que la ligne `Application shutdown complete` soit présente.
- **Couverture** : `fail_under = 80` (`pyproject.toml`) fait échouer un `pytest --cov` lancé sur un seul fichier ; ajouter `--cov-fail-under=0` dans ce cas.
- **Latence de tfidf_linear** (42.5 ms en p50) : coût inhérent au classifieur retenu, dont la tête évalue séquentiellement, pour chacun des 30 tags, un `CalibratedClassifierCV` (un classifieur calibré par pli de validation croisée) ; `n_jobs` n'y est pour rien. Piste : `CalibratedClassifierCV(ensemble=False)` ou moins de plis, à réévaluer sur la Val. <!-- source: reports/comparison.md#test-results ; reports/comparison.md#recommendation -->

Les points non bloquants relevés en revue sont suivis dans l'[issue #25](https://github.com/EnzoAUGIE/stacktagger/issues/25).

## Feuille de route : PoC → MVP → Prod

- **PoC (fait)** : 4 modèles comparés sur un même split, rapport généré depuis les JSON, recommandation argumentée.
- **MVP** : l'API conteneurisée sert `minilm_linear` avec `tfidf_linear` en repli, logs JSON structurés ; **anonymisation des logs** (ne plus journaliser les titres en clair) ; correction de l'arrêt (code 0) ; repli « au moins un tag » à régler sur la Val, commun à tous les modèles (ADR 0004).
- **Prod** :
  - **model registry** MLflow pour versionner et promouvoir le modèle servi ;
  - **monitoring de la latence et de la dérive** (distribution des scores, vocabulaire des titres) ;
  - **boucle de feedback** : les tags corrigés par l'utilisateur alimentent le réentraînement ;
  - **ONNX** pour DistilBERT (l'encodeur MiniLM est déjà servi en ONNX fp32 sur Render ; l'int8 a été rejeté par la parité, ADR 0006) ;
  - **plus de tags** que le Top-30 et **le corps des questions** en entrée ;
  - **déploiement géré** (Cloud Run ou Kubernetes) de l'image Docker de l'API ;
  - **A/B test** de `minilm_linear` contre `tfidf_linear` sur le taux d'acceptation des tags suggérés ;
  - un bootstrap apparié pour comparer les modèles, et des données plus récentes que 2009.

## Structure du dépôt

```
src/stacktagger/
  config.py  device.py  metrics.py  tracking.py
  train.py  evaluate.py  export_val.py  export_experiments.py  report.py
  app_client.py  app_reports.py       logique testable de la démo
  data/        load, preprocess (long → large), split (stratifié multi-label), make_dataset
  models/      base (TagModel), context, registry, encoder, naive, tfidf_linear, minilm_linear, distilbert
  search/      similarity (index MiniLM des titres)
  api/         main, schemas, dependencies, logging (FastAPI)
  export/      onnx_export (encodeur MiniLM)
app/           streamlit_app.py
configs/       config.yaml, serving.yaml
data/raw/      stackoverflow_posts.csv (versionné) ; data/processed/ est gitignoré
docs/          PRD.md, TICKETS.md, EDA_FINDINGS.md, architecture.md, deployment.md
  adr/         décisions d'architecture (0001 à 0006)
  model_cards/ une fiche par modèle
  img/         captures de la démo
notebooks/     01_eda, 02_error_analysis, colab_train_distilbert
reports/       comparison.md, metrics/*.json, val_metrics.json, similarity.json,
               error_analysis.json, distilbert_experiments.json, figures/ (versionnés)
tests/         unit/, integration/, fixtures/ (mini CSV, modèles et API factices)
docker/        api.Dockerfile, app.Dockerfile
deploy/        render/ (Dockerfiles, serving.yaml), hf_space_*/ (alternative payante)
scripts/       bootstrap, création des issues, vérification DistilBERT
render.yaml  docker-compose.yml  Makefile  pyproject.toml  uv.lock  .github/workflows/ci.yml
CONTEXT.md     glossaire du domaine
```

`models/` (artefacts entraînés) et `mlruns/` sont gitignorés.

## Crédits

- **Données** : questions et tags issus de [Stack Overflow](https://stackoverflow.com), contenus publiés par leurs auteurs sous licence Creative Commons **CC BY-SA**.
- **Modèles pré-entraînés** : [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) et [`distilbert-base-uncased`](https://huggingface.co/distilbert-base-uncased) (Hugging Face).
- Projet réalisé par Enzo pour le cours EPF « From PoC to Prod », avec une équipe d'agents Claude Code.
