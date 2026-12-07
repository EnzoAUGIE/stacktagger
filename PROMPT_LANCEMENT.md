# Prompts de lancement — claude-dev-squad × StackTagger

Le projet est découpé en **6 phases**, pour respecter les limites de Claude Pro (2 développeurs en parallèle et 2 rôles opus au maximum, d'après `chef-de-projet.md`) et le graphe de dépendances de `docs/TICKETS.md`.

**Entre chaque phase, c'est toi qui contrôles et qui merges** (les agents ne poussent jamais) :

```bash
grep -hE "STATUT|VERDICT" TEST_REPORT.md REVIEW.md   # doit afficher VERT + APPROUVE
# (avec /parallel : ces fichiers sont dans .claude/worktrees/<lot>/ et le récapitulatif s'affiche en fin de run)
git log --oneline main..feat/<branche>
git checkout main && git merge --no-ff feat/<branche> -m "merge: <phase> (Closes #<n> #<m>)"
git push && gh run watch                                           # CI verte avant la phase suivante
```

---

## Phase 0 — Avant Claude (terminal, une seule fois)
Voir `README.md` du kit : `scripts/bootstrap.sh`, puis `scripts/create_issues.py`, puis la configuration des skills (`/setup-matt-pocock-skills`).

---

## Phase 1 — Fondations : T00 → T01 → T02 → T03 (+ squelette T13)

```text
/squad Implémente les tickets T00, T01, T02 et T03 de docs/TICKETS.md, dans cet ordre,
en respectant strictement docs/PRD.md, CLAUDE.md et les chiffres de docs/EDA_FINDINGS.md.
Le testeur met aussi en place le squelette de T13 : pytest + fixtures (mini CSV de 30 lignes
contenant le tag "null") + .github/workflows/ci.yml (jobs lint et test).
Contraintes :
- T00 crée exactement les cibles Makefile et commandes listées dans CLAUDE.md ;
- T03 prépare la phase parallèle : registry.py déclare d'avance les 4 modèles en imports
  paresseux et configs/config.yaml contient toutes leurs sections ;
- vérifications chiffrées attendues : 4 609 questions, tag "null" conservé, 3 573 questions
  après top-30, aucun post_id partagé entre train/val/test.
Une seule branche feat/fondations. Termine par la sortie de `make data` et `uv run pytest -q`.
```

➡️ Toi : merge `feat/fondations` → `git push` → CI verte.

---

## Phase 2 — Modèles en parallèle : lot B (T04, T05, T06) ∥ lot C (T07, T08)

```text
/parallel Deux lots indépendants, définis dans docs/TICKETS.md, sur la base des fondations
déjà mergées (contrat TagModel, metrics, registry, config) :
- lot "modeles-classiques" : T04 (M0 naive), T05 (M1 TF-IDF + linéaire, seuils par tag,
  top features exportées), T06 (M3 MiniLM + LR, embeddings mis en cache) ;
- lot "deep-learning" : T07 (M2 DistilBERT multi-label, device auto cuda/mps/cpu, early
  stopping sur le micro-F1 de val, 3 seeds, courbes dans MLflow) et T08 (notebook Colab).
Chaque lot ne crée que ses propres fichiers (models/<modèle>.py, tests/unit/test_<modèle>.py,
notebook) ; ne modifie ni registry.py ni config.yaml sauf nécessité absolue, à signaler.
Critère bloquant du lot B : micro-F1 val de M1 ≥ 0,58 (sinon s'arrêter et me prévenir).
Le lot C fait un entraînement de vérification court (1 epoch, sous-échantillon) ;
je lancerai moi-même l'entraînement complet.
```

➡️ Toi : merge les 2 branches, puis lance les entraînements complets sur ton Mac :

```bash
make train-baseline && make train-bert && make evaluate
cat reports/comparison.md
git add reports && git commit -m "docs(reports): premiers résultats M0-M3" && git push
```

Si `make train-bert` est trop lent sur MPS, utilise `notebooks/colab_train_distilbert.ipynb`.

---

## Phase 3 — Serving : lot API (T09, T10) ∥ lot qualité/EDA (T13 complet, T14)

```text
/parallel Deux lots de docs/TICKETS.md :
- lot "api" : T09 (index de similarité MiniLM sur les 4 609 titres, tag-overlap@5) et
  T10 (FastAPI : /health, /models, /predict, /predict/compare, /similar selon PRD §8,
  mode dégradé si un modèle manque, logs JSON) ; tests d'intégration avec modèles factices ;
- lot "qualite" : T13 complet (test de non-régression @slow sur M1, couverture ≥ 80 %,
  job docker build dans la CI, badge CI) et T14 (notebook 01_eda.ipynb exécuté, qui reproduit
  docs/EDA_FINDINGS.md, figures dans reports/figures/).
Le lot "qualite" ne modifie pas src/stacktagger/api/ ni src/stacktagger/search/.
```

➡️ Toi : merge les 2 branches → `make index && make serve` → teste `http://localhost:8000/docs`.

---

## Phase 4 — Démo et conteneurs : T11 → T12

```text
/squad Implémente T11 (Streamlit, 3 onglets selon PRD §9, API_URL configurable, gestion
d'erreur si l'API est down) puis T12 (docker/api.Dockerfile multi-stage avec torch CPU,
utilisateur non-root et HEALTHCHECK ; docker/app.Dockerfile ; docker-compose.yml avec profil
mlflow ; cible make docker). Un rôle ad hoc devops est bienvenu pour T12.
Vérification finale : docker compose up --build, API saine et démo joignable ; documente
la taille des images.
```

➡️ Toi : merge → `make docker` → capture d'écran ou GIF de la démo dans `docs/img/`.

---

## Phase 5 — Analyse, rapport, README : T15 → T16 → T17

```text
/squad Implémente T15 (report.py qui génère reports/comparison.md et les figures à partir des
seuls reports/metrics/*.json), T16 (notebook 02_error_analysis : confusions entre tags corrélés,
cas où M1 et M2 divergent, top features TF-IDF ; au moins 3 enseignements chiffrés) et T17
(README complet en français selon PRD §14, model cards, recommandation de mise en prod
argumentée par les chiffres : qualité, latence p50/p95, taille, coût d'entraînement).
Rôles conseillés : evaluateur-ml (T15-T16) et documentaliste (T17), en ad hoc.
Règle absolue : aucun chiffre qui ne vienne pas d'un fichier de reports/. Le relecteur
vérifie le quickstart du README depuis un clone neuf dans /tmp.
```

➡️ Toi : merge → vérifie la « Définition de terminé » (PRD §16).

---

## Phase 6 (optionnelle) — Stretch : T18 ∥ T19, puis T20

```text
/parallel Deux lots stretch de docs/TICKETS.md :
- lot "onnx" : T18 (export ONNX + quantization INT8 de DistilBERT, benchmark FP32 vs INT8 de
  la latence, de la taille et du F1 ; écart de F1 < 1 point ; modèle distilbert_onnx servi
  par l'API) ;
- lot "topics" : T19 (notebook BERTopic comparé aux tags).
```

```text
/squad Implémente T20 : journalisation JSONL des prédictions de l'API et notebook de détection
de dérive simulée (référence vs flux altéré), avec les conclusions ajoutées à la feuille de
route du README.
```

---

## Prompts utiles

**Faire le point après une pause :**
```text
Fais le point sans rien modifier : branches non mergées, derniers TEST_REPORT.md et
REVIEW.md, issues GitHub ouvertes (gh issue list), prochaine phase de PROMPT_LANCEMENT.md.
```

**Si DistilBERT ne bat pas la baseline :**
```text
/fix-bug M2 ne dépasse pas M1 en micro-F1. Vérifie dans l'ordre : seuils par tag appris sur
val, lr ∈ {2e-5, 3e-5, 5e-5}, nombre d'epochs/early stopping, pos_weight, troncature,
3 seeds. Tout run dans MLflow. Si l'écart reste faible, ce n'est PAS un bug : documente-le.
```

**Préparer la soutenance :**
```text
Sans modifier le code, prépare docs/SOUTENANCE.md : déroulé de démo en 5 min (commandes),
5 titres d'exemple (dont un où BERT gagne et un où TF-IDF gagne, vérifiés via l'API),
les 3 chiffres clés et 5 questions probables du jury avec leurs réponses.
```
