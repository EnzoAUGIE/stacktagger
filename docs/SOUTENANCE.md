# Soutenance StackTagger : support de présentation

Cours EPF « From PoC to Prod ». Présentation de 10 minutes, puis démo de 5 minutes et questions.

Règle suivie dans ce document : chaque chiffre vient d'un fichier de `reports/` (source indiquée) ou d'une réponse réelle de l'API locale (section 2). Aucun chiffre n'est écrit de mémoire.

---

## 1. Plan minuté (10 minutes)

| Temps | Partie | Message clé | Support |
|---|---|---|---|
| 0:00 – 1:00 | **Problème** | Taper le titre d'une question Stack Overflow, recevoir des tags suggérés et les questions déjà posées qui lui ressemblent. Classification **multi-label** à partir du **titre seul**. | README (intro), `docs/img/demo-tags.png` |
| 1:00 – 2:30 | **Données (EDA en chiffres)** | 9 999 lignes au format long → **4 609 questions** ; titres courts (49,4 caractères, 8,1 mots en moyenne) ; 682 tags distincts (dont un vrai tag `null`), très longue traîne. On garde le **Top-30** (ADR 0001) : 3 573 questions couvertes (77,5 %), 1,335 label par question. Déséquilibre : 505 `c#` contre 55 `apache-flex`. Un seul split stratifié au niveau `post_id` (ADR 0002) : **2504 / 530 / 539** questions (Train / Val / Test). | `docs/EDA_FINDINGS.md` §1-3, `reports/comparison.md` §1, `reports/figures/eda_*.png` |
| 2:30 – 4:00 | **Les 4 modèles** | Exigés : **M1 `tfidf_linear`** (Data Science : TF-IDF mots + n-grammes de caractères, tête linéaire one-vs-rest) et **M2 `distilbert`** (Deep Learning : `distilbert-base-uncased` fine-tuné, 3 seeds). Bonus : **M0 `naive`** (plancher : fréquence du tag, portée à 1 si son nom est dans le titre) et **M3 `minilm_linear`** (embeddings MiniLM figés + régression logistique). Tous implémentent `TagModel` et règlent un seuil par tag sur la Val (ADR 0004). | README « Les 4 modèles », `docs/model_cards/` |
| 4:00 – 6:00 | **Résultats (Test, 539 questions)** | micro-F1 : M1 **0.621** [0.590, 0.655], M3 **0.616** [0.589, 0.644], M2 0.589 [0.555, 0.625], M0 0.548 [0.512, 0.585]. M1 et M3 à égalité statistique ; M3 meilleur en classement (P@1 0.698, R@3 0.807) et ×7.7 plus rapide (5.55 ms contre 42.5 ms). DistilBERT n'atteint pas l'objectif du PRD (M1 + 0,03). Recommandation : **`minilm_linear` en prod, `tfidf_linear` en repli** (ADR 0005). | `reports/comparison.md` §2, §4, §8 ; `reports/figures/comparison_f1_bars.png`, `comparison_quality_latency.png` |
| 6:00 – 8:00 | **Mise en prod** | API FastAPI (`/predict`, `/predict/compare`, `/similar`, `/health`, `/models`), logs JSON, Mode dégradé si un modèle manque. Démo Streamlit en 3 onglets. Docker : 2 conteneurs, `models/` et `reports/` montés en lecture seule. CI GitHub Actions en **4 jobs** : `lint`, `test` (modèles factices, sans torch), `regression` (réentraîne M1 et vérifie son micro-F1 Val), `docker` (construit les images, vérifie Mode dégradé, arrêt propre, logs JSON). Suivi MLflow. | README « Architecture », `docker-compose.yml`, `.github/workflows/ci.yml` |
| 8:00 – 10:00 | **Méthode** | Équipe d'agents Claude Code (chef de projet, architecte, développeur, testeur, relecteur) ; 1 ticket = 1 issue = 1 branche → tests VERT → revue APPROUVE → **merge humain**. Décisions humaines : Test figé dès la 1re évaluation, budget DistilBERT fixé à l'avance, critère de prod (ADR 0005). 7 bugs réels attrapés, chacun avec son test. | README « Comment le projet a été construit » |

Transition vers la démo : « Voyons maintenant ce que ça donne en vrai. »

---

## 2. Script de démo (5 minutes)

### 2.1 Avant la soutenance (préparation, hors chrono)

```bash
cd stacktagger
make docker            # = docker compose up --build : API :8000 + démo :8501
curl -s http://localhost:8000/health
```

Réponse attendue (relevée sur l'API locale avec les 4 modèles de `models/`) :

```json
{"status":"ok","default_model":"minilm_linear","models_loaded":["minilm_linear","tfidf_linear","distilbert","naive"],"models_unavailable":{},"similarity_available":true}
```

**Faire un appel de chauffe** (n'importe quel `/predict/compare`) : lors de la vérification, le tout premier appel a pris 350.83 ms pour `distilbert`, contre 12 à 15 ms ensuite.

### 2.2 Déroulé minuté

| Temps | Action |
|---|---|
| 0:00 – 0:45 | Ouvrir **http://localhost:8501**, onglet « Suggérer des tags » : taper le titre 1 (accord des 4 modèles). |
| 0:45 – 2:30 | Terminal : `curl` sur `/predict/compare` pour les titres 2, 3 et 4 (désaccords). |
| 2:30 – 3:15 | Titre 5 : aucun tag. Expliquer les seuils par tag et la limite du Top-30. |
| 3:15 – 4:15 | Onglet « Questions similaires » (ou `curl /similar`) avec le titre 2. |
| 4:15 – 5:00 | Onglet « Comparaison des modèles » : tableau Test et graphe qualité/latence, lus depuis `reports/`. |

### 2.3 Les 5 titres vérifiés

Titres rédigés pour la démo (ce ne sont pas des questions du dataset) ; les « tags attendus » sont un jugement humain, pas une vérité terrain. Réponses **réelles** de l'API locale (`make serve`, modèles de `models/`, MacBook Air M2), le 7 déc. 2026 ; scores arrondis à 2 décimales. « Retenus » = tags dont `above_threshold` vaut `true` (score ≥ seuil du tag réglé sur la Val). Les latences varient d'un appel à l'autre et seront différentes sous Docker (CPU).

Commande type (remplacer le titre) :

```bash
curl -s -X POST http://localhost:8000/predict/compare \
  -H 'Content-Type: application/json' \
  -d '{"title": "Python list comprehension with condition", "top_k": 3}'
```

#### Titre 1 : tous les modèles s'accordent

`"Python list comprehension with condition"` (attendu : `python`)

| Modèle | Retenus | Top-3 (score) | Latence |
|---|---|---|---|
| minilm_linear | `python` | python 0.97 · django 0.43 · c# 0.37 | 7.7 ms |
| tfidf_linear | `python` | python 0.98 · .net 0.06 · iphone 0.05 | 43.9 ms |
| distilbert | `python` | python 0.98 · regex 0.02 · html 0.00 | 14.5 ms |
| naive | `python` | python 1.00 · c# 0.14 · php 0.13 | 0.0 ms |

À dire : le nom du tag est dans le titre, tout le monde trouve, même la règle naïve.

#### Titre 2 : `minilm_linear` bat `tfidf_linear`

`"Embed a font in a SWF"` (attendu : `apache-flex`, `actionscript-3`)

| Modèle | Retenus | Top-3 (score) | Latence |
|---|---|---|---|
| minilm_linear | `apache-flex`, `actionscript-3` | apache-flex 0.80 · actionscript-3 0.77 · html 0.59 | 7.6 ms |
| tfidf_linear | *(aucun)* | ruby 0.14 · html 0.14 · css 0.09 | 40.6 ms |
| distilbert | `css` | css 0.67 · html 0.03 · javascript 0.01 | 12.5 ms |
| naive | *(aucun)* | c# 0.14 · php 0.13 · java 0.10 | 0.0 ms |

À dire : aucun nom de tag dans le titre ; seul l'encodeur MiniLM, pré-entraîné sur beaucoup de texte, relie « SWF » à Flash/Flex. TF-IDF ne voit que des mots et fragments vus au Train.

#### Titre 3 : `tfidf_linear` bat `minilm_linear`

`"Django model foreign key to user"` (attendu : `django`, `python`)

| Modèle | Retenus | Top-3 (score) | Latence |
|---|---|---|---|
| minilm_linear | `django`, `ruby-on-rails` | django 0.97 · ruby-on-rails 0.73 · python 0.67 | 7.0 ms |
| tfidf_linear | `django` | django 1.00 · sql 0.06 · php 0.06 | 47.5 ms |
| distilbert | `django` | django 0.94 · python 0.01 · javascript 0.01 | 12.5 ms |
| naive | `django` | django 1.00 · c# 0.14 · php 0.13 | 0.0 ms |

À dire : MiniLM ajoute `ruby-on-rails` à tort (« model », « foreign key » : vocabulaire d'ORM, sémantiquement proche de Rails). C'est l'erreur « voisin corrélé » de l'analyse d'erreurs (`reports/comparison.md` §11). Aucun modèle ne retient `python`, que seul MiniLM classe en 3e position.

#### Titre 4 : `distilbert` diverge des autres

`"Send email from a web application"` (attendu, jugement humain : `php`, discutable)

| Modèle | Retenus | Top-3 (score) | Latence |
|---|---|---|---|
| minilm_linear | `java` | java 0.64 · android 0.59 · php 0.45 | 7.6 ms |
| tfidf_linear | `java`, `android` | java 0.55 · android 0.51 · php 0.18 | 42.5 ms |
| distilbert | `php` | php 0.67 · html 0.14 · javascript 0.11 | 12.9 ms |
| naive | *(aucun)* | c# 0.14 · php 0.13 · java 0.10 | 0.0 ms |

À dire : titre sans langage, donc ambigu ; les modèles « devinent » selon leurs biais du Train. DistilBERT part sur `php`, les deux modèles linéaires sur `java`. Illustration du fait que minilm_linear et distilbert prédisent des ensembles différents pour 358 questions sur 539 du Test (`reports/comparison.md` §11).

#### Titre 5 : aucun tag

`"Unit testing private methods"` (attendu : aucun tag du Top-30)

| Modèle | Retenus | Top-3 (score) | Latence |
|---|---|---|---|
| minilm_linear | *(aucun)* | java 0.54 · c# 0.50 · vb.net 0.49 | 6.9 ms |
| tfidf_linear | *(aucun)* | php 0.32 · java 0.12 · iphone 0.06 | 42.1 ms |
| distilbert | *(aucun)* | .net 0.07 · vb.net 0.02 · sql 0.02 | 13.3 ms |
| naive | *(aucun)* | c# 0.14 · php 0.13 · java 0.10 | 0.0 ms |

À dire : vraie question de programmation, mais sans langage : aucun score ne franchit le seuil de son tag. Le classement existe toujours (`top_k`), seuls les tags retenus sont vides. Lien avec la limite du Top-30 et la piste « au moins un tag » à régler sur la Val (feuille de route).

#### Modèle par défaut (`/predict`, sans préciser de modèle)

```bash
curl -s -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"title": "Embed a font in a SWF", "top_k": 3}'
```

```json
{"model":"minilm_linear","tags":[{"tag":"apache-flex","score":0.8018286824226379,"above_threshold":true},{"tag":"actionscript-3","score":0.7722012400627136,"above_threshold":true},{"tag":"html","score":0.594337522983551,"above_threshold":false}],"latency_ms":6.827916004112922}
```

À dire : le modèle par défaut vient de `configs/serving.yaml` (`default_model: minilm_linear`), pas du code.

### 2.4 Requête `/similar`

```bash
curl -s -X POST http://localhost:8000/similar \
  -H 'Content-Type: application/json' \
  -d '{"title": "Embed a font in a SWF", "k": 5}'
```

Réponse réelle (latence 5.25 ms) :

| # | post_id | Titre | Tags | Score |
|---|---|---|---|---|
| 1 | 1994748 | Flex 3: Embedding swf or image file in flex text area control | apache-flex, actionscript-3 | 0.65 |
| 2 | 2001946 | Convert SWF to PNG | php, flash, image | 0.59 |
| 3 | 1996898 | How can i use the nice ttf fonts in my website? | xhtml | 0.58 |
| 4 | 2005913 | Embedding a SWF in PowerPoint with VSTO | flash | 0.56 |
| 5 | 2004851 | Flash Dynamic TextFiled Font Issue on BOLD | flash, actionscript-3, actionscript | 0.55 |

À dire : l'index couvre les 4 609 titres, y compris hors Top-30 (d'où les tags `flash`, `xhtml`) ; sur le Test, 0.596 des 5 voisins partagent au moins un tag avec la question (`reports/similarity.json`, `tag_overlap_at_k`).

---

## 3. Les 3 chiffres clés à retenir

1. **Égalité statistique en tête : micro-F1 Test 0.621 [0.590, 0.655] pour `tfidf_linear` contre 0.616 [0.589, 0.644] pour `minilm_linear`.** Les IC95 se recouvrent ; DistilBERT est à 0.589. (`reports/metrics/tfidf_linear.json`, `minilm_linear.json`, `distilbert.json` : `classification.micro_f1`, `robustness.micro_f1_ci95` ; `reports/comparison.md` §2 et §4.)
2. **Départage par le classement : R@3 0.807 contre 0.725, P@1 0.698 contre 0.662** (minilm_linear contre tfidf_linear) : les 3 tags suggérés couvrent davantage les vrais tags. (`ranking.recall_at_3`, `ranking.precision_at_1` ; `reports/comparison.md` §8.)
3. **Latence ×7.7 : 5.55 ms contre 42.5 ms** en p50 pour 1 titre sur CPU, au prix d'un modèle ×2.2 plus gros (91.9 Mo contre 41.5 Mo). (`ops.latency_ms.single.p50`, `ops.model_size_mb` ; `reports/comparison.md` §6 et §8.)

À citer si besoin : écart Val − Test de distilbert +0.055 (val 0.644, `reports/val_metrics.json`), soit 2.4 × le bruit mesuré par M0 ; recherche de similarité tag-overlap@5 = 0.596, p50 4.63 ms (`reports/similarity.json`).

---

## 4. Questions probables du jury

**Q1. Pourquoi DistilBERT ne gagne-t-il pas ?**
Sur le Test, 0.589 de micro-F1 contre 0.621 pour M1 : il n'atteint pas l'objectif du PRD (M1 + 0,03). Pistes, non démontrées : seulement 2504 titres de Train, des titres très courts (8,1 mots en moyenne), et l'écart Val − Test le plus fort des 4 modèles (+0.055). Il coûte aussi le plus cher : 269 Mo, 811.8 s d'entraînement sur GPU Apple (3 seeds). L'EDA l'avait anticipé : « BERT ≈ baseline » est un résultat acceptable s'il est argumenté.

**Q2. Pourquoi les scores baissent-ils de la Val au Test ?**
Malédiction du gagnant : chaque modèle a été réglé sur la Val (seuils, hyperparamètres, arrêt anticipé, seed), donc son score de Val est optimiste. M0 naive, sans recherche d'hyperparamètres, a un écart de -0.023 : c'est l'ordre de grandeur du bruit entre Val et Test. Écart relatif à M0 : +0.043 pour M1, +0.062 pour M3, +0.078 pour M2. M1 reste du même ordre que ce bruit ; M3 et surtout M2 le dépassent (`reports/comparison.md` §3). Un seul tirage : ordre de grandeur, pas un test.

**Q3. Pourquoi MiniLM en production alors que TF-IDF a le meilleur micro-F1 ?**
Critère fixé dans l'ADR 0005 : on argumente sur le **Test seul**. Si les IC95 du micro-F1 se recouvrent (c'est le cas : écart 0.005), on départage par le classement lié à l'usage (P@1 0.698 contre 0.662, puis R@3 0.807 contre 0.725), puis par la latence (5.55 ms contre 42.5 ms). La taille (91.9 Mo contre 41.5 Mo) est un compromis assumé. TF-IDF reste le repli. Transparence : ce critère a été formulé après lecture du Test, sans aucun réglage ni nouvelle évaluation.

**Q4. Que signifie l'IC95, et pourquoi M1 et M3 sont-ils à égalité ?**
Intervalle de confiance à 95 % du micro-F1, obtenu par bootstrap : on retire 1000 fois les 539 questions du Test avec remise et on garde les percentiles. Il mesure l'incertitude due à la taille du Test. M1 [0.590, 0.655] et M3 [0.589, 0.644] se recouvrent largement, l'écart de 0.005 est bien plus petit que leur largeur. Limite assumée : un recouvrement n'est pas un test ; un bootstrap apparié serait plus juste (feuille de route).

**Q5. Comment passer en production réelle ?**
Feuille de route du README. MVP : anonymiser les logs (les titres sont journalisés en clair), arrêt avec code 0, règle « au moins un tag » réglée sur la Val. Prod : model registry MLflow, monitoring de la latence et de la dérive, boucle de feedback des tags corrigés, ONNX / INT8, plus de tags et le corps des questions, déploiement géré (Cloud Run ou Kubernetes), A/B test de minilm_linear contre tfidf_linear sur le taux d'acceptation, bootstrap apparié et données plus récentes.

**Q6. Quelles sont les limites du dataset ?**
Questions de 2009 (`iphone`, `apache-flex`, `actionscript-3`), en anglais seul. Titres seuls, sans le corps. Top-30 seulement : 1 036 questions sur 4 609 n'ont aucun de ces tags et sont exclues de l'entraînement et de l'évaluation. Petit Test (539 questions), d'où des IC95 larges. P@3 plafonnée à 0.443 sur ce Test, car une question porte en moyenne 1.343 labels (`reports/comparison.md` §7).

**Q7. Quel a été le rôle des agents IA, et quelles garanties de qualité ?**
Une équipe d'agents Claude Code (architecte, développeur, testeur, relecteur…) a produit le code ; les décisions (Test figé, budget DistilBERT, critère de prod) et chaque merge sont humains. Garanties : tests unitaires et d'intégration, CI à 4 jobs dont un test de non-régression de M1, revue indépendante (y compris depuis un clone propre), et un test qui vérifie que les blocs du README sont identiques au rapport généré. Résultat concret : 7 bugs réels attrapés (ex. `.gitignore` qui excluait `src/stacktagger/models/`, `float64` non géré sur MPS), chacun corrigé avec un test.

**Q8. Comment les fuites de données ont-elles été évitées ?**
Un seul split (`data/processed/splits.json`), fait au niveau `post_id`, donc une question n'est jamais à la fois en Train et en Test, et il est partagé par les 4 modèles (ADR 0002). Seuils, hyperparamètres et arrêt anticipé sont réglés sur la Val uniquement. Les métriques de qualité du Test ont été figées dès la première évaluation ; la seconde passe de `make evaluate` a redonné exactement les mêmes, et l'analyse d'erreurs recalcule les micro-F1 et vérifie qu'ils sont identiques pour 4 modèles sur 4.

---

## 5. Plan B si la démo live échoue

1. **Relancer la stack** (2 minutes max, sinon passer au point 2) :

   ```bash
   make docker-down && make docker      # = docker compose down, puis docker compose up --build
   curl -s http://localhost:8000/health
   ```

   Sans Docker : `make serve` (API :8000) dans un terminal, `make app` (démo :8501) dans un second.
2. **Captures de la démo** : `docs/img/demo-tags.png`, `docs/img/demo-similaires.png`, `docs/img/demo-comparaison.png` (aussi visibles dans le README sur GitHub).
3. **Sorties curl** : montrer les tableaux de la section 2.3 et 2.4 de ce document, qui sont les réponses réelles de l'API.
4. **Rapport** : `reports/comparison.md` et ses figures (`reports/figures/comparison_f1_bars.png`, `comparison_quality_latency.png`), versionnés, lisibles sans rien lancer.
