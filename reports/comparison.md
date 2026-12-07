# Rapport comparatif des modèles

> Généré par `make report` (`python -m stacktagger.report`) à partir des seuls JSON produits par le code. Ne pas éditer à la main : chaque chiffre et chaque comparaison sont recalculés à chaque génération.

Sources :

- `reports/metrics/distilbert.json` (Test) : généré le 2026-12-07T13:37:09Z, commit `0145e9b`
- `reports/metrics/minilm_linear.json` (Test) : généré le 2026-12-07T13:37:03Z, commit `0145e9b`
- `reports/metrics/naive.json` (Test) : généré le 2026-12-07T13:36:51Z, commit `0145e9b`
- `reports/metrics/tfidf_linear.json` (Test) : généré le 2026-12-07T13:36:51Z, commit `0145e9b`
- `reports/val_metrics.json` : généré le 2026-12-07T16:00:14Z
- `reports/similarity.json` : généré le 2026-12-07T13:36:42Z
- `reports/error_analysis.json` : généré le 2026-12-07T18:02:41Z
- `reports/distilbert_experiments.json` : généré le 2026-12-07T17:24:19Z
- `models/distilbert/history.json` (local, gitignoré) : présent
- `data/processed/` (local, gitignoré) : présent

## 1. Données du split

| n_train | n_val | n_test | labels par question (Test) |
|---|---|---|---|
| 2504 | 530 | 539 | 1.343 |

Un seul split au niveau `post_id`, partagé par tous les modèles.

## 2. Résultats sur le Test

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

![micro-F1 et macro-F1 Test, IC95](figures/comparison_f1_bars.png)

## 3. Val vs Test : malédiction du gagnant

<!-- BEGIN:val-test -->
| Modèle | micro-F1 Val | micro-F1 Test | écart (Val − Test) | écart relatif à M0 |
|---|---|---|---|---|
| M0 naive | 0.525 | 0.548 | -0.023 | +0.000 |
| M1 tfidf_linear | 0.640 | 0.621 | +0.020 | +0.043 |
| M3 minilm_linear | 0.654 | 0.616 | +0.038 | +0.062 |
| M2 distilbert | 0.644 | 0.589 | +0.055 | +0.078 |
| M2 distilbert (moyenne des 3 seeds ± std) | 0.641 ± 0.003 | 0.589 | +0.051 | +0.075 |

Écart positif : le modèle est moins bon sur le Test que sur le Val. Écart relatif à M0 = écart du modèle − écart de naive. La Val a servi au réglage (seuils, hyperparamètres, arrêt anticipé) : elle n'est pas un argument de comparaison. Écarts calculés sur les valeurs non arrondies des JSON : soustraire les valeurs affichées peut donner une unité de différence sur la dernière décimale.

M0 naive ne fait aucune recherche d'hyperparamètres (seuls ses seuils par tag sont réglés sur Val, comme pour les 4 modèles) : son écart de -0.023 (meilleur sur le Test que sur le Val) donne l'ordre de grandeur du bruit d'échantillonnage entre Val et Test, soit |écart M0| = 0.023.

- M1 tfidf_linear : écart +0.020, soit 0.8 × |écart M0| : reste du même ordre que cette variation.
- M3 minilm_linear : écart +0.038, soit 1.7 × |écart M0| : dépasse cette variation.
- M2 distilbert : écart +0.055, soit 2.4 × |écart M0| : dépasse cette variation.

La baisse de M1 tfidf_linear reste du même ordre que cette variation, alors que celles de M3 minilm_linear et surtout M2 distilbert la dépassent.

Règle appliquée : un écart « dépasse » le bruit quand il est strictement supérieur à |écart M0|. Un seul tirage Val/Test : c'est un ordre de grandeur, pas un test.

Choix faits sur Val, en plus des seuils par tag (nombre de configurations comparées) : M0 naive : 1 configuration (aucune recherche) ; M2 distilbert : 3 configurations × 3 seeds ([issue #8](https://github.com/EnzoAUGIE/stacktagger/issues/8)), epoch retenue par l'arrêt anticipé sur Val, soit 46 epochs évaluées pour la configuration retenue, puis choix de la meilleure seed ; M3 minilm_linear : 4 configurations (4 C) ; M1 tfidf_linear : 10 configurations (2 classifiers × 5 C).

**Attention :** l'ordre des écarts (M0 naive < M1 tfidf_linear < M3 minilm_linear < M2 distilbert) ne suit pas l'ordre du nombre de configurations comparées sur Val (M0 naive < M2 distilbert < M3 minilm_linear < M1 tfidf_linear). Le nombre de choix faits sur Val n'explique donc pas seul l'ordre des écarts. Ce constat tient même en écartant M2 distilbert, dont le décompte en configurations sous-estime les choix faits sur Val (il choisit aussi l'epoch et la seed).
<!-- END:val-test -->

## 4. Significativité

Recouvrement des IC95 bootstrap du micro-F1 Test (oui = les intervalles se recouvrent) :

|  | M1 tfidf_linear | M3 minilm_linear | M2 distilbert | M0 naive |
|---|---|---|---|---|
| M1 tfidf_linear | — | oui | oui | non |
| M3 minilm_linear | oui | — | oui | non |
| M2 distilbert | oui | oui | — | oui |
| M0 naive | non | non | oui | — |

Les IC95 de M3 minilm_linear et de M1 tfidf_linear se recouvrent.

Un recouvrement d'IC95 n'est pas un test statistique (piste d'amélioration : bootstrap apparié, qui rééchantillonne les mêmes questions pour les deux modèles).

## 5. F1 par tag

![F1 Test par tag et par modèle](figures/comparison_per_tag_f1.png)

| Modèle | Meilleur tag (F1) | Pire tag (F1) |
|---|---|---|
| M1 tfidf_linear | `regex` (0.900) | `database` (0.125) |
| M3 minilm_linear | `regex` (0.875) | `ajax` (0.273) |
| M2 distilbert | `jquery` (0.807) | `database` (0.182) |
| M0 naive | `wpf` (0.818) | `actionscript-3` (0.000) |

## 6. Qualité vs latence

![micro-F1 Test en fonction de la latence p50 (échelle log)](figures/comparison_quality_latency.png)

Latence p50 sur 1 titre de M3 minilm_linear (5.55 ms) comparée aux autres modèles :

- M3 minilm_linear est 7.7 fois plus rapide que M1 tfidf_linear (42.5 ms).
- M3 minilm_linear est 2.0 fois plus rapide que M2 distilbert (11 ms).
- M3 minilm_linear est 306.8 fois plus lent que M0 naive (0.0181 ms).

## 7. Plafond de P@3

Une question du Test porte en moyenne 1.343 labels. P@3 divise toujours par 3 : même un classement parfait ne dépasse pas mean(min(|vrais|, 3)) / 3 = **0.443** sur ce Test.

| Modèle | P@3 | P@3 / plafond |
|---|---|---|
| M1 tfidf_linear | 0.317 | 0.714 |
| M3 minilm_linear | 0.353 | 0.796 |
| M2 distilbert | 0.320 | 0.722 |
| M0 naive | 0.250 | 0.565 |

## 8. Recommandation

<!-- BEGIN:recommendation -->
**Production : `minilm_linear` ; repli : `tfidf_linear`** (noms lus dans `configs/serving.yaml`). Le critère de recommandation est consigné dans l'ADR 0005 (`docs/adr/`). Les métriques Val ont servi au réglage et ne sont pas un argument : tout ce qui suit porte sur le Test.

| Métrique (Test) | minilm_linear | tfidf_linear | écart (minilm_linear − tfidf_linear) | avantage |
|---|---|---|---|---|
| micro-F1 | 0.616 | 0.621 | -0.005 | tfidf_linear |
| macro-F1 | 0.601 | 0.613 | -0.011 | tfidf_linear |
| P@1 | 0.698 | 0.662 | +0.035 | minilm_linear |
| P@3 | 0.353 | 0.317 | +0.036 | minilm_linear |
| R@3 | 0.807 | 0.725 | +0.081 | minilm_linear |
| LRAP | 0.768 | 0.714 | +0.054 | minilm_linear |
| Latence p50 1 titre (ms) | 5.55 | 42.5 | -37 | minilm_linear |
| Taille (Mo) | 91.9 | 41.5 | +50.4 | tfidf_linear |

Écarts calculés sur les valeurs non arrondies des JSON : soustraire les valeurs affichées peut donner une unité de différence sur la dernière décimale.

Argumentaire :

- (a) Qualité : micro-F1 Test statistiquement à égalité, les IC95 se recouvrent ([0.589, 0.644] pour minilm_linear, [0.590, 0.655] pour tfidf_linear) ; sur le micro-F1, tfidf_linear est légèrement devant (0.621 contre 0.616, écart 0.005).
- (b) Départage par les métriques de classement, qui correspondent à l'usage produit (suggérer 3 tags) : P@1 0.698 contre 0.662 ; R@3 0.807 contre 0.725 (minilm_linear contre tfidf_linear). Avantage minilm_linear.
- (c) Latence : minilm_linear est ×7.7 plus rapide (p50 sur 1 titre : 5.55 ms pour minilm_linear, 42.5 ms pour tfidf_linear). Cause structurelle : la tête de tfidf_linear (classifieur retenu `linear_svc_calibrated`, `models/tfidf_linear/search_results.json`) contient, pour chacun des 30 tags, un `CalibratedClassifierCV` (un classifieur calibré par pli de validation croisée), tous évalués séquentiellement à chaque appel ; `n_jobs` n'agit que sur l'ajustement (`fit`), pas sur la prédiction. Le départage repose d'abord sur le classement (b), la latence ne vient qu'ensuite.
- (d) Compromis assumé : minilm_linear est ×2.2 plus volumineux (91.9 Mo contre 41.5 Mo, dont 91.8 Mo pour l'encodeur pré-entraîné embarqué (`models/minilm_linear/encoder/`)).

Conclusion : à qualité Test statistiquement équivalente, minilm_linear est préféré pour son classement et sa latence, au prix de sa taille ; tfidf_linear reste le repli.
<!-- END:recommendation -->

## 9. DistilBERT : entraînement

Configuration retenue (`configs/config.yaml`, `models.distilbert`) : `pretrained` = distilbert-base-uncased, `max_length` = 48, `learning_rate` = 5e-05, `batch_size` = 32, `max_epochs` = 25, `early_stopping_patience` = 3, `use_pos_weight` = False, `seeds` = [42, 43, 44].

| Seed | Meilleure epoch | micro-F1 Val |
|---|---|---|
| 42 | 10 | 0.640 |
| 43 | 19 | 0.644 |
| 44 | 8 | 0.638 |

Moyenne ± écart-type (d'échantillon) : 0.641 ± 0.003. Le modèle servi est la meilleure seed (seed 43, 0.644 sur Val).

![perte d'entraînement et micro-F1 Val par epoch, une courbe par seed](figures/distilbert_training_curves.png)

Configurations essayées (micro-F1 Val sur 3 seeds), tirées de l'[issue #8](https://github.com/EnzoAUGIE/stacktagger/issues/8#issuecomment-7481070048) par `make experiments-summary` :

| Configuration | Moyenne ± std | Meilleure seed | Durée (s) |
|---|---|---|---|
| 10 epochs, lr 5e-5 | 0.6251 ± 0.0060 | 0.6299 | 524 |
| **25 epochs, patience 3, lr 5e-5** (retenue) | 0.6406 ± 0.0034 | 0.6442 | 812 |
| 25 epochs, lr 1e-4, pos_weight | 0.6391 ± 0.0102 | 0.6500 | 950 |

- Critère, cité depuis l'issue : « critère fixé à l'avance : la moyenne. » (moyenne des 3 seeds, pas la meilleure seed).
- La configuration retenue a la meilleure moyenne (0.6406).
- La meilleure seed isolée (0.6500, 25 epochs, lr 1e-4, pos_weight) appartient à une configuration non retenue : ce n'est pas le critère.

## 10. Recherche de questions similaires

Index de 4609 titres encodés par `sentence-transformers/all-MiniLM-L6-v2`. Sur les 539 questions du test, tag-overlap@5 = **0.596** (part des 5 voisins qui partagent au moins un tag avec la question) ; latence par requête p50 4.63 ms, p95 5.72 ms.

## 11. Analyse d'erreurs

<!-- BEGIN:error-analysis -->
- Prédictions vides : naive ne propose aucun tag pour 48.1 % des questions du Test, distilbert pour 11.5 %. Toutes les questions du Test portent au moins un tag du Top-30 : chaque prédiction vide est donc un oubli. Sur ces questions, prendre le 1er tag du classement donnerait un tag juste dans 21.0 % des cas pour distilbert (15.1 % pour naive). À retenir : une règle « au moins un tag » récupérerait une partie de ces oublis, mais elle doit être réglée sur Val, pour tous les modèles (ADR 0004, feuille de route).
- minilm_linear et distilbert prédisent des ensembles de tags différents pour 358 questions sur 539. Ensemble exact : les deux justes sur 109, seulement minilm_linear sur 55, seulement distilbert sur 106, aucun des deux sur 269 (exactitude de l'ensemble : 30.4 % pour minilm_linear, 39.9 % pour distilbert). Une question est « juste » quand l'ensemble de tags prédit est exactement l'ensemble vrai. distilbert a la meilleure exactitude de l'ensemble malgré un micro-F1 Test plus bas (0.589 contre 0.616) : il trouve plus souvent tous les tags d'une question sans en ajouter, tandis que minilm_linear a un meilleur F1 sur l'ensemble des paires (question, tag) mais se trompe plus souvent d'au moins un tag par question. À retenir : le classement des modèles dépend de la métrique ; pour suggérer des tags que l'utilisateur valide un par un, micro-F1 et classement priment sur l'ensemble exact.
- « A pris pour B » : sur une même question, le tag A est vrai mais non prédit, et le tag B, du même groupe de tags corrélés, est prédit à tort. Confusion de ce type la plus fréquente : minilm_linear prend « php » pour « sql » sur 6 questions (8.5 % du support de « php »). Sur l'ensemble des groupes corrélés, ces confusions concernent 30 cas pour minilm_linear et 12 pour naive. À retenir : une partie des erreurs consiste à remplacer un tag par un voisin plutôt qu'à se tromper de sujet ; un titre court départage mal ces voisins (piste : le corps des questions, feuille de route).
- Dans le Top-30, la corrélation de Spearman entre la fréquence d'un tag dans le Train et son F1 Test vaut au plus 0.21 en valeur absolue (minilm_linear) ; elle est comprise entre 0.03 et 0.06 pour les autres modèles. Aucune de ces corrélations n'est significative au seuil de 5 % (p ≥ 0.26, n = 30 tags). À retenir : rien n'indique ici que la fréquence d'un tag dans le Train explique ses erreurs ; avec si peu de tags, c'est une absence de preuve, pas la preuve d'une absence d'effet.
- Les n-grammes de caractères représentent en moyenne 51.7 % des 20 features de plus fort poids de tfidf_linear par tag (exemples : c# → 'c:c#', .net → 'c: .n', asp.net → 'c:asp'). À retenir : une bonne part des signaux de tfidf_linear sont des fragments de mots, dont certains (comme ceux de c# ou .net) n'existent que parce que le prétraitement conserve # + . -.

Contrôle : micro-F1 recalculés depuis les modèles sauvegardés identiques aux rapports de Test pour 4 modèles sur 4 (539 questions, lecture seule, aucun réglage).
<!-- END:error-analysis -->

Enseignements rédigés par le code du notebook [`notebooks/02_error_analysis.ipynb`](../notebooks/02_error_analysis.ipynb) (`make error-analysis`).

![error_confusions.png](figures/error_confusions.png)
![error_per_tag_f1_vs_frequency.png](figures/error_per_tag_f1_vs_frequency.png)
![error_divergence_minilm_distilbert.png](figures/error_divergence_minilm_distilbert.png)
![error_empty_predictions.png](figures/error_empty_predictions.png)

## 12. Précisions de mesure

- Latence : 5 appels de chauffe puis 100 appels mesurés, sur 1 titre et sur un batch de 32 titres, device `cpu`.
- IC95 : bootstrap percentile du micro-F1 (1000 tirages des questions du Test, confiance 0.95).
- Taille : somme des fichiers de `models/<modèle>/` en octets / 1e6 (pour un modèle à encodeur pré-entraîné, l'encodeur embarqué est compris).
- Temps d'entraînement : distilbert = total des 3 seeds ; minilm_linear = la tête seule quand le cache d'embeddings existait (sinon l'encodage est inclus). Devices bruts d'entraînement : distilbert `mps`, minilm_linear `mps:0`, naive `cpu`, tfidf_linear `cpu`.
- Test : aucun réglage n'a suivi l'évaluation par `make evaluate` ; une nouvelle passe ne peut changer que les mesures d'exploitation (taille, latences, durée d'entraînement), pas les métriques de qualité.
