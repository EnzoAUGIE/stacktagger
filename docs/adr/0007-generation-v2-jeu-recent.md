# Génération v2 (jeu récent) contre v1 : décision pour la mise en production

> **Accepté : v2.** Les mesures ci-dessous ont été présentées sans recommandation, puis Enzo a retenu v2 (section « Décision »). À la date de cette décision, aucun `render.yaml`, aucune publication Hub, aucun zip ni export ONNX v2 n'ont été produits : ces étapes sont lancées par Enzo.

T27 a mesuré la dérive des modèles v1 sur les questions récentes (`reports/drift_recent.json`). T28 a entraîné une génération v2 avec les mêmes hyperparamètres, sur un Train élargi aux questions récentes, et ouvert une seule fois le test récent v2. Les deux générations sont comparées sur **les mêmes questions** de ce test. Le critère de l'ADR 0005 s'applique tel quel : Test seul, IC95, puis P@1 et R@3, puis latence.

## Protocole

- Split v2 (`reports/v2/split_v2.json`, seed 42, 70/15/15) : Train 2504 historiques + 1613 récentes étiquetées + 1183 négatives ; Val 530 + 349 + 253 ; Test 348 récentes étiquetées + 254 négatives, aucune question historique. <!-- source: reports/v2/split_v2.json#composition -->
- Les **négatifs** sont des questions récentes sans aucun tag du Top-30 (ensemble d'étiquettes vide), réparties séparément des étiquetées. Les seuils par tag sont réglés sur Val v2, négatifs compris (ADR 0004).
- Les métriques du test récent portent sur ses 348 **questions étiquetées**. Les 254 négatifs du test ne servent qu'au taux de faux positifs hors espace. Aucun micro-F1 mêlant les deux n'est publié.
- Les modèles v1 sont réévalués sur ces mêmes questions, dans la même ouverture unique (`reports/v2/metrics/<modèle>_v1_on_test_recent.json`) : ce recalcul ne sert à aucun choix.
- Mention V1, mot pour mot : « Les questions du test récent v2, étiquetées et négatives, ont été évaluées par les modèles v1 lors de T27 (mesure de dérive, agrégats sur l'ensemble du jeu récent seulement). L'inclusion des négatifs a été décidée après lecture du taux agrégé de faux positifs hors espace de T27 ; aucun autre choix v2 (split, hyperparamètres, seuils, seed) n'a été réglé sur ces chiffres. » <!-- source: reports/v2/comparison.md#8 -->

## Résultats sur le test récent v2 (questions étiquetées, n = 348)

<!-- source: reports/v2/metrics/<modèle>.json et <modèle>_v1_on_test_recent.json (split test_recent) -->
| Modèle | micro-F1 v1 [IC95] | micro-F1 v2 [IC95] | écart v2 − v1 | P@1 v1 → v2 | R@3 v1 → v2 |
|---|---|---|---|---|---|
| naive | 0.386 [0.335 ; 0.441] | 0.386 [0.335 ; 0.441] | +0.000 | 0.325 → 0.445 | 0.394 → 0.554 |
| tfidf_linear | 0.427 [0.381 ; 0.475] | 0.559 [0.513 ; 0.606] | +0.132 | 0.454 → 0.626 | 0.564 → 0.750 |
| minilm_linear | 0.531 [0.489 ; 0.572] | 0.610 [0.568 ; 0.651] | +0.078 | 0.583 → 0.644 | 0.740 → 0.792 |
| distilbert | 0.458 [0.414 ; 0.504] | 0.611 [0.565 ; 0.657] | +0.153 | 0.503 → 0.615 | 0.584 → 0.717 |

Les prédictions de `naive` sont identiques entre v1 et v2 : sa décision ne dépend que de la règle de mots-clés, et les seuils réglés sur chaque Val, bien que différents (par exemple `c#` 0.10 en v2 contre 0.15 en v1, `reports/v2/metrics/naive.json#thresholds` et `naive_v1_on_test_recent.json#thresholds`), donnent les mêmes ensembles prédits, d'où des micro-F1 et IC95 identiques. Seul le classement (P@1, R@3) change avec les priors. Les IC95 de `minilm_linear` se recouvrent entre générations ; ceux de `tfidf_linear` et `distilbert` ne se recouvrent pas.

Macro-F1 en deux lectures. Sur 30 labels, un label absent du test compte 0 ; sur les labels présents, il est ignoré. Le nombre de labels présents dépend de la population : sur tout le jeu récent (T27), 28 labels sur 30 sont présents (`reports/drift_recent.json#models.<m>.recent.n_present_labels`) ; sur les 348 questions étiquetées du test récent v2, 27 le sont (`reports/v2/metrics/<m>.json#extra.n_present_labels`). Le tableau ci-dessous utilise les 27 du test récent v2. <!-- source: reports/v2/metrics/<modèle>.json#classification.macro_f1 et #extra.macro_f1_present_labels -->

| Modèle | macro-F1 sur les 30 labels, v1 → v2 | macro-F1 sur les labels présents (27, test récent v2), v1 → v2 |
|---|---|---|
| naive | 0.408 → 0.408 | 0.454 → 0.454 |
| tfidf_linear | 0.393 → 0.460 | 0.437 → 0.511 |
| minilm_linear | 0.440 → 0.464 | 0.489 → 0.515 |
| distilbert | 0.414 → 0.456 | 0.460 → 0.507 |

## Faux positifs hors espace (négatifs du test, n = 254)

Les mêmes 254 questions pour v1 et v2 (empreinte `2f8e3eec20efc57d2043bb1ca02ef433e5c9bbb50b92732400540854f7b42dea`). Une prédiction non vide y est un faux positif. <!-- source: reports/v2/metrics/<modèle>.json#extra.out_of_space_test -->

| Modèle | Taux v1 [IC95] | Taux v2 [IC95] | écart v2 − v1 (points) |
|---|---|---|---|
| naive | 0.043 [0.020 ; 0.067] | 0.043 [0.020 ; 0.067] | +0.0 |
| tfidf_linear | 0.299 [0.244 ; 0.354] | 0.260 [0.209 ; 0.315] | -3.9 |
| minilm_linear | 0.402 [0.343 ; 0.461] | 0.307 [0.252 ; 0.362] | -9.4 |
| distilbert | 0.563 [0.500 ; 0.626] | 0.217 [0.165 ; 0.264] | -34.6 |

Le taux agrégé de T27 (v1, tout le jeu récent) n'est pas comparable à ces taux : autre population. Les 254 négatifs donnent des IC95 larges.

## Test v1 (informatif, déjà consulté)

Ce Test a déjà servi à l'évaluation de v1. Le score de v2 n'y est qu'un contrôle de non-régression, jamais un argument de choix. <!-- source: reports/v2/metrics/<modèle>_test_v1.json et reports/metrics/<modèle>.json -->

| Modèle | micro-F1 v1 [IC95] | micro-F1 v2 [IC95] | écart v2 − v1 | Statut |
|---|---|---|---|---|
| naive | 0.548 [0.512 ; 0.585] | 0.548 [0.512 ; 0.585] | +0.000 | informatif, déjà consulté |
| tfidf_linear | 0.621 [0.590 ; 0.655] | 0.627 [0.595 ; 0.661] | +0.006 | informatif, déjà consulté |
| minilm_linear | 0.616 [0.589 ; 0.644] | 0.597 [0.570 ; 0.625] | -0.019 | informatif, déjà consulté |
| distilbert | 0.589 [0.555 ; 0.625] | 0.602 [0.569 ; 0.637] | +0.013 | informatif, déjà consulté |

## Seuil de dérive X

- **X v1 = 4 points** de micro-F1 (`configs/config.yaml`, `drift.max_micro_f1_drop_points`), validé par Enzo. <!-- source: configs/config.yaml -->
- **X v2 recalculé** avec la méthode de T27 appliquée aux IC v2 de `minilm_linear` : X = ceil(100 × √(h_ref² + h_récent²)), où h_ref = 0.0279 (IC95 de v2 sur le Test v1) et h_récent = 0.0415 (IC95 de v2 sur le test récent). Résultat : **X v2 = 5 points**. <!-- source: reports/v2/comparison.md#7 (bloc guard-v2) -->
- Baisse observée de v2 (Test v1 − test récent) : -1.31 points, donc dans X v2. Pour v1, la baisse mesurée en T27 sur tout le jeu récent était de 8.72 points. <!-- source: reports/drift_recent.json -->
- v2 étant retenue, `drift.guarded_generation` vaut `v2` et X vaut 5 dans `configs/config.yaml`. <!-- source: configs/config.yaml -->

## Taille, latence et mémoire pour Render (512 Mo)

<!-- source: reports/v2/metrics/<modèle>.json#ops et reports/metrics/<modèle>.json#ops -->
| Modèle | Taille v1 (Mo) | Taille v2 (Mo) | Latence p50, 1 titre, v2 (ms) | Entraînement v2 (s, device) |
|---|---|---|---|---|
| naive | 0.0 | 0.0 | 0.03 | 0.0 (cpu) |
| tfidf_linear | 41.5 | 90.4 | 42.42 | 5.0 (cpu) |
| minilm_linear | 91.9 | 91.9 | 5.72 | 6.5 (mps:0) |
| distilbert | 268.9 | 268.9 | 11.18 | 1887.7 (mps) |

- Le dossier `models/minilm_linear/` de v1 pèse 205.1 Mo (ONNX inclus, T26), valeur de `reports/v2/metrics/minilm_linear_v1_on_test_recent.json#ops.model_size_mb` ; le tableau cite 91.9 Mo, valeur de `reports/metrics/minilm_linear.json#ops`.
- Render sert `minilm_linear` et `naive` (ADR 0006). En v2, la taille de `minilm_linear` reste de 91.9 Mo (v1 : 91.9 Mo) : l'encodeur figé est le même, seule la tête linéaire change. `naive` reste négligeable (0.006 Mo).
- **Non mesuré en v2** : la mémoire sous `--memory=512m --cpus=0.1` et la Parité ONNX. Les mesures de l'ADR 0006 (`memory.peak` de 409.0 à 412.0 MiB sur 3 passages) valent pour la génération v1. <!-- source: reports/render_local.json#passes --> Avant un déploiement v2, ces mesures sont à rejouer.
- `tfidf_linear` passe de 41.5 à 90.4 Mo, mais il n'est pas servi sur Render. `distilbert` (268.9 Mo, torch) ne l'est pas non plus.

## Ce que les chiffres montrent, et ne montrent pas

- Sur le test récent, v2 a un micro-F1 plus élevé que v1 pour les trois modèles entraînés ; l'IC95 de `minilm_linear` se recouvre entre générations, d'où l'application du critère de l'ADR 0005 (P@1 et R@3 en faveur de v2, latence en faveur de v1 par 0.03 ms). <!-- source: reports/v2/comparison.md#9 -->
- Sur le Test v1, qui n'est qu'informatif, `minilm_linear` v2 est sous v1 (-0.019), avec des IC95 qui se recouvrent.
- Le test récent ne contient aucune question historique : v2 n'est mesurée sur l'ancienne distribution que par le Test v1 déjà consulté.
- Les négatifs sont tous récents : un raccourci de style appris par v2 (« formulation récente, donc aucun tag ») n'est pas mesurable avec ce protocole.
- Le test récent est petit (348 étiquetées, 254 négatifs) : les IC95 sont larges.

## Options

- **Garder v1** : aucun changement, la dérive de T27 reste ouverte ; `drift-watch` sera rouge chaque nuit tant que v1 est gardée, car la baisse de 8.72 points de `minilm_linear` dépasse X = 4 (`reports/drift_recent.json#models.minilm_linear.delta.drop_points`, `configs/config.yaml`).
- **Basculer en v2** : `STACKTAGGER_CONFIG` vers `configs/config_v2.yaml` (`deploy/render/serving.yaml` reste inchangé), `drift.guarded_generation`, X, publication Hub v2, `render.yaml`, export ONNX et Parité, nouvelles mesures de mémoire.
- **Autre combinaison** (par exemple v2 pour un seul modèle) : à préciser par Enzo.

## Décision

**Décision : Accepté : v2.** `minilm_linear` v2 est servi sur Render ; `naive` reste inchangé (ses prédictions sont identiques entre v1 et v2).

Justification, avec les chiffres des sections ci-dessus :

- **Gain sur le test récent.** Micro-F1 de `minilm_linear` : 0.531 → 0.610. Taux de faux positifs hors vocabulaire : 40,2 % → 30,7 %.
- **Perte limitée sur l'ancien test**, qui n'est qu'informatif et déjà consulté : 0.616 → 0.597.
- **Gain non prouvé à 95 %.** Les IC95 de `minilm_linear` se recouvrent entre v1 et v2 sur 348 questions. La décision est assumée au vu de la cohérence entre modèles (les trois modèles entraînés gagnent sur le test récent) et de la baisse des faux positifs hors vocabulaire.
- **Risque mémoire et ONNX jugé faible, à vérifier.** L'encodeur est figé : seule la tête linéaire change, donc la taille reste de 91.9 Mo. La mémoire sous `--memory=512m --cpus=0.1` et la Parité ONNX sur Val v2 ne sont pas mesurées en v2 : elles sont à rejouer avant le déploiement (section « Taille, latence et mémoire »).

Suites, lancées par Enzo : export ONNX et Parité v2, publication Hub, patch Render (`deploy/render/render_v2.patch`). Le seuil de dérive suit la génération gardée : X = 5 points pour v2 (X = 4 pour v1).
