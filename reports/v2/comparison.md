# Rapport comparatif v1 / v2

> Généré par `make report-v2` (`python -m stacktagger.report_v2`) à partir des seuls JSON produits par le code. Ne pas éditer à la main. Les métriques du test récent portent sur ses **questions étiquetées** ; les Négatifs du test ne servent qu'au taux de faux positifs hors espace. Aucun « micro-F1 global » mêlant les deux n'est publié.

Sources :

- `reports/v2/metrics/naive*.json` : généré le 2026-12-18T11:43:12Z, commit `d02820f`
- `reports/v2/metrics/tfidf_linear*.json` : généré le 2026-12-18T11:43:12Z, commit `d02820f`
- `reports/v2/metrics/minilm_linear*.json` : généré le 2026-12-18T11:43:41Z, commit `d02820f`
- `reports/v2/metrics/distilbert*.json` : généré le 2026-12-18T11:43:59Z, commit `d02820f`
- `reports/v2/val_metrics.json`, `reports/v2/split_v2.json`, `reports/drift_recent.json` (agrégat T27), `reports/metrics/*.json` (Test v1), `configs/serving.yaml` (modèle de production : `minilm_linear`)

## 1. Split v2

<!-- BEGIN:split-v2 -->
| Part | Historique | Récent étiqueté | Négatif | Total |
|---|---|---|---|---|
| train | 2504 | 1613 | 1183 | 5300 |
| val | 530 | 349 | 253 | 1132 |
| test | 0 | 348 | 254 | 602 |
| total | 3034 | 2310 | 1690 | 7034 |

Seed 42, ratios {'test': 0.15, 'train': 0.7, 'val': 0.15}. Méthodes :

- historical : split v1 (data/processed/splits.json), inchangé
- recent_labelled : stratified_split (stratification itérative multi-label, 2 étapes, seed)
- recent_negative : random_split (ShuffleSplit en 2 étapes, seed), séparé du split stratifié des étiquetées
<!-- END:split-v2 -->

## 2. Validation v2

<!-- BEGIN:val-v2 -->
Val sert au réglage (seuils par tag, arrêt anticipé, seed) : ces chiffres ne sont pas un argument de comparaison. Le micro-F1 de la Val mixte (étiquetées et Négatifs) est l'objectif de réglage ; les autres colonnes la ventilent.

| Modèle | micro-F1 Val mixte (objectif de réglage) | micro-F1 Val étiquetées | Taux de faux positifs hors espace (Val) |
|---|---|---|---|
| naive | 0.486 | 0.489 (n = 879) | 0.036 (n = 253) |
| tfidf_linear | 0.601 | 0.618 (n = 879) | 0.202 (n = 253) |
| minilm_linear | 0.604 | 0.625 (n = 879) | 0.261 (n = 253) |
| distilbert | 0.629 | 0.647 (n = 879) | 0.194 (n = 253) |
<!-- END:val-v2 -->

## 3. Test récent (questions étiquetées)

<!-- BEGIN:test-recent -->
Questions étiquetées du test récent : n = 348. Mêmes questions pour v1 et v2.

| Modèle | micro-F1 v1 [IC95] | micro-F1 v2 [IC95] | écart v2 − v1 | IC95 recouverts |
|---|---|---|---|---|
| naive | 0.386 [0.335 ; 0.441] | 0.386 [0.335 ; 0.441] | +0.000 | oui |
| tfidf_linear | 0.427 [0.381 ; 0.475] | 0.559 [0.513 ; 0.606] | +0.132 | non |
| minilm_linear | 0.531 [0.489 ; 0.572] | 0.610 [0.568 ; 0.651] | +0.078 | oui |
| distilbert | 0.458 [0.414 ; 0.504] | 0.611 [0.565 ; 0.657] | +0.153 | non |

Autres métriques (v1 → v2). Le macro-F1 est donné en deux lectures : sur les 30 labels (un label absent du test compte 0) et sur les labels présents dans le test.

| Modèle | macro-F1 (30 labels) | macro-F1 (labels présents) | P@1 | R@3 |
|---|---|---|---|---|
| naive | 0.408 → 0.408 | 0.454 → 0.454 (27 labels) | 0.325 → 0.445 | 0.394 → 0.554 |
| tfidf_linear | 0.393 → 0.460 | 0.437 → 0.511 (27 labels) | 0.454 → 0.626 | 0.564 → 0.750 |
| minilm_linear | 0.440 → 0.464 | 0.489 → 0.515 (27 labels) | 0.583 → 0.644 | 0.740 → 0.792 |
| distilbert | 0.414 → 0.456 | 0.460 → 0.507 (27 labels) | 0.503 → 0.615 | 0.584 → 0.717 |
<!-- END:test-recent -->

![micro-F1 v1 / v2](figures/v2_micro_f1_ci.png)

![F1 par tag, v2 − v1](figures/v2_per_tag_f1_delta.png)

## 4. Test v1 (informatif, déjà consulté)

<!-- BEGIN:test-v1-informative -->
**Test v1 : informatif, déjà consulté.** Ce Test a déjà servi à l'évaluation de v1 ; le score de v2 n'y est qu'un contrôle de non-régression, jamais un argument de choix.

| Modèle | micro-F1 v1 [IC95] | micro-F1 v2 [IC95] | écart v2 − v1 | Statut |
|---|---|---|---|---|
| naive | 0.548 [0.512 ; 0.585] | 0.548 [0.512 ; 0.585] | +0.000 | informatif, déjà consulté |
| tfidf_linear | 0.621 [0.590 ; 0.655] | 0.627 [0.595 ; 0.661] | +0.006 | informatif, déjà consulté |
| minilm_linear | 0.616 [0.589 ; 0.644] | 0.597 [0.570 ; 0.625] | -0.019 | informatif, déjà consulté |
| distilbert | 0.589 [0.555 ; 0.625] | 0.602 [0.569 ; 0.637] | +0.013 | informatif, déjà consulté |
<!-- END:test-v1-informative -->

## 5. Faux positifs hors espace (Négatifs du test)

<!-- BEGIN:out-of-space -->
Négatifs du test récent : n = 254, **les mêmes pour v1 et v2** (empreinte `2f8e3eec20efc57d2043bb1ca02ef433e5c9bbb50b92732400540854f7b42dea` identique dans les deux fichiers). Une prédiction non vide y est un faux positif hors espace.

| Modèle | Taux v1 [IC95] | Taux v2 [IC95] | écart v2 − v1 (points) | Labels prédits en moyenne (v1 → v2) |
|---|---|---|---|---|
| naive | 0.043 [0.020 ; 0.067] | 0.043 [0.020 ; 0.067] | +0.0 | 0.043 → 0.043 |
| tfidf_linear | 0.299 [0.244 ; 0.354] | 0.260 [0.209 ; 0.315] | -3.9 | 0.358 → 0.303 |
| minilm_linear | 0.402 [0.343 ; 0.461] | 0.307 [0.252 ; 0.362] | -9.4 | 0.539 → 0.390 |
| distilbert | 0.563 [0.500 ; 0.626] | 0.217 [0.165 ; 0.264] | -34.6 | 0.760 → 0.228 |

Les 10 labels les plus prédits sur ces Négatifs (nombre de questions) :

| Modèle | v1 | v2 |
|---|---|---|
| naive | database (4), .net (2), android (2), python (2), css (1) | database (4), .net (2), android (2), python (2), css (1) |
| tfidf_linear | c# (21), .net (10), iphone (8), asp.net (7), java (7), c (4), html (4), php (4), actionscript-3 (3), database (3) | c# (12), java (12), python (7), sql (6), .net (4), c (4), c++ (4), css (4), android (3), django (3) |
| minilm_linear | .net (20), java (17), iphone (16), sql (15), c++ (14), c# (11), php (7), python (6), javascript (5), ruby-on-rails (4) | python (15), java (14), c# (12), iphone (10), sql (9), android (6), .net (5), database (5), javascript (4), php (4) |
| distilbert | c# (55), asp.net (24), c++ (17), c (16), iphone (15), .net (11), php (10), java (9), mysql (6), python (5) | python (10), c# (9), css (5), java (5), javascript (5), sql (4), c (3), php (3), android (2), c++ (2) |

Rappel du taux agrégé de T27 (`reports/drift_recent.json`) : **agrégat T27 sur tout le jeu récent, non comparable** aux taux ci-dessus (autre population, v1 seul).

| Modèle | Taux agrégé T27 (v1) |
|---|---|
| naive | 0.052 |
| tfidf_linear | 0.297 |
| minilm_linear | 0.447 |
| distilbert | 0.568 |
<!-- END:out-of-space -->

![faux positifs hors espace](figures/v2_out_of_space_rate.png)

## 6. F1 par tag (test récent)

<!-- BEGIN:per-tag -->
F1 par tag sur les questions étiquetées du test récent (v1 → v2). Un tag sans question dans le test n'a pas de F1 (—).

| Tag | Support | naive | tfidf_linear | minilm_linear | distilbert |
|---|---|---|---|---|---|
| c# | 34 | 0.341 → 0.341 | 0.369 → 0.492 | 0.556 → 0.610 | 0.362 → 0.545 |
| php | 12 | 0.400 → 0.400 | 0.364 → 0.556 | 0.632 → 0.632 | 0.357 → 0.571 |
| java | 31 | 0.368 → 0.368 | 0.435 → 0.491 | 0.603 → 0.567 | 0.583 → 0.500 |
| javascript | 38 | 0.233 → 0.233 | 0.353 → 0.500 | 0.531 → 0.638 | 0.222 → 0.567 |
| iphone | 1 | 1.000 → 1.000 | 0.333 → 0.667 | 0.200 → 0.000 | 0.222 → 0.667 |
| python | 88 | 0.429 → 0.429 | 0.479 → 0.631 | 0.620 → 0.800 | 0.504 → 0.745 |
| .net | 6 | 0.286 → 0.286 | 0.167 → 0.000 | 0.242 → 0.174 | 0.222 → 0.286 |
| asp.net | 2 | 0.000 → 0.000 | 0.250 → 0.000 | 0.000 → 0.000 | 0.160 → 0.000 |
| jquery | 2 | 0.667 → 0.667 | 0.400 → 0.667 | 0.100 → 0.667 | 0.400 → 0.667 |
| c++ | 51 | 0.271 → 0.271 | 0.435 → 0.744 | 0.636 → 0.733 | 0.643 → 0.761 |
| html | 24 | 0.154 → 0.154 | 0.333 → 0.381 | 0.429 → 0.500 | 0.286 → 0.489 |
| mysql | 3 | 0.000 → 0.000 | 0.250 → 0.286 | 0.571 → 0.286 | 0.400 → 0.500 |
| sql | 12 | 0.400 → 0.400 | 0.556 → 0.667 | 0.690 → 0.667 | 0.471 → 0.556 |
| objective-c | 1 | 1.000 → 1.000 | 0.400 → 0.667 | 1.000 → 1.000 | 0.400 → 1.000 |
| asp.net-mvc | 0 | — | — | — | — |
| c | 27 | 0.474 → 0.474 | 0.585 → 0.488 | 0.390 → 0.368 | 0.522 → 0.524 |
| ruby-on-rails | 3 | 0.000 → 0.000 | 0.667 → 0.800 | 0.364 → 0.800 | 0.571 → 0.800 |
| css | 22 | 0.370 → 0.370 | 0.286 → 0.438 | 0.556 → 0.414 | 0.452 → 0.526 |
| android | 26 | 0.564 → 0.564 | 0.550 → 0.760 | 0.634 → 0.784 | 0.652 → 0.634 |
| sql-server | 7 | 0.444 → 0.444 | 0.222 → 0.250 | 0.250 → 0.308 | 0.545 → 0.400 |
| wpf | 2 | 0.667 → 0.667 | 0.667 → 0.667 | 0.400 → 0.333 | 0.667 → 0.667 |
| django | 4 | 0.400 → 0.400 | 0.333 → 0.286 | 0.400 → 0.400 | 0.400 → 0.286 |
| ruby | 3 | 0.500 → 0.500 | 0.500 → 0.500 | 0.800 → 0.800 | 0.500 → 0.500 |
| ajax | 1 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 0.000 |
| vb.net | 2 | 0.000 → 0.000 | 0.000 → 0.000 | 0.000 → 0.000 | 0.000 → 0.000 |
| xml | 2 | 1.000 → 1.000 | 1.000 → 1.000 | 0.800 → 0.800 | 0.571 → 1.000 |
| regex | 3 | 1.000 → 1.000 | 0.857 → 0.857 | 0.800 → 0.500 | 0.800 → 0.500 |
| database | 3 | 0.286 → 0.286 | 0.000 → 0.000 | 0.000 → 0.133 | 0.500 → 0.000 |
| actionscript-3 | 0 | — | — | — | — |
| apache-flex | 0 | — | — | — | — |
<!-- END:per-tag -->

## 7. Seuil de dérive X v2

<!-- BEGIN:guard-v2 -->
Modèle de production : `minilm_linear` (`configs/serving.yaml`). Méthode de T27 appliquée aux IC v2 : X v2 = ceil(100 × √(h_ref² + h_récent²)) points, où h_ref est la demi-largeur de l'IC95 du micro-F1 de v2 sur le Test v1 (informatif, déjà consulté) et h_récent celle de l'IC95 de v2 sur les questions étiquetées du test récent.

| Grandeur | Valeur |
|---|---|
| IC95 micro-F1 v2 sur le Test v1 | [0.570 ; 0.625] |
| IC95 micro-F1 v2 sur le test récent | [0.568 ; 0.651] |
| h_ref | 0.0279 |
| h_récent | 0.0415 |
| X v2 (points) | 5 |
| Baisse v2 observée (Test v1 − test récent, points) | -1.31 |
| Verdict mécanique | dans X v2 |
| Rappel : X v1 (`configs/config.yaml`, points) | 4 |
<!-- END:guard-v2 -->

## 8. Limites et mentions

<!-- BEGIN:caveats -->
- Les questions du test récent v2, étiquetées et négatives, ont été évaluées par les modèles v1 lors de T27 (mesure de dérive, agrégats sur l'ensemble du jeu récent seulement). L'inclusion des négatifs a été décidée après lecture du taux agrégé de faux positifs hors espace de T27 ; aucun autre choix v2 (split, hyperparamètres, seuils, seed) n'a été réglé sur ces chiffres.
- Le test récent compte 254 Négatifs : l'IC95 du taux de faux positifs hors espace est large ; l'écart v1 / v2 est donné en points, sans test de significativité ajouté.
- Seules les questions hors espace du jeu récent sont des Négatifs : les questions hors espace du jeu historique restent hors du split, comme en v1. Un modèle v2 peut apprendre un raccourci de style (« formulation récente sans tag connu, donc aucun tag ») que ce protocole ne permet pas de mesurer.
- Le test récent ne contient que la part test des questions étiquetées récentes : l'IC95 du micro-F1 y est plus large que celui de T27 (tout le jeu récent), donc X v2 peut être plus grand que X v1.
- Le micro-F1 de Val v2 mêle étiquetées et Négatifs : c'est l'objectif de réglage, pas un résultat. P@k, LRAP et samples-F1 ne sont publiés que sur les étiquetées.
<!-- END:caveats -->

## 9. Critère de l'ADR 0005, appliqué mécaniquement

<!-- BEGIN:adr-0005 -->
Critère de l'ADR 0005 appliqué au modèle de production `minilm_linear`, v1 contre v2, sur les questions étiquetées du test récent : (1) IC95 du micro-F1 ; (2) s'ils se recouvrent, P@1 puis R@3 ; (3) puis la latence ; s'ils ne se recouvrent pas, le micro-F1 décide.

IC95 du micro-F1 : v1 [0.489 ; 0.572], v2 [0.568 ; 0.651] : recouverts.

| Critère | v1 | v2 | avantage |
|---|---|---|---|
| micro-F1 | 0.531 | 0.610 | v2 |
| P@1 | 0.583 | 0.644 | v2 |
| R@3 | 0.740 | 0.792 | v2 |
| Latence p50, 1 titre (ms) | 5.69 | 5.72 | v1 |

Application mécanique, sans conclusion : décision : ADR 0007, à décider par Enzo.
<!-- END:adr-0005 -->
