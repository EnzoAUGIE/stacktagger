# Model card : M1 `tfidf_linear` (baseline Data Science, modèle de repli)

## Résumé

| | |
|---|---|
| Identifiant | `tfidf_linear` (M1), clé du registre `stacktagger.models.tfidf_linear:TfidfLinearModel` |
| Famille | TF-IDF mots (1-2) + n-grammes de caractères `char_wb` (2-5), puis une tête linéaire one-vs-rest |
| Rôle | **Baseline** Data Science ; **modèle de repli** en production (ADR 0005) |
| Servi par l'API | oui, 2e dans l'ordre de repli de `configs/serving.yaml` : il prend le relais si `minilm_linear` ne se charge pas |

## Usage prévu

- Suggérer des tags parmi les 30 du Top-30 à partir du titre d'une question Stack Overflow en anglais.
- Repli de production : il ne dépend d'aucun modèle pré-entraîné ni de torch, et son entraînement prend une dizaine de secondes sur CPU.

**Hors périmètre** : les tags hors Top-30, le corps des questions, les langues autres que l'anglais, les titres de technologies apparues après 2009.

## Données

- Questions Stack Overflow de 2009, **titres seuls**, en anglais (`docs/EDA_FINDINGS.md`).
- Espace de labels : les 30 tags les plus fréquents (ADR 0001), 3 573 questions étiquetées. <!-- source: docs/EDA_FINDINGS.md#3 -->
- Split stratifié multi-label au niveau `post_id`, partagé par tous les modèles (ADR 0002) : 2504 questions de Train, 530 de Val, 539 de Test. <!-- source: reports/comparison.md#1 (n_train, n_val, n_test) -->
- Le prétraitement garde `# + . -` (`c#`, `c++`, `.net`, `asp.net-mvc`).

## Entraînement

- Paramètres (`configs/config.yaml`, `models.tfidf_linear`) : mots `ngram_range [1, 2]`, `sublinear_tf`, `min_df 1` ; caractères `char_wb`, `ngram_range [2, 5]`, `min_df 2`, `sublinear_tf` ; `class_weight: balanced`, `max_iter: 2000`.
- Recherche sur Val : 2 classifieurs (`logreg`, `linear_svc_calibrated`) × 5 valeurs de C, soit 10 configurations. <!-- source: reports/comparison.md#val-test (configurations comparées) -->
- Configuration retenue : `linear_svc_calibrated`, C = 1.0. <!-- source: models/tfidf_linear/search_results.json#best (artefact local, gitignoré) -->
- Seuil par tag réglé sur Val (ADR 0004).
- Device `cpu`, 9.7 s d'entraînement. <!-- source: reports/comparison.md#test-results (Entraînement) -->

## Métriques sur le Test (539 questions)

<!-- source: reports/comparison.md#test-results (ligne M1 tfidf_linear, recopiée telle quelle) -->
| Modèle | micro-F1 [IC95] | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP | Latence 1 titre p50 / p95 (ms) | Latence batch 32 p50 (ms) | Taille (Mo) | Entraînement (s, device) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 tfidf_linear (repli) | **0.621** [0.590, 0.655] | **0.613** | 0.551 | 0.030 | 0.662 | 0.317 | 0.725 | 0.714 | 42.5 / 47 | 45.2 | 41.5 | 9.7 (cpu) |

Le gras marque la meilleure valeur de la colonne parmi les 4 modèles : **M1 a le meilleur micro-F1 et le meilleur macro-F1 du Test**. Son IC95 recouvre celui de `minilm_linear` : l'écart de micro-F1 entre les deux (0.005) n'est pas significatif, et l'ADR 0005 départage alors par le classement et la latence. <!-- source: reports/comparison.md#recommendation -->

Non-régression : le job CI `regression` reconstruit le split depuis `data/raw/`, réentraîne M1 et vérifie que son micro-F1 **Val** reste ≥ 0.58 (`regression.min_val_micro_f1`), sans jamais lire le Test.

## Métriques sur la Val (530 questions, ont servi au réglage)

<!-- source: reports/val_metrics.json#models.tfidf_linear (arrondi à 3 décimales, comme reports/comparison.md) -->
| micro-F1 | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP |
|---|---|---|---|---|---|---|---|
| 0.640 | 0.651 | 0.570 | 0.029 | 0.657 | 0.311 | 0.717 | 0.705 |

Écart Val − Test du micro-F1 : +0.020, soit 0.8 × |écart M0| : du même ordre que la variation d'échantillonnage. <!-- source: reports/comparison.md#val-test -->

## F1 par tag (Test)

- Meilleur tag : `regex` (0.900). Pire tag : `database` (0.125). <!-- source: reports/comparison.md#5 -->
- Les n-grammes de caractères représentent en moyenne 51.7 % des 20 features de plus fort poids par tag (exemples : c# → 'c:c#', .net → 'c: .n', asp.net → 'c:asp'). <!-- source: reports/error_analysis.json#insights[tfidf-char-ngrams] -->

## Limites

- **Formes de surface** : le modèle ne voit que des mots et des morceaux de mots. Un titre qui décrit un problème sans nommer la technologie, ou avec un synonyme absent du Train, est mal étiqueté. Les n-grammes de caractères compensent en partie (variantes comme `c++11`).
- **Prédictions vides** : aucun tag proposé pour 23.9 % des questions du Test (toutes en portent au moins un). <!-- source: reports/error_analysis.json#empty_prediction_rate.tfidf_linear (0.2393…, en pourcentage à 1 décimale) -->
- **Latence** : 42.5 ms en p50 pour 1 titre, plus lente que `minilm_linear` (5.55 ms). <!-- source: reports/comparison.md#test-results --> Cause structurelle : la tête du classifieur retenu (`linear_svc_calibrated`) contient, pour chacun des 30 tags, un `CalibratedClassifierCV` (un classifieur calibré par pli de validation croisée), tous évalués séquentiellement à chaque appel ; `n_jobs` n'agit que sur l'ajustement (`fit`), pas sur la prédiction. <!-- source: reports/comparison.md#recommendation --> Piste : `CalibratedClassifierCV(ensemble=False)` ou moins de plis, à réévaluer sur la Val.
- **Artefact pickle** : `pipeline.joblib` est chargé par `joblib.load`, donc par pickle. C'est acceptable pour des artefacts produits localement, mais il ne faut jamais charger un `.joblib` d'origine inconnue (point noté dans l'issue #25).

## Biais

- **Données de 2009** : vocabulaire et tags de l'époque (`iphone`, `apache-flex`, `actionscript-3`) ; les technologies récentes sont absentes.
- **Anglais seul** : le vocabulaire TF-IDF est appris sur des titres anglais.
- **Déséquilibre** : de 505 occurrences pour `c#` à 55 pour `apache-flex` et `actionscript-3`. <!-- source: docs/EDA_FINDINGS.md#3 (Top-30 retenu) --> `class_weight: balanced` et les seuils par tag le compensent en partie.
