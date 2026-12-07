# Model card : M0 `naive` (plancher)

## Résumé

| | |
|---|---|
| Identifiant | `naive` (M0), clé du registre `stacktagger.models.naive:NaiveModel` |
| Famille | règle sans apprentissage de poids : fréquence des tags dans le Train, portée à `keyword_score` quand le nom du tag apparaît comme un mot entier du titre |
| Rôle | **Plancher** : un modèle qui ne fait pas mieux n'apporte rien |
| Servi par l'API | oui, en dernier dans l'ordre de repli de `configs/serving.yaml` |

## Usage prévu

- Point de comparaison pour les autres modèles, et contrôle de cohérence du pipeline (seuils, métriques, rapport).
- Son écart Val − Test sert d'ordre de grandeur du bruit d'échantillonnage entre Val et Test, parce qu'il ne fait aucune recherche d'hyperparamètres (`reports/comparison.md` §3).

**Hors périmètre** : la production. Il ne comprend rien au titre au-delà de la présence littérale d'un nom de tag.

## Données

- Questions Stack Overflow de 2009, **titres seuls**, en anglais (`data/raw/stackoverflow_posts.csv`, voir `docs/EDA_FINDINGS.md`).
- Espace de labels : les 30 tags les plus fréquents (ADR 0001), 3 573 questions étiquetées. <!-- source: docs/EDA_FINDINGS.md#3 -->
- Split stratifié multi-label au niveau `post_id`, partagé par tous les modèles (ADR 0002) : 2504 questions de Train, 530 de Val, 539 de Test. <!-- source: reports/comparison.md#1 (n_train, n_val, n_test) -->

## Entraînement

- Paramètres (`configs/config.yaml`, `models.naive`) : `keyword_rule: true`, `keyword_score: 1.0`.
- Le score d'un tag est sa fréquence dans le Train ; il passe à 1.0 si le nom du tag (ou sa variante où `-` devient une espace) est un mot entier du titre en minuscules.
- Seuil par tag réglé sur Val, comme pour les 4 modèles (ADR 0004). Aucune autre recherche : 1 configuration comparée sur Val. <!-- source: reports/comparison.md#val-test (configurations comparées) -->
- Device `cpu`, temps d'entraînement affiché 0.0 s. <!-- source: reports/comparison.md#test-results (Entraînement) -->

## Métriques sur le Test (539 questions)

<!-- source: reports/comparison.md#test-results (ligne M0 naive, recopiée telle quelle) -->
| Modèle | micro-F1 [IC95] | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP | Latence 1 titre p50 / p95 (ms) | Latence batch 32 p50 (ms) | Taille (Mo) | Entraînement (s, device) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 naive | 0.548 [0.512, 0.585] | 0.517 | 0.435 | **0.029** | 0.547 | 0.250 | 0.594 | 0.574 | **0.0181** / 0.0359 | **0.62** | **0.00342** | 0.0 (cpu) |

Le gras marque la meilleure valeur de la colonne parmi les 4 modèles. Le Hamming loss le plus bas ne signifie pas que M0 est bon : il prédit peu de tags, et sur 30 tags la plupart des cases valent 0 (`reports/comparison.md` §2).

## Métriques sur la Val (530 questions, ont servi au réglage des seuils)

<!-- source: reports/val_metrics.json#models.naive (arrondi à 3 décimales, comme reports/comparison.md) -->
| micro-F1 | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP |
|---|---|---|---|---|---|---|---|
| 0.525 | 0.502 | 0.402 | 0.031 | 0.526 | 0.248 | 0.587 | 0.554 |

Écart Val − Test du micro-F1 : -0.023 (meilleur sur le Test que sur la Val). <!-- source: reports/comparison.md#val-test -->

## F1 par tag (Test)

- Meilleur tag : `wpf` (0.818). Pire tag : `actionscript-3` (0.000). <!-- source: reports/comparison.md#5 -->
- `actionscript-3` et `apache-flex` ont tous deux un F1 Test de 0.0. <!-- source: reports/metrics/naive.json#classification.per_tag_f1 --> Leur seuil vaut 0.5, la valeur par défaut de la config (`thresholds.default`, ADR 0004). <!-- source: reports/metrics/naive.json#thresholds -->

## Limites

- **P@1 sous le critère de succès du PRD** : 0.547 sur le Test, alors que le PRD demande P@1 ≥ 0,60 pour chaque modèle (`docs/PRD.md` §6). <!-- source: reports/comparison.md#test-results (P@1) -->
- **Prédictions vides** : aucun tag proposé pour 48.1 % des questions du Test, alors que toutes en portent au moins un. <!-- source: reports/error_analysis.json#insights[empty-predictions] -->
- Correspondance littérale seulement : `c++11` forme un seul mot et n'est donc pas reconnu comme `c++` (point noté dans l'issue #25). Les synonymes et les abréviations (« JS », « RoR ») ne sont pas reconnus non plus.

## Biais

- **Données de 2009** : les tags et leur fréquence reflètent l'époque (`iphone`, `apache-flex`, `actionscript-3` dans le Top-30). Le prior de fréquence reproduit ces proportions.
- **Anglais seul** : la règle de mot-clé ne trouve rien dans un titre écrit dans une autre langue.
- **Déséquilibre** : de 505 occurrences pour `c#` à 55 pour `apache-flex` et `actionscript-3`. <!-- source: docs/EDA_FINDINGS.md#3 (Top-30 retenu) --> Sans mot-clé dans le titre, le Classement de M0 suit l'ordre de fréquence du Train : il place toujours les tags fréquents en tête.
