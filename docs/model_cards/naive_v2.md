# Model card : génération v2, `naive` (M0, plancher)

> Génération v2 (T28), entraînée sur le Train v2 (historique + questions récentes + négatifs). La card v1 reste `docs/model_cards/naive.md`. Décision de mise en production : ADR 0007, à décider par Enzo.

## Résumé

| | |
|---|---|
| Identifiant | `naive`, artefacts dans `models/v2/naive/` (config `configs/config_v2.yaml`) |
| Famille | règle sans apprentissage de poids : fréquence des tags dans le Train v2, portée à `keyword_score` quand le nom du tag est un mot entier du titre |
| Rôle | **Plancher** : un modèle qui ne fait pas mieux n'apporte rien |
| Servi par l'API | oui, en dernier dans l'ordre de repli |

## Usage prévu

- Point de comparaison pour les autres modèles et contrôle de cohérence du pipeline v2.

**Hors périmètre** : les tags hors Top-30, le corps des questions, les langues autres que l'anglais.

## Données

- Titres seuls, en anglais : questions de 2009 (jeu historique) et questions récentes (`data/raw/stackoverflow_questions.csv`). Espace de labels inchangé : Top-30 de l'ADR 0001.
- Split v2 (seed 42, 70/15/15) : Train 2504 historiques + 1613 récentes étiquetées + 1183 négatives, Val 530 + 349 + 253, Test 348 étiquetées + 254 négatives. <!-- source: reports/v2/split_v2.json#composition -->
- Les négatifs sont des questions récentes sans tag du Top-30 (étiquettes vides).

## Entraînement

- Paramètres hérités de la génération v1 (`configs/config_v2.yaml` hérite de `configs/config.yaml`, section `models.naive`).
- `keyword_rule: true`, `keyword_score: 1.0` ; scores = fréquences dans le Train v2.
- Seuil par tag réglé sur Val v2, négatifs compris (ADR 0004).
- Device `cpu`, 0.0 s d'entraînement. <!-- source: reports/v2/metrics/naive.json#ops -->

## Métriques sur le test récent v2 (questions étiquetées, n = 348)

Le test récent n'est ouvert qu'une fois. v1 est réévalué sur les mêmes questions. <!-- source: reports/v2/metrics/naive.json et reports/v2/metrics/naive_v1_on_test_recent.json -->

| Génération | micro-F1 [IC95] | macro-F1 (30 labels) | macro-F1 (labels présents) | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 0.386 [0.335, 0.441] | 0.408 | 0.454 | 0.254 | 0.031 | 0.325 | 0.153 | 0.394 | 0.415 |
| v2 | 0.386 [0.335, 0.441] | 0.408 | 0.454 | 0.254 | 0.031 | 0.445 | 0.205 | 0.554 | 0.548 |

Latence 1 titre p50 / p95 : 0.03 / 0.04 ms (CPU) ; batch 32 p50 : 0.9 ms ; taille : 0.0 Mo (v1 : 0.0 Mo). <!-- source: reports/v2/metrics/naive.json#ops -->

## Faux positifs hors espace (négatifs du test, n = 254)

| | taux de prédiction non vide [IC95] | labels prédits en moyenne |
|---|---|---|
| v1 | 0.043 [0.020 ; 0.067] | 0.043 |
| v2 | 0.043 [0.020 ; 0.067] | 0.043 |

<!-- source: reports/v2/metrics/naive.json#extra.out_of_space_test (les mêmes questions pour v1 et v2) -->

## Test v1 (informatif, déjà consulté)

| | micro-F1 [IC95] |
|---|---|
| v1 | 0.548 [0.512 ; 0.585] |
| v2 | 0.548 [0.512 ; 0.585] |

Statut : informatif, déjà consulté. Contrôle de non-régression, jamais un argument de choix. <!-- source: reports/v2/metrics/naive_test_v1.json et reports/metrics/naive.json -->

## Métriques sur la Val v2 (ont servi au réglage)

<!-- source: reports/v2/val_metrics.json#models.naive (classification.micro_f1, val_labelled, val_out_of_space) -->
Le micro-F1 de la Val mixte (étiquetées et négatifs, n = 1132) est l'objectif de réglage : **0.486**. Les autres métriques sont calculées sur les questions étiquetées seulement (n = 879), car P@k, LRAP et samples-F1 sont faussés par les négatifs.

| micro-F1 (étiquetées) | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP |
|---|---|---|---|---|---|---|---|
| 0.489 | 0.479 | 0.351 | 0.030 | 0.464 | 0.227 | 0.570 | 0.537 |

Taux de faux positifs hors espace sur la Val (négatifs, n = 253) : 0.036.

La Val a servi au réglage : ce n'est pas un argument de comparaison.

## Limites

- Il ne comprend rien au titre au-delà de la présence littérale d'un nom de tag.
- Les fréquences viennent du Train v2, qui inclut des négatifs : elles sont plus basses qu'en v1.
- **Test récent petit** : 348 questions étiquetées et 254 négatifs, d'où des IC95 larges.
- **Négatifs récents seulement** : un raccourci de style appris par le modèle n'est pas mesurable avec ce protocole.

## Biais

- **Données de 2009 et récentes** : tags et vocabulaire de deux époques.
- **Anglais seul**.
- **Déséquilibre** des tags : de nombreux tags rares dans le test récent ; certains labels n'y ont aucune question (27 labels sur 30 présents). <!-- source: reports/v2/metrics/naive.json#extra.n_present_labels -->
