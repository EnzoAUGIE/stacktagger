# Model card : génération v2, `distilbert` (M2)

> Génération v2 (T28), entraînée sur le Train v2 (historique + questions récentes + négatifs). La card v1 reste `docs/model_cards/distilbert.md`. Décision de mise en production : ADR 0007, à décider par Enzo.

## Résumé

| | |
|---|---|
| Identifiant | `distilbert`, artefacts dans `models/v2/distilbert/` (config `configs/config_v2.yaml`) |
| Famille | `distilbert-base-uncased` fine-tuné, tête multi-label (sigmoïde) |
| Rôle | Modèle Deep Learning de la comparaison ; candidat v2 à décider (ADR 0007) |
| Servi par l'API | non sur Render (torch) ; local avec l'extra `dl` |

## Usage prévu

- Comparer un modèle Deep Learning au modèle Data Science sur le même split.

**Hors périmètre** : les tags hors Top-30, le corps des questions, les langues autres que l'anglais.

## Données

- Titres seuls, en anglais : questions de 2009 (jeu historique) et questions récentes (`data/raw/stackoverflow_questions.csv`). Espace de labels inchangé : Top-30 de l'ADR 0001.
- Split v2 (seed 42, 70/15/15) : Train 2504 historiques + 1613 récentes étiquetées + 1183 négatives, Val 530 + 349 + 253, Test 348 étiquetées + 254 négatives. <!-- source: reports/v2/split_v2.json#composition -->
- Les négatifs sont des questions récentes sans tag du Top-30 (étiquettes vides).

## Entraînement

- Paramètres hérités de la génération v1 (`configs/config_v2.yaml` hérite de `configs/config.yaml`, section `models.distilbert`).
- `max_length` = 48, `learning_rate` = 5e-05, `batch_size` = 32, `max_epochs` = 25, `early_stopping_patience` = 3, `use_pos_weight` = False, seeds [42, 43, 44]. <!-- source: models/v2/distilbert/distilbert.json (artefact local, gitignoré) -->
- Meilleure seed retenue sur Val v2 : 43.

| Seed | Meilleure epoch | micro-F1 Val v2 |
|---|---|---|
| 42 | 6 | 0.616 |
| 43 | 12 | 0.629 |
| 44 | 9 | 0.627 |

Moyenne ± écart-type : 0.624 ± 0.007. <!-- source: models/v2/distilbert/seeds.json (artefact local) ; reports/v2/val_metrics.json#models.distilbert.seeds -->
- Seuil par tag réglé sur Val v2, négatifs compris (ADR 0004).
- Device `mps`, 1887.7 s d'entraînement. <!-- source: reports/v2/metrics/distilbert.json#ops -->

## Métriques sur le test récent v2 (questions étiquetées, n = 348)

Le test récent n'est ouvert qu'une fois. v1 est réévalué sur les mêmes questions. <!-- source: reports/v2/metrics/distilbert.json et reports/v2/metrics/distilbert_v1_on_test_recent.json -->

| Génération | micro-F1 [IC95] | macro-F1 (30 labels) | macro-F1 (labels présents) | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 0.458 [0.414, 0.504] | 0.414 | 0.460 | 0.396 | 0.037 | 0.503 | 0.230 | 0.584 | 0.573 |
| v2 | 0.611 [0.565, 0.657] | 0.456 | 0.507 | 0.514 | 0.025 | 0.615 | 0.278 | 0.717 | 0.687 |

Latence 1 titre p50 / p95 : 11.18 / 12.82 ms (CPU) ; batch 32 p50 : 121.4 ms ; taille : 268.9 Mo (v1 : 268.9 Mo). <!-- source: reports/v2/metrics/distilbert.json#ops -->

## Faux positifs hors espace (négatifs du test, n = 254)

| | taux de prédiction non vide [IC95] | labels prédits en moyenne |
|---|---|---|
| v1 | 0.563 [0.500 ; 0.626] | 0.760 |
| v2 | 0.217 [0.165 ; 0.264] | 0.228 |

<!-- source: reports/v2/metrics/distilbert.json#extra.out_of_space_test (les mêmes questions pour v1 et v2) -->

## Test v1 (informatif, déjà consulté)

| | micro-F1 [IC95] |
|---|---|
| v1 | 0.589 [0.555 ; 0.625] |
| v2 | 0.602 [0.569 ; 0.637] |

Statut : informatif, déjà consulté. Contrôle de non-régression, jamais un argument de choix. <!-- source: reports/v2/metrics/distilbert_test_v1.json et reports/metrics/distilbert.json -->

## Métriques sur la Val v2 (ont servi au réglage)

<!-- source: reports/v2/val_metrics.json#models.distilbert (classification.micro_f1, val_labelled, val_out_of_space) -->
Le micro-F1 de la Val mixte (étiquetées et négatifs, n = 1132) est l'objectif de réglage : **0.629**. Les autres métriques sont calculées sur les questions étiquetées seulement (n = 879), car P@k, LRAP et samples-F1 sont faussés par les négatifs.

| micro-F1 (étiquetées) | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP |
|---|---|---|---|---|---|---|---|
| 0.647 | 0.634 | 0.573 | 0.025 | 0.643 | 0.298 | 0.723 | 0.701 |

Taux de faux positifs hors espace sur la Val (négatifs, n = 253) : 0.194.

La Val a servi au réglage : ce n'est pas un argument de comparaison.

## Limites

- **Coût** : taille et temps d'entraînement les plus élevés (voir ci-dessus) ; torch et transformers requis.
- **Variance entre seeds** : la meilleure seed sur Val est servie.
- **`max_length` = 48 tokens** : longueur réelle en tokens non mesurée.
- **Test récent petit** : 348 questions étiquetées et 254 négatifs, d'où des IC95 larges.
- **Négatifs récents seulement** : un raccourci de style appris par le modèle n'est pas mesurable avec ce protocole.

## Biais

- **`uncased`** : la casse est perdue.
- **Données de 2009 et récentes** ; modèle anglais, biais de pré-entraînement non mesurés ici.
- **Déséquilibre** des tags : de nombreux tags rares dans le test récent ; certains labels n'y ont aucune question (27 labels sur 30 présents). <!-- source: reports/v2/metrics/distilbert.json#extra.n_present_labels -->
