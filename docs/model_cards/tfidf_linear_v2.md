# Model card : génération v2, `tfidf_linear` (M1)

> Génération v2 (T28), entraînée sur le Train v2 (historique + questions récentes + négatifs). La card v1 reste `docs/model_cards/tfidf_linear.md`. Décision de mise en production : ADR 0007, à décider par Enzo.

## Résumé

| | |
|---|---|
| Identifiant | `tfidf_linear`, artefacts dans `models/v2/tfidf_linear/` (config `configs/config_v2.yaml`) |
| Famille | TF-IDF mots (1-2 grammes) et caractères (`char_wb`, 2-5) + SVM linéaire calibré, one-vs-rest |
| Rôle | Repli de l'ADR 0005 en v1 ; candidat v2 à décider (ADR 0007) |
| Servi par l'API | oui en local ; désactivé sur Render (ADR 0006) |

## Usage prévu

- Suggérer des tags du Top-30 à partir du titre, rapide à entraîner et sans dépendance lourde.

**Hors périmètre** : les tags hors Top-30, le corps des questions, les langues autres que l'anglais.

## Données

- Titres seuls, en anglais : questions de 2009 (jeu historique) et questions récentes (`data/raw/stackoverflow_questions.csv`). Espace de labels inchangé : Top-30 de l'ADR 0001.
- Split v2 (seed 42, 70/15/15) : Train 2504 historiques + 1613 récentes étiquetées + 1183 négatives, Val 530 + 349 + 253, Test 348 étiquetées + 254 négatives. <!-- source: reports/v2/split_v2.json#composition -->
- Les négatifs sont des questions récentes sans tag du Top-30 (étiquettes vides).

## Entraînement

- Paramètres hérités de la génération v1 (`configs/config_v2.yaml` hérite de `configs/config.yaml`, section `models.tfidf_linear`).
- Grille de recherche réduite au candidat retenu en v1 : `linear_svc_calibrated`, C = 1.0 (micro-F1 Val 0.601). <!-- source: models/v2/tfidf_linear/search_results.json (artefact local, gitignoré) -->
- Seuil par tag réglé sur Val v2, négatifs compris (ADR 0004).
- Device `cpu`, 5.0 s d'entraînement. <!-- source: reports/v2/metrics/tfidf_linear.json#ops -->

## Métriques sur le test récent v2 (questions étiquetées, n = 348)

Le test récent n'est ouvert qu'une fois. v1 est réévalué sur les mêmes questions. <!-- source: reports/v2/metrics/tfidf_linear.json et reports/v2/metrics/tfidf_linear_v1_on_test_recent.json -->

| Génération | micro-F1 [IC95] | macro-F1 (30 labels) | macro-F1 (labels présents) | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 0.427 [0.381, 0.475] | 0.393 | 0.437 | 0.329 | 0.034 | 0.454 | 0.219 | 0.564 | 0.552 |
| v2 | 0.559 [0.513, 0.606] | 0.460 | 0.511 | 0.453 | 0.028 | 0.626 | 0.289 | 0.750 | 0.708 |

Latence 1 titre p50 / p95 : 42.42 / 43.25 ms (CPU) ; batch 32 p50 : 46.8 ms ; taille : 90.4 Mo (v1 : 41.5 Mo). <!-- source: reports/v2/metrics/tfidf_linear.json#ops -->

## Faux positifs hors espace (négatifs du test, n = 254)

| | taux de prédiction non vide [IC95] | labels prédits en moyenne |
|---|---|---|
| v1 | 0.299 [0.244 ; 0.354] | 0.358 |
| v2 | 0.260 [0.209 ; 0.315] | 0.303 |

<!-- source: reports/v2/metrics/tfidf_linear.json#extra.out_of_space_test (les mêmes questions pour v1 et v2) -->

## Test v1 (informatif, déjà consulté)

| | micro-F1 [IC95] |
|---|---|
| v1 | 0.621 [0.590 ; 0.655] |
| v2 | 0.627 [0.595 ; 0.661] |

Statut : informatif, déjà consulté. Contrôle de non-régression, jamais un argument de choix. <!-- source: reports/v2/metrics/tfidf_linear_test_v1.json et reports/metrics/tfidf_linear.json -->

## Métriques sur la Val v2 (ont servi au réglage)

<!-- source: reports/v2/val_metrics.json#models.tfidf_linear (classification.micro_f1, val_labelled, val_out_of_space) -->
Le micro-F1 de la Val mixte (étiquetées et négatifs, n = 1132) est l'objectif de réglage : **0.601**. Les autres métriques sont calculées sur les questions étiquetées seulement (n = 879), car P@k, LRAP et samples-F1 sont faussés par les négatifs.

| micro-F1 (étiquetées) | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP |
|---|---|---|---|---|---|---|---|
| 0.618 | 0.638 | 0.532 | 0.028 | 0.659 | 0.300 | 0.740 | 0.718 |

Taux de faux positifs hors espace sur la Val (négatifs, n = 253) : 0.202.

La Val a servi au réglage : ce n'est pas un argument de comparaison.

## Limites

- **Formes de surface** : le modèle ne voit que des mots et des morceaux de mots.
- **Taille** : plus que doublée par rapport à v1 (voir ci-dessus), sans bénéfice pour Render où il n'est pas servi.
- **Test récent petit** : 348 questions étiquetées et 254 négatifs, d'où des IC95 larges.
- **Négatifs récents seulement** : un raccourci de style appris par le modèle n'est pas mesurable avec ce protocole.

## Biais

- **Données de 2009 et récentes**.
- **Anglais seul**.
- **Déséquilibre** des tags : de nombreux tags rares dans le test récent ; certains labels n'y ont aucune question (27 labels sur 30 présents). <!-- source: reports/v2/metrics/tfidf_linear.json#extra.n_present_labels -->
