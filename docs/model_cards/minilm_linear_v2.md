# Model card : génération v2, `minilm_linear` (M3)

> Génération v2 (T28), entraînée sur le Train v2 (historique + questions récentes + négatifs). La card v1 reste `docs/model_cards/minilm_linear.md`. Décision de mise en production : ADR 0007, à décider par Enzo.

## Résumé

| | |
|---|---|
| Identifiant | `minilm_linear`, artefacts dans `models/v2/minilm_linear/` (config `configs/config_v2.yaml`) |
| Famille | embeddings de phrases figés (`sentence-transformers/all-MiniLM-L6-v2`, normalisés L2) + régression logistique one-vs-rest |
| Rôle | Modèle recommandé en v1 (ADR 0005) ; candidat v2 à décider (ADR 0007) |
| Servi par l'API | oui en v1 par défaut, et sur Render avec ONNX (ADR 0006) ; la v2 n'est pas servie |

## Usage prévu

- Suggérer des tags du Top-30 à partir du titre ; le même encodeur alimente l'index de similarité (`models/v2/similarity_index/`).

**Hors périmètre** : les tags hors Top-30, le corps des questions, les langues autres que l'anglais.

## Données

- Titres seuls, en anglais : questions de 2009 (jeu historique) et questions récentes (`data/raw/stackoverflow_questions.csv`). Espace de labels inchangé : Top-30 de l'ADR 0001.
- Split v2 (seed 42, 70/15/15) : Train 2504 historiques + 1613 récentes étiquetées + 1183 négatives, Val 530 + 349 + 253, Test 348 étiquetées + 254 négatives. <!-- source: reports/v2/split_v2.json#composition -->
- Les négatifs sont des questions récentes sans tag du Top-30 (étiquettes vides).

## Entraînement

- Paramètres hérités de la génération v1 (`configs/config_v2.yaml` hérite de `configs/config.yaml`, section `models.minilm_linear`).
- Grille réduite au candidat retenu en v1 : `logreg`, C = 0.3 (micro-F1 Val 0.604). Encodeur figé, `batch_size: 64`, `class_weight: balanced`. <!-- source: models/v2/minilm_linear/minilm.json (artefact local, gitignoré) -->
- Seuil par tag réglé sur Val v2, négatifs compris (ADR 0004).
- Device `mps:0`, 6.5 s d'entraînement. <!-- source: reports/v2/metrics/minilm_linear.json#ops -->

## Métriques sur le test récent v2 (questions étiquetées, n = 348)

Le test récent n'est ouvert qu'une fois. v1 est réévalué sur les mêmes questions. <!-- source: reports/v2/metrics/minilm_linear.json et reports/v2/metrics/minilm_linear_v1_on_test_recent.json -->

| Génération | micro-F1 [IC95] | macro-F1 (30 labels) | macro-F1 (labels présents) | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 0.531 [0.489, 0.572] | 0.440 | 0.489 | 0.449 | 0.034 | 0.583 | 0.289 | 0.740 | 0.684 |
| v2 | 0.610 [0.568, 0.651] | 0.464 | 0.515 | 0.533 | 0.028 | 0.644 | 0.310 | 0.792 | 0.734 |

Latence 1 titre p50 / p95 : 5.72 / 6.71 ms (CPU) ; batch 32 p50 : 39.5 ms ; taille : 91.9 Mo (v1 : 91.9 Mo, `reports/metrics/minilm_linear.json`). Le fichier `minilm_linear_v1_on_test_recent.json` indique 205.1 Mo : cette taille est mesurée sur le dossier `models/minilm_linear/` de v1, qui contient aussi l'export ONNX (T26). <!-- source: reports/v2/metrics/minilm_linear.json#ops -->

## Faux positifs hors espace (négatifs du test, n = 254)

| | taux de prédiction non vide [IC95] | labels prédits en moyenne |
|---|---|---|
| v1 | 0.402 [0.343 ; 0.461] | 0.539 |
| v2 | 0.307 [0.252 ; 0.362] | 0.390 |

<!-- source: reports/v2/metrics/minilm_linear.json#extra.out_of_space_test (les mêmes questions pour v1 et v2) -->

## Test v1 (informatif, déjà consulté)

| | micro-F1 [IC95] |
|---|---|
| v1 | 0.616 [0.589 ; 0.644] |
| v2 | 0.597 [0.570 ; 0.625] |

Statut : informatif, déjà consulté. Contrôle de non-régression, jamais un argument de choix. <!-- source: reports/v2/metrics/minilm_linear_test_v1.json et reports/metrics/minilm_linear.json -->

## Métriques sur la Val v2 (ont servi au réglage)

<!-- source: reports/v2/val_metrics.json#models.minilm_linear (classification.micro_f1, val_labelled, val_out_of_space) -->
Le micro-F1 de la Val mixte (étiquetées et négatifs, n = 1132) est l'objectif de réglage : **0.604**. Les autres métriques sont calculées sur les questions étiquetées seulement (n = 879), car P@k, LRAP et samples-F1 sont faussés par les négatifs.

| micro-F1 (étiquetées) | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP |
|---|---|---|---|---|---|---|---|
| 0.625 | 0.622 | 0.554 | 0.031 | 0.676 | 0.322 | 0.786 | 0.748 |

Taux de faux positifs hors espace sur la Val (négatifs, n = 253) : 0.261.

La Val a servi au réglage : ce n'est pas un argument de comparaison.

## Limites

- **Encodeur figé** : seule la tête linéaire apprend.
- **Render** : mémoire et Parité ONNX non mesurées en v2 (ADR 0007).
- **Artefact pickle** : `head.joblib` est chargé par `joblib.load` ; jamais pour un fichier d'origine inconnue.
- **Test récent petit** : 348 questions étiquetées et 254 négatifs, d'où des IC95 larges.
- **Négatifs récents seulement** : un raccourci de style appris par le modèle n'est pas mesurable avec ce protocole.

## Biais

- **Encodeur pré-entraîné** : il hérite des biais de ses données, non mesurés ici.
- **Données de 2009 et récentes**.
- **Déséquilibre** des tags : de nombreux tags rares dans le test récent ; certains labels n'y ont aucune question (27 labels sur 30 présents). <!-- source: reports/v2/metrics/minilm_linear.json#extra.n_present_labels -->
