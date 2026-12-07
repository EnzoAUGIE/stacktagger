# Model card : M3 `minilm_linear` (modèle recommandé en production)

## Résumé

| | |
|---|---|
| Identifiant | `minilm_linear` (M3), clé du registre `stacktagger.models.minilm_linear:MiniLMLinearModel` |
| Famille | embeddings de phrases figés (`sentence-transformers/all-MiniLM-L6-v2`, normalisés L2) + régression logistique one-vs-rest |
| Rôle | **Modèle recommandé** en production (ADR 0005), `default_model` de `configs/serving.yaml` |
| Servi par l'API | oui, par défaut ; son encodeur sert aussi à la recherche de questions similaires (`/similar`) |

## Usage prévu

- Suggérer des tags parmi les 30 du Top-30 à partir du titre d'une question Stack Overflow en anglais, en montrant les premiers tags du Classement (P@1, R@3).
- Le même encodeur alimente l'index des 4609 titres pour retrouver des questions proches (tag-overlap@5 = 0.596 sur le Test). <!-- source: reports/comparison.md#10 (reports/similarity.json#n_indexed, tag_overlap_at_k) -->

**Hors périmètre** : les tags hors Top-30, le corps des questions, les langues autres que l'anglais, les technologies apparues après 2009.

## Données

- Questions Stack Overflow de 2009, **titres seuls**, en anglais (`docs/EDA_FINDINGS.md`).
- Espace de labels : les 30 tags les plus fréquents (ADR 0001), 3 573 questions étiquetées. <!-- source: docs/EDA_FINDINGS.md#3 -->
- Split stratifié multi-label au niveau `post_id`, partagé par tous les modèles (ADR 0002) : 2504 questions de Train, 530 de Val, 539 de Test. <!-- source: reports/comparison.md#1 (n_train, n_val, n_test) -->

## Entraînement

- Paramètres (`configs/config.yaml`, `models.minilm_linear`) : encodeur `sentence-transformers/all-MiniLM-L6-v2` **figé** (pas de fine-tuning), `batch_size: 64`, `normalize_embeddings: true`, `class_weight: balanced`, `max_iter: 2000`.
- Recherche sur Val : 4 valeurs de C, soit 4 configurations. <!-- source: reports/comparison.md#val-test (configurations comparées) -->
- Configuration retenue : `logreg`, C = 0.3. <!-- source: models/minilm_linear/minilm.json#best (artefact local, gitignoré) -->
- Seuil par tag réglé sur Val (ADR 0004).
- Device `mps:0`, 0.5 s d'entraînement : c'est le temps de la tête seule, le cache d'embeddings existant déjà (sinon l'encodage serait compté). <!-- source: reports/comparison.md#test-results et #12 (temps d'entraînement) -->
- L'encodeur complet est embarqué dans `models/minilm_linear/encoder/` et rechargé hors ligne, sur CPU.

## Métriques sur le Test (539 questions)

<!-- source: reports/comparison.md#test-results (ligne M3 minilm_linear, recopiée telle quelle) -->
| Modèle | micro-F1 [IC95] | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP | Latence 1 titre p50 / p95 (ms) | Latence batch 32 p50 (ms) | Taille (Mo) | Entraînement (s, device) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3 minilm_linear (recommandé) | 0.616 [0.589, 0.644] | 0.601 | 0.570 | 0.037 | **0.698** | **0.353** | **0.807** | **0.768** | 5.55 / 6.13 | 34.1 | 91.9 | 0.5 (mps:0) |

Le gras marque la meilleure valeur de la colonne parmi les 4 modèles : M3 a les meilleures métriques de classement (P@1, P@3, R@3, LRAP). Son micro-F1 est légèrement derrière celui de `tfidf_linear` (0.616 contre 0.621), mais les IC95 se recouvrent ([0.589, 0.644] contre [0.590, 0.655]). <!-- source: reports/comparison.md#recommendation --> Sa P@3 atteint 0.796 du plafond de P@3 (0.443 sur ce Test). <!-- source: reports/comparison.md#7 -->

## Métriques sur la Val (530 questions, ont servi au réglage)

<!-- source: reports/val_metrics.json#models.minilm_linear (arrondi à 3 décimales, comme reports/comparison.md) -->
| micro-F1 | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP |
|---|---|---|---|---|---|---|---|
| 0.654 | 0.662 | 0.608 | 0.032 | 0.691 | 0.351 | 0.810 | 0.762 |

Écart Val − Test du micro-F1 : +0.038, soit 1.7 × |écart M0| : il dépasse la variation d'échantillonnage estimée par M0. C'est la malédiction du gagnant : le meilleur micro-F1 Val des 4 modèles n'est pas le meilleur sur le Test. <!-- source: reports/comparison.md#val-test -->

## F1 par tag (Test)

- Meilleur tag : `regex` (0.875). Pire tag : `ajax` (0.273). <!-- source: reports/comparison.md#5 -->
- Confusion corrélée la plus fréquente : « php » pris pour « sql » sur 6 questions (8.5 % du support de « php »). <!-- source: reports/error_analysis.json#insights[correlated-confusions] -->
- Corrélation de Spearman entre la fréquence d'un tag dans le Train et son F1 Test : au plus 0.21 en valeur absolue, la plus forte des 4 modèles. <!-- source: reports/error_analysis.json#insights[frequency-f1] -->

## Limites

- **Taille** : 91.9 Mo, dont 91.8 Mo pour l'encodeur pré-entraîné embarqué : ×2.2 la taille de `tfidf_linear`. C'est le compromis assumé de l'ADR 0005. <!-- source: reports/comparison.md#recommendation -->
- **Prédictions vides** : aucun tag proposé pour 15.8 % des questions du Test (toutes en portent au moins un). <!-- source: reports/error_analysis.json#empty_prediction_rate.minilm_linear (0.1577…, en pourcentage à 1 décimale) --> La Suggestion de l'API montre quand même la tête du Classement.
- **Encodeur figé** : il n'est pas ajusté au vocabulaire de Stack Overflow, seule la tête linéaire apprend. Les confusions entre tags proches (`php` pris pour `sql`, ci-dessus) en sont une conséquence possible, non démontrée.
- **Artefact pickle** : `head.joblib` est chargé par `joblib.load`, donc par pickle. Acceptable pour des artefacts produits localement, jamais pour un fichier d'origine inconnue (point noté dans l'issue #25).

## Biais

- **Données de 2009** : tags et vocabulaire de l'époque (`iphone`, `apache-flex`, `actionscript-3`).
- **Anglais seul** : l'encodeur `all-MiniLM-L6-v2` est un modèle anglais.
- **Encodeur pré-entraîné** : il hérite des biais de ses données de pré-entraînement, qui ne sont pas mesurés ici.
- **Déséquilibre** : de 505 occurrences pour `c#` à 55 pour `apache-flex` et `actionscript-3`. <!-- source: docs/EDA_FINDINGS.md#3 (Top-30 retenu) --> `class_weight: balanced` et les seuils par tag le compensent en partie.
