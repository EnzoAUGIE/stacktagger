# Model card : M2 `distilbert` (modèle Deep Learning)

## Résumé

| | |
|---|---|
| Identifiant | `distilbert` (M2), clé du registre `stacktagger.models.distilbert:DistilBertModel` |
| Famille | `distilbert-base-uncased` fine-tuné en multi-label (une sigmoïde par tag) |
| Rôle | modèle Deep Learning comparé à la baseline M1 ; **non recommandé** pour la production (ADR 0005) |
| Servi par l'API | oui, 3e dans l'ordre de repli de `configs/serving.yaml` ; demande l'extra `dl` |

## Usage prévu

- Comparaison Data Science / Deep Learning du cours : mesurer ce qu'apporte un Transformer fine-tuné sur des titres courts, à coût et latence connus.
- Suggestion de tags dans la démo (onglet « Suggérer des tags »), à côté des autres modèles chargés (`/predict/compare`).

**Hors périmètre** : la production (voir Limites), les tags hors Top-30, le corps des questions, les langues autres que l'anglais.

## Données

- Questions Stack Overflow de 2009, **titres seuls**, en anglais (`docs/EDA_FINDINGS.md`).
- Espace de labels : les 30 tags les plus fréquents (ADR 0001), 3 573 questions étiquetées. <!-- source: docs/EDA_FINDINGS.md#3 -->
- Split stratifié multi-label au niveau `post_id`, partagé par tous les modèles (ADR 0002) : 2504 questions de Train, 530 de Val, 539 de Test. <!-- source: reports/comparison.md#1 (n_train, n_val, n_test) -->

## Entraînement

- Configuration retenue (`configs/config.yaml`, `models.distilbert`) : `pretrained` = distilbert-base-uncased, `max_length` = 48, `learning_rate` = 5e-05, `batch_size` = 32, `max_epochs` = 25, `early_stopping_patience` = 3, `use_pos_weight` = False, `seeds` = [42, 43, 44]. <!-- source: reports/comparison.md#9 -->
- Arrêt anticipé sur le micro-F1 Val, 3 seeds, seuil par tag réglé sur Val (ADR 0004).
- Device `mps`, 811.8 s au total pour les 3 seeds. <!-- source: reports/comparison.md#test-results (Entraînement) et #12 -->

| Seed | Meilleure epoch | micro-F1 Val |
|---|---|---|
| 42 | 10 | 0.640 |
| 43 | 19 | 0.644 |
| 44 | 8 | 0.638 |

<!-- source: reports/comparison.md#9 (reports/val_metrics.json#models.distilbert.seeds.per_seed) -->

Moyenne ± écart-type (d'échantillon) : 0.641 ± 0.003. **Le modèle servi est la meilleure seed (seed 43, 0.644 sur Val).** <!-- source: reports/comparison.md#9 -->

### Reprise et checkpoints (T21)

- À la fin de chaque epoch, l'entraînement écrit dans `models/distilbert/checkpoints/seed-<n>/` un checkpoint `last` (poids, optimiseur, scheduler, états RNG) et un checkpoint `best` (meilleurs poids sur Val). Une seed terminée ne garde que `best`. Ce dossier est gitignoré, **exclu** de la taille du modèle et **non publié** sur le Hub.
- Reprise : `make train-bert-resume` (= `python -m stacktagger.train --model distilbert --resume`). Les seeds déjà terminées ne sont pas réentraînées. Sans `--resume`, les checkpoints existants sont supprimés (avertissement).
- Chaque checkpoint porte une empreinte (seed, labels, hyperparamètres, hash des données Train/Val) : si elle diffère, la reprise est refusée avec la liste des clés modifiées et rien n'est supprimé.
- Les métriques de ce document viennent de l'entraînement du livrable et restent inchangées : cette fonctionnalité n'a déclenché aucun réentraînement. Détails : `docs/architecture.md` (§ « Checkpoints et reprise »).

Configurations essayées (issue #8, micro-F1 Val sur 3 seeds), avec un critère fixé à l'avance : la moyenne des seeds, pas la meilleure seed. <!-- source: reports/distilbert_experiments.json#configs -->

| Configuration | Moyenne ± std | Meilleure seed | Durée (s) |
|---|---|---|---|
| 10 epochs, lr 5e-5 | 0.6251 ± 0.0060 | 0.6299 | 524 |
| **25 epochs, patience 3, lr 5e-5** (retenue) | 0.6406 ± 0.0034 | 0.6442 | 812 |
| 25 epochs, lr 1e-4, pos_weight | 0.6391 ± 0.0102 | 0.6500 | 950 |

<!-- source: reports/comparison.md#9 (tableau recopié tel quel) -->

La meilleure seed isolée (0.6500) appartient à une configuration non retenue : ce n'est pas le critère.

## Métriques sur le Test (539 questions)

<!-- source: reports/comparison.md#test-results (ligne M2 distilbert, recopiée telle quelle) -->
| Modèle | micro-F1 [IC95] | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP | Latence 1 titre p50 / p95 (ms) | Latence batch 32 p50 (ms) | Taille (Mo) | Entraînement (s, device) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M2 distilbert | 0.589 [0.555, 0.625] | 0.576 | **0.577** | 0.035 | 0.677 | 0.320 | 0.731 | 0.716 | 11 / 12.5 | 108 | 269 | 811.8 (mps) |

Le gras marque la meilleure valeur de la colonne parmi les 4 modèles : M2 a le meilleur samples-F1. Son micro-F1 Test est sous celui de M1 `tfidf_linear` (0.621), avec des IC95 qui se recouvrent. <!-- source: reports/comparison.md#test-results et #4 -->

**Objectif du PRD non atteint** : le PRD visait M1 + 0,03 en micro-F1 Test pour M2 (`docs/PRD.md` §6). Pistes d'explication, non démontrées : un Train de 2504 titres seulement, des titres très courts (8,1 mots en moyenne), et l'écart Val − Test le plus fort des 4 modèles (voir plus bas). <!-- source: reports/comparison.md#1 (n_train) ; docs/EDA_FINDINGS.md#2 (mots, moyenne) -->

## Métriques sur la Val (530 questions, meilleure seed, ont servi au réglage)

<!-- source: reports/val_metrics.json#models.distilbert (arrondi à 3 décimales, comme reports/comparison.md) -->
| micro-F1 | macro-F1 | samples-F1 | Hamming | P@1 | P@3 | R@3 | LRAP |
|---|---|---|---|---|---|---|---|
| 0.644 | 0.655 | 0.613 | 0.029 | 0.668 | 0.317 | 0.727 | 0.712 |

Écart Val − Test du micro-F1 : +0.055, soit 2.4 × |écart M0| (+0.051 contre la moyenne des 3 seeds) : le plus fort des 4 modèles, il dépasse la variation d'échantillonnage estimée par M0. Choisir la meilleure seed sur Val ajoute un choix de plus fait sur la Val. <!-- source: reports/comparison.md#val-test -->

## F1 par tag (Test)

- Meilleur tag : `jquery` (0.807). Pire tag : `database` (0.182). <!-- source: reports/comparison.md#5 -->
- Prédictions vides : aucun tag proposé pour 11.5 % des questions du Test, le taux le plus bas des 4 modèles. <!-- source: reports/error_analysis.json#insights[empty-predictions] -->
- `minilm_linear` et `distilbert` prédisent des ensembles de tags différents pour 358 questions sur 539 ; exactitude de l'ensemble : 39.9 % pour distilbert contre 30.4 % pour minilm_linear. <!-- source: reports/error_analysis.json#insights[minilm-distilbert-divergence] -->

## Limites

- **Coût** : 269 Mo sur disque, 811.8 s d'entraînement sur GPU Apple (`mps`), 11 ms en p50 pour 1 titre sur CPU et 108 ms pour un batch de 32, pour un micro-F1 Test inférieur à celui de M1. <!-- source: reports/comparison.md#test-results -->
- **Dépendances lourdes** : torch et transformers (extra `dl`) ; l'image Docker utilise torch CPU.
- **`max_length` = 48 tokens** : repris de l'EDA (titres de 150 caractères au plus), mais la longueur réelle en tokens n'a pas été mesurée (point noté dans l'issue #25).
- **Variance entre seeds** : la meilleure seed est servie ; une autre seed donnerait un modèle un peu différent (écart-type de 0.003 sur Val). <!-- source: reports/comparison.md#9 -->

## Biais

- **`uncased`** : la casse est perdue (`C` et `c`, `Java` et `java` sont identiques pour le modèle).
- **Données de 2009** : tags et vocabulaire de l'époque (`iphone`, `apache-flex`, `actionscript-3`).
- **Anglais seul** : `distilbert-base-uncased` est un modèle anglais, et il hérite des biais de ses données de pré-entraînement, non mesurés ici.
- **Déséquilibre** : de 505 occurrences pour `c#` à 55 pour `apache-flex` et `actionscript-3`. <!-- source: docs/EDA_FINDINGS.md#3 (Top-30 retenu) --> La configuration retenue n'utilise pas de `pos_weight` (`use_pos_weight` = False) ; seuls les seuils par tag compensent ce déséquilibre.
