# Split unique, stratifié itératif multi-label, au niveau de la question

Le CSV est au format long (9 999 lignes pour 4 609 questions, de 1 à 5 lignes par question). Un découpage par ligne mettrait la même question, donc le même titre, dans plusieurs parts : une fuite directe. On découpe donc **les 3 573 questions étiquetées par `post_id`**, en 70 / 15 / 15 (Train / Val / Test), avec `MultilabelStratifiedShuffleSplit` (paquet `iterative-stratification`) et une seed issue de la config (42). Les ids sont écrits une seule fois dans `data/processed/splits.json`, que tous les modèles relisent.

## Options envisagées

- **Split aléatoire simple (comme la baseline éclair de l'EDA, 80/20, non stratifié)** : rejeté. Avec 30 labels déséquilibrés (de 505 à 55 occurrences) et 1,335 label par question en moyenne, un tirage aléatoire peut laisser un tag rare avec très peu d'exemples en Val ou en Test. Les seuils par tag et le F1 par tag deviendraient alors instables.
- **Stratification sur le premier tag seulement (`StratifiedShuffleSplit`)** : rejetée, parce qu'elle ignore les 1 033 questions qui ont plusieurs labels (890 avec 2, 123 avec 3, 18 avec 4, 2 avec 5) et les fortes co-occurrences comme (`.net`, `c#`) à 104 ou (`mysql`, `php`) à 71.
- **Validation croisée k-fold** : rejetée pour le PoC. Elle multiplie par k le coût de fine-tuning de DistilBERT sur un MacBook Air M2. La robustesse est mesurée autrement, par un IC95 bootstrap sur le Test et par 3 seeds pour M2.
- **Un split par modèle** : rejeté. Les modèles ne seraient plus comparables.

## Conséquences

- Le split se fait en deux appels : d'abord Train contre le reste (30 %), puis le reste coupé en deux (Val et Test). Les tailles sont donc approximatives, observées : 2 504 / 530 / 539.
- Des tests vérifient qu'**aucun `post_id` n'est partagé** entre deux parts, que l'union des trois parts fait exactement les 3 573 questions étiquetées, et que **chacun des 30 labels est présent dans chaque part**.
- Le seul titre en double du jeu (« Help with SELECT statement », 2 `post_id` distincts) peut tomber dans deux parts différentes. On l'accepte : ce sont deux questions distinctes.
- Refaire le split invalide tous les modèles entraînés et toutes les métriques déjà produites.
