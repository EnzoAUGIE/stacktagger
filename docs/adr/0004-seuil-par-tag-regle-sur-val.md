# Un seuil de décision par tag, réglé sur Val, et un post-traitement identique pour tous les modèles

Les 30 labels sont très déséquilibrés (de 505 à 55 occurrences), et les modèles produisent des scores aux échelles différentes : la régression logistique `class_weight="balanced"` gonfle les probabilités, la sigmoïde de DistilBERT non. Un seuil global à 0,5 désavantagerait donc arbitrairement certains tags et certains modèles. L'EDA le montre déjà : sur la baseline éclair, le micro-F1 varie de 0,561 à 0,586 entre un seuil de 0,3 et un seuil de 0,5. Chaque modèle apprend donc **un seuil par tag** qui maximise le F1 de ce tag **sur Val**, avec une fonction partagée (`metrics.optimize_thresholds`, grille définie dans la config). Il sauvegarde ces seuils avec lui, et la règle `score >= seuil` est la même pour tous.

## Options envisagées

- **Seuil global à 0,5** : rejeté. Il pénalise les tags rares et les modèles mal calibrés.
- **Seuil global optimisé sur Val** : rejeté. Il compense mal le déséquilibre entre `c#` (505) et `actionscript-3` (55).
- **Toujours prédire les k premiers tags (sans seuil)** : rejeté comme règle de prédiction, parce qu'une question a en moyenne 1,335 label. On garde cette vue à travers les **métriques de classement** (P@1, P@3, R@3, LRAP), calculées sans seuil.

## Conséquences

- Un tag sans aucun exemple positif en Val, ou dont le meilleur F1 est nul, reçoit le seuil par défaut de la config (0,5).
- Il n'y a **pas de repli « au moins un tag »** : une prédiction peut être vide, et elle est comptée comme telle. L'ajouter plus tard serait une décision commune à tous les modèles, pas une astuce propre à l'un d'eux.
- Régler ces seuils sur Test serait une fuite. Les tests de `train.py` vérifient que l'entraînement ne lit jamais la part Test.
