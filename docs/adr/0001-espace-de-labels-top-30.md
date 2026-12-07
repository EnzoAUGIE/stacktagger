# Espace de labels restreint aux 30 tags les plus fréquents

Le jeu compte 682 tags distincts (681 hors `null`), avec une très longue traîne : seuls 55 tags ont au moins 30 occurrences (`docs/EDA_FINDINGS.md` §3). On ne prédit que le **Top-30** (clé `labels.top_k: 30`). Le 30e tag a encore 55 occurrences, ce qui laisse environ 8 exemples par tag en Val et en Test avec un split 70/15/15. Le Top-30 couvre 3 573 questions sur 4 609 (77,5 %). Les 1 036 questions qui n'ont aucun tag du Top-30 sont exclues de l'entraînement et de l'évaluation, mais elles restent dans l'index de similarité.

## Options envisagées

| Top-K | Fréquence du K-ième | Questions couvertes | Pourquoi rejeté / retenu |
|---|---|---|---|
| 10 | 190 | 2 599 (56,4 %) | Rejeté : on perd près de la moitié des questions et des tags utiles (`css`, `android`, `django`…). |
| 20 | 90 | 3 272 (71,0 %) | Rejeté : il couvre 6,5 points de moins que K=30, pour un gain de robustesse dont on n'a pas besoin. |
| **30** | **55** | **3 573 (77,5 %)** | **Retenu : chaque tag garde environ 8 exemples en Val et en Test (55 × 15 %), et la couverture est de 77,5 %.** |
| 50 | 33 | 3 847 (83,5 %) | Rejeté : les tags à 33 occurrences n'auraient qu'environ 5 exemples en Val et en Test. Les seuils par tag et le F1 par tag deviendraient du bruit. |
| 682 (tous) | 1 | 4 609 | Rejeté : la plupart des tags n'ont qu'une poignée d'exemples, ce qui rend impossible tout apprentissage ou toute évaluation. C'est un non-objectif explicite du PRD (§2). |

## Conséquences

- Le Top-30 est calculé **une seule fois, sur les 4 609 questions**, avant le split. Il est figé dans `data/processed/labels.json` et tous les modèles le partagent. Choisir l'espace de labels sur tout le jeu, Test compris, n'expose que la fréquence des tags et pas leur association aux titres. On l'accepte pour garantir que le split stratifié voie les 30 tags.
- L'ordre des labels (fréquence décroissante, puis nom croissant en cas d'égalité) fait partie du contrat : c'est l'ordre des colonnes de `Y` et de `predict_proba`. Il y a une égalité à la frontière (`apache-flex` et `actionscript-3`, tous deux à 55). Le départage par nom rend l'ordre déterministe. Le critère de contrôle est d'obtenir exactement 3 573 questions.
- Changer K plus tard oblige à régénérer `data/processed/`, à réentraîner tous les modèles et à refaire le rapport. C'est pour cela que cette décision est difficile à défaire.
