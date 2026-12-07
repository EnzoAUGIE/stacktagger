# Critère de recommandation de mise en production : Test seul, égalité statistique départagée par le classement puis la latence

Quatre modèles sont comparés, et il faut en désigner un pour la production et un pour le repli (`configs/serving.yaml`). Le glossaire fait du micro-F1 Test la **Métrique principale** qui départage les modèles. Or, sur ce Test de 539 questions, les intervalles de confiance du micro-F1 des deux meilleurs modèles se recouvrent largement : un écart de quelques millièmes ne dit pas lequel est meilleur. Décision d'Enzo, fixée avant de rédiger la recommandation. En toute transparence : ce critère a été formulé **après** lecture des résultats de Test ; il n'a entraîné aucun réglage ni aucune nouvelle évaluation. Le critère :

1. **La recommandation s'argumente uniquement sur le Test.** La Val a servi au réglage (seuils par tag, hyperparamètres, arrêt anticipé, choix de la seed) : un meilleur score de Val n'est pas un argument (malédiction du gagnant, voir `reports/comparison.md` §3).
2. **Si le micro-F1 Test est statistiquement à égalité**, c'est-à-dire si les IC95 bootstrap se recouvrent, on départage par les **métriques de classement liées à l'usage produit** : la démo et l'API suggèrent quelques tags, donc on regarde P@1 (le premier tag suggéré est-il juste ?) puis R@3 (les 3 premiers tags couvrent-ils les vrais tags ?).
3. **Puis par la latence** (p50 sur 1 titre, CPU).
4. **La taille sur disque est un compromis assumé**, pas un critère éliminatoire, tant qu'elle reste compatible avec une image Docker CPU.

Si les IC95 ne se recouvrent pas, le micro-F1 Test décide seul, comme le dit le glossaire.

## Application

Les chiffres viennent du bloc `recommendation` de `reports/comparison.md`, généré depuis `reports/metrics/*.json`.

- Les IC95 du micro-F1 Test se recouvrent : [0.589, 0.644] pour `minilm_linear`, [0.590, 0.655] pour `tfidf_linear`. <!-- source: reports/comparison.md#recommendation (reports/metrics/*.json#robustness.micro_f1_ci95) --> `tfidf_linear` est **légèrement devant** en micro-F1 (0.621 contre 0.616, écart 0.005) : c'est dit tel quel, mais l'écart n'est pas significatif. <!-- source: reports/comparison.md#recommendation (classification.micro_f1) -->
- Classement : P@1 0.698 contre 0.662, R@3 0.807 contre 0.725, à l'avantage de `minilm_linear`. <!-- source: reports/comparison.md#recommendation (ranking.precision_at_1, ranking.recall_at_3) -->
- Latence : `minilm_linear` est ×7.7 plus rapide (5.55 ms contre 42.5 ms en p50 sur 1 titre). <!-- source: reports/comparison.md#recommendation (ops.latency_ms.single.p50) --> Cause structurelle : la tête de `tfidf_linear` (classifieur retenu `linear_svc_calibrated`) contient, pour chacun des 30 tags, un `CalibratedClassifierCV` (un classifieur calibré par pli de validation croisée), tous évalués séquentiellement à chaque appel ; `n_jobs` n'agit que sur l'ajustement (`fit`), pas sur la prédiction. <!-- source: reports/comparison.md#recommendation --> Le départage repose d'abord sur le classement ; la latence ne vient qu'ensuite.
- Taille : `minilm_linear` est ×2.2 plus volumineux (91.9 Mo contre 41.5 Mo, l'encodeur pré-entraîné embarqué compris). <!-- source: reports/comparison.md#recommendation (ops.model_size_mb) -->

Résultat : **`minilm_linear` en production, `tfidf_linear` en repli**, ce que déclarent `default_model` et l'ordre de `models` dans `configs/serving.yaml`.

## Options envisagées

- **Le meilleur micro-F1 Test l'emporte, quel que soit l'écart** : rejeté. L'écart de 0.005 est bien plus petit que la largeur des IC95, et le gagnant pourrait changer d'un tirage de Test à l'autre. Ce serait choisir sur du bruit.
- **Le meilleur micro-F1 Val l'emporte** : rejeté. La Val a servi à régler chaque modèle : les trois modèles à recherche d'hyperparamètres sont moins bons sur le Test que sur la Val (écarts Val − Test positifs, §3 du rapport). `minilm_linear` y est d'ailleurs devant (0.654 contre 0.640 pour `tfidf_linear`), mais cela ne prouve rien. <!-- source: reports/comparison.md#val-test (reports/val_metrics.json#models.*.classification.micro_f1) -->
- **Départager d'abord par la latence** : rejeté. À qualité égale, ce que l'utilisateur voit en premier est la liste de tags suggérés : la qualité du classement passe avant la vitesse, qui ne départage qu'en dernier.
- **Un test statistique apparié** (bootstrap apparié des deux modèles sur les mêmes questions) : plus juste que le recouvrement d'IC95, mais pas encore implémenté. Il est noté comme amélioration ; le critère reste valable, seule la définition de « à égalité » deviendrait plus fine.

## Conséquences

- La phrase du glossaire « la Métrique principale départage les modèles » ne vaut que hors égalité statistique ; `CONTEXT.md` devra le préciser.
- Le choix reste une décision humaine, inscrite dans `configs/serving.yaml`. Le code de `report.py` vérifie l'argumentaire à chaque génération (recouvrement des IC95, avance en P@1 et en R@3, latence) à partir des JSON : si un réentraînement change les chiffres et qu'une étape ne tient plus, le rapport régénéré le signale au lieu de recopier l'ancien argumentaire.
- Changer de modèle servi se fait dans `configs/serving.yaml`, sans toucher au code ; le rapport et la démo relisent ce fichier.
- Le coût de cette recommandation est connu : un modèle ×2.2 plus volumineux, qui dépend d'un encodeur pré-entraîné embarqué (`models/minilm_linear/encoder/`).
