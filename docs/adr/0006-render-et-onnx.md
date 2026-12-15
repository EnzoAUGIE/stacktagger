# Déploiement gratuit sur Render, avec l'encodeur MiniLM exécuté par ONNX Runtime

Les Hugging Face Spaces de T24 sont devenus payants (erreur 402). Il faut un autre hébergement gratuit pour l'API et la démo. Le plan Free de Render offre 512 Mo de RAM et 0,1 CPU, met un service en veille après 15 min sans trafic et perd son disque à chaque veille. L'image API avec torch CPU pèse 2,68 GB sur disque (`docs/deployment.md`) et charger torch ne laisse pas de marge dans ce budget.

## Décision

1. **Deux services web Docker sur Render** (`render.yaml`), déployés depuis `main` après le succès de la CI.
2. **L'API n'embarque ni torch ni sentence-transformers** : `minilm_linear` et la recherche de similarité encodent avec ONNX Runtime et `tokenizers`, derrière la même interface `TextEncoder`. Torch reste le moteur par défaut en local (`encoder.backend`).
3. **Encodeur servi en fp32.** La Parité sur Val (`reports/onnx_parity.json`) donne pour le fp32 le même micro-F1 que torch (0.6544) et les mêmes voisins ; l'int8 perd 0.045 de micro-F1 (0.6098), au-delà de la tolérance de 0.002 : il est rejeté et jamais publié. <!-- source: reports/onnx_parity.json -->
4. **Modèles téléchargés au démarrage à une révision épinglée**, et démarrage strict : un déploiement incomplet échoue au lieu de servir en Mode dégradé.
5. **Render sert `minilm_linear` et `naive`, sans `tfidf_linear`.** `STACKTAGGER_ENABLE_TFIDF=1` le réactive ; `render.yaml` le désactive explicitement (`0`). En local, `configs/serving.yaml` est inchangé sur ce point : `tfidf_linear` reste le repli de l'ADR 0005.
6. **Fichier de titres limité à 100 lignes sur Render, 1000 en local** (`max_batch_titles`, remplaçable par `STACKTAGGER_MAX_BATCH_TITLES`), et lot prédit par paquets de 64 (`batch_chunk_size`).
7. **Un thread par bibliothèque de calcul** (ONNX Runtime, OMP, MKL, OpenBLAS, tokenizers) et `MALLOC_ARENA_MAX=2`.
8. **La mémoire d'une inférence est bornée** (voir plus bas) : budget de 1024 tokens avec padding (`encoder.onnx.max_batch_tokens`), une seule inférence à la fois, arène d'ONNX Runtime coupée (`encoder.onnx.cpu_mem_arena`) et `MALLOC_MMAP_THRESHOLD_=131072`.

## Pourquoi `tfidf_linear` n'est pas servi

Deux premiers passages, 3 modèles contre la même API sans `tfidf_linear`, sous `--memory=512m --cpus=0.1`, avant les paquets de 64 et la limite de lignes : <!-- source: reports/render_local.json#history -->

| | premier passage | second passage |
|---|---|---|
| `memory.peak`, 3 modèles | 512.0 MiB | 512.0 MiB |
| `memory.peak`, sans `tfidf_linear` | 491.1 MiB | 433.9 MiB |
| `/predict/compare` p50, 3 modèles | 2796.8 ms | 2807.1 ms |
| `/predict/compare` p50, sans `tfidf_linear` | 301.4 ms | 302.3 ms |

Avec les 3 modèles, le pic atteint la limite du conteneur aux deux passages. Sans `tfidf_linear`, il a été de 491.1 MiB au premier passage et de 433.9 MiB au second : retirer ce modèle ne suffisait pas à garantir une marge, d'où les réglages 6 à 8. `/predict/compare`, qu'appelle le premier onglet de la démo, est aussi bien plus rapide sans lui. <!-- source: reports/render_local.json#history -->

## Pourquoi borner la mémoire d'une inférence

Borner un paquet en nombre de titres ne suffisait pas : un paquet est complété (padding) jusqu'à son titre le plus long, et les activations croissent avec le carré de cette longueur. Pendant la mise au point, un fichier de 64 titres de ponctuation dense a tué le conteneur (OOM), alors que la mesure, faite avec des titres courts, ne le voyait pas. Cette observation n'est consignée dans aucun fichier de `reports/`.

Trois réglages ont été essayés pendant la mise au point : le budget de tokens, le seuil mmap fixe et la coupure de l'arène d'ONNX Runtime. Ces essais n'ont pas été consignés dans `reports/` : l'ADR n'en tire aucun chiffre et ne dit pas que chacun est nécessaire. Seule la configuration complète retenue est mesurée (section suivante). Le verrou « une inférence à la fois » n'a pas été essayé isolément. Le découpage des inférences ne change pas les scores (tests de non-régression du dépôt).

## Mémoire de la configuration retenue

Critère : aucun OOM et mémoire anonyme < 400 MiB sur 3 passages indépendants (conteneur neuf à chaque fois), `memory.peak` < 480 MiB sur au moins 2 passages. **Atteint.** Chaque passage envoie un fichier de 300 titres anglais de 290 à 298 caractères, un fichier de 64 titres de ponctuation dense de 299 caractères, puis deux fichiers denses de 32 titres en même temps. Mesures locales arm64 du 14 décembre 2026. <!-- source: reports/render_local.json#passes -->

| | passage 1 | passage 2 | passage 3 |
|---|---|---|---|
| `memory.peak` | 412.0 MiB | 409.0 MiB | 410.5 MiB |
| Mémoire anonyme (maximum des relevés) | 267.4 MiB | 268.7 MiB | 270.9 MiB |
| OOM | aucun | aucun | aucun |
| Fichier de 300 titres longs | 295.3 s | 273.4 s | 275.5 s |
| Fichier de 64 titres denses | 228.3 s | 213.8 s | 212.5 s |
| Deux fichiers denses simultanés | 213.3 s | 212.6 s | 215.2 s |

<!-- source: reports/render_local.json#passes -->

Les deux fichiers simultanés ne doublent pas le pic : il reste celui atteint avant eux, à peu de chose près. La mémoire anonyme est relevée après le démarrage, après les requêtes et après chaque fichier : ce n'est pas un pic continu. Un fichier de 300 titres denses n'a pas été mesuré (trop long à 0,1 CPU).

## Contrôle de la limite de 100 lignes

Une seule mesure, avec le script des passages (`scripts/measure_render.py --dense-file 100`), mêmes limites (`--memory=512m --cpus=0.1`), même image que les passages, un conteneur neuf : un fichier de 100 titres de ponctuation dense de 299 caractères, le pire cas. Réponse 200 pour les 100 titres en 363.5 s, soit moins que le délai de l'UI (600 s), sans OOM. La mémoire anonyme relevée à la fin est de 266.0 MiB, mais `memory.peak` (cache disque compris) atteint 512.0 MiB, la limite du conteneur : sur ce fichier, le critère `memory.peak` < 480 MiB des passages n'est pas tenu. Ce n'est qu'un passage, sans l'image reconstruite avec la limite de 100 lignes (la limite, à 300 dans l'image mesurée, n'intervient pas pour 100 titres). <!-- source: reports/render_local.json#limit_check -->

## Options écartées

- **Spaces Hugging Face payants** : le projet vise un déploiement gratuit. Les fichiers restent comme alternative.
- **torch CPU sur Render** : trop lourd pour 512 Mo.
- **Quantification int8** : rejetée par la Parité.
- **`fromService` pour `API_URL`** : il donne un nom d'hôte du réseau privé, et un service Free ne peut pas recevoir de trafic privé. On utilise `sync: false`.
- **Ping « keep-alive »** contre la veille : consomme les heures gratuites et contourne l'esprit du plan.
- **Continuer à servir les 3 modèles** : le pic atteint la limite de 512 Mo, sans aucune marge.
- **Modèles téléchargés au build** : réduirait le réveil, mais lierait chaque changement de modèles à une reconstruction. À reconsidérer si le réveil est trop long sur Render.

## Conséquences

- La comparaison de la démo en ligne ne montre que `minilm_linear` et `naive`. L'onglet des métriques Test garde tous les modèles.
- Après une veille, le premier visiteur attend le Réveil : redémarrage par Render, téléchargement, puis chargement des modèles (53.8 à 55.2 s en local à 0,1 CPU, téléchargement non compris). Cela peut dépasser le délai de 90 s de l'UI, qui propose alors « Réessayer ». <!-- source: reports/render_local.json#passes -->
- Un fichier de plus de 100 titres est refusé sur Render (413, message affiché par la démo). La limite a été ramenée de 300 à 100 après les mesures ci-dessus, faites avec 300 : un fichier de 300 titres longs prenait jusqu'à 295.3 s et un fichier de 300 titres denses n'a jamais été mesuré. <!-- source: reports/render_local.json#passes -->
- Des titres longs sont lents à 0,1 CPU. Le délai de l'UI pour un fichier reste à 600 s ; au-delà, la démo demande de réduire le nombre de lignes. Après l'abandon de la démo, le calcul continue côté API et retarde les autres requêtes jusqu'à sa fin.
- Les inférences passent une par une : une requête unitaire reçue pendant un fichier attend la fin de l'inférence en cours, et deux fichiers simultanés se partagent le CPU (chacun dure environ deux fois plus longtemps). Ce cas n'a pas été mesuré avec deux fichiers de 300 titres.
- Chaque nouvelle publication de modèles demande de mettre à jour la révision dans `render.yaml`.
- Après un réentraînement de l'encodeur, il faut réexporter l'ONNX et rejouer la Parité.
- Les chiffres viennent d'une machine arm64 ; Render tourne probablement en amd64.
