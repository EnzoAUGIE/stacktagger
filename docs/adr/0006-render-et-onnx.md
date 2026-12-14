# Déploiement gratuit sur Render, avec l'encodeur MiniLM exécuté par ONNX Runtime

Les Hugging Face Spaces de T24 sont devenus payants (erreur 402). Il faut un autre hébergement gratuit pour l'API et la démo. Le plan Free de Render offre 512 Mo de RAM et 0,1 CPU, met un service en veille après 15 min sans trafic et perd son disque à chaque veille. L'image API avec torch CPU pèse 2,68 GB sur disque (`docs/deployment.md`) et charger torch ne laisse pas de marge dans ce budget.

## Décision

1. **Deux services web Docker sur Render** (`render.yaml`), déployés depuis `main` après le succès de la CI.
2. **L'API n'embarque ni torch ni sentence-transformers** : `minilm_linear` et la recherche de similarité encodent avec ONNX Runtime et `tokenizers`, derrière la même interface `TextEncoder`. Torch reste le moteur par défaut en local (`encoder.backend`).
3. **Encodeur servi en fp32.** La Parité sur Val (`reports/onnx_parity.json`) donne pour le fp32 le même micro-F1 que torch (0.6544) et les mêmes voisins ; l'int8 perd 0.045 de micro-F1 (0.6098), au-delà de la tolérance de 0.002 : il est rejeté et jamais publié. <!-- source: reports/onnx_parity.json -->
4. **Modèles téléchargés au démarrage à une révision épinglée**, et démarrage strict : un déploiement incomplet échoue au lieu de servir en Mode dégradé.
5. **Render sert `minilm_linear` et `naive`, sans `tfidf_linear`.** `STACKTAGGER_ENABLE_TFIDF=1` le réactive ; `render.yaml` le désactive explicitement (`0`). En local, `configs/serving.yaml` est inchangé sur ce point : `tfidf_linear` reste le repli de l'ADR 0005.
6. **Fichier de titres limité à 300 lignes sur Render, 1000 en local** (`max_batch_titles`, remplaçable par `STACKTAGGER_MAX_BATCH_TITLES`), et lot prédit par paquets de 64 (`batch_chunk_size`).
7. **Un thread par bibliothèque de calcul** (ONNX Runtime, OMP, MKL, OpenBLAS, tokenizers) et `MALLOC_ARENA_MAX=2`.

## Pourquoi `tfidf_linear` n'est pas servi

Deux premiers passages, 3 modèles contre la même API sans `tfidf_linear`, sous `--memory=512m --cpus=0.1`, avant les paquets de 64 et la limite de 300 lignes : <!-- source: reports/render_local.json#history -->

| | premier passage | second passage |
|---|---|---|
| `memory.peak`, 3 modèles | 512.0 MiB | 512.0 MiB |
| `memory.peak`, sans `tfidf_linear` | 491.1 MiB | 433.9 MiB |
| `/predict/compare` p50, 3 modèles | 2796.8 ms | 2807.1 ms |
| `/predict/compare` p50, sans `tfidf_linear` | 301.4 ms | 302.3 ms |

Avec les 3 modèles, le pic atteint la limite du conteneur aux deux passages. Sans `tfidf_linear`, il a été de 491.1 MiB au premier passage et de 433.9 MiB au second : retirer ce modèle ne suffisait pas à garantir une marge, d'où les réglages 6 et 7. `/predict/compare`, qu'appelle le premier onglet de la démo, est aussi bien plus rapide sans lui. <!-- source: reports/render_local.json#history -->

## Mémoire de la configuration retenue

Critère : aucun OOM et mémoire anonyme < 400 MiB sur 3 passages indépendants (conteneur neuf à chaque fois), `memory.peak` < 480 MiB sur au moins 2 passages. **Atteint.** Mesures locales arm64 du 14 décembre 2026. <!-- source: reports/render_local.json#passes -->

| | passage 1 | passage 2 | passage 3 |
|---|---|---|---|
| `memory.peak` | 425.1 MiB | 424.9 MiB | 423.6 MiB |
| Mémoire anonyme (maximum des 3 relevés) | 316.3 MiB | 316.4 MiB | 315.8 MiB |
| OOM | aucun | aucun | aucun |
| Fichier de 300 titres | 46.8 s | 45.6 s | 49.2 s |

<!-- source: reports/render_local.json#passes -->

La mémoire anonyme est relevée après le démarrage, après les requêtes et après le fichier : ce n'est pas un pic continu. Le fichier mesuré répète les titres d'exemple de la démo, qui sont courts : un fichier de titres proches de 300 caractères n'a pas été mesuré.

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
- Après une veille, le premier visiteur attend le Réveil : redémarrage par Render, téléchargement, puis chargement des modèles (48.4 à 51.1 s en local à 0,1 CPU, téléchargement non compris). Cela peut dépasser le délai de 90 s de l'UI, qui propose alors « Réessayer ». <!-- source: reports/render_local.json#passes -->
- Un fichier de plus de 300 titres est refusé (413, message affiché par la démo). Le délai de l'UI pour un fichier (180 s) reste au-dessus des durées mesurées pour 300 titres.
- Chaque nouvelle publication de modèles demande de mettre à jour la révision dans `render.yaml`.
- Après un réentraînement de l'encodeur, il faut réexporter l'ONNX et rejouer la Parité.
- Les chiffres viennent d'une machine arm64 ; Render tourne probablement en amd64.
