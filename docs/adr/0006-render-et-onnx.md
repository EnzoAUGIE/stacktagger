# Déploiement gratuit sur Render, avec l'encodeur MiniLM exécuté par ONNX Runtime

Les Hugging Face Spaces de T24 sont devenus payants (erreur 402). Il faut un autre hébergement gratuit pour l'API et la démo. Le plan Free de Render offre 512 Mo de RAM et 0,1 CPU, met un service en veille après 15 min sans trafic et perd son disque à chaque veille. L'image API avec torch CPU pèse 2,68 GB sur disque (`docs/deployment.md`) et charger torch ne laisse pas de marge dans ce budget.

## Décision

1. **Deux services web Docker sur Render** (`render.yaml`), déployés depuis `main` après le succès de la CI.
2. **L'API n'embarque ni torch ni sentence-transformers** : `minilm_linear` et la recherche de similarité encodent avec ONNX Runtime et `tokenizers`, derrière la même interface `TextEncoder`. Torch reste le moteur par défaut en local (`encoder.backend`).
3. **Encodeur servi en fp32.** La Parité sur Val (`reports/onnx_parity.json`) donne pour le fp32 le même micro-F1 que torch (0.6544) et les mêmes voisins ; l'int8 perd 0.045 de micro-F1 (0.6098), au-delà de la tolérance de 0.002 : il est rejeté et jamais publié. <!-- source: reports/onnx_parity.json -->
4. **Modèles téléchargés au démarrage à une révision épinglée**, et démarrage strict : un déploiement incomplet échoue au lieu de servir en Mode dégradé.
5. **Les 3 modèles restent servis** (`minilm_linear`, `tfidf_linear`, `naive`), bien que l'objectif mémoire ne soit pas atteint avec eux. À confirmer après le premier déploiement.

## Mémoire : objectif non atteint

Objectif : pic < 450 MiB sous `--memory=512m --cpus=0.1`. Mesures locales arm64 du 14 décembre 2026. <!-- source: reports/render_local.json, reports/render_local_run1.json -->

| `memory.peak` | premier passage | second passage |
|---|---|---|
| 3 modèles | 512.0 MiB | 512.0 MiB |
| sans `tfidf_linear` | 491.1 MiB | 433.9 MiB |

Aucun conteneur n'a été tué. Au second passage, la mémoire anonyme après le lot de 1000 titres était de 368.6 MiB avec les 3 modèles et de 325.3 MiB sans `tfidf_linear` ; le reste du pic est du cache disque, que le noyau peut reprendre. <!-- source: reports/render_local.json -->

Pourquoi garder les 3 modèles malgré cela : servir `tfidf_linear` (le modèle de repli de l'ADR 0005) fait partie des critères d'acceptation de T26, et le retirer ne garantit pas l'objectif (un passage sur deux). Le prix est connu : `/predict/compare`, qu'appelle le premier onglet de la démo, a un p50 de 2807.1 ms avec les 3 modèles contre 302.3 ms sans `tfidf_linear`. <!-- source: reports/render_local.json --> Repli : retirer une entrée de `deploy/render/serving.yaml`.

## Options écartées

- **Spaces Hugging Face payants** : le projet vise un déploiement gratuit. Les fichiers restent comme alternative.
- **torch CPU sur Render** : trop lourd pour 512 Mo.
- **Quantification int8** : rejetée par la Parité.
- **`fromService` pour `API_URL`** : il donne un nom d'hôte du réseau privé, et un service Free ne peut pas recevoir de trafic privé. On utilise `sync: false`.
- **Ping « keep-alive »** contre la veille : consomme les heures gratuites et contourne l'esprit du plan.
- **Modèles téléchargés au build** : réduirait le réveil, mais lierait chaque changement de modèles à une reconstruction. À reconsidérer si le réveil est trop long sur Render.

## Conséquences

- Après une veille, le premier visiteur attend le Réveil : redémarrage par Render, téléchargement, puis chargement des modèles (de 50.9 à 61.5 s en local à 0,1 CPU sur les deux passages, téléchargement non compris). Cela peut dépasser le délai de 90 s de l'UI, qui propose alors « Réessayer ». <!-- source: reports/render_local.json -->
- Un lot de 1000 titres prend 154.5 s à 0,1 CPU ; `/health` a répondu pendant ce temps. <!-- source: reports/render_local.json -->
- Chaque nouvelle publication de modèles demande de mettre à jour la révision dans `render.yaml`.
- Après un réentraînement de l'encodeur, il faut réexporter l'ONNX et rejouer la Parité.
- Les chiffres viennent d'une machine arm64 ; Render tourne probablement en amd64.
