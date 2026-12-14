---
title: StackTagger
sdk: docker
app_port: 7860
pinned: false
short_description: Démo de recommandation de tags Stack Overflow
---

# StackTagger : démo

> **Alternative payante.** La création de ces Spaces renvoie désormais une erreur 402 : le déploiement gratuit du projet se fait sur Render (voir `docs/deployment.md`, section Render). Les fichiers sont conservés pour un compte Hugging Face payant.

Démo Streamlit du PoC StackTagger (cours EPF « From PoC to Prod »). Elle appelle l'API du Space `EnzoAUGIE/stacktagger-api` (variable `API_URL`).

Si l'API dort ou démarre, la démo l'indique et propose un bouton « Réessayer ».
