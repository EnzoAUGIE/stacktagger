---
title: StackTagger
sdk: docker
app_port: 7860
pinned: false
short_description: Démo de recommandation de tags Stack Overflow
---

# StackTagger : démo

Démo Streamlit du PoC StackTagger (cours EPF « From PoC to Prod »). Elle appelle l'API du Space `EnzoAUGIE/stacktagger-api` (variable `API_URL`).

Si l'API dort ou démarre, la démo l'indique et propose un bouton « Réessayer ».
