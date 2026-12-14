---
title: StackTagger API
sdk: docker
app_port: 7860
pinned: false
short_description: API de recommandation de tags Stack Overflow
---

# StackTagger : API

API FastAPI du PoC StackTagger (cours EPF « From PoC to Prod »). Elle suggère des tags Stack Overflow à partir du titre d'une question.

Routes : `/health`, `/predict`, `/predict/batch`, `/predict/file`, `/predict/compare`, `/similar`, `/models`, `/docs`.

Les modèles ne sont pas dans l'image : ils sont téléchargés au démarrage depuis le dépôt `EnzoAUGIE/stacktagger-models` (variables `STACKTAGGER_MODELS_REPO` et `STACKTAGGER_MODELS_REVISION`). Si un modèle manque, l'API démarre en mode dégradé (`/health` renvoie `degraded`). DistilBERT n'est pas servi par défaut.

Le Space gratuit (CPU) se met en veille après une période d'inactivité : la première requête réveille le conteneur et peut prendre une à deux minutes.
