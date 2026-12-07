# uv et Python 3.11 arm64 natif, à l'exclusion de l'Anaconda x86 installé

La machine de développement est un MacBook Air M2 (16 Go) sur lequel un Anaconda **x86_64** tourne sous Rosetta. Un PyTorch x86 n'a pas accès au backend **MPS**, et le fine-tuning de DistilBERT (environ 2 500 titres de Train, 6 à 10 epochs) doit tenir en moins de 15 minutes. On gère donc Python et les dépendances **uniquement avec uv** : Python 3.11 arm64 téléchargé par uv, `pyproject.toml` + `uv.lock` versionnés, extras `dl`, `app`, `dev` et `extra`, toutes les commandes lancées via `uv run` ou le Makefile. `make setup` affiche l'architecture (`platform.machine()` doit valoir `arm64`) et `torch.backends.mps.is_available()`.

## Options envisagées

- **Anaconda déjà installé** : rejeté. Il tourne en x86 sous Rosetta, donc sans MPS, et il est lent.
- **pip + venv avec un Python système** : rejeté. Il n'y a pas de lockfile reproductible, et on risque de prendre un interpréteur x86 par erreur.
- **Poetry** : rejeté. Il est plus lent, et uv gère aussi l'installation de Python lui-même. Le cours et la CI (`astral-sh/setup-uv`) s'alignent sur uv.

## Conséquences

- Les extras séparent le lourd du léger : la CI n'installe que `dev` (sans `dl`), donc sans torch. Le code importé par les tests ne doit **jamais** importer torch, transformers ou sentence-transformers au chargement d'un module. C'est la raison des imports paresseux du registre de modèles.
- Toutes les dépendances prévisibles du projet sont déclarées dès T00, pour que les lots parallèles ne modifient pas `pyproject.toml` et `uv.lock` en même temps.
- Les images Docker (T12) utilisent torch **CPU** (index PyTorch CPU) et ne profitent donc pas de ce choix. C'est voulu : MPS ne sert qu'à l'entraînement local.
