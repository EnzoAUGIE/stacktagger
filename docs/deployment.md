# Déploiement Docker — StackTagger (T12)

L'API FastAPI et la démo Streamlit tournent chacune dans leur conteneur. Une interface MLflow est disponible en option, sous un profil. Les images ne contiennent **aucun modèle** : `models/` et `reports/` sont montés en lecture seule depuis l'hôte.

## Prérequis

- **Docker Desktop installé et démarré.** `docker info` doit répondre sans erreur. Sur le MacBook M2, les images sont construites en arm64 natif.
- **Modèles entraînés dans `models/`** : `make train-baseline`, `make train-bert` et `make index`. Sans eux, l'API démarre quand même, en Mode dégradé (voir Dépannage).
- **Rapports dans `reports/`**, dont `reports/val_metrics.json` : `make evaluate` (ou `make val-summary` pour ce seul fichier). Ils sont versionnés, donc déjà présents après un `git clone`.

## Commandes

| Action | Commande |
|---|---|
| Construire et lancer l'API (:8000) et la démo (:8501) | `make docker` (= `docker compose up --build`) |
| Suivre les logs | `make docker-logs` (= `docker compose logs -f`) |
| Arrêter et supprimer les conteneurs | `make docker-down` (= `docker compose down`) |
| Ajouter l'interface MLflow (:5000) | `docker compose --profile mlflow up --build` |
| Vérifier la configuration compose | `docker compose config -q` |

Une fois lancés :

- API : <http://localhost:8000/health> et <http://localhost:8000/docs> ;
- démo : <http://localhost:8501> ;
- MLflow (profil `mlflow`) : <http://localhost:5000>.

La démo ne démarre qu'une fois l'API `healthy` (`depends_on: condition: service_healthy`) : l'API charge tous les modèles et réchauffe l'encodeur MiniLM au démarrage, sur CPU.

## Services

```mermaid
flowchart LR
    user([Navigateur])
    subgraph compose["docker compose (projet stacktagger)"]
        app["app<br/>Streamlit :8501<br/>image stacktagger-app:local"]
        api["api<br/>FastAPI :8000<br/>image stacktagger-api:local"]
        mlflow["mlflow (profil mlflow)<br/>MLflow UI :5000<br/>image stacktagger-api:local"]
    end
    models[("./models (ro)")]
    reports[("./reports (ro)")]
    mlruns[("./mlruns (rw)")]
    user --> app
    user --> api
    user -. profil mlflow .-> mlflow
    app -- "API_URL=http://api:8000" --> api
    api --- models
    api --- reports
    app --- reports
    mlflow --- mlruns
```

| Service | Image | Port | Volumes | Particularités |
|---|---|---|---|---|
| `api` | `docker/api.Dockerfile` | 8000 | `./models:/app/models:ro`, `./reports:/app/reports:ro` | `init: true`, `restart: unless-stopped`, `stop_grace_period: 20s`, HEALTHCHECK sur `/health` |
| `app` | `docker/app.Dockerfile` | 8501 | `./reports:/app/reports:ro` **uniquement** | `API_URL=http://api:8000`, `REPORTS_DIR=/app/reports`, démarre quand `api` est healthy, HEALTHCHECK sur `/_stcore/health` |
| `mlflow` | même image que `api` | 5000 | `./mlruns:/app/mlruns` (écriture) | `profiles: [mlflow]`, HEALTHCHECK sur `/health` du port 5000 |

La démo ne lit jamais `models/` : elle obtient les prédictions de l'API et les chiffres des rapports de `reports/` (voir `docs/architecture.md`, §13).

## Images

**`stacktagger-api`** (`docker/api.Dockerfile`), multi-stage sur `python:3.11-slim` :

- l'étage builder construit un venv `/opt/venv` avec uv (version épinglée par `ARG UV_VERSION`, jamais `latest`) ;
- l'étage runtime ne copie que ce venv, `src/` et `configs/`, et tourne sous l'utilisateur non root `stacktagger` (uid 10001) ;
- `CMD ["python", "-m", "stacktagger.api.main"]` en forme exec, pour que SIGTERM atteigne bien uvicorn ;
- `HEALTHCHECK` sur `http://127.0.0.1:8000/health`, avec `start-period` de 120 s pour couvrir le chargement des modèles ;
- variables : `HF_HUB_OFFLINE=1` et `TRANSFORMERS_OFFLINE=1` (aucun téléchargement Hugging Face : les modèles sont lus dans `models/`), `TOKENIZERS_PARALLELISM=false`, `STACKTAGGER_CONFIG=/app/configs/config.yaml` (les chemins `paths.*` se résolvent sous `/app`), `HF_HOME` et `MPLCONFIGDIR` sous `/tmp` (accessibles en écriture par l'utilisateur non root).

**`stacktagger-app`** (`docker/app.Dockerfile`), multi-stage sur `python:3.11-slim` :

- seuls `streamlit` et ses dépendances (`requests`, `pandas`, `altair`…) sont installés, contraints aux versions de `uv.lock` ;
- le build échoue si torch, mlflow ou scikit-learn sont présents, ou si `stacktagger.app_client` et `stacktagger.app_reports` ne s'importent pas ;
- utilisateur non root (uid 10001), `HEALTHCHECK` sur `/_stcore/health`, `CMD` en forme exec ;
- aucune variable `MODELS_DIR`.

Le contexte de build est filtré par `.dockerignore` en **liste blanche** : seuls `src/`, `app/`, `configs/`, `pyproject.toml`, `uv.lock` et `README.md` sont envoyés au daemon. `data/`, `models/`, `reports/`, `mlruns/`, `.venv`, `.git`, `notebooks/`, `.claude/` et `.env*` n'entrent jamais dans une image.

### Tailles et temps de démarrage

Mesures du 7 décembre 2026 sur MacBook Air M2 (16 Go, images arm64), Docker Engine 29.10.1, Docker Compose v5.8.1, avec les vrais `models/` montés (4 modèles et index de similarité chargés, `/health` à `"ok"`).

| Image | Taille (`docker image ls`, arm64 M2) | Temps jusqu'à `healthy` |
|---|---|---|
| `stacktagger-api:local` | 2,68 GB sur disque (569 MB de contenu compressé) | 5,1 s après le démarrage du conteneur (2 mesures sur 2), dont 3,3 à 3,7 s jusqu'à `Application startup complete.` |
| `stacktagger-app:local` | 838 MB sur disque (185 MB de contenu compressé) | 5,1 s après son propre démarrage, soit 10,7 s après le démarrage de l'API (2 mesures sur 2) |

- **Taille** : colonnes `DISK USAGE` et `CONTENT SIZE` de `docker images` ; `docker image ls --format '{{.Size}}'` affiche la première (2.68GB et 838MB).
- **Temps jusqu'à `healthy`** : écart entre `State.StartedAt` et la première sonde réussie de `State.Health.Log` (`docker inspect`). Dans les deux mesures, la première sonde a eu lieu 5,1 s après le démarrage et a réussi : le temps mesuré est donc borné par l'horaire de cette sonde, pas par le chargement des modèles. Le chargement réel des modèles se lit dans les logs de l'API. Ces mesures sont faites avec les fichiers des modèles déjà dans le cache disque de l'hôte : un premier démarrage après redémarrage de la machine peut être plus lent.
- **Temps de build** : `docker compose build` des deux images a pris 7 s avec le cache de build déjà rempli (toutes les étapes `CACHED`). Un build à froid (`--no-cache`, avec téléchargement de torch CPU) n'a pas été mesuré.
- **Arrêt** : `docker compose stop` a pris 0,9 s. Codes de sortie : 143 pour `api` (voir ci-dessous), 0 pour `app`.

## Choix de torch CPU

Sous Linux, `uv.lock` résout `torch` depuis PyPI, ce qui tire `triton` et une dizaine de paquets `nvidia-*` / `cuda-*` (plusieurs Go) inutiles sans GPU. L'image API installe donc torch **CPU**, sans modifier `uv.lock` ni `pyproject.toml` (méthode A) :

1. `uv export --frozen --no-dev --extra dl …` exporte les versions exactes du lock (base + extra `dl`) ;
2. la version de torch est lue dans cet export : elle **vient du lock**, et le build échoue si elle est absente ;
3. `torch`, `triton`, `nvidia-*` et `cuda-*` sont retirés de la liste ;
4. torch est installé en `--no-deps` depuis `https://download.pytorch.org/whl/cpu` ; le spécificateur `torch==X.Y.Z` accepte la variante `X.Y.Z+cpu` (PEP 440), en amd64 comme en arm64 ;
5. le reste est installé en `--no-deps` depuis PyPI, aux versions du lock ;
6. garde-fous qui font échouer le build : `uv pip check`, `torch.version.cuda is None`, aucun paquet `nvidia-*`, `cuda-*` ou `triton` installé.

| Option | Verdict |
|---|---|
| A. Export du lock + torch depuis l'index CPU en `--no-deps` | **retenue** : lock et pyproject intacts, versions du lock, version de torch dérivée du lock, rien ne transite par CUDA |
| B. `[tool.uv.sources]` torch → index CPU | rejetée : modifie `pyproject.toml` et `uv.lock`, et forcerait torch CPU sous Linux, donc aussi sur Colab (le notebook `colab_train_distilbert.ipynb` fait `uv sync --extra dl` et a besoin de CUDA) |
| C. `uv pip install --torch-backend=cpu` | rejetée : option encore en preview, version moins maîtrisée |
| D. `uv sync` puis désinstallation de nvidia / triton | rejetée : plusieurs Go de CUDA téléchargés pour rien (connexion parfois limitée) |

L'image de la démo n'a pas besoin de torch du tout : elle n'appelle que l'API.

## Arrêt propre (SIGTERM) et #25

- `init: true` (tini) relaie SIGTERM à uvicorn, qui termine ses requêtes et exécute l'arrêt de l'application (log `Application shutdown complete.`). La `CMD` en forme exec garantit que Python reçoit le signal (pas de shell intermédiaire). `stop_grace_period: 20s` laisse le temps de l'arrêt avant SIGKILL.
- **Code de sortie : 143, pas 0.** Depuis la version 0.29, uvicorn relance le signal reçu une fois son arrêt propre terminé (`Server.capture_signals` → `signal.raise_signal`) : le processus se termine donc « par SIGTERM », ce que Docker rapporte comme 143 (128 + 15). C'est un arrêt propre ; un arrêt forcé après `stop_grace_period` donnerait 137 (SIGKILL). Le job CI accepte 0 ou 143 et exige la ligne `Application shutdown complete`. Obtenir 0 demanderait de modifier `stacktagger.api.main` (hors du périmètre de T12).
- À l'arrêt, le sous-processus `multiprocessing.resource_tracker` émettait 2 lignes non JSON (`UserWarning: resource_tracker: There appear to be N leaked semaphore objects…` puis `warnings.warn(`), qui cassaient le format « 100 % JSON » des logs. L'image API les supprime par un filtre ciblé, hérité par le sous-processus : `PYTHONWARNINGS=ignore::UserWarning:multiprocessing.resource_tracker`. Repli si ce filtre ne suffisait pas : `ignore:resource_tracker:UserWarning` (filtre sur le message).
- La fuite de sémaphores elle-même n'est pas corrigée ici : elle reste suivie dans l'issue #25. Lors de la mise au point de T12, ces 2 lignes ne sont pas apparues dans le conteneur, même sans le filtre : il est conservé par précaution.
- Vérification :

  ```bash
  docker compose stop api
  docker inspect -f '{{.State.ExitCode}}' $(docker compose ps -aq api)    # 143 (ou 0), jamais 137
  docker compose logs --no-log-prefix api | python3 -c "import sys, json; [json.loads(l) for l in sys.stdin if l.strip()]; print('JSON ok')"
  ```

## Limites de MLflow en conteneur

- Le service `mlflow` lit `mlruns/mlflow.db` (SQLite) monté en écriture. Les chemins d'artefacts sont stockés **en absolu côté hôte** par `make train-*` : l'interface affiche runs, paramètres et métriques, mais les artefacts peuvent ne pas s'ouvrir depuis le conteneur. Pour les artefacts, utiliser `make mlflow` sur l'hôte.
- Le conteneur tourne sous l'uid 10001 : voir Dépannage pour les droits d'écriture sous Linux.

## Intégration continue

Le job `docker` de `.github/workflows/ci.yml` construit les deux images avec buildx (sans push, cache GHA par image), vérifie torch CPU, l'utilisateur non root et l'absence de torch dans l'image app, démarre l'API **sans modèles** avec `--init`, attend l'état `healthy`, vérifie que `/health` répond 200 avec `status: "degraded"`, puis l'arrête (`docker stop` : code 0 ou 143, arrêt de l'application journalisé, logs 100 % JSON).

## Dépannage

| Symptôme | Cause | Solution |
|---|---|---|
| `Cannot connect to the Docker daemon` / `docker info` en erreur | Docker Desktop n'est pas démarré | lancer Docker Desktop, attendre qu'il soit prêt, puis relancer `make docker` |
| `Bind for 0.0.0.0:8000 failed: port is already allocated` (ou 8501, 5000) | un autre processus utilise le port (souvent `make serve`, `make app` ou `make mlflow` sur l'hôte) | arrêter ce processus (`lsof -i :8000` pour le trouver), ou changer le port hôte dans `docker-compose.yml` (`"8001:8000"`) |
| Sur macOS, `localhost:5000` répond 403 ou le service `mlflow` ne démarre pas (`address already in use`) | le Récepteur AirPlay de macOS (processus `ControlCenter`) écoute déjà sur le port 5000 | désactiver le Récepteur AirPlay (Réglages Système → Général → AirDrop et Handoff), ou publier MLflow sur un autre port hôte : `docker compose --profile mlflow run -d -p 5001:5000 mlflow` |
| `/health` renvoie `"status": "degraded"`, la démo signale des modèles indisponibles | `models/` absent ou incomplet sur l'hôte (Mode dégradé) | entraîner les modèles (`make train-baseline`, `make train-bert`, `make index`), puis `docker compose restart api` |
| La démo met longtemps à apparaître | elle attend que l'API soit `healthy` (chargement des modèles sur CPU) | `make docker-logs` pour suivre le démarrage de l'API |
| L'onglet 3 affiche « val indisponible » | `reports/val_metrics.json` absent ou de version inconnue | `make val-summary` sur l'hôte (les conteneurs lisent `reports/` en direct) |
| L'onglet 3 affiche « Aucun rapport trouvé » | `reports/metrics/` vide | `make evaluate` sur l'hôte |
| `mlflow` échoue avec `Permission denied` ou `readonly database` (Linux) | `mlruns/` n'est pas accessible en écriture par l'uid 10001 du conteneur (Docker Desktop sur macOS n'est pas concerné) | donner les droits au groupe ou à l'uid 10001 (par exemple `sudo chown -R 10001 mlruns`), ou lancer `make mlflow` sur l'hôte |
| La démo affiche « API injoignable » | conteneur `api` arrêté ou en redémarrage | `docker compose ps`, puis `make docker-logs` |
