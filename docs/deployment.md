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

Le contexte de build est filtré par `.dockerignore` en **liste blanche** : seuls `src/`, `app/`, `configs/`, `pyproject.toml`, `uv.lock`, `README.md`, `deploy/render/` et les JSON de `reports/` lus par les images Render (`reports/metrics/`, `val_metrics.json`, `similarity.json`) sont envoyés au daemon. `data/`, `models/`, `mlruns/`, `.venv`, `.git`, `notebooks/`, `.claude/` et `.env*` n'entrent jamais dans une image.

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

Sous Linux, `uv.lock` résout `torch` depuis PyPI, ce qui tire `triton` et une dizaine de paquets `nvidia-*` / `cuda-*` (plusieurs Go) inutiles sans GPU. L'image API installe donc torch **CPU**, sans modifier les versions de `uv.lock` (méthode A) :

1. `uv export --frozen --no-dev --extra dl …` exporte les versions exactes du lock (base + extra `dl`), **avec leurs hashes** ;
2. la version de torch est lue dans cet export : elle **vient du lock**, et le build échoue si elle est absente ;
3. `torch`, `triton`, `nvidia-*` et `cuda-*` sont retirés de la liste (entrées multilignes : `awk`) ;
4. torch est installé en `--no-deps --no-build` depuis `https://download.pytorch.org/whl/cpu` ; le spécificateur `torch==X.Y.Z` accepte la variante `X.Y.Z+cpu` (PEP 440), en amd64 comme en arm64. **Exception** : sans `--require-hashes`, car le lock ne contient que les hashes des roues CUDA de PyPI, pas ceux des roues `+cpu` de l'index PyTorch ;
5. le reste est installé en `--no-deps --no-build --require-hashes` depuis PyPI, aux versions et hashes du lock (roues seulement, aucun script de build exécuté) ;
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

Le job `render` construit les deux images Render (sans push), vérifie l'absence de torch et l'utilisateur non root, puis les démarre avec `--network none` : mode dégradé sans modèles (démarrage non strict), échec attendu en démarrage strict, puis `/health` à `ok` et `/predict` avec des modèles factices (`tests/fixtures/build_smoke_models.py`).

## Render (T26)

Déploiement gratuit retenu : deux services web Docker sur [Render](https://render.com), plan Free, décrits par `render.yaml` (voir l'[ADR 0006](adr/0006-render-et-onnx.md)). **Ni la CI ni un agent ne publient** : la publication sur le Hub, le push et la création des services sont faits à la main par le propriétaire des comptes.

| Service | Image | Contenu | Sonde |
|---|---|---|---|
| `stacktagger-api` | `deploy/render/api.Dockerfile` | API avec l'encodeur MiniLM en ONNX Runtime, sans torch ; modèles téléchargés du Hub au démarrage, à la révision épinglée | `/health` |
| `stacktagger-ui` | `deploy/render/ui.Dockerfile` | démo Streamlit ; appelle l'API via `API_URL` | `/_stcore/health` |

Limites du plan Free (documentation Render consultée le 14 décembre 2026, à revérifier) : 512 Mo de RAM, 0,1 CPU, mise en veille après 15 min sans trafic, réveil d'environ 1 min, système de fichiers éphémère (les modèles sont retéléchargés à chaque réveil), 750 h d'instance par mois.

### Pas à pas

```bash
# 1. Exporter l'encodeur en ONNX puis vérifier la parité sur Val (extras dl et extra)
make setup-extra
make export-onnx
make onnx-parity          # reports/onnx_parity.json ; encoder.onnx.file doit suivre sa décision

# 2. Publier l'ONNX seul (connexion Hugging Face faite par vous : hf auth login)
uv run python scripts/publish_models_hf.py --onnx            # essai à blanc
uv run python scripts/publish_models_hf.py --onnx --push     # affiche le SHA de la nouvelle révision

# 3. Vérifier la révision (lecture seule)
uv run python scripts/publish_models_hf.py --verify-revision <SHA>
```

4. Dans `render.yaml`, remplacer la valeur de `STACKTAGGER_MODELS_REVISION` (dite « HF_REVISION ») par ce SHA, puis committer (`chore(T26): révision des modèles avec l'ONNX`).
5. Fusionner dans `main` et pousser.
6. Sur Render : **New → Blueprint**, choisir le dépôt et la branche `main`. À la demande de `API_URL` (`sync: false`), saisir `https://stacktagger-api.onrender.com`.
7. Ouvrir la page du service `stacktagger-api` et comparer son URL réelle. Si Render a ajouté un suffixe, corriger `API_URL` dans Dashboard → `stacktagger-ui` → Environment (la synchronisation du Blueprint ne redemande pas la valeur).
8. Vérifier : `<URL de l'API>/health` (`status: ok`), `<URL de l'API>/docs`, une requête `/predict`, puis la démo après plus de 15 min sans trafic (message « L'API se réveille, environ 1 min » et bouton « Réessayer »).

```bash
curl -fsS https://stacktagger-api.onrender.com/health
curl -fsS -X POST https://stacktagger-api.onrender.com/predict \
  -H 'Content-Type: application/json' -d '{"title": "How to parse JSON in Python with requests?"}'
```

Render ne déploie un commit de `main` qu'après le succès de **toutes** ses checks GitHub (`autoDeployTrigger: checksPass`).

### Parité ONNX / torch

L'encodeur servi est `model.onnx` (fp32). Sur Val (530 questions), le micro-F1 de `minilm_linear` est identique à celui de torch (0.6544), et le candidat int8 est rejeté (0.6098, hors de la tolérance de 0.002) : il n'est jamais publié. <!-- source: reports/onnx_parity.json -->

### Mesures locales

`make measure-render` construit les deux images puis lance `scripts/measure_render.py`, avec les modèles locaux montés en lecture seule (aucun téléchargement) :

```bash
docker run -d --init --no-healthcheck --memory=512m --memory-swap=512m --cpus=0.1 \
  -e PORT=10000 -e STACKTAGGER_MODELS_REPO= -v "$PWD/models:/app/models:ro" \
  -p 127.0.0.1:10000:10000 stacktagger-render-api:local
```

Mesures du 14 décembre 2026 sur MacBook Air M2 (arm64 natif), Docker 29.10.1. Render exécute probablement les images en amd64 : ces chiffres sont **indicatifs**. La configuration de Render (`minilm_linear` et `naive`) est mesurée en 3 passages indépendants, un conteneur neuf à chaque fois. `--no-healthcheck` évite de compter dans la mémoire le processus Python du HEALTHCHECK, que Render n'utilise pas. Latences : 100 requêtes après 5 de chauffe, en séquence, sur les titres d'exemple de la démo. Les fichiers sont faits de titres générés (jamais le Test) : 300 titres anglais de 290 à 298 caractères, 64 titres de ponctuation dense de 299 caractères (le plus de tokens possible), puis deux fichiers denses de 32 titres en même temps. <!-- source: reports/render_local.json -->

| Mesure | passage 1 | passage 2 | passage 3 |
|---|---|---|---|
| Temps jusqu'au premier `/health` ok | 53.8 s | 55.2 s | 55.2 s |
| Pic `memory.peak` (cache disque compris) | 412.0 MiB | 409.0 MiB | 410.5 MiB |
| Mémoire anonyme (maximum des relevés) | 267.4 MiB | 268.7 MiB | 270.9 MiB |
| Maximum relevé par `docker stats` | 316.6 MiB | 313.7 MiB | 315.3 MiB |
| Conteneur tué (OOM) | non | non | non |
| `/predict` p50 / p95 (côté client) | 303.1 ms / 403.0 ms | 309.1 ms / 491.6 ms | 304.9 ms / 408.8 ms |
| `/predict/compare` p50 / p95 | 303.9 ms / 404.8 ms | 304.7 ms / 404.5 ms | 304.8 ms / 402.8 ms |
| `/similar` p50 / p95 | 205.3 ms / 301.0 ms | 204.0 ms / 301.8 ms | 205.7 ms / 303.4 ms |
| Fichier de 300 titres longs (`/predict/file`) | 295.3 s | 273.4 s | 275.5 s |
| Fichier de 64 titres denses | 228.3 s | 213.8 s | 212.5 s |
| Deux fichiers de 32 titres denses simultanés | 213.3 s | 212.6 s | 215.2 s |
| Sonde `/health` pendant le fichier de 300 titres (délai 5 s), au pire | 193.7 ms | 199.0 ms | 298.7 ms |

<!-- source: reports/render_local.json#passes -->

**Critère mémoire : atteint** (aucun OOM et mémoire anonyme < 400 MiB sur les 3 passages, `memory.peak` < 480 MiB sur au moins 2). La comparaison avec les 3 modèles, qui justifie de ne pas servir `tfidf_linear`, est dans l'[ADR 0006](adr/0006-render-et-onnx.md) et dans la clé `history` du rapport. Un fichier de 300 titres denses n'a pas été mesuré ; la limite de Render est de 100 titres par fichier depuis ces mesures, faites avec 300. <!-- source: reports/render_local.json -->

L'image UI mesurée précède le passage du délai de l'UI à 600 s, seule différence avec le code actuel ; les chiffres ci-dessous n'en dépendent pas.

Démo (UI) sous les mêmes limites (passage 1) : `/_stcore/health` répond après 50.9 s, pic de 68.7 MiB **sans session ouverte**. Une session jouée par un script, depuis un second conteneur sans limite, contre l'API mesurée : statut « ok », les 2 modèles affichés, aucune erreur ni trace. <!-- source: reports/render_local.json#passes -->

**Non mesuré** : le téléchargement des modèles depuis le Hub dans le conteneur (temps et mémoire), le réveil réel sur Render, la mémoire de l'UI avec des navigateurs connectés.

### Réglages de l'API sur Render

| Réglage | Valeur sur Render | Comment le changer |
|---|---|---|
| Modèles servis | `minilm_linear`, `naive` | `STACKTAGGER_ENABLE_TFIDF=1` ajoute `tfidf_linear` (non mesuré avec les réglages actuels ; le pic avec 3 modèles atteignait 512 Mo) |
| Titres par fichier ou lot | 100 (1000 en local) | `STACKTAGGER_MAX_BATCH_TITLES` ou `max_batch_titles` de `serving.yaml` |
| Titres par appel au modèle | 64 | `batch_chunk_size` de `serving.yaml` |
| Tokens (padding compris) par inférence ONNX | 1024 | `encoder.onnx.max_batch_tokens` de `configs/config.yaml` (à remesurer) |
| Arène mémoire d'ONNX Runtime | coupée | `encoder.onnx.cpu_mem_arena` |
| Seuil mmap de glibc | 131072 octets | `MALLOC_MMAP_THRESHOLD_` dans `deploy/render/api.Dockerfile` |

### Dépannage Render

| Symptôme | Cause | Solution |
|---|---|---|
| Le déploiement échoue avec « Démarrage refusé : service dégradé … artefact introuvable » | la révision épinglée ne contient pas l'encodeur ONNX (c'est le cas de `8d04e0e…`) | étapes 2 à 4, puis pousser ; au besoin Manual Deploy → Deploy latest commit |
| « Démarrage refusé : révision non épinglée » ou « modèles non téléchargés » | `STACKTAGGER_MODELS_REVISION` vide ou erronée, ou Hub injoignable | vérifier la valeur avec `--verify-revision`, puis relancer le déploiement |
| Le service redémarre, « Out of memory » dans les événements | dépassement des 512 Mo | vérifier que `STACKTAGGER_ENABLE_TFIDF` vaut `0` ; baisser `STACKTAGGER_MAX_BATCH_TITLES` |
| « No open ports detected » | l'application n'écoute pas sur `$PORT` (le port n'est ouvert qu'après le chargement des modèles) | lire les logs ; ne pas fixer `PORT` à une autre valeur |
| La démo affiche « API injoignable » à une adresse ancienne | `API_URL` n'est demandée qu'à la création du Blueprint | la corriger dans Environment du service `stacktagger-ui` |
| La démo reste sur « L'API se réveille » | réveil, téléchargement puis chargement à 0,1 CPU, qui peuvent dépasser le délai de 90 s de l'UI | patienter puis « Réessayer » |
| « Trop de titres : 100 au maximum par lot. » | limite de Render (0,1 CPU) | découper le fichier, ou relever `STACKTAGGER_MAX_BATCH_TITLES` (à remesurer) |
| « Le traitement de ce fichier dépasse le délai d'attente » | fichier de titres longs, à 0,1 CPU (délai de l'UI : 600 s ; le calcul continue côté API après l'abandon) | réduire le nombre de lignes et attendre la fin du calcul précédent |

### Passage à la génération v2 (après décision de l'ADR 0007)

**Rien de ce qui suit n'est appliqué** : `render.yaml` et `deploy/render/api.Dockerfile` servent toujours la génération v1. La modification est préparée sous la forme d'un patch git, `deploy/render/render_v2.patch`, que seul le propriétaire du dépôt applique, après avoir décidé en faveur de v2 (ADR 0007, « À décider par Enzo »).

Le patch ne touche que deux fichiers :

| Fichier | Changement |
|---|---|
| `render.yaml` (service `stacktagger-api`) | `STACKTAGGER_CONFIG` = `/app/configs/config_v2.yaml` (les modèles sont alors cherchés dans `models/v2`) ; `reports/v2/metrics/**` dans `buildFilter.paths` ; `STACKTAGGER_MODELS_REVISION` remplacée par un emplacement `<SHA_V2 …>` |
| `deploy/render/api.Dockerfile` | copie de `reports/v2/metrics/` dans l'image (lue par `GET /models` en v2) |

Les modèles servis restent `minilm_linear` et `naive` (`deploy/render/serving.yaml` inchangé). Les architectures sont identiques à celles de v1 : la mémoire attendue est la même, mais **aucune mesure n'a été refaite** pour v2 ; `make measure-render` est proposé en option avant le déploiement.

Procédure :

```bash
# 1. Exporter l'encodeur de v2 et vérifier la parité sur Val v2 (critère 0.002 inchangé)
make export-onnx-v2 && make onnx-parity-v2
# 2. Publier v2 dans le sous-dossier v2/ du dépôt de modèles (essai à blanc d'abord : make publish-v2)
STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python scripts/publish_models_hf.py --push
STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python scripts/publish_models_hf.py --onnx --push   # affiche le SHA
STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python scripts/publish_models_hf.py --verify-revision <SHA>
# 3. Vérifier que le patch s'applique, remplacer l'emplacement du SHA, puis l'appliquer
git apply --check deploy/render/render_v2.patch
sed -i '' 's/<SHA_V2 affiché par publish_models_hf.py --onnx --push>/<SHA>/' deploy/render/render_v2.patch   # macOS
git apply deploy/render/render_v2.patch
```

Dans `configs/config.yaml`, la bascule demande aussi `drift.guarded_generation: v2` et `drift.max_micro_f1_drop_points` égal au X v2 du bloc `guard-v2` de `reports/v2/comparison.md`.

## Hugging Face Spaces (T24) : alternative payante

La création de ces Spaces renvoie désormais une erreur 402 : le déploiement gratuit est celui de la section [Render](#render-t26). Ce qui suit est conservé pour un compte Hugging Face payant.

Deux Spaces Docker publics : `EnzoAUGIE/stacktagger-api` (API FastAPI) et `EnzoAUGIE/stacktagger` (démo Streamlit). Les modèles vivent dans un troisième dépôt, `EnzoAUGIE/stacktagger-models` (type « model »). **Ni la CI ni un agent ne publient** : les commandes ci-dessous sont lancées à la main par le propriétaire du compte.

### Architecture

| Élément | Contenu | Image |
|---|---|---|
| `EnzoAUGIE/stacktagger-models` | `minilm_linear`, `tfidf_linear`, `naive`, `similarity_index`, `README.md` (model card) ; DistilBERT seulement avec `--with-distilbert` ; jamais de checkpoints | aucune |
| `EnzoAUGIE/stacktagger-api` (`deploy/hf_space_api/`) | API, torch CPU, uid 1000, port 7860 ; télécharge les modèles au démarrage (`stacktagger.api.space`) | sans modèles |
| `EnzoAUGIE/stacktagger` (`deploy/hf_space_ui/`) | Streamlit sans torch, uid 1000, port 7860 ; appelle l'API via `API_URL` | légère |

### Prérequis

- un compte Hugging Face et une connexion faite par vous (`hf auth login`) ou un jeton d'écriture dans **votre** environnement (`HF_TOKEN`). Le code du dépôt ne lit jamais ce jeton : c'est `huggingface_hub` qui le trouve ;
- `make setup` (l'extra `dl` installe `huggingface_hub`) ;
- les modèles entraînés dans `models/` (`make train-baseline`, `make index`).

### Commandes

```bash
# 1. Modèles : essai à blanc (liste les fichiers, rien n'est envoyé), puis publication
uv run python scripts/publish_models_hf.py
uv run python scripts/publish_models_hf.py --push            # ajouter --with-distilbert (modèle plus lourd, désactivé par défaut) si voulu

# 2. Spaces : construire les contextes (sans réseau), essai à blanc, puis déploiement
bash scripts/deploy_hf_spaces.sh stage build/hf_spaces
bash scripts/deploy_hf_spaces.sh dry-run
bash scripts/deploy_hf_spaces.sh push                         # crée les 2 Spaces s'ils n'existent pas, puis upload_folder
```

URLs après déploiement (le build des images prend quelques minutes sur les Spaces) :

- démo : <https://huggingface.co/spaces/EnzoAUGIE/stacktagger> ;
- API : <https://huggingface.co/spaces/EnzoAUGIE/stacktagger-api>, service sur <https://enzoaugie-stacktagger-api.hf.space> (`/health`, `/docs`).

### Variables

| Variable | Où | Rôle |
|---|---|---|
| `STACKTAGGER_MODELS_REPO` | Space API (défaut dans le Dockerfile : `EnzoAUGIE/stacktagger-models`) | dépôt des modèles. **Vide : le téléchargement est sauté** (mode local, `models/` monté) |
| `STACKTAGGER_MODELS_REVISION` | Space API | révision du dépôt (SHA de commit conseillé ; défaut `main`, avec avertissement) |
| `API_URL` | Space démo (défaut : `https://enzoaugie-stacktagger-api.hf.space`) | URL de l'API |
| `HF_TOKEN` | secret de Space, **seulement** si le dépôt de modèles est privé | lu par `huggingface_hub`, jamais par le code |

Ces variables sont du réglage de déploiement, comme `API_URL` : exception assumée à la règle « tout passe par `config.yaml` ». Le mode local est inchangé : `docker-compose.yml` monte `models/` et garde `HF_HUB_OFFLINE=1`.

### Comportement

- **CORS** : `deploy/hf_space_api/serving.yaml` limite les origines à `https://enzoaugie-stacktagger.hf.space`. La démo appelle l'API côté serveur, donc sans CORS ; l'option sert aux clients navigateur. Par défaut (`configs/serving.yaml`), `cors_origins: []` n'ajoute aucun en-tête.
- **Mode dégradé** : si le téléchargement échoue ou si un modèle manque, l'API démarre quand même et `/health` renvoie `degraded`. La démo affiche alors l'état de l'API.
- **Mise en veille** : un Space gratuit s'endort après une période d'inactivité (de l'ordre de 48 h chez Hugging Face, valeur à vérifier sur la page du Space). Le réveil et le téléchargement des modèles prennent une à deux minutes ; la démo affiche un message et un bouton « Réessayer » tant que l'API ne répond pas.
- **Limites du CPU gratuit** : 2 vCPU et 16 Go de RAM environ, pas de GPU, donc pas de DistilBERT par défaut ; les démarrages à froid sont lents, et le disque n'est pas persistant (les modèles sont retéléchargés à chaque démarrage). Ces valeurs sont celles annoncées par Hugging Face, à confirmer sur leur page.

### Test local des images

```bash
bash scripts/deploy_hf_spaces.sh stage build/hf_spaces
docker build -t stacktagger-space-api:local build/hf_spaces/api
docker run -d --init --name space-api -p 7860:7860 -e STACKTAGGER_MODELS_REPO= \
  -v "$PWD/models:/app/models:ro" stacktagger-space-api:local     # sans -v : mode dégradé
docker build -t stacktagger-space-ui:local build/hf_spaces/ui
docker run -d --init --name space-ui -p 7861:7860 -e API_URL=http://host.docker.internal:7860 stacktagger-space-ui:local
curl -fsS localhost:7860/health && curl -fsS localhost:7861/_stcore/health
docker rm -f space-api space-ui
```

La CI construit les mêmes contextes et images (sans push) et vérifie le mode dégradé sur le port 7860.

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
