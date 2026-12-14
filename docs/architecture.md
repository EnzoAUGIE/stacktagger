# Architecture — StackTagger

> Ce document fixe les **interfaces** que partagent tous les lots. Le PRD dit *quoi* faire, les ADR (`docs/adr/`) disent *pourquoi*, et le vocabulaire est celui de `CONTEXT.md`. Toute modification d'une interface décrite ici doit être signalée dans le plan du lot concerné.

## 1. Flux

```
data/raw/stackoverflow_posts.csv  (format long, 9 999 lignes)
        │  data.load.load_raw            keep_default_na=False
        ▼
data.preprocess.to_wide            1 ligne par question (4 609), tags triés par tag_position, titre nettoyé
        │  data.preprocess.select_top_labels(top_k=30)  → espace de labels (ordre figé)
        │  data.preprocess.add_labels                    → colonne `labels` (éventuellement vide)
        ▼
data.split.stratified_split        sur les 3 573 questions étiquetées uniquement
        ▼
data/processed/{dataset.parquet, labels.json, splits.json}     (data.make_dataset.main)
        │  data.load.load_split(cfg, "train"|"val"|"test") → SplitData
        ▼
train.main  ──registry.create_model──▶ TagModel.fit(train, val) ─▶ models/<name>/ (+ train_meta.json) ─▶ MLflow
        ▼
evaluate.main ──registry.load_model──▶ predict_proba(test) ─▶ metrics.* ─▶ reports/metrics/<name>.json ─▶ MLflow
        ▼
export_val.main ─▶ reports/val_metrics.json      (copie des métriques Val de train_meta.json)
        ▼
report.main ─▶ reports/comparison.md + reports/figures/comparison_*.png   (lit seulement les JSON, §14)
```

`make evaluate` enchaîne `evaluate`, `export_val` et `report`.

## 2. Configuration (`configs/config.yaml`, `stacktagger.config`)

- `load_config(path: Path | None = None) -> Config`. Le chemin vient, par ordre de priorité, de l'argument, de la variable `STACKTAGGER_CONFIG`, puis de `<racine>/configs/config.yaml`.
- `Config` est un modèle **Pydantic v2 figé** (`frozen=True`, `extra="forbid"` sur les sections typées). Les sections partagées sont typées et validées : la somme des ratios du split vaut 1 (à 1e-9 près), `top_k` ≥ 1, et `grid_start < grid_stop`.
- **Les chemins relatifs sont résolus en chemins absolus par rapport à la racine du projet**, c'est-à-dire le parent du dossier qui contient le fichier de config. Un test peut donc fabriquer un projet complet dans `tmp_path` en écrivant `tmp_path/configs/config.yaml`. `Config.root` expose cette racine.
- `models` est un `dict[str, dict[str, Any]]` **non typé** : chaque modèle valide sa propre section. Les lots B et C n'ont ainsi pas à toucher `config.py`.
- `set_global_seed(seed)` fixe `random`, `numpy`, `PYTHONHASHSEED` et, si torch est importable, `torch` (import paresseux dans la fonction). `setup_logging(level="INFO")` configure le logging des `main()`.

Fichier de référence complet (les valeurs viennent du PRD et de l'EDA) :

```yaml
seed: 42

paths:
  raw_csv: data/raw/stackoverflow_posts.csv
  dataset: data/processed/dataset.parquet
  labels: data/processed/labels.json
  splits: data/processed/splits.json
  embeddings: data/processed/embeddings.npy      # cache MiniLM (T06, T09)
  models_dir: models                             # models/<name>/
  metrics_dir: reports/metrics                   # <name>.json
  figures_dir: reports/figures
  comparison_report: reports/comparison.md
  mlruns: mlruns
  similarity_index: models/similarity_index      # index MiniLM des titres (T09)
  similarity_report: reports/similarity.json     # tag-overlap@k + latence (T09)
  val_metrics: reports/val_metrics.json          # copie des métriques val de train_meta.json (T11)
  serving: configs/serving.yaml                  # modèles servis par l'API (T10)
  error_analysis: reports/error_analysis.json    # enseignements chiffrés du notebook 02 (T16)
  distilbert_experiments: reports/distilbert_experiments.json  # configs DistilBERT de l'issue #8 (T15)
  distilbert_checkpoints: models/distilbert/checkpoints        # checkpoints last/best, seed-<n>/ (T21, gitignoré)

labels:
  top_k: 30

split:
  train: 0.70
  val: 0.15
  test: 0.15

thresholds:
  grid_start: 0.05
  grid_stop: 0.95
  grid_step: 0.01
  default: 0.5

evaluation:
  split: test
  bootstrap:
    n_resamples: 1000
    confidence: 0.95
  latency:
    n_warmup: 5
    n_runs: 100
    batch_size: 32

regression:
  min_val_micro_f1: 0.58            # seuil de non-régression de M1 (test @slow, T13)

mlflow:
  enabled: true
  experiment: stacktagger           # backend : SQLite dans paths.mlruns (URI construite par tracking.py)

search:                             # encodeur : celui de models.minilm_linear (source unique)
  k: 5

models:
  naive:
    keyword_rule: true              # tag name found in title -> score 1.0
    keyword_score: 1.0
  tfidf_linear:
    lowercase: true
    word:
      ngram_range: [1, 2]
      sublinear_tf: true
      min_df: 1
    char:
      analyzer: char_wb
      ngram_range: [2, 5]
      min_df: 2
      sublinear_tf: true
    search:                          # hyperparameter search on val, small budget
      classifiers: [logreg, linear_svc_calibrated]
      C: [0.3, 1.0, 3.0, 10.0, 30.0]
    class_weight: balanced
    max_iter: 2000
    n_jobs: -1
    top_features: 20                 # explainability export (T05)
  minilm_linear:
    encoder: sentence-transformers/all-MiniLM-L6-v2
    batch_size: 64
    normalize_embeddings: true
    search:
      C: [0.3, 1.0, 3.0, 10.0]
    class_weight: balanced
    max_iter: 2000
  distilbert:
    pretrained: distilbert-base-uncased
    max_length: 48
    learning_rate: 5.0e-5
    batch_size: 32
    eval_batch_size: 64
    max_epochs: 25
    early_stopping_patience: 3      # on val micro-F1
    warmup_ratio: 0.1
    weight_decay: 0.01
    use_pos_weight: false
    seeds: [42, 43, 44]
    device: auto                     # auto = cuda -> mps -> cpu
```

## 3. Artefacts de données (`data/processed/`, gitignoré)

| Fichier | Contenu |
|---|---|
| `dataset.parquet` | **Les 4 609 questions** : `post_id` (int64), `title` (str, nettoyé), `tags` (list[str], tous les tags ordonnés par `tag_position`, `null` compris), `labels` (list[str], tags du Top-30 dans l'ordre de l'espace de labels, éventuellement vide). Le garder entier permet à l'index de similarité (T09) de le réutiliser. |
| `labels.json` | `{"top_k": 30, "labels": [...30 tags ordonnés...], "counts": {"c#": 505, ...}}` |
| `splits.json` | `{"seed": 42, "ratios": {"train": 0.7, "val": 0.15, "test": 0.15}, "train": [post_id...], "val": [...], "test": [...]}`. Les ids sont triés, et l'union des trois listes fait exactement les 3 573 questions étiquetées. |

`data.load.load_split(cfg, name) -> SplitData` est **la seule porte d'entrée des modèles vers les données** :

```python
@dataclass(frozen=True)
class SplitData:
    post_ids: np.ndarray  # (n,) int64
    titles: list[str]  # cleaned titles, NOT lowercased
    Y: np.ndarray  # (n, n_labels) int8 (0/1), columns in `labels` order
    labels: list[str]  # label space, same order as labels.json
```

Si un fichier de `data/processed/` manque, une `FileNotFoundError` explicite invite à lancer `make data`. Un nom de part inconnu lève une `ValueError`.

## 4. Contrat `TagModel` (`stacktagger.models.base`)

```python
@runtime_checkable
class TagModel(Protocol):
    name: str  # registry key, e.g. "tfidf_linear"
    labels: list[str]  # ordered label space (== labels.json)
    thresholds: np.ndarray  # (n_labels,) float, tuned on val

    def fit(
        self, X_train: list[str], Y_train: np.ndarray, X_val: list[str], Y_val: np.ndarray
    ) -> "TagModel": ...
    def predict_proba(self, texts: list[str]) -> np.ndarray: ...  # (n, n_labels), float in [0, 1]
    def save(self, path: Path) -> None: ...  # path = models/<name>/ directory
    @classmethod
    def load(cls, path: Path) -> "TagModel": ...
```

Invariants que doit respecter **toute** implémentation :

1. **Constructeur** : `__init__(self, labels: list[str], params: dict[str, Any], seed: int, *, context: ModelContext | None = None)`. `params` est la section `models.<name>` de la config, `seed` la seed globale et `context` un `ModelContext` (voir ci-dessous), **toujours passé par mot-clé** `context=`. Le registre ne connaît que cette signature. `create_model` fournit toujours le contexte ; il vaut `None` seulement quand `load` reconstruit un modèle entraîné ou dans les tests qui instancient un modèle directement. **`fit` exige un contexte** : s'il vaut `None`, `fit` lève dès son entrée `ValueError("<Model>.fit requires a ModelContext; build the model with create_model")`, avant tout calcul. `predict_proba`, `save` et `load` n'en dépendent pas.
2. `fit` apprend sur Train, règle tout (hyperparamètres, arrêt anticipé, **seuils par tag** via `metrics.optimize_thresholds`) **sur Val uniquement**, puis retourne `self`.
3. `predict_proba([])` renvoie un tableau de forme `(0, n_labels)`. Les colonnes suivent l'ordre de `labels`.
4. `save` écrit **dans le dossier** `path` (en le créant au besoin) tout ce qu'il faut pour `load` et `predict_proba` : poids, `labels`, `thresholds` (les seuils retenus sur Val), et tout réglage issu du contexte dont l'inférence aurait besoin. C'est ce qui permet à `load` de se passer de contexte. Après un aller-retour `save`/`load`, `predict_proba` renvoie les mêmes valeurs (à `1e-6` près).
5. `load` charge sur CPU par défaut. Il n'a pas besoin de la config.
6. Le module d'un modèle n'importe ses dépendances lourdes (torch, transformers, sentence-transformers) **qu'au niveau du module de ce modèle**, jamais depuis `base.py`, `registry.py`, `metrics.py`, `train.py` ou `evaluate.py`.

### Contexte des modèles (`stacktagger.models.context`)

`ModelContext` est un objet immuable et typé construit à partir de `Config` par `create_model`. Il donne aux modèles les réglages globaux dont ils ont besoin en plus de leur section `models.<name>`, sans chemin ni hyperparamètre en dur :

```python
@dataclass(frozen=True)
class ModelContext:
    threshold_grid: tuple[float, ...]  # = tuple(metrics.threshold_grid(cfg).tolist())
    default_threshold: float  # thresholds.default
    dataset_path: Path  # paths.dataset
    embeddings_path: Path  # paths.embeddings (cache MiniLM)
    checkpoints_dir: Path | None = None  # paths.distilbert_checkpoints (None : pas de checkpoint)

    @classmethod
    def from_config(cls, cfg: Config) -> ModelContext: ...
```

La grille de seuils est calculée **une seule fois**, par `metrics.threshold_grid`, dans `from_config` : aucun modèle ne recopie la formule (sensible à l'arrondi). Elle est stockée en tuple pour que le contexte reste comparable (`==`) et hashable ; un modèle la convertit avec `np.asarray(context.threshold_grid)` pour `metrics.optimize_thresholds`. La section `thresholds.*` brute n'est pas exposée : la grille et le seuil par défaut sont tout ce dont un modèle a besoin, et une seule représentation évite qu'elles divergent.

Il vit dans un module léger dédié (sans torch ni transformers) pour que les modèles l'importent sans dépendre du registre. Le contexte ne sert qu'à l'entraînement : le modèle le lit **dans `fit`**, jamais dans `__init__`, et sauvegarde ce qu'il en a tiré (seuils retenus) dans ses artefacts. Exemple d'implémentation :

```python
import numpy as np

from stacktagger import metrics
from stacktagger.models.context import ModelContext


class NaiveModel:
    name = "naive"

    def __init__(self, labels, params, seed, *, context: ModelContext | None = None) -> None:
        self.labels, self.params, self.seed, self.context = list(labels), params, seed, context
        self.thresholds: np.ndarray | None = None  # set by fit, or read back by load

    def fit(self, X_train, Y_train, X_val, Y_val) -> "NaiveModel":
        if self.context is None:
            raise ValueError(
                "NaiveModel.fit requires a ModelContext; build the model with create_model"
            )
        ...  # train on Train, score Val
        self.thresholds = metrics.optimize_thresholds(
            Y_val,
            scores_val,
            np.asarray(self.context.threshold_grid),
            self.context.default_threshold,
        )
        return self
```

Les tests de contrat de `tests/unit/test_model_context.py` (paramétrés sur `MODEL_REGISTRY`) vérifient, pour chaque modèle livré, que `context` est un paramètre mot-clé seul de défaut `None` et que `fit` sans contexte lève `ValueError` ; ils sont ignorés (`skip`) tant que le module du modèle n'existe pas.

Fonctions associées dans `base.py` :
- `predict_tags(model, texts) -> np.ndarray` (0/1, règle `score >= seuil`). Il n'y a **pas de repli « au moins un tag »** (ADR 0004).
- `save_labels_and_thresholds(path, labels, thresholds)` et `load_labels_and_thresholds(path)`, qui lisent et écrivent `labels_thresholds.json`. Tous les modèles s'en servent, ce qui garantit un format identique et un contrôle de cohérence (même longueur, mêmes labels que `labels.json`).

### Checkpoints et reprise (`stacktagger.models.checkpoint`, T21)

Un modèle peut déclarer `supports_resume = True` et accepter `fit(..., *, resume=False)` : seul `DistilBertModel` le fait. `train.py` ne passe `resume=True` que sur demande (`--resume`), le Protocole `TagModel` ne change donc pas.

- **Emplacement** : `paths.distilbert_checkpoints` (`models/distilbert/checkpoints/`, gitignoré), un sous-dossier `seed-<n>/` par seed. Ce dossier est **exclu** de `ops.model_size_mb` (`evaluate`) et de `size_mb` (`/models`) : la taille d'un modèle est celle du modèle livré. Le format de `save`/`load` de `models/distilbert/` est inchangé.
- **Contenu** : `last` (poids safetensors, optimiseur, scheduler, états RNG relus avec `torch.load(weights_only=True)`) et `best` (meilleurs poids sur Val), écrits à la fin de chaque epoch. Une seed terminée ne garde que `best`.
- **Atomicité** : fichiers versionnés par epoch (`e0007.last.safetensors`), puis `checkpoint.json` réécrit en dernier (fichier `.tmp`, `fsync`, `os.replace`) : c'est le point de validation. Un arrêt brutal laisse le checkpoint précédent chargeable ; les fichiers non référencés sont supprimés au commit suivant.
- **Empreinte** : seed, labels, hyperparamètres (hors `device` et `eval_batch_size`) et hash des données Train/Val. Si elle diffère, `CheckpointMismatchError` explique les clés qui changent et **rien n'est supprimé**.
- **Reprise** : `python -m stacktagger.train --model distilbert --resume` (`make train-bert-resume`). Les seeds terminées ne sont pas réentraînées. Sur CPU, la reprise est identique bit à bit à un entraînement sans interruption (testé) ; sur MPS ou CUDA elle est équivalente. Sans `--resume`, les checkpoints existants sont supprimés (avertissement). `--resume` sans checkpoint entraîne depuis zéro (avertissement). `--resume` sur un modèle sans checkpoints est refusé (code 2).

## 5. Registre (`stacktagger.models.registry`)

```python
MODEL_REGISTRY: dict[str, str] = {
    "naive":         "stacktagger.models.naive:NaiveModel",
    "tfidf_linear":  "stacktagger.models.tfidf_linear:TfidfLinearModel",
    "minilm_linear": "stacktagger.models.minilm_linear:MiniLMLinearModel",
    "distilbert":    "stacktagger.models.distilbert:DistilBertModel",
}

def available_models() -> list[str]                       # registry keys, declaration order
def get_model_class(name: str) -> type[TagModel]          # importlib, lazily
def create_model(name: str, cfg: Config, labels: list[str]) -> TagModel
    # = cls(labels, cfg.models[name], cfg.seed, context=ModelContext.from_config(cfg))
def load_model(name: str, cfg: Config) -> TagModel        # from cfg.paths.models_dir / name
```

Modes d'erreur :
- nom inconnu → `UnknownModelError` (sous-classe de `KeyError`), dont le message liste les noms valides ;
- module absent (pas encore implémenté) ou dépendance manquante (extra `dl` non installé) → `ModelUnavailableError` (sous-classe de `ImportError`), avec un message qui cite le module et la commande `uv sync --extra dl` ;
- `load_model` sur un dossier absent → `FileNotFoundError`, avec un message qui invite à lancer `make train-baseline` ou `make train-bert`.

Les lots B et C ne font que **créer** `models/<leur_modèle>.py` à l'emplacement exact déclaré ci-dessus, avec le nom de classe déclaré. Ils ne modifient ni `registry.py` ni `config.yaml`.

## 6. Utilitaires partagés créés dès T03 (pour éviter les conflits entre lots)

- `stacktagger.device.get_device(preference: str = "auto") -> str` : en mode `auto`, renvoie `"cuda"`, puis `"mps"`, puis `"cpu"` selon ce qui est disponible, avec un import paresseux de torch. Renvoie `"cpu"` si torch est absent. Une valeur explicite (`"cpu"`, `"mps"`, `"cuda"`) est renvoyée telle quelle.
- `stacktagger.tracking.mlflow_run(cfg, run_name, tags=None)` : context manager qui configure l'URI (`sqlite:///` + chemin absolu de `paths.mlruns/mlflow.db`, le magasin `file:` étant déprécié) et l'expérience, puis renvoie le run actif. Si `cfg.mlflow.enabled` est faux, c'est un no-op qui renvoie `None`. `log_params(run, dict)` et `log_metrics(run, dict)` aplatissent les dictionnaires imbriqués (`val.micro_f1`), ignorent les valeurs non numériques et tolèrent `run is None`.

## 7. Dossier d'un modèle entraîné (`models/<name>/`, gitignoré)

- Fichiers propres au modèle, écrits par `save`, dont `labels_thresholds.json`.
- `train_meta.json`, écrit par `train.py` : `{"model", "trained_at" (ISO 8601 UTC), "train_time_s", "train_device", "seed", "params", "n_train", "n_val", "val": {"classification": …, "ranking": …}, "mlflow_run_id", "resumed" (bool), "train_time_restored_s" (temps des epochs restaurés d'un checkpoint, `null` sans reprise)}`. `train_time_s` reste la durée mesurée de la session.

## 8. Métriques (`stacktagger.metrics`, fonctions pures en NumPy)

| Fonction | Définition |
|---|---|
| `apply_thresholds(scores, thresholds)` | `(scores >= thresholds).astype(int8)` |
| `classification_metrics(Y_true, Y_pred, labels)` | `micro_f1`, `macro_f1`, `samples_f1`, `hamming_loss`, `per_tag_f1` (dict tag → F1). Sklearn avec `zero_division=0`. |
| `precision_at_k(Y_true, scores, k)` | moyenne sur les questions de \|top-k ∩ vrais\| / k. Le dénominateur est toujours k : la valeur est bornée par moyenne(min(|vrais|, k)) / k (P@3 plafonne donc sous 1 dès que les questions ont en moyenne moins de 3 tags). `ValueError` si k dépasse le nombre de labels. Cette borne est calculée à partir des données (jamais écrite à la main) dans le rapport. |
| `recall_at_k(Y_true, scores, k)` | moyenne sur les questions de \|top-k ∩ vrais\| / \|vrais\| (les questions sans label sont ignorées) |
| `ranking_metrics(Y_true, scores)` | `precision_at_1`, `precision_at_3`, `recall_at_3`, `lrap` (`label_ranking_average_precision_score`) |
| `threshold_grid(cfg)` | grille croissante `[grid_start, grid_stop]` par pas de `grid_step`, **arrondie à 6 décimales** pour éviter les artefacts de `np.arange` |
| `optimize_thresholds(Y_val, scores_val, grid, default)` | pour chaque tag, le **premier** seuil (le plus petit) de la grille qui maximise le F1 de ce tag. Si le tag n'a aucun positif ou si le meilleur F1 vaut 0, on prend `default`. |
| `bootstrap_ci(Y_true, Y_pred, n_resamples, confidence, seed)` | rééchantillonne les questions avec remise (`np.random.default_rng(seed)`), calcule le micro-F1 et renvoie l'IC par percentiles `(low, high)` |

Égalités de score dans le top-k : tri stable sur `-scores`, donc à score égal, c'est le label de plus petit indice qui passe devant.

## 9. Schéma de `reports/metrics/<name>.json` (version 1)

```json
{
  "schema_version": 1,
  "model": "tfidf_linear",
  "split": "test",
  "generated_at": "2026-12-07T10:00:00Z",
  "git_commit": "015fe10",
  "n_samples": 536,
  "labels": ["c#", "php", "..."],
  "classification": {
    "micro_f1": 0.0, "macro_f1": 0.0, "samples_f1": 0.0, "hamming_loss": 0.0,
    "per_tag_f1": {"c#": 0.0, "...": 0.0}
  },
  "ranking": {"precision_at_1": 0.0, "precision_at_3": 0.0, "recall_at_3": 0.0, "lrap": 0.0},
  "robustness": {"micro_f1_ci95": [0.0, 0.0], "n_resamples": 1000, "confidence": 0.95},
  "ops": {
    "latency_ms": {"single": {"p50": 0.0, "p95": 0.0}, "batch_32": {"p50": 0.0, "p95": 0.0}},
    "latency_device": "cpu",
    "model_size_mb": 0.0,
    "train_time_s": 0.0,
    "train_device": "cpu"
  },
  "thresholds": {"c#": 0.5, "...": 0.5},
  "mlflow_run_id": null,
  "extra": {}
}
```

Les valeurs `0.0` et `536` sont de **purs exemples de type** : aucun de ces chiffres ne doit être recopié où que ce soit. Précisions :
- `model_size_mb` est la taille totale du dossier `models/<name>/` en octets divisée par 1 000 000.
- `latency_ms.single` mesure `predict_proba([titre])` et `batch_32` mesure `predict_proba` sur `batch_size` titres. On fait `n_warmup` appels d'échauffement, puis `n_runs` mesures avec `time.perf_counter`, sur des titres de la part évaluée.
- `latency_device` vaut l'attribut `device` du modèle s'il existe, et `"cpu"` sinon.
- `train_time_s` et `train_device` sont lus dans `train_meta.json`. Ils valent `null` si ce fichier est absent.
- `git_commit` vaut `null` hors d'un dépôt git.
- `extra` est libre (par exemple, la moyenne ± l'écart-type sur 3 seeds pour M2). Le rapport (T15) l'ignore s'il ne le connaît pas.

Toute évolution incompatible du schéma incrémente `schema_version`. Le test `tests/unit/test_evaluate.py::test_metrics_json_schema` vérifie la présence de toutes ces clés.

## 9 bis. Schéma de `reports/val_metrics.json` (version 1)

Les métriques **Val** n'existent que dans `models/<name>/train_meta.json` (clé `val`, écrite par `train.py`), dossier gitignoré que la démo ne lit jamais. `stacktagger.export_val` (`make val-summary`, lancé aussi en fin de `make evaluate`) les **recopie** dans `reports/val_metrics.json` (chemin `paths.val_metrics`). Ce fichier est versionné et volontairement placé **hors** de `reports/metrics/` pour ne pas être pris pour un rapport de Test.

```json
{
  "schema_version": 1,
  "split": "val",
  "generated_at": "YYYY-MM-DDTHH:MM:SSZ",
  "source": "models/<name>/train_meta.json (+ seeds.json)",
  "models": {
    "<name>": {
      "trained_at": "... | null",
      "n_val": 0,
      "classification": {"micro_f1": 0.0, "macro_f1": 0.0, "samples_f1": 0.0, "hamming_loss": 0.0},
      "ranking": {"precision_at_1": 0.0, "precision_at_3": 0.0, "recall_at_3": 0.0, "lrap": 0.0},
      "train_time_s": 0.0,
      "train_device": "cpu",
      "seeds": {"mean": 0.0, "std": 0.0, "per_seed": [{"seed": 0, "best_epoch": 0, "val_micro_f1": 0.0}]}
    }
  }
}
```

Les valeurs `0` et `0.0` sont de purs exemples de type. Règles :
- **Recopie de `train_meta.json`, aucun calcul ni arrondi.** `val.classification` est recopié sans `per_tag_f1`, `val.ranking` tel quel ; `trained_at`, `n_val`, `train_time_s` et `train_device` viennent de la racine de `train_meta.json`. Une clé absente vaut `null`.
- `seeds` : le bloc `seeds` de `train_meta.json` s'il existe, sinon le contenu de `models/<name>/seeds.json` (moyenne ± écart-type déjà calculés par l'entraînement DistilBERT), sinon `null`. Pour `distilbert`, `classification.micro_f1` est celui de la **meilleure** seed (le modèle servi), `seeds.mean` la moyenne des seeds.
- Un `train_meta.json` illisible est ignoré (WARNING). Sans aucun `train_meta.json`, le fichier existant n'est pas écrasé et la commande se termine avec le code 0.
- Modèles triés par nom. `trained_at` permet de détecter un fichier désynchronisé des modèles.
- **Réutilisé par T15** (tableau Val vs Test) et par la démo (T11). Toute évolution incompatible incrémente `schema_version`.

## 10. Encodeur de phrases (`stacktagger.models.encoder`, #25)

`TextEncoder` (Protocol) : `encode(texts) -> np.ndarray` (float32, `(n, d)`) et `save(path)`. Deux adaptateurs :
- `SentenceEncoder(source, *, batch_size, normalize, device=None, local_files_only=False)`, adossé à `sentence-transformers` (import **paresseux** au premier `encode` ou `save` ; sans l'extra `dl`, `ImportError` qui cite `uv sync --extra dl`). `SentenceEncoder.load(path, *, batch_size, normalize, device="cpu")` recharge un dossier écrit par `save` avec `local_files_only=True` (strictement hors ligne) et lève `FileNotFoundError` si le dossier n'existe pas ;
- `tests/fixtures/fake_encoder.py::FakeEncoder` (sac de mots normalisé), utilisé par tous les tests rapides.

`MiniLMLinearModel` reçoit son encodeur par le mot-clé `encoder=` (par défaut, un `SentenceEncoder` sur `params["encoder"]`) et l'expose par la propriété `encoder`, que l'API partage avec l'index de similarité. Disposition de `models/minilm_linear/` :

| Fichier | Contenu |
|---|---|
| `head.joblib` | tête logistique one-vs-rest |
| `labels_thresholds.json` | labels et seuils par tag (réglés sur Val) |
| `minilm.json` | `params`, `seed`, meilleur `C` et résultats de la recherche |
| `encoder/` | le modèle sentence-transformers complet (poids, tokenizer, pooling), écrit par `SentenceTransformer.save` |
| `train_meta.json` | écrit par `train.py` (§7) |

`load` lit `encoder/` hors ligne sur CPU. Un artefact entraîné avant #25 (sans `encoder/`) reste chargeable : `load` log un `WARNING` et revient à l'identifiant Hub `params["encoder"]` (cache Hugging Face, réseau si le cache est vide).

## 11. Index de similarité (`stacktagger.search.similarity`, T09)

- `build_index(cfg, encoder)` indexe **toutes** les questions de `paths.dataset` (questions hors espace comprises). Les vecteurs viennent du cache `paths.embeddings` partagé avec `minilm_linear` (`build_embeddings_cache`, mêmes clés `encoder` et `normalize_embeddings`) : l'encodeur n'est appelé que si le cache manque ou ne concorde plus. Les vecteurs sont renormalisés L2.
- `SimilarityIndex.query(title, k)` : cosinus par produit scalaire NumPy, `k` borné à `n`, résultats triés par score décroissant (`SimilarQuestion(post_id, title, tags, score)`).
- L'index **n'embarque pas d'encodeur** : `SimilarityIndex.load(path, encoder)` reçoit celui du `minilm_linear` chargé. Seul l'identifiant `encoder` (celui de `models.minilm_linear.encoder`) est stocké, et l'API refuse un index construit avec un autre encodeur.
- `tag_overlap_at_k(index, post_ids, k)` : moyenne, sur les questions demandées, de la part de leurs `k` voisines (la question elle-même exclue) qui partagent au moins un **Tag** (tags complets, pas seulement les labels).

`make index` (`python -m stacktagger.search.similarity`) choisit l'encodeur `models/minilm_linear/encoder/` s'il existe (sinon l'identifiant Hub, avec un warning), construit et sauvegarde l'index, puis mesure **une seule fois**, sans aucun réglage, le Tag-overlap@k sur les questions du **Test** et la latence d'une requête (`evaluation.latency`). Fichiers produits :

| Chemin | Contenu |
|---|---|
| `models/similarity_index/embeddings.npy` (gitignoré) | `(n, d)` float32, normalisé L2, dans l'ordre de `dataset.parquet` |
| `models/similarity_index/metadata.parquet` (gitignoré) | `post_id`, `title`, `tags` |
| `models/similarity_index/index.json` (gitignoré) | `schema_version`, `encoder`, `n`, `dim` (vérifiés au chargement : `ValueError` si incohérents) |
| `reports/similarity.json` (versionné) | `schema_version`, `generated_at`, `encoder`, `n_indexed`, `k`, `split` (`"test"`), `n_queries`, `tag_overlap_at_k`, `query_latency_ms` (`p50`, `p95`) |

`reports/similarity.json` est hors de `reports/metrics/`, dont les lecteurs (Streamlit, rapport) attendent un fichier par modèle. Les valeurs citées ailleurs viendront de ce fichier, jamais écrites à la main.

## 12. API (`stacktagger.api`, T10)

`configs/serving.yaml` (validé par `ServingConfig`, clés inconnues refusées) :

```yaml
models: [minilm_linear, tfidf_linear, distilbert, naive]   # ordre = ordre de repli
default_model: minilm_linear                                # doit appartenir à models
similarity: true
host: 0.0.0.0
port: 8000
log_level: INFO
max_upload_bytes: 2000000                                   # 2 Mo (octets décimaux), /predict/file
max_batch_titles: 1000                                      # Titres par lot, /predict/batch et /predict/file
batch_chunk_size: 64                                        # titres par appel au modèle dans un lot
```

Deux variables d'environnement, ignorées si vides, surchargent ce fichier (T26) : `STACKTAGGER_ENABLE_TFIDF` (`1` sert `tfidf_linear`, `0` le retire) et `STACKTAGGER_MAX_BATCH_TITLES`. Sur Render, `deploy/render/serving.yaml` sert `minilm_linear` et `naive`, avec 300 titres au plus par lot.

`make serve` (`python -m stacktagger.api.main`) lance uvicorn sur `host:port`. Au démarrage, `TaggingService.from_config` charge chaque modèle de `serving.yaml` par `registry.load_model`. Un modèle qui ne se charge pas (non entraîné, extra `dl` absent, artefact corrompu) passe en **Mode dégradé** : le service démarre avec les autres et la raison apparaît dans `/health`. Côté client (`/health`, `detail` des 404/503), cette raison est courte et stable (`artefact introuvable`, `dépendance manquante (extra dl)`, `échec du chargement` ; pour `/similar` : `minilm_linear non chargé`, `index de similarité introuvable`, `index de similarité indisponible`, `index construit avec un autre encodeur`) : jamais de message d'exception ni de chemin. L'erreur complète (type, message, chemins) part dans les logs (WARNING). L'index de similarité est chargé avec l'encodeur du `minilm_linear` chargé. Toujours au démarrage (lifespan, `TaggingService.warm_up`), cet encodeur MiniLM est chargé par un premier encodage, pour que la première requête `minilm_linear` ou `/similar` ne paie pas son chargement ; s'il échoue, `minilm_linear` passe en Mode dégradé (`échec du chargement de l'encodeur`) et `/similar` devient indisponible, sans arrêter l'API.

| Route | Réponse |
|---|---|
| `GET /health` | `{status: "ok" \| "degraded", default_model, models_loaded, models_unavailable: {nom: raison}, similarity_available}` |
| `GET /models` | `[{name, loaded, version (trained_at), size_mb (dossier servi, mesuré à la volée), test_metrics}]`, `test_metrics` (`micro_f1`, `macro_f1`, `precision_at_1`, `recall_at_3`, `latency_p50_ms`) lu dans `reports/metrics/<name>.json`, `null` s'il est absent |
| `POST /predict` | body `{title, model?, top_k = 5}` → `{model, tags: [{tag, score, above_threshold}], latency_ms}` |
| `POST /predict/batch` | body `{titles (1 à max_batch_titles), model?, top_k = 5}` → `{model, n_titles, predictions: [{index, title, tags}], latency_ms}` |
| `POST /predict/file` | multipart `file` (`.csv` à colonne `title`, ou `.txt` un titre par ligne, UTF-8), `model?` (`""` = absent), `top_k` (1 à 50, défaut 5) → même réponse que `/predict/batch` |
| `POST /predict/compare` | body `{title, top_k = 5}` → `{predictions: [...]}`, une entrée par modèle chargé |
| `POST /similar` | body `{title, k = search.k}` → `{results: [{post_id, title, tags, score}], latency_ms}` |

Codes HTTP :

| Code | Cas |
|---|---|
| 200 | succès ; `/health` répond toujours 200, même en Mode dégradé (HEALTHCHECK Docker) |
| 404 | `model` absent du registre (`UnknownModelError`), message listant les noms valides |
| 404 | `model` du registre mais non activé dans `serving.yaml` : aucun réessai ne peut réussir sans changer la configuration ; message listant les modèles activés |
| 422 | titre de moins de 3 ou de plus de 300 caractères après `strip`, `top_k` ou `k` < 1 ou > 50 (constante de contrat `api.schemas.MAX_RESULTS`) |
| 413 | corps de requête > `max_upload_bytes` + 65 536 octets (en-tête `Content-Length` ou octets comptés au fil de l'eau, **avant tout parsing** ; le middleware répond lui-même et la lecture s'arrête), fichier > `max_upload_bytes`, ou plus de `max_batch_titles` titres (JSON ou fichier) |
| 415 | extension autre que `.csv` ou `.txt` (insensible à la casse), nom de fichier absent, ou `Content-Type` présent mais hors de `text/csv`, `text/plain`, `application/csv`, `application/vnd.ms-excel`, `application/octet-stream` |
| 422 | (batch et fichier) fichier vide, encodage autre que UTF-8, octet NUL, CSV mal formé, colonne `title` absente, aucun titre, titre hors de 3 à 300 caractères (le détail donne 10 numéros de ligne au plus, **jamais le contenu**), `top_k` invalide, `file` manquant |
| 503 | modèle activé dans `serving.yaml` mais non chargeable (artefact manquant, erreur de chargement : Mode dégradé), aucun modèle chargé, ou `/similar` sans index (pas de `minilm_linear`, index absent ou construit avec un autre encodeur) |

**Lot de titres.** `TaggingService.suggest_batch` vérifie la taille du lot, résout le modèle, puis fait **un seul** `predict_proba` sur tous les titres ; le classement (`_rank`) est partagé avec `suggest`, donc un titre reçoit la même Suggestion seul ou dans un lot. Le module `stacktagger.api.uploads` (sans serveur) porte `parse_titles_file`, les erreurs `UploadError` (413, 415, 422, messages en français sans contenu utilisateur) et `BodySizeLimitMiddleware` (ASGI pur, actif sur `POST /predict/batch` et `/predict/file`). `/predict/file` lit le fichier de façon bornée (`max_upload_bytes + 1` octets) puis exécute la prédiction dans un thread. Journalisation : un événement `batch_prediction` (`model`, `n_titles`, `latency_ms`, `source` = `json` ou `file`), **sans titre, tag ni nom de fichier** ; l'événement `prediction` de `/predict`, qui contient `title`, reste tel quel (hors périmètre du lot).

Repli du modèle par défaut : sans `model`, `/predict` utilise `default_model` ; s'il n'est pas chargé, le premier modèle chargé dans l'ordre de `serving.yaml` (en pratique `tfidf_linear`). Le champ `model` de la réponse indique toujours le modèle réellement utilisé. `above_threshold` applique `metrics.apply_thresholds` (`score >= seuil`) ; la Suggestion n'est jamais vide, même quand aucun tag n'atteint son seuil.

Logs : une ligne JSON par enregistrement (`api.logging.JsonFormatter` : `ts`, `level`, `logger`, `message` et les champs `event`, `path`, `method`, `status_code`, `duration_ms`, `model`, `latency_ms`, `tags`, `title`), avec un événement `request` par requête HTTP et un événement `prediction` par Suggestion. Les loggers d'uvicorn passent par le même handler JSON (`uvicorn.run(..., log_config=None, access_log=False)`) : pas de ligne texte, et pas d'access log uvicorn puisque le middleware émet déjà l'événement `request` (logger `stacktagger.api.main`).

### Procédure après le merge (Enzo)

1. Réentraîner `minilm_linear` pour sauvegarder `encoder/` : `uv run python -m stacktagger.train --model minilm_linear`. Le cache d'embeddings est réutilisé et la seed est fixe : la tête et les seuils doivent rester identiques (sinon, les métriques Test publiées ne correspondent plus à l'artefact servi).
2. `make index` : construit `models/similarity_index/` et écrit `reports/similarity.json`.
3. Committer `reports/similarity.json`.
4. Vérifier hors ligne : `HF_HUB_OFFLINE=1 HF_HOME=$(mktemp -d) uv run pytest -q -m slow tests/unit/test_minilm_offline.py`, puis `make serve` et `curl -s localhost:8000/health`.

## 13. Démo (`app/`, `stacktagger.app_client`, `stacktagger.app_reports`, T11)

`make app` lance `uv run streamlit run app/streamlit_app.py --server.port 8501`. La démo a quatre onglets : « Suggérer des tags », « Questions similaires », « Comparaison des modèles » et « Prédiction par fichier » (T23). `app/streamlit_app.py` ne fait que du rendu ; toute la logique testable vit dans deux modules de `src/stacktagger/` :

- `app_client.ApiClient` : client HTTP de `/health`, `/predict/compare` et `/similar`. Chaque appel porte un timeout explicite (`HEALTH_TIMEOUT_S`, `REQUEST_TIMEOUT_S`). Seules deux exceptions en sortent : `ApiUnavailableError` (connexion refusée ou timeout, message qui rappelle `make serve` et `docker compose up`) et `ApiError` (`status_code`, `detail` lisible ; le 422 de FastAPI est aplati, une réponse inattendue donne « réponse inattendue de l'API »). La session HTTP est injectable : les tests utilisent `tests/fixtures/fake_api.FakeSession` (sans réseau) ou le `TestClient` FastAPI (test de contrat).
- **Onglet « Prédiction par fichier »** : `st.file_uploader` (`.csv` à colonne `title` ou `.txt`), téléchargement d'un exemple généré par `app_client.example_csv` à partir des exemples de l'onglet 1 (l'image de la démo n'embarque pas `data/`), choix du modèle (les modèles chargés, le recommandé d'abord ; sans `/health`, « modèle par défaut de l'API ») et de `top_k`, puis un tableau `Titre | Prédiction | Suggestion` et le téléchargement des résultats (`app_client.results_to_csv`, cellules neutralisées contre l'injection de formules). Le résultat est gardé dans `st.session_state` pour survivre au rerun d'un téléchargement. Les erreurs 413, 415 et 422 affichent le `detail` écrit par l'API : **aucune limite chiffrée n'est écrite dans `app/`**. Test : `AppTest` ne pilote pas `file_uploader`, le test remplace `st.file_uploader` par un faux fichier (`name`, `getvalue()`).
- `app_reports.load_comparison(reports_dir)` : lecture des rapports versionnés pour l'onglet 3, `comparison_table` (colonnes en français, `—` pour une valeur absente) et `recommend` (encadré de recommandation).

**Variables d'environnement.** Seulement deux :

| Variable | Défaut | Rôle |
|---|---|---|
| `API_URL` | `http://localhost:8000` | URL de l'API (le `/` final est retiré) |
| `REPORTS_DIR` | `<racine>/reports` | dossier des rapports lus par l'onglet 3 |

La racine est `Path(__file__).resolve().parents[2]`, comme `config.PROJECT_ROOT`. C'est une exception assumée à la règle « tout passe par `configs/config.yaml` », limitée à ces deux modules ; des tests gardent les noms de fichiers cohérents avec `paths.metrics_dir`, `paths.similarity_report` et `paths.val_metrics`.

**Contrainte d'imports.** `app_client` et `app_reports` tournent dans l'image de la démo, sans torch : ils n'importent que la bibliothèque standard, `requests` et `pandas` (dépendances de streamlit). Ni `stacktagger.config`, ni `stacktagger.api`, ni `stacktagger.export_val`, ni pydantic, yaml, scikit-learn, mlflow, transformers ou torch. `tests/unit/test_app_imports.py` le vérifie dans un sous-processus. La démo ne lit jamais `models/`.

**Fichiers et clés lus** (dans `REPORTS_DIR` uniquement) :

| Fichier | Clés |
|---|---|
| `metrics/<name>.json` (§9) | `model`, `classification.micro_f1`, `classification.macro_f1`, `robustness.micro_f1_ci95`, `ranking.precision_at_1`, `ranking.recall_at_3`, `ops.latency_ms.single.p50`, `ops.model_size_mb`, `ops.train_time_s`, `ops.train_device` |
| `similarity.json` (§11) | `k`, `tag_overlap_at_k`, `n_indexed`, `query_latency_ms.p50`, `encoder` |
| `val_metrics.json` (§9 bis) | `schema_version` (doit valoir 1), `models.<name>.classification.micro_f1`, `models.<name>.seeds.mean`, `models.<name>.seeds.std` |

Dossier absent ou vide : l'onglet affiche « Aucun rapport trouvé dans … : lancez make evaluate ». JSON invalide : fichier ignoré, avec un avertissement. Clé absente : valeur `None`, affichée `—`. `val_metrics.json` absent ou de version inconnue : aucune valeur Val n'est affichée et l'encadré indique « val indisponible ».

**Modèle « recommandé ».** C'est `default_model` renvoyé par `/health` (aujourd'hui celui de `configs/serving.yaml`). Si l'API est injoignable, la démo retombe sur `app_reports.RECOMMENDED_MODEL`, qu'un test garde égal au `default_model` de `serving.yaml`. Dans l'onglet 1, sa colonne est affichée en premier avec le badge « recommandé » ; dans l'onglet 3, il ouvre le tableau, les autres suivent par micro-F1 Test décroissant.

**Encadré de recommandation.** Il est construit uniquement à partir de `Recommendation` : micro-F1 Test et IC95 du modèle recommandé, sa latence p50 comparée à celle de `distilbert`, puis, si les métriques Val sont disponibles, l'écart Val → Test et l'explication de la malédiction du gagnant. Aucun nombre n'est écrit en dur dans `app/`.

**Flux des métriques Val.** `models/<name>/train_meta.json` (+ `seeds.json`) → `make val-summary` (`stacktagger.export_val`, lancé aussi par `make evaluate`) → `reports/val_metrics.json` (versionné, §9 bis) → onglet 3. Après un réentraînement, relancer `make val-summary` et committer le fichier.

**Conteneurs (T12).** API, démo et MLflow sous Docker : voir [`docs/deployment.md`](deployment.md).

## 14. Rapport comparatif (T15) et analyse d'erreurs (T16)

`make report` (`python -m stacktagger.report`, lancé aussi en fin de `make evaluate`) écrit `reports/comparison.md` (`paths.comparison_report`) et ses figures sous `paths.figures_dir`. Le module ne lit **que des fichiers** : il n'importe ni torch ni `stacktagger.models.distilbert`, et son code ne contient aucun littéral flottant (un test AST le vérifie) : chaque chiffre du rapport est lu ou calculé à partir des sources.

```python
def load_sources(cfg: Config) -> ReportSources            # lit et contrôle toutes les sources
def render_markdown(sources, figures, report_path) -> str  # comparison.md complet
def make_figures(sources, figures_dir) -> dict[str, Path]  # PNG écrits, {clé: chemin}
def write_report(cfg: Config) -> Path | None               # None si aucun rapport Test (rien n'est écrit)
def main(argv=None) -> int                                 # make report
```

**Sources.** Les rapports Test `reports/metrics/<name>.json` (§9) sont obligatoires : sans eux, `main` log un WARNING, n'écrit rien et renvoie 0. Les autres sources sont optionnelles. Si l'une manque, sa section est omise et remplacée par une phrase qui dit quoi lancer :

| Source | Chemin (config) | Versionnée | Section |
|---|---|---|---|
| métriques Val | `paths.val_metrics` (§9 bis) | oui | Val vs Test |
| similarité | `paths.similarity_report` (§11) | oui | Recherche de questions similaires |
| analyse d'erreurs | `paths.error_analysis` | oui | Analyse d'erreurs |
| expériences DistilBERT | `paths.distilbert_experiments` | oui | DistilBERT : entraînement |
| historique d'entraînement | `models/distilbert/history.json` | non | courbes DistilBERT |
| split | `data/processed/` | non | données du split, plafond de P@3 |
| modèle recommandé et repli | `paths.serving` (`default_model`, puis le modèle suivant de `models` qui a un rapport Test) | oui | Recommandation |

Un JSON illisible est ignoré avec un avertissement. Un `n_samples`, une liste de `labels` ou un `split` qui diffère entre rapports Test produit un avertissement affiché dans le rapport.

**Balises.** Les blocs repris ailleurs (README, test de synchronisation) sont encadrés par `<!-- BEGIN:x -->` … `<!-- END:x -->`, avec `x` dans `report.MARKERS` : `test-results`, `val-test`, `recommendation`, `error-analysis`. Le bloc `test-results` ne dépend que de fichiers versionnés : `tests/unit/test_report_freshness.py` le régénère depuis les vrais `reports/` et vérifie qu'il est identique, octet pour octet, au bloc committé (ce test tourne aussi en CI). Le critère de la recommandation est consigné dans l'ADR 0005.

**`reports/error_analysis.json`** (version 1), écrit par `notebooks/02_error_analysis.ipynb` (`make error-analysis`, extra `dl`, lecture seule des modèles et du Test) : `schema_version`, `generated_at`, `split` (`"test"`), `n_questions`, `models`, `metrics_match` (micro-F1 recalculé depuis les modèles sauvegardés identique au rapport Test, par modèle), `correlated_confusions`, `empty_prediction_rate`, `divergence`, `frequency_f1_spearman`, `insights` (liste de `{id, text, values}` : `text` est rendu tel quel dans la section Analyse d'erreurs) et `figures` (chemins des PNG `error_*.png`).

**`reports/distilbert_experiments.json`** (version 1), écrit par `make experiments-summary` (`python -m stacktagger.export_experiments`, via `gh`) depuis le commentaire de l'issue #8 : `source` (issue, URL et date du commentaire), `criterion` et `criterion_text` (critère fixé à l'avance : la moyenne des seeds), `n_seeds`, `decimals`, `configs` (liste de `{config, mean, std, best_seed_val_micro_f1, duration_s, retained}`). Le rapport vérifie que la moyenne de la configuration retenue est égale, à `decimals` décimales, à `seeds.mean` de `val_metrics.json` (sinon, avertissement).
