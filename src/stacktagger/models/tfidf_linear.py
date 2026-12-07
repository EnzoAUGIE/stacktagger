"""M1: word + character TF-IDF features and a one-vs-rest linear head, tuned on Val.

The vectorizers are fitted once on Train; each ``(classifier, C)`` candidate of the configured
search is then fitted on Train and scored on Val with per-tag thresholds (micro-F1).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from stacktagger.metrics import optimize_thresholds
from stacktagger.models.base import load_labels_and_thresholds, save_labels_and_thresholds
from stacktagger.models.context import ModelContext

logger = logging.getLogger(__name__)

PIPELINE_FILE = "pipeline.joblib"
SEARCH_RESULTS_FILE = "search_results.json"
TOP_FEATURES_FILE = "top_features.json"
CLASSIFIERS = ("logreg", "linear_svc_calibrated")

# Word tokens keep ``# + . -`` (preprocessing rule 5): an optional leading dot, a word
# character, then word characters or ``# + . -``, ending on a word character, ``#`` or ``+``.
# Keeps ``c#``, ``c++``, ``.net``, ``asp.net-mvc``, ``objective-c`` and the one-letter ``c``
# (scikit-learn's default ``\b\w\w+\b`` destroys all of them); a trailing ``.`` is dropped.
WORD_TOKEN_PATTERN = r"(?u)\.?\w(?:[\w#+.\-]*[\w#+])?"


@dataclass
class LinearHeadSearch:
    """Outcome of ``search_linear_head``: the selected head, its thresholds, every candidate."""

    estimator: OneVsRestClassifier
    thresholds: np.ndarray
    best: dict[str, Any]
    results: list[dict[str, Any]] = field(default_factory=list)


def build_features(params: dict[str, Any]) -> FeatureUnion:
    """Word (``w``) and character (``c``) TF-IDF vectorizers configured from ``params``."""
    word, char = params["word"], params["char"]
    return FeatureUnion(
        [
            (
                "w",
                TfidfVectorizer(
                    lowercase=params["lowercase"],
                    token_pattern=WORD_TOKEN_PATTERN,
                    ngram_range=tuple(word["ngram_range"]),
                    sublinear_tf=word["sublinear_tf"],
                    min_df=word["min_df"],
                ),
            ),
            (
                "c",
                TfidfVectorizer(
                    lowercase=params["lowercase"],
                    analyzer=char["analyzer"],
                    ngram_range=tuple(char["ngram_range"]),
                    sublinear_tf=char["sublinear_tf"],
                    min_df=char["min_df"],
                ),
            ),
        ]
    )


def _make_head(
    classifier: str, C: float, params: dict[str, Any], random_state: int | None
) -> OneVsRestClassifier:
    if classifier == "logreg":
        base: Any = LogisticRegression(
            C=C,
            class_weight=params["class_weight"],
            max_iter=params["max_iter"],
            random_state=random_state,
        )
    elif classifier == "linear_svc_calibrated":
        # CalibratedClassifierCV keeps scikit-learn's default cv (5 stratified folds):
        # the config has no key for it.
        base = CalibratedClassifierCV(
            LinearSVC(
                C=C,
                class_weight=params["class_weight"],
                max_iter=params["max_iter"],
                random_state=random_state,
            )
        )
    else:
        raise ValueError(f"Unknown classifier {classifier!r}; expected one of {list(CLASSIFIERS)}")
    return OneVsRestClassifier(base, n_jobs=params.get("n_jobs"))


def _linear_weights(estimator: Any) -> np.ndarray | None:
    """Coefficient vector of one OvR binary estimator (``None`` for a constant predictor)."""
    if hasattr(estimator, "coef_"):
        return np.asarray(estimator.coef_).ravel()
    if isinstance(estimator, CalibratedClassifierCV):
        coefs = [np.asarray(c.estimator.coef_).ravel() for c in estimator.calibrated_classifiers_]
        return np.mean(coefs, axis=0)
    return None


def search_linear_head(
    X_tr: Any,
    Y_tr: np.ndarray,
    X_val: Any,
    Y_val: np.ndarray,
    candidates: list[tuple[str, float]],
    params: dict[str, Any],
    grid: np.ndarray,
    default: float,
    *,
    random_state: int | None = None,
) -> LinearHeadSearch:
    """Fit every ``(classifier, C)`` candidate on Train and keep the best Val micro-F1.

    Each candidate's per-tag thresholds are tuned on Val with ``grid`` / ``default`` before its
    micro-F1 is computed. On a tie, the first candidate in ``candidates`` order wins.
    """
    best: LinearHeadSearch | None = None
    results: list[dict[str, Any]] = []
    for classifier, C in candidates:
        head = _make_head(classifier, C, params, random_state).fit(X_tr, Y_tr)
        scores = head.predict_proba(X_val)
        thresholds = optimize_thresholds(Y_val, scores, grid, default)
        f1 = float(f1_score(Y_val, scores >= thresholds, average="micro", zero_division=0))
        result = {"classifier": classifier, "C": float(C), "val_micro_f1": f1}
        results.append(result)
        logger.info("Candidate %s C=%g: val micro_f1=%.4f", classifier, C, f1)
        if best is None or f1 > best.best["val_micro_f1"]:
            best = LinearHeadSearch(estimator=head, thresholds=thresholds, best=result)
    if best is None:
        raise ValueError("search_linear_head needs at least one candidate")
    best.results = results
    return best


class TfidfLinearModel:
    """Word + char TF-IDF features with a linear one-vs-rest head selected on Val."""

    name = "tfidf_linear"

    def __init__(
        self,
        labels: list[str],
        params: dict[str, Any],
        seed: int,
        *,
        context: ModelContext | None = None,
    ) -> None:
        self.labels = list(labels)
        self.params = dict(params)
        self.seed = seed
        self.context = context
        self.thresholds: np.ndarray | None = None
        self.pipeline: Pipeline | None = None
        self.best_: dict[str, Any] = {}
        self.search_results_: list[dict[str, Any]] = []

    def fit(
        self, X_train: list[str], Y_train: np.ndarray, X_val: list[str], Y_val: np.ndarray
    ) -> TfidfLinearModel:
        """Fit the features on Train, search the linear head on Val, keep its thresholds."""
        if self.context is None:
            raise ValueError(
                "TfidfLinearModel.fit requires a ModelContext; build the model with "
                "registry.create_model or pass context=ModelContext.from_config(cfg)"
            )
        ctx = self.context
        features = build_features(self.params)
        F_train = features.fit_transform(X_train)
        F_val = features.transform(X_val)
        search = self.params["search"]
        candidates = [(clf, C) for clf in search["classifiers"] for C in search["C"]]
        found = search_linear_head(
            F_train,
            np.asarray(Y_train),
            F_val,
            np.asarray(Y_val),
            candidates,
            self.params,
            np.asarray(ctx.threshold_grid),
            ctx.default_threshold,
            random_state=self.seed,
        )
        self.pipeline = Pipeline([("features", features), ("clf", found.estimator)])
        self.thresholds = found.thresholds
        self.best_, self.search_results_ = found.best, found.results
        self._log_search_to_mlflow()
        return self

    def _log_search_to_mlflow(self) -> None:
        """Log the search and the top features when an MLflow run is active (no-op otherwise)."""
        import mlflow

        if mlflow.active_run() is None:
            return
        mlflow.log_metrics(
            {
                f"search/{r['classifier']}_C{r['C']}/val_micro_f1": r["val_micro_f1"]
                for r in self.search_results_
            }
        )
        mlflow.log_dict(self.top_features(), TOP_FEATURES_FILE)

    def top_features(self) -> dict[str, list[dict[str, Any]]]:
        """Per tag, the ``top_features`` highest-weighted features, by decreasing weight.

        Features are prefixed ``w:`` (word n-gram) or ``c:`` (character n-gram). Weights are the
        logistic regression coefficients, or the mean of the calibrated ``LinearSVC`` folds'
        coefficients. A tag constant in Train has no learned weights, hence an empty list.
        """
        if self.pipeline is None:
            raise ValueError("TfidfLinearModel must be fitted or loaded before explaining")
        names = [
            name.replace("__", ":", 1)
            for name in self.pipeline.named_steps["features"].get_feature_names_out()
        ]
        n_top = int(self.params["top_features"])
        top: dict[str, list[dict[str, Any]]] = {}
        for tag, estimator in zip(
            self.labels, self.pipeline.named_steps["clf"].estimators_, strict=True
        ):
            weights = _linear_weights(estimator)
            if weights is None:
                top[tag] = []
                continue
            order = np.argsort(-weights, kind="stable")[:n_top]
            top[tag] = [{"feature": names[i], "weight": float(weights[i])} for i in order]
        return top

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Per-tag probabilities, shape ``(len(texts), n_labels)``."""
        if self.pipeline is None:
            raise ValueError("TfidfLinearModel must be fitted or loaded before predicting")
        if len(texts) == 0:
            return np.zeros((0, len(self.labels)))
        return np.asarray(self.pipeline.predict_proba(list(texts)), dtype=float)

    def save(self, path: Path) -> None:
        """Write ``pipeline.joblib``, ``labels_thresholds.json``, ``search_results.json`` and
        ``top_features.json``."""
        if self.pipeline is None or self.thresholds is None:
            raise ValueError("TfidfLinearModel must be fitted before being saved")
        save_labels_and_thresholds(path, self.labels, self.thresholds)
        joblib.dump(self.pipeline, path / PIPELINE_FILE)
        search = {
            "params": self.params,
            "seed": self.seed,
            "best": self.best_,
            "results": self.search_results_,
        }
        (path / SEARCH_RESULTS_FILE).write_text(json.dumps(search, indent=2), encoding="utf-8")
        (path / TOP_FEATURES_FILE).write_text(
            json.dumps(self.top_features(), indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> TfidfLinearModel:
        """Rebuild a fitted model from ``path``, without any context."""
        labels, thresholds = load_labels_and_thresholds(path)
        search = json.loads((path / SEARCH_RESULTS_FILE).read_text(encoding="utf-8"))
        model = cls(labels, search["params"], search["seed"])
        model.pipeline = joblib.load(path / PIPELINE_FILE)
        model.thresholds = thresholds
        model.best_, model.search_results_ = search["best"], search["results"]
        return model
