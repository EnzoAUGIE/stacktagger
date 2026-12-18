"""HTTP client of the Streamlit demo (T11): talks to the FastAPI service only.

Hides HTTP, timeouts, error mapping and JSON parsing behind ``ApiClient``. Only two
families of exceptions ever leave it: ``ApiUnavailableError`` (connection refused, invalid
``API_URL``, or its subclasses ``ApiWakingError`` on timeout and ``ApiFileTimeoutError`` when a
file takes too long) and ``ApiError`` (non-2xx status or
unexpected payload). On a free hosting plan (T26) the API sleeps when idle and its proxy holds
the request while it wakes up, hence the long read timeout.

Import constraint: this module runs in the light demo image (no torch, no pydantic, no yaml),
so it only imports the standard library and ``requests``. ``API_URL`` is read from the
environment, not from ``configs/config.yaml`` (documented exception to rule 6).
"""

from __future__ import annotations

import csv
import io
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import requests

API_URL_ENV = "API_URL"
DEFAULT_API_URL = "http://localhost:8000"
CONNECT_TIMEOUT_S = 3.05  # short: a stopped local API must fail at once
WAKE_TIMEOUT_S = 90.0  # read timeout of /health and of one-title requests (cold start)
FILE_TIMEOUT_S = 600.0  # twice the slowest English file measured locally under Render limits
TIMEOUT = (CONNECT_TIMEOUT_S, WAKE_TIMEOUT_S)
FILE_TIMEOUT = (CONNECT_TIMEOUT_S, FILE_TIMEOUT_S)
API_WAKING_MESSAGE = "L'API se réveille, environ 1 min. Réessayez dans un instant."
FILE_TIMEOUT_MESSAGE = (
    "Le traitement de ce fichier dépasse le délai d'attente. Réduisez le nombre de lignes, puis "
    "réessayez dans un instant : le calcul précédent peut encore être en cours."
)
UPLOAD_CONTENT_TYPES = {".csv": "text/csv", ".txt": "text/plain"}  # else octet-stream
DEFAULT_UPLOAD_CONTENT_TYPE = "application/octet-stream"
RESULTS_CSV_COLUMNS = ("index", "title", "predicted_tags", "suggestion")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")  # a spreadsheet would run these as formulas
START_HINT = "make serve (local) ou docker compose up (Docker)"
UNEXPECTED_RESPONSE = "réponse inattendue de l'API"
STACK_OVERFLOW_QUESTION_URL = "https://stackoverflow.com/q/{post_id}"

T = TypeVar("T")
Timeout = tuple[float, float]  # (connect, read), in seconds


class ResponseLike(Protocol):
    status_code: int

    def json(self) -> Any: ...


class SessionLike(Protocol):
    def get(self, url: str, *, timeout: Timeout) -> ResponseLike: ...

    def post(
        self,
        url: str,
        *,
        json: Any = None,
        data: Any = None,
        files: Any = None,
        timeout: Timeout,
    ) -> ResponseLike: ...


@dataclass(frozen=True)
class TagSuggestion:
    tag: str
    score: float
    above_threshold: bool


@dataclass(frozen=True)
class ModelSuggestion:
    model: str
    tags: list[TagSuggestion]
    latency_ms: float
    threshold_mode: str = "calibrated"  # "calibrated" | "global"
    threshold_used: float | None = None  # the global threshold applied; None when calibrated


@dataclass(frozen=True)
class TitleSuggestion:
    """The Suggestion of one title of a batch (``index`` = position in the submitted file)."""

    index: int
    title: str
    tags: list[TagSuggestion]

    @property
    def predicted(self) -> list[str]:
        """Tags that reach their per-tag threshold (the Prediction)."""
        return [t.tag for t in self.tags if t.above_threshold]


@dataclass(frozen=True)
class BatchSuggestion:
    model: str
    n_titles: int
    predictions: list[TitleSuggestion]
    latency_ms: float
    threshold_mode: str = "calibrated"
    threshold_used: float | None = None


@dataclass(frozen=True)
class SimilarQuestion:
    post_id: int
    title: str
    tags: list[str]
    score: float

    @property
    def url(self) -> str:
        return STACK_OVERFLOW_QUESTION_URL.format(post_id=self.post_id)


@dataclass(frozen=True)
class HealthStatus:
    status: str
    default_model: str
    models_loaded: list[str]
    models_unavailable: dict[str, str]
    similarity_available: bool

    @property
    def degraded(self) -> bool:
        return self.status != "ok"


class ApiUnavailableError(Exception):
    """The API cannot be reached (connection refused, timeout or invalid URL)."""


class ApiWakingError(ApiUnavailableError):
    """The API did not answer in time: it is most likely waking up."""


class ApiFileTimeoutError(ApiUnavailableError):
    """The API accepted a file but did not answer in time: the file is too long to process."""


class ApiError(Exception):
    """The API answered with a non-2xx status or an unexpected payload."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"HTTP {status_code} : {detail}")
        self.status_code = status_code
        self.detail = detail


def _readable_detail(detail: Any) -> str:
    """Flatten FastAPI's 422 list of errors into ``"field: message; ..."``."""
    if isinstance(detail, list):
        parts = []
        for error in detail:
            if isinstance(error, dict):
                loc = [str(p) for p in error.get("loc", []) if p != "body"]
                msg = str(error.get("msg", error))
                parts.append(f"{'.'.join(loc)}: {msg}" if loc else msg)
            else:
                parts.append(str(error))
        return "; ".join(parts)
    return str(detail)


class ApiClient:
    """Typed client of ``/health``, ``/predict/compare`` and ``/similar``."""

    def __init__(self, base_url: str, *, session: SessionLike | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._session: SessionLike = session if session is not None else requests.Session()

    def _send(
        self,
        method: str,
        path: str,
        body: Any,
        timeout: Timeout,
        *,
        data: Any = None,
        files: Any = None,
    ) -> tuple[int, Any]:
        url = f"{self.base_url}{path}"
        try:
            if method == "GET":
                response = self._session.get(url, timeout=timeout)
            elif files is not None:
                response = self._session.post(url, data=data, files=files, timeout=timeout)
            else:
                response = self._session.post(url, json=body, timeout=timeout)
        except requests.Timeout as exc:
            raise ApiWakingError(API_WAKING_MESSAGE) from exc
        except requests.RequestException as exc:
            # Connection refused, but also a malformed API_URL (InvalidSchema,
            # InvalidURL): the demo must show a clear message, never a traceback.
            raise ApiUnavailableError(
                f"API injoignable à {self.base_url}. Démarrez-la avec : {START_HINT}."
            ) from exc
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if response.status_code >= 400:
            if isinstance(payload, dict) and "detail" in payload:
                raise ApiError(response.status_code, _readable_detail(payload["detail"]))
            raise ApiError(response.status_code, f"erreur HTTP {response.status_code}")
        if payload is None:
            raise ApiError(response.status_code, UNEXPECTED_RESPONSE)
        return response.status_code, payload

    def _call(
        self,
        method: str,
        path: str,
        body: Any,
        timeout: Timeout,
        parse: Callable[[Any], T],
        *,
        data: Any = None,
        files: Any = None,
    ) -> T:
        status_code, payload = self._send(method, path, body, timeout, data=data, files=files)
        try:
            return parse(payload)
        except (KeyError, TypeError, ValueError) as exc:
            raise ApiError(status_code, UNEXPECTED_RESPONSE) from exc

    def health(self) -> HealthStatus:
        return self._call("GET", "/health", None, TIMEOUT, _parse_health)

    def compare(
        self, title: str, top_k: int, *, threshold: float | None = None
    ) -> list[ModelSuggestion]:
        """Suggestions of every loaded model; ``threshold`` is sent only when given (global mode)."""
        body = _with_threshold({"title": title, "top_k": top_k}, threshold)
        return self._call("POST", "/predict/compare", body, TIMEOUT, _parse_compare)

    def predict(
        self, title: str, top_k: int, *, model: str, threshold: float | None = None
    ) -> ModelSuggestion:
        """Suggestion of one model through ``/predict`` (``threshold``: global mode only)."""
        body = _with_threshold({"title": title, "model": model, "top_k": top_k}, threshold)
        return self._call("POST", "/predict", body, TIMEOUT, _parse_prediction)

    def predict_file(
        self,
        filename: str,
        content: bytes,
        *,
        model: str | None,
        top_k: int,
        threshold: float | None = None,
    ) -> BatchSuggestion:
        """Upload a ``.csv`` / ``.txt`` file of titles to ``/predict/file``.

        Raises:
            ApiFileTimeoutError: no answer within ``FILE_TIMEOUT_S``.
            ApiUnavailableError: the API cannot be reached.
            ApiError: 413, 415, 422... with the readable ``detail`` written by the API (limits
                included: none is hard-coded in the demo).
        """
        extension = os.path.splitext(filename)[1].lower()
        content_type = UPLOAD_CONTENT_TYPES.get(extension, DEFAULT_UPLOAD_CONTENT_TYPE)
        form = {"top_k": str(top_k)}
        if model is not None:
            form["model"] = model
        if threshold is not None:
            form["threshold"] = str(threshold)
        try:
            return self._call(
                "POST",
                "/predict/file",
                None,
                FILE_TIMEOUT,
                _parse_batch,
                data=form,
                files={"file": (filename, content, content_type)},
            )
        except ApiWakingError as exc:
            if not isinstance(exc.__cause__, requests.ReadTimeout):
                raise
            raise ApiFileTimeoutError(FILE_TIMEOUT_MESSAGE) from exc

    def similar(self, title: str, k: int) -> list[SimilarQuestion]:
        body = {"title": title, "k": k}
        return self._call("POST", "/similar", body, TIMEOUT, _parse_similar)


def _with_threshold(body: dict[str, Any], threshold: float | None) -> dict[str, Any]:
    """Add ``threshold`` to a request body only in global mode (absent = calibrated)."""
    return body if threshold is None else {**body, "threshold": threshold}


def _threshold_used(payload: dict[str, Any]) -> float | None:
    value = payload.get("threshold_used")
    return None if value is None else float(value)


def _parse_health(payload: dict[str, Any]) -> HealthStatus:
    return HealthStatus(
        status=str(payload["status"]),
        default_model=str(payload["default_model"]),
        models_loaded=[str(m) for m in payload["models_loaded"]],
        models_unavailable={str(k): str(v) for k, v in payload["models_unavailable"].items()},
        similarity_available=bool(payload["similarity_available"]),
    )


def _parse_prediction(prediction: dict[str, Any]) -> ModelSuggestion:
    return ModelSuggestion(
        model=str(prediction["model"]),
        tags=[
            TagSuggestion(str(t["tag"]), float(t["score"]), bool(t["above_threshold"]))
            for t in prediction["tags"]
        ],
        latency_ms=float(prediction["latency_ms"]),
        threshold_mode=str(prediction.get("threshold_mode", "calibrated")),
        threshold_used=_threshold_used(prediction),
    )


def _parse_compare(payload: dict[str, Any]) -> list[ModelSuggestion]:
    return [_parse_prediction(prediction) for prediction in payload["predictions"]]


def _parse_batch(payload: dict[str, Any]) -> BatchSuggestion:
    return BatchSuggestion(
        model=str(payload["model"]),
        n_titles=int(payload["n_titles"]),
        predictions=[
            TitleSuggestion(
                index=int(p["index"]),
                title=str(p["title"]),
                tags=[
                    TagSuggestion(str(t["tag"]), float(t["score"]), bool(t["above_threshold"]))
                    for t in p["tags"]
                ],
            )
            for p in payload["predictions"]
        ],
        latency_ms=float(payload["latency_ms"]),
        threshold_mode=str(payload.get("threshold_mode", "calibrated")),
        threshold_used=_threshold_used(payload),
    )


def _parse_similar(payload: dict[str, Any]) -> list[SimilarQuestion]:
    return [
        SimilarQuestion(
            post_id=int(r["post_id"]),
            title=str(r["title"]),
            tags=[str(t) for t in r["tags"]],
            score=float(r["score"]),
        )
        for r in payload["results"]
    ]


def client_from_env(session: SessionLike | None = None) -> ApiClient:
    """Client of ``$API_URL`` (default ``http://localhost:8000``)."""
    return ApiClient(os.environ.get(API_URL_ENV) or DEFAULT_API_URL, session=session)


def order_for_display(
    suggestions: list[ModelSuggestion], recommended: str
) -> list[ModelSuggestion]:
    """Recommended model first, the others in API order."""
    first = [s for s in suggestions if s.model == recommended]
    return first + [s for s in suggestions if s.model != recommended]


def _safe_cell(text: str) -> str:
    """Neutralise spreadsheet formulas (CSV injection) with a leading apostrophe."""
    return f"'{text}" if text.startswith(_FORMULA_PREFIXES) else text


def results_to_csv(batch: BatchSuggestion) -> str:
    """The results of a batch as CSV: ``index,title,predicted_tags,suggestion``.

    ``predicted_tags`` is ``a;b`` (tags reaching their threshold), ``suggestion`` is
    ``tag:0.91;tag:0.12`` (scores with 2 decimals).
    """
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(RESULTS_CSV_COLUMNS)
    for prediction in batch.predictions:
        writer.writerow(
            [
                prediction.index,
                _safe_cell(prediction.title),
                _safe_cell(";".join(prediction.predicted)),
                _safe_cell(";".join(f"{t.tag}:{t.score:.2f}" for t in prediction.tags)),
            ]
        )
    return out.getvalue()


def example_csv(titles: list[str]) -> str:
    """A ready-to-upload CSV: a ``title`` header and one quoted title per line."""
    out = io.StringIO()
    writer = csv.writer(out, quoting=csv.QUOTE_ALL, lineterminator="\n")
    out.write("title\n")
    for title in titles:
        writer.writerow([title])
    return out.getvalue()
