"""HTTP client of the Streamlit demo (T11): talks to the FastAPI service only.

Hides HTTP, timeouts, error mapping and JSON parsing behind ``ApiClient``. Only two
exceptions ever leave it: ``ApiUnavailableError`` (connection refused, timeout, invalid
``API_URL``) and ``ApiError`` (non-2xx status or unexpected payload).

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
HEALTH_TIMEOUT_S = 3.0
REQUEST_TIMEOUT_S = 15.0
FILE_TIMEOUT_S = 60.0  # a batch of up to max_batch_titles titles takes longer than one title
UPLOAD_CONTENT_TYPES = {".csv": "text/csv", ".txt": "text/plain"}  # else octet-stream
DEFAULT_UPLOAD_CONTENT_TYPE = "application/octet-stream"
RESULTS_CSV_COLUMNS = ("index", "title", "predicted_tags", "suggestion")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")  # a spreadsheet would run these as formulas
START_HINT = "make serve (local) ou docker compose up (Docker)"
UNEXPECTED_RESPONSE = "réponse inattendue de l'API"
STACK_OVERFLOW_QUESTION_URL = "https://stackoverflow.com/q/{post_id}"

T = TypeVar("T")


class ResponseLike(Protocol):
    status_code: int

    def json(self) -> Any: ...


class SessionLike(Protocol):
    def get(self, url: str, *, timeout: float) -> ResponseLike: ...

    def post(
        self,
        url: str,
        *,
        json: Any = None,
        data: Any = None,
        files: Any = None,
        timeout: float,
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
        timeout: float,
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
        except requests.RequestException as exc:
            # Connection refused, timeout, but also a malformed API_URL (InvalidSchema,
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
        timeout: float,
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
        return self._call("GET", "/health", None, HEALTH_TIMEOUT_S, _parse_health)

    def compare(self, title: str, top_k: int) -> list[ModelSuggestion]:
        body = {"title": title, "top_k": top_k}
        return self._call("POST", "/predict/compare", body, REQUEST_TIMEOUT_S, _parse_compare)

    def predict_file(
        self, filename: str, content: bytes, *, model: str | None, top_k: int
    ) -> BatchSuggestion:
        """Upload a ``.csv`` / ``.txt`` file of titles to ``/predict/file``.

        Raises:
            ApiUnavailableError: the API cannot be reached.
            ApiError: 413, 415, 422... with the readable ``detail`` written by the API (limits
                included: none is hard-coded in the demo).
        """
        extension = os.path.splitext(filename)[1].lower()
        content_type = UPLOAD_CONTENT_TYPES.get(extension, DEFAULT_UPLOAD_CONTENT_TYPE)
        form = {"top_k": str(top_k)}
        if model is not None:
            form["model"] = model
        return self._call(
            "POST",
            "/predict/file",
            None,
            FILE_TIMEOUT_S,
            _parse_batch,
            data=form,
            files={"file": (filename, content, content_type)},
        )

    def similar(self, title: str, k: int) -> list[SimilarQuestion]:
        body = {"title": title, "k": k}
        return self._call("POST", "/similar", body, REQUEST_TIMEOUT_S, _parse_similar)


def _parse_health(payload: dict[str, Any]) -> HealthStatus:
    return HealthStatus(
        status=str(payload["status"]),
        default_model=str(payload["default_model"]),
        models_loaded=[str(m) for m in payload["models_loaded"]],
        models_unavailable={str(k): str(v) for k, v in payload["models_unavailable"].items()},
        similarity_available=bool(payload["similarity_available"]),
    )


def _parse_compare(payload: dict[str, Any]) -> list[ModelSuggestion]:
    return [
        ModelSuggestion(
            model=str(prediction["model"]),
            tags=[
                TagSuggestion(str(t["tag"]), float(t["score"]), bool(t["above_threshold"]))
                for t in prediction["tags"]
            ],
            latency_ms=float(prediction["latency_ms"]),
        )
        for prediction in payload["predictions"]
    ]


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
