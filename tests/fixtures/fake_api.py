"""Fake HTTP session standing in for ``requests.Session`` in the demo tests (no network).

``FakeSession`` routes ``GET``/``POST`` by path to canned ``FakeResponse`` objects, records
every call with its ``timeout`` and can raise any exception (``ConnectionError``, ``Timeout``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

HEALTH_OK: dict[str, Any] = {
    "status": "ok",
    "default_model": "minilm_linear",
    "models_loaded": ["minilm_linear", "tfidf_linear", "distilbert", "naive"],
    "models_unavailable": {},
    "similarity_available": True,
}

HEALTH_DEGRADED: dict[str, Any] = {
    "status": "degraded",
    "default_model": "minilm_linear",
    "models_loaded": ["minilm_linear", "tfidf_linear", "naive"],
    "models_unavailable": {"distilbert": "extra dl not installed"},
    "similarity_available": False,
}

COMPARE: dict[str, Any] = {
    "predictions": [
        {
            "model": "tfidf_linear",
            "tags": [
                {"tag": "python", "score": 0.91, "above_threshold": True},
                {"tag": "json", "score": 0.12, "above_threshold": False},
            ],
            "latency_ms": 2.5,
        },
        {
            "model": "minilm_linear",
            "tags": [
                {"tag": "python", "score": 0.87, "above_threshold": True},
                {"tag": "django", "score": 0.08, "above_threshold": False},
            ],
            "latency_ms": 11.25,
        },
        {
            "model": "naive",
            "tags": [{"tag": "java", "score": 0.05, "above_threshold": False}],
            "latency_ms": 0.75,
        },
    ]
}

BATCH: dict[str, Any] = {
    "model": "minilm_linear",
    "n_titles": 2,
    "predictions": [
        {
            "index": 0,
            "title": "Parsing JSON with python requests",
            "tags": [
                {"tag": "python", "score": 0.91, "above_threshold": True},
                {"tag": "json", "score": 0.12, "above_threshold": False},
            ],
        },
        {
            "index": 1,
            "title": "Read a JSON file",
            "tags": [
                {"tag": "json", "score": 0.77, "above_threshold": True},
                {"tag": "python", "score": 0.4, "above_threshold": True},
            ],
        },
    ],
    "latency_ms": 6.5,
}

SIMILAR: dict[str, Any] = {
    "results": [
        {
            "post_id": 4321,
            "title": "Parsing JSON with python requests",
            "tags": ["python", "json"],
            "score": 0.83,
        },
        {"post_id": 99, "title": "Read a JSON file", "tags": ["python"], "score": 0.61},
    ],
    "latency_ms": 4.0,
}


class FakeResponse:
    """Minimal response: ``status_code`` and ``json()`` (raises ``ValueError`` on bad JSON)."""

    def __init__(self, status_code: int = 200, payload: Any = None, *, text: str | None = None):
        self.status_code = status_code
        self._text = text if text is not None else json.dumps(payload)

    def json(self) -> Any:
        return json.loads(self._text)


@dataclass
class Call:
    method: str
    url: str
    json: Any
    timeout: float | None
    data: Any = None
    files: Any = None


@dataclass
class FakeSession:
    """Routes by URL path; a route value is a ``FakeResponse`` or an exception to raise."""

    routes: dict[tuple[str, str], FakeResponse | BaseException] = field(default_factory=dict)
    calls: list[Call] = field(default_factory=list)

    @classmethod
    def healthy(cls, health: dict[str, Any] | None = None) -> FakeSession:
        return cls(
            {
                ("GET", "/health"): FakeResponse(200, health or HEALTH_OK),
                ("POST", "/predict/compare"): FakeResponse(200, COMPARE),
                ("POST", "/similar"): FakeResponse(200, SIMILAR),
                ("POST", "/predict/file"): FakeResponse(200, BATCH),
            }
        )

    @classmethod
    def failing(cls, exc: BaseException) -> FakeSession:
        methods_paths = [
            ("GET", "/health"),
            ("POST", "/predict/compare"),
            ("POST", "/similar"),
            ("POST", "/predict/file"),
        ]
        return cls(dict.fromkeys(methods_paths, exc))

    def _route(
        self,
        method: str,
        url: str,
        body: Any,
        timeout: float | None,
        data: Any = None,
        files: Any = None,
    ) -> FakeResponse:
        self.calls.append(Call(method, url, body, timeout, data, files))
        path = "/" + url.split("://", 1)[-1].split("/", 1)[-1]
        target = self.routes.get((method, path), FakeResponse(404, {"detail": "Not Found"}))
        if isinstance(target, BaseException):
            raise target
        return target

    def get(self, url: str, *, timeout: float | None = None) -> FakeResponse:
        return self._route("GET", url, None, timeout)

    def post(
        self,
        url: str,
        *,
        json: Any = None,
        data: Any = None,
        files: Any = None,
        timeout: float | None = None,
    ) -> FakeResponse:
        return self._route("POST", url, json, timeout, data, files)
