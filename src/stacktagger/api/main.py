"""FastAPI application (PRD §8): ``python -m stacktagger.api.main`` (``make serve``).

Models are loaded once at startup by ``TaggingService.from_config`` (Degraded mode when one is
missing), and the MiniLM encoder is warmed up there too (``TaggingService.warm_up``).

HTTP codes: 422 invalid body, 404 unknown model or model not enabled in ``serving.yaml``, 503
enabled model or similarity index not loaded; ``/health`` always answers 200 with ``status``
``"ok"`` or ``"degraded"``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from stacktagger.api.dependencies import (
    ModelNotLoadedError,
    SimilarityUnavailableError,
    TaggingService,
    load_serving_config,
)
from stacktagger.api.logging import configure_json_logging
from stacktagger.api.schemas import (
    CompareRequest,
    CompareResponse,
    HealthResponse,
    ModelInfo,
    PredictRequest,
    PredictResponse,
    SimilarRequest,
    SimilarResponse,
)
from stacktagger.config import load_config
from stacktagger.models.registry import UnknownModelError

# Not ``__name__``: it is "__main__" under ``python -m stacktagger.api.main``.
logger = logging.getLogger("stacktagger.api.main")


def _service(request: Request) -> TaggingService:
    return request.app.state.service


def _error(status_code: int) -> Callable[[Request, Exception], Awaitable[JSONResponse]]:
    async def handler(request: Request, exc: Exception) -> JSONResponse:
        detail = exc.args[0] if exc.args else str(exc)
        return JSONResponse(status_code=status_code, content={"detail": str(detail)})

    return handler


def create_app(service: TaggingService | None = None) -> FastAPI:
    """The API; without ``service``, it is built from the configuration at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.service is None:
            cfg = load_config()
            serving = load_serving_config(cfg)
            configure_json_logging(serving.log_level)
            app.state.service = TaggingService.from_config(cfg, serving)
        app.state.service.warm_up()
        yield

    app = FastAPI(
        title="StackTagger API",
        description="Suggestion de tags Stack Overflow et questions similaires à partir du titre.",
        lifespan=lifespan,
    )
    app.state.service = service
    app.add_exception_handler(UnknownModelError, _error(404))
    app.add_exception_handler(ModelNotLoadedError, _error(503))
    app.add_exception_handler(SimilarityUnavailableError, _error(503))

    @app.middleware("http")
    async def log_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        logger.info(
            "request",
            extra={
                "event": "request",
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": (time.perf_counter() - start) * 1000.0,
            },
        )
        return response

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        """Loaded and unavailable models; ``degraded`` when one of them is missing."""
        return _service(request).health()

    @app.get("/models", response_model=list[ModelInfo])
    def models(request: Request) -> list[ModelInfo]:
        """Served models: version, size and key Test metrics."""
        return _service(request).models_info()

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        """Suggestion of one model (the default model when ``model`` is omitted)."""
        return _service(request).suggest(body.title, body.model, body.top_k)

    @app.post("/predict/compare", response_model=CompareResponse)
    def compare(body: CompareRequest, request: Request) -> CompareResponse:
        """Suggestions of every loaded model."""
        return _service(request).compare(body.title, body.top_k)

    @app.post("/similar", response_model=SimilarResponse)
    def similar(body: SimilarRequest, request: Request) -> SimilarResponse:
        """Indexed questions closest to the title (potential duplicates)."""
        return _service(request).similar(body.title, body.k)

    return app


def main() -> int:
    """Serve the API on the host and port of ``serving.yaml``.

    Logging stays ours (JSON): no uvicorn ``log_config``, and no uvicorn access log since the
    middleware already emits one ``request`` event per HTTP request.
    """
    serving = load_serving_config(load_config())
    configure_json_logging(serving.log_level)
    uvicorn.run(
        create_app(),
        host=serving.host,
        port=serving.port,
        log_level=serving.log_level.lower(),
        log_config=None,
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
