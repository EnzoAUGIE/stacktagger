"""FastAPI application (PRD §8): ``python -m stacktagger.api.main`` (``make serve``).

Models are loaded once at startup by ``TaggingService.from_config`` (Degraded mode when one is
missing), and the MiniLM encoder is warmed up there too (``TaggingService.warm_up``).

HTTP codes: 422 invalid body, 404 unknown model or model not enabled in ``serving.yaml``, 503
enabled model or similarity index not loaded; ``/health`` always answers 200 with ``status``
``"ok"`` or ``"degraded"``. The batch routes add 413 (body, file or batch too large) and 415
(file format), see ``stacktagger.api.uploads``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Annotated

import uvicorn
from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from stacktagger.api.dependencies import (
    ModelNotLoadedError,
    SimilarityUnavailableError,
    TaggingService,
    load_serving_config,
)
from stacktagger.api.logging import configure_json_logging
from stacktagger.api.schemas import (
    DEFAULT_TOP_K,
    MAX_RESULTS,
    BatchPredictRequest,
    BatchPredictResponse,
    CompareRequest,
    CompareResponse,
    HealthResponse,
    ModelInfo,
    PredictRequest,
    PredictResponse,
    SimilarRequest,
    SimilarResponse,
)
from stacktagger.api.uploads import (
    LIMITED_PATHS,
    BodySizeLimitMiddleware,
    UploadError,
    parse_titles_file,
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


async def _upload_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, UploadError)
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


def create_app(
    service: TaggingService | None = None, *, cors_origins: Sequence[str] = ()
) -> FastAPI:
    """The API; without ``service``, it is built from the configuration at startup.

    ``cors_origins``: browser origins allowed to call the API (``serving.yaml``); empty = no
    CORS header at all.
    """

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
    app.add_exception_handler(UploadError, _upload_error)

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

    app.add_middleware(
        BodySizeLimitMiddleware,
        paths=LIMITED_PATHS,
        max_body_bytes=lambda: app.state.service.limits.max_body_bytes,
    )

    # Added last = outermost: CORS headers also reach the 413 of the body limit.
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
            allow_credentials=False,
        )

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

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    def predict_batch(body: BatchPredictRequest, request: Request) -> BatchPredictResponse:
        """Suggestion of one model for each title of a JSON batch (one model call)."""
        return _service(request).suggest_batch(body.titles, body.model, body.top_k, source="json")

    @app.post("/predict/file", response_model=BatchPredictResponse)
    async def predict_file(
        request: Request,
        file: Annotated[UploadFile, File(description=".csv (column `title`) or .txt file")],
        model: Annotated[str, Form()] = "",
        top_k: Annotated[int, Form(ge=1, le=MAX_RESULTS)] = DEFAULT_TOP_K,
    ) -> BatchPredictResponse:
        """Suggestion for each title of an uploaded CSV or TXT file (limits in serving.yaml)."""
        service = _service(request)
        content = await file.read(service.limits.max_bytes + 1)  # bounded read
        titles = parse_titles_file(file.filename, file.content_type, content, service.limits)
        return await run_in_threadpool(
            service.suggest_batch, titles, model or None, top_k, source="file"
        )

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
        create_app(cors_origins=serving.cors_origins),
        host=serving.host,
        port=serving.port,
        log_level=serving.log_level.lower(),
        log_config=None,
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
