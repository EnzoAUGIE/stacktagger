"""FastAPI application (PRD §8): ``python -m stacktagger.api.main`` (``make serve``).

Models are loaded once at startup by ``TaggingService.from_config`` (Degraded mode when one is
missing), and the MiniLM encoder is warmed up there too (``TaggingService.warm_up``).

HTTP codes: 422 invalid body, 404 unknown model or model not enabled in ``serving.yaml``, 503
enabled model or similarity index not loaded; ``/health`` always answers 200 with ``status``
``"ok"`` or ``"degraded"``. With ``require_healthy`` (Render, T26) the startup fails instead of
serving a degraded service. The batch routes add 413 (body, file or batch too large) and 415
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
from fastapi.responses import JSONResponse, RedirectResponse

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

STARTUP_REFUSED = "Démarrage refusé"
STARTUP_HINT = (
    "vérifiez que la révision STACKTAGGER_MODELS_REVISION contient l'encodeur ONNX "
    "(docs/deployment.md, section Render)"
)


def _service(request: Request) -> TaggingService:
    return request.app.state.service


def _error(status_code: int) -> Callable[[Request, Exception], JSONResponse]:
    def handler(request: Request, exc: Exception) -> JSONResponse:
        detail = exc.args[0] if exc.args else str(exc)
        return JSONResponse(status_code=status_code, content={"detail": str(detail)})

    return handler


def _check_healthy(service: TaggingService) -> None:
    """Raise (after logging) when ``service`` is degraded: strict startup."""
    health = service.health()
    if health.status == "ok":
        return
    similarity = "" if health.similarity_available else service.similarity_reason
    message = (
        f"{STARTUP_REFUSED} : service dégradé, models_unavailable={health.models_unavailable}, "
        f"similarité : {similarity or 'disponible'} ; {STARTUP_HINT}"
    )
    logger.error(message)
    raise RuntimeError(message)


def _upload_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, UploadError)
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


def create_app(
    service: TaggingService | None = None,
    *,
    cors_origins: Sequence[str] = (),
    require_healthy: bool = False,
) -> FastAPI:
    """The API; without ``service``, it is built from the configuration at startup.

    ``cors_origins``: browser origins allowed to call the API (``serving.yaml``); empty = no
    CORS header at all. ``require_healthy``: the startup fails if the service is degraded once
    the encoder is warmed up.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.service is None:
            cfg = load_config()
            serving = load_serving_config(cfg)
            configure_json_logging(serving.log_level)
            app.state.service = TaggingService.from_config(cfg, serving)
        app.state.service.warm_up()
        if require_healthy:
            _check_healthy(app.state.service)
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

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        """The interactive documentation is the landing page of the API."""
        return RedirectResponse("/docs")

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
        return _service(request).suggest(body.title, body.model, body.top_k, body.threshold)

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    def predict_batch(body: BatchPredictRequest, request: Request) -> BatchPredictResponse:
        """Suggestion of one model for each title of a JSON batch (one model call)."""
        return _service(request).suggest_batch(
            body.titles, body.model, body.top_k, source="json", threshold=body.threshold
        )

    @app.post("/predict/file", response_model=BatchPredictResponse)
    async def predict_file(
        request: Request,
        file: Annotated[UploadFile, File(description=".csv (column `title`) or .txt file")],
        model: Annotated[str, Form()] = "",
        top_k: Annotated[int, Form(ge=1, le=MAX_RESULTS)] = DEFAULT_TOP_K,
        threshold: Annotated[float | None, Form(gt=0.0, lt=1.0)] = None,
    ) -> BatchPredictResponse:
        """Suggestion for each title of an uploaded CSV or TXT file (limits in serving.yaml)."""
        service = _service(request)
        content = await file.read(service.limits.max_bytes + 1)  # bounded read
        titles = parse_titles_file(file.filename, file.content_type, content, service.limits)
        return await run_in_threadpool(
            service.suggest_batch,
            titles,
            model or None,
            top_k,
            source="file",
            threshold=threshold,
        )

    @app.post("/predict/compare", response_model=CompareResponse)
    def compare(body: CompareRequest, request: Request) -> CompareResponse:
        """Suggestions of every loaded model."""
        return _service(request).compare(body.title, body.top_k, body.threshold)

    @app.post("/similar", response_model=SimilarResponse)
    def similar(body: SimilarRequest, request: Request) -> SimilarResponse:
        """Indexed questions closest to the title (potential duplicates)."""
        return _service(request).similar(body.title, body.k)

    return app


def main(*, port: int | None = None, require_healthy: bool = False) -> int:
    """Serve the API on the host and port of ``serving.yaml`` (``port`` overrides it).

    Logging stays ours (JSON): no uvicorn ``log_config``, and no uvicorn access log since the
    middleware already emits one ``request`` event per HTTP request.
    """
    serving = load_serving_config(load_config())
    configure_json_logging(serving.log_level)
    uvicorn.run(
        create_app(cors_origins=serving.cors_origins, require_healthy=require_healthy),
        host=serving.host,
        port=serving.port if port is None else port,
        log_level=serving.log_level.lower(),
        log_config=None,
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
