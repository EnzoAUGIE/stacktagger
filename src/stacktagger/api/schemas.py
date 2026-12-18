"""Pydantic v2 request / response schemas of the API (PRD §8).

The title bounds, the default number of suggested tags and ``MAX_RESULTS`` (upper bound of
``top_k`` and ``k``, beyond which the request is rejected with 422) are part of the API
contract, not hyperparameters, hence constants here.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

TITLE_MIN_LENGTH = 3
TITLE_MAX_LENGTH = 300
DEFAULT_TOP_K = 5
MAX_RESULTS = 50

Title = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=TITLE_MIN_LENGTH, max_length=TITLE_MAX_LENGTH
    ),
]
Threshold = Annotated[
    float,
    Field(
        gt=0.0,
        lt=1.0,
        description=(
            "Global threshold in ]0, 1[ replacing every per-tag calibrated threshold for "
            "`above_threshold`; the calibrated thresholds are used when omitted."
        ),
    ),
]
ThresholdMode = Literal["calibrated", "global"]
TopK = Annotated[int, Field(ge=1, le=MAX_RESULTS, description="Number of tags of the Suggestion.")]


class PredictRequest(BaseModel):
    title: Title
    model: str | None = Field(
        default=None, description="Registry name; the service default model when omitted."
    )
    top_k: TopK = DEFAULT_TOP_K
    threshold: Threshold | None = None


class BatchPredictRequest(BaseModel):
    titles: list[Title] = Field(min_length=1)
    model: str | None = Field(
        default=None, description="Registry name; the service default model when omitted."
    )
    top_k: TopK = DEFAULT_TOP_K
    threshold: Threshold | None = None


class CompareRequest(BaseModel):
    title: Title
    top_k: TopK = DEFAULT_TOP_K
    threshold: Threshold | None = None


class SimilarRequest(BaseModel):
    title: Title
    k: int | None = Field(
        default=None,
        ge=1,
        le=MAX_RESULTS,
        description="Number of similar questions; search.k when omitted.",
    )


class TagScore(BaseModel):
    tag: str
    score: float
    above_threshold: bool


class PredictResponse(BaseModel):
    model: str
    tags: list[TagScore]
    latency_ms: float
    threshold_mode: ThresholdMode = "calibrated"
    threshold_used: float | None = Field(
        default=None, description="The global threshold applied; null in calibrated mode."
    )


class CompareResponse(BaseModel):
    predictions: list[PredictResponse]


class SimilarQuestionOut(BaseModel):
    post_id: int
    title: str
    tags: list[str]
    score: float


class SimilarResponse(BaseModel):
    results: list[SimilarQuestionOut]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str = Field(description='"ok", or "degraded" when a served model is unavailable.')
    default_model: str
    models_loaded: list[str]
    models_unavailable: dict[str, str]
    similarity_available: bool


class ModelInfo(BaseModel):
    name: str
    loaded: bool
    version: str | None = Field(description="trained_at of train_meta.json.")
    size_mb: float | None
    test_metrics: dict[str, float | None] | None


class TitlePrediction(BaseModel):
    index: int = Field(description="0-based position among the submitted titles.")
    title: str = Field(description="Stripped title, echoed back (never logged).")
    tags: list[TagScore] = Field(description="The Suggestion, ranked like /predict.")


class BatchPredictResponse(BaseModel):
    model: str
    n_titles: int
    predictions: list[TitlePrediction]
    latency_ms: float = Field(description="Whole batch.")
    threshold_mode: ThresholdMode = "calibrated"
    threshold_used: float | None = Field(
        default=None, description="The global threshold applied; null in calibrated mode."
    )
