from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ...,
        description="Thirty numerical input features.",
    )


class PredictionResponse(BaseModel):
    request_id: str
    prediction: int
    confidence: float
    threshold: float
    model_version: str
    latency_ms: float


class PredictionLogResponse(PredictionResponse):
    created_at: str


class MonitoringReportResponse(BaseModel):
    status: str
    sample_size: int
    positive_rate: float | None
    mean_predicted_confidence: float | None
    low_confidence_fraction: float | None
    median_latency_ms: float | None
    p95_latency_ms: float | None
    alerts: list[str]


class DriftedFeatureResponse(BaseModel):
    feature: str
    standardized_mean_shift: float
    is_drifted: bool


class DriftReportResponse(BaseModel):
    status: str
    sample_size: int
    drifted_feature_count: int
    drifted_feature_fraction: float
    top_drifted_features: list[
        DriftedFeatureResponse
    ]
    alerts: list[str]

class LabelRequest(BaseModel):
    request_id: str
    actual_label: int = Field(
        ...,
        ge=0,
        le=1,
        description="The actual binary outcome: 0 or 1.",
    )


class LabelResponse(BaseModel):
    request_id: str
    actual_label: int
    status: str


class PerformanceReportResponse(BaseModel):
    status: str
    sample_size: int
    accuracy: float | None
    precision: float | None
    recall: float | None
    f1_score: float | None
    roc_auc: float | None
    retraining_recommended: bool
    alerts: list[str]


class ModelMetrics(BaseModel):
    accuracy: float = Field(..., ge=0.0, le=1.0)
    f1_score: float = Field(..., ge=0.0, le=1.0)
    roc_auc: float = Field(..., ge=0.0, le=1.0)


class PromotionGateRequest(BaseModel):
    production_metrics: ModelMetrics
    candidate_metrics: ModelMetrics


class PromotionGateResponse(BaseModel):
    promote: bool
    gates: dict[str, bool]
    metric_deltas: dict[str, float]
    reasons: list[str]