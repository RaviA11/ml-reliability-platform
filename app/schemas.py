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