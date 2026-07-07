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