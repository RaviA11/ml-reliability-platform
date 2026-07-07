from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ...,
        description="Thirty numerical input features.",
    )


class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
    threshold: float