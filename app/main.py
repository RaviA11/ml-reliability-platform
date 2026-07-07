from fastapi import FastAPI, HTTPException

from app.model_service import ModelService
from app.schemas import (
    PredictionRequest,
    PredictionResponse,
)


app = FastAPI(
    title="ML Reliability Platform",
    version="0.1.0",
)

model_service = ModelService()


@app.get("/health")
def health() -> dict:
    return {
        "status": "healthy",
        "model_loaded": True,
    }


@app.get("/model-info")
def model_info() -> dict:
    return {
        "input_features": model_service.input_features,
        "threshold": model_service.threshold,
        "feature_names": model_service.feature_names,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    request: PredictionRequest,
) -> PredictionResponse:
    try:
        result = model_service.predict(
            request.features
        )
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    return PredictionResponse(**result)