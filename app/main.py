from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException

from app.database import (
    get_recent_predictions,
    init_database,
    save_ground_truth,
    save_prediction,
)
from app.model_service import ModelService
from app.schemas import (
    DriftReportResponse,
    LabelRequest,
    LabelResponse,
    MonitoringReportResponse,
    PerformanceReportResponse,
    PredictionLogResponse,
    PredictionRequest,
    PredictionResponse,
    PromotionGateRequest,
    PromotionGateResponse,
)

from monitoring.performance import (
    build_performance_report,
)

from training.promote import evaluate_promotion_gate
from monitoring.drift import build_drift_report
from monitoring.report import build_monitoring_report


app = FastAPI(
    title="ML Reliability Platform",
    version="0.1.0",
)

model_service = ModelService()
init_database()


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
        "model_version": model_service.model_version,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    request: PredictionRequest,
) -> PredictionResponse:
    request_id = str(uuid4())
    start_time = perf_counter()

    try:
        result = model_service.predict(request.features)
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    latency_ms = (perf_counter() - start_time) * 1000

    save_prediction(
        request_id=request_id,
        model_version=model_service.model_version,
        prediction=result["prediction"],
        confidence=result["confidence"],
        threshold=result["threshold"],
        latency_ms=latency_ms,
        features=request.features,
    )

    return PredictionResponse(
        request_id=request_id,
        prediction=result["prediction"],
        confidence=result["confidence"],
        threshold=result["threshold"],
        model_version=model_service.model_version,
        latency_ms=latency_ms,
    )

@app.get(
    "/predictions/recent",
    response_model=list[PredictionLogResponse],
)
def recent_predictions() -> list[dict]:
    return get_recent_predictions()


@app.get(
    "/monitoring/report",
    response_model=MonitoringReportResponse,
)
def monitoring_report(
    limit: int = 100,
) -> MonitoringReportResponse:
    report = build_monitoring_report(limit=limit)
    return MonitoringReportResponse(**report)


@app.get(
    "/monitoring/drift",
    response_model=DriftReportResponse,
)
def drift_report(
    limit: int = 100,
) -> DriftReportResponse:
    report = build_drift_report(
        reference_mean=model_service.scaler_mean,
        reference_scale=model_service.scaler_scale,
        feature_names=model_service.feature_names,
        limit=limit,
    )

    return DriftReportResponse(**report)


@app.post(
    "/labels",
    response_model=LabelResponse,
)
def submit_label(
    request: LabelRequest,
) -> LabelResponse:
    try:
        save_ground_truth(
            request_id=request.request_id,
            actual_label=request.actual_label,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error),
        ) from error

    return LabelResponse(
        request_id=request.request_id,
        actual_label=request.actual_label,
        status="stored",
    )


@app.get(
    "/monitoring/performance",
    response_model=PerformanceReportResponse,
)
def performance_report(
    limit: int = 100,
) -> PerformanceReportResponse:
    report = build_performance_report(
        limit=limit
    )

    return PerformanceReportResponse(**report)


@app.post(
    "/promotion/evaluate",
    response_model=PromotionGateResponse,
)
def evaluate_model_promotion(
    request: PromotionGateRequest,
) -> PromotionGateResponse:
    result = evaluate_promotion_gate(
        production_metrics=(
            request.production_metrics.model_dump()
        ),
        candidate_metrics=(
            request.candidate_metrics.model_dump()
        ),
    )

    return PromotionGateResponse(**result)