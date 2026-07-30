import numpy as np

from app.database import get_recent_predictions
from training.config import (
    LATENCY_ALERT_THRESHOLD_MS,
    LOW_CONFIDENCE_ALERT_FRACTION,
    LOW_CONFIDENCE_THRESHOLD,
)


def build_monitoring_report(limit: int = 100) -> dict:
    records = get_recent_predictions(limit=limit)

    if not records:
        return {
            "status": "no_data",
            "sample_size": 0,
            "positive_rate": None,
            "mean_predicted_confidence": None,
            "low_confidence_fraction": None,
            "median_latency_ms": None,
            "p95_latency_ms": None,
            "alerts": ["No prediction records are available."],
        }

    probabilities = np.asarray(
        [record["confidence"] for record in records],
        dtype=np.float64,
    )

    predictions = np.asarray(
        [record["prediction"] for record in records],
        dtype=np.int64,
    )

    latencies = np.asarray(
        [record["latency_ms"] for record in records],
        dtype=np.float64,
    )

    # Confidence in whichever class the model predicted.
    predicted_confidences = np.maximum(
        probabilities,
        1.0 - probabilities,
    )

    low_confidence_fraction = float(
        np.mean(
            predicted_confidences < LOW_CONFIDENCE_THRESHOLD
        )
    )

    positive_rate = float(np.mean(predictions))
    mean_predicted_confidence = float(
        np.mean(predicted_confidences)
    )
    median_latency_ms = float(np.median(latencies))
    p95_latency_ms = float(
        np.percentile(latencies, 95)
    )

    alerts: list[str] = []

    if (
        low_confidence_fraction
        > LOW_CONFIDENCE_ALERT_FRACTION
    ):
        alerts.append(
            "The fraction of low-confidence predictions "
            "exceeds the configured threshold."
        )

    if p95_latency_ms > LATENCY_ALERT_THRESHOLD_MS:
        alerts.append(
            "The p95 inference latency exceeds "
            "the configured threshold."
        )

    return {
        "status": "alert" if alerts else "healthy",
        "sample_size": len(records),
        "positive_rate": positive_rate,
        "mean_predicted_confidence": (
            mean_predicted_confidence
        ),
        "low_confidence_fraction": (
            low_confidence_fraction
        ),
        "median_latency_ms": median_latency_ms,
        "p95_latency_ms": p95_latency_ms,
        "alerts": alerts,
    }