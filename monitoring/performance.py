import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.database import get_labeled_predictions
from training.config import (
    ACCURACY_THRESHOLD,
    F1_THRESHOLD,
    MINIMUM_LABELED_SAMPLES,
)


def build_performance_report(
    limit: int = 100,
) -> dict:
    records = get_labeled_predictions(
        limit=limit
    )

    sample_size = len(records)

    if sample_size == 0:
        return {
            "status": "no_data",
            "sample_size": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "roc_auc": None,
            "retraining_recommended": False,
            "alerts": [
                "No ground-truth labels are available."
            ],
        }

    predictions = np.asarray(
        [
            record["prediction"]
            for record in records
        ],
        dtype=np.int64,
    )

    actual_labels = np.asarray(
        [
            record["actual_label"]
            for record in records
        ],
        dtype=np.int64,
    )

    probabilities = np.asarray(
        [
            record["confidence"]
            for record in records
        ],
        dtype=np.float64,
    )

    accuracy = float(
        accuracy_score(
            actual_labels,
            predictions,
        )
    )

    precision = float(
        precision_score(
            actual_labels,
            predictions,
            zero_division=0,
        )
    )

    recall = float(
        recall_score(
            actual_labels,
            predictions,
            zero_division=0,
        )
    )

    f1 = float(
        f1_score(
            actual_labels,
            predictions,
            zero_division=0,
        )
    )

    unique_labels = np.unique(actual_labels)

    if len(unique_labels) == 2:
        roc_auc = float(
            roc_auc_score(
                actual_labels,
                probabilities,
            )
        )
    else:
        roc_auc = None

    alerts: list[str] = []
    retraining_recommended = False

    if sample_size < MINIMUM_LABELED_SAMPLES:
        alerts.append(
            "There are not yet enough labeled "
            "samples for a reliable retraining decision."
        )
        status = "insufficient_data"

    else:
        if accuracy < ACCURACY_THRESHOLD:
            alerts.append(
                "Accuracy is below the configured "
                "performance threshold."
            )

        if f1 < F1_THRESHOLD:
            alerts.append(
                "F1 score is below the configured "
                "performance threshold."
            )

        retraining_recommended = (
            accuracy < ACCURACY_THRESHOLD
            or f1 < F1_THRESHOLD
        )

        status = (
            "retraining_recommended"
            if retraining_recommended
            else "healthy"
        )

    return {
        "status": status,
        "sample_size": sample_size,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "retraining_recommended": (
            retraining_recommended
        ),
        "alerts": alerts,
    }