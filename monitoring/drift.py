import numpy as np

from app.database import get_recent_feature_records
from training.config import (
    DRIFTED_FEATURE_FRACTION_THRESHOLD,
    MEAN_SHIFT_THRESHOLD,
)


def build_drift_report(
    reference_mean: np.ndarray,
    reference_scale: np.ndarray,
    feature_names: list[str],
    limit: int = 100,
) -> dict:
    feature_records = get_recent_feature_records(
        limit=limit
    )

    if not feature_records:
        return {
            "status": "no_data",
            "sample_size": 0,
            "drifted_feature_count": 0,
            "drifted_feature_fraction": 0.0,
            "top_drifted_features": [],
            "alerts": [
                "No stored input features are available."
            ],
        }

    production_features = np.asarray(
        feature_records,
        dtype=np.float64,
    )

    if production_features.shape[1] != len(
        reference_mean
    ):
        return {
            "status": "error",
            "sample_size": len(feature_records),
            "drifted_feature_count": 0,
            "drifted_feature_fraction": 0.0,
            "top_drifted_features": [],
            "alerts": [
                "Production feature dimensions do not "
                "match the reference model."
            ],
        }

    production_mean = production_features.mean(axis=0)

    safe_scale = np.maximum(
        reference_scale,
        1e-8,
    )

    standardized_mean_shift = np.abs(
        production_mean - reference_mean
    ) / safe_scale

    drifted_mask = (
        standardized_mean_shift
        >= MEAN_SHIFT_THRESHOLD
    )

    drifted_feature_count = int(
        drifted_mask.sum()
    )

    drifted_feature_fraction = float(
        drifted_feature_count
        / len(feature_names)
    )

    ordered_indices = np.argsort(
        standardized_mean_shift
    )[::-1]

    top_drifted_features = [
        {
            "feature": feature_names[index],
            "standardized_mean_shift": float(
                standardized_mean_shift[index]
            ),
            "is_drifted": bool(
                drifted_mask[index]
            ),
        }
        for index in ordered_indices[:5]
    ]

    alerts: list[str] = []

    if (
        drifted_feature_fraction
        >= DRIFTED_FEATURE_FRACTION_THRESHOLD
    ):
        alerts.append(
            "A substantial fraction of input features "
            "has shifted from the training reference."
        )

    return {
        "status": "alert" if alerts else "healthy",
        "sample_size": len(feature_records),
        "drifted_feature_count": (
            drifted_feature_count
        ),
        "drifted_feature_fraction": (
            drifted_feature_fraction
        ),
        "top_drifted_features": (
            top_drifted_features
        ),
        "alerts": alerts,
    }