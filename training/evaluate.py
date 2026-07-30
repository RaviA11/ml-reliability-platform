"""
Evaluates a saved model bundle against a held-out test split and
reports the metrics consumed by the model-promotion gate.

Run this after training a new candidate model to produce the
`candidate_metrics` (or `production_metrics`) payload expected by
POST /promotion/evaluate.

Usage:
    python -m training.evaluate
    python -m training.evaluate --bundle-path artifacts/model_bundle.pt --output metrics.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from training.config import RANDOM_STATE, TEST_SIZE
from training.model import BinaryClassifier


def _load_test_split() -> tuple[np.ndarray, np.ndarray]:
    """Reproduces the same held-out test split used in train_torch.py."""
    dataset = load_breast_cancer()

    features = dataset.data.astype(np.float32)
    labels = dataset.target.astype(np.float32)

    _, X_test, _, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    return X_test, y_test


def evaluate_bundle(bundle_path: Path) -> dict[str, float]:
    """Loads a model bundle and scores it on the held-out test split."""
    bundle = torch.load(
        bundle_path,
        map_location="cpu",
        weights_only=False,
    )

    model = BinaryClassifier(
        input_features=int(bundle["input_features"])
    )
    model.load_state_dict(bundle["model_state_dict"])
    model.eval()

    scaler_mean = np.asarray(bundle["scaler_mean"], dtype=np.float32)
    scaler_scale = np.asarray(bundle["scaler_scale"], dtype=np.float32)

    X_test, y_test = _load_test_split()
    X_test_scaled = (X_test - scaler_mean) / scaler_scale

    with torch.no_grad():
        logits = model(
            torch.tensor(X_test_scaled, dtype=torch.float32)
        ).squeeze(1)
        probabilities = torch.sigmoid(logits).numpy()

    predictions = (
        probabilities >= bundle["classification_threshold"]
    ).astype(int)

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-path",
        default="artifacts/model_bundle.pt",
        help="Path to a saved model bundle.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the metrics as JSON.",
    )
    args = parser.parse_args()

    metrics = evaluate_bundle(Path(args.bundle_path))

    print(json.dumps(metrics, indent=2))

    if args.output:
        Path(args.output).write_text(json.dumps(metrics, indent=2))
        print(f"\nMetrics written to {args.output}")


if __name__ == "__main__":
    main()
