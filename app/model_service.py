import os
from pathlib import Path

import numpy as np
import torch

from training.model import BinaryClassifier


class ModelService:
    def __init__(self, bundle_path: str | None = None):
        self.bundle_path = Path(
            bundle_path
            or os.environ.get(
                "MODEL_BUNDLE_PATH",
                "artifacts/model_bundle.pt",
            )
        )

        if not self.bundle_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {self.bundle_path}"
            )

        bundle = torch.load(
            self.bundle_path,
            map_location="cpu",
            weights_only=False,
        )

        self.input_features = int(bundle["input_features"])
        self.scaler_mean = np.asarray(
            bundle["scaler_mean"],
            dtype=np.float32,
        )
        self.scaler_scale = np.asarray(
            bundle["scaler_scale"],
            dtype=np.float32,
        )
        self.feature_names = bundle["feature_names"]
        self.threshold = float(
            bundle["classification_threshold"]
        )
        self.model_version = "pytorch-mlp-v1"

        self.model = BinaryClassifier(
            input_features=self.input_features
        )

        self.model.load_state_dict(
            bundle["model_state_dict"]
        )

        self.model.eval()

    def predict(self, features: list[float]) -> dict:
        if len(features) != self.input_features:
            raise ValueError(
                f"Expected {self.input_features} features, "
                f"but received {len(features)}."
            )

        feature_array = np.asarray(
            features,
            dtype=np.float32,
        )

        scaled_features = (
            feature_array - self.scaler_mean
        ) / self.scaler_scale

        feature_tensor = torch.tensor(
            scaled_features,
            dtype=torch.float32,
        ).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(feature_tensor).squeeze()
            probability = torch.sigmoid(logits).item()

        prediction = int(
            probability >= self.threshold
        )

        return {
            "prediction": prediction,
            "confidence": probability,
            "threshold": self.threshold,
        }
    
        