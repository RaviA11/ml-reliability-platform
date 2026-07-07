from pathlib import Path
import random

import mlflow
import mlflow.pytorch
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
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


RANDOM_STATE = 42
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 30

from training.model import BinaryClassifier

'''
class BinaryClassifier(nn.Module):
    def __init__(self, input_features: int):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)'''


def calculate_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions),
        "recall": recall_score(labels, predictions),
        "f1": f1_score(labels, predictions),
        "roc_auc": roc_auc_score(labels, probabilities),
    }


def evaluate_model(
    model: nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    model.eval()

    feature_tensor = torch.tensor(features, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(feature_tensor).squeeze(1)
        probabilities = torch.sigmoid(logits).cpu().numpy()

    return calculate_metrics(labels, probabilities)


def main() -> None:
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    dataset = load_breast_cancer()

    features = dataset.data.astype(np.float32)
    labels = dataset.target.astype(np.float32)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = BinaryClassifier(
        input_features=X_train.shape[1]
    ).to(device)

    loss_function = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("ml-reliability-platform")

    with mlflow.start_run(run_name="pytorch-mlp-baseline"):
        mlflow.log_params(
            {
                "model_type": "pytorch_mlp",
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "epochs": EPOCHS,
                "device": str(device),
                "training_samples": len(X_train),
                "validation_samples": len(X_val),
                "test_samples": len(X_test),
            }
        )

        for epoch in range(EPOCHS):
            model.train()
            total_loss = 0.0

            for batch_features, batch_labels in train_loader:
                batch_features = batch_features.to(device)
                batch_labels = batch_labels.to(device)

                optimizer.zero_grad()

                logits = model(batch_features)
                loss = loss_function(logits, batch_labels)

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * batch_features.size(0)

            average_loss = total_loss / len(train_loader.dataset)

            validation_metrics = evaluate_model(
                model=model,
                features=X_val,
                labels=y_val,
                device=device,
            )

            mlflow.log_metric(
                "train_loss",
                average_loss,
                step=epoch,
            )

            mlflow.log_metric(
                "validation_f1_by_epoch",
                validation_metrics["f1"],
                step=epoch,
            )

            print(
                f"Epoch {epoch + 1:02d}/{EPOCHS} "
                f"loss={average_loss:.4f} "
                f"val_f1={validation_metrics['f1']:.4f}"
            )

        validation_metrics = evaluate_model(
            model=model,
            features=X_val,
            labels=y_val,
            device=device,
        )

        test_metrics = evaluate_model(
            model=model,
            features=X_test,
            labels=y_test,
            device=device,
        )

        for metric_name, value in validation_metrics.items():
            mlflow.log_metric(
                f"validation_{metric_name}",
                value,
            )

        for metric_name, value in test_metrics.items():
            mlflow.log_metric(
                f"test_{metric_name}",
                value,
            )

        model = model.to("cpu")

        artifact_directory = Path("artifacts")
        artifact_directory.mkdir(exist_ok=True)

        bundle_path = artifact_directory / "model_bundle.pt"

        model_bundle = {
            "model_state_dict": model.state_dict(),
            "input_features": X_train.shape[1],
            "scaler_mean": scaler.mean_.astype(np.float32),
            "scaler_scale": scaler.scale_.astype(np.float32),
            "feature_names": dataset.feature_names.tolist(),
            "classification_threshold": 0.5,
        }

        torch.save(model_bundle, bundle_path)

        mlflow.log_artifact(
            str(bundle_path),
            artifact_path="inference_bundle",
        )

        print(f"\nInference bundle saved to: {bundle_path}")

        mlflow.pytorch.log_model(
            pytorch_model=model,
            name="pytorch_binary_classifier",
            input_example=X_train[:5],
        )

        print("\nValidation metrics")
        for metric_name, value in validation_metrics.items():
            print(f"{metric_name}: {value:.4f}")

        print("\nTest metrics")
        for metric_name, value in test_metrics.items():
            print(f"{metric_name}: {value:.4f}")


if __name__ == "__main__":
    main()