import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42


def calculate_metrics(y_true, y_pred, y_probability):
    """Calculate binary classification metrics."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_probability),
    }


def main():
    # Temporary dataset used to build and test the ML platform.
    dataset = load_breast_cancer()

    X = dataset.data
    y = dataset.target

    # First reserve 20% for the final test set.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Split the remaining data into training and validation sets.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    model_parameters = {
        "max_iter": 2000,
        "random_state": RANDOM_STATE,
    }

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(**model_parameters)),
        ]
    )

    mlflow.set_experiment("ml-reliability-platform")

    with mlflow.start_run(run_name="logistic-regression-baseline"):
        model.fit(X_train, y_train)

        validation_predictions = model.predict(X_val)
        validation_probabilities = model.predict_proba(X_val)[:, 1]

        test_predictions = model.predict(X_test)
        test_probabilities = model.predict_proba(X_test)[:, 1]

        validation_metrics = calculate_metrics(
            y_val,
            validation_predictions,
            validation_probabilities,
        )

        test_metrics = calculate_metrics(
            y_test,
            test_predictions,
            test_probabilities,
        )

        mlflow.log_params(model_parameters)
        mlflow.log_param("model_type", "logistic_regression")
        mlflow.log_param("training_samples", len(X_train))
        mlflow.log_param("validation_samples", len(X_val))
        mlflow.log_param("test_samples", len(X_test))

        for metric_name, value in validation_metrics.items():
            mlflow.log_metric(f"validation_{metric_name}", value)

        for metric_name, value in test_metrics.items():
            mlflow.log_metric(f"test_{metric_name}", value)

        signature = infer_signature(
            X_train,
            model.predict(X_train),
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="breast_cancer_classifier",
            signature=signature,
            input_example=X_train[:5],
        )

        print("\nValidation metrics")
        for name, value in validation_metrics.items():
            print(f"{name}: {value:.4f}")

        print("\nTest metrics")
        for name, value in test_metrics.items():
            print(f"{name}: {value:.4f}")

        print(f"\nModel saved at: {model_info.model_uri}")


if __name__ == "__main__":
    main()