from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import TEST_INPUT_FEATURES

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "model_loaded": True,
    }


def test_model_info() -> None:
    response = client.get("/model-info")

    assert response.status_code == 200

    body = response.json()
    assert body["input_features"] == TEST_INPUT_FEATURES
    assert len(body["feature_names"]) == TEST_INPUT_FEATURES


def test_predict_returns_valid_response() -> None:
    response = client.post(
        "/predict",
        json={"features": [0.0] * TEST_INPUT_FEATURES},
    )

    assert response.status_code == 200

    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["model_version"]
    assert body["latency_ms"] >= 0.0


def test_predict_rejects_wrong_feature_count() -> None:
    response = client.post(
        "/predict",
        json={"features": [0.0] * (TEST_INPUT_FEATURES + 1)},
    )

    assert response.status_code == 422


def test_recent_predictions_includes_new_prediction() -> None:
    predict_response = client.post(
        "/predict",
        json={"features": [0.1] * TEST_INPUT_FEATURES},
    )
    request_id = predict_response.json()["request_id"]

    recent_response = client.get("/predictions/recent")

    assert recent_response.status_code == 200

    request_ids = [
        record["request_id"]
        for record in recent_response.json()
    ]
    assert request_id in request_ids


def test_monitoring_report_reflects_served_traffic() -> None:
    client.post(
        "/predict",
        json={"features": [0.2] * TEST_INPUT_FEATURES},
    )

    response = client.get("/monitoring/report")

    assert response.status_code == 200

    body = response.json()
    assert body["status"] in ("healthy", "alert", "no_data")
    assert body["sample_size"] >= 1


def test_drift_report_runs_without_error() -> None:
    response = client.get("/monitoring/drift")

    assert response.status_code == 200
    assert response.json()["status"] in (
        "healthy",
        "alert",
        "no_data",
        "error",
    )


def test_label_roundtrip_feeds_performance_report() -> None:
    predict_response = client.post(
        "/predict",
        json={"features": [0.3] * TEST_INPUT_FEATURES},
    )
    request_id = predict_response.json()["request_id"]

    label_response = client.post(
        "/labels",
        json={
            "request_id": request_id,
            "actual_label": 1,
        },
    )

    assert label_response.status_code == 200
    assert label_response.json()["status"] == "stored"

    performance_response = client.get(
        "/monitoring/performance"
    )

    assert performance_response.status_code == 200
    assert performance_response.json()["sample_size"] >= 1


def test_label_rejects_unknown_request_id() -> None:
    response = client.post(
        "/labels",
        json={
            "request_id": "does-not-exist",
            "actual_label": 0,
        },
    )

    assert response.status_code == 404


def test_promotion_evaluate_promotes_improved_candidate() -> None:
    response = client.post(
        "/promotion/evaluate",
        json={
            "production_metrics": {
                "accuracy": 0.95,
                "f1_score": 0.95,
                "roc_auc": 0.98,
            },
            "candidate_metrics": {
                "accuracy": 0.96,
                "f1_score": 0.955,
                "roc_auc": 0.985,
            },
        },
    )

    assert response.status_code == 200

    body = response.json()
    assert body["promote"] is True
    assert all(body["gates"].values())


def test_promotion_evaluate_rejects_regression() -> None:
    response = client.post(
        "/promotion/evaluate",
        json={
            "production_metrics": {
                "accuracy": 0.95,
                "f1_score": 0.95,
                "roc_auc": 0.98,
            },
            "candidate_metrics": {
                "accuracy": 0.90,
                "f1_score": 0.95,
                "roc_auc": 0.98,
            },
        },
    )

    assert response.status_code == 200
    assert response.json()["promote"] is False
