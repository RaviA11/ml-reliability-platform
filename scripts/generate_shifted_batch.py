"""
Sends a batch of artificially shifted feature vectors to /predict
to demonstrate the drift detector firing under distribution shift.

Run generate_test_traffic.py first (or alongside this) to establish
a "healthy" baseline, then run this script and check
GET /monitoring/drift — it should report drifted features.
"""
import httpx
from sklearn.datasets import load_breast_cancer

API_URL = "http://127.0.0.1:8000/predict"
NUMBER_OF_REQUESTS = 50
SHIFT_MAGNITUDE_IN_STD_DEVS = 3.0


def main() -> None:
    dataset = load_breast_cancer()
    samples = dataset.data[:NUMBER_OF_REQUESTS].copy()

    feature_std = samples.std(axis=0)
    shifted_samples = samples + (
        SHIFT_MAGNITUDE_IN_STD_DEVS * feature_std
    )

    successful_requests = 0

    with httpx.Client(timeout=10.0) as client:
        for sample in shifted_samples:
            response = client.post(
                API_URL,
                json={"features": sample.tolist()},
            )
            response.raise_for_status()
            successful_requests += 1

    print(
        f"Sent {successful_requests} artificially shifted "
        "predictions."
    )
    print(
        "GET /monitoring/drift should now report drifted "
        "features."
    )


if __name__ == "__main__":
    main()
