"""
Simulates the realistic delay between serving predictions and
receiving ground-truth labels: sends a batch of predictions, then
backfills their true labels via POST /labels so that
GET /monitoring/performance has data to report on.
"""
import httpx
from sklearn.datasets import load_breast_cancer

API_BASE_URL = "http://127.0.0.1:8000"
NUMBER_OF_SAMPLES = 50


def main() -> None:
    dataset = load_breast_cancer()
    samples = dataset.data[:NUMBER_OF_SAMPLES]
    true_labels = dataset.target[:NUMBER_OF_SAMPLES]

    request_ids: list[str] = []

    with httpx.Client(timeout=10.0, base_url=API_BASE_URL) as client:
        for sample in samples:
            response = client.post(
                "/predict",
                json={"features": sample.tolist()},
            )
            response.raise_for_status()
            request_ids.append(response.json()["request_id"])

        print(
            f"Served {len(request_ids)} predictions. "
            "Backfilling ground-truth labels..."
        )

        for request_id, label in zip(request_ids, true_labels):
            response = client.post(
                "/labels",
                json={
                    "request_id": request_id,
                    "actual_label": int(label),
                },
            )
            response.raise_for_status()

    print(f"Backfilled {len(request_ids)} ground-truth labels.")
    print(
        "GET /monitoring/performance now has enough data "
        "to report on."
    )


if __name__ == "__main__":
    main()
