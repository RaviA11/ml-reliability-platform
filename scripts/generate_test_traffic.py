import httpx
from sklearn.datasets import load_breast_cancer


API_URL = "http://127.0.0.1:8000/predict"
NUMBER_OF_REQUESTS = 50


def main() -> None:
    dataset = load_breast_cancer()
    samples = dataset.data[:NUMBER_OF_REQUESTS]

    successful_requests = 0

    with httpx.Client(timeout=10.0) as client:
        for sample in samples:
            response = client.post(
                API_URL,
                json={"features": sample.tolist()},
            )

            response.raise_for_status()
            successful_requests += 1

    print(
        f"Successfully sent "
        f"{successful_requests} predictions."
    )


if __name__ == "__main__":
    main()