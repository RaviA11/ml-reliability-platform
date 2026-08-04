"""Load test for the /predict endpoint.

Run the API without --reload before benchmarking:

    uvicorn app.main:app --host 127.0.0.1 --port 8000

Then, in a second terminal:

    locust -f benchmarks/locustfile.py --host http://127.0.0.1:8000

See benchmarks/README.md for the full experiment matrix.
"""

from locust import HttpUser, between, events, task

# The 30-feature sample request documented in the project README.
VALID_FEATURES = [
    17.99,
    10.38,
    122.8,
    1001.0,
    0.1184,
    0.2776,
    0.3001,
    0.1471,
    0.2419,
    0.07871,
    1.095,
    0.9053,
    8.589,
    153.4,
    0.006399,
    0.04904,
    0.05373,
    0.01587,
    0.03003,
    0.006193,
    25.38,
    17.33,
    184.6,
    2019.0,
    0.1622,
    0.6656,
    0.7119,
    0.2654,
    0.4601,
    0.1189,
]

REQUIRED_RESPONSE_FIELDS = {
    "request_id",
    "prediction",
    "confidence",
    "threshold",
    "model_version",
    "latency_ms",
}

# Server-reported inference latency, collected so it can be compared
# against Locust's end-to-end timing. The gap between the two is the
# time spent outside model inference (serialization, persistence,
# threadpool queueing).
reported_inference_latencies_ms: list[float] = []


class PredictionUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task
    def predict(self) -> None:
        with self.client.post(
            "/predict",
            json={"features": VALID_FEATURES},
            name="/predict",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(
                    f"Unexpected status code: {response.status_code}"
                )
                return

            try:
                body = response.json()
            except ValueError:
                response.failure("Response body was not valid JSON")
                return

            missing = REQUIRED_RESPONSE_FIELDS - body.keys()
            if missing:
                response.failure(
                    f"Response missing fields: {sorted(missing)}"
                )
                return

            reported_inference_latencies_ms.append(
                float(body["latency_ms"])
            )


@events.test_stop.add_listener
def report_inference_vs_end_to_end(environment, **kwargs) -> None:
    """Print the inference-only latency the server reported.

    The API measures latency_ms around model inference only, so it
    excludes database persistence and response serialization. Comparing
    it against Locust's end-to-end p95 shows how much of the request
    is spent outside inference.
    """
    samples = sorted(reported_inference_latencies_ms)
    if not samples:
        return

    def percentile(fraction: float) -> float:
        index = min(
            int(len(samples) * fraction),
            len(samples) - 1,
        )
        return samples[index]

    stats = environment.stats.get("/predict", "POST")

    print("\n--- Server-reported inference latency (excludes DB write) ---")
    print(f"samples:            {len(samples)}")
    print(f"inference p50:      {percentile(0.50):.2f} ms")
    print(f"inference p95:      {percentile(0.95):.2f} ms")
    print(f"end-to-end p50:     {stats.get_response_time_percentile(0.50)} ms")
    print(f"end-to-end p95:     {stats.get_response_time_percentile(0.95)} ms")
    print("Difference is time spent outside model inference.\n")
