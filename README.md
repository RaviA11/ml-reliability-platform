# ML Reliability Platform

An end-to-end platform for serving a PyTorch model behind a REST API
and monitoring it in production: prediction logging, input drift
detection, labeled-performance tracking, and a metrics-based model
promotion gate.

The focus of this project is the **reliability infrastructure**
around a model — not the model itself. The demo model is a small
PyTorch MLP trained on scikit-learn's breast cancer dataset, used as
a stand-in binary classifier so the platform has something real to
serve. Swapping in a different model means changing `training/train_torch.py`
and `training/config.py`; the serving, logging, and monitoring layers
don't need to change.

---

## Why this exists

Training a model is a small fraction of running one in production.
This project builds the parts that come after training:

- an API that serves predictions and logs every request
- monitoring that flags low-confidence predictions and slow responses
- drift detection that compares live input distributions against
  the training reference
- a way to attach ground-truth labels after the fact and track real
  accuracy over time
- a promotion gate that decides whether a new candidate model is
  actually safe to ship

---

## Architecture

```
                    Client
                       │
                       ▼
                 FastAPI Server
                       │
      ┌────────────────┼────────────────┐
      ▼                ▼                ▼
  /predict      /monitoring/*      /promotion/evaluate
      │                │
      ▼                ▼
PyTorch MLP      SQLite (via SQLAlchemy)
      │           - prediction_logs
      ▼           - prediction_feature_logs
Prediction         - ground_truth_labels
  logged  ─────────────┘
```

Training is a separate offline step (`training/train_torch.py`) that
logs experiments to MLflow and saves a portable inference bundle
(`artifacts/model_bundle.pt`) containing the model weights, the
feature scaler, and the classification threshold — everything
`ModelService` needs to serve predictions without depending on the
training code path.

---

## Tech stack

| Category | Technology |
|---|---|
| API | FastAPI, Uvicorn |
| Model | PyTorch |
| Experiment tracking | MLflow |
| Storage | SQLAlchemy (SQLite by default; swappable via `DATABASE_URL`) |
| Testing | Pytest, FastAPI's `TestClient` |
| Data | NumPy, scikit-learn |

---

## Running locally

```bash
git clone https://github.com/RaviA11/ml-reliability-platform.git
cd ml-reliability-platform

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt -r requirements-dev.txt

# Train the demo model — writes artifacts/model_bundle.pt
python -m training.train_torch

# Serve it
uvicorn app.main:app --reload
```

Then open `http://127.0.0.1:8000/docs` for the interactive Swagger UI.

## Running with Docker

```bash
docker build -t ml-reliability-platform .
docker run -p 8000:8000 ml-reliability-platform
```

The image trains the demo model during the build, so it's ready to
serve as soon as the container starts. To serve a different bundle
instead, mount it and point `MODEL_BUNDLE_PATH` at it:

```bash
docker run -p 8000:8000 \
  -v $(pwd)/artifacts:/app/artifacts \
  -e MODEL_BUNDLE_PATH=artifacts/my_model_bundle.pt \
  ml-reliability-platform
```

---

## API

### `POST /predict`

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]}'
```

```json
{
  "request_id": "b3f1c9a2-...",
  "prediction": 0,
  "confidence": 6.53e-12,
  "threshold": 0.5,
  "model_version": "pytorch-mlp-v1",
  "latency_ms": 1.8
}
```

Every call is logged (inputs, output, latency) for the monitoring
endpoints below. A wrong feature count returns `422`.

### `GET /model-info`
Returns the served model's version, input dimensionality, and feature names.

### `GET /predictions/recent`
Returns the most recently served predictions.

### `GET /monitoring/report`
Rolling summary of served predictions: positive rate, mean
confidence, the fraction of low-confidence predictions, and p50/p95
latency. Flags an alert if low-confidence predictions or latency
exceed configured thresholds (see `training/config.py`).

### `GET /monitoring/drift`
Compares the mean of recently served input features against the
training-time reference mean (standardized by the training-time
feature scale). Flags individual features as drifted past a
threshold, and the whole report as `alert` if too large a fraction
of features have drifted.

### `POST /labels`
Attaches a ground-truth label to a previously served prediction,
identified by `request_id`. Returns `404` if the request ID doesn't
exist.

### `GET /monitoring/performance`
Once enough labels have been attached, computes real accuracy,
precision, recall, F1, and ROC-AUC on served (not training) traffic,
and recommends retraining if quality drops below threshold.

### `POST /promotion/evaluate`
Given a production model's metrics and a candidate's metrics,
applies a promotion gate: the candidate must clear an absolute
quality bar, must not regress any tracked metric beyond a small
tolerance, and must meaningfully improve at least one metric.
Returns `promote: true/false` with the specific gates and reasons.

```bash
curl -X POST http://127.0.0.1:8000/promotion/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "production_metrics": {"accuracy": 0.95, "f1_score": 0.95, "roc_auc": 0.98},
    "candidate_metrics": {"accuracy": 0.96, "f1_score": 0.955, "roc_auc": 0.985}
  }'
```

---

## Demo scripts

These walk through the monitoring loop end-to-end against a running server:

```bash
python scripts/generate_test_traffic.py      # normal traffic -> GET /monitoring/report
python scripts/generate_shifted_batch.py     # shifted inputs -> GET /monitoring/drift
python scripts/add_delayed_labels.py         # backfills labels -> GET /monitoring/performance
```

## Evaluating a candidate model

```bash
python -m training.evaluate --bundle-path artifacts/model_bundle.pt --output metrics.json
```

Reproduces the same held-out test split used during training and
prints metrics in the shape `POST /promotion/evaluate` expects —
feed the output of two runs in as `production_metrics` /
`candidate_metrics` to decide whether a retrain should ship.

---

## Testing

```bash
pytest -v
```

17 tests cover the API end-to-end (via `TestClient`, against a
throwaway model bundle and database — see `tests/conftest.py`),
the training/inference model, and the promotion gate logic.

CI runs the same suite on every push via GitHub Actions
(`.github/workflows/ci.yml`).

---

## Project structure

```
ml-reliability-platform/
├── app/
│   ├── main.py            # FastAPI routes
│   ├── model_service.py   # loads and serves the inference bundle
│   ├── database.py        # SQLAlchemy models and queries
│   └── schemas.py         # request/response models
├── monitoring/
│   ├── report.py          # rolling prediction-quality report
│   ├── drift.py           # input drift detection
│   └── performance.py     # labeled accuracy/F1/ROC-AUC tracking
├── training/
│   ├── config.py          # centralized thresholds and hyperparameters
│   ├── model.py            # the PyTorch model definition
│   ├── train_torch.py     # training pipeline (MLflow-tracked)
│   ├── evaluate.py        # scores a saved bundle on the held-out test set
│   └── promote.py         # the promotion gate logic
├── scripts/                # traffic/drift/label demo scripts
├── tests/
└── .github/workflows/ci.yml
```

---

## Known limitations

- The demo model is intentionally simple (a small MLP on tabular
  data) — the point of this project is the surrounding
  infrastructure, not model architecture.
- SQLite is used for simplicity; `DATABASE_URL` can be pointed at
  Postgres or another SQLAlchemy-supported database without code
  changes.
- Drift detection uses a standardized mean-shift heuristic per
  feature rather than a full distributional test (e.g.
  Kolmogorov–Smirnov) — a reasonable next step if extending this
  further.

## Future improvements

- Prometheus metrics + Grafana dashboards for latency/throughput
- Automated retraining triggered by the performance monitor's
  `retraining_recommended` flag
- Authentication on write endpoints (`/labels`, `/promotion/evaluate`)

---

## License

MIT — see [LICENSE](LICENSE).

## Author

**Ravi Al-Sahalman** — M.S. Electrical & Computer Engineering
Machine Learning · Computer Vision · Reliability Engineering
GitHub: [RaviA11](https://github.com/RaviA11)
