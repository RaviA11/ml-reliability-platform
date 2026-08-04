# Load testing

Measures where `/predict` degrades and why. Results feed
[`docs/failure-analysis.md`](../docs/failure-analysis.md).

## Setup

```bash
pip install -r requirements-dev.txt
```

Serve the API **without** `--reload` — reload mode is a development
feature and adds overhead that would not exist in a real deployment:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## What is actually being measured

Two things worth knowing before interpreting any number:

1. **`/predict` is a synchronous endpoint.** FastAPI runs `def`
   (non-`async`) handlers in a threadpool, so concurrency is bounded by
   the threadpool size and by contention between those threads, not by
   an async event loop.

2. **The API's own `latency_ms` covers inference only.** It is measured
   around `model_service.predict()` and stops before the database
   write. Locust measures the full request. The locustfile prints both
   at the end of a run — the gap is time spent outside inference.

## Experiment matrix

Vary one thing at a time. Same machine, same payload, same duration.

### Phase 1 — baseline (default config, 1 worker)

| Run | Users | Spawn rate | Duration |
|---|---|---|---|
| Light | 1 | 1/s | 60s |
| Moderate | 10 | 2/s | 2m |
| Heavy | 50 | 5/s | 2m |
| Stress | 100 | 10/s | 2m |

### Phase 2 — isolate the cause

| Condition | What it separates |
|---|---|
| `--workers 4` | Single-process limits vs. database contention |
| `SQLITE_WAL=1` | Journal-mode contention vs. everything else |
| Logging disabled (throwaway branch) | Inference cost vs. persistence cost |

Run each against the same concurrency level that first showed
degradation in Phase 1. If four workers fixes it, the bottleneck was
process-level. If WAL fixes it, it was write contention. If neither
does, it is somewhere else — and the answer goes in the failure
analysis as measured, not as assumed.

## Running headless

```bash
./benchmarks/run_baseline.sh
```

Or a single run:

```bash
locust -f benchmarks/locustfile.py \
  --host http://127.0.0.1:8000 \
  --headless --users 10 --spawn-rate 2 --run-time 2m \
  --csv benchmarks/results/baseline_users_10
```

## Caveats to record

- **Locust and the server share one machine.** At high concurrency the
  load generator competes with the API for CPU. Watch Locust's own CPU
  usage during the run; if it saturates, the measurement is of the
  harness, not the service. Note it in the writeup.
- Single machine, loopback networking, no real network latency.
- Results are a relative comparison between configurations, not a
  capacity estimate for any deployment.
