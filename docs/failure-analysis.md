# Failure analysis: `/predict` throughput ceiling and tail latency

## Context

Each `/predict` request runs PyTorch inference and then persists a
prediction record and a feature record to SQLite in a single
transaction. The endpoint is defined with `def` rather than `async def`,
so FastAPI serves it from a threadpool rather than on the event loop.

The goal of this investigation was to find where the service first
degrades under concurrent load, identify what causes the degradation,
and determine whether it can be mitigated without replacing the storage
layer.

## Benchmark setup

- Hardware: Apple MacBook Pro (_fill in chip and memory_)
- Python 3.13, macOS
- Server: Uvicorn, no `--reload`
- Database: SQLite via SQLAlchemy, busy timeout 5s
- Workload: repeated valid 30-feature prediction requests
- Tool: Locust 2.32.4, running on the same machine
- Duration: 2 minutes per condition, 100 concurrent users, spawn rate 10/s
- **The database was deleted and recreated before every run.** See
  "Methodology corrections" below.

## Finding the saturation point

The first attempt did not saturate the service. The load profile used
`wait_time = between(0.05, 0.2)`, which caps each virtual user at
roughly 8 requests/sec, so throughput was a function of the number of
simulated users rather than of server capacity:

| Users | req/s | p50 | p95 | p99 |
|---:|---:|---:|---:|---:|
| 50 | 390 | 2ms | 8ms | 24ms |
| 100 | 765 | 3ms | 22ms | 67ms |

Doubling the users doubled the throughput exactly, which is the
signature of a client-paced test rather than a saturated server.
Removing the think time (`wait_time = constant(0)`) produced real
saturation: throughput held flat at ~1300-1400 req/s while latency rose
with concurrency, confirming the ceiling was reached at or below 50
concurrent users.

## Symptom

Under saturation, two things stood out:

1. **Inference is not the cost.** Server-reported inference latency was
   0.24ms p50 against an end-to-end p50 of 65ms — roughly 99% of each
   request was spent outside the model.
2. **A severe tail.** p99.9 reached 1500ms against a 65ms median, with a
   maximum of 3817ms. In an earlier run the maximum was 5128ms against a
   5000ms SQLite busy timeout, and that run produced one HTTP 500 out of
   170,000 requests — consistent with a writer blocking for the full
   timeout and then failing.

## Investigation

Four configurations were compared at 100 concurrent users with a clean
database, isolating process count and SQLite journal mode:

| Configuration | req/s | p50 | p95 | p99 | p99.9 | Max | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 worker, journal=delete (baseline) | 1293 | 65ms | 97ms | 310ms | 1500ms | 3817ms | 0 |
| 1 worker, journal=WAL | 1393 | 61ms | 100ms | 260ms | 1100ms | 3595ms | 0 |
| 4 workers, journal=delete | 1179 | 37ms | 230ms | 1100ms | 2400ms | 5134ms | 0 |
| 4 workers, journal=WAL | 1864 | 22ms | 140ms | 700ms | 1900ms | 4776ms | 0 |

Each comparison isolates one thing:

- **WAL at 1 worker** improved the tail (p99 310ms → 260ms, p99.9 1500ms
  → 1100ms) but left the median essentially unchanged. If write-lock
  contention were the dominant cost, the median would have moved.
- **4 workers at journal=delete** nearly halved the median (65ms →
  37ms) while making the tail dramatically worse (p99 310ms → 1100ms)
  and reducing total throughput. Escaping the GIL sped up the typical
  request and simultaneously exposed a contention point that a single
  process had been hiding.
- **4 workers with WAL** recovered most of that penalty (throughput 1179
  → 1864 req/s, p99 1100ms → 700ms), but the tail remained worse than
  either single-worker configuration.

## Root cause

The bottleneck is two-layered, and the layers trade against each other.

**Median latency and single-process throughput are CPU-bound in Python.**
With inference at 0.24ms, the remaining ~64ms of median latency at one
worker is request handling: Pydantic validation, SQLAlchemy ORM object
construction, JSON serialization of the 30-feature payload, and access
logging — all serialized by the GIL within one process. Adding processes
halves the median, which is what confirms this.

**Tail latency is bound by SQLite's single-writer lock.** SQLite permits
exactly one writer at a time regardless of journal mode. Adding worker
processes multiplies the number of contending writers, which is why the
4-worker tail is worse than the 1-worker tail despite every individual
request being handled faster. WAL reduces the cost of that contention —
readers no longer block behind a writer — but does not remove the
serialization, which is why a multi-second maximum persists in every
configuration tested.

Removing the CPU constraint exposes the storage constraint. That is why
4 workers at journal=delete produced *lower* total throughput than a
single worker.

## Outcome

No configuration wins on both axes, so this is a tradeoff rather than a
fix:

| Priority | Configuration | What you get | What you give up |
|---|---|---|---|
| Throughput and median | 4 workers + WAL | 1864 req/s, 22ms p50 | p99 of 700ms |
| Tail latency | 1 worker + WAL | p99 of 260ms | 1393 req/s, 61ms p50 |

Relative to the baseline, 4 workers with WAL delivers 44% more
throughput and a 66% lower median. Relative to the same baseline, one
worker with WAL delivers a 16% better p99 and a 27% better p99.9.

WAL is enabled via `SQLITE_WAL=1` and is off by default so the original
behaviour remains reproducible.

The appropriate choice depends on whether the service is held to a
capacity target or a p99 target. Neither is chosen here, because this
project has no production SLO to satisfy.

## Tradeoffs accepted

- **WAL with `synchronous=NORMAL`** reduces fsyncs per commit. A crash
  can lose recently committed transactions, though the database cannot
  be corrupted. WAL also introduces `-wal` and `-shm` sidecar files,
  which complicates copying or backing up the database by file.
- **Multiple workers** increase memory use — each process loads its own
  copy of the model — and increase per-request inference latency through
  CPU contention (p50 0.24ms → 0.61ms, p95 0.76ms → 2.32ms).

## Secondary findings

- **Reported latency understates real latency by roughly 20x.** The API
  measures `latency_ms` around `model_service.predict()` only, so it
  excludes persistence and serialization. `/monitoring/report` therefore
  reports a p95 of well under 1ms while actual request p95 is 97ms, and
  the gap widens as contention grows — the monitoring is least accurate
  exactly when the system is most degraded. This is a defect in the
  monitoring, not in the serving path.
- **Storage grows without bound.** During testing the database reached
  640,679 rows and 313MB, roughly 500 bytes per prediction, dominated by
  the JSON-encoded feature vector. No retention or pruning exists.

## Methodology corrections made during the investigation

Recorded because they affected results:

- The initial load profile was client-paced and never saturated the
  server. Fixed by removing think time.
- Runs were initially performed against an accumulating database. All
  reported results use a database deleted and recreated immediately
  before the run.
- One run piped server output through `tee`, adding synchronous disk
  writes to the request path. That run is excluded.

## Remaining limitations

- Load generator and server shared one machine; results reflect that
  contention.
- Loopback networking only — no real network latency, packet loss, or
  TLS.
- Single machine, single database file, no horizontal scaling.
- One workload shape: a single repeated valid payload. No mixed
  read/write traffic against the monitoring endpoints, no invalid
  requests, no varied feature distributions.
- The HTTP 500 observed once in ~170,000 requests was not reproduced in
  a subsequent 153,000-request run. It is recorded as rare and
  load-dependent; its stack trace was not captured.
- Results are a comparison between configurations on one machine, not a
  capacity estimate for any deployment.

## What would come next

PostgreSQL is the correct next step rather than further SQLite tuning:
it supports concurrent writers, which is the constraint that no journal
mode or process count resolved here. Moving persistence off the request
path — writing to a queue and draining it asynchronously — would address
the same problem differently, at the cost of durability guarantees on
the prediction log.
