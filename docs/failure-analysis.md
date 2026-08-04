# Failure analysis: `/predict` under concurrent load

> **Template — fill in after running the benchmarks.**
> Do not complete the "Root cause" section before Phase 2. The point of
> the isolation runs is to find out what the cause is, not to confirm a
> guess. If the measurements contradict the expected answer, keep the
> measurements.

## Context

Each `/predict` request runs PyTorch inference and then persists a
prediction record and a feature record to SQLite in a single
transaction. The endpoint is synchronous, so FastAPI serves it from a
threadpool.

## Benchmark setup

- Hardware: _(model, CPU, memory)_
- OS / Python: _(versions)_
- Server: Uvicorn, _(N)_ worker(s), no `--reload`
- Database: SQLite, journal mode _(delete | wal)_, busy timeout _(N)_ s
- Workload: repeated valid 30-feature requests
- Tool: Locust _(version)_, running on the same machine
- Duration: 2 minutes per concurrency level

## Baseline results

| Users | Requests/sec | p50 | p95 | p99 | Max | Failures |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | | | | | | |
| 10 | | | | | | |
| 50 | | | | | | |
| 100 | | | | | | |

Server-reported inference latency (inference only, excludes the
database write) vs. Locust end-to-end latency:

| Users | Inference p95 | End-to-end p95 | Difference |
|---:|---:|---:|---:|
| 10 | | | |
| 50 | | | |
| 100 | | | |

## Symptom

_(The first clear degradation: latency knee, throughput plateau, or
error rate. State the concurrency level and the numbers.)_

## Investigation

Conditions compared at _(N)_ concurrent users:

| Condition | Requests/sec | p95 | Failures |
|---|---:|---:|---:|
| Default (1 worker, journal=delete) | | | |
| 4 Uvicorn workers | | | |
| `SQLITE_WAL=1` | | | |
| Persistence disabled (throwaway branch) | | | |

_(What each comparison rules in or out.)_

## Root cause

_(Write this only after the table above is filled in.)_

## Fix

_(The change made, and why this one rather than the alternatives.)_

## Result

| Users | Before p95 | After p95 | Before failures | After failures |
|---:|---:|---:|---:|---:|
| 10 | | | | |
| 50 | | | | |
| 100 | | | | |

## Tradeoffs

_(What the fix costs. If WAL with `synchronous=NORMAL` was used: a
crash can lose recently committed transactions, though the database
cannot be corrupted, and WAL adds `-wal` and `-shm` sidecar files that
complicate copying the database. State the actual tradeoff taken.)_

## Remaining limitations

- Load generator and server shared one machine; Locust CPU usage at
  peak concurrency was _(observed)_
- Loopback networking only — no real network latency or packet loss
- Single machine, no horizontal scaling
- SQLite remains unsuitable for write-heavy or multi-instance
  deployment regardless of tuning; PostgreSQL is the next step
- Results are a comparison between configurations, not a capacity
  estimate
