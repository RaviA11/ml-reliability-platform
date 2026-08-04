#!/usr/bin/env bash
# Runs the Phase 1 concurrency sweep against an already-running server.
#
#   uvicorn app.main:app --host 127.0.0.1 --port 8000
#   ./benchmarks/run_baseline.sh [label]
#
# The optional label distinguishes configurations, e.g.:
#   ./benchmarks/run_baseline.sh baseline
#   SQLITE_WAL=1 ./benchmarks/run_baseline.sh wal      # restart server first

set -euo pipefail

LABEL="${1:-baseline}"
HOST="${HOST:-http://127.0.0.1:8000}"
RESULTS_DIR="$(dirname "$0")/results"

mkdir -p "$RESULTS_DIR"

if ! curl -sf "$HOST/health" > /dev/null; then
  echo "Server not responding at $HOST — start it first." >&2
  exit 1
fi

run() {
  local users=$1 spawn=$2 duration=$3
  echo "=== ${LABEL}: ${users} users, ${duration} ==="
  locust -f "$(dirname "$0")/locustfile.py" \
    --host "$HOST" \
    --headless \
    --users "$users" \
    --spawn-rate "$spawn" \
    --run-time "$duration" \
    --csv "${RESULTS_DIR}/${LABEL}_users_${users}"
  # Let the database settle between runs.
  sleep 5
}

run 1 1 60s
run 10 2 2m
run 50 5 2m
run 100 10 2m

echo
echo "CSVs written to ${RESULTS_DIR}/${LABEL}_users_*.csv"
echo "Compare the _stats.csv files across labels."
