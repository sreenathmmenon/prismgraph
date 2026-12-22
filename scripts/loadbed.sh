#!/usr/bin/env bash
# Load test bed: starts a THROWAWAY copy of the server on its own port with its own empty
# runtime folder, runs the HTTP load and concurrency test against it, then stops it.
# Your demo server on :8005, its traces and its staff queue are not touched.
#
#   ./scripts/loadbed.sh                              one server worker, levels 1,50,200
#   WORKERS=4 ./scripts/loadbed.sh                    four workers, to show it scales sideways
#   ./scripts/loadbed.sh --levels 1,50,200,500 --duration 20
#   LIVE=1 ./scripts/loadbed.sh                       allow live model calls (spends API credits)
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${LOADBED_PORT:-8006}"
WORKERS="${WORKERS:-1}"
RUNDIR="$(mktemp -d "${TMPDIR:-/tmp}/prism-loadbed.XXXXXX")"
export PRISM_DATA_CSV="${PRISM_DATA_CSV:-$HOME/.config/prismgraph/data/catalog.csv}"
export PRISM_RUNTIME_DIR="$RUNDIR" PRISM_PORT="$PORT"
if [ "${LIVE:-0}" != "1" ]; then export PRISM_OFFLINE_TESTS=1; fi

[ -f "$PRISM_DATA_CSV" ] || { echo "Dataset not found at $PRISM_DATA_CSV. Set PRISM_DATA_CSV."; exit 1; }
[ -x .venv/bin/uvicorn ] || { echo "No .venv here. Run ./run.sh once first."; exit 1; }

echo "Starting throwaway server on :$PORT with $WORKERS worker(s); runtime folder $RUNDIR"
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port "$PORT" --workers "$WORKERS" --log-level warning &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; echo "Server stopped."' EXIT

for _ in $(seq 1 90); do
  if curl -fsS -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
  kill -0 "$SERVER" 2>/dev/null || { echo "Server exited during start-up."; exit 1; }
  sleep 1
done
curl -fsS -m 2 "http://127.0.0.1:$PORT/health" >/dev/null || { echo "Server did not become healthy in 90s."; exit 1; }

.venv/bin/python -m evals.http_load_test --base "http://127.0.0.1:$PORT" --server-workers "$WORKERS" "$@"
