#!/usr/bin/env bash
# One-command runner for fresh clone evaluation or live serving on ANY unseen CSV.
set -euo pipefail

MODE="${1:---serve}"
CSV_PATH="${2:-${PRISM_DATA_CSV:-$HOME/.config/prismgraph/data/catalog.csv}}"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
fi

export PRISM_DATA_CSV="$CSV_PATH"

case "$MODE" in
  --eval)
    PRISM_OFFLINE_TESTS=1 .venv/bin/pytest -q
    PRISM_OFFLINE_TESTS=1 .venv/bin/python -m evals.run_eval --data "$CSV_PATH"
    PRISM_OFFLINE_TESTS=1 .venv/bin/python -m evals.eval_tags --data "$CSV_PATH"
    PRISM_OFFLINE_TESTS=1 .venv/bin/python -m evals.load_test --concurrency 50 --data "$CSV_PATH"
    PRISM_OFFLINE_TESTS=1 .venv/bin/python -m evals.scale_test --data "$CSV_PATH"
    ;;
  --serve)
    exec .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port "${PRISM_PORT:-8005}"
    ;;
  *)
    echo "Usage: ./run.sh [--serve | --eval] [/path/to/dataset.csv]"
    exit 1
    ;;
esac
