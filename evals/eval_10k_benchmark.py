"""10,000-SKU & 993-Query Public Benchmark Runner (clean module alias)."""

from __future__ import annotations

import json
from evals.eval_track5_10k import run_track5_10k_benchmark

if __name__ == "__main__":
    print(json.dumps(run_track5_10k_benchmark(), indent=2))
