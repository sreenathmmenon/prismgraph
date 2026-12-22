"""Synthetic Catalog Index Scale Benchmark: 757 (real) vs 10,000 (Lenskart catalog) vs 100,000 (10x future scale)."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config
from prismgraph.graph.store import PrismGraphStore
from prismgraph.schemas import SHAPE_KEYS


def _extract_matrix(store: PrismGraphStore) -> tuple[np.ndarray, np.ndarray]:
    vecs = []
    prices = []
    for pid, p in store.products.items():
        t = store.tags[pid]
        row = [
            t.front_transparency,
            t.temple_transparency,
            t.pastel,
            *[t.shape_mix.get(k, 0.0) for k in SHAPE_KEYS],
        ]
        vecs.append(row)
        prices.append(p.lenskart_price)
    return np.asarray(vecs, dtype=np.float32), np.asarray(prices, dtype=np.float32)


def run_scale_benchmark(csv_path: Path) -> dict:
    store = PrismGraphStore(csv_path)
    base_mat, base_prices = _extract_matrix(store)
    rng = np.random.default_rng(42)

    q_vec = np.asarray([0.8, 0.7, 0.65, 0.1, 0.05, 0.45, 0.35, 0.05, 0.0, 0.0], dtype=np.float32)
    q_norm = q_vec / max(1e-6, float(np.linalg.norm(q_vec)))

    rows = []
    for target_n, label in [
        (len(base_mat), "Real catalog (757 SKUs)"),
        (10_000, "Lenskart scale (10k synthetic vectors)"),
        (100_000, "10x future scale (100k synthetic vectors)"),
    ]:
        if target_n <= len(base_mat):
            mat = base_mat
            prices = base_prices
        else:
            reps = (target_n // len(base_mat)) + 1
            mat = np.tile(base_mat, (reps, 1))[:target_n]
            noise = rng.normal(0.0, 0.02, size=mat.shape).astype(np.float32)
            mat = np.clip(mat + noise, 0.0, 1.0)
            prices = np.tile(base_prices, reps)[:target_n]

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat_norm = mat / np.maximum(norms, 1e-6)

        lat_ms = []
        for _ in range(30):
            t0 = time.perf_counter()
            mask = (prices <= 2500.0) & (mat[:, 0] >= 0.42)
            idxs = np.nonzero(mask)[0]
            if len(idxs) > 0:
                scores = mat_norm[idxs] @ q_norm
                top_k = idxs[np.argpartition(-scores, min(10, len(scores) - 1))[:10]]
                _ = len(top_k)
            lat_ms.append((time.perf_counter() - t0) * 1000)

        rows.append(
            {
                "entries": target_n,
                "label": label,
                "p50_ms": round(float(np.percentile(lat_ms, 50)), 3),
                "p95_ms": round(float(np.percentile(lat_ms, 95)), 3),
                "memory_mb": round((mat.nbytes + prices.nbytes) / (1024 * 1024), 2),
            }
        )

    rep = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "10k and 100k rows replicate real product tag vectors with small Gaussian noise for index latency testing only.",
        "catalogue": rows,
    }
    (config.REPORTS_DIR / "scale_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DEFAULT_DATA_CSV)
    args = parser.parse_args()
    print(json.dumps(run_scale_benchmark(args.data), indent=2))


if __name__ == "__main__":
    main()
