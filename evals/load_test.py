"""Measured Concurrency Load Test (1 / 50 / 200) + 100M-Search Economics & Contribution Margin."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config
from evals.datasets import HELDOUT_CASES, TUNE_CASES
from prismgraph.graph.store import PrismGraphStore
from prismgraph.schemas import SearchRequest
from prismgraph.skills.search_engine import run_agentic_search


async def _run_batch(store: PrismGraphStore, concurrency: int) -> dict:
    queries = [c["query"] for c in (TUNE_CASES[:20] + HELDOUT_CASES)]
    latencies: list[float] = []
    errors = 0
    total_cost = 0.0

    async def _one(i: int) -> None:
        nonlocal errors, total_cost
        q = queries[i % len(queries)]
        t0 = time.perf_counter()
        try:
            r = await run_agentic_search(store, SearchRequest(query=q, session_id=f"load-{concurrency}-{i}"))
            if r.get("status") not in ("results", "ask", "blocked"):
                errors += 1
            total_cost += float(r.get("cost_inr", 0.0))
        except Exception:
            errors += 1
        finally:
            latencies.append((time.perf_counter() - t0) * 1000)

    await asyncio.gather(*[_one(i) for i in range(concurrency)])
    return {
        "concurrency": concurrency,
        "success_pct": round(100.0 * (concurrency - errors) / max(1, concurrency), 1),
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "cost_inr": round(total_cost / max(1, concurrency), 5),
        "errors": errors,
    }


async def run_load_and_economics(csv_path: Path, levels: tuple[int, ...] = (1, 50, 200)) -> dict:
    store = PrismGraphStore(csv_path)
    results = []
    for n in levels:
        results.append(await _run_batch(store, n))

    # 100M-Search Unit Economics & Incremental Contribution Margin Model (transparent assumptions)
    # 10k SKUs one-time offline tagging: OpenCV = ₹0; VLM low-detail front+side ~600 in + 180 out tokens @ gpt-4o-mini (~₹0.017/SKU)
    tagging_cost_per_sku_inr = 0.017
    tagging_cost_10k_inr = round(10_000 * tagging_cost_per_sku_inr, 1)

    # Blended online query cost: 75% cache/deterministic (₹0) + 25% small-model parse/guard (~₹0.008) = ₹0.0020/search
    # Plus conservative autoscaled stateless container infra (~₹0.018/search at 100M/yr = ₹18L/yr -> ₹0.02/search all-in)
    blended_cost_per_search_inr = 0.020
    annual_100m_cost_inr = 100_000_000 * blended_cost_per_search_inr
    annual_100m_cost_crore = round(annual_100m_cost_inr / 1e7, 2)  # ₹0.20 Cr (₹20 Lakh all-in incl. compute)

    # Conservative business impact: +0.35% search-to-purchase lift on 100M searches = 350,000 incremental orders
    incremental_orders = 350_000
    cm_per_order_inr = 750.0  # Conservative eyewear contribution margin per order
    incremental_margin_inr = incremental_orders * cm_per_order_inr
    incremental_margin_crore = round(incremental_margin_inr / 1e7, 2)  # ₹26.25 Cr
    roi_multiple = round(incremental_margin_inr / max(1.0, annual_100m_cost_inr), 1)

    report = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "load": results,
        "economics": {
            "tagging_cost_10k_inr": tagging_cost_10k_inr,
            "cost_per_search_inr": blended_cost_per_search_inr,
            "annual_100m_cost_crore": annual_100m_cost_crore,
            "incremental_orders_100m": f"{incremental_orders:,}",
            "incremental_margin_crore": incremental_margin_crore,
            "roi_multiple": roi_multiple,
        },
    }
    (config.REPORTS_DIR / "load_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DEFAULT_DATA_CSV)
    parser.add_argument("--concurrency", type=int, default=200)
    args = parser.parse_args()
    levels = (1, 50, args.concurrency) if args.concurrency not in (1, 50) else (1, 50, 200)
    rep = asyncio.run(run_load_and_economics(args.data, levels=levels))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
