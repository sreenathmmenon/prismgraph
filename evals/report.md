# PrismGraph Eval Report (2026-12-19T10:34:41+00:00)
- **Tune (49):** `100.0%` | **Held-Out (12, untouched):** `100.0%` | **Stress (6):** `100.0%` | **Hard Blockers:** `0`
- **Latency:** p50 `2.01 ms`, p95 `15.13 ms`

## Fair 3-System Held-Out Comparison (Identical Hard Filters)
| System | Pass % | Must-Have Fidelity | Precision@10 | Invented SKUs | No-Match Honesty |
|---|---|---|---|---|---|
| 1. Keyword Baseline | 25.0% | 56.7% | 0.567 | 0 | 50.0% |
| 2. Filtered Embedding (Identical Hard Filters) | 33.3% | 54.2% | 0.542 | 0 | 100.0% |
| 3. PrismGraph (Dual-Reader + Graph + Verifier) | 100.0% | 100.0% | 1.0 | 0 | 100.0% |
