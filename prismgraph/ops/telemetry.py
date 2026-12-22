"""Live production telemetry, ₹150 spend-cap tracker, unmet visual demand, and OTel span export."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

from config import AWS_REGION, SCHEMA_VERSION
from prismgraph.graph.distributed_state import get_state_backend_info

DEFAULT_SPEND_CAP_INR = float(os.environ.get("PRISM_SPEND_CAP_INR", "150.0"))
SERVICE_NAME = "prismgraph"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hex_id(seed: str, length: int) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:length]


def _classify_tier(routing_tier: str) -> str:
    val = (routing_tier or "").lower()
    if "tier-2" in val or "tier2" in val or "vision" in val or "vlm" in val:
        return "tier2"
    if "tier-1" in val or "tier1" in val or "small" in val or "bedrock" in val or "llm" in val:
        if "zero-llm" not in val:
            return "tier1"
    return "tier0"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 2)


class RuntimeTelemetry:
    """Thread-safe in-process observability collector for PrismGraph."""

    def __init__(
        self,
        spend_cap_inr: float = DEFAULT_SPEND_CAP_INR,
        max_spans: int = 250,
        max_latency_samples: int = 500,
    ) -> None:
        self._lock = threading.RLock()
        self._started_at = time.time()
        self._spend_cap_inr = float(spend_cap_inr)
        self._max_spans = max(10, int(max_spans))
        self._max_latency_samples = max(50, int(max_latency_samples))
        self.reset(spend_cap_inr=self._spend_cap_inr)

    def reset(self, spend_cap_inr: float | None = None) -> None:
        """Reset all in-memory counters and span buffers."""
        with self._lock:
            if spend_cap_inr is not None:
                self._spend_cap_inr = float(spend_cap_inr)
            self._started_at = time.time()
            self.total_searches: int = 0
            self.tier0_count: int = 0
            self.tier1_count: int = 0
            self.tier2_count: int = 0
            self.zero_result_count: int = 0
            self.blocked_count: int = 0
            self.ask_count: int = 0
            self.total_spend_inr: float = 0.0
            self.spend_cap_inr: float = self._spend_cap_inr
            self.spend_cap_exceeded: bool = False
            self.total_prompt_tokens: int = 0
            self.total_raw_catalog_tokens: int = 0
            self.unmet_demand: dict[str, int] = {}
            self._unmet_last_seen: dict[str, str] = {}
            self._latencies_ms: deque[float] = deque(maxlen=self._max_latency_samples)
            self._spans: deque[dict[str, Any]] = deque(maxlen=self._max_spans)

    def is_spend_cap_exceeded(self) -> bool:
        with self._lock:
            return self.spend_cap_exceeded

    def record_search(
        self,
        run_id: str,
        query: str,
        routing_tier: str,
        time_ms: float,
        cost_inr: float,
        status: str,
        result_count: int,
        steps: list[dict[str, Any]] | None = None,
        prompt_tokens: int = 0,
        raw_catalog_tokens: int = 0,
    ) -> dict[str, Any]:
        """Record a completed search execution, update runtime counters, and emit an OTel span."""
        end_ns = time.time_ns()
        dur_ms = max(0.0, float(time_ms or 0.0))
        start_ns = max(0, end_ns - int(dur_ms * 1_000_000))
        cost = max(0.0, float(cost_inr or 0.0))
        res_count = max(0, int(result_count or 0))
        p_tokens = max(0, int(prompt_tokens or 0))
        raw_tokens = max(0, int(raw_catalog_tokens or 0))
        norm_status = (status or "results").strip().lower()
        tier_bucket = _classify_tier(routing_tier)

        trace_id = _hex_id(f"trace:{run_id}", 32)
        root_span_id = _hex_id(f"span:{run_id}:root:{end_ns}", 16)

        child_spans: list[dict[str, Any]] = []
        cursor_ns = start_ns
        for idx, step in enumerate(steps or []):
            step_ms = max(0.0, float(step.get("time_ms") or 0.0))
            step_end_ns = cursor_ns + int(step_ms * 1_000_000)
            step_name = str(step.get("name") or f"step_{idx}")
            child_spans.append(
                {
                    "trace_id": trace_id,
                    "span_id": _hex_id(f"span:{run_id}:{idx}:{step_name}", 16),
                    "parent_span_id": root_span_id,
                    "name": f"prismgraph.step.{step_name}",
                    "start_time_unix_nano": cursor_ns,
                    "end_time_unix_nano": step_end_ns,
                    "duration_ms": round(step_ms, 2),
                    "attributes": {
                        "prism.step.name": step_name,
                        "prism.step.model": str(step.get("model") or "deterministic"),
                        "prism.step.cost_inr": round(float(step.get("cost_inr") or 0.0), 6),
                        "prism.step.tokens": int(step.get("tokens") or 0),
                        "prism.step.verdict": str(step.get("verdict") or "ok"),
                    },
                }
            )
            cursor_ns = step_end_ns

        span: dict[str, Any] = {
            "trace_id": trace_id,
            "span_id": root_span_id,
            "name": "prismgraph.search",
            "kind": "SPAN_KIND_SERVER",
            "start_time_unix_nano": start_ns,
            "end_time_unix_nano": end_ns,
            "duration_ms": round(dur_ms, 2),
            "status": {
                "code": "STATUS_CODE_ERROR" if norm_status == "error" else "STATUS_CODE_OK",
            },
            "attributes": {
                "prism.run_id": run_id,
                "prism.query": (query or "")[:200],
                "prism.routing_tier": routing_tier,
                "prism.cost_inr": round(cost, 6),
                "prism.status": norm_status,
                "prism.result_count": res_count,
                "prism.prompt_tokens": p_tokens,
                "prism.raw_catalog_tokens": raw_tokens,
            },
            "child_spans": child_spans,
        }

        with self._lock:
            self.total_searches += 1
            if tier_bucket == "tier2":
                self.tier2_count += 1
            elif tier_bucket == "tier1":
                self.tier1_count += 1
            else:
                self.tier0_count += 1

            if norm_status == "blocked":
                self.blocked_count += 1
            elif norm_status == "ask":
                self.ask_count += 1
            elif norm_status == "results" and res_count == 0:
                self.zero_result_count += 1
                normalized_q = (query or "").lower().strip()
                if normalized_q:
                    self.unmet_demand[normalized_q] = self.unmet_demand.get(normalized_q, 0) + 1
                    self._unmet_last_seen[normalized_q] = _utc_now()

            self.total_spend_inr = round(self.total_spend_inr + cost, 6)
            self.spend_cap_exceeded = self.total_spend_inr >= self.spend_cap_inr
            self.total_prompt_tokens += p_tokens
            self.total_raw_catalog_tokens += raw_tokens
            self._latencies_ms.append(dur_ms)
            self._spans.append(span)

        return span

    def snapshot(
        self,
        store: Any = None,
        cache_stats: dict[str, Any] | None = None,
        circuit_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return full live ops telemetry, unmet visual demand top-10, and backend status."""
        with self._lock:
            total = self.total_searches
            denom = max(1, total)
            tier0_pct = round((self.tier0_count / denom) * 100.0, 1) if total else 0.0
            zero_result_rate_pct = round((self.zero_result_count / denom) * 100.0, 1) if total else 0.0
            guard_block_rate_pct = round((self.blocked_count / denom) * 100.0, 1) if total else 0.0

            spend_cap = max(1e-9, self.spend_cap_inr)
            spend_utilization_pct = round((self.total_spend_inr / spend_cap) * 100.0, 2)
            spend_remaining_inr = round(max(0.0, self.spend_cap_inr - self.total_spend_inr), 6)

            sorted_lat = sorted(self._latencies_ms)
            avg_lat = round(sum(sorted_lat) / len(sorted_lat), 2) if sorted_lat else 0.0
            p50_lat = _percentile(sorted_lat, 50.0)
            p95_lat = _percentile(sorted_lat, 95.0)

            token_savings_pct = (
                round(
                    max(0.0, 1.0 - (self.total_prompt_tokens / max(1, self.total_raw_catalog_tokens))) * 100.0,
                    2,
                )
                if self.total_raw_catalog_tokens > 0
                else 0.0
            )

            top_unmet = sorted(
                self.unmet_demand.items(),
                key=lambda kv: (-kv[1], kv[0]),
            )[:10]
            unmet_visual_demand = [
                {
                    "query": q,
                    "count": count,
                    "last_seen": self._unmet_last_seen.get(q),
                }
                for q, count in top_unmet
            ]

            snap: dict[str, Any] = {
                "service": SERVICE_NAME,
                "schema_version": SCHEMA_VERSION,
                "uptime_seconds": round(max(0.0, time.time() - self._started_at), 1),
                "total_searches": total,
                "tier0_count": self.tier0_count,
                "tier1_count": self.tier1_count,
                "tier2_count": self.tier2_count,
                "zero_result_count": self.zero_result_count,
                "blocked_count": self.blocked_count,
                "ask_count": self.ask_count,
                "tier0_pct": tier0_pct,
                "zero_result_rate_pct": zero_result_rate_pct,
                "guard_block_rate_pct": guard_block_rate_pct,
                "total_spend_inr": round(self.total_spend_inr, 6),
                "spend_cap_inr": round(self.spend_cap_inr, 2),
                "spend_remaining_inr": spend_remaining_inr,
                "spend_utilization_pct": spend_utilization_pct,
                "spend_cap_exceeded": self.spend_cap_exceeded,
                "avg_latency_ms": avg_lat,
                "p50_latency_ms": p50_lat,
                "p95_latency_ms": p95_lat,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_raw_catalog_tokens": self.total_raw_catalog_tokens,
                "token_savings_pct": token_savings_pct,
                "unmet_visual_demand": unmet_visual_demand,
                "otel_spans_buffered": len(self._spans),
                "state_backend": get_state_backend_info(),
                "cache_stats": dict(cache_stats) if cache_stats is not None else {},
                "circuit_state": dict(circuit_state) if circuit_state is not None else {},
            }

        if store is not None and hasattr(store, "get_coverage"):
            try:
                snap["catalog_coverage"] = store.get_coverage()
            except Exception:
                snap["catalog_coverage"] = None

        return snap

    def export_otel_spans(self, limit: int = 30) -> dict[str, Any]:
        """Export recent search traces in an OpenTelemetry-compatible OTLP-style envelope."""
        cap = max(1, int(limit))
        with self._lock:
            recent = list(self._spans)[-cap:]
        recent.reverse()
        return {
            "resource": {
                "service.name": SERVICE_NAME,
                "service.version": SCHEMA_VERSION,
                "cloud.region": AWS_REGION,
            },
            "spans": recent,
        }


_TELEMETRY_LOCK = threading.Lock()
_TELEMETRY: RuntimeTelemetry | None = None


def get_telemetry() -> RuntimeTelemetry:
    """Return the process-wide thread-safe RuntimeTelemetry singleton."""
    global _TELEMETRY
    if _TELEMETRY is None:
        with _TELEMETRY_LOCK:
            if _TELEMETRY is None:
                _TELEMETRY = RuntimeTelemetry()
    return _TELEMETRY
