"""Production-readiness tests covering all 4 scale pillars:
1. Event-driven sku.upserted Dual-Reader Governance Gate + Algolia partialUpdateObjects
2. Pluggable L1/Redis TTL Cache + Circuit Breaker 0-ms open short-circuit + vLLM SLM routing
3. DynamoDB ConditionalExpression optimistic locking + TTL idempotency contract
4. Live Ops Telemetry, ₹150 Spend Cap, Unmet Visual Demand & OpenTelemetry OTLP Span Export
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from fastapi.testclient import TestClient

import config
from app.main import app
from prismgraph.enrichment.event_pipeline import build_algolia_partial_object, process_sku_upserted_event
from prismgraph.graph.distributed_state import DynamoDBCartStateAdapter, get_state_backend_info
from prismgraph.graph.store import PrismGraphStore
from prismgraph.llm.cache import MemoryTTLCache, ProductionCache
from prismgraph.llm.slm_adapter import CircuitBreaker, invoke_small_model_json, reset_circuit_breaker
from prismgraph.ops.telemetry import RuntimeTelemetry


def test_sku_upserted_event_publishes_confident_and_holds_rimless(tmp_path):
    """Governance gate publishes high-confidence SKU to Algolia format and routes rimless (<0.45) to Staff Queue."""
    store = PrismGraphStore(config.DEFAULT_DATA_CSV, tmp_path / "evt.sqlite")

    r_ok = asyncio.run(
        process_sku_upserted_event(
            store,
            {
                "event_id": "evt-pub-01",
                "product_id": "SKU-TEST-ACETATE",
                "product_name": "Pastel Pink Transparent Full Rim Square Acetate Eyeglasses",
                "brand_name": "Lenskart Air",
                "frame_shape": "Square",
                "frame_type": "Full Rim",
                "frame_material": "Acetate",
                "temple_material": "Acetate",
                "frame_color": "Pink Transparent",
                "frame_size": "Medium",
                "lenskart_price": 1800,
            },
        )
    )
    assert r_ok["algolia_action"] == "partialUpdateObject"
    assert r_ok["algolia_object"]["objectID"] == "SKU-TEST-ACETATE"
    assert any(t.startswith("transparency:") for t in r_ok["algolia_object"]["_tags"])

    r_rimless = asyncio.run(
        process_sku_upserted_event(
            store,
            {
                "event_id": "evt-hold-02",
                "product_id": "SKU-TEST-RIMLESS",
                "product_name": "Silver Rimless Titanium Eyeglasses",
                "brand_name": "John Jacobs",
                "frame_shape": "Rectangle",
                "frame_type": "Rimless",
                "frame_material": "Titanium",
                "temple_material": "Titanium",
                "frame_color": "Silver",
                "lenskart_price": 3200,
            },
        )
    )
    assert r_rimless["algolia_action"] == "held_for_review"
    assert r_rimless["staff_queue_id"] is not None


def test_production_cache_lru_ttl_and_stats():
    """Verify MemoryTTLCache LRU eviction, TTL expiration, and ProductionCache hit-rate accounting."""
    c = ProductionCache(namespace="unit_test_ns", max_size=2, ttl_seconds=0.15)
    assert c.get("missing") is None
    c.set("k1", {"v": 1})
    c.set("k2", {"v": 2})
    assert c.get("k1") == {"v": 1}
    c.set("k3", {"v": 3})  # Evicts LRU k2
    assert c.get("k2") is None
    assert c.get("k3") == {"v": 3}
    st = c.stats()
    assert st["hits"] >= 2 and st["misses"] >= 2 and st["hit_rate_pct"] > 0.0
    time.sleep(0.18)
    assert c.get("k1") is None


def test_circuit_breaker_short_circuits_in_zero_ms():
    """CircuitBreaker opens after threshold failures and short-circuits small-model calls cleanly."""
    reset_circuit_breaker()
    cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=10.0)
    assert cb.allow_request() is True
    cb.record_failure("timeout_1")
    assert cb.allow_request() is True
    cb.record_failure("timeout_2")
    assert cb.allow_request() is False
    snap = cb.snapshot()
    assert snap["state"] == "open" and snap["trips"] == 1

    # Also verify global breaker short-circuits invoke_small_model_json
    from prismgraph.llm.slm_adapter import get_circuit_breaker

    gcb = get_circuit_breaker()
    for i in range(gcb.failure_threshold):
        gcb.record_failure(f"sim_{i}")
    res = asyncio.run(invoke_small_model_json("sys", "user", timeout_s=1.0))
    assert res["ok"] is False and res.get("circuit_open") is True
    reset_circuit_breaker()


def test_dynamodb_conditional_write_contract():
    """Verify DynamoDB adapter generates exact ConditionExpression for rev 0 vs rev > 0 without needing live DynamoDB."""
    ad = DynamoDBCartStateAdapter(table_name="prismgraph-state")
    c0 = ad.build_conditional_cart_update("sess-1", "SKU-1", expected_revision=0)
    assert "attribute_not_exists" in c0["ConditionExpression"]
    assert c0["ExpressionAttributeValues"][":one"] == 1

    c2 = ad.build_conditional_cart_update("sess-1", "SKU-2", expected_revision=2)
    assert "revision = :expected" in c2["ConditionExpression"]
    assert c2["ExpressionAttributeValues"][":expected"] == 2
    assert c2["ExpressionAttributeValues"][":inc"] == 1

    info = get_state_backend_info()
    assert "active_backend" in info


def test_runtime_telemetry_unmet_demand_spend_cap_and_otel():
    """Verify telemetry tracks Tier-0/1/2 split, unmet visual demand, ₹150 spend cap, and OTLP spans."""
    tm = RuntimeTelemetry(spend_cap_inr=1.0)
    tm.record_search("r1", "transparent pastel frame", "tier_0_zero_llm", 8.5, 0.0, "results", 5, [{"name": "intent_parser", "time_ms": 2.1}])
    tm.record_search("r2", "neon green rimless titanium under 300", "tier_0_zero_llm", 6.2, 0.0, "results", 0, [{"name": "relaxer", "time_ms": 1.0}])
    tm.record_search("r3", "hindi query", "tier_1_small_llm", 420.0, 1.25, "results", 2, [{"name": "intent_parser", "model": "bedrock:nova-micro", "time_ms": 400.0}])

    snap = tm.snapshot()
    assert snap["total_searches"] == 3
    assert snap["spend_cap_exceeded"] is True
    assert snap["unmet_visual_demand"][0]["query"] == "neon green rimless titanium under 300"

    otel = tm.export_otel_spans(limit=10)
    assert otel["resource"]["service.name"] == "prismgraph"
    assert len(otel["spans"]) == 3


def test_production_ops_and_event_api_endpoints():
    """Verify /api/v1/catalog/events/sku-upserted, /api/v1/ops/telemetry, /api/v1/ops/otel-spans, and IaC files exist."""
    client = TestClient(app)

    ev = client.post(
        "/api/v1/catalog/events/sku-upserted",
        json={"product_id": "SKU-API-01", "product_name": "Transparent Blue Full Rim Round Acetate", "frame_shape": "Round", "frame_type": "Full Rim", "frame_material": "Acetate", "frame_color": "Blue Transparent", "lenskart_price": 2100},
    )
    assert ev.status_code == 200
    assert ev.json()["algolia_action"] == "partialUpdateObject"

    tm = client.get("/api/v1/ops/telemetry")
    assert tm.status_code == 200
    assert "spend_cap_inr" in tm.json() and "circuit_state" in tm.json() and "cache_stats" in tm.json()

    sp = client.get("/api/v1/ops/otel-spans")
    assert sp.status_code == 200
    assert "spans" in sp.json()

    assert (config.ROOT_DIR / "infra" / "template.yaml").exists()
    assert (config.ROOT_DIR / ".github" / "workflows" / "ci.yml").exists()
