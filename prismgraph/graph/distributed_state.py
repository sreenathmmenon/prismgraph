"""Pluggable distributed cart and idempotency state backends.

Defaults to local SQLite WAL (with optional S3 trace mirroring) and switches
seamlessly to DynamoDB conditional-write optimistic locking + TTL idempotency
when ``PRISM_DYNAMODB_TABLE`` is configured in the environment.

Hardened for high-concurrency Lambda / container deployments:
- Process-wide singleton cache keyed by ``(table_name, region)`` so boto3 resources are never rebuilt per request
- Bounded shopper ``memory_edges`` capped at ``MAX_MEMORY_EDGES = 50`` most recent unique edges
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable

from botocore.config import Config as BotoConfig

from config import AWS_REGION, DB_PATH

DEFAULT_IDEMPOTENCY_TTL_SECONDS = 24 * 60 * 60  # 24 hours
DEFAULT_CART_TTL_SECONDS = 7 * 24 * 60 * 60  # 7 days
MAX_MEMORY_EDGES = 50
DYNAMODB_MAX_POOL_CONNECTIONS = 64


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resolve_aws_region() -> str:
    return (
        os.environ.get("PRISM_AWS_REGION", "").strip()
        or os.environ.get("AWS_REGION", "").strip()
        or os.environ.get("AWS_DEFAULT_REGION", "").strip()
        or AWS_REGION
    )


def _to_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, Decimal):
        return int(value)
    return int(value)


def _is_conditional_check_failed(exc: Exception) -> bool:
    resp = getattr(exc, "response", None)
    if isinstance(resp, dict):
        code = (resp.get("Error") or {}).get("Code")
        if code == "ConditionalCheckFailedException":
            return True
    return exc.__class__.__name__ == "ConditionalCheckFailedException"


@runtime_checkable
class CartStateBackend(Protocol):
    """Contract shared by local SQLite WAL and distributed DynamoDB adapters."""

    def mutate_cart_atomic(
        self,
        session_id: str,
        product_id: str,
        expected_revision: int | None = None,
    ) -> dict[str, Any]: ...

    def get_idempotent_response(self, idem_key: str) -> dict[str, Any] | None: ...

    def save_idempotent_response(self, idem_key: str, response: dict[str, Any]) -> Any: ...

    def add_memory_edge(self, customer_id: str, edge_type: str, attr_key: str, attr_val: str, weight: float = 1.0) -> None: ...

    def get_memory_edges(self, customer_id: str) -> list[dict[str, Any]]: ...


class SQLiteWALStateAdapter:
    """Thin adapter delegating cart, idempotency, and Context Graph memory writes to PrismGraphStore (SQLite WAL)."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def mutate_cart_atomic(
        self,
        session_id: str,
        product_id: str,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        return self._store.mutate_cart_atomic(
            session_id=session_id,
            product_id=product_id,
            expected_revision=expected_revision,
        )

    def get_idempotent_response(self, idem_key: str) -> dict[str, Any] | None:
        return self._store.get_idempotent_response(idem_key)

    def save_idempotent_response(self, idem_key: str, response: dict[str, Any]) -> None:
        self._store.save_idempotent_response(idem_key, response)

    def add_memory_edge(self, customer_id: str, edge_type: str, attr_key: str, attr_val: str, weight: float = 1.0) -> None:
        self._store.add_memory_edge(customer_id, edge_type, attr_key, attr_val, weight)

    def get_memory_edges(self, customer_id: str) -> list[dict[str, Any]]:
        return self._store.get_memory_edges(customer_id)


class DynamoDBCartStateAdapter:
    """DynamoDB single-table adapter with optimistic locking, 24h TTL idempotency, and bounded memory edges.

    Key schema (matches ``infra/template.yaml``):
      - Cart state:        ``pk = "CART#<session_id>"``, ``sk = "STATE"``
      - Idempotency entry: ``pk = "IDEM#<idem_key>"``,   ``sk = "RESPONSE"``
      - Memory edges:      ``pk = "MEM#<customer_id>"``, ``sk = "EDGES"`` (capped at MAX_MEMORY_EDGES=50)
      - TTL attribute:     ``ttl_epoch`` (Unix epoch seconds)
    """

    def __init__(
        self,
        table_name: str | None = None,
        region_name: str = AWS_REGION,
        idempotency_ttl_seconds: int = DEFAULT_IDEMPOTENCY_TTL_SECONDS,
        cart_ttl_seconds: int = DEFAULT_CART_TTL_SECONDS,
        table: Any = None,
    ) -> None:
        self.table_name = (table_name or os.environ.get("PRISM_DYNAMODB_TABLE", "")).strip()
        self.region_name = region_name
        self.idempotency_ttl_seconds = int(idempotency_ttl_seconds)
        self.cart_ttl_seconds = int(cart_ttl_seconds)
        self._table = table
        self._table_lock = threading.Lock()

    @property
    def is_configured(self) -> bool:
        return bool(self._table is not None or self.table_name)

    def _get_table(self) -> Any:
        if self._table is not None:
            return self._table
        with self._table_lock:
            if self._table is not None:
                return self._table
            if not self.table_name:
                raise RuntimeError("PRISM_DYNAMODB_TABLE is not configured.")
            import boto3

            resource = boto3.resource(
                "dynamodb",
                region_name=self.region_name,
                config=BotoConfig(
                    max_pool_connections=DYNAMODB_MAX_POOL_CONNECTIONS,
                    retries={"max_attempts": 2, "mode": "standard"},
                ),
            )
            self._table = resource.Table(self.table_name)
            return self._table

    @staticmethod
    def cart_key(session_id: str) -> dict[str, str]:
        return {"pk": f"CART#{session_id}", "sk": "STATE"}

    @staticmethod
    def idem_key_pk(idem_key: str) -> dict[str, str]:
        return {"pk": f"IDEM#{idem_key}", "sk": "RESPONSE"}

    @staticmethod
    def memory_key(customer_id: str) -> dict[str, str]:
        return {"pk": f"MEM#{customer_id}", "sk": "EDGES"}

    def build_conditional_cart_update(
        self,
        session_id: str,
        product_id: str,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Build exact DynamoDB ``update_item`` parameters with optimistic locking.

        - ``expected_revision == 0``: ``ConditionExpression = "attribute_not_exists(pk)"``
          (creates revision 1 cleanly; rejects if cart was already created concurrently).
        - ``expected_revision > 0``: ``ConditionExpression = "revision = :expected"``
          (increments revision atomically only if caller holds the latest revision).
        - ``expected_revision is None``: unconditional atomic append + revision increment.
        """
        now_iso = _utc_now()
        ttl_epoch = int(time.time()) + self.cart_ttl_seconds
        key = self.cart_key(session_id)

        if expected_revision is not None and expected_revision < 0:
            raise ValueError(f"expected_revision must be >= 0, got {expected_revision}")

        if expected_revision == 0:
            return {
                "Key": key,
                "UpdateExpression": (
                    "SET #items = :initial_items, revision = :one, "
                    "updated_at = :now, ttl_epoch = :ttl"
                ),
                "ConditionExpression": "attribute_not_exists(pk)",
                "ExpressionAttributeNames": {"#items": "items"},
                "ExpressionAttributeValues": {
                    ":initial_items": [product_id],
                    ":one": 1,
                    ":now": now_iso,
                    ":ttl": ttl_epoch,
                },
                "ReturnValues": "ALL_NEW",
            }

        if expected_revision is not None and expected_revision > 0:
            return {
                "Key": key,
                "UpdateExpression": (
                    "SET #items = list_append(if_not_exists(#items, :empty), :new_item), "
                    "revision = revision + :inc, updated_at = :now, ttl_epoch = :ttl"
                ),
                "ConditionExpression": "revision = :expected",
                "ExpressionAttributeNames": {"#items": "items"},
                "ExpressionAttributeValues": {
                    ":empty": [],
                    ":new_item": [product_id],
                    ":inc": 1,
                    ":expected": int(expected_revision),
                    ":now": now_iso,
                    ":ttl": ttl_epoch,
                },
                "ReturnValues": "ALL_NEW",
            }

        return {
            "Key": key,
            "UpdateExpression": (
                "SET #items = list_append(if_not_exists(#items, :empty), :new_item), "
                "revision = if_not_exists(revision, :zero) + :inc, "
                "updated_at = :now, ttl_epoch = :ttl"
            ),
            "ExpressionAttributeNames": {"#items": "items"},
            "ExpressionAttributeValues": {
                ":empty": [],
                ":new_item": [product_id],
                ":zero": 0,
                ":inc": 1,
                ":now": now_iso,
                ":ttl": ttl_epoch,
            },
            "ReturnValues": "ALL_NEW",
        }

    def mutate_cart_atomic(
        self,
        session_id: str,
        product_id: str,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Atomically append a SKU to the session cart using DynamoDB ConditionExpression."""
        table = self._get_table()
        params = self.build_conditional_cart_update(
            session_id=session_id,
            product_id=product_id,
            expected_revision=expected_revision,
        )
        try:
            resp = table.update_item(**params)
        except Exception as exc:
            if not _is_conditional_check_failed(exc):
                raise
            current = table.get_item(Key=self.cart_key(session_id), ConsistentRead=True).get("Item") or {}
            return {
                "conflict": True,
                "current_revision": _to_int(current.get("revision"), default=0),
            }

        attrs = resp.get("Attributes") or {}
        items = list(attrs.get("items") or [])
        revision = _to_int(attrs.get("revision"), default=1)
        return {
            "conflict": False,
            "items": items,
            "cart_count": len(items),
            "revision": revision,
        }

    def get_idempotent_response(self, idem_key: str) -> dict[str, Any] | None:
        """Fetch a cached idempotent response if present and within its 24h TTL."""
        table = self._get_table()
        resp = table.get_item(Key=self.idem_key_pk(idem_key), ConsistentRead=True)
        item = resp.get("Item")
        if not item:
            return None
        ttl_epoch = _to_int(item.get("ttl_epoch"), default=0)
        if ttl_epoch and ttl_epoch <= int(time.time()):
            return None
        raw = item.get("response_json")
        return json.loads(raw) if isinstance(raw, str) else None

    def save_idempotent_response(
        self,
        idem_key: str,
        response: dict[str, Any],
        ttl_seconds: int | None = None,
    ) -> bool:
        """Persist an idempotent response once with a 24h TTL (first-writer wins)."""
        table = self._get_table()
        ttl_window = self.idempotency_ttl_seconds if ttl_seconds is None else int(ttl_seconds)
        item = {
            **self.idem_key_pk(idem_key),
            "entity_type": "idempotency_key",
            "idem_key": idem_key,
            "response_json": json.dumps(response),
            "created_at": _utc_now(),
            "ttl_epoch": int(time.time()) + ttl_window,
        }
        try:
            table.put_item(Item=item, ConditionExpression="attribute_not_exists(pk)")
            return True
        except Exception as exc:
            if _is_conditional_check_failed(exc):
                return False
            raise

    @staticmethod
    def _dedup_and_cap_edges(
        existing_edges: list[Any],
        new_edge: dict[str, Any],
        max_edges: int = MAX_MEMORY_EDGES,
    ) -> list[dict[str, Any]]:
        """Deduplicate by `(edge_type, attr_key, attr_val)` keeping most recent entries, returning prior kept edges."""
        new_sig = (
            str(new_edge.get("edge_type", "")),
            str(new_edge.get("attr_key", "")),
            str(new_edge.get("attr_val", "")),
        )
        seen: set[tuple[str, str, str]] = {new_sig}
        kept_reversed: list[dict[str, Any]] = []
        limit_prior = max(0, max_edges - 1)
        for item in reversed(existing_edges):
            if not isinstance(item, dict):
                continue
            sig = (
                str(item.get("edge_type", "")),
                str(item.get("attr_key", "")),
                str(item.get("attr_val", "")),
            )
            if sig in seen:
                continue
            seen.add(sig)
            kept_reversed.append(item)
            if len(kept_reversed) >= limit_prior:
                break
        kept_reversed.reverse()
        return kept_reversed

    def add_memory_edge(
        self,
        customer_id: str,
        edge_type: str,
        attr_key: str,
        attr_val: str,
        weight: float = 1.0,
    ) -> None:
        """Persist a PREFERS/AVOIDS edge capped at the 50 most recent unique edges in DynamoDB."""
        table = self._get_table()
        mem_key = self.memory_key(customer_id)
        existing_resp = table.get_item(Key=mem_key, ConsistentRead=True)
        existing_item = existing_resp.get("Item") or {}
        existing_edges = list(existing_item.get("edges") or [])

        now_iso = _utc_now()
        edge = {
            "customer_id": customer_id,
            "edge_type": edge_type,
            "attr_key": attr_key,
            "attr_val": str(attr_val),
            "weight": str(round(float(weight), 3)),
            "created_at": now_iso,
        }
        kept_edges = self._dedup_and_cap_edges(existing_edges, edge, max_edges=MAX_MEMORY_EDGES)

        table.update_item(
            Key=mem_key,
            UpdateExpression=(
                "SET edges = list_append(:kept_edges, :new_edge), "
                "entity_type = :etype, updated_at = :now, ttl_epoch = :ttl"
            ),
            ExpressionAttributeValues={
                ":kept_edges": kept_edges,
                ":new_edge": [edge],
                ":etype": "memory_edges",
                ":now": now_iso,
                ":ttl": int(time.time()) + self.idempotency_ttl_seconds * 7,
            },
        )

    def get_memory_edges(self, customer_id: str) -> list[dict[str, Any]]:
        """Read bounded Context Graph PREFERS/AVOIDS memory edges for a shopper across all replicas."""
        table = self._get_table()
        resp = table.get_item(Key=self.memory_key(customer_id), ConsistentRead=True)
        item = resp.get("Item") or {}
        edges = list(item.get("edges") or [])
        out: list[dict[str, Any]] = []
        for e in reversed(edges[-MAX_MEMORY_EDGES:]):
            if isinstance(e, dict):
                out.append(
                    {
                        "edge_type": e.get("edge_type", "PREFERS"),
                        "attr_key": e.get("attr_key", ""),
                        "attr_val": e.get("attr_val", ""),
                        "weight": float(e.get("weight", 1.0)),
                        "created_at": e.get("created_at", ""),
                    }
                )
        return out


# Alias reflecting the architectural backend name
DynamoDBConditionalState = DynamoDBCartStateAdapter

_DYNAMODB_ADAPTER_CACHE: dict[tuple[str, str], DynamoDBCartStateAdapter] = {}
_DYNAMODB_CACHE_LOCK = threading.Lock()


def reset_state_adapter_cache() -> None:
    """Clear cached DynamoDBCartStateAdapter singletons (intended for tests)."""
    with _DYNAMODB_CACHE_LOCK:
        _DYNAMODB_ADAPTER_CACHE.clear()


def create_state_adapter(store: Any = None) -> CartStateBackend:
    """Return cached DynamoDB singleton when ``PRISM_DYNAMODB_TABLE`` is set, else SQLite WAL adapter."""
    table_name = os.environ.get("PRISM_DYNAMODB_TABLE", "").strip()
    if table_name:
        region = _resolve_aws_region()
        cache_key = (table_name, region)
        with _DYNAMODB_CACHE_LOCK:
            adapter = _DYNAMODB_ADAPTER_CACHE.get(cache_key)
            if adapter is None:
                adapter = DynamoDBCartStateAdapter(table_name=table_name, region_name=region)
                _DYNAMODB_ADAPTER_CACHE[cache_key] = adapter
            return adapter
    if store is None:
        raise ValueError("SQLiteWALStateAdapter requires a PrismGraphStore instance when PRISM_DYNAMODB_TABLE is unset.")
    return SQLiteWALStateAdapter(store)


def get_state_backend_info() -> dict[str, Any]:
    """Honestly report the active cart/idempotency state backend and trace replication metadata."""
    table_name = os.environ.get("PRISM_DYNAMODB_TABLE", "").strip()
    s3_prefix = os.environ.get("PRISM_TRACES_S3_PREFIX", "").strip()
    s3_configured = s3_prefix.startswith("s3://")
    region = _resolve_aws_region()

    if table_name:
        return {
            "active_backend": "dynamodb_conditional+s3_traces",
            "mode": "distributed",
            "dynamodb_table": table_name,
            "aws_region": region,
            "optimistic_locking": "ConditionExpression (attribute_not_exists(pk) / revision = :expected)",
            "idempotency_ttl_seconds": DEFAULT_IDEMPOTENCY_TTL_SECONDS,
            "max_memory_edges": MAX_MEMORY_EDGES,
            "s3_trace_mirror_configured": s3_configured,
            "s3_traces_prefix": s3_prefix if s3_configured else None,
            "replication": "multi_instance_atomic_dynamodb" + ("+s3_aes256_traces" if s3_configured else ""),
        }

    return {
        "active_backend": "sqlite_wal+s3_traces",
        "mode": "local_wal",
        "sqlite_path": str(DB_PATH),
        "dynamodb_table": None,
        "aws_region": region,
        "optimistic_locking": "sqlite_wal_rlock_revision_check",
        "idempotency_ttl_seconds": DEFAULT_IDEMPOTENCY_TTL_SECONDS,
        "max_memory_edges": MAX_MEMORY_EDGES,
        "s3_trace_mirror_configured": s3_configured,
        "s3_traces_prefix": s3_prefix if s3_configured else None,
        "replication": "single_node_sqlite_wal" + ("+s3_aes256_traces" if s3_configured else ""),
    }
