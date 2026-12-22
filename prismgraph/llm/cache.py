"""Pluggable Production L1/L2 Cache: thread-safe MemoryTTLCache + Redis L2 Circuit Breaker + Single-Flight Dedup.

When `PRISM_REDIS_URL` is configured and reachable, writes populate both L1 (in-memory LRU+TTL)
and L2 (Redis) while reads promote L2 hits into L1. A dedicated Redis Circuit Breaker trips after
2 consecutive failures and short-circuits Redis for 30s so a degraded Redis instance never stalls
requests. `async_get_or_compute(key, factory)` provides in-process single-flight deduplication so
concurrent identical unseen queries fire only a single upstream LLM call.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

_MISSING = object()


class MemoryTTLCache:
    """Thread-safe in-memory LRU cache with per-entry monotonic TTL expiration."""

    def __init__(self, max_size: int = 1024, ttl_seconds: float = 3600.0) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self.max_size = int(max_size)
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.RLock()
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def get(self, key: str) -> tuple[bool, Any]:
        """Return `(True, value)` on live hit or `(False, None)` on miss/expiry."""
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return False, None
            value, expires_at = entry
            if now >= expires_at:
                del self._store[key]
                return False, None
            self._store.move_to_end(key)
            return True, value

    def set(self, key: str, value: Any, ttl_seconds: float | None = None) -> None:
        """Insert or update an entry and evict least-recently-used keys over `max_size`."""
        ttl = self.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if ttl <= 0:
            self.delete(key)
            return
        expires_at = time.monotonic() + ttl
        with self._lock:
            self._store[key] = (value, expires_at)
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._store.pop(key, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def prune_expired(self) -> int:
        now = time.monotonic()
        removed = 0
        with self._lock:
            expired_keys = [k for k, (_, exp) in self._store.items() if now >= exp]
            for k in expired_keys:
                del self._store[k]
                removed += 1
        return removed

    def entries(self) -> int:
        with self._lock:
            self.prune_expired()
            return len(self._store)


class RedisCacheAdapter:
    """Optional Redis L2 adapter with a 2-failure / 30s cooldown circuit breaker."""

    def __init__(
        self,
        redis_url: str,
        namespace: str = "default",
        *,
        failure_threshold: int = 2,
        cooldown_seconds: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self.namespace = namespace
        self.available = False
        self.errors = 0
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(0.01, float(cooldown_seconds))
        self._cb_lock = threading.Lock()
        self._consecutive_failures = 0
        self._trips = 0
        self._opened_at: float | None = None
        self._half_open = False
        self._probe_in_flight = False
        self._short_circuited = 0
        self._client: Any | None = None

        if client is not None:
            self._client = client
            self.available = True
            return

        url = (redis_url or "").strip()
        if not url:
            return

        try:
            import redis  # type: ignore[import-not-found]

            conn = redis.Redis.from_url(
                url,
                decode_responses=True,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
            )
            conn.ping()
            self._client = conn
            self.available = True
        except Exception:
            self._client = None
            self.available = False

    def _prefixed(self, key: str) -> str:
        return f"prism:{self.namespace}:{key}"

    def _allow_request(self) -> bool:
        now = time.monotonic()
        with self._cb_lock:
            if self._half_open:
                if self._probe_in_flight:
                    self._short_circuited += 1
                    return False
                self._probe_in_flight = True
                return True
            if self._opened_at is None:
                return True
            if (now - self._opened_at) >= self.cooldown_seconds:
                self._opened_at = None
                self._half_open = True
                self._probe_in_flight = True
                return True
            self._short_circuited += 1
            return False

    def _record_success(self) -> None:
        with self._cb_lock:
            self._consecutive_failures = 0
            self._opened_at = None
            self._half_open = False
            self._probe_in_flight = False

    def _record_failure(self) -> None:
        now = time.monotonic()
        with self._cb_lock:
            self.errors += 1
            self._consecutive_failures += 1
            if self._half_open or self._consecutive_failures >= self.failure_threshold:
                if self._opened_at is None:
                    self._trips += 1
                self._opened_at = now
                self._half_open = False
                self._probe_in_flight = False

    def breaker_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._cb_lock:
            is_open = self._opened_at is not None and (now - self._opened_at) < self.cooldown_seconds
            state = "half_open" if self._half_open else ("open" if is_open else "closed")
            return {
                "state": state,
                "trips": self._trips,
                "consecutive_failures": self._consecutive_failures,
                "short_circuited": self._short_circuited,
                "failure_threshold": self.failure_threshold,
                "cooldown_seconds": self.cooldown_seconds,
            }

    def get(self, key: str) -> tuple[bool, Any]:
        if not self.available or self._client is None:
            return False, None
        if not self._allow_request():
            return False, None
        try:
            raw = self._client.get(self._prefixed(key))
            self._record_success()
            if raw is None:
                return False, None
            return True, json.loads(raw)
        except Exception:
            self._record_failure()
            return False, None

    def set(self, key: str, value: Any, ttl_seconds: float) -> bool:
        if not self.available or self._client is None:
            return False
        if not self._allow_request():
            return False
        try:
            payload = json.dumps(value, separators=(",", ":"))
            ttl_int = max(1, int(ttl_seconds))
            self._client.setex(self._prefixed(key), ttl_int, payload)
            self._record_success()
            return True
        except Exception:
            self._record_failure()
            return False

    def delete(self, key: str) -> bool:
        if not self.available or self._client is None:
            return False
        if not self._allow_request():
            return False
        try:
            ok = bool(self._client.delete(self._prefixed(key)))
            self._record_success()
            return ok
        except Exception:
            self._record_failure()
            return False


class ProductionCache:
    """Thread-safe L1 MemoryTTLCache with Redis L2 breaker, single-flight dedup, and hit-rate telemetry."""

    def __init__(
        self,
        namespace: str = "default",
        max_size: int = 1024,
        ttl_seconds: float = 3600.0,
        redis_url: str | None = None,
    ) -> None:
        self.namespace = namespace
        self.max_size = int(max_size)
        self.ttl_seconds = float(ttl_seconds)

        self._lock = threading.RLock()
        self._l1 = MemoryTTLCache(max_size=self.max_size, ttl_seconds=self.ttl_seconds)
        self._inflight: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, dict[str, asyncio.Future[Any]]
        ] = weakref.WeakKeyDictionary()

        resolved_url = (
            os.environ.get("PRISM_REDIS_URL", "").strip()
            if redis_url is None
            else redis_url.strip()
        )
        self._l2 = RedisCacheAdapter(resolved_url, namespace=namespace) if resolved_url else None
        self.backend: str = (
            "redis+memory_lru" if (self._l2 is not None and self._l2.available) else "memory_lru"
        )

        self.hits: int = 0
        self.misses: int = 0
        self.sets: int = 0
        self.l2_hits: int = 0
        self.single_flight_coalesced: int = 0

    def get(self, key: str, default: Any = None) -> Any:
        found, value = self._l1.get(key)
        if found:
            with self._lock:
                self.hits += 1
            return value

        if self._l2 is not None and self._l2.available:
            l2_found, l2_value = self._l2.get(key)
            if l2_found:
                self._l1.set(key, l2_value, ttl_seconds=self.ttl_seconds)
                with self._lock:
                    self.hits += 1
                    self.l2_hits += 1
                return l2_value

        with self._lock:
            self.misses += 1
        return default

    def set(self, key: str, value: Any, ttl_seconds: float | None = None) -> None:
        effective_ttl = self.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        self._l1.set(key, value, ttl_seconds=effective_ttl)
        if self._l2 is not None and self._l2.available:
            self._l2.set(key, value, ttl_seconds=effective_ttl)
        with self._lock:
            self.sets += 1

    async def async_get_or_compute(
        self,
        key: str,
        factory: Callable[[], Awaitable[Any] | Any],
        *,
        ttl_seconds: float | None = None,
        cache_none: bool = False,
    ) -> Any:
        """Single-flight in-process deduplication: concurrent callers for the same unseen key share 1 compute."""
        cached = self.get(key, _MISSING)
        if cached is not _MISSING:
            return cached

        loop = asyncio.get_running_loop()
        loop_map = self._inflight.get(loop)
        if loop_map is None:
            loop_map = {}
            self._inflight[loop] = loop_map

        existing = loop_map.get(key)
        if existing is not None:
            with self._lock:
                self.single_flight_coalesced += 1
            return await asyncio.shield(existing)

        fut: asyncio.Future[Any] = loop.create_future()
        # Prevent "Future exception was never retrieved" warnings if leader fails with no followers
        fut.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        loop_map[key] = fut

        try:
            produced = factory()
            if inspect.isawaitable(produced):
                produced = await produced
            if produced is not None or cache_none:
                self.set(key, produced, ttl_seconds=ttl_seconds)
            if not fut.done():
                fut.set_result(produced)
            return produced
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            if loop_map.get(key) is fut:
                loop_map.pop(key, None)

    def delete(self, key: str) -> bool:
        removed_l1 = self._l1.delete(key)
        removed_l2 = self._l2.delete(key) if (self._l2 is not None and self._l2.available) else False
        return removed_l1 or removed_l2

    def clear(self) -> None:
        self._l1.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            hits = self.hits
            misses = self.misses
            sets = self.sets
            l2_hits = self.l2_hits
            coalesced = self.single_flight_coalesced
        total_lookups = hits + misses
        hit_rate_pct = round((100.0 * hits / total_lookups), 2) if total_lookups > 0 else 0.0
        l2_breaker = self._l2.breaker_snapshot() if self._l2 is not None else None
        return {
            "namespace": self.namespace,
            "backend": self.backend,
            "hits": hits,
            "misses": misses,
            "sets": sets,
            "l2_hits": l2_hits,
            "l2_errors": self._l2.errors if self._l2 is not None else 0,
            "l2_circuit_state": l2_breaker["state"] if l2_breaker else "disabled",
            "l2_circuit_trips": l2_breaker["trips"] if l2_breaker else 0,
            "single_flight_coalesced": coalesced,
            "hit_rate_pct": hit_rate_pct,
            "entries": self._l1.entries(),
            "max_size": self.max_size,
            "ttl_seconds": self.ttl_seconds,
        }


_CACHE_REGISTRY: dict[str, ProductionCache] = {}
_REGISTRY_LOCK = threading.Lock()


def get_cache(
    namespace: str,
    *,
    max_size: int = 1024,
    ttl_seconds: float = 3600.0,
) -> ProductionCache:
    """Return the singleton ProductionCache instance for `namespace`."""
    ns = (namespace or "default").strip() or "default"
    with _REGISTRY_LOCK:
        cache = _CACHE_REGISTRY.get(ns)
        if cache is None:
            cache = ProductionCache(namespace=ns, max_size=max_size, ttl_seconds=ttl_seconds)
            _CACHE_REGISTRY[ns] = cache
        return cache


def all_cache_stats() -> dict[str, Any]:
    """Return live stats across all registered cache namespaces plus aggregate totals."""
    with _REGISTRY_LOCK:
        caches = list(_CACHE_REGISTRY.items())

    namespaces: dict[str, dict[str, Any]] = {}
    total_hits = 0
    total_misses = 0
    total_sets = 0
    total_entries = 0
    total_coalesced = 0
    backends: set[str] = set()

    for ns, cache in caches:
        st = cache.stats()
        namespaces[ns] = st
        total_hits += st["hits"]
        total_misses += st["misses"]
        total_sets += st["sets"]
        total_entries += st["entries"]
        total_coalesced += st["single_flight_coalesced"]
        backends.add(st["backend"])

    total_lookups = total_hits + total_misses
    hit_rate_pct = round((100.0 * total_hits / total_lookups), 2) if total_lookups > 0 else 0.0
    backend = "redis+memory_lru" if "redis+memory_lru" in backends else "memory_lru"

    return {
        "backend": backend,
        "total_entries": total_entries,
        "total_hits": total_hits,
        "total_misses": total_misses,
        "total_sets": total_sets,
        "single_flight_coalesced": total_coalesced,
        "hit_rate_pct": hit_rate_pct,
        "namespaces": namespaces,
    }


def reset_caches() -> None:
    """Clear the cache singleton registry (intended for tests)."""
    with _REGISTRY_LOCK:
        _CACHE_REGISTRY.clear()
