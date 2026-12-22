"""Unified Hybrid SLM Runtime Adapter (`cloud_serverless` | `onprem_first` | `onprem_only`).

Provides:
- Pooled, event-loop-aware `httpx.AsyncClient` (`max_connections=100`, `max_keepalive_connections=40`)
- Event-loop-safe lazy concurrency semaphore
- Stampede-proof single-probe half-open `CircuitBreaker`
- Explicit `PRISM_DEPLOYMENT_MODE` routing with automatic on-prem -> Bedrock spillover (`onprem_first`)
  and strict air-gapped VPC isolation (`onprem_only`, zero cloud egress)
- Live FinOps crossover & runtime routing telemetry via `get_runtime_routing_status()`
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
import weakref
from typing import Any

import httpx

import config
from prismgraph.llm.provider import (
    _compute_cost_inr,
    _extract_json,
    bedrock_converse_json,
    get_aws_region,
    has_aws_bedrock,
)

VALID_DEPLOYMENT_MODES = ("cloud_serverless", "onprem_first", "onprem_only")
HTTP_MAX_CONNECTIONS = 100
HTTP_MAX_KEEPALIVE_CONNECTIONS = 40

_SLM_SEMAPHORES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)
_SLM_SEM_LOCK = threading.Lock()

_HTTP_CLIENTS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
    weakref.WeakKeyDictionary()
)
_HTTP_CLIENT_LOCK = threading.Lock()


def _get_slm_semaphore() -> asyncio.Semaphore:
    """Return a lazy, event-loop-safe semaphore bound to the currently running loop."""
    loop = asyncio.get_running_loop()
    with _SLM_SEM_LOCK:
        sem = _SLM_SEMAPHORES.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(config.PROVIDER_MAX_IN_FLIGHT)
            _SLM_SEMAPHORES[loop] = sem
        return sem


def get_shared_http_client() -> httpx.AsyncClient:
    """Return a pooled `httpx.AsyncClient` bound to the active event loop."""
    loop = asyncio.get_running_loop()
    with _HTTP_CLIENT_LOCK:
        client = _HTTP_CLIENTS.get(loop)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(
                limits=httpx.Limits(
                    max_connections=HTTP_MAX_CONNECTIONS,
                    max_keepalive_connections=HTTP_MAX_KEEPALIVE_CONNECTIONS,
                ),
                timeout=httpx.Timeout(connect=3.0, read=12.0, write=5.0, pool=5.0),
            )
            _HTTP_CLIENTS[loop] = client
        return client


async def close_shared_http_clients() -> None:
    """Gracefully close the pooled HTTP client for the current loop (if created)."""
    loop = asyncio.get_running_loop()
    with _HTTP_CLIENT_LOCK:
        client = _HTTP_CLIENTS.pop(loop, None)
    if client is not None and not client.is_closed:
        await client.aclose()


def get_deployment_mode() -> str:
    """Return validated `PRISM_DEPLOYMENT_MODE` (`cloud_serverless` | `onprem_first` | `onprem_only`)."""
    raw = os.environ.get("PRISM_DEPLOYMENT_MODE", "cloud_serverless").strip().lower()
    return raw if raw in VALID_DEPLOYMENT_MODES else "cloud_serverless"


def _resolve_onprem_slm_endpoint() -> tuple[str, str, str, str]:
    """Resolve `(provider_label, base_url, model, api_key)` for on-prem OpenAI-compatible inference."""
    vllm_url = os.environ.get("PRISM_VLLM_BASE_URL", "").strip()
    if vllm_url:
        model = os.environ.get("PRISM_VLLM_MODEL", "Qwen/Qwen2.5-3B-Instruct").strip()
        api_key = os.environ.get("PRISM_VLLM_API_KEY", "EMPTY").strip()
        return ("vllm", vllm_url, model, api_key)

    ollama_url = os.environ.get("PRISM_OLLAMA_BASE_URL", "").strip()
    if ollama_url:
        model = os.environ.get("PRISM_OLLAMA_MODEL", os.environ.get("PRISM_VLLM_MODEL", "qwen2.5:3b")).strip()
        api_key = os.environ.get("PRISM_OLLAMA_API_KEY", "ollama").strip()
        return ("ollama", ollama_url, model, api_key)

    model = os.environ.get("PRISM_VLLM_MODEL", "Qwen/Qwen2.5-3B-Instruct").strip()
    api_key = os.environ.get("PRISM_VLLM_API_KEY", "EMPTY").strip()
    return ("vllm", "", model, api_key)


class CircuitBreaker:
    """Thread-safe consecutive-failure circuit breaker with single-probe half-open recovery."""

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if cooldown_seconds <= 0:
            raise ValueError("cooldown_seconds must be > 0")
        self.failure_threshold = int(failure_threshold)
        self.cooldown_seconds = float(cooldown_seconds)

        self._lock = threading.Lock()
        self._consecutive_failures: int = 0
        self._trips: int = 0
        self._opened_at: float | None = None
        self._half_open: bool = False
        self._probe_in_flight: bool = False
        self._last_error: str | None = None

    def allow_request(self) -> bool:
        """Return True if a provider request may proceed, False if circuit is open or a half-open probe is active."""
        now = time.monotonic()
        with self._lock:
            if self._half_open:
                if self._probe_in_flight:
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
            return False

    def record_success(self) -> None:
        """Reset failure counters and close the circuit after a successful provider call."""
        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None
            self._half_open = False
            self._probe_in_flight = False
            self._last_error = None

    def record_failure(self, reason: str = "provider_error") -> None:
        """Record a provider failure and trip the circuit open when threshold is reached."""
        now = time.monotonic()
        with self._lock:
            self._last_error = str(reason)
            self._consecutive_failures += 1
            if self._half_open or self._consecutive_failures >= self.failure_threshold:
                if self._opened_at is None:
                    self._trips += 1
                self._opened_at = now
                self._half_open = False
                self._probe_in_flight = False

    def reset(self) -> None:
        """Reset breaker state and counters (intended for tests or operator recovery)."""
        with self._lock:
            self._consecutive_failures = 0
            self._trips = 0
            self._opened_at = None
            self._half_open = False
            self._probe_in_flight = False
            self._last_error = None

    def snapshot(self) -> dict[str, Any]:
        """Return an immutable observability snapshot of current breaker state."""
        now = time.monotonic()
        with self._lock:
            is_open = (
                self._opened_at is not None
                and (now - self._opened_at) < self.cooldown_seconds
            )
            cooldown_remaining_s = (
                round(max(0.0, self.cooldown_seconds - (now - self._opened_at)), 3)
                if is_open and self._opened_at is not None
                else 0.0
            )
            if self._half_open:
                state = "half_open"
            elif is_open:
                state = "open"
            else:
                state = "closed"
            return {
                "state": state,
                "probe_in_flight": self._probe_in_flight,
                "trips": self._trips,
                "consecutive_failures": self._consecutive_failures,
                "failure_threshold": self.failure_threshold,
                "cooldown_seconds": self.cooldown_seconds,
                "cooldown_remaining_s": cooldown_remaining_s,
                "last_error": self._last_error,
            }


_CIRCUIT_BREAKER: CircuitBreaker | None = None
_ONPREM_CIRCUIT_BREAKER: CircuitBreaker | None = None
_CB_LOCK = threading.Lock()


def get_circuit_breaker() -> CircuitBreaker:
    """Return the process-wide primary CircuitBreaker singleton for small-model inference."""
    global _CIRCUIT_BREAKER
    with _CB_LOCK:
        if _CIRCUIT_BREAKER is None:
            threshold = int(os.environ.get("PRISM_CB_FAILURE_THRESHOLD", "3"))
            cooldown = float(os.environ.get("PRISM_CB_COOLDOWN_S", "30.0"))
            _CIRCUIT_BREAKER = CircuitBreaker(
                failure_threshold=threshold,
                cooldown_seconds=cooldown,
            )
        return _CIRCUIT_BREAKER


def get_onprem_circuit_breaker() -> CircuitBreaker:
    """Return the dedicated CircuitBreaker singleton for local on-prem vLLM/Ollama inference."""
    global _ONPREM_CIRCUIT_BREAKER
    with _CB_LOCK:
        if _ONPREM_CIRCUIT_BREAKER is None:
            threshold = int(os.environ.get("PRISM_ONPREM_CB_FAILURE_THRESHOLD", "2"))
            cooldown = float(os.environ.get("PRISM_ONPREM_CB_COOLDOWN_S", "30.0"))
            _ONPREM_CIRCUIT_BREAKER = CircuitBreaker(
                failure_threshold=threshold,
                cooldown_seconds=cooldown,
            )
        return _ONPREM_CIRCUIT_BREAKER


def reset_circuit_breaker() -> None:
    """Reset both primary and on-prem circuit breakers (intended for tests)."""
    get_circuit_breaker().reset()
    get_onprem_circuit_breaker().reset()


def _compute_slm_cost_inr(provider: str, model: str, in_tok: int, out_tok: int) -> float:
    if provider in ("vllm", "ollama"):
        if model in config.MODEL_PRICING_INR_PER_1M:
            return _compute_cost_inr(model, in_tok, out_tok)
        override_rate = os.environ.get("PRISM_VLLM_COST_INR_PER_1M", "").strip()
        if override_rate:
            try:
                rate = float(override_rate)
                return round(((in_tok + out_tok) * rate) / 1_000_000.0, 6)
            except ValueError:
                pass
        return 0.0
    return _compute_cost_inr(model, in_tok, out_tok)


async def _openai_compatible_json(
    *,
    base_url: str,
    api_key: str,
    model: str,
    provider: str,
    system_prompt: str,
    user_text: str,
    timeout_s: float,
) -> dict[str, Any]:
    """Invoke an OpenAI-compatible `/chat/completions` endpoint using the pooled AsyncClient."""
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 700,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
    }

    sem = _get_slm_semaphore()
    async with sem:
        try:
            client = get_shared_http_client()
            resp = await client.post(endpoint, headers=headers, json=payload, timeout=timeout_s)
            if resp.status_code == 400 and "response_format" in resp.text:
                fallback_payload = dict(payload)
                fallback_payload.pop("response_format", None)
                resp = await client.post(
                    endpoint,
                    headers=headers,
                    json=fallback_payload,
                    timeout=timeout_s,
                )
            resp.raise_for_status()
            body = resp.json()

            choices = body.get("choices") or []
            if not choices:
                return {
                    "ok": False,
                    "data": None,
                    "model": f"{provider}:{model}",
                    "tokens": 0,
                    "cost_inr": 0.0,
                    "provider": provider,
                    "reason": "empty_choices",
                }
            raw_txt = choices[0].get("message", {}).get("content", "") or ""
            parsed = _extract_json(raw_txt)
            usage = body.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens", 0))
            out_tok = int(usage.get("completion_tokens", 0))
            total_tok = int(usage.get("total_tokens", in_tok + out_tok))
            return {
                "ok": True,
                "data": parsed,
                "model": f"{provider}:{model}",
                "tokens": total_tok,
                "cost_inr": _compute_slm_cost_inr(provider, model, in_tok, out_tok),
                "provider": provider,
            }
        except Exception as exc:
            return {
                "ok": False,
                "data": None,
                "model": f"{provider}:{model}",
                "tokens": 0,
                "cost_inr": 0.0,
                "provider": provider,
                "reason": str(exc),
            }


async def _invoke_bedrock_slm(
    system_prompt: str,
    user_text: str,
    timeout_s: float,
    model_override: str | None = None,
) -> dict[str, Any]:
    guard_model = model_override or os.environ.get("PRISM_BEDROCK_GUARD_MODEL", config.BEDROCK_GUARD_MODEL)
    raw = await bedrock_converse_json(
        guard_model,
        system_prompt,
        user_text,
        timeout_s=timeout_s,
    )
    if raw.get("ok"):
        return {
            "ok": True,
            "data": raw["data"],
            "model": raw["model"],
            "tokens": int(raw.get("tokens", 0)),
            "cost_inr": float(raw.get("cost_inr", 0.0)),
            "provider": "bedrock",
        }
    return {
        "ok": False,
        "data": None,
        "model": raw.get("model", f"bedrock:{guard_model}"),
        "tokens": 0,
        "cost_inr": 0.0,
        "provider": "bedrock",
        "reason": str(raw.get("reason", "bedrock_error")),
    }


async def _invoke_openai_slm(
    system_prompt: str,
    user_text: str,
    timeout_s: float,
    model_override: str | None = None,
) -> dict[str, Any]:
    if os.environ.get("PRISM_OFFLINE_TESTS") == "1":
        return {
            "ok": False,
            "data": None,
            "model": "",
            "tokens": 0,
            "cost_inr": 0.0,
            "provider": "openai",
            "reason": "offline_test_mode",
        }
    api_key = os.environ.get("OPENAI_API_KEY", config.OPENAI_API_KEY).strip()
    small_model = model_override or os.environ.get("PRISM_SMALL_MODEL", config.SMALL_MODEL).strip()
    if not api_key or "PASTE_" in api_key:
        return {
            "ok": False,
            "data": None,
            "model": f"openai:{small_model}",
            "tokens": 0,
            "cost_inr": 0.0,
            "provider": "openai",
            "reason": "no_openai_api_key",
        }
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    return await _openai_compatible_json(
        base_url=base_url,
        api_key=api_key,
        model=small_model,
        provider="openai",
        system_prompt=system_prompt,
        user_text=user_text,
        timeout_s=timeout_s,
    )


async def _invoke_onprem_slm(
    system_prompt: str,
    user_text: str,
    timeout_s: float,
    model_override: str | None = None,
) -> dict[str, Any]:
    provider_label, base_url, model, api_key = _resolve_onprem_slm_endpoint()
    if not base_url:
        return {
            "ok": False,
            "data": None,
            "model": "",
            "tokens": 0,
            "cost_inr": 0.0,
            "provider": provider_label,
            "reason": "missing_vllm_base_url",
        }
    return await _openai_compatible_json(
        base_url=base_url,
        api_key=api_key,
        model=model_override or model,
        provider=provider_label,
        system_prompt=system_prompt,
        user_text=user_text,
        timeout_s=timeout_s,
    )


async def invoke_small_model_json(
    system_prompt: str,
    user_text: str,
    timeout_s: float = 5.0,
    *,
    provider_override: str | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Route a strict-JSON small-model call respecting `PRISM_DEPLOYMENT_MODE` and circuit breakers.

    Deployment modes:
    - `cloud_serverless` (default): Routes by `PRISM_LLM_PROVIDER` (`bedrock`, `vllm`, `openai`) under primary breaker.
    - `onprem_first`: Calls local `vLLM`/`Ollama` first (on-prem breaker); on error or open on-prem breaker,
      automatically bursts/spills over to AWS Bedrock (primary breaker), else falls back gracefully to Tier-0.
    - `onprem_only`: Strict air-gapped VPC mode — ZERO Bedrock/OpenAI external calls permitted.
    """
    mode = get_deployment_mode()
    breaker = get_circuit_breaker()
    onprem_breaker = get_onprem_circuit_breaker()

    if mode == "onprem_only":
        if provider_override and provider_override.strip().lower() in ("bedrock", "openai"):
            return {
                "ok": False,
                "data": None,
                "model": "",
                "tokens": 0,
                "cost_inr": 0.0,
                "provider": provider_override.strip().lower(),
                "deployment_mode": mode,
                "cloud_blocked": True,
                "reason": "onprem_only_cloud_egress_blocked",
            }
        if not breaker.allow_request() or not onprem_breaker.allow_request():
            return {
                "ok": False,
                "circuit_open": True,
                "deployment_mode": mode,
                "cloud_blocked": True,
                "reason": "circuit_breaker_open",
            }
        result = await _invoke_onprem_slm(
            system_prompt=system_prompt,
            user_text=user_text,
            timeout_s=timeout_s,
            model_override=model_override,
        )
        result["deployment_mode"] = mode
        result["cloud_blocked"] = True
        if result.get("ok"):
            onprem_breaker.record_success()
            breaker.record_success()
            result["routed_via"] = "onprem_only"
        else:
            onprem_breaker.record_failure(str(result.get("reason", "onprem_error")))
            breaker.record_failure(str(result.get("reason", "onprem_error")))
        return result

    if mode == "onprem_first":
        primary_error: str | None = None
        _, base_url, _, _ = _resolve_onprem_slm_endpoint()
        use_onprem = (provider_override is None or provider_override.strip().lower() in ("vllm", "ollama"))

        if use_onprem and base_url and onprem_breaker.allow_request():
            onprem_res = await _invoke_onprem_slm(
                system_prompt=system_prompt,
                user_text=user_text,
                timeout_s=timeout_s,
                model_override=model_override if provider_override in ("vllm", "ollama") else None,
            )
            if onprem_res.get("ok"):
                onprem_breaker.record_success()
                breaker.record_success()
                onprem_res["deployment_mode"] = mode
                onprem_res["routed_via"] = "onprem_primary"
                return onprem_res
            primary_error = str(onprem_res.get("reason", "onprem_error"))
            onprem_breaker.record_failure(primary_error)
        elif use_onprem and base_url:
            primary_error = "onprem_circuit_open"
        else:
            primary_error = "missing_vllm_base_url"

        # Automatic burst / circuit-breaker spillover to AWS Bedrock
        if not breaker.allow_request():
            return {
                "ok": False,
                "circuit_open": True,
                "deployment_mode": mode,
                "spillover_attempted": True,
                "primary_error": primary_error,
                "reason": "circuit_breaker_open",
            }

        spillover_provider = (provider_override or "bedrock").strip().lower()
        if spillover_provider == "openai":
            cloud_res = await _invoke_openai_slm(system_prompt, user_text, timeout_s, model_override=model_override)
        else:
            cloud_res = await _invoke_bedrock_slm(system_prompt, user_text, timeout_s, model_override=model_override)

        cloud_res["deployment_mode"] = mode
        cloud_res["spillover_from"] = "onprem"
        cloud_res["primary_error"] = primary_error
        if cloud_res.get("ok"):
            breaker.record_success()
            cloud_res["routed_via"] = "cloud_spillover"
        else:
            breaker.record_failure(str(cloud_res.get("reason", "cloud_spillover_error")))
            cloud_res["routed_via"] = "tier_0_fallback_ready"
        return cloud_res

    # Default mode: cloud_serverless
    if not breaker.allow_request():
        return {
            "ok": False,
            "circuit_open": True,
            "deployment_mode": mode,
            "reason": "circuit_breaker_open",
        }

    provider = (
        provider_override.strip().lower()
        if provider_override
        else os.environ.get("PRISM_LLM_PROVIDER", config.LLM_PROVIDER).strip().lower()
    )

    if provider in ("vllm", "ollama"):
        result = await _invoke_onprem_slm(
            system_prompt=system_prompt,
            user_text=user_text,
            timeout_s=timeout_s,
            model_override=model_override,
        )
    elif provider == "bedrock":
        result = await _invoke_bedrock_slm(
            system_prompt=system_prompt,
            user_text=user_text,
            timeout_s=timeout_s,
            model_override=model_override,
        )
    elif provider == "openai":
        result = await _invoke_openai_slm(
            system_prompt=system_prompt,
            user_text=user_text,
            timeout_s=timeout_s,
            model_override=model_override,
        )
    else:
        result = {
            "ok": False,
            "data": None,
            "model": "",
            "tokens": 0,
            "cost_inr": 0.0,
            "provider": provider,
            "reason": f"unsupported_provider:{provider}",
        }

    result["deployment_mode"] = mode
    if result.get("ok"):
        breaker.record_success()
        result["routed_via"] = f"cloud_serverless:{provider}"
    else:
        breaker.record_failure(str(result.get("reason", "provider_error")))
    return result


def get_runtime_routing_status() -> dict[str, Any]:
    """Return active deployment routing, circuit breaker snapshots, pool config, and FinOps crossover parameters."""
    mode = get_deployment_mode()
    onprem_label, onprem_url, onprem_model, _ = _resolve_onprem_slm_endpoint()
    configured_cloud = os.environ.get("PRISM_LLM_PROVIDER", config.LLM_PROVIDER).strip().lower()
    onprem_vlm_model = os.environ.get("PRISM_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct").strip()

    if mode == "onprem_only":
        primary_provider = onprem_label
        spillover_provider: str | None = None
    elif mode == "onprem_first":
        primary_provider = onprem_label
        spillover_provider = "bedrock"
    else:
        primary_provider = configured_cloud
        spillover_provider = "tier_0_deterministic"

    # FinOps crossover model (Bedrock Nova Micro Serverless vs Dedicated On-Prem L4 GPU hosting vLLM)
    nova_rates = config.MODEL_PRICING_INR_PER_1M.get(
        config.BEDROCK_GUARD_MODEL,
        {"input": 3.01, "output": 12.04},
    )
    avg_in_tok = 450
    avg_out_tok = 150
    cost_per_tier1_call_inr = (
        avg_in_tok * nova_rates["input"] + avg_out_tok * nova_rates["output"]
    ) / 1_000_000.0
    onprem_l4_monthly_inr = float(os.environ.get("PRISM_ONPREM_L4_MONTHLY_INR", "65000.0"))
    break_even_monthly_tier1_calls = (
        int(round(onprem_l4_monthly_inr / cost_per_tier1_call_inr))
        if cost_per_tier1_call_inr > 0
        else 0
    )

    return {
        "deployment_mode": mode,
        "primary_provider": primary_provider,
        "spillover_provider": spillover_provider,
        "cloud_egress_allowed": mode != "onprem_only",
        "aws_region": get_aws_region(),
        "bedrock_credentials_available": has_aws_bedrock(),
        "onprem_endpoint_configured": bool(onprem_url),
        "onprem_base_url": onprem_url or None,
        "onprem_slm_model": onprem_model,
        "onprem_vlm_model": onprem_vlm_model,
        "circuit_breaker": get_circuit_breaker().snapshot(),
        "onprem_circuit_breaker": get_onprem_circuit_breaker().snapshot(),
        "http_pool": {
            "max_connections": HTTP_MAX_CONNECTIONS,
            "max_keepalive_connections": HTTP_MAX_KEEPALIVE_CONNECTIONS,
        },
        "finops_crossover": {
            "cloud_model": config.BEDROCK_GUARD_MODEL,
            "cloud_cost_per_tier1_call_inr": round(cost_per_tier1_call_inr, 6),
            "onprem_gpu_tier": "1x NVIDIA L4 24GB (vLLM Qwen2.5-3B + Qwen2.5-VL-7B)",
            "onprem_fixed_monthly_inr": onprem_l4_monthly_inr,
            "break_even_monthly_tier1_calls": break_even_monthly_tier1_calls,
            "recommended_below_crossover": "cloud_serverless",
            "recommended_above_crossover": "onprem_first",
            "air_gapped_vpc_mode": "onprem_only",
        },
    }
