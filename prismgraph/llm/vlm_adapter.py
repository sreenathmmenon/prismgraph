"""Unified Multimodal VLM Adapter: On-Prem OpenAI-Compatible VLM (vLLM/Ollama) + AWS Bedrock Nova Lite.

Supports base64 image payloads over pooled `httpx.AsyncClient` for on-prem multimodal models
(`Qwen2.5-VL-7B-Instruct`, `Gemma-3-12B`, etc.) and AWS Bedrock Converse Multimodal (`Nova Lite`),
strictly enforcing `PRISM_DEPLOYMENT_MODE` (`cloud_serverless` | `onprem_first` | `onprem_only`).
"""

from __future__ import annotations

import asyncio
import base64
import os
import threading
import weakref
from typing import Any

import config
from prismgraph.llm.provider import (
    _compute_cost_inr,
    _extract_json,
    bedrock_converse_json,
    get_aws_region,
    has_aws_bedrock,
)
from prismgraph.llm.slm_adapter import (
    CircuitBreaker,
    get_deployment_mode,
    get_shared_http_client,
)

_VLM_SEMAPHORES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)
_VLM_SEM_LOCK = threading.Lock()

_VLM_ONPREM_BREAKER: CircuitBreaker | None = None
_VLM_CLOUD_BREAKER: CircuitBreaker | None = None
_VLM_CB_LOCK = threading.Lock()


def _get_vlm_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    with _VLM_SEM_LOCK:
        sem = _VLM_SEMAPHORES.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(config.PROVIDER_MAX_IN_FLIGHT)
            _VLM_SEMAPHORES[loop] = sem
        return sem


def get_vlm_onprem_circuit_breaker() -> CircuitBreaker:
    global _VLM_ONPREM_BREAKER
    with _VLM_CB_LOCK:
        if _VLM_ONPREM_BREAKER is None:
            _VLM_ONPREM_BREAKER = CircuitBreaker(
                failure_threshold=int(os.environ.get("PRISM_VLM_ONPREM_CB_THRESHOLD", "2")),
                cooldown_seconds=float(os.environ.get("PRISM_VLM_ONPREM_CB_COOLDOWN_S", "30.0")),
            )
        return _VLM_ONPREM_BREAKER


def get_vlm_cloud_circuit_breaker() -> CircuitBreaker:
    global _VLM_CLOUD_BREAKER
    with _VLM_CB_LOCK:
        if _VLM_CLOUD_BREAKER is None:
            _VLM_CLOUD_BREAKER = CircuitBreaker(
                failure_threshold=int(os.environ.get("PRISM_VLM_CLOUD_CB_THRESHOLD", "3")),
                cooldown_seconds=float(os.environ.get("PRISM_VLM_CLOUD_CB_COOLDOWN_S", "30.0")),
            )
        return _VLM_CLOUD_BREAKER


def reset_vlm_circuit_breakers() -> None:
    get_vlm_onprem_circuit_breaker().reset()
    get_vlm_cloud_circuit_breaker().reset()


def detect_image_fmt(raw: bytes) -> str:
    """Detect image format (`png`, `webp`, `gif`, `jpeg`) from magic header bytes."""
    if raw.startswith(b"\x89PNG"):
        return "png"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "webp"
    if raw.startswith(b"GIF8"):
        return "gif"
    return "jpeg"


def _resolve_onprem_vlm_endpoint() -> tuple[str, str, str, str]:
    """Resolve `(provider_label, base_url, model, api_key)` for on-prem multimodal VLM."""
    vlm_url = os.environ.get("PRISM_VLM_BASE_URL", "").strip()
    if vlm_url:
        model = os.environ.get("PRISM_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct").strip()
        api_key = os.environ.get("PRISM_VLM_API_KEY", os.environ.get("PRISM_VLLM_API_KEY", "EMPTY")).strip()
        return ("vllm", vlm_url, model, api_key)

    vllm_url = os.environ.get("PRISM_VLLM_BASE_URL", "").strip()
    if vllm_url:
        model = os.environ.get("PRISM_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct").strip()
        api_key = os.environ.get("PRISM_VLM_API_KEY", os.environ.get("PRISM_VLLM_API_KEY", "EMPTY")).strip()
        return ("vllm", vllm_url, model, api_key)

    ollama_url = os.environ.get("PRISM_OLLAMA_BASE_URL", "").strip()
    if ollama_url:
        model = os.environ.get("PRISM_VLM_MODEL", "gemma3:12b").strip()
        api_key = os.environ.get("PRISM_OLLAMA_API_KEY", "ollama").strip()
        return ("ollama", ollama_url, model, api_key)

    model = os.environ.get("PRISM_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct").strip()
    return ("vllm", "", model, "EMPTY")


def _compute_vlm_cost_inr(provider: str, model: str, in_tok: int, out_tok: int) -> float:
    if provider in ("vllm", "ollama"):
        override = os.environ.get("PRISM_VLM_COST_INR_PER_1M", "").strip()
        if override:
            try:
                return round(((in_tok + out_tok) * float(override)) / 1_000_000.0, 6)
            except ValueError:
                pass
        return 0.0
    return _compute_cost_inr(model, in_tok, out_tok)


def _build_openai_multimodal_content(
    user_text: str,
    front_bytes: bytes | None = None,
    side_bytes: bytes | None = None,
    front_url: str | None = None,
    side_url: str | None = None,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    if front_bytes:
        fmt = detect_image_fmt(front_bytes)
        b64 = base64.b64encode(front_bytes).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/{fmt};base64,{b64}", "detail": "low"}})
    elif front_url:
        content.append({"type": "image_url", "image_url": {"url": front_url, "detail": "low"}})

    if side_bytes:
        fmt = detect_image_fmt(side_bytes)
        b64 = base64.b64encode(side_bytes).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/{fmt};base64,{b64}", "detail": "low"}})
    elif side_url:
        content.append({"type": "image_url", "image_url": {"url": side_url, "detail": "low"}})
    return content


async def _openai_compatible_vlm_json(
    *,
    base_url: str,
    api_key: str,
    model: str,
    provider: str,
    system_prompt: str,
    user_text: str,
    front_bytes: bytes | None = None,
    side_bytes: bytes | None = None,
    front_url: str | None = None,
    side_url: str | None = None,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Call an OpenAI-compatible multimodal `/chat/completions` endpoint using pooled httpx."""
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    content = _build_openai_multimodal_content(
        user_text=user_text,
        front_bytes=front_bytes,
        side_bytes=side_bytes,
        front_url=front_url,
        side_url=side_url,
    )
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 700,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    }

    sem = _get_vlm_semaphore()
    async with sem:
        try:
            client = get_shared_http_client()
            resp = await client.post(endpoint, headers=headers, json=payload, timeout=timeout_s)
            if resp.status_code == 400 and "response_format" in resp.text:
                fallback_payload = dict(payload)
                fallback_payload.pop("response_format", None)
                resp = await client.post(endpoint, headers=headers, json=fallback_payload, timeout=timeout_s)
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
                "cost_inr": _compute_vlm_cost_inr(provider, model, in_tok, out_tok),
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


async def _invoke_bedrock_vlm(
    *,
    system_prompt: str,
    user_text: str,
    front_bytes: bytes | None,
    side_bytes: bytes | None,
    timeout_s: float,
) -> dict[str, Any]:
    if not front_bytes:
        return {"ok": False, "provider": "bedrock", "reason": "bedrock_requires_image_bytes"}
    if not has_aws_bedrock():
        return {"ok": False, "provider": "bedrock", "reason": "no_aws_credentials"}

    imgs: list[tuple[str, bytes]] = [(detect_image_fmt(front_bytes), front_bytes)]
    if side_bytes:
        imgs.append((detect_image_fmt(side_bytes), side_bytes))
    model_id = os.environ.get("PRISM_BEDROCK_VISION_MODEL", config.BEDROCK_VISION_MODEL)
    br = await bedrock_converse_json(
        model_id=model_id,
        system_prompt=system_prompt,
        user_text=user_text,
        images=imgs,
        timeout_s=timeout_s,
    )
    if br.get("ok"):
        return {
            "ok": True,
            "data": br["data"],
            "model": br["model"],
            "tokens": int(br.get("tokens", 0)),
            "cost_inr": float(br.get("cost_inr", 0.0)),
            "provider": "bedrock",
        }
    return {
        "ok": False,
        "data": None,
        "model": br.get("model", f"bedrock:{model_id}"),
        "tokens": 0,
        "cost_inr": 0.0,
        "provider": "bedrock",
        "reason": str(br.get("reason", "bedrock_vlm_error")),
    }


async def _invoke_openai_vlm(
    *,
    system_prompt: str,
    user_text: str,
    front_bytes: bytes | None,
    side_bytes: bytes | None,
    front_url: str | None,
    side_url: str | None,
    timeout_s: float,
) -> dict[str, Any]:
    if os.environ.get("PRISM_OFFLINE_TESTS") == "1":
        return {"ok": False, "provider": "openai", "reason": "offline_test_mode"}
    api_key = os.environ.get("OPENAI_API_KEY", config.OPENAI_API_KEY).strip()
    if not api_key or "PASTE_" in api_key:
        return {"ok": False, "provider": "openai", "reason": "no_bedrock_or_openai_key"}
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    vision_model = os.environ.get("PRISM_VISION_MODEL", config.VISION_MODEL).strip()
    return await _openai_compatible_vlm_json(
        base_url=base_url,
        api_key=api_key,
        model=vision_model,
        provider="openai",
        system_prompt=system_prompt,
        user_text=user_text,
        front_bytes=front_bytes,
        side_bytes=side_bytes,
        front_url=front_url,
        side_url=side_url,
        timeout_s=timeout_s,
    )


async def invoke_vlm_json(
    system_prompt: str,
    user_text: str,
    *,
    front_bytes: bytes | None = None,
    side_bytes: bytes | None = None,
    front_url: str | None = None,
    side_url: str | None = None,
    timeout_s: float | None = None,
    provider_override: str | None = None,
) -> dict[str, Any]:
    """Invoke a multimodal VLM for strict JSON respecting `PRISM_DEPLOYMENT_MODE`."""
    if not front_bytes and not front_url:
        return {"ok": False, "reason": "no_image_input"}

    mode = get_deployment_mode()
    eff_timeout = float(timeout_s or config.MODEL_TIMEOUT_SECONDS)
    onprem_label, onprem_url, onprem_model, onprem_key = _resolve_onprem_vlm_endpoint()
    onprem_cb = get_vlm_onprem_circuit_breaker()
    cloud_cb = get_vlm_cloud_circuit_breaker()

    if mode == "onprem_only":
        if provider_override and provider_override.strip().lower() in ("bedrock", "openai"):
            return {
                "ok": False,
                "deployment_mode": mode,
                "cloud_blocked": True,
                "reason": "onprem_only_cloud_vlm_blocked",
            }
        if not onprem_url:
            return {
                "ok": False,
                "deployment_mode": mode,
                "cloud_blocked": True,
                "reason": "onprem_only_no_vlm_endpoint",
            }
        if not onprem_cb.allow_request():
            return {
                "ok": False,
                "circuit_open": True,
                "deployment_mode": mode,
                "cloud_blocked": True,
                "reason": "vlm_onprem_circuit_open",
            }
        res = await _openai_compatible_vlm_json(
            base_url=onprem_url,
            api_key=onprem_key,
            model=onprem_model,
            provider=onprem_label,
            system_prompt=system_prompt,
            user_text=user_text,
            front_bytes=front_bytes,
            side_bytes=side_bytes,
            front_url=front_url,
            side_url=side_url,
            timeout_s=eff_timeout,
        )
        res["deployment_mode"] = mode
        res["cloud_blocked"] = True
        if res.get("ok"):
            onprem_cb.record_success()
            res["routed_via"] = "onprem_only_vlm"
        else:
            onprem_cb.record_failure(str(res.get("reason", "onprem_vlm_error")))
        return res

    if mode == "onprem_first":
        primary_error: str | None = None
        if onprem_url and (provider_override is None or provider_override in ("vllm", "ollama")):
            if onprem_cb.allow_request():
                res = await _openai_compatible_vlm_json(
                    base_url=onprem_url,
                    api_key=onprem_key,
                    model=onprem_model,
                    provider=onprem_label,
                    system_prompt=system_prompt,
                    user_text=user_text,
                    front_bytes=front_bytes,
                    side_bytes=side_bytes,
                    front_url=front_url,
                    side_url=side_url,
                    timeout_s=eff_timeout,
                )
                if res.get("ok"):
                    onprem_cb.record_success()
                    res["deployment_mode"] = mode
                    res["routed_via"] = "onprem_primary_vlm"
                    return res
                primary_error = str(res.get("reason", "onprem_vlm_error"))
                onprem_cb.record_failure(primary_error)
            else:
                primary_error = "vlm_onprem_circuit_open"
        else:
            primary_error = "missing_onprem_vlm_url"

        # Burst / spillover to AWS Bedrock Converse Multimodal
        if not cloud_cb.allow_request():
            return {
                "ok": False,
                "circuit_open": True,
                "deployment_mode": mode,
                "primary_error": primary_error,
                "reason": "vlm_cloud_circuit_open",
            }
        if front_bytes and has_aws_bedrock():
            br = await _invoke_bedrock_vlm(
                system_prompt=system_prompt,
                user_text=user_text,
                front_bytes=front_bytes,
                side_bytes=side_bytes,
                timeout_s=eff_timeout,
            )
            br["deployment_mode"] = mode
            br["spillover_from"] = "onprem"
            br["primary_error"] = primary_error
            if br.get("ok"):
                cloud_cb.record_success()
                br["routed_via"] = "cloud_spillover_bedrock"
                return br
            cloud_cb.record_failure(str(br.get("reason", "bedrock_vlm_error")))

        oa = await _invoke_openai_vlm(
            system_prompt=system_prompt,
            user_text=user_text,
            front_bytes=front_bytes,
            side_bytes=side_bytes,
            front_url=front_url,
            side_url=side_url,
            timeout_s=eff_timeout,
        )
        oa["deployment_mode"] = mode
        oa["spillover_from"] = "onprem"
        oa["primary_error"] = primary_error
        if oa.get("ok"):
            cloud_cb.record_success()
            oa["routed_via"] = "cloud_spillover_openai"
        return oa

    # Default mode: cloud_serverless
    selected = (provider_override or os.environ.get("PRISM_VLM_PROVIDER", "")).strip().lower()
    if selected in ("vllm", "ollama"):
        if not onprem_url:
            return {"ok": False, "deployment_mode": mode, "reason": "missing_onprem_vlm_url"}
        res = await _openai_compatible_vlm_json(
            base_url=onprem_url,
            api_key=onprem_key,
            model=onprem_model,
            provider=onprem_label,
            system_prompt=system_prompt,
            user_text=user_text,
            front_bytes=front_bytes,
            side_bytes=side_bytes,
            front_url=front_url,
            side_url=side_url,
            timeout_s=eff_timeout,
        )
        res["deployment_mode"] = mode
        return res

    if not cloud_cb.allow_request():
        return {"ok": False, "circuit_open": True, "deployment_mode": mode, "reason": "vlm_cloud_circuit_open"}

    if front_bytes and has_aws_bedrock() and selected != "openai":
        br = await _invoke_bedrock_vlm(
            system_prompt=system_prompt,
            user_text=user_text,
            front_bytes=front_bytes,
            side_bytes=side_bytes,
            timeout_s=eff_timeout,
        )
        br["deployment_mode"] = mode
        if br.get("ok"):
            cloud_cb.record_success()
            br["routed_via"] = "cloud_serverless:bedrock"
            return br
        cloud_cb.record_failure(str(br.get("reason", "bedrock_vlm_error")))

    oa = await _invoke_openai_vlm(
        system_prompt=system_prompt,
        user_text=user_text,
        front_bytes=front_bytes,
        side_bytes=side_bytes,
        front_url=front_url,
        side_url=side_url,
        timeout_s=eff_timeout,
    )
    oa["deployment_mode"] = mode
    if oa.get("ok"):
        cloud_cb.record_success()
        oa["routed_via"] = "cloud_serverless:openai"
    return oa


def get_vlm_routing_status() -> dict[str, Any]:
    mode = get_deployment_mode()
    onprem_label, onprem_url, onprem_model, _ = _resolve_onprem_vlm_endpoint()
    return {
        "deployment_mode": mode,
        "cloud_egress_allowed": mode != "onprem_only",
        "aws_region": get_aws_region(),
        "bedrock_vision_model": os.environ.get("PRISM_BEDROCK_VISION_MODEL", config.BEDROCK_VISION_MODEL),
        "onprem_provider": onprem_label,
        "onprem_base_url": onprem_url or None,
        "onprem_vlm_model": onprem_model,
        "onprem_circuit_breaker": get_vlm_onprem_circuit_breaker().snapshot(),
        "cloud_circuit_breaker": get_vlm_cloud_circuit_breaker().snapshot(),
    }
