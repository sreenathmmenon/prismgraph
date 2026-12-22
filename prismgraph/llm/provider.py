"""Thin Async Multi-Provider AI Adapter: AWS Bedrock primary with configurable region & pool sizing.

Enforces event-loop-safe concurrency semaphore, timeouts, temperature=0 JSON parsing,
64-connection botocore pooling, and exact INR cost tracking.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import weakref
from typing import Any

import boto3
from botocore.config import Config as BotoConfig

import config

_SEMAPHORES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)
_SEM_LOCK = threading.Lock()

_BEDROCK_CLIENTS: dict[str, Any] = {}
_BEDROCK_CLIENT: Any | None = None
_CLIENT_LOCK = threading.Lock()

BEDROCK_MAX_POOL_CONNECTIONS = 64


def get_aws_region() -> str:
    """Resolve active AWS region cleanly (`PRISM_AWS_REGION` > `AWS_REGION` > `AWS_DEFAULT_REGION` > config)."""
    return (
        os.environ.get("PRISM_AWS_REGION", "").strip()
        or os.environ.get("AWS_REGION", "").strip()
        or os.environ.get("AWS_DEFAULT_REGION", "").strip()
        or config.AWS_REGION
        or "us-east-1"
    )


def _get_semaphore() -> asyncio.Semaphore:
    """Return a lazy, event-loop-safe concurrency semaphore for the currently running event loop."""
    loop = asyncio.get_running_loop()
    with _SEM_LOCK:
        sem = _SEMAPHORES.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(config.PROVIDER_MAX_IN_FLIGHT)
            _SEMAPHORES[loop] = sem
        return sem


def has_aws_bedrock() -> bool:
    """Return True when AWS Bedrock can authenticate (IAM Instance Role or env keys) and offline test mode is off."""
    if os.environ.get("PRISM_OFFLINE_TESTS") == "1":
        return False
    if (
        os.environ.get("PRISM_USE_AWS_IAM_ROLE") == "1"
        or bool(os.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"))
        or bool(os.environ.get("AWS_CONTAINER_CREDENTIALS_FULL_URI"))
        or bool(os.environ.get("AWS_WEB_IDENTITY_TOKEN_FILE"))
    ):
        return True
    key = os.environ.get("AWS_ACCESS_KEY_ID", config.AWS_ACCESS_KEY_ID)
    secret = os.environ.get("AWS_SECRET_ACCESS_KEY", config.AWS_SECRET_ACCESS_KEY)
    return bool(key and secret and "PASTE_" not in key)


def _has_aws_creds() -> bool:
    return has_aws_bedrock()


def get_bedrock_client(region_override: str | None = None) -> Any:
    """Return a thread-safe cached Bedrock runtime client configured with a 64-connection pool."""
    global _BEDROCK_CLIENT
    region = (region_override or "").strip() or get_aws_region()
    with _CLIENT_LOCK:
        client = _BEDROCK_CLIENTS.get(region)
        if client is None:
            key = os.environ.get("AWS_ACCESS_KEY_ID", config.AWS_ACCESS_KEY_ID) or None
            secret = os.environ.get("AWS_SECRET_ACCESS_KEY", config.AWS_SECRET_ACCESS_KEY) or None
            token = os.environ.get("AWS_SESSION_TOKEN", config.AWS_SESSION_TOKEN) or None
            session = (
                boto3.Session(
                    aws_access_key_id=key,
                    aws_secret_access_key=secret,
                    aws_session_token=token,
                    region_name=region,
                )
                if key and secret
                else boto3.Session(region_name=region)
            )
            client = session.client(
                "bedrock-runtime",
                region_name=region,
                config=BotoConfig(
                    max_pool_connections=BEDROCK_MAX_POOL_CONNECTIONS,
                    connect_timeout=5,
                    read_timeout=int(config.MODEL_TIMEOUT_SECONDS),
                    retries={"max_attempts": 2, "mode": "standard"},
                ),
            )
            _BEDROCK_CLIENTS[region] = client
            _BEDROCK_CLIENT = client
        return client


def reset_bedrock_client() -> None:
    """Clear all cached Bedrock runtime clients (intended for tests or credential rotation)."""
    global _BEDROCK_CLIENT
    with _CLIENT_LOCK:
        _BEDROCK_CLIENTS.clear()
        _BEDROCK_CLIENT = None


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _compute_cost_inr(model_id: str, in_tok: int, out_tok: int) -> float:
    rates = config.MODEL_PRICING_INR_PER_1M.get(model_id, {"input": 10.0, "output": 40.0})
    return round((in_tok * rates["input"] + out_tok * rates["output"]) / 1_000_000.0, 6)


async def bedrock_converse_json(
    model_id: str,
    system_prompt: str,
    user_text: str,
    images: list[tuple[str, bytes]] | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Call AWS Bedrock Converse API at temperature=0 and parse strict JSON."""
    if not _has_aws_creds():
        return {"ok": False, "reason": "no_aws_credentials"}

    content: list[dict[str, Any]] = []
    for fmt, raw_bytes in (images or []):
        content.append({"image": {"format": fmt, "source": {"bytes": raw_bytes}}})
    content.append({"text": user_text})

    def _call() -> dict[str, Any]:
        client = get_bedrock_client()
        return client.converse(
            modelId=model_id,
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": content}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 700},
        )

    sem = _get_semaphore()
    async with sem:
        try:
            resp = await asyncio.wait_for(
                asyncio.to_thread(_call),
                timeout=timeout_s or config.MODEL_TIMEOUT_SECONDS,
            )
            parts = resp.get("output", {}).get("message", {}).get("content", [])
            raw_txt = "".join(p.get("text", "") for p in parts if "text" in p)
            parsed = _extract_json(raw_txt)
            usage = resp.get("usage", {})
            in_tok = int(usage.get("inputTokens", 0))
            out_tok = int(usage.get("outputTokens", 0))
            return {
                "ok": True,
                "data": parsed,
                "model": f"bedrock:{model_id}",
                "tokens": in_tok + out_tok,
                "cost_inr": _compute_cost_inr(model_id, in_tok, out_tok),
            }
        except Exception as exc:
            return {"ok": False, "reason": str(exc), "model": f"bedrock:{model_id}"}
