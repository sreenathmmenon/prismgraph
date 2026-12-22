"""Central configuration & hard runtime limits for PrismGraph."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Load ~/.config/prismgraph/env if present (keys NEVER live in git repo)
_PG_ENV = Path.home() / ".config" / "prismgraph" / "env"
if _PG_ENV.exists():
    for _line in _PG_ENV.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line.startswith("export ") and "=" in _line:
            _k, _v = _line[7:].split("=", 1)
            _k = _k.strip()
            _v = _v.strip().strip("'").strip('"')
            if _k and _k not in os.environ:
                os.environ[_k] = _v

load_dotenv(override=False)

ROOT_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = Path(
    os.environ.get("PRISM_RUNTIME_DIR", str(Path.home() / ".config" / "prismgraph" / "runtime"))
)
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DATA_CSV = Path(
    os.environ.get(
        "PRISM_DATA_CSV",
        str(Path.home() / ".config" / "prismgraph" / "data" / "catalog.csv"),
    )
)

DB_PATH = Path(os.environ.get("PRISM_DB_PATH", str(RUNTIME_DIR / "prismgraph.sqlite")))
IMAGE_CACHE_DIR = Path(os.environ.get("PRISM_IMAGE_CACHE", str(RUNTIME_DIR / "image_cache")))
TRACE_DIR = Path(os.environ.get("PRISM_TRACE_DIR", str(RUNTIME_DIR / "traces")))
REPORTS_DIR = Path(os.environ.get("PRISM_REPORTS_DIR", str(RUNTIME_DIR / "reports")))

for _d in (IMAGE_CACHE_DIR, TRACE_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Hard Runtime Limits & Budgets (enforced in code)
HOST = os.environ.get("PRISM_HOST", "0.0.0.0")
PORT = int(os.environ.get("PRISM_PORT", "8005"))

MAX_REQUEST_LATENCY_MS = float(os.environ.get("PRISM_MAX_LATENCY_MS", "2500"))
MAX_REQUEST_COST_INR = float(os.environ.get("PRISM_MAX_COST_INR", "0.50"))
MAX_TOKENS_PER_REQUEST = int(os.environ.get("PRISM_MAX_TOKENS", "4000"))
MAX_AGENT_RETRIES = 2
TOP_K_DEFAULT = 10

# Concurrency controls (9 concurrency rules)
PROVIDER_MAX_IN_FLIGHT = int(os.environ.get("PRISM_MAX_IN_FLIGHT", "12"))
MODEL_TIMEOUT_SECONDS = float(os.environ.get("PRISM_MODEL_TIMEOUT_S", "12.0"))
DB_TIMEOUT_SECONDS = float(os.environ.get("PRISM_DB_TIMEOUT_S", "5.0"))
REQUEST_TIMEOUT_SECONDS = float(os.environ.get("PRISM_REQUEST_TIMEOUT_S", "20.0"))

# Guard policy caps
MAX_AUTO_CART_PRICE_INR = float(os.environ.get("PRISM_MAX_AUTO_CART_INR", "10000.0"))
AGREEMENT_AUTO_PUBLISH_THRESHOLD = 0.72
SCHEMA_VERSION = "tags-v1.0"

# Model routing (AWS Bedrock us-east-1 primary; OpenAI/Anthropic fallback; code before models)
AWS_REGION = os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", "us-east-1"))
AWS_ACCESS_KEY_ID = os.environ.get("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
AWS_SESSION_TOKEN = os.environ.get("AWS_SESSION_TOKEN", "")
LLM_PROVIDER = os.environ.get("PRISM_LLM_PROVIDER", "bedrock")

BEDROCK_VISION_MODEL = os.environ.get("PRISM_BEDROCK_VISION_MODEL", "us.amazon.nova-lite-v1:0")
BEDROCK_GUARD_MODEL = os.environ.get("PRISM_BEDROCK_GUARD_MODEL", "us.amazon.nova-micro-v1:0")
BEDROCK_JUDGE_MODEL = os.environ.get("PRISM_BEDROCK_JUDGE_MODEL", "us.amazon.nova-lite-v1:0")

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
SMALL_MODEL = os.environ.get("PRISM_SMALL_MODEL", "gpt-4o-mini")
VISION_MODEL = os.environ.get("PRISM_VISION_MODEL", "gpt-4o-mini")
GUARD_MODEL = os.environ.get("PRISM_GUARD_MODEL", "gpt-4o-mini")
JUDGE_MODEL = os.environ.get("PRISM_JUDGE_MODEL", "claude-3-5-haiku-latest")

# Published unit rates (INR per 1M tokens, conservative 86 INR/USD)
USD_TO_INR = 86.0
MODEL_PRICING_INR_PER_1M = {
    "us.amazon.nova-micro-v1:0": {"input": 0.035 * USD_TO_INR, "output": 0.14 * USD_TO_INR},
    "us.amazon.nova-lite-v1:0": {"input": 0.06 * USD_TO_INR, "output": 0.24 * USD_TO_INR},
    "us.anthropic.claude-3-5-haiku-20241022-v1:0": {"input": 0.80 * USD_TO_INR, "output": 4.00 * USD_TO_INR},
    "gpt-4o-mini": {"input": 0.15 * USD_TO_INR, "output": 0.60 * USD_TO_INR},
    "gpt-4o": {"input": 2.50 * USD_TO_INR, "output": 10.00 * USD_TO_INR},
    "claude-3-5-haiku-latest": {"input": 0.80 * USD_TO_INR, "output": 4.00 * USD_TO_INR},
    "deterministic": {"input": 0.0, "output": 0.0},
}

# Default optical blank-size assumptions (flagged explicitly in API/UI when catalog dims are missing)
ASSUMED_LENS_BLANK_MM_STANDARD = 65.0
ASSUMED_LENS_BLANK_MM_LARGE = 70.0
ASSUMED_BLANK_MARGIN_MM = 2.0
