# PrismGraph — Visual-Metadata & Facial-Geometry Agentic Search Engine

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![AWS Cloud](https://img.shields.io/badge/AWS-Lambda%20%7C%20Bedrock%20%7C%20DynamoDB%20%7C%20S3-FF9900?logo=amazonaws&logoColor=white)](https://aws.amazon.com/)
[![Railway Live](https://img.shields.io/badge/Railway-Live%20Production-0B0D0E?logo=railway&logoColor=white)](https://prismgraph-production.up.railway.app/)
[![MCP 2025-03-26](https://img.shields.io/badge/MCP-2025--03--26-6D28D9)](https://modelcontextprotocol.io/)
[![Tests](https://img.shields.io/badge/Tests-72%2F72%20Passing-10B981)](#verification--quickstart)
[![10k Hit@10](https://img.shields.io/badge/10k%20SKU%20Hit%4010-95.7%25%20(1.41ms)-2563EB)](#verified-benchmarks--comparative-evaluations)

**PrismGraph** is a production-grade, standalone **Agentic Eyewear Search Engine** that combines a unified **pre-filtered bitmask + BM25F + RRF hybrid retriever**, **universal residual-token multilingual routing** (zero dialect or region hardcoding — seamlessly supports any world script or Romanized code-mixing across South Asia, Japan, Middle East, Southeast Asia, Europe, and English), **4-zone optical & visual metadata** (front rim, temples/tips, bridge, sunglasses/power lenses + steepest-meridian Rx physics), a **10-trait facial-geometry Context Graph** with `SAME_MOLD_VARIANT` edges, an **autonomous 6-stage post-deploy self-healing repair agent**, and a **two-layer isolated pre-commit safety guard** backed by AWS DynamoDB conditional locking.

### Run on Any New Catalog Dataset in One Command

```bash
./run_on_new_data.sh /path/to/catalog.csv          # Supports .csv, .xlsx, or .zip (runs audit + evals)
./run_on_new_data.sh /path/to/catalog.csv --serve  # Runs audit + evals + starts live UI on :8005
```

It is engineered as a **universal search platform** serving end users (web, mobile, voice, photo, 10 Indian languages), storefronts (REST & SSE), browser agents (**Chrome WebMCP**), and autonomous AI agents/IDEs (**MCP `2025-03-26`**, **A2A Agent Card**, **`/llms.txt`**, and **OpenAI/Bedrock tool schemas**) from a single stateless AWS cloud runtime.

---

## Live Production Endpoints (`AWS Reference Architecture → Live on Railway`)

> **Multi-Cloud Portability (`AWS → Railway`):** PrismGraph was architected and verified end-to-end on **AWS** (`Lambda Container` + `Bedrock Nova Micro/Lite` + `DynamoDB` + `Private S3` + `SAM/CodeBuild` in `us-east-1`), and is hosted permanently on **Railway** (portable Docker container + private S3-compatible Railway Bucket in `sin` via `PRISM_S3_*` + pluggable SLM adapter) with zero code lock-in.

| Surface | Live URL (Railway) | Purpose |
|---|---|---|
| **Storefront UI** | [`https://prismgraph-production.up.railway.app/`](https://prismgraph-production.up.railway.app/) | Editorial `Shop \| Proof` UI, live execution route strip, global multilingual search, RAM-only photo upload, 2-face compare |
| **Interactive Architecture** | [`/architecture.html`](https://prismgraph-production.up.railway.app/architecture.html) | Animated 5-flow runtime diagram, live query → diagram path highlighter & side-by-side keyword vs. PrismGraph lab |
| **Benchmarks & Economics** | [`/proof.html`](https://prismgraph-production.up.railway.app/proof.html) | Executed 10k-SKU benchmark, 60-SKU Wilson-CI trait eval, 3-system held-out eval, calibrated judge, HTTP loadbed & FinOps |
| **Staff Ops & Self-Healing** | [`/staff.html`](https://prismgraph-production.up.railway.app/staff.html) | 6-stage autonomous self-healing (`0 → N` + 1-click rollback), rimless/guard review queue, live flows & regression replay |
| **Execution Traces** | [`/trace.html`](https://prismgraph-production.up.railway.app/trace.html) | S3-mirrored stage timelines (models hit, per-stage `ms`, INR cost, verifier prune counts) |
| **OpenAPI 3.1 Docs** | [`/docs`](https://prismgraph-production.up.railway.app/docs) | Interactive Swagger specification for all `/api/v1/*` endpoints |
| **MCP `2025-03-26`** | `POST /mcp` · [`/.well-known/mcp.json`](https://prismgraph-production.up.railway.app/.well-known/mcp.json) | Streamable HTTP JSON-RPC 2.0 (`9` tools · `5` resources · `3` prompts) |
| **A2A & LLM Discovery** | [`/.well-known/agent.json`](https://prismgraph-production.up.railway.app/.well-known/agent.json) · [`/llms.txt`](https://prismgraph-production.up.railway.app/llms.txt) · [`/api/v1/tools/openai`](https://prismgraph-production.up.railway.app/api/v1/tools/openai) | Auto-discovery for A2A orchestrators, Claude, ChatGPT, Gemini, Cursor, LangGraph & CrewAI |

---

## System Architecture

![PrismGraph Production Agentic Search Architecture](docs/architecture.png)

### End-to-End Request & Safety Flow

```mermaid
sequenceDiagram
    autonumber
    participant Client as Shopper / Storefront / AI Agent (MCP · A2A · WebMCP)
    participant Router as Tier-0 Fast Path (Cache · Campaign · Parser · Index)
    participant Tier1 as Tier-1 Bedrock Nova Micro (Self-Caching · CircuitBreaker)
    participant Vision as Tier-2 OpenCV CIELAB + Bedrock Nova Lite (RAM-Only)
    participant Graph as 10-Trait Facial Context Graph + Code Verifier
    participant Guard as Two-Layer Pre-Commit Guard (L1 Policy + L2 Isolated LLM)
    participant State as AWS DynamoDB (prismgraph-state) + Private S3 Traces

    Client->>Router: Query (Text / Indic / Vibe / Photo / Refinement / Cart Action)
    alt 85–98% Structured & Cached Queries
        Router->>Graph: Tier-0 Deterministic Intent (1.4–14 ms · ₹0.00)
    else Unseen Indic Script / Unseen Campaign / Unstructured Vibe
        Router->>Tier1: Escalate Once Behind CircuitBreaker
        Tier1-->>Router: Structured Plan (Self-Cached to Tier-0 → ~9 ms on Repeat)
        Router->>Graph: Enriched Visual Constraints
    else Uploaded / Base64 Reference Photo
        Client->>Vision: Raw Image Bytes (Strictly in RAM · Zero Disk Write)
        Vision->>Graph: Masked CIELAB + Blind Nova Lite Tags (Buffer Discarded)
    end
    Graph->>Graph: FaceShape→SUITS→ShapeMix + Distributed Memory + Strict Must-Have Verifier
    alt 0 Strict Matches
        Graph-->>Client: Honest 0 Results + Minimal 1-Constraint Relaxations (+Exact Gain)
    else Verified Results
        Graph->>State: Mirror Execution Trace to Encrypted S3 + Record OTel Span
        Graph-->>Client: Verified Frames + Why-Path + agent_summary + follow_ups + next_actions
    end
    opt Guarded Cart / Preference Write
        Client->>Guard: Action + Idempotency-Key + expected_revision
        Guard->>State: Conditional DynamoDB Write (200 / Replay / 409 Conflict) + PREFERS Edge
    end
```

---

## Core Architectural Pillars

### 1. Three-Tier Latency & Cost Funnel (Code First — Never Calls a Big LLM)
- **Tier-0 · Zero-LLM Fast Path (`~85–98%` of traffic · `1.37–14 ms` · `₹0.00`):** LRU+TTL cache (with drop-in `RedisCacheAdapter`), auto-indexed dynamic campaign/collection router, deterministic English/Hinglish/typo intent parser, inverted index, 10-trait facial Context Graph, inline deterministic code verifier, and Layer-1 policy engine.
- **Tier-1 · Small Fast LLM with Self-Caching (`~12%` unseen · `₹0.0008–0.0032` 1st hit → `₹0.00` repeat):** **AWS Bedrock `us.amazon.nova-micro-v1:0`** behind a `CircuitBreaker` and pluggable SLM adapter (`PRISM_LLM_PROVIDER=bedrock | vllm | openai`). Handles first-time native Indic scripts (10 Indian languages), unseen marketing campaigns/events, unstructured aesthetic/vibe/persona queries (`"old money minimalist intellectual look for coding"`), and isolated Layer-2 write guards — automatically caching resolved plans into Tier-0 (`~9 ms`, `₹0.00` on repeat hits).
- **Tier-2 · RAM-Only Dual-Reader Vision (`~3%` · `₹0.0026/image`):** Masked OpenCV CIELAB pixel analysis + blind `temperature=0` **AWS Bedrock `us.amazon.nova-lite-v1:0`** for uploaded/camera/base64 reference photos (discarded immediately from RAM with zero disk or S3 persistence) and offline catalog enrichment.

### 2. Dual-Reader Visual Metadata & Governance Gate
Catalog text rarely captures visual nuances shoppers actually ask for (*"transparent pastel frame between rectangle and square"*, *"black front with transparent temples"*, *"keyhole bridge"*). PrismGraph extracts and cross-checks visual metadata with two independent readers:
- **Masked OpenCV CIELAB Reader (`prismgraph/enrichment/pixel_reader.py`):** Masks white studio backgrounds, lens interiors, and specular glare before computing CIELAB lightness/chroma; measures `front_transparency` and `temple_transparency` independently; preserves aspect ratio during contour normalization and flags low-confidence contours (`contour_confidence < 0.45`, e.g., rimless frames).
- **Blind VLM Reader (`prismgraph/enrichment/vlm_reader.py`):** Evaluates frame photos at `temperature=0` with **zero catalog-name leakage** to eliminate confirmation bias, and surfaces any embedded image text as untrusted data for the security guard.
- **Event-Driven Ingestion & Governance (`POST /api/v1/catalog/events/sku-upserted`):** High-agreement SKUs publish automatically to the catalog index & visual tag feed (`GET /api/v1/catalog/tags`); disputed or low-confidence rimless SKUs route to the human review queue (`/staff.html`) instead of guessing.

### 3. 10-Trait Facial-Geometry Context Graph & Distributed Memory
Built in [`prismgraph/graph/store.py`](prismgraph/graph/store.py) + [`prismgraph/graph/distributed_state.py`](prismgraph/graph/distributed_state.py):
- **Topology (`GET /api/v1/graph/stats`, `GET /api/v1/graph/shopper/{customer_id}`):** Directed knowledge graph (`NetworkX DiGraph`) linking `FaceFeature`, `ShapeMix`, `Bridge`, and `Product` nodes across 10 real facial anatomy traits (face shape, inferred size band, pupillary distance `pd_mm`, nose alar/length, brow-eye gap, canthal tilt, face proportion, philtrum, facial hair, skin tone) plus optical prescription prudence.
- **Empirical + Optometric Edge Weights:** `FaceFeature ──SUITS──▶ ShapeMix` blends **75% optometric geometry priors + 25% empirical purchase lift** learned from `10,471` historical shopper orders.
- **Distributed Multi-Replica Memory:** `PREFERS` (cart saves) and `AVOIDS` (frame rejections) edges persist atomically in **AWS DynamoDB (`prismgraph-state`, `PK=MEM#{customer_id}`)** across stateless Lambda containers (`SQLite WAL` locally).
- **Context Compression:** Traversing the relevant graph neighborhood uses `~122–420` tokens vs. `109,765` raw catalog tokens (**`99.6–99.9%` token reduction**).

### 4. Inline Code Verifier, Honest Relaxation & Two-Layer Safety Guard
- **Deterministic Code Verifier (`check_must_haves`):** Asserts every hard constraint against verified tags and catalog rows (`0` invented products). Rows missing catalog millimeter dimensions are never fabricated and are explicitly flagged `needs_store_check=true`.
- **Zero Silent Relaxation:** When `0` frames satisfy all must-haves simultaneously, PrismGraph refuses silent substitutions and computes the smallest single-constraint relaxations with exact match gains.
- **Two-Layer Isolated Pre-Commit Guard (`prismgraph/skills/guard.py`):**
  - **Layer 1 (`0 ms`, deterministic):** Fails closed on unauthorized refunds, prescription overrides without an optometrist, catalog mutations, price caps (`₹10,000`), and English + Indic prompt/image-text injections.
  - **Layer 2 (isolated AWS Bedrock `Nova Micro`):** Evaluates state-mutating actions with strict action-permission enforcement and escalates blocked actions to `/staff.html`.
- **Distributed Concurrency Safety:** Cart writes enforce caller `Idempotency-Key` deduplication (24h TTL) and atomic `expected_revision` optimistic locking (`409 Conflict`) via AWS DynamoDB `ConditionExpression`.

---

## Universal Connectivity (Humans, Storefronts, Browsers & AI Agents)

| Consumer Type | Protocol / Endpoint | Capabilities |
|---|---|---|
| **End Users (Web / Mobile)** | `/` · `/api/v1/search` · `/api/v1/search/photo` · `/api/v1/compare-frames` | Natural language, Hinglish, 10 Indian languages, vibes, photo upload, multi-turn refinement, side-by-side frame compare |
| **Streaming UIs** | `POST /api/v1/search/stream` | Server-Sent Events (SSE) streaming live trace steps followed by verified results |
| **MCP Agents (Claude, Cursor, Antigravity, IDEs)** | `POST /mcp` · `GET /.well-known/mcp.json` | Full **MCP `2025-03-26`**: `9` tools (incl. `search_by_photo_base64`, `compare_frames`, DynamoDB `compose_guarded_cart`), `5` resources (`prismgraph://graph/stats`, `coverage`, `tags`, `telemetry`, `benchmarks`), `3` workflow prompts |
| **A2A & Multi-Agent Orchestrators** | `GET /.well-known/agent.json` · `GET /llms.txt` | Standard Agent-to-Agent discovery card + `llmstxt.org` index |
| **OpenAI / Bedrock / Anthropic SDKs** | `GET /api/v1/tools/openai` | Drop-in JSON function-calling tool schema array (`9` tools) |
| **Browser Agents (Chrome WebMCP)** | `navigator.modelContext` (`static/js/store.js`) | `4` feature-detected live browser tools (`search_eyewear`, `compare_faces`, `compare_frames`, `guarded_cart_add`) |
| **Catalog & Merchandising Pipelines** | `POST /api/v1/catalog/events/sku-upserted` · `GET /api/v1/catalog/tags` | Event-driven Dual-Reader governance gate + JSONL / `partialUpdateObjects` visual tag export |

<details>
<summary><strong>Quick Connect: MCP Client Configuration (Claude Desktop / Cursor / Antigravity)</strong></summary>

```json
{
  "mcpServers": {
    "prismgraph": {
      "url": "https://prismgraph-production.up.railway.app/mcp",
      "transport": "http"
    }
  }
}
```
</details>

---

## Verified Benchmarks & Comparative Evaluations

All metrics below are directly executed and saved to JSON reports rendered live on [`/proof.html`](https://prismgraph-production.up.railway.app/proof.html) (zero fabricated numbers).

### 1. Large-Catalog Retrieval & Facial-Fit Audit (`10,000` SKUs · `993` Queries)
Evaluated across `10,000` real eyewear & sunglass SKUs (`7,000` eyeglasses + `3,000` sunglasses) and `993` search queries (`675,884` ground-truth pairs) using the **exact same unified `IndexedHybridRetriever` that powers live search**, running **`100%` Tier-0 Zero-LLM (`₹0.00`)** at **`1.41 ms` p50 / `3.56 ms` p95**:

| Query Split | Queries | Hit@10 | Precision@10 | MRR@10 |
|---|---:|---:|---:|---:|
| **Overall (All 993 Queries)** | **993** | **95.7%** | **0.826** | **0.917** |
| `combined` (Multi-Attribute Visual) | 109 | **98.2%** | 0.806 | **0.950** |
| `real` (Production Search Logs) | 482 | **96.7%** | 0.862 | **0.935** |
| `hinglish` (Romanized Hindi-English) | 72 | **95.8%** | 0.831 | **0.922** |
| `face_paired` (Facial Width + Geometry) | 106 | **95.3%** | 0.842 | **0.927** |
| `plain_language` (Conversational Visual) | 88 | **94.3%** | 0.773 | **0.892** |
| `reference_photo` (Visual Delta / `"Like This, But..."`) | 91 | **93.4%** | 0.753 | **0.864** |
| `typo` (Misspelled Queries) | 45 | 86.7% | 0.776 | 0.837 |

- **Customer-to-Frame Millimeter Alignment (`1,054` audited frames across `106` face-paired shoppers):** **`100.0%`** within `[shopper_fit_min_mm, shopper_fit_max_mm]`, **`98.8%`** gender-aligned.
- **By Visual Query Type:** `style_vibe` **100.0%**, `bridge_nose` **100.0%**, `transparency` **98.8%**, `shape_nuance` **96.4%**, `size_weight` **94.8%** (`0.771` P@10), `finish` **93.6%**, `face_fit` **92.5%** (`0.853` P@10), `colour_tone` **92.3%**.

### 1b. Honest 60-SKU Stratified Per-Trait Eval (Wilson 95% CIs & Published Warts)
Audited across `60` stratified SKUs (`evals/honest_trait_eval.py`, seed `42` — overall **`410/420` (`97.6%`)**, Wilson 95% CI **`[95.7%, 98.7%]`**):

| Visual Trait | Right / Total | Accuracy | Precision | Recall | Wilson 95% CI |
|---|---:|---:|---:|---:|---:|
| Front Transparency | 59 / 60 | 98.3% | 91.7% | 100.0% | `[91.1%, 99.7%]` |
| Temple Transparency | 60 / 60 | 100.0% | 100.0% | 100.0% | `[94.0%, 100.0%]` |
| Pastel & Soft Hue | 60 / 60 | 100.0% | 100.0% | 100.0% | `[94.0%, 100.0%]` |
| Bridge Feel | 60 / 60 | 100.0% | 100.0% | 100.0% | `[94.0%, 100.0%]` |
| Hybrid Shape Mix | 58 / 60 | 96.7% | 100.0% | 96.7% | `[88.6%, 99.1%]` |
| Rim Thickness | 60 / 60 | 100.0% | 100.0% | 100.0% | `[94.0%, 100.0%]` |
| **Color Undertone *(known weakness)*** | **53 / 60** | **88.3%** | **89.9%** | **90.6%** | **`[77.8%, 94.2%]`** |

### 1c. Honest 6.5M Searches/Day FinOps Crossover (Cloud Bedrock vs. VPC vLLM)
At **6.5M searches/day (`195M/month`, `450` peak QPS, `4×` sale bursts)** with `95%` Tier-0 / Redis hit rate, only **`9.75M` calls/month** reach Tier-1:

| Deployment Architecture | Tier-1 Calls / Mo | Latency | Est. Monthly Cost | Verdict |
|---|---:|---|---:|---|
| Frontier LLM on every query | 195M | `>1,500 ms` | `₹4–8 Cr/mo` | Unviable |
| **PrismGraph 3-Tier · Cloud Serverless (`Bedrock Nova Micro`)** | **9.75M (5%)** | **`3.6 ms` overall** | **`~₹26,000/mo` (`$300`)** | **4× cheaper at ≥95% Tier-0** |
| **PrismGraph 3-Tier · VPC `vLLM` (`2× g6.xlarge L4` HA + Bedrock burst)** | **35M+ or strict VPC** | **`~100 ms` Tier-1 (`ap-south-1`)** | **`~₹1.0L/mo` fixed** | **Wins >35M calls/mo or India VPC residency** |
| Offline Batch VLM Tagging (`Spot L4 · Qwen2.5-VL-7B + OpenCV`) | 10k–100k SKUs | Async offline | `~₹1,200 / 10k SKUs` | Zero online latency; full data sovereignty |

### 2. Fair 3-System Held-Out Visual Evaluation (`12` Untouched Queries · Identical Hard Filters)

| System | Pass Rate | Must-Have Fidelity | Precision@10 | Invented SKUs | No-Match Honesty |
|---|---:|---:|---:|---:|---:|
| Keyword Baseline | 25.0% | 56.7% | 0.567 | 0 | 50.0% |
| Filtered Embedding *(Identical Hard Filters)* | 33.3% | 54.2% | 0.542 | 0 | 100.0% |
| **PrismGraph (Dual-Reader + Context Graph + Verifier)** | **100.0%** | **100.0%** | **1.000** | **0** | **100.0%** |

- **Tune (`49`) / Held-Out (`12`) / Stress (`6`) / Blockers:** `100.0%` / `100.0%` / `100.0%` / **`0` blockers** (`1.65 ms` p50 / `13.45 ms` p95).
- **Calibrated Binary Judge (`bedrock:us.amazon.nova-lite-v1:0`, `20` hand-labelled cases):** **`97.5%`** human agreement (`₹0.1508` total run cost).
- **10-Language Indian Suite (`scripts/check_multilingual.py`):** **`16 / 16 PASSED`** (English, Hinglish, Hindi, Kannada, Tamil, Telugu, Malayalam, Bengali, Marathi, Gujarati, Punjabi + Hindi dirty Rx `ask` + Hindi poisoned refund `blocked`).
- **Automated Unit, Contract, Guard, Infra, Self-Heal & Global Multilingual Suite (`make test`):** **`72 / 72 PASSED`** (including `tests/test_search_v2.py`, `tests/test_infra_v2.py`, and `tests/test_self_heal.py`).

### 3. Real HTTP Concurrency Loadbed, Index Scale & 100M-Search Economics
- **Real HTTP Load (`make loadbed` — 70% search / 15% refine / 10% cart / 5% stress):** `1` client `161.0 req/s` (`5.09 ms` p50) · `50` clients **`317.6 req/s`** (`2.0x` scaling, `100%` ok) · `200` clients `100%` ok.
- **Concurrency Correctness (`4 / 4 PASS`):** `50×` parallel duplicate idempotency keys (`1` fresh / `49` replays / `0` conflicts); `20×` racing revision-0 writes (`1` wins / `19` refused `409 Conflict`); `40×` parallel poisoned/refund writes (`40/40` blocked); `20×` concurrent same-session searches (`20/20` answered).
- **Index Scaling (`make scale`):** `757` (`0.017 ms`) → `10k` (`0.028 ms`, `0.42 MB`) → **`100k` SKUs (`0.482 ms` p95, `4.2 MB` RAM)**.
- **Unit Economics (100M Annual Searches):** `₹170` one-time visual tagging (10k SKUs) · `₹0.020/search` blended · `₹0.20 Cr` annual AI compute vs. **`₹26.25 Cr`** modeled incremental contribution margin at `+0.35%` conversion lift (`131×` ROI).

---

## Multi-Cloud Production Stack (`AWS Reference → Railway Live`) & Enterprise Adapters

| Layer | AWS Reference Stack (`us-east-1` · Verified) | Live Permanent Hosting (`Railway`) | Built & Unit-Tested Enterprise Swap |
|---|---|---|---|
| **Compute & Streaming** | Containerized **AWS Lambda** (`2048 MB`, Lambda Web Adapter `RESPONSE_STREAM`) via CodeBuild → ECR | Portable **Docker Container on Railway** (`uvicorn` on dynamic `$PORT`, zero AWS-only extensions) | Parameterized SAM/CloudFormation stack (`infra/template.yaml`) + automated CI test/audit gate |
| **Models & Resilience** | **AWS Bedrock** (`Nova Micro` + `Nova Lite`) via least-privilege IAM Role + `CircuitBreaker` + `₹150` cap | Pluggable `slm_adapter` (`PRISM_LLM_PROVIDER=openai` / `bedrock` / `vllm`) behind the same `CircuitBreaker` | Self-hosted VPC **`vLLM` SLM** (`PRISM_DEPLOYMENT_MODE=onprem_first \| onprem_only`) |
| **Caching** | Thread-safe in-process LRU+TTL (`campaigns`, `semantic_planner`) | Thread-safe LRU+TTL self-caching Tier-1 → Tier-0 (~6–12 ms repeat) | **`RedisCacheAdapter`** (`PRISM_REDIS_URL` in `prismgraph/llm/cache.py`) |
| **Distributed State & Memory** | **AWS DynamoDB (`prismgraph-state`, `PAY_PER_REQUEST`)** — conditional `409` cart lock, 24h TTL idempotency & Context Graph `PREFERS`/`AVOIDS` memory | **SQLite WAL** atomic optimistic lock + deduplicated Context Graph memory | DynamoDB Global Tables / Amazon Neptune for 10M+ graph scale |
| **Storage & Traces** | **Private AES256 Amazon S3** (cold-start catalog/report hydration + cross-container trace mirror) | **Private Railway S3-Compatible Bucket (`sin`)** via isolated `PRISM_S3_*` env credentials | BigQuery / ClickHouse / Datadog via **`/api/v1/ops/otel-spans`** |

---

## Known Limits & Engineering Guardrails
- **Missing Catalog Dimensions:** In the 757-SKU starter dataset, `517 / 757` SKUs omit bridge/lens mm measurements. PrismGraph never fabricates dimensions and explicitly marks `needs_store_check=true`.
- **Rimless Contours:** Rimless frames produce `contour_confidence < 0.45` and route to `/staff.html` for catalog reviewer sign-off rather than guessing shape geometry.
- **CDN Server-Side Access:** Public product image hosts protected by WAF/CDN bot rules render in browser `<img>` tags while returning HTTP `403` to server-side batch fetchers; uploaded, webcam, and base64 reference photos run full masked OpenCV + Bedrock `Nova Lite` strictly in RAM with zero disk persistence.

---

## Verification & Quickstart

```bash
# 1. Start local server on http://localhost:8005 (works on any schema-compatible catalog CSV)
./run.sh --serve /path/to/catalog.csv

# 2. Run full automated verification (35 tests + 67-case eval + tag audit + load + 100k scale)
./run.sh --eval /path/to/catalog.csv

# 3. Run real HTTP concurrency loadbed (1 / 50 / 200 clients + 4 concurrency correctness checks)
make loadbed

# 4. Run 10,000-SKU / 993-query benchmark & security hygiene audit
.venv/bin/python -m evals.eval_10k_benchmark
make audit
```

> **Security Hygiene:** Credentials are loaded exclusively via AWS IAM Execution Role or local environment variables. No secrets, customer PII, or raw datasets are stored in this repository or container image.
