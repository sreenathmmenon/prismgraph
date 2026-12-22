# PrismGraph — Production Release Status (`STATUS.md`)

**Release:** `v2.0.0` · **Reference Cloud Architecture:** AWS Lambda Container (`us-east-1`) + Bedrock (`Nova Micro` / `Nova Lite`) + DynamoDB (`prismgraph-state`) + Encrypted Private S3  
**Permanent Live Hosting:** [`https://prismgraph-production.up.railway.app/`](https://prismgraph-production.up.railway.app/) (Portable Docker Container on Railway + Private S3-Compatible Bucket)

## Component & Verification Matrix

| Subsystem | Status | Verified Production Evidence |
|---|---|---|
| **3-Tier Agentic Routing Funnel** | LIVE | Tier-0 zero-LLM fast path (`1.41 ms` p50 / `3.56 ms` p95 on 10k SKUs, `₹0.00`) → Tier-1 small fast LLM behind `CircuitBreaker` (unseen global scripts, campaigns, unstructured vibes; self-cached to `~6–12 ms / ₹0.00`) → Tier-2 RAM-only Vision (`₹0.0026/img`). |
| **Dual-Reader Visual Metadata** | LIVE | Masked 4-zone OpenCV CIELAB (lens/glare masked, front vs. temple transparency separated, rimless `< 0.45` routed to `/staff.html`) + blind `temp=0` VLM reader + `POST /api/v1/catalog/events/sku-upserted` + `GET /api/v1/catalog/tags`. |
| **10-Trait Facial Context Graph** | LIVE | NetworkX DiGraph (`75%` optometric + `25%` empirical order lift) + `GET /api/v1/graph/stats` & `/graph/shopper/{id}` + distributed DynamoDB / SQLite WAL `PREFERS`/`AVOIDS` memory + `99.6%+` context compression. |
| **Two-Layer Guard & Concurrency** | LIVE | L1 deterministic policy (`0 ms`, EN + multilingual injection safe) + L2 isolated guard model; conditional `409 Conflict` lock & 24h TTL idempotency (`4/4` HTTP concurrency checks PASS, `317.6 req/s` loadbed). |
| **Universal Agent Connectivity** | LIVE | **MCP `2025-03-26`** (`9` tools, `5` resources, `3` prompts at `/mcp`), **A2A Card** (`/.well-known/agent.json`), `/.well-known/mcp.json`, `/llms.txt`, `/api/v1/tools/openai`, SSE `/api/v1/search/stream`, OpenAPI `/docs`, **4 Chrome WebMCP tools**. |
| **Benchmarks, Tests & Audits** | VERIFIED | **`72/72`** pytest · **`95.7%`** Hit@10 / **`0.917`** MRR on 10,000 SKUs / 993 queries (`100.0%` mm fit alignment) · **`100.0%`** held-out (vs `25%` keyword / `33.3%` filtered embed) · **`97.5%`** calibrated Bedrock judge · **`16/16`** 10-language suite · **`make audit` PASS**. |
| **Observability & IaC** | LIVE | Interactive Architecture & Live Query Flow (`/architecture.html`), Staff Ops & 6-Stage Self-Healing (`/staff.html`), S3 Execution Traces (`/trace.html`), OpenTelemetry `/api/v1/ops/otel-spans`, SAM template (`infra/template.yaml`). |
