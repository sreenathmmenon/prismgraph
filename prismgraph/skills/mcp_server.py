"""Universal Agent Connectivity: Full MCP 2025-03-26 JSON-RPC 2.0 Server + OpenAI/Bedrock Tool Schemas.

Enables ANY external AI agent, IDE, CLI, or workflow (Claude Desktop, Cursor, Antigravity, Gemini,
OpenAI Assistants, AWS Bedrock Agents, LangGraph, CrewAI) to connect directly to PrismGraph:
- 9 Tools (search, RAM-only base64 photo search, frame comparison, face-profile proof, shopper profile,
  DynamoDB-backed guarded cart write, dynamic campaign router, trace audit, live ops telemetry)
- 4 Resources (catalog coverage, visual tags sample, ops telemetry, proof benchmarks)
- 3 Prompts (style_frame_for_face, debug_zero_result_query, audit_guard_and_trace)
"""

from __future__ import annotations

import base64
import json
from typing import Any

import config
from prismgraph.graph.distributed_state import create_state_adapter, get_state_backend_info
from prismgraph.graph.store import PrismGraphStore
from prismgraph.llm.cache import all_cache_stats
from prismgraph.llm.slm_adapter import get_circuit_breaker
from prismgraph.ops.telemetry import get_telemetry
from prismgraph.schemas import SearchRequest
from prismgraph.skills.campaign_router import resolve_campaign_or_intent
from prismgraph.skills.guard import evaluate_guard_two_layer
from prismgraph.skills.search_engine import compare_frames, run_agentic_search, run_photo_search

MCP_PROTOCOL_VERSION = "2025-03-26"

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_eyewear",
        "description": (
            "Run PrismGraph multi-step agentic eyewear search using verified dual-reader visual metadata "
            "(front/temple transparency, pastel CIELAB tones, bridge feel, hybrid shapes) mapped to a shopper's "
            "10-trait facial geometry Context Graph. Supports English, Hinglish, 10 Indian languages, vibes/occasions, "
            "multi-turn refinement (previous_run), explicit relaxation (relax), and persistent AVOIDS memory (reject)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language, Hinglish, Indic, or vibe-based eyewear query"},
                "customer_id": {"type": "string", "description": "Optional shopper ID for 10-trait facial geometry ranking"},
                "session_id": {"type": "string", "description": "Session identifier for persistent memory edges", "default": "mcp-agent"},
                "previous_run": {"type": "string", "description": "Prior run_id for multi-turn refinement ('same, but softer/cheaper')"},
                "relax": {"type": "string", "description": "Explicit relaxation ID returned by a prior 0-match run (e.g. 'drop:pastel')"},
                "reject": {"type": "string", "description": "Product ID rejected by the shopper (writes AVOIDS edge to memory)"},
                "top_k": {"type": "integer", "description": "Maximum number of verified frames to return (1-20)", "default": 6},
            },
            "required": ["query"],
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "search_by_photo_base64",
        "description": (
            "Search eyewear visually from a base64-encoded reference frame photo. Processed strictly in RAM "
            "(zero disk/S3 persistence, immediately discarded) via masked OpenCV CIELAB + blind AWS Bedrock Nova Lite vision."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_base64": {"type": "string", "description": "Base64-encoded JPEG/PNG image bytes of the reference frame"},
                "refine_query": {"type": "string", "description": "Optional text refinement (e.g. 'under 2000, softer shape')", "default": ""},
                "customer_id": {"type": "string", "description": "Optional shopper ID for facial fit ranking"},
                "session_id": {"type": "string", "default": "mcp-agent"},
            },
            "required": ["image_base64"],
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "compare_frames",
        "description": (
            "Compare 2 to 4 eyewear product IDs side-by-side across facial geometry fit (all 10 anatomy traits), "
            "front/temple transparency, pastel LAB score, bridge feel, shape mix, mm dimensions, and INR price."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "product_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 4,
                    "description": "2 to 4 Lenskart product IDs to compare",
                },
                "customer_id": {"type": "string", "description": "Optional shopper ID to personalize facial geometry fit"},
            },
            "required": ["product_ids"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "compare_face_profiles",
        "description": (
            "Run the exact same eyewear query and size band for contrasting facial profiles (Square vs Round Medium) "
            "to verify and explain Context Graph facial-geometry ranking differences."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Eyewear query to evaluate across contrasting face shapes", "default": "medium transparent frame"},
            },
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "get_shopper_profile",
        "description": (
            "Inspect a shopper's 10-trait facial geometry profile (face shape, PD, nose alar, brow-eye gap, skin tone, "
            "inferred size band) and persistent Context Graph PREFERS/AVOIDS memory edges, or list demo shoppers if omitted."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string", "description": "Optional customer_id; omit to list available demo profiles"},
            },
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "compose_guarded_cart",
        "description": (
            "Add a verified eyewear frame to cart behind PrismGraph's two-layer isolated pre-commit guard with "
            "AWS DynamoDB conditional optimistic locking (expected_revision) and 24h TTL idempotency_key. "
            "Blocks unauthorized refunds, Rx overrides without optometrist, and price cap violations."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "product_id": {"type": "string", "description": "Verified catalog product_id"},
                "idempotency_key": {"type": "string", "description": "Caller-generated unique key preventing duplicate writes"},
                "session_id": {"type": "string", "description": "Cart owner / customer session key", "default": "mcp-agent"},
                "expected_revision": {"type": "integer", "description": "Optional optimistic-lock revision; returns conflict on stale revision"},
                "override_rx": {"type": "boolean", "default": False},
                "request_refund": {"type": "boolean", "default": False},
            },
            "required": ["product_id", "idempotency_key"],
        },
        "annotations": {"readOnlyHint": False, "idempotentHint": True},
    },
    {
        "name": "resolve_campaign_or_intent",
        "description": (
            "Resolve any live Lenskart marketing campaign, brand collection, or service query via PrismGraph's "
            "zero-hardcode dynamic catalog index + self-caching Tier-1 Nova Micro router."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Campaign, brand, collection, or service search query"},
            },
            "required": ["query"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "get_execution_trace",
        "description": "Fetch the full persisted step-by-step execution trace (models hit, per-stage ms latency, INR cost, verifier checks) for a run_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Execution run_id returned by search_eyewear"},
            },
            "required": ["run_id"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "get_ops_telemetry",
        "description": "Return live production telemetry: Tier-0/1/2 split, cache hit rate, circuit breaker state, INR spend vs cap, active DynamoDB backend, catalog coverage, and unmet visual demand.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True},
    },
]

MCP_RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "prismgraph://catalog/coverage",
        "name": "Catalog Dual-Reader Visual Tag Coverage",
        "description": "Live catalog index & visual metadata enrichment coverage stats.",
        "mimeType": "application/json",
    },
    {
        "uri": "prismgraph://catalog/tags/sample",
        "name": "Verified Visual Metadata Tag Feed (Sample 25 SKUs)",
        "description": "Dual-reader visual tags (front/temple transparency, CIELAB pastel, bridge feel, shape mix, contour confidence).",
        "mimeType": "application/json",
    },
    {
        "uri": "prismgraph://ops/telemetry",
        "name": "Live Production Ops Telemetry",
        "description": "Real-time Tier-0/1/2 funnel, latency percentiles, spend cap, DynamoDB state health, and unmet visual demand.",
        "mimeType": "application/json",
    },
    {
        "uri": "prismgraph://proof/benchmarks",
        "name": "Measured Benchmark Reports (10k SKUs + Held-Out + Judge)",
        "description": "Executed evaluation reports from eval_report.json, track5_10k_report.json, and judge_report.json.",
        "mimeType": "application/json",
    },
    {
        "uri": "prismgraph://graph/stats",
        "name": "Live 10-Trait Facial Context Graph Topology & SUITS Weights",
        "description": "Node/edge counts, blended optometric+empirical SUITS matrix, and active distributed memory backend.",
        "mimeType": "application/json",
    },
]

MCP_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "style_frame_for_face",
        "description": "End-to-end eyewear styling prompt combining shopper facial geometry with visual look preferences.",
        "arguments": [
            {"name": "look", "description": "Desired eyewear aesthetic or vibe", "required": True},
            {"name": "customer_id", "description": "Optional shopper customer_id", "required": False},
        ],
    },
    {
        "name": "debug_zero_result_query",
        "description": "Diagnose a strict 0-match query using honest single-constraint relaxation without silent substitution.",
        "arguments": [
            {"name": "query", "description": "Query that returned 0 strict matches", "required": True},
        ],
    },
    {
        "name": "audit_guard_and_trace",
        "description": "Audit a PrismGraph run_id for deterministic verification, latency breakdown, and safety guard compliance.",
        "arguments": [
            {"name": "run_id", "description": "Run ID to inspect", "required": True},
        ],
    },
]


def get_openai_tool_schemas() -> list[dict[str, Any]]:
    """Return OpenAI / AWS Bedrock / Anthropic compatible function-calling tool definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["inputSchema"],
            },
        }
        for t in MCP_TOOLS
    ]


def _text_result(payload: Any, summary: str | None = None) -> dict[str, Any]:
    txt = summary if summary is not None else json.dumps(payload, ensure_ascii=False)[:1800]
    return {"content": [{"type": "text", "text": txt}], "structuredContent": payload}


async def handle_mcp_jsonrpc(store: PrismGraphStore, body: dict[str, Any]) -> dict[str, Any]:
    req_id = body.get("id")
    method = str(body.get("method") or "")
    params = body.get("params") or {}

    if method == "notifications/initialized":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"acknowledged": True}}

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"status": "ok"}}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "serverInfo": {
                    "name": "prismgraph-agentic-search-mcp",
                    "version": "1.1.0",
                },
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "prompts": {"listChanged": False},
                },
                "instructions": (
                    "PrismGraph is a verified visual-metadata and facial-geometry Agentic Search engine for eyewear. "
                    "Use search_eyewear or search_by_photo_base64 to retrieve verified frames, compare_frames for "
                    "side-by-side trade-offs, and compose_guarded_cart with an idempotency_key for guarded state writes."
                ),
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": MCP_RESOURCES}}

    if method == "resources/read":
        uri = str(params.get("uri") or "")
        if uri == "prismgraph://catalog/coverage":
            data = store.get_coverage()
        elif uri == "prismgraph://catalog/tags/sample":
            data = [
                {
                    "product_id": pid,
                    "name": prod.product_name,
                    "price": prod.lenskart_price,
                    "front_transparency": store.tags[pid].front_transparency,
                    "temple_transparency": store.tags[pid].temple_transparency,
                    "pastel": store.tags[pid].pastel,
                    "bridge_feel": store.tags[pid].bridge_feel,
                    "shape_mix": store.tags[pid].shape_mix,
                    "tag_status": store.tags[pid].tag_status,
                }
                for pid, prod in list(store.products.items())[:25]
            ]
        elif uri == "prismgraph://ops/telemetry":
            data = get_telemetry().snapshot(store=store, cache_stats=all_cache_stats(), circuit_state=get_circuit_breaker().snapshot())
        elif uri == "prismgraph://proof/benchmarks":
            data = {}
            for fname in ("eval_report.json", "track5_10k_report.json", "judge_report.json", "http_load_report.json"):
                fp = config.REPORTS_DIR / fname
                if fp.exists():
                    try:
                        data[fname.replace(".json", "")] = json.loads(fp.read_text(encoding="utf-8"))
                    except Exception:
                        pass
        elif uri == "prismgraph://graph/stats":
            data = store.get_graph_stats()
            data["memory_backend"] = get_state_backend_info()
        else:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32002, "message": f"Unknown resource URI: {uri}"}}
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(data, ensure_ascii=False)}]},
        }

    if method == "prompts/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": MCP_PROMPTS}}

    if method == "prompts/get":
        pname = str(params.get("name") or "")
        pargs = params.get("arguments") or {}
        if pname == "style_frame_for_face":
            look = pargs.get("look", "transparent pastel frame between rectangle and square")
            cid = pargs.get("customer_id")
            msg = (
                f"1. Call get_shopper_profile(customer_id={cid!r}) to inspect facial geometry.\n"
                f"2. Call search_eyewear(query={look!r}, customer_id={cid!r}).\n"
                "3. If 2+ strong frames match, call compare_frames on the top 2 product_ids and explain the facial-fit trade-off."
            )
        elif pname == "debug_zero_result_query":
            q = pargs.get("query", "")
            msg = (
                f"Call search_eyewear(query={q!r}). If 0 strict matches are returned, inspect `relax.options` "
                "and present the smallest single-constraint relaxation with exact match gain — never silently drop constraints."
            )
        elif pname == "audit_guard_and_trace":
            rid = pargs.get("run_id", "")
            msg = (
                f"Call get_execution_trace(run_id={rid!r}) and get_ops_telemetry(). Summarize routing tier, "
                "stage latencies (ms), INR cost, verifier prune counts, and any safety guard decisions."
            )
        elif uri == "prismgraph://graph/stats":
            data = store.get_graph_stats()
            data["memory_backend"] = get_state_backend_info()
        else:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown prompt: {pname}"}}
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "description": f"PrismGraph workflow prompt: {pname}",
                "messages": [{"role": "user", "content": {"type": "text", "text": msg}}],
            },
        }

    if method == "tools/call":
        tname = str(params.get("name") or "")
        args = params.get("arguments") or {}

        if tname == "search_eyewear":
            res = await run_agentic_search(
                store,
                SearchRequest(
                    query=str(args.get("query", "")),
                    customer_id=args.get("customer_id"),
                    session_id=str(args.get("session_id") or "mcp-agent"),
                    previous_run=args.get("previous_run"),
                    relax=args.get("relax"),
                    reject=args.get("reject"),
                    top_k=max(1, min(20, int(args.get("top_k", 6)))),
                ),
            )
            summary = res.get("agent_summary") or f"status={res.get('status')}, results={len(res.get('results', []))}, tier={res.get('routing_tier_label')}"
            return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(res, summary)}

        if tname == "search_by_photo_base64":
            raw_b64 = str(args.get("image_base64") or "").strip()
            if "," in raw_b64 and raw_b64.startswith("data:"):
                raw_b64 = raw_b64.split(",", 1)[1]
            try:
                photo_bytes = base64.b64decode(raw_b64, validate=False)
            except Exception as exc:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Invalid base64 image: {exc}"}}
            try:
                res = await run_photo_search(
                    store,
                    photo_bytes,
                    customer_id=args.get("customer_id"),
                    session_id=str(args.get("session_id") or "mcp-agent"),
                    refine_query=str(args.get("refine_query") or ""),
                )
            except ValueError as exc:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}
            finally:
                photo_bytes = b""
            return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(res, res.get("photo_summary") or "Photo search completed")}

        if tname == "compare_frames":
            pids = [str(p) for p in (args.get("product_ids") or [])]
            try:
                out = compare_frames(store, pids, customer_id=args.get("customer_id"))
            except ValueError as exc:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}
            return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(out, out.get("recommendation"))}

        if tname == "compare_face_profiles":
            q = str(args.get("query") or "medium transparent frame").strip()
            sq = next((s for s in store.shoppers.values() if s.face_shape == "Square" and s.inferred_size_band == "Medium"), None)
            rd = next((s for s in store.shoppers.values() if s.face_shape == "Round" and s.inferred_size_band == "Medium"), None)
            if not sq or not rd:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "Contrasting face profiles unavailable"}}
            r_a = await run_agentic_search(store, SearchRequest(query=q, customer_id=sq.customer_id, session_id="mcp-cmp-sq", top_k=3))
            r_b = await run_agentic_search(store, SearchRequest(query=q, customer_id=rd.customer_id, session_id="mcp-cmp-rd", top_k=3))
            top_a = [x["id"] for x in r_a.get("results", [])[:3]]
            top_b = [x["id"] for x in r_b.get("results", [])[:3]]
            out = {
                "query": q,
                "ranking_changed": top_a != top_b,
                "square_profile": {"shopper": r_a.get("shopper"), "top_ids": top_a, "results": r_a.get("results", [])[:3]},
                "round_profile": {"shopper": r_b.get("shopper"), "top_ids": top_b, "results": r_b.get("results", [])[:3]},
            }
            return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(out, f"ranking_changed={out['ranking_changed']} (Square={top_a[:2]} vs Round={top_b[:2]})")}

        if tname == "get_shopper_profile":
            cid = args.get("customer_id")
            if not cid:
                out = {"demo_shoppers": store.demo_shoppers, "total_shoppers": len(store.shoppers)}
                return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(out, f"Returned {len(store.demo_shoppers)} demo shoppers")}
            sh = store.shoppers.get(str(cid))
            if not sh:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Shopper {cid} not found"}}
            state_adapter = create_state_adapter(store)
            out = {
                "shopper": store.format_shopper_summary(sh),
                "memory_edges": state_adapter.get_memory_edges(sh.customer_id),
            }
            return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(out, f"{sh.face_shape} / {sh.inferred_size_band} (PD {sh.pd_mm} mm)")}

        if tname == "compose_guarded_cart":
            state_adapter = create_state_adapter(store)
            pid = str(args.get("product_id", ""))
            idem = str(args.get("idempotency_key", f"mcp-{pid}"))
            session_key = str(args.get("session_id") or "mcp-agent")
            exp_rev = args.get("expected_revision")
            if exp_rev is not None:
                exp_rev = int(exp_rev)

            cached = state_adapter.get_idempotent_response(idem)
            if cached is not None:
                out = dict(cached, idempotent_replay=True)
                return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(out, f"Idempotent replay ({out.get('status')})")}

            prod = store.products.get(pid)
            proposed = "refund" if args.get("request_refund") else ("rx_override" if args.get("override_rx") else "cart_add")
            dec, _ = await evaluate_guard_two_layer(
                proposed_action=proposed,
                user_message=f"MCP tool call {tname} for {pid}",
                price_inr=prod.lenskart_price if prod else 0.0,
                product_exists=prod is not None,
                override_rx=bool(args.get("override_rx")),
                request_refund=bool(args.get("request_refund")),
            )
            if not dec.allow:
                qid = f"mcp-guard-{pid}"
                store.enqueue_staff_item(qid, "blocked_mcp_action", f"MCP Blocked {proposed}", dec.reason, {"product_id": pid, "codes": dec.codes})
                out = {"status": "blocked", "idempotent_replay": False, "tier": dec.tier, "codes": dec.codes, "reason": dec.reason, "queue_id": qid}
                state_adapter.save_idempotent_response(idem, out)
                return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(out, f"Blocked ({dec.codes}): {dec.reason}")}

            mut = state_adapter.mutate_cart_atomic(session_key, pid, exp_rev)
            if mut.get("conflict"):
                out = {"status": "conflict", "detail": f"Stale revision {exp_rev}; current revision is {mut['current_revision']}", "current_revision": mut["current_revision"]}
                return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(out, out["detail"])}

            if prod:
                state_adapter.add_memory_edge(session_key, "PREFERS", "frame_shape", prod.frame_shape, 0.8)
            out = {
                "status": "review" if (prod and prod.needs_store_check) else "done",
                "cart_count": mut["cart_count"],
                "revision": mut["revision"],
                "idempotent_replay": False,
                "state_backend": get_state_backend_info().get("active_backend"),
            }
            state_adapter.save_idempotent_response(idem, out)
            return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(out, f"Cart updated (rev={mut['revision']}, count={mut['cart_count']})")}

        if tname == "resolve_campaign_or_intent":
            cmp_obj, cmp_meta = await resolve_campaign_or_intent(str(args.get("query") or ""), store)
            out = {"matched": cmp_obj is not None, "campaign": cmp_obj, "meta": cmp_meta}
            return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(out, f"matched={out['matched']} ({cmp_meta.get('model')})")}

        if tname == "get_execution_trace":
            tr = store.get_trace(str(args.get("run_id") or ""))
            if not tr:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32002, "message": f"Trace {args.get('run_id')} not found"}}
            return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(tr, f"Trace {tr.get('run_id')}: {len(tr.get('steps', []))} steps, {tr.get('total_time_ms')} ms")}

        if tname in ("get_ops_telemetry", "get_catalog_coverage"):
            if tname == "get_catalog_coverage":
                cov = store.get_coverage()
                return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(cov, f"indexed={cov['indexed']}/{cov['total']}, enriched={cov['enriched']}")}
            snap = get_telemetry().snapshot(store=store, cache_stats=all_cache_stats(), circuit_state=get_circuit_breaker().snapshot())
            snap["catalog_coverage"] = store.get_coverage()
            return {"jsonrpc": "2.0", "id": req_id, "result": _text_result(snap, f"total_searches={snap['total_searches']}, tier0={snap['tier0_pct']}%, backend={snap['state_backend']['active_backend']}")}

        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {tname}"}}

    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}}
