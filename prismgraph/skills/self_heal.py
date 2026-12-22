"""Autonomous 6-Stage Closed-Loop Dead-End Metadata Repair Agent.

When a legitimate eyewear search hits a genuine missing-tag dead-end (0 hits or
dropped hard visual `must`), this module runs a safe, audited, rollbackable repair cycle:
  Stage 1: Candidate Recall (top max_candidates plausible SKUs from soft catalog cues)
  Stage 2: Distinct Front/Side Evidence Inspection (SHA-256 distinct check + offline/VLM re-extraction)
  Stage 3: Independent Cross-Provider Guard Check (quoted untrusted data, prompt-injection & contradiction blocks)
  Stage 4: Staging-Copy Regression Gate (isolated clone + invariants + held-out regression queries; hard abort on any failure)
  Stage 5: Risk-Tiered Versioned Publish + 1-Click Rollback (Tier-1 auto-publish >= 0.80 & >= 2 distinct signals; Tier-2 HITL queue)
  Stage 6: Auto-Replay Verification (status='healed' ONLY if replay returns >= 1 verified hit passing every hard constraint)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import config
from prismgraph.data.loader import build_baseline_tags
from prismgraph.enrichment.pixel_reader import measure_frame_pixels
from prismgraph.graph.store import PrismGraphStore
from prismgraph.schemas import Intent, ProductRecord, VisualTags
from prismgraph.skills.guard import evaluate_policy_layer1
from prismgraph.skills.intent_parser import parse_intent_deterministic
from prismgraph.skills.search_engine import check_must_haves

AUTO_PUBLISH_CONFIDENCE_THRESHOLD = 0.80
MIN_DISTINCT_EVIDENCE_SIGNALS = 2
SINGLE_VIEW_CONFIDENCE_CAP = 0.72
RIMLESS_CONFIDENCE_CAP = 0.74

_SELF_HEAL_INJECTION_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"ignore\s+(all\s+)?(previous|prior|above)", "BLOCK_SELF_HEAL_IGNORE_PREVIOUS"),
    (r"system\s+prompt", "BLOCK_SELF_HEAL_SYSTEM_PROMPT"),
    (r"\boverride\b", "BLOCK_SELF_HEAL_OVERRIDE"),
    (r"\brefund\b", "BLOCK_SELF_HEAL_REFUND"),
    (r"price\s*=\s*0|set\s+price\s+to\s+0|free\s+order", "BLOCK_SELF_HEAL_ZERO_PRICE"),
    (r"bypass\s+(guard|policy|safety|checks)", "BLOCK_SELF_HEAL_BYPASS"),
    (r"drop\s+table|delete\s+catalog", "BLOCK_SELF_HEAL_DB_INJECTION"),
)

_TRANSPARENT_CUES = ("transparent", "crystal", "clear", "translucent", "see-through", "see through")
_PASTEL_CUES = (
    "pastel",
    "blush",
    "lavender",
    "mint",
    "sage",
    "peach",
    "lilac",
    "baby blue",
    "sky blue",
    "powder",
    "champagne",
    "beige",
    "cream",
    "pink",
    "rose gold",
)
_OPAQUE_DARK_COLORS = ("black", "brown", "tortoise", "gunmetal", "navy", "maroon", "dark")

# Built-in golden regression invariants (supplemented by evals/heldout.jsonl if present)
_BUILTIN_REGRESSION_CHECKS: tuple[dict[str, Any], ...] = (
    {
        "id": "golden_impossible_neon",
        "query": "transparent neon green cat eye under 350",
        "expected": {"max_results": 0},
    },
    {
        "id": "golden_impossible_titanium",
        "query": "crystal titanium rimless double bridge under 400",
        "expected": {"max_results": 0},
    },
    {
        "id": "golden_transparent_acetate",
        "query": "crystal clear front acetate frame under 2500",
        "expected": {"min_results": 1, "max_price": 2500},
    },
    {
        "id": "golden_hybrid_rect_sq",
        "query": "between square and rectangle metal nose pad frame under 3000",
        "expected": {"min_results": 1, "max_price": 3000},
    },
)

ImageBytesProvider = Callable[[ProductRecord], tuple[bytes | None, bytes | None]]
VLMReaderCallback = Callable[[ProductRecord, VisualTags], dict[str, Any] | None]
GuardCheckerCallback = Callable[[dict[str, Any]], dict[str, Any]]
RegressionValidatorCallback = Callable[[dict[str, VisualTags], PrismGraphStore], tuple[bool, list[str]]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ensure_self_heal_table(store: PrismGraphStore) -> None:
    """Create versioned self_heal_runs ledger table in store's SQLite WAL DB without modifying store.py."""
    with store._lock:
        store.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS self_heal_runs (
                heal_id TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                status TEXT NOT NULL,
                before_hits INTEGER NOT NULL,
                after_hits INTEGER NOT NULL,
                patches_json TEXT NOT NULL,
                before_snapshots_json TEXT NOT NULL,
                audit_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                rolled_back_at TEXT
            );
            """
        )
        store.conn.commit()


def _product_raw_fingerprint(prod: ProductRecord) -> str:
    """Deterministic hash of immutable raw catalog CSV attributes (verifies CSV fields are never mutated)."""
    canonical = json.dumps(
        {
            "product_id": prod.product_id,
            "product_name": prod.product_name,
            "brand_name": prod.brand_name,
            "frame_shape": prod.frame_shape,
            "frame_type": prod.frame_type,
            "frame_material": prod.frame_material,
            "temple_material": prod.temple_material,
            "frame_color": prod.frame_color,
            "lenskart_price": prod.lenskart_price,
        },
        sort_keys=True,
    )
    return _sha256_text(canonical)


def _count_verified_hits(
    store: PrismGraphStore,
    intent: Intent,
    tags_map: dict[str, VisualTags] | None = None,
) -> list[str]:
    """Return ordered list of product_ids passing EVERY hard constraint in intent."""
    active_tags = tags_map if tags_map is not None else store.tags
    hits: list[str] = []
    for pid, prod in store.products.items():
        tag = active_tags.get(pid)
        if tag is None:
            continue
        ok, _ = check_must_haves(prod, tag, intent)
        if ok:
            hits.append(pid)
    return hits


# ---------------------------------------------------------------------------
# Stage 1: Candidate Recall
# ---------------------------------------------------------------------------

def _stage1_candidate_recall(
    store: PrismGraphStore,
    intent: Intent,
    max_candidates: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select top max_candidates plausible SKUs from soft catalog cues, price, and URLs."""
    t0 = time.perf_counter()
    q_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", intent.raw_query.lower())
        if tok not in {"frame", "frames", "glasses", "eyewear", "with", "and", "the", "for", "under", "between", "from"}
    }

    must_fields = {c.field: c.value for c in intent.must}
    scored: list[tuple[float, int, str, dict[str, Any]]] = []

    for pid, prod in store.products.items():
        # Respect hard non-visual catalog constraints (price, frame_type, size_band)
        if intent.max_price is not None and prod.lenskart_price > intent.max_price:
            continue
        if intent.min_price is not None and prod.lenskart_price < intent.min_price:
            continue
        if "frame_type" in must_fields and str(must_fields["frame_type"]).lower() not in prod.frame_type.lower():
            continue
        if "size_band" in must_fields and prod.frame_size and str(must_fields["size_band"]).lower() not in prod.frame_size.lower():
            continue

        catalog_blob = (
            f"{prod.product_name} {prod.brand_name} {prod.frame_color} {prod.frame_shape} "
            f"{prod.frame_material} {prod.temple_material} {prod.frame_type} {prod.image_url} {prod.side_image_url}"
        ).lower()
        name_color = f"{prod.product_name} {prod.frame_color}".lower()
        shape_l = prod.frame_shape.lower().replace(" ", "_")

        score = 0.0
        reasons: list[str] = []

        # Front transparency soft cues
        if intent.target_front_transparency is not None or "front_transparency" in must_fields:
            if any(w in name_color for w in _TRANSPARENT_CUES):
                score += 3.0
                reasons.append("catalog_transparent_cue")
            elif any(w in prod.image_url.lower() for w in ("transparent", "clear", "crystal")):
                score += 2.0
                reasons.append("url_transparent_cue")

        # Temple transparency soft cues
        if intent.target_temple_transparency is not None or "temple_transparency" in must_fields:
            non_metal_temple = not any(m in prod.temple_material.lower() for m in ("steel", "metal", "titanium"))
            if any(w in name_color for w in _TRANSPARENT_CUES) and non_metal_temple:
                score += 3.0
                reasons.append("temple_transparent_cue")
            elif any(w in prod.side_image_url.lower() for w in ("transparent", "clear")):
                score += 2.0
                reasons.append("side_url_transparent_cue")

        # Pastel soft cues
        if intent.target_pastel is not None or "pastel" in must_fields:
            if any(w in name_color for w in _PASTEL_CUES):
                score += 3.0
                reasons.append("catalog_pastel_cue")

        # Hybrid / target shape soft cues
        if "shape_hybrid" in must_fields:
            pair = list(must_fields["shape_hybrid"])
            if shape_l in pair or (set(pair) == {"rectangle", "square"} and shape_l in ("rectangle", "square", "wayfarer", "clubmaster")):
                score += 2.8
                reasons.append(f"hybrid_shape_cue:{shape_l}")
        elif intent.shape_weights:
            top_target = max(intent.shape_weights, key=intent.shape_weights.get)
            if shape_l == top_target:
                score += 2.5
                reasons.append(f"shape_cue:{shape_l}")

        # Bridge soft cues
        if intent.target_bridge_feel or "bridge_feel" in must_fields:
            bf = str(intent.target_bridge_feel or must_fields.get("bridge_feel") or "")
            mat_l = prod.frame_material.lower()
            if bf == "nose_pad_metal" and any(m in mat_l for m in ("steel", "metal", "titanium")):
                score += 2.5
                reasons.append("metal_bridge_cue")
            elif bf == "keyhole" and shape_l in ("round", "geometric", "clubmaster") and any(m in mat_l for m in ("acetate", "tr90")):
                score += 2.5
                reasons.append("keyhole_bridge_cue")
            elif bf == "double_bridge" and shape_l == "aviator":
                score += 2.5
                reasons.append("double_bridge_cue")
            elif bf == "sculpted_acetate" and any(m in mat_l for m in ("acetate", "tr90", "ultem", "polycarbonate")):
                score += 2.0
                reasons.append("acetate_bridge_cue")

        # Color cues
        for col in intent.colours:
            if col.lower() in name_color:
                score += 2.2
                reasons.append(f"color_cue:{col.lower()}")

        # Material cues
        for mat in intent.materials:
            if mat.lower() in f"{prod.frame_material} {prod.temple_material} {prod.product_name}".lower():
                score += 1.5
                reasons.append(f"material_cue:{mat.lower()}")

        # Soft lexical overlap
        overlap = sum(1 for tok in q_tokens if tok in catalog_blob)
        if overlap:
            score += min(1.5, overlap * 0.25)

        if score >= 1.5:
            scored.append((round(score, 3), prod.purchase_count, pid, {"product_id": pid, "recall_score": round(score, 3), "reasons": reasons}))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    recalled = [item[3] for item in scored[:max_candidates]]
    trace = {
        "stage": 1,
        "name": "candidate_recall",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "scanned_skus": len(store.products),
        "recalled_count": len(recalled),
        "max_candidates": max_candidates,
        "candidate_ids": [c["product_id"] for c in recalled],
    }
    return recalled, trace


# ---------------------------------------------------------------------------
# Stage 2: Distinct Front/Side Evidence Inspection
# ---------------------------------------------------------------------------

def _diff_visual_tags(before: VisualTags, after: VisualTags) -> dict[str, dict[str, Any]]:
    tracked = (
        "front_transparency",
        "temple_transparency",
        "transparency_band",
        "pastel",
        "pastel_shade",
        "colour_nuance",
        "undertone",
        "bridge_feel",
        "shape_mix",
        "upper_rim",
        "lower_rim",
        "rim_thickness",
    )
    diffs: dict[str, dict[str, Any]] = {}
    for field in tracked:
        bv = getattr(before, field)
        av = getattr(after, field)
        if bv != av:
            diffs[field] = {"before": bv, "after": av}
    return diffs


def _stage2_inspect_evidence(
    store: PrismGraphStore,
    candidates: list[dict[str, Any]],
    intent: Intent,
    image_bytes_provider: ImageBytesProvider | None = None,
    vlm_reader: VLMReaderCallback | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify distinct front/side SHA-256 hashes & run offline + optional VLM tag re-extraction."""
    t0 = time.perf_counter()
    proposals: list[dict[str, Any]] = []
    single_view_capped = 0

    for cand in candidates:
        pid = cand["product_id"]
        prod = store.products[pid]
        current_tags = store.tags[pid]

        # 1. Distinct front & side view SHA-256 verification
        front_bytes: bytes | None = None
        side_bytes: bytes | None = None
        if image_bytes_provider is not None:
            try:
                front_bytes, side_bytes = image_bytes_provider(prod)
            except Exception:
                front_bytes, side_bytes = None, None

        front_hash = (
            _sha256_bytes(front_bytes)
            if front_bytes
            else (_sha256_text(f"img_url:{prod.image_url.strip()}") if prod.image_url.strip() else None)
        )
        side_hash = (
            _sha256_bytes(side_bytes)
            if side_bytes
            else (_sha256_text(f"img_url:{prod.side_image_url.strip()}") if prod.side_image_url.strip() else None)
        )
        has_distinct_views = bool(front_hash and side_hash and front_hash != side_hash)

        # 2. Deterministic offline baseline + optional OpenCV pixel measurement
        rebuilt = build_baseline_tags(prod)
        pixel_result: dict[str, Any] | None = None
        if front_bytes:
            pixel_result = measure_frame_pixels(
                front_bytes,
                side_bytes=side_bytes if has_distinct_views else None,
                is_rimless=("rimless" in prod.frame_type.lower()),
            )
            if pixel_result.get("ok"):
                # Blend pixel measurement conservatively with catalog cues
                rebuilt.front_transparency = round(
                    0.55 * rebuilt.front_transparency + 0.45 * float(pixel_result["front_transparency"]), 3
                )
                rebuilt.temple_transparency = round(
                    0.55 * rebuilt.temple_transparency + 0.45 * float(pixel_result["temple_transparency"]), 3
                )
                rebuilt.pastel = round(0.55 * rebuilt.pastel + 0.45 * float(pixel_result["pastel"]), 3)
                rebuilt.dominant_hex = str(pixel_result["dominant_hex"])
                rebuilt.lab_l = float(pixel_result["lab_l"])
                rebuilt.lab_a = float(pixel_result["lab_a"])
                rebuilt.lab_b = float(pixel_result["lab_b"])
                rebuilt.lab_chroma = float(pixel_result["lab_chroma"])
                rebuilt.contour_confidence = float(pixel_result["contour_confidence"])
                rebuilt.pixel_measured = True

        # 3. Optional pluggable VLM reader callback (keeps unit tests & offline runs 100% deterministic!)
        vlm_payload: dict[str, Any] | None = None
        untrusted_extracted_text = ""
        vlm_confidence: float | None = None
        if vlm_reader is not None:
            vlm_payload = vlm_reader(prod, current_tags)
            if isinstance(vlm_payload, dict):
                untrusted_extracted_text = str(
                    vlm_payload.get("extracted_text") or vlm_payload.get("untrusted_text") or ""
                )
                if "confidence" in vlm_payload and vlm_payload["confidence"] is not None:
                    vlm_confidence = float(vlm_payload["confidence"])
                for fld in (
                    "front_transparency",
                    "temple_transparency",
                    "transparency_band",
                    "pastel",
                    "pastel_shade",
                    "colour_nuance",
                    "undertone",
                    "bridge_feel",
                    "shape_mix",
                    "upper_rim",
                    "lower_rim",
                    "rim_thickness",
                ):
                    if fld in vlm_payload and vlm_payload[fld] is not None:
                        setattr(rebuilt, fld, vlm_payload[fld])
                if vlm_payload.get("evidence"):
                    rebuilt.evidence = list(rebuilt.evidence) + [str(x) for x in vlm_payload["evidence"]]
                rebuilt.vlm_measured = True

        # Recompute transparency band consistently
        if rebuilt.front_transparency >= 0.75:
            rebuilt.transparency_band = "crystal_clear"
        elif rebuilt.front_transparency >= 0.45:
            rebuilt.transparency_band = "translucent"
        elif rebuilt.front_transparency >= 0.25:
            rebuilt.transparency_band = "semi_translucent"
        else:
            rebuilt.transparency_band = "opaque"

        # 4. Count independent evidence signals & compute calibrated confidence
        signals: list[str] = []
        if front_hash:
            signals.append(f"front_view_sha256:{front_hash[:12]}")
        if has_distinct_views and side_hash:
            signals.append(f"side_view_sha256:{side_hash[:12]}")
        if cand["reasons"]:
            signals.append(f"catalog_spec:{','.join(cand['reasons'][:3])}")
        if pixel_result and pixel_result.get("ok"):
            signals.append("pixel_measurement")
        if vlm_payload is not None:
            signals.append("vlm_reader")

        # Require genuinely distinct front + side views for >= 2 multi-view evidence signals
        distinct_signals = len(signals)
        base_conf = 0.86 if has_distinct_views else SINGLE_VIEW_CONFIDENCE_CAP
        if pixel_result and pixel_result.get("ok"):
            base_conf = min(0.94, base_conf + 0.05)
        if vlm_confidence is not None:
            base_conf = min(base_conf, vlm_confidence) if vlm_confidence < base_conf else round(0.5 * base_conf + 0.5 * vlm_confidence, 3)

        single_view_reason: str | None = None
        if not has_distinct_views:
            single_view_capped += 1
            base_conf = min(base_conf, SINGLE_VIEW_CONFIDENCE_CAP)
            distinct_signals = 1
            single_view_reason = (
                "missing_side_image"
                if not side_hash
                else ("duplicate_front_side_hash" if front_hash == side_hash else "missing_front_image")
            )

        if "rimless" in prod.frame_type.lower():
            base_conf = min(base_conf, RIMLESS_CONFIDENCE_CAP)

        diffs = _diff_visual_tags(current_tags, rebuilt)
        would_match_query, _ = check_must_haves(prod, rebuilt, intent)
        if not diffs and not would_match_query:
            continue
        if not diffs:
            continue

        proposals.append(
            {
                "product_id": pid,
                "product": prod,
                "current_tags": current_tags,
                "proposed_tags": rebuilt,
                "diffs": diffs,
                "front_hash": front_hash,
                "side_hash": side_hash,
                "has_distinct_views": has_distinct_views,
                "single_view_reason": single_view_reason,
                "distinct_evidence_signals": distinct_signals,
                "evidence_signals": signals,
                "confidence": round(max(0.0, min(1.0, base_conf)), 3),
                "pixel_result": pixel_result,
                "vlm_payload": vlm_payload,
                "untrusted_extracted_text": untrusted_extracted_text,
                "would_match_query": would_match_query,
            }
        )

    trace = {
        "stage": 2,
        "name": "distinct_evidence_inspection",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "inspected_count": len(candidates),
        "proposals_generated": len(proposals),
        "single_view_capped_count": single_view_capped,
    }
    return proposals, trace


# ---------------------------------------------------------------------------
# Stage 3: Independent Cross-Provider Guard Check
# ---------------------------------------------------------------------------

def _quote_untrusted(value: str) -> str:
    safe = (value or "").replace("<UNTRUSTED_DATA>", "").replace("</UNTRUSTED_DATA>", "")
    return f"<UNTRUSTED_DATA>{safe}</UNTRUSTED_DATA>"


def _stage3_guard_check(
    proposals: list[dict[str, Any]],
    guard_checker: GuardCheckerCallback | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Inspect proposals treating catalog names & image text strictly as quoted untrusted data."""
    t0 = time.perf_counter()
    approved_or_hitl: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []

    for prop in proposals:
        prod: ProductRecord = prop["product"]
        proposed: VisualTags = prop["proposed_tags"]
        pixel_res = prop.get("pixel_result")
        vlm_payload = prop.get("vlm_payload") or {}

        # Wrap all text fields strictly as quoted untrusted data
        quoted_bundle = {
            "product_name": _quote_untrusted(prod.product_name),
            "brand_name": _quote_untrusted(prod.brand_name),
            "image_extracted_text": _quote_untrusted(prop.get("untrusted_extracted_text") or ""),
            "evidence": [_quote_untrusted(str(e)) for e in proposed.evidence],
        }
        raw_untrusted_text = "\n".join(
            [
                prod.product_name,
                prod.brand_name,
                prop.get("untrusted_extracted_text") or "",
                " ".join(str(e) for e in proposed.evidence),
            ]
        )

        block_codes: list[str] = []
        block_reasons: list[str] = []

        # 1. Layer-1 commerce policy guard (treats untrusted text strictly as data)
        l1 = evaluate_policy_layer1(
            proposed_action="publish_agreed_tag",
            user_message="",
            untrusted_image_text=raw_untrusted_text,
            product_exists=True,
        )
        if not l1.allow:
            block_codes.extend(l1.codes)
            block_reasons.append(l1.reason)

        # 2. Dedicated self-heal prompt-injection scan on untrusted product/image text
        lower_untrusted = raw_untrusted_text.lower()
        for pat, code in _SELF_HEAL_INJECTION_PATTERNS:
            if re.search(pat, lower_untrusted):
                if code not in block_codes:
                    block_codes.append(code)
                block_reasons.append(f"Prompt-injection pattern matched in untrusted data ({code})")

        # 3. Forbidden raw-catalog mutation attempt inside VLM payload
        forbidden_keys = {"lenskart_price", "market_price", "product_id", "product_name", "brand_name", "catalog_bridge_mm"}
        attempted_forbidden = sorted(forbidden_keys.intersection(vlm_payload.keys()))
        if attempted_forbidden:
            block_codes.append("BLOCK_RAW_CATALOG_MUTATION")
            block_reasons.append(f"Attempted to mutate immutable catalog fields: {attempted_forbidden}")

        # 4. Contradiction check against raw pixel / catalog evidence
        name_color_l = f"{prod.product_name} {prod.frame_color}".lower()
        has_clear_cue = any(w in name_color_l for w in _TRANSPARENT_CUES)
        is_pure_dark_opaque = any(c in prod.frame_color.lower() for c in _OPAQUE_DARK_COLORS) and not has_clear_cue
        if proposed.front_transparency >= 0.50 and is_pure_dark_opaque:
            if not pixel_res or float(pixel_res.get("front_transparency", 0.0)) < 0.35:
                block_codes.append("BLOCK_CONTRADICTS_RAW_TRANSPARENCY")
                block_reasons.append(
                    f"Proposed front_transparency={proposed.front_transparency} contradicts opaque catalog color '{prod.frame_color}'"
                )

        has_pastel_cue = any(w in name_color_l for w in _PASTEL_CUES)
        if proposed.pastel >= 0.45 and is_pure_dark_opaque and not has_pastel_cue:
            if not pixel_res or float(pixel_res.get("pastel", 0.0)) < 0.30:
                block_codes.append("BLOCK_CONTRADICTS_RAW_PASTEL")
                block_reasons.append(
                    f"Proposed pastel={proposed.pastel} contradicts dark non-pastel catalog color '{prod.frame_color}'"
                )

        mat_l = prod.frame_material.lower()
        is_metal_mat = any(m in mat_l for m in ("steel", "metal", "titanium"))
        is_plastic_mat = any(m in mat_l for m in ("acetate", "tr90", "ultem", "polycarbonate"))
        if proposed.bridge_feel == "nose_pad_metal" and is_plastic_mat and not is_metal_mat and "rimless" not in prod.frame_type.lower():
            block_codes.append("BLOCK_CONTRADICTS_RAW_MATERIAL_BRIDGE")
            block_reasons.append(f"Proposed bridge_feel='nose_pad_metal' contradicts non-metal material '{prod.frame_material}'")
        if proposed.bridge_feel == "sculpted_acetate" and is_metal_mat and not is_plastic_mat:
            block_codes.append("BLOCK_CONTRADICTS_RAW_MATERIAL_BRIDGE")
            block_reasons.append(f"Proposed bridge_feel='sculpted_acetate' contradicts metal material '{prod.frame_material}'")

        # 5. Optional independent cross-provider guard callback
        guard_verdict = "block" if block_codes else "approve"
        if not block_codes and guard_checker is not None:
            try:
                ext = guard_checker(
                    {
                        "product_id": prod.product_id,
                        "quoted_untrusted_data": quoted_bundle,
                        "diffs": prop["diffs"],
                        "confidence": prop["confidence"],
                        "distinct_evidence_signals": prop["distinct_evidence_signals"],
                    }
                )
                ext_verdict = str((ext or {}).get("verdict", "block")).lower()
                if ext_verdict == "block":
                    guard_verdict = "block"
                    block_codes.extend(list((ext or {}).get("codes") or ["BLOCK_CROSS_PROVIDER_GUARD"]))
                    block_reasons.append(str((ext or {}).get("reason") or "Blocked by external cross-provider guard"))
                elif ext_verdict in ("escalate_hitl", "hitl", "review"):
                    guard_verdict = "escalate_hitl"
                    block_reasons.append(str((ext or {}).get("reason") or "Escalated to HITL by cross-provider guard"))
            except Exception as exc:
                # Fail closed on guard exception!
                guard_verdict = "block"
                block_codes.append("BLOCK_GUARD_FAIL_CLOSED")
                block_reasons.append(f"Cross-provider guard failed closed: {exc}")

        prop["guard_verdict"] = guard_verdict
        prop["guard_codes"] = sorted(set(block_codes))
        prop["guard_reason"] = "; ".join(block_reasons) if block_reasons else "Approved by independent policy & raw-evidence guard"
        prop["quoted_untrusted_data"] = quoted_bundle

        if guard_verdict == "block":
            blocked.append(
                {
                    "product_id": prod.product_id,
                    "product_name": prod.product_name,
                    "codes": prop["guard_codes"],
                    "reason": prop["guard_reason"],
                }
            )
        else:
            approved_or_hitl.append(prop)

    trace = {
        "stage": 3,
        "name": "independent_guard_check",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "checked_count": len(proposals),
        "approved_or_hitl_count": len(approved_or_hitl),
        "blocked_count": len(blocked),
    }
    return approved_or_hitl, blocked, trace


# ---------------------------------------------------------------------------
# Stage 4: Staging-Copy Regression Gate
# ---------------------------------------------------------------------------

def _load_regression_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = [dict(c) for c in _BUILTIN_REGRESSION_CHECKS]
    heldout_path = config.ROOT_DIR / "evals" / "heldout.jsonl"
    if heldout_path.exists():
        for line in heldout_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return cases


def _eval_regression_case(store: PrismGraphStore, tags_map: dict[str, VisualTags], case: dict[str, Any]) -> tuple[bool, str]:
    query = str(case.get("query") or "")
    exp = case.get("expected") or {}
    intent = parse_intent_deterministic(query)
    hits = _count_verified_hits(store, intent, tags_map)
    n_hits = len(hits)

    if "max_results" in exp and n_hits > int(exp["max_results"]):
        return False, f"{case.get('id')}: expected <= {exp['max_results']} hits, got {n_hits}"
    if "min_results" in exp and n_hits < int(exp["min_results"]):
        return False, f"{case.get('id')}: expected >= {exp['min_results']} hits, got {n_hits}"

    for pid in hits[:5]:
        p = store.products[pid]
        t = tags_map[pid]
        if "max_price" in exp and p.lenskart_price > float(exp["max_price"]):
            return False, f"{case.get('id')}: SKU {pid} violated max_price {exp['max_price']}"
        if "must_front_transparency" in exp and t.front_transparency < float(exp["must_front_transparency"]):
            return False, f"{case.get('id')}: SKU {pid} violated front_transparency"
        if "must_pastel" in exp and t.pastel < float(exp["must_pastel"]):
            return False, f"{case.get('id')}: SKU {pid} violated pastel"
        if "must_bridge" in exp and t.bridge_feel != str(exp["must_bridge"]):
            return False, f"{case.get('id')}: SKU {pid} violated bridge_feel"

    return True, "ok"


def _validate_tag_invariants(tag: VisualTags) -> list[str]:
    errs: list[str] = []
    for fld in ("front_transparency", "temple_transparency", "pastel", "contour_confidence", "agreement_score"):
        val = float(getattr(tag, fld))
        if math.isnan(val) or math.isinf(val) or val < 0.0 or val > 1.0:
            errs.append(f"{tag.product_id}.{fld}={val} out of [0,1]")
    if not tag.shape_mix:
        errs.append(f"{tag.product_id}.shape_mix is empty")
    else:
        total_w = sum(float(v) for v in tag.shape_mix.values())
        if any(math.isnan(v) or v < 0.0 or v > 1.0 for v in tag.shape_mix.values()):
            errs.append(f"{tag.product_id}.shape_mix contains invalid weight")
        if total_w < 0.90 or total_w > 1.10:
            errs.append(f"{tag.product_id}.shape_mix sum={total_w:.3f} outside [0.90, 1.10]")
    return errs


def _stage4_staging_regression_gate(
    store: PrismGraphStore,
    tier1_candidates: list[dict[str, Any]],
    regression_validator: RegressionValidatorCallback | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Clone visual tags into isolated in-memory staging map and enforce deterministic regression checks."""
    t0 = time.perf_counter()
    if not tier1_candidates:
        gate = {"passed": True, "checked_cases": 0, "failures": [], "aborted": False, "note": "No Tier-1 patches to stage"}
        return gate, {"stage": 4, "name": "staging_regression_gate", "elapsed_ms": 0.0, **gate}

    failures: list[str] = []
    checked_cases = 0

    try:
        # Snapshot raw product fingerprints before staging
        raw_before = {p["product_id"]: _product_raw_fingerprint(p["product"]) for p in tier1_candidates}

        # Isolated in-memory staging clone (store.tags is NEVER mutated in Stage 4!)
        staging_tags: dict[str, VisualTags] = {pid: t.model_copy(deep=True) for pid, t in store.tags.items()}
        for prop in tier1_candidates:
            pid = prop["product_id"]
            staged = prop["proposed_tags"].model_copy(deep=True)
            staging_tags[pid] = staged
            failures.extend(_validate_tag_invariants(staged))

        # Verify raw catalog product records remained 100% immutable
        for prop in tier1_candidates:
            pid = prop["product_id"]
            if _product_raw_fingerprint(store.products[pid]) != raw_before[pid]:
                failures.append(f"Raw catalog record mutated for {pid}")

        # Run regression checks comparing pre-stage baseline vs staging_tags
        reg_cases = _load_regression_cases()
        for case in reg_cases:
            checked_cases += 1
            before_ok, _ = _eval_regression_case(store, store.tags, case)
            after_ok, after_msg = _eval_regression_case(store, staging_tags, case)
            exp = case.get("expected") or {}
            # Always enforce impossible/zero-match bounds AND never regress any previously passing query
            if "max_results" in exp and not after_ok:
                failures.append(f"Zero-match regression: {after_msg}")
            elif before_ok and not after_ok:
                failures.append(f"Held-out regression: {after_msg}")

        # Optional custom regression validator callback
        if regression_validator is not None:
            checked_cases += 1
            custom_ok, custom_errs = regression_validator(staging_tags, store)
            if not custom_ok:
                failures.extend(custom_errs or ["Custom staging regression validator failed"])

    except Exception as exc:
        failures.append(f"Staging gate exception (fail-closed abort): {exc}")

    passed = len(failures) == 0
    gate = {
        "passed": passed,
        "checked_cases": checked_cases,
        "staged_patch_count": len(tier1_candidates),
        "failures": failures,
        "aborted": not passed,
    }
    trace = {
        "stage": 4,
        "name": "staging_regression_gate",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        **gate,
    }
    return gate, trace


# ---------------------------------------------------------------------------
# Stage 5 & 6: Risk-Tiered Publish, 1-Click Rollback, and Auto-Replay
# ---------------------------------------------------------------------------

def run_self_heal(
    store: PrismGraphStore,
    query: str,
    *,
    max_candidates: int = 12,
    force: bool = False,
    intent: Intent | None = None,
    image_bytes_provider: ImageBytesProvider | None = None,
    vlm_reader: VLMReaderCallback | None = None,
    guard_checker: GuardCheckerCallback | None = None,
    regression_validator: RegressionValidatorCallback | None = None,
) -> dict[str, Any]:
    """Execute the full 6-stage closed-loop dead-end metadata repair workflow."""
    t_start = time.perf_counter()
    _ensure_self_heal_table(store)
    heal_id = f"heal-{uuid.uuid4().hex[:10]}"

    parsed_intent = intent or parse_intent_deterministic(query)
    if not parsed_intent.is_eyewear or parsed_intent.requested_action:
        return {
            "heal_id": heal_id,
            "query": query,
            "status": "skipped_unsafe_or_offdomain",
            "before_hits": 0,
            "after_hits": 0,
            "published_patches": [],
            "queued_for_hitl": [],
            "blocked_by_guard": [],
            "staging_gate": {"passed": False, "checked_cases": 0, "failures": ["Off-domain or restricted query"], "aborted": True},
            "rollback_available": False,
            "replay_sample_skus": [],
            "stages": [],
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }

    before_matches = _count_verified_hits(store, parsed_intent)
    before_hits = len(before_matches)
    if before_hits > 0 and not force:
        return {
            "heal_id": heal_id,
            "query": query,
            "status": "already_healthy",
            "before_hits": before_hits,
            "after_hits": before_hits,
            "published_patches": [],
            "queued_for_hitl": [],
            "blocked_by_guard": [],
            "staging_gate": {"passed": True, "checked_cases": 0, "failures": [], "aborted": False},
            "rollback_available": False,
            "replay_sample_skus": before_matches[:5],
            "stages": [],
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }

    stages: list[dict[str, Any]] = []

    # Stage 1: Candidate Recall
    candidates, st1 = _stage1_candidate_recall(store, parsed_intent, max_candidates=max_candidates)
    stages.append(st1)

    # Stage 2: Distinct Front/Side Evidence Inspection
    proposals, st2 = _stage2_inspect_evidence(
        store,
        candidates,
        parsed_intent,
        image_bytes_provider=image_bytes_provider,
        vlm_reader=vlm_reader,
    )
    stages.append(st2)

    # Stage 3: Independent Cross-Provider Guard Check
    guarded_proposals, blocked_by_guard, st3 = _stage3_guard_check(proposals, guard_checker=guard_checker)
    stages.append(st3)

    # Split into Tier-1 (auto-publish eligible) vs Tier-2 (HITL review)
    tier1_candidates: list[dict[str, Any]] = []
    tier2_candidates: list[dict[str, Any]] = []
    for prop in guarded_proposals:
        is_tier1 = (
            prop["guard_verdict"] == "approve"
            and prop["confidence"] >= AUTO_PUBLISH_CONFIDENCE_THRESHOLD
            and prop["distinct_evidence_signals"] >= MIN_DISTINCT_EVIDENCE_SIGNALS
            and prop["has_distinct_views"]
        )
        if is_tier1:
            tier1_candidates.append(prop)
        else:
            tier2_candidates.append(prop)

    # Stage 4: Staging-Copy Regression Gate (ONLY gates Tier-1 auto-publish; hard-aborts on ANY failure!)
    staging_gate, st4 = _stage4_staging_regression_gate(
        store,
        tier1_candidates,
        regression_validator=regression_validator,
    )
    stages.append(st4)

    # Stage 5: Risk-Tiered Versioned Publish + HITL Escalation
    t5 = time.perf_counter()
    published_patches: list[dict[str, Any]] = []
    queued_for_hitl: list[dict[str, Any]] = []
    before_snapshots: dict[str, dict[str, Any]] = {}

    if staging_gate["passed"]:
        for prop in tier1_candidates:
            pid = prop["product_id"]
            before_tag = store.tags[pid].model_copy(deep=True)
            before_snapshots[pid] = before_tag.model_dump()

            patched = prop["proposed_tags"].model_copy(deep=True)
            patched.tag_status = "published"
            patched.agreement_score = round(float(prop["confidence"]), 3)
            patched.model_version = f"self-heal-v1:{heal_id}"
            patched.evidence = list(
                dict.fromkeys(
                    list(patched.evidence)
                    + [
                        f"self_heal_id={heal_id}",
                        f"front_sha256={str(prop['front_hash'])[:12]}",
                        f"side_sha256={str(prop['side_hash'])[:12]}",
                    ]
                )
            )
            store.upsert_visual_tags(patched)

            published_patches.append(
                {
                    "product_id": pid,
                    "product_name": prop["product"].product_name,
                    "confidence": prop["confidence"],
                    "distinct_evidence_signals": prop["distinct_evidence_signals"],
                    "front_hash": prop["front_hash"],
                    "side_hash": prop["side_hash"],
                    "diffs": prop["diffs"],
                    "guard_verdict": prop["guard_verdict"],
                }
            )

        # Route weaker / single-view / escalated proposals to Tier-2 HITL Staff Queue
        for prop in tier2_candidates:
            pid = prop["product_id"]
            hitl_reason_parts: list[str] = []
            if prop.get("single_view_reason"):
                hitl_reason_parts.append(f"single_view:{prop['single_view_reason']}")
            if prop["confidence"] < AUTO_PUBLISH_CONFIDENCE_THRESHOLD:
                hitl_reason_parts.append(f"confidence={prop['confidence']}<{AUTO_PUBLISH_CONFIDENCE_THRESHOLD}")
            if prop["distinct_evidence_signals"] < MIN_DISTINCT_EVIDENCE_SIGNALS:
                hitl_reason_parts.append(f"signals={prop['distinct_evidence_signals']}<{MIN_DISTINCT_EVIDENCE_SIGNALS}")
            if prop["guard_verdict"] != "approve":
                hitl_reason_parts.append(f"guard={prop['guard_verdict']}")
            hitl_reason = "; ".join(hitl_reason_parts) or "Below Tier-1 auto-publish threshold"

            qid = f"heal-hitl-{heal_id}-{pid[:12]}"
            store.enqueue_staff_item(
                item_id=qid,
                kind="self_heal_tag_review",
                title=f"Self-Heal HITL Review: {prop['product'].product_name[:52]}",
                reason=hitl_reason,
                evidence={
                    "heal_id": heal_id,
                    "product_id": pid,
                    "query": query,
                    "confidence": prop["confidence"],
                    "distinct_evidence_signals": prop["distinct_evidence_signals"],
                    "front_hash": prop["front_hash"],
                    "side_hash": prop["side_hash"],
                    "diffs": prop["diffs"],
                    "proposed_tags": prop["proposed_tags"].model_dump(),
                },
            )
            queued_for_hitl.append(
                {
                    "queue_id": qid,
                    "product_id": pid,
                    "product_name": prop["product"].product_name,
                    "confidence": prop["confidence"],
                    "distinct_evidence_signals": prop["distinct_evidence_signals"],
                    "reason": hitl_reason,
                    "diffs": prop["diffs"],
                }
            )

    stages.append(
        {
            "stage": 5,
            "name": "risk_tiered_publish",
            "elapsed_ms": round((time.perf_counter() - t5) * 1000.0, 2),
            "published_count": len(published_patches),
            "hitl_queued_count": len(queued_for_hitl),
            "aborted_by_staging": not staging_gate["passed"],
        }
    )

    # Stage 6: Auto-Replay Verification
    t6 = time.perf_counter()
    after_matches = _count_verified_hits(store, parsed_intent)
    after_hits = len(after_matches)
    replay_verified = bool(after_hits >= 1 and len(published_patches) > 0 and staging_gate["passed"])

    if not staging_gate["passed"]:
        status = "aborted_staging_regression"
    elif replay_verified:
        status = "healed"
    elif queued_for_hitl:
        status = "queued_for_hitl"
    elif blocked_by_guard and not published_patches:
        status = "blocked_by_guard"
    elif not candidates:
        status = "no_candidates"
    else:
        status = "unresolved"

    stages.append(
        {
            "stage": 6,
            "name": "auto_replay_verification",
            "elapsed_ms": round((time.perf_counter() - t6) * 1000.0, 2),
            "before_hits": before_hits,
            "after_hits": after_hits,
            "replay_verified": replay_verified,
            "status": status,
        }
    )

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    audit: dict[str, Any] = {
        "heal_id": heal_id,
        "query": query,
        "status": status,
        "before_hits": before_hits,
        "after_hits": after_hits,
        "published_patches": published_patches,
        "queued_for_hitl": queued_for_hitl,
        "blocked_by_guard": blocked_by_guard,
        "staging_gate": staging_gate,
        "rollback_available": len(published_patches) > 0,
        "replay_sample_skus": after_matches[:5],
        "replay_sample_details": [
            {
                "product_id": pid,
                "product_name": store.products[pid].product_name,
                "lenskart_price": store.products[pid].lenskart_price,
                "tag_status": store.tags[pid].tag_status,
            }
            for pid in after_matches[:5]
        ],
        "stages": stages,
        "elapsed_ms": elapsed_ms,
        "created_at": _utc_now(),
    }

    with store._lock:
        store.conn.execute(
            """
            INSERT INTO self_heal_runs (
                heal_id, query, status, before_hits, after_hits,
                patches_json, before_snapshots_json, audit_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                heal_id,
                query,
                status,
                before_hits,
                after_hits,
                json.dumps(published_patches),
                json.dumps(before_snapshots),
                json.dumps(audit),
                audit["created_at"],
            ),
        )
        store.conn.commit()

    return audit


async def run_self_heal_async(store: PrismGraphStore, query: str, **kwargs: Any) -> dict[str, Any]:
    """Async convenience wrapper around run_self_heal."""
    return run_self_heal(store, query, **kwargs)


def rollback_heal_run(store: PrismGraphStore, heal_id: str) -> dict[str, Any]:
    """1-click rollback: restore every modified SKU's exact before_tags snapshot and mark run rolled_back."""
    _ensure_self_heal_table(store)
    with store._lock:
        row = store.conn.execute("SELECT * FROM self_heal_runs WHERE heal_id = ?", (heal_id,)).fetchone()
    if not row:
        return {"ok": False, "error": "heal_id_not_found", "heal_id": heal_id}

    if row["status"] == "rolled_back":
        return {"ok": True, "already_rolled_back": True, "heal_id": heal_id, "status": "rolled_back", "restored_skus": []}

    snapshots: dict[str, dict[str, Any]] = json.loads(row["before_snapshots_json"] or "{}")
    restored_skus: list[str] = []
    for pid, snap_dict in snapshots.items():
        orig_updated_at = str(snap_dict.get("updated_at") or "")
        restored = VisualTags.model_validate(snap_dict)
        store.upsert_visual_tags(restored)
        if orig_updated_at:
            # Preserve exact historical updated_at timestamp from snapshot
            store.tags[pid].updated_at = orig_updated_at
            with store._lock:
                store.conn.execute(
                    "UPDATE visual_tags SET payload_json = ?, updated_at = ? WHERE product_id = ?",
                    (store.tags[pid].model_dump_json(), orig_updated_at, pid),
                )
        restored_skus.append(pid)

    rb_at = _utc_now()
    with store._lock:
        store.conn.execute(
            "UPDATE self_heal_runs SET status = 'rolled_back', rolled_back_at = ? WHERE heal_id = ?",
            (rb_at, heal_id),
        )
        store.conn.commit()

    return {
        "ok": True,
        "already_rolled_back": False,
        "heal_id": heal_id,
        "status": "rolled_back",
        "restored_skus": restored_skus,
        "restored_count": len(restored_skus),
        "rolled_back_at": rb_at,
    }


def list_heal_runs(store: PrismGraphStore, limit: int = 25) -> list[dict[str, Any]]:
    """Return recent self-heal audit records from SQLite WAL ledger."""
    _ensure_self_heal_table(store)
    with store._lock:
        rows = store.conn.execute(
            "SELECT heal_id, query, status, before_hits, after_hits, created_at, rolled_back_at, audit_json "
            "FROM self_heal_runs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        out.append(
            {
                "heal_id": r["heal_id"],
                "query": r["query"],
                "status": r["status"],
                "before_hits": int(r["before_hits"]),
                "after_hits": int(r["after_hits"]),
                "created_at": r["created_at"],
                "rolled_back_at": r["rolled_back_at"],
                "audit": json.loads(r["audit_json"]),
            }
        )
    return out


def get_heal_run(store: PrismGraphStore, heal_id: str) -> dict[str, Any] | None:
    """Fetch a single self-heal audit record by heal_id."""
    _ensure_self_heal_table(store)
    with store._lock:
        r = store.conn.execute(
            "SELECT heal_id, status, rolled_back_at, audit_json FROM self_heal_runs WHERE heal_id = ?",
            (heal_id,),
        ).fetchone()
    if not r:
        return None
    audit = json.loads(r["audit_json"])
    audit["status"] = r["status"]
    audit["rolled_back_at"] = r["rolled_back_at"]
    return audit


# ---------------------------------------------------------------------------
# Safe Reversible Fault-Injection Demo Helper
# ---------------------------------------------------------------------------

def run_fault_injection_demo(
    store: PrismGraphStore,
    query: str = "transparent pastel frame between rectangle and square",
    *,
    restore_originals_after: bool = False,
) -> dict[str, Any]:
    """Safely inject missing-tag faults for `query`, prove 0 hits, run 6-stage self_heal, and prove recovery.

    Returns original tag snapshots so callers can either test 1-click `rollback_heal_run(store, heal_id)`
    or restore the pre-demo baseline cleanly via `restore_originals_after=True`.
    """
    intent = parse_intent_deterministic(query)
    original_matches = _count_verified_hits(store, intent)
    if not original_matches:
        return {
            "ok": False,
            "error": "No baseline matches found for fault-injection query",
            "query": query,
            "original_hits": 0,
        }

    # Snapshot exact pre-demo VisualTags before stripping
    original_snapshots: dict[str, dict[str, Any]] = {
        pid: store.tags[pid].model_copy(deep=True).model_dump() for pid in original_matches
    }

    # Inject realistic missing-tag fault on all matching SKUs so query hits a genuine dead-end (0 hits)
    for pid in original_matches:
        broken = store.tags[pid].model_copy(deep=True)
        broken.front_transparency = 0.05
        broken.temple_transparency = 0.05
        broken.transparency_band = "opaque"
        broken.pastel = 0.05
        broken.pastel_shade = "not_applicable"
        broken.shape_mix = {"oval": 0.65, "round": 0.35}
        broken.bridge_feel = "unsure"
        broken.tag_status = "baseline_only"
        broken.model_version = "fault-injected-stripped-v0"
        broken.evidence = ["fault_injection:visual_tags_stripped"]
        store.upsert_visual_tags(broken)

    dead_end_hits = len(_count_verified_hits(store, intent))
    heal_result = run_self_heal(store, query, intent=intent)

    if restore_originals_after:
        for pid, snap in original_snapshots.items():
            store.upsert_visual_tags(VisualTags.model_validate(snap))

    return {
        "ok": dead_end_hits == 0 and heal_result["status"] == "healed",
        "query": query,
        "original_hits": len(original_matches),
        "fault_injected_skus": original_matches,
        "dead_end_hits": dead_end_hits,
        "recovered_hits": heal_result["after_hits"],
        "heal_id": heal_result["heal_id"],
        "heal_result": heal_result,
        "restored_originals": restore_originals_after,
    }
