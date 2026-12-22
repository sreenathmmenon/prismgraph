"""Event-driven `sku.upserted` Dual-Reader pipeline & Algolia governance gate.

Transforms incoming SKU upsert events into verified `VisualTags`, applies a
deterministic confidence/agreement governance gate (routing uncertain or rimless
SKUs to the staff review queue instead of silently publishing), and emits
Algolia `partialUpdateObjects`-ready payloads.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from typing import Any

import config
from prismgraph.data.loader import build_baseline_tags
from prismgraph.enrichment.batch import cross_check_readers
from prismgraph.enrichment.pixel_reader import analyze_photo_bytes, measure_frame_pixels
from prismgraph.graph.store import PrismGraphStore
from prismgraph.schemas import ProductRecord, VisualTags

CONTOUR_CONFIDENCE_MIN = 0.45
AGREEMENT_SCORE_MIN = float(getattr(config, "AGREEMENT_AUTO_PUBLISH_THRESHOLD", 0.72))

_SKU_OVERRIDE_FIELDS = (
    "product_name",
    "brand_name",
    "brand",
    "collection_group",
    "classification",
    "product_gender",
    "frame_shape",
    "frame_type",
    "frame_material",
    "temple_material",
    "frame_color",
    "frame_size",
    "market_price",
    "lenskart_price",
    "price_inr",
    "image_url",
    "side_image_url",
    "s3_front_uri",
    "s3_side_uri",
    "model_name",
    "catalog_bridge_mm",
    "catalog_frame_width_mm",
    "catalog_lens_width_mm",
    "catalog_temple_length_mm",
)


def _to_optional_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _decode_image_b64(encoded: str | None) -> bytes | None:
    """Decode base64 image payload strictly in memory (zero disk persistence)."""
    if not encoded or not isinstance(encoded, str):
        return None
    raw = encoded.strip()
    if not raw:
        return None
    if "," in raw and raw.lower().startswith("data:"):
        raw = raw.split(",", 1)[1].strip()
    try:
        return base64.b64decode(raw, validate=False)
    except Exception:
        return None


def _make_event_id(event: dict[str, Any], product_id: str) -> str:
    explicit = str(event.get("event_id") or "").strip()
    if explicit:
        return explicit
    digest_payload = json.dumps(
        {"product_id": product_id, "keys": sorted(event.keys())},
        sort_keys=True,
    )
    digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:12]
    return f"evt-{digest}"


def _resolve_product_record(
    store: PrismGraphStore,
    event: dict[str, Any],
) -> tuple[ProductRecord, bool]:
    """Resolve existing ProductRecord or upsert a new/updated record into store."""
    product_id = str(event.get("product_id") or "").strip()
    if not product_id:
        raise ValueError("sku.upserted event requires a non-empty 'product_id'")

    existing = store.products.get(product_id)
    has_override = any(
        field in event and event.get(field) is not None and event.get(field) != ""
        for field in _SKU_OVERRIDE_FIELDS
    )

    if existing is not None and not has_override:
        return existing, False

    base = existing.model_dump() if existing is not None else {}

    def _pick_str(key: str, *aliases: str, default: str = "") -> str:
        for k in (key, *aliases):
            val = event.get(k)
            if val is not None and str(val).strip():
                return str(val).strip()
        return str(base.get(key) or default).strip()

    def _pick_opt_float(key: str) -> float | None:
        if key in event:
            return _to_optional_float(event.get(key))
        return _to_optional_float(base.get(key))

    product_name = _pick_str("product_name", default=f"SKU {product_id}")
    brand_name = _pick_str("brand_name", "brand")
    frame_shape = _pick_str("frame_shape")
    frame_type = _pick_str("frame_type")
    frame_material = _pick_str("frame_material")
    temple_material = _pick_str("temple_material")
    frame_color = _pick_str("frame_color")
    frame_size = _pick_str("frame_size")
    image_url = _pick_str("image_url", "s3_front_uri")
    side_image_url = _pick_str("side_image_url", "s3_side_uri")

    lenskart_price = _to_optional_float(event.get("lenskart_price"))
    if lenskart_price is None:
        lenskart_price = _to_optional_float(event.get("price_inr"))
    if lenskart_price is None:
        lenskart_price = float(base.get("lenskart_price") or 0.0)

    market_price = _to_optional_float(event.get("market_price"))
    if market_price is None:
        market_price = float(base.get("market_price") or 0.0)

    b_mm = _pick_opt_float("catalog_bridge_mm")
    fw_mm = _pick_opt_float("catalog_frame_width_mm")
    lw_mm = _pick_opt_float("catalog_lens_width_mm")
    tl_mm = _pick_opt_float("catalog_temple_length_mm")

    dirty_flags: list[str] = []
    if b_mm is None or fw_mm is None or lw_mm is None or tl_mm is None:
        dirty_flags.append("missing_mm_dimensions")
    if not frame_size:
        dirty_flags.append("missing_frame_size")
    if not side_image_url:
        dirty_flags.append("missing_side_image")
    if "rose gold" in product_name.lower() and frame_color.lower() == "gold":
        dirty_flags.append("flattened_color_rose_gold")

    needs_store_check = (
        bool(event["needs_store_check"])
        if "needs_store_check" in event and event.get("needs_store_check") is not None
        else ("missing_mm_dimensions" in dirty_flags or "missing_frame_size" in dirty_flags)
    )

    prod = ProductRecord(
        product_id=product_id,
        product_name=product_name,
        brand_name=brand_name,
        collection_group=_pick_str("collection_group"),
        classification=_pick_str("classification", default="eyeframe"),
        product_gender=_pick_str("product_gender"),
        frame_shape=frame_shape,
        frame_type=frame_type,
        frame_material=frame_material,
        temple_material=temple_material,
        frame_color=frame_color,
        frame_size=frame_size,
        market_price=market_price,
        lenskart_price=lenskart_price,
        image_url=image_url,
        side_image_url=side_image_url,
        model_name=_pick_str("model_name"),
        catalog_bridge_mm=b_mm,
        catalog_frame_width_mm=fw_mm,
        catalog_lens_width_mm=lw_mm,
        catalog_temple_length_mm=tl_mm,
        needs_store_check=needs_store_check,
        dirty_flags=dirty_flags,
        purchase_count=int(base.get("purchase_count") or 0),
    )

    store.products[product_id] = prod
    pn = f"product:{product_id}"
    if not store.graph.has_node(pn):
        store.graph.add_node(
            pn,
            kind="Product",
            name=prod.product_name,
            price=prod.lenskart_price,
            size=prod.frame_size,
        )
    return prod, True


def _score_catalog_baseline(prod: ProductRecord, tags: VisualTags) -> VisualTags:
    """Deterministic catalog consistency check when no raw image bytes are supplied."""
    score = 0.86
    findings: list[str] = []

    missing = [
        name
        for name, val in (
            ("frame_shape", prod.frame_shape),
            ("frame_color", prod.frame_color),
            ("frame_material", prod.frame_material),
        )
        if not val.strip()
    ]
    if missing:
        score -= 0.18
        findings.append(f"missing_catalog_fields={','.join(missing)}")

    if tags.bridge_feel == "unsure" or tags.colour_nuance == "unsure":
        score -= 0.16
        findings.append("ambiguous_visual_attribute")

    if tags.contour_confidence < CONTOUR_CONFIDENCE_MIN:
        score -= 0.22
        findings.append(f"low_contour_confidence={tags.contour_confidence:.2f}")

    tags.agreement_score = round(max(0.35, min(1.0, score)), 3)
    if findings:
        tags.evidence = list(tags.evidence) + findings
    return tags


def build_algolia_partial_object(prod: ProductRecord, tags: VisualTags) -> dict[str, Any]:
    """Build an Algolia `partialUpdateObjects`-ready dict from ProductRecord and VisualTags."""
    algolia_tags: list[str] = [
        f"transparency:{tags.transparency_band}",
        f"bridge:{tags.bridge_feel}",
        f"undertone:{tags.undertone}",
        f"tag_status:{tags.tag_status}",
    ]
    if tags.pastel >= 0.45:
        raw_shade = (tags.pastel_shade or "").strip().lower()
        if not raw_shade or raw_shade == "not_applicable":
            shade_slug = "soft"
        else:
            cleaned = raw_shade.removeprefix("pastel ").strip()
            shade_slug = "_".join(cleaned.split()) if cleaned else "soft"
        algolia_tags.append(f"pastel:{shade_slug}")

    return {
        "objectID": prod.product_id,
        "product_name": prod.product_name,
        "brand": prod.brand_name,
        "price_inr": round(float(prod.lenskart_price), 2),
        "frame_size": prod.frame_size,
        "needs_store_check": bool(prod.needs_store_check),
        "visual_front_transparency": round(float(tags.front_transparency), 3),
        "visual_temple_transparency": round(float(tags.temple_transparency), 3),
        "visual_transparency_band": tags.transparency_band,
        "visual_pastel": round(float(tags.pastel), 3),
        "visual_pastel_shade": tags.pastel_shade,
        "visual_colour_nuance": tags.colour_nuance,
        "visual_undertone": tags.undertone,
        "visual_bridge_feel": tags.bridge_feel,
        "visual_shape_mix": {k: round(float(v), 3) for k, v in tags.shape_mix.items()},
        "visual_contour_confidence": round(float(tags.contour_confidence), 3),
        "visual_agreement_score": round(float(tags.agreement_score), 3),
        "visual_tag_status": tags.tag_status,
        "_tags": algolia_tags,
    }


async def process_sku_upserted_event(
    store: PrismGraphStore,
    event: dict[str, Any],
) -> dict[str, Any]:
    """Run event-driven Dual-Reader enrichment + deterministic Governance Gate for `sku.upserted`."""
    t0 = time.perf_counter()
    cost_inr = 0.0

    prod, metadata_changed = _resolve_product_record(store, event)
    event_id = _make_event_id(event, prod.product_id)
    s3_front_uri = str(event.get("s3_front_uri") or "").strip()

    image_bytes_b64 = event.get("image_bytes_b64")
    side_image_bytes_b64 = event.get("side_image_bytes_b64")
    is_rimless = "rimless" in prod.frame_type.lower()

    existing_tags = store.tags.get(prod.product_id)
    baseline = build_baseline_tags(prod)

    if image_bytes_b64:
        front_bytes = _decode_image_b64(str(image_bytes_b64))
        side_bytes = _decode_image_b64(str(side_image_bytes_b64)) if side_image_bytes_b64 else None

        if front_bytes is None:
            tags = baseline
            tags.agreement_score = 0.45
            tags.evidence = list(tags.evidence) + ["pixel_decode_failed"]
        else:
            if side_bytes is not None:
                px = await asyncio.to_thread(
                    measure_frame_pixels,
                    front_bytes,
                    side_bytes,
                    is_rimless,
                )
            else:
                px = await asyncio.to_thread(analyze_photo_bytes, front_bytes)
                if is_rimless and px.get("ok"):
                    px["contour_confidence"] = min(float(px.get("contour_confidence", 0.25)), 0.25)
                    px["upper_rim"] = "rimless"
                    px["lower_rim"] = "rimless"

            if px.get("ok"):
                tags, _, _ = cross_check_readers(prod, baseline, px, vlm=None)
                tags.pixel_measured = True
            else:
                tags = baseline
                tags.agreement_score = 0.45
                tags.evidence = list(tags.evidence) + [f"pixel_error={px.get('error', 'decode_failed')}"]
    elif (
        existing_tags is not None
        and not metadata_changed
        and (existing_tags.pixel_measured or existing_tags.vlm_measured)
    ):
        tags = existing_tags.model_copy(deep=True)
    else:
        tags = _score_catalog_baseline(prod, baseline)

    if s3_front_uri:
        uri_note = f"s3_front_uri={s3_front_uri}"
        if uri_note not in tags.evidence:
            tags.evidence = list(tags.evidence) + [uri_note]

    # Deterministic Governance Gate
    gate_reasons: list[str] = []
    if tags.contour_confidence < CONTOUR_CONFIDENCE_MIN:
        gate_reasons.append(
            f"contour_confidence={tags.contour_confidence:.2f} < {CONTOUR_CONFIDENCE_MIN:.2f}"
        )
    if tags.agreement_score < AGREEMENT_SCORE_MIN:
        gate_reasons.append(
            f"agreement_score={tags.agreement_score:.2f} < {AGREEMENT_SCORE_MIN:.2f}"
        )

    staff_queue_id: str | None = None
    algolia_object: dict[str, Any] | None = None

    if gate_reasons:
        tags.tag_status = "disputed"
        governance_verdict = "disputed"
        algolia_action = "held_for_review"
        store.upsert_visual_tags(tags)
        staff_queue_id = store.enqueue_staff_item(
            item_id=f"tag-{prod.product_id}",
            kind="disputed_tag",
            title=f"Disputed Visual Tags: {prod.product_name[:60]}",
            reason="; ".join(gate_reasons),
            evidence={
                "event_id": event_id,
                "product_id": prod.product_id,
                "contour_confidence": tags.contour_confidence,
                "agreement_score": tags.agreement_score,
                "front_transparency": tags.front_transparency,
                "temple_transparency": tags.temple_transparency,
                "pastel": tags.pastel,
                "bridge_feel": tags.bridge_feel,
                "frame_type": prod.frame_type,
                "image_url": prod.image_url,
                "side_image_url": prod.side_image_url,
                "s3_front_uri": s3_front_uri,
                "reasons": gate_reasons,
            },
        )
    else:
        tags.tag_status = "published"
        governance_verdict = "published"
        algolia_action = "partialUpdateObject"
        store.upsert_visual_tags(tags)
        algolia_object = build_algolia_partial_object(prod, tags)

    time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "event_id": event_id,
        "product_id": prod.product_id,
        "governance_verdict": governance_verdict,
        "algolia_action": algolia_action,
        "algolia_object": algolia_object,
        "staff_queue_id": staff_queue_id,
        "time_ms": time_ms,
        "cost_inr": round(cost_inr, 6),
    }
