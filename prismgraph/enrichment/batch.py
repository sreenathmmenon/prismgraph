"""Progressive resumable Dual-Reader batch enrichment (never blocks online search)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx

import config
from prismgraph.enrichment.pixel_reader import measure_frame_pixels
from prismgraph.enrichment.vlm_reader import describe_frame_blind
from prismgraph.graph.store import PrismGraphStore
from prismgraph.schemas import ProductRecord, SHAPE_KEYS, VisualTags


def _cache_path(url: str) -> Path:
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    return config.IMAGE_CACHE_DIR / f"{h}.jpg"


async def _fetch_cached(client: httpx.AsyncClient, url: str) -> bytes | None:
    if not url:
        return None
    cp = _cache_path(url)
    if cp.exists() and cp.stat().st_size > 100:
        return cp.read_bytes()
    try:
        r = await client.get(url, timeout=8.0, follow_redirects=True)
        if r.status_code == 200 and len(r.content) > 100:
            cp.write_bytes(r.content)
            return r.content
    except Exception:
        return None
    return None


def cross_check_readers(
    prod: ProductRecord,
    baseline: VisualTags,
    px: dict[str, Any],
    vlm: dict[str, Any] | None = None,
) -> tuple[VisualTags, bool, dict[str, Any]]:
    """Deterministic cross-check between masked OpenCV pixels, blind VLM, and catalog fields."""
    evidence: list[str] = []
    disagreements: list[str] = []
    vlm_tags = vlm.get("tags", {}) if (vlm and vlm.get("ok")) else None

    # 1. Front & temple transparency cross-check
    px_ft = float(px.get("front_transparency", baseline.front_transparency))
    px_tt = float(px.get("temple_transparency", baseline.temple_transparency))
    cat_clear = any(w in (prod.frame_color + " " + prod.product_name).lower() for w in ("transparent", "crystal", "clear", "translucent"))

    if vlm_tags:
        v_ft = float(vlm_tags.get("front_transparency", px_ft))
        v_tt = float(vlm_tags.get("temple_transparency", px_tt))
        front_t = round(0.55 * v_ft + 0.45 * px_ft, 3)
        temple_t = round(0.55 * v_tt + 0.45 * px_tt, 3)
        if abs(v_ft - px_ft) > 0.35:
            disagreements.append(f"front_transparency: pixel={px_ft:.2f} vs vlm={v_ft:.2f}")
        evidence.append(f"dual_front_t(px={px_ft:.2f},vlm={v_ft:.2f})")
    else:
        # Cross-check pixel reader vs catalog colour metadata (white-on-white catches!)
        if cat_clear:
            front_t = round(max(px_ft, 0.78), 3)
            temple_t = round(px_tt if px.get("side_measured") else baseline.temple_transparency, 3)
        else:
            front_t = round(0.45 * px_ft + 0.55 * baseline.front_transparency, 3)
            temple_t = round(0.50 * px_tt + 0.50 * baseline.temple_transparency, 3)
            if px_ft > 0.62 and not cat_clear and prod.frame_color.lower() in ("white", "silver", "gold"):
                disagreements.append(f"white_bg_transparency_check: px={px_ft:.2f} vs catalog={prod.frame_color}")
        evidence.append(f"masked_px(L*={px.get('lab_l')},C*={px.get('lab_chroma')},side={px.get('side_measured')})")

    if front_t >= 0.72:
        t_band = "crystal_clear"
    elif front_t >= 0.45:
        t_band = "translucent"
    elif front_t >= 0.25:
        t_band = "semi_translucent"
    else:
        t_band = "opaque"

    # 2. Pastel CIELAB cross-check
    px_pastel = float(px.get("pastel", baseline.pastel))
    if vlm_tags:
        v_pastel = float(vlm_tags.get("pastel", px_pastel))
        pastel = round(0.5 * v_pastel + 0.5 * px_pastel, 3)
        if abs(v_pastel - px_pastel) > 0.35:
            disagreements.append(f"pastel: pixel_lab={px_pastel:.2f} vs vlm={v_pastel:.2f}")
        pastel_shade = str(vlm_tags.get("pastel_shade") or baseline.pastel_shade)
        colour_nuance = str(vlm_tags.get("colour_nuance") or baseline.colour_nuance)
        undertone = str(vlm_tags.get("undertone") or px.get("undertone", "neutral"))
        if undertone not in ("warm", "cool", "neutral", "unsure"):
            undertone = "neutral"
    else:
        pastel = round(max(px_pastel, baseline.pastel) if baseline.pastel >= 0.55 else 0.7 * px_pastel + 0.3 * baseline.pastel, 3)
        pastel_shade = baseline.pastel_shade
        if pastel >= 0.50 and pastel_shade == "not_applicable":
            pastel_shade = f"pastel {baseline.colour_nuance}" if baseline.colour_nuance != "unsure" else "soft pastel"
        colour_nuance = baseline.colour_nuance
        undertone = px.get("undertone", baseline.undertone)

    # 3. Shape mix cross-check (preserve aspect ratio & respect contour_confidence)
    px_mix = px.get("shape_mix", {})
    conf = float(px.get("contour_confidence", 0.7))
    merged_mix: dict[str, float] = {}
    if vlm_tags and isinstance(vlm_tags.get("shape_mix"), dict):
        v_mix = vlm_tags["shape_mix"]
        for k in SHAPE_KEYS:
            merged_mix[k] = 0.65 * float(v_mix.get(k, 0.0)) + 0.35 * float(px_mix.get(k, 0.0))
        top_v = max(SHAPE_KEYS, key=lambda k: float(v_mix.get(k, 0.0)))
        cat_sh = prod.frame_shape.lower().replace(" ", "_")
        if cat_sh in SHAPE_KEYS and float(v_mix.get(cat_sh, 0.0)) < 0.15 and top_v != cat_sh:
            disagreements.append(f"shape_conflict: vlm_top={top_v} vs catalog={cat_sh}")
    else:
        w_px = 0.38 if conf >= 0.65 else 0.12
        w_base = 1.0 - w_px
        for k in SHAPE_KEYS:
            merged_mix[k] = w_px * float(px_mix.get(k, 0.0)) + w_base * float(baseline.shape_mix.get(k, 0.0))
    tot = sum(merged_mix.values()) or 1.0
    shape_mix = {k: round(v / tot, 3) for k, v in merged_mix.items()}

    bridge_feel = str(vlm_tags.get("bridge_feel") or baseline.bridge_feel) if vlm_tags else baseline.bridge_feel
    upper_rim = str(vlm_tags.get("upper_rim") or px.get("upper_rim", baseline.upper_rim)) if vlm_tags else px.get("upper_rim", baseline.upper_rim)
    lower_rim = str(vlm_tags.get("lower_rim") or px.get("lower_rim", baseline.lower_rim)) if vlm_tags else px.get("lower_rim", baseline.lower_rim)
    rim_thickness = str(vlm_tags.get("rim_thickness") or baseline.rim_thickness) if vlm_tags else baseline.rim_thickness
    if rim_thickness not in ("thin", "medium", "bold", "rimless", "unsure"):
        rim_thickness = baseline.rim_thickness

    if conf < 0.45:
        disagreements.append(f"low_contour_confidence={conf:.2f} (rimless/cropped/tilted)")

    agreement = round(max(0.35, 0.94 - 0.24 * len(disagreements)), 3)
    is_disputed = agreement < config.AGREEMENT_AUTO_PUBLISH_THRESHOLD
    tag_status = "disputed" if is_disputed else "published"

    tags = VisualTags(
        product_id=prod.product_id,
        front_transparency=front_t,
        temple_transparency=temple_t,
        transparency_band=t_band,
        pastel=pastel,
        pastel_shade=pastel_shade,
        colour_nuance=colour_nuance,
        undertone=undertone,
        dominant_hex=px.get("dominant_hex", baseline.dominant_hex),
        lab_l=float(px.get("lab_l", 50.0)),
        lab_a=float(px.get("lab_a", 0.0)),
        lab_b=float(px.get("lab_b", 0.0)),
        lab_chroma=float(px.get("lab_chroma", 10.0)),
        bridge_feel=bridge_feel,
        shape_mix=shape_mix,
        upper_rim=upper_rim,
        lower_rim=lower_rim,
        rim_thickness=rim_thickness,
        contour_confidence=conf,
        pixel_measured=True,
        vlm_measured=bool(vlm_tags),
        agreement_score=agreement,
        tag_status=tag_status,
        evidence=evidence + disagreements,
        model_version=f"opencv-mask-v1+{config.VISION_MODEL}" if vlm_tags else "opencv-mask-v1",
    )
    dispute_info = {"product_id": prod.product_id, "disagreements": disagreements, "agreement": agreement, "pixel": px, "vlm": vlm_tags}
    return tags, is_disputed, dispute_info


async def enrich_catalog_progressive(
    store: PrismGraphStore,
    limit: int = 757,
    use_vlm: bool = False,
    concurrency: int = 16,
) -> dict[str, Any]:
    """Enrich catalog progressively (resumable: skips already pixel/vlm enriched products)."""
    t0 = time.perf_counter()
    sem = asyncio.Semaphore(concurrency)
    processed = 0
    disputed_count = 0
    total_vlm_cost = 0.0
    vlm_count = 0

    candidates = [
        p
        for p in store.products.values()
        if not store.tags[p.product_id].pixel_measured or (use_vlm and not store.tags[p.product_id].vlm_measured)
    ][:limit]

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency * 2)) as client:
        async def _one(prod: ProductRecord) -> None:
            nonlocal processed, disputed_count, total_vlm_cost, vlm_count
            async with sem:
                front_b, side_b = await asyncio.gather(
                    _fetch_cached(client, prod.image_url),
                    _fetch_cached(client, prod.side_image_url),
                )
                is_rimless = "rimless" in prod.frame_type.lower()
                px = await asyncio.to_thread(measure_frame_pixels, front_b, side_b, is_rimless) if front_b else {"ok": False}
                vlm_res = None
                if use_vlm and config.OPENAI_API_KEY:
                    if front_b:
                        vlm_res = await describe_frame_blind(front_bytes=front_b, side_bytes=side_b)
                    elif prod.image_url:
                        vlm_res = await describe_frame_blind(front_url=prod.image_url, side_url=prod.side_image_url or None)
                    if vlm_res and vlm_res.get("ok"):
                        vlm_count += 1
                        total_vlm_cost += float(vlm_res.get("cost_inr", 0.0))

                if not px.get("ok") and not (vlm_res and vlm_res.get("ok")):
                    return

                tags, is_disputed, dispute_info = cross_check_readers(prod, store.tags[prod.product_id], px if px.get("ok") else {}, vlm_res)
                tags.pixel_measured = bool(px.get("ok"))
                store.upsert_visual_tags(tags)
                if is_disputed:
                    disputed_count += 1
                    store.enqueue_staff_item(
                        item_id=f"tag-{prod.product_id}",
                        kind="disputed_tag",
                        title=f"Disputed Visual Tags: {prod.product_name[:60]}",
                        reason="; ".join(dispute_info["disagreements"]) or "Low reader agreement",
                        evidence={
                            "product_id": prod.product_id,
                            "agreement": tags.agreement_score,
                            "front_transparency": tags.front_transparency,
                            "temple_transparency": tags.temple_transparency,
                            "pastel": tags.pastel,
                            "image_url": prod.image_url,
                            "side_image_url": prod.side_image_url,
                        },
                    )
                processed += 1

        await asyncio.gather(*[_one(p) for p in candidates])

    elapsed_s = round(time.perf_counter() - t0, 2)
    stats = {
        "processed": processed,
        "vlm_processed": vlm_count,
        "disputed": disputed_count,
        "elapsed_s": elapsed_s,
        "throughput_per_sec": round(processed / max(0.01, elapsed_s), 2),
        "vlm_cost_inr": round(total_vlm_cost, 4),
        "coverage": store.get_coverage(),
    }
    (config.REPORTS_DIR / "enrichment_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DEFAULT_DATA_CSV)
    parser.add_argument("--limit", type=int, default=757)
    parser.add_argument("--vlm", action="store_true")
    args = parser.parse_args()
    store = PrismGraphStore(args.data)
    res = asyncio.run(enrich_catalog_progressive(store, limit=args.limit, use_vlm=args.vlm))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
