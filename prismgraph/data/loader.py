"""Safe CSV loader for eyewear catalog datasets (handles BOM + dirty rows honestly)."""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from prismgraph.schemas import ProductRecord, ShopperRecord, VisualTags


def _to_float(val: Any) -> float | None:
    s = str(val or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _to_int(val: Any) -> int | None:
    f = _to_float(val)
    return int(round(f)) if f is not None else None


def _infer_size_band_from_pd(pd_mm: float | None, face_prop: str) -> str:
    fp = (face_prop or "").lower()
    if pd_mm is not None:
        if pd_mm <= 58.5:
            return "Narrow"
        if pd_mm >= 65.0:
            return "Wide"
    if "wide" in fp:
        return "Wide"
    if "narrow" in fp:
        return "Narrow"
    return "Medium"


_COLOR_HEX = {
    "black": "#1e293b",
    "brown": "#784421",
    "tortoise": "#6b3e26",
    "blue": "#2563eb",
    "navy": "#1e3a8a",
    "transparent": "#dbeafe",
    "clear": "#e2e8f0",
    "gunmetal": "#475569",
    "grey": "#64748b",
    "gray": "#64748b",
    "gold": "#d4af37",
    "rose gold": "#e0a39a",
    "silver": "#cbd5e1",
    "red": "#dc2626",
    "maroon": "#7f1d1d",
    "pink": "#f4b6c2",
    "peach": "#f6c1a7",
    "green": "#15803d",
    "sage": "#a3b899",
    "purple": "#7e22ce",
    "lavender": "#c4b5fd",
    "beige": "#e5d3b3",
    "cream": "#f5ebd6",
    "yellow": "#eab308",
    "orange": "#ea580c",
    "white": "#f8fafc",
}


def _parse_variant_ids(raw: Any) -> list[str]:
    s = str(raw or "").strip()
    if not s:
        return []
    parts = [tok.strip() for tok in re.split(r"[,;|\s]+", s) if tok.strip()]
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _parse_bool_flag(raw: Any) -> bool:
    return str(raw or "").strip().lower() in ("yes", "true", "1", "y")


def _infer_category(classification: str, category_raw: str, name: str, collection: str) -> str:
    combined = f"{category_raw} {classification} {name} {collection}".lower()
    if any(w in combined for w in ("sunglass", "sun glass", "sun_glass", "metal sun", " sun ")):
        return "sunglasses"
    if category_raw.strip().lower() == "sunglasses":
        return "sunglasses"
    return "eyeglasses"


def _infer_supports_power(prescription_types: str, name: str, category: str) -> bool:
    pt = (prescription_types or "").strip().lower()
    nl = (name or "").lower()
    if "non-power" in nl or "non power" in nl or "zero power only" in nl:
        return False
    if pt:
        if "without power" in pt and "with power" not in pt and "single vision" not in pt and "bifocal" not in pt:
            return False
        if "with power" in pt or "single vision" in pt or "bifocal" in pt or "progressive" in pt:
            return True
    return True


def _infer_finish(name_l: str, color_l: str, mat_l: str, coll_l: str) -> str:
    hay = f"{name_l} {color_l} {coll_l}"
    if re.search(r"\bmatte?\b", hay):
        return "matte"
    if any(w in hay for w in ("tortoise", "havana", "tort")):
        return "tortoise"
    if any(w in hay for w in ("smoky", "smoke")):
        return "smoky"
    if "crystal" in hay:
        return "crystal"
    if "gradient" in hay:
        return "gradient"
    if any(w in hay for w in ("glossy", "shiny", "polished")):
        return "glossy"
    if any(m in mat_l for m in ("steel", "metal", "titanium", "alloy")):
        return "metallic"
    return "unsure"


def _infer_lens_colour_and_effect(name_l: str, color_l: str, category: str, coll_l: str) -> tuple[str, str]:
    hay = f"{name_l} {coll_l}"
    # Lens effect
    if "polariz" in hay or "polaris" in hay:
        lens_effect = "polarized"
    elif "mirror" in hay:
        lens_effect = "mirrored"
    elif "gradient" in hay:
        lens_effect = "gradient"
    elif "photochromic" in hay or "transition" in hay:
        lens_effect = "photochromic"
    elif any(w in hay for w in ("blue cut", "bluecut", "blu ", "lenskart blu", "computer")):
        lens_effect = "blue_cut"
    else:
        lens_effect = "plain"

    # Explicit lens colour hints ("green lens", "grey polarized", "yellow gradient", etc.)
    explicit_lens_patterns = (
        ("grey", (r"\b(?:grey|gray|smoke|smoky)\s+(?:lens|lenses|polarized|polarised|mirror|mirrored|gradient|tint|tinted)\b",)),
        ("green", (r"\b(?:green|g-15|g15|olive)\s+(?:lens|lenses|polarized|polarised|mirror|mirrored|gradient|tint|tinted)\b",)),
        ("brown", (r"\b(?:brown|amber|bronze|tortoise)\s+(?:lens|lenses|polarized|polarised|mirror|mirrored|gradient|tint|tinted)\b",)),
        ("blue", (r"\b(?:blue|cobalt|mercury)\s+(?:lens|lenses|polarized|polarised|mirror|mirrored|gradient|tint|tinted)\b",)),
        ("yellow", (r"\b(?:yellow|amber|night\s*vision)\s+(?:lens|lenses|polarized|polarised|mirror|mirrored|gradient|tint|tinted)\b",)),
        ("pink", (r"\b(?:pink|rose)\s+(?:lens|lenses|polarized|polarised|mirror|mirrored|gradient|tint|tinted)\b",)),
    )
    for lc, pats in explicit_lens_patterns:
        if any(re.search(pat, name_l) for pat in pats):
            return lc, lens_effect

    if category == "sunglasses":
        # Leading sunglass tint colour in Lenskart titles (e.g. "Green Full Rim Aviator Sunglasses", "Grey Mirror Black...")
        lead = name_l.split("full rim")[0].split("half rim")[0].split("rimless")[0]
        for lc, keys in (
            ("grey", ("grey", "gray", "black", "smoke")),
            ("green", ("green", "olive")),
            ("brown", ("brown", "amber", "bronze", "sepia")),
            ("blue", ("blue",)),
            ("yellow", ("yellow",)),
            ("pink", ("pink", "rose")),
        ):
            if any(re.search(rf"\b{k}\b", lead) for k in keys):
                return lc, lens_effect
        return "unsure", lens_effect

    return "clear", lens_effect


def build_baseline_tags(p: ProductRecord) -> VisualTags:
    """Initial deterministic tags derived BEFORE image pixel/VLM enrichment.

    Honest baseline: marks pixel_measured=False, vlm_measured=False, tag_status='baseline_only'.
    Progressive background Dual-Reader enrichment upgrades these in-place.
    """
    name_l = p.product_name.lower()
    color_l = p.frame_color.lower()
    tcolor_l = (p.temple_colour or "").lower().strip()
    mat_l = p.frame_material.lower()
    tmat_l = p.temple_material.lower()
    shape_l = p.frame_shape.lower()
    ftype_l = p.frame_type.lower()
    coll_l = p.collection_group.lower()

    # Finish detection (FIXED: matte is opaque finish='matte', NEVER translucent!)
    finish = _infer_finish(name_l, color_l, mat_l, coll_l)

    # Transparency baseline (split front vs temple honestly; matte stays 0.0!)
    front_t = 0.0
    temple_t = 0.0
    is_clear_front = any(w in color_l or w in name_l for w in ("transparent", "crystal", "clear", "translucent"))
    is_smoky_front = any(w in color_l or w in name_l for w in ("smoky", "smoke", "frosted"))
    if is_clear_front:
        front_t = 0.82
        temple_t = 0.78 if not any(m in tmat_l for m in ("steel", "metal", "titanium")) else 0.12
    elif is_smoky_front:
        front_t = 0.48
        temple_t = 0.42 if not any(m in tmat_l for m in ("steel", "metal", "titanium")) else 0.10
    elif any(w in tcolor_l for w in ("transparent", "crystal", "clear", "translucent")):
        temple_t = 0.78

    if front_t >= 0.75:
        t_band = "crystal_clear"
    elif front_t >= 0.45:
        t_band = "translucent"
    elif front_t >= 0.25:
        t_band = "semi_translucent"
    else:
        t_band = "opaque"

    # Lens colour & effect
    lens_colour, lens_effect = _infer_lens_colour_and_effect(name_l, color_l, p.category, coll_l)
    if p.is_polarized and lens_effect == "plain":
        lens_effect = "polarized"

    # Colour nuance & pastel baseline (detect flattened names like "Rose Gold" vs "Gold")
    nuance = color_l or "unsure"
    pastel = 0.12
    pastel_shade = "not_applicable"
    undertone = "neutral"
    if "rose gold" in name_l:
        nuance = "rose gold"
        pastel = 0.62
        pastel_shade = "pastel rose"
        undertone = "warm"
    elif any(w in name_l for w in ("pastel", "blush", "lavender", "mint", "sage", "peach", "lilac", "baby blue", "sky blue", "powder", "champagne", "beige", "cream", "pink")):
        for w in ("blush", "lavender", "mint", "sage", "peach", "lilac", "baby blue", "sky blue", "champagne", "beige", "cream", "pink"):
            if w in name_l:
                nuance = w
                pastel_shade = f"pastel {w}"
                break
        pastel = 0.72
        undertone = "cool" if nuance in ("lavender", "mint", "sage", "baby blue", "sky blue", "lilac") else "warm"
    elif color_l in ("gold", "brown", "tortoise", "red", "maroon", "orange", "yellow"):
        undertone = "warm"
    elif color_l in ("silver", "blue", "grey", "gunmetal", "purple"):
        undertone = "cool"

    dom_hex = _COLOR_HEX.get(nuance, _COLOR_HEX.get(color_l, "#475569"))

    front_colour_primary = (color_l or (nuance if nuance != "unsure" else "")).strip()
    temple_colour_primary = tcolor_l or front_colour_primary
    temple_accent_colour = tcolor_l if (tcolor_l and tcolor_l != front_colour_primary) else None
    bridge_colour = None
    m_bridge_col = re.search(r"\b(gold|silver|black|gunmetal|rose gold|brown)\s+(?:bridge|brow\s*bar)\b", name_l)
    if m_bridge_col:
        bridge_colour = m_bridge_col.group(1)

    # Continuous hybrid shape mix (all 9 optical shapes including wayfarer & clubmaster)
    shape_map = {
        "rectangle": {"rectangle": 0.78, "square": 0.14, "geometric": 0.08},
        "square": {"square": 0.68, "rectangle": 0.17, "round": 0.15},
        "round": {"round": 0.80, "oval": 0.14, "geometric": 0.06},
        "oval": {"oval": 0.74, "round": 0.20, "rectangle": 0.06},
        "cat eye": {"cat_eye": 0.80, "geometric": 0.12, "round": 0.08},
        "cat_eye": {"cat_eye": 0.80, "geometric": 0.12, "round": 0.08},
        "geometric": {"geometric": 0.70, "square": 0.16, "round": 0.14},
        "aviator": {"aviator": 0.82, "geometric": 0.10, "round": 0.08},
        "wayfarer": {"wayfarer": 0.78, "square": 0.14, "rectangle": 0.08},
        "clubmaster": {"clubmaster": 0.78, "square": 0.12, "round": 0.10},
        "browline": {"clubmaster": 0.78, "square": 0.12, "round": 0.10},
    }
    shape_mix = dict(shape_map.get(shape_l, {"rectangle": 0.55, "square": 0.45}))
    if "wayfarer" in name_l and "wayfarer" not in shape_mix:
        shape_mix = {"wayfarer": 0.56, "square": 0.30, "rectangle": 0.14}
    elif ("clubmaster" in name_l or "browline" in name_l) and "clubmaster" not in shape_mix:
        shape_mix = {"clubmaster": 0.62, "square": 0.22, "round": 0.16}

    # Bridge feel baseline from frame material & style
    if any(m in mat_l for m in ("steel", "metal", "titanium")):
        bridge_feel = "nose_pad_metal"
    elif shape_l == "aviator":
        bridge_feel = "double_bridge"
    elif shape_l in ("round", "geometric", "clubmaster") and any(m in mat_l for m in ("acetate", "tr90")):
        bridge_feel = "keyhole"
    elif any(m in mat_l for m in ("acetate", "tr90", "polycarbonate", "ultem")):
        bridge_feel = "sculpted_acetate"
    else:
        bridge_feel = "unsure"

    # Rim thickness & upper/lower rim
    if "rimless" in ftype_l:
        rim_thick = "rimless"
        upper_rim, lower_rim = "rimless", "rimless"
        contour_conf = 0.35
    elif "half rim" in ftype_l:
        rim_thick = "thin"
        upper_rim, lower_rim = "structured", "open_wire"
        contour_conf = 0.65
    elif any(m in mat_l for m in ("steel", "metal", "titanium")):
        rim_thick = "thin"
        upper_rim = "angled" if shape_l in ("cat eye", "geometric") else "clean_wire"
        lower_rim = "soft_curved" if shape_l in ("round", "oval", "aviator") else "clean_wire"
        contour_conf = 0.78
    else:
        rim_thick = "bold" if "acetate" in mat_l else "medium"
        upper_rim = "brow_accent" if shape_l in ("clubmaster", "cat eye", "wayfarer") else "structured"
        lower_rim = "soft_curved" if shape_l in ("round", "oval", "clubmaster") else "straight"
        contour_conf = 0.80

    ev = [
        f"catalog_shape={p.frame_shape}",
        f"catalog_color={p.frame_color}",
        f"finish={finish}",
        f"lens={lens_colour}/{lens_effect}",
        f"front_mat={p.frame_material}",
        f"temple_mat={p.temple_material}",
    ]
    if nuance != color_l and nuance != "unsure":
        ev.append(f"name_nuance_recovered={nuance}")

    return VisualTags(
        product_id=p.product_id,
        front_transparency=round(front_t, 3),
        temple_transparency=round(temple_t, 3),
        transparency_band=t_band,
        finish=finish,
        lens_colour=lens_colour,
        lens_effect=lens_effect,
        temple_accent_colour=temple_accent_colour,
        bridge_colour=bridge_colour,
        front_colour_primary=front_colour_primary,
        temple_colour_primary=temple_colour_primary,
        pastel=round(pastel, 3),
        pastel_shade=pastel_shade,
        colour_nuance=nuance,
        undertone=undertone,
        dominant_hex=dom_hex,
        bridge_feel=bridge_feel,
        shape_mix=shape_mix,
        upper_rim=upper_rim,
        lower_rim=lower_rim,
        rim_thickness=rim_thick,
        contour_confidence=contour_conf,
        pixel_measured=False,
        vlm_measured=False,
        agreement_score=0.70,
        tag_status="baseline_only",
        evidence=ev,
        schema_version="tags-v2.0",
        model_version="catalog-baseline-v2",
    )


def load_dataset(csv_path: Path) -> dict[str, Any]:
    """Load CSV cleanly with BOM stripping, dirty-row flagging, and empirical face-shape stats."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found at {csv_path}")

    products: dict[str, ProductRecord] = {}
    shoppers: dict[str, ShopperRecord] = {}
    purchase_counts: Counter[str] = Counter()
    face_shape_to_frame_shape: dict[str, Counter[str]] = defaultdict(Counter)
    total_rows = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            pid = (row.get("product_id") or "").strip()
            cid = (row.get("customer_id") or "").strip()
            if not pid or not cid:
                continue

            purchase_counts[pid] += 1
            fs = (row.get("face_shape") or "").strip()
            sh = (row.get("frame_shape") or "").strip()
            if fs and sh:
                face_shape_to_frame_shape[fs][sh] += 1

            if pid not in products:
                b_mm = _to_float(row.get("catalog_bridge_mm"))
                fw_mm = _to_float(row.get("catalog_frame_width_mm"))
                lw_mm = _to_float(row.get("catalog_lens_width_mm"))
                tl_mm = _to_float(row.get("catalog_temple_length_mm"))
                fsize = (row.get("frame_size") or "").strip()
                dirty: list[str] = []
                if b_mm is None or fw_mm is None or lw_mm is None or tl_mm is None:
                    dirty.append("missing_mm_dimensions")
                if not fsize:
                    dirty.append("missing_frame_size")
                if not (row.get("side_image_url") or "").strip():
                    dirty.append("missing_side_image")

                name = (row.get("product_name") or "").strip()
                color = (row.get("frame_color") or row.get("frame_colour") or "").strip()
                tcolor = (row.get("temple_colour") or row.get("temple_color") or "").strip()
                coll = (row.get("collection_group") or row.get("collection") or "").strip()
                cls_raw = (row.get("classification") or "eyeframe").strip()
                cat_raw = (row.get("category") or "").strip()
                category = _infer_category(cls_raw, cat_raw, name, coll)
                rx_types = (row.get("prescription_types") or "").strip()
                is_clip_on = any(k in f"{name} {coll}".lower() for k in ("clip-on", "clip on", "clipon", "switch", "magnetic clip"))
                is_polarized = ("polariz" in name.lower()) or ("polaris" in name.lower())
                supports_power = _infer_supports_power(rx_types, name, category)
                if "rose gold" in name.lower() and color.lower() == "gold":
                    dirty.append("flattened_color_rose_gold")

                products[pid] = ProductRecord(
                    product_id=pid,
                    product_name=name,
                    brand_name=(row.get("brand_name") or row.get("brand") or "").strip(),
                    collection_group=coll,
                    classification=cls_raw,
                    category=category,
                    product_gender=(row.get("product_gender") or row.get("gender") or "").strip(),
                    frame_shape=sh,
                    frame_type=(row.get("frame_type") or row.get("rim_type") or "").strip(),
                    frame_material=(row.get("frame_material") or "").strip(),
                    temple_material=(row.get("temple_material") or "").strip(),
                    frame_color=color,
                    temple_colour=tcolor,
                    frame_size=fsize,
                    size_code=(row.get("size_code") or "").strip(),
                    weight_g=_to_float(row.get("weight_g")),
                    weight_group=(row.get("weight_group") or "").strip(),
                    prescription_types=rx_types,
                    high_dia=_parse_bool_flag(row.get("high_dia")),
                    colour_variant_ids=_parse_variant_ids(row.get("colour_variant_ids")),
                    is_clip_on=is_clip_on,
                    is_polarized=is_polarized,
                    supports_power=supports_power,
                    market_price=_to_float(row.get("market_price") or row.get("market_price_inr")) or 0.0,
                    lenskart_price=_to_float(row.get("lenskart_price") or row.get("price_inr")) or 0.0,
                    image_url=(row.get("image_url") or row.get("front_image_url") or "").strip(),
                    side_image_url=(row.get("side_image_url") or "").strip(),
                    model_name=(row.get("model_name") or row.get("model_no") or "").strip(),
                    catalog_bridge_mm=b_mm,
                    catalog_frame_width_mm=fw_mm,
                    catalog_lens_width_mm=lw_mm,
                    catalog_temple_length_mm=tl_mm,
                    needs_store_check=("missing_mm_dimensions" in dirty or "missing_frame_size" in dirty),
                    dirty_flags=dirty,
                )

            if cid not in shoppers:
                pd_mm = _to_float(row.get("pd_mm"))
                fprop = (row.get("face_proportion") or "").strip()
                shoppers[cid] = ShopperRecord(
                    customer_id=cid,
                    customer_name=(row.get("customer_name") or "").strip(),
                    customer_gender=(row.get("customer_gender") or "").strip(),
                    age_years=_to_int(row.get("age_years")),
                    age_band=(row.get("age_band") or "").strip(),
                    zone=(row.get("zone") or "").strip(),
                    face_shape=fs,
                    skin_tone=(row.get("skin_tone") or "").strip(),
                    face_proportion=fprop,
                    brow_eye_gap=(row.get("brow_eye_gap") or "").strip(),
                    canthal_tilt=(row.get("canthal_tilt") or "").strip(),
                    nose_alar=(row.get("nose_alar") or "").strip(),
                    nose_length=(row.get("nose_length") or "").strip(),
                    philtrum=(row.get("philtrum") or "").strip(),
                    facial_hair=(row.get("facial_hair") or "").strip(),
                    pd_mm=pd_mm,
                    pd_band=(row.get("pd_band") or "").strip(),
                    vision=(row.get("vision") or "").strip(),
                    astigmatism=(row.get("astigmatism") or "").strip(),
                    sph_right=_to_float(row.get("sph_right")),
                    cyl_right=_to_float(row.get("cyl_right")),
                    axis_right=_to_float(row.get("axis_right")),
                    sph_left=_to_float(row.get("sph_left")),
                    cyl_left=_to_float(row.get("cyl_left")),
                    axis_left=_to_float(row.get("axis_left")),
                    inferred_size_band=_infer_size_band_from_pd(pd_mm, fprop),
                )

    for pid, cnt in purchase_counts.items():
        if pid in products:
            products[pid].purchase_count = cnt

    # Normalize empirical face_shape -> frame_shape lift table
    empirical_suits: dict[str, dict[str, float]] = {}
    for fs, counter in face_shape_to_frame_shape.items():
        tot = sum(counter.values()) or 1
        empirical_suits[fs] = {sh.lower().replace(" ", "_"): round(c / tot, 4) for sh, c in counter.items()}

    return {
        "total_rows": total_rows,
        "products": products,
        "shoppers": shoppers,
        "empirical_suits": empirical_suits,
    }
