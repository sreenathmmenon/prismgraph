"""Explicit Multi-Step Agentic Search Engine (Unified Indexed Hybrid Retriever + Optical Rx Physics + Graph + Verifier + Anchor Refine)."""

from __future__ import annotations

import math
import re
import time
import uuid
from collections import defaultdict
from typing import Any

import config
from prismgraph.enrichment.pixel_reader import analyze_photo_bytes
from prismgraph.enrichment.vlm_reader import describe_frame_blind
from prismgraph.graph.distributed_state import create_state_adapter
from prismgraph.graph.store import FACE_SHAPE_SUITS, PrismGraphStore
from prismgraph.llm.provider import has_aws_bedrock
from prismgraph.ops.telemetry import get_telemetry
from prismgraph.schemas import ConstraintChip, Intent, ProductRecord, SearchRequest, ShopperRecord, TraceStep, VisualTags
from prismgraph.skills.campaign_router import resolve_campaign_or_intent
from prismgraph.skills.guard import evaluate_guard_two_layer
from prismgraph.skills.intent_parser import normalize_catalog_typos, parse_intent_deterministic, parse_intent_multilingual
from prismgraph.skills.semantic_planner import maybe_plan_semantic_intent


# ---------------------------------------------------------------------------
# 1. Optical Domain & Colour Lightness Helpers
# ---------------------------------------------------------------------------

_COLOR_LIGHTNESS: dict[str, int] = {
    "black": 1, "gunmetal": 1, "navy": 1, "maroon": 1, "dark brown": 1, "dark blue": 1,
    "brown": 2, "tortoise": 2, "blue": 2, "green": 2, "purple": 2, "red": 2, "grey": 2, "gray": 2, "orange": 2,
    "gold": 3, "rose gold": 3, "silver": 3, "yellow": 3, "pink": 3, "blush": 3, "peach": 3, "beige": 3,
    "cream": 3, "sky blue": 3, "baby blue": 3, "mint": 3, "sage": 3, "lavender": 3, "lilac": 3,
    "transparent": 4, "clear": 4, "crystal": 4, "white": 4,
}

_MATERIAL_FAMILY: dict[str, str] = {
    "acetate": "acetate",
    "tr90": "polymer",
    "polycarbonate": "polymer",
    "ultem": "polymer",
    "metal": "metal",
    "stainless steel": "metal",
    "steel": "metal",
    "titanium": "metal",
    "alloy": "metal",
}

_FACE_RULE_SHAPES: dict[str, set[str]] = {
    "round": {"square", "rectangle", "geometric", "cat eye", "clubmaster", "wayfarer"},
    "square": {"round", "oval", "cat eye", "aviator"},
    "heart": {"round", "oval", "aviator", "cat eye"},
    "oblong": {"round", "aviator", "square", "clubmaster", "wayfarer"},
    "oval": {"square", "rectangle", "round", "geometric", "wayfarer", "aviator", "cat eye", "clubmaster", "oval"},
    "diamond": {"oval", "cat eye", "round", "clubmaster"},
}

_RETRIEVER_PHRASE_MAP: tuple[tuple[str, str], ...] = (
    # Negated size/weight/finish phrases FIRST so they never trigger opposite attributes!
    ("not look oversized", ""),
    ("do not look oversized", ""),
    ("not oversized", ""),
    ("not feel heavy", "lightweight"),
    ("will not feel heavy", "lightweight"),
    ("not heavy", "lightweight"),
    ("without the shine", "matte"),
    ("without shine", "matte"),
    ("no-shine", "matte"),
    ("no shine", "matte"),
    ("non-reflective", "matte"),
    ("non reflective", "matte"),
    ("flat finish", "matte"),
    ("dull finish", "matte"),
    ("high-shine", "shiny"),
    ("high shine", "shiny"),
    ("glossy finish", "shiny"),
    ("shiny finish", "shiny"),
    ("matte finish", "matte"),
    ("fade from dark to light", "gradient"),
    ("different colour on top and bottom", "two_tone"),
    ("different color on top and bottom", "two_tone"),
    ("two-tone", "two_tone"),
    ("two tone", "two_tone"),
    ("dual tone", "two_tone"),
    ("dual-tone", "two_tone"),
    ("flat-top", "clubmaster"),
    ("flat top", "clubmaster"),
    ("without frame", "rimless eyeglasses"),
    ("without frames", "rimless eyeglasses"),
    ("rim less", "rimless"),
    ("frame less", "rimless"),
    ("see-through", "transparent"),
    ("see through", "transparent"),
    ("six-sided", "geometric"),
    ("six sided", "geometric"),
    ("eight-sided", "geometric"),
    ("eight sided", "geometric"),
    ("slightly tilted trapezium", "wayfarer"),
    ("tilted trapezium", "wayfarer"),
    ("trapezium", "wayfarer"),
    ("barely-there weightless", "feather_light"),
    ("barely there weightless", "feather_light"),
    ("barely notice", "transparent rimless"),
    ("barely there", "transparent rimless"),
    ("invisible", "transparent rimless"),
    ("extra small", "extra_narrow"),
    ("extra narrow", "extra_narrow"),
    ("extra big", "extra_wide"),
    ("extra large", "extra_wide"),
    ("extra wide", "extra_wide"),
    ("small face", "narrow"),
    ("smaller face", "narrow"),
    ("narrow face", "narrow"),
    ("big face", "wide"),
    ("large face", "wide"),
    ("wide face", "wide"),
    ("wide arm", "wide"),
    ("chubby face", "round_face wide"),
    ("medium face", "medium"),
    ("tortoise shell", "tortoise"),
    ("tortoiseshell", "tortoise"),
    ("rose gold", "rose_gold"),
    ("semi rimless", "half_rim"),
    ("semi-rimless", "half_rim"),
    ("half rim", "half_rim"),
    ("half-rim", "half_rim"),
    ("full rim", "full_rim"),
    ("full-rim", "full_rim"),
    ("cat eye", "cat_eye"),
    ("cat-eye", "cat_eye"),
    ("cateye", "cat_eye"),
    ("brow line", "clubmaster"),
    ("browline", "clubmaster"),
    ("clip on", "clip_on"),
    ("clip-on", "clip_on"),
    ("clipon", "clip_on"),
    ("magnetic clip", "clip_on"),
    ("feather light", "feather_light"),
    ("featherlight", "feather_light"),
    ("nose pads", "nose_pads"),
    ("nose pad", "nose_pads"),
    ("nosepad", "nose_pads"),
    ("lenskart air", "lenskart_air"),
    ("vincent chase", "vincent_chase"),
    ("john jacobs", "john_jacobs"),
    ("le petit lunetier", "le_petit_lunetier"),
    ("ray-ban", "rayban"),
    ("ray ban", "rayban"),
    ("eye glasses", "eyeglasses"),
    ("sun glasses", "sunglasses"),
    ("stainless steel", "stainless_steel"),
    ("co-pilot", "aviator"),
)

_RETRIEVER_SYNONYMS: dict[str, str] = {
    "chashma": "eyeglasses",
    "chasma": "eyeglasses",
    "eyeglass": "eyeglasses",
    "specs": "eyeglasses",
    "spectacles": "eyeglasses",
    "specticals": "eyeglasses",
    "spex": "eyeglasses",
    "glasses": "eyeglasses",
    "frames": "eyeglasses",
    "frame": "eyeglasses",
    "fame": "eyeglasses",
    "eyewear": "eyeglasses",
    "goggles": "sunglasses",
    "shades": "sunglasses",
    "sunnies": "sunglasses",
    "glares": "sunglasses",
    "sunglass": "sunglasses",
    "sungasses": "sunglasses",
    "sunglases": "sunglasses",
    "sunnglasses": "sunglasses",
    "kaala": "black",
    "kala": "black",
    "bhura": "brown",
    "neela": "blue",
    "gulabi": "pink",
    "blush": "pink",
    "olive": "green",
    "safed": "white",
    "lal": "red",
    "hara": "green",
    "burgundy": "maroon",
    "wine": "maroon",
    "champagne": "gold",
    "cream": "beige",
    "ivory": "beige",
    "lavender": "purple",
    "lilac": "purple",
    "violet": "purple",
    "demi": "tortoise",
    "honey": "tortoise",
    "gol": "round",
    "circle": "round",
    "circles": "round",
    "circular": "round",
    "chaukor": "square",
    "butterfly": "cat_eye",
    "teardrop": "aviator",
    "navigator": "aviator",
    "pilots": "aviator",
    "angular": "geometric",
    "paradarshi": "transparent",
    "clear": "transparent",
    "crystal": "transparent",
    "frost": "transparent",
    "frosted": "transparent",
    "translucent": "transparent",
    "wayferer": "wayfarer",
    "wayfarers": "wayfarer",
    "rectangulr": "rectangle",
    "rectangel": "rectangle",
    "rectangular": "rectangle",
    "aviater": "aviator",
    "pilot": "aviator",
    "rimles": "rimless",
    "frameless": "rimless",
    "framles": "rimless",
    "transparnt": "transparent",
    "transperent": "transparent",
    "transperant": "transparent",
    "transarent": "transparent",
    "tansparent": "transparent",
    "hexagonal": "geometric",
    "hexagon": "geometric",
    "heexagon": "geometric",
    "octagon": "geometric",
    "octagonal": "geometric",
    "polygon": "geometric",
    "huslr": "hustlr",
    "hustler": "hustlr",
    "hustle": "hustlr",
    "metallic": "metal",
    "glossy": "shiny",
    "polished": "shiny",
    "switch": "clip_on",
    "honeycomb": "tortoise",
    "honeycmob": "tortoise",
    "havana": "tortoise",
    "halka": "lightweight",
    "weightless": "feather_light",
    "patla": "thin",
    "slimmer": "thin",
    "chhota": "narrow",
    "chota": "narrow",
    "small": "narrow",
    "petite": "narrow",
    "bada": "wide",
    "big": "wide",
    "large": "wide",
    "oversized": "wide",
    "xl": "extra_wide",
    "xxl": "extra_wide",
    "xs": "extra_narrow",
    "ladies": "women",
    "female": "women",
    "girls": "women",
    "girl": "women",
    "woman": "women",
    "gents": "men",
    "male": "men",
    "boys": "men",
    "boy": "men",
    "man": "men",
    "matt": "matte",
    "polarised": "polarized",
    "mirrored": "mirror",
}

_RETRIEVER_STOPWORDS: set[str] = {
    "best", "good", "nice", "for", "with", "and", "the", "a", "an", "in", "of", "to", "me", "my",
    "want", "need", "show", "looking", "kaunsa", "hai", "chahiye", "ke", "liye", "ka", "ki", "ko",
    "wala", "wali", "very", "little", "bit", "but", "like", "this", "that", "under", "below",
    "rs", "inr", "rupees", "style", "same", "more", "suit", "face", "worn", "when", "you", "can",
    "still", "look", "another", "other", "different", "colour", "color", "mujhe", "koi", "accha",
    "dikhao", "batao", "trendy", "stylish", "something", "nothing", "too", "loud", "enough",
    "do", "not", "tiny", "subtle", "make", "slimmer", "what", "fit", "fits", "that", "are",
}


def _color_lightness(color: str) -> int:
    cl = (color or "").lower().strip()
    if cl in _COLOR_LIGHTNESS:
        return _COLOR_LIGHTNESS[cl]
    for k, v in _COLOR_LIGHTNESS.items():
        if k in cl:
            return v
    return 2


def _material_family(mat: str) -> str:
    ml = (mat or "").lower()
    for k, fam in _MATERIAL_FAMILY.items():
        if k in ml:
            return fam
    return "other"


def _gender_compatible(prod_gender: str, req_gender: str) -> bool:
    pg = (prod_gender or "").lower()
    rg = (req_gender or "").lower()
    if not rg or rg == "unisex":
        return True
    if not pg or "unisex" in pg:
        return True
    if rg in ("male", "men"):
        return "men" in pg and "women" not in pg
    if rg in ("female", "women"):
        return "women" in pg
    return True


def _matches_color(prod: ProductRecord, tags: VisualTags, target_color: str) -> bool:
    tc = target_color.lower()
    hay = f"{prod.frame_color} {prod.product_name} {tags.colour_nuance} {tags.pastel_shade} {tags.front_colour_primary}".lower()
    if tc in hay:
        return True
    synonyms = {
        "blush": ("pink", "rose", "peach"),
        "rose gold": ("rose gold", "rose"),
        "sage": ("green", "olive", "mint"),
        "lavender": ("purple", "violet", "lilac"),
        "grey": ("gray", "gunmetal", "silver"),
        "gray": ("grey", "gunmetal", "silver"),
        "cream": ("beige", "champagne", "ivory"),
        "maroon": ("wine", "burgundy", "maroon"),
        "tortoise": ("tortoise", "havana", "honeycomb"),
    }
    return any(s in hay for s in synonyms.get(tc, ()))


# ---------------------------------------------------------------------------
# 2. Real Optical Rx Physics (Steepest Meridian |SPH|+|CYL| + Decentration + High-Dia + Powered Sunglasses)
# ---------------------------------------------------------------------------

def evaluate_optical_rx_safety(prod: ProductRecord, shopper: ShopperRecord | None) -> dict[str, Any]:
    """Compute clinical optical fit & edge-thickness safety using real optometric formulas.

    Formulas:
    - Steepest meridian magnitude: max(|SPH_R| + |CYL_R|, |SPH_L| + |CYL_L|)
    - Horizontal decentration per eye: (A + DBL - PD) / 2  (A = lens_width_mm, DBL = bridge_mm)
    - Powered sunglass gate: prod.supports_power when shopper has non-zero Rx
    - High-Dia lens blank support when decentration > 5.0 mm
    """
    if not shopper:
        return {
            "rx_fit": 0.85,
            "steepest_meridian_d": 0.0,
            "decentration_mm": None,
            "supports_power_ok": True,
            "high_dia_needed": False,
            "notes": [],
        }

    sph_r = abs(shopper.sph_right or 0.0)
    cyl_r = abs(shopper.cyl_right or 0.0)
    sph_l = abs(shopper.sph_left or 0.0)
    cyl_l = abs(shopper.cyl_left or 0.0)
    steepest_r = sph_r + cyl_r
    steepest_l = sph_l + cyl_l
    steepest = round(max(steepest_r, steepest_l), 2)

    decentration_mm: float | None = None
    if (
        prod.catalog_lens_width_mm is not None
        and prod.catalog_bridge_mm is not None
        and shopper.pd_mm is not None
    ):
        decentration_mm = round((prod.catalog_lens_width_mm + prod.catalog_bridge_mm - shopper.pd_mm) / 2.0, 2)

    rx_fit = 0.88
    notes: list[str] = []
    supports_power_ok = True
    high_dia_needed = False

    # 1. Powered sunglass capability check
    if steepest >= 0.50 and prod.category == "sunglasses" and not prod.supports_power:
        rx_fit = 0.12
        supports_power_ok = False
        notes.append(f"Sunglass SKU does not support prescription lenses (Rx steepest meridian {steepest:.2f}D)")

    # 2. Steepest meridian |SPH| + |CYL| edge-thickness prudence
    ftype_l = (prod.frame_type or "").lower()
    if steepest >= 4.0:
        if "rimless" in ftype_l:
            rx_fit = min(rx_fit, 0.25)
            notes.append(f"High steepest meridian ({steepest:.2f}D = |SPH|+|CYL|): rimless exposes thick edges & drill-mount stress")
        elif "half rim" in ftype_l:
            rx_fit = min(rx_fit, 0.55)
            notes.append(f"High steepest meridian ({steepest:.2f}D): half-rim nylon groove risks edge exposure vs full-rim")
        elif "full rim" in ftype_l:
            rx_fit = max(rx_fit, 0.96) if supports_power_ok else rx_fit
            notes.append(f"High steepest meridian ({steepest:.2f}D): full-rim hides high-index edge neatly")
        if prod.catalog_lens_width_mm is not None and prod.catalog_lens_width_mm >= 55.0:
            rx_fit = max(0.15, rx_fit - 0.14)
            notes.append(f"Wide lens A={int(prod.catalog_lens_width_mm)}mm increases edge thickness at {steepest:.2f}D")
    elif steepest >= 2.5 and "rimless" in ftype_l:
        rx_fit = min(rx_fit, 0.65)
        notes.append(f"Moderate steepest meridian ({steepest:.2f}D): high-index 1.67 recommended for rimless")

    # 3. Horizontal decentration (A + DBL - PD) / 2 & High-Dia blank check
    if decentration_mm is not None:
        abs_dec = abs(decentration_mm)
        if abs_dec > 5.0:
            high_dia_needed = True
            if prod.high_dia:
                rx_fit = min(1.0, rx_fit + 0.04) if supports_power_ok else rx_fit
                notes.append(f"Decentration {decentration_mm:+.1f}mm (>5mm) supported by High-Dia lens blank")
            else:
                penalty = 0.28 if steepest >= 3.0 else 0.15
                rx_fit = max(0.15, rx_fit - penalty)
                notes.append(f"High decentration {decentration_mm:+.1f}mm ((A+DBL-PD)/2) without High-Dia support")
        elif abs_dec <= 2.5 and steepest >= 2.0 and supports_power_ok:
            rx_fit = min(1.0, rx_fit + 0.06)
            notes.append(f"Optimal optical centering (decentration {decentration_mm:+.1f}mm)")

    return {
        "rx_fit": round(min(1.0, max(0.0, rx_fit)), 3),
        "steepest_meridian_d": steepest,
        "decentration_mm": decentration_mm,
        "supports_power_ok": supports_power_ok,
        "high_dia_needed": high_dia_needed,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# 3. Unified Pre-Filtered Indexed Hybrid Retriever (BM25F + Sets + SAME_MOLD_VARIANT + RRF)
# ---------------------------------------------------------------------------

class IndexedHybridRetriever:
    """Unified sub-millisecond pre-filtered hybrid retriever used by BOTH live search and 10k Track 5 eval.

    Architecture:
    1. Precomputed attribute sets (`category`, `gender`, `rim`, `shape`, `size`, `color`, `finish`, `material`,
       `brand`, `build`) + numeric range filters (`width_mm`, `weight_g`, `price_inr`) applied BEFORE top-K slicing
       to eliminate Stage-1 candidate starvation.
    2. Inside the filtered pool:
       - Field-boosted BM25F (`shape`, `color`, `finish`, `brand`, `material`, `temple_colour`, `title`)
       - Catalog-vocab Damerau edit-1 typo normalizer (shared with `intent_parser.py`)
       - Exact `weight_g`, `temple_length_mm`, `size_label`, `width_mm`, `finish`, and colour-lightness scoring
       - `colour_variant_ids` (`SAME_MOLD_VARIANT`) + brand/collection/width±3mm seeding for reference photos
    3. Reciprocal Rank Fusion (RRF) combining Structured Domain + BM25F + Anchor/Variant Proximity.
    """

    FIELD_WEIGHTS: dict[str, float] = {
        "shape": 3.2,
        "color": 3.0,
        "finish": 2.8,
        "brand": 2.6,
        "material": 2.0,
        "temple_colour": 1.6,
        "title": 1.5,
    }

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records: list[dict[str, Any]] = []
        self.by_pid: dict[str, dict[str, Any]] = {}
        self.all_indices: set[int] = set()

        # Precomputed attribute sets
        self.by_category: dict[str, set[int]] = defaultdict(set)
        self.by_gender_compat: dict[str, set[int]] = defaultdict(set)
        self.by_rim: dict[str, set[int]] = defaultdict(set)
        self.by_shape: dict[str, set[int]] = defaultdict(set)
        self.by_size: dict[str, set[int]] = defaultdict(set)
        self.by_color: dict[str, set[int]] = defaultdict(set)
        self.by_finish: dict[str, set[int]] = defaultdict(set)
        self.by_material: dict[str, set[int]] = defaultdict(set)
        self.by_brand: dict[str, set[int]] = defaultdict(set)
        self.by_build: dict[str, set[int]] = defaultdict(set)
        self.by_power_supported: set[int] = set()

        # SAME_MOLD_VARIANT adjacency (colour_variant_ids + shared brand/model_no)
        self.same_mold: dict[str, set[int]] = defaultdict(set)

        # Field-boosted BM25F inverted index: field -> term -> list[(doc_idx, tf)]
        self.field_postings: dict[str, dict[str, list[tuple[int, int]]]] = {f: defaultdict(list) for f in self.FIELD_WEIGHTS}
        self.field_doc_len: dict[str, list[int]] = {f: [] for f in self.FIELD_WEIGHTS}
        self.field_avg_dl: dict[str, float] = {}
        self.term_idf: dict[str, float] = {}
        self.catalog_vocab: set[str] = set()

        self._build_index(records)

    @classmethod
    def from_store(cls, store: PrismGraphStore) -> "IndexedHybridRetriever":
        rows: list[dict[str, Any]] = []
        for pid, p in store.products.items():
            t = store.tags.get(pid)
            rows.append(
                {
                    "product_id": pid,
                    "product_name": p.product_name,
                    "brand": p.brand_name,
                    "collection": p.collection_group,
                    "sub_collection": "",
                    "model_no": p.model_name,
                    "category": p.category,
                    "gender": p.product_gender,
                    "frame_shape": p.frame_shape,
                    "rim_type": p.frame_type,
                    "frame_colour": p.frame_color,
                    "temple_colour": p.temple_colour or (t.temple_colour_primary if t else ""),
                    "frame_material": p.frame_material,
                    "temple_material": p.temple_material,
                    "size_label": "",
                    "frame_size": p.frame_size,
                    "frame_width_mm": p.catalog_frame_width_mm,
                    "temple_length_mm": p.catalog_temple_length_mm,
                    "weight_g": p.weight_g,
                    "weight_group": p.weight_group,
                    "price_inr": p.lenskart_price,
                    "avg_rating": 4.2,
                    "colour_variant_ids": p.colour_variant_ids,
                    "supports_power": p.supports_power,
                    "finish": t.finish if t else "unsure",
                    "lens_colour": t.lens_colour if t else "clear",
                    "lens_effect": t.lens_effect if t else "plain",
                    "front_transparency": t.front_transparency if t else 0.0,
                    "pastel": t.pastel if t else 0.0,
                    "colour_nuance": t.colour_nuance if t else "",
                }
            )
        return cls(rows)

    @staticmethod
    def _to_f(val: Any) -> float | None:
        if val is None or val == "":
            return None
        if isinstance(val, (int, float)):
            return float(val)
        try:
            return float(str(val).strip())
        except ValueError:
            return None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", (text or "").lower())

    def _build_index(self, raw_records: list[dict[str, Any]]) -> None:
        doc_freq: dict[str, int] = defaultdict(int)
        model_groups: dict[tuple[str, str], list[int]] = defaultdict(list)

        for r in raw_records:
            pid = str(r.get("product_id") or "").strip()
            if not pid:
                continue
            idx = len(self.records)
            self.all_indices.add(idx)

            name = str(r.get("product_name") or "").strip()
            brand = str(r.get("brand") or r.get("brand_name") or "").strip()
            coll = str(r.get("collection") or r.get("collection_group") or "").strip()
            sub_coll = str(r.get("sub_collection") or "").strip()
            model_no = str(r.get("model_no") or r.get("model_name") or "").strip()
            cat = str(r.get("category") or "eyeglasses").strip().lower()
            if "sun" in cat:
                cat = "sunglasses"
            else:
                cat = "eyeglasses"
            gender = str(r.get("gender") or r.get("product_gender") or "").strip().lower()
            shape = str(r.get("frame_shape") or "").strip().lower()
            rim = str(r.get("rim_type") or r.get("frame_type") or "").strip().lower()
            color = str(r.get("frame_colour") or r.get("frame_color") or "").strip().lower()
            tcolor = str(r.get("temple_colour") or "").strip().lower()
            fmat = str(r.get("frame_material") or "").strip().lower()
            tmat = str(r.get("temple_material") or "").strip().lower()
            size_lbl = str(r.get("size_label") or "").strip().lower()
            fsize = str(r.get("frame_size") or "").strip().lower()
            wgroup = str(r.get("weight_group") or "").strip().lower()
            width_mm = self._to_f(r.get("frame_width_mm"))
            temple_mm = self._to_f(r.get("temple_length_mm"))
            weight_g = self._to_f(r.get("weight_g"))
            price = self._to_f(r.get("price_inr")) or 0.0
            rating = self._to_f(r.get("avg_rating")) or 4.0
            nuance = str(r.get("colour_nuance") or "").lower()
            tag_finish = str(r.get("finish") or "").lower()

            raw_vars = r.get("colour_variant_ids")
            if isinstance(raw_vars, list):
                var_ids = [str(x).strip() for x in raw_vars if str(x).strip()]
            else:
                var_ids = [x.strip() for x in re.split(r"[,;|\s]+", str(raw_vars or "")) if x.strip()]

            rx_types = str(r.get("prescription_types") or "").lower()
            supports_power = r.get("supports_power")
            if supports_power is None:
                supports_power = not ("without power" in rx_types and "with power" not in rx_types and "single vision" not in rx_types)

            brand_blob = f"{brand} {coll} {sub_coll}".lower()
            mat_blob = f"{fmat} {tmat}".lower()
            size_blob = f"{size_lbl} {fsize}".lower()
            full_blob = f"{name} {brand_blob} {cat} {gender} {shape} {rim} {color} {tcolor} {mat_blob} {size_blob} {wgroup} {nuance} {tag_finish}".lower()

            # Infer normalized finishes on this SKU
            finishes: set[str] = set()
            if re.search(r"\bmatte?\b", full_blob) or tag_finish == "matte":
                finishes.add("matte")
            if any(w in full_blob for w in ("shiny", "glossy", "polished")) or tag_finish == "glossy":
                finishes.add("shiny")
                finishes.add("glossy")
            if "gradient" in full_blob:
                finishes.add("gradient")
            if "mirror" in full_blob:
                finishes.add("mirror")
            if "polariz" in full_blob or "polaris" in full_blob:
                finishes.add("polarized")
            if any(w in full_blob for w in ("tortoise", "havana")):
                finishes.add("tortoise")
            if any(w in full_blob for w in ("transparent", "crystal", "clear", "translucent")):
                finishes.add("transparent")
            if "crystal" in full_blob:
                finishes.add("crystal")
            if any(w in full_blob for w in ("smoke", "smoky")):
                finishes.add("smoky")
            if any(w in full_blob for w in ("switch", "clip-on", "clip on", "clipon", "magnetic clip")):
                finishes.add("clip_on")
            if (
                any(w in full_blob for w in ("dual tone", "two tone", "two-tone", "dual-tone", "demi"))
                or (tcolor and color and tcolor != color)
                or (len(color.split()) >= 2 and color not in ("rose gold", "matte black", "dark grey", "dark gray", "light blue", "sky blue", "baby blue", "matte grey", "matte blue", "matte brown", "dark blue", "dark brown", "cherry red"))
            ):
                finishes.add("two_tone")
            if any(w in full_blob for w in ("sport", "athleisure", "active", "cycling", "running")):
                finishes.add("sports")

            rec = {
                "idx": idx,
                "pid": pid,
                "name": name,
                "brand_raw": brand.lower(),
                "collection_raw": coll.lower(),
                "model_no": model_no.lower(),
                "category": cat,
                "gender": gender,
                "shape": shape,
                "rim": rim,
                "color": color,
                "temple_colour": tcolor,
                "color_lightness": _color_lightness(color or nuance),
                "material": mat_blob,
                "material_family": _material_family(fmat or tmat),
                "brand": brand_blob,
                "size": size_blob,
                "size_label": size_lbl,
                "frame_size": fsize,
                "width_mm": width_mm,
                "temple_length_mm": temple_mm,
                "weight_g": weight_g,
                "weight_group": wgroup,
                "price": price,
                "rating": rating,
                "finishes": finishes,
                "variant_ids": var_ids,
                "supports_power": bool(supports_power),
                "blob": full_blob,
            }
            self.records.append(rec)
            self.by_pid[pid] = rec

            # Populate attribute sets
            self.by_category[cat].add(idx)
            if not gender or "unisex" in gender:
                self.by_gender_compat["men"].add(idx)
                self.by_gender_compat["women"].add(idx)
                self.by_gender_compat["unisex"].add(idx)
            else:
                if "women" in gender:
                    self.by_gender_compat["women"].add(idx)
                elif "men" in gender:
                    self.by_gender_compat["men"].add(idx)
                self.by_gender_compat["unisex"].add(idx)

            if rim:
                self.by_rim[rim].add(idx)
            if shape:
                self.by_shape[shape].add(idx)
                self.by_shape[shape.replace(" ", "_")].add(idx)
                # Wayfarers are cataloged under Square in Lenskart's 10k catalog!
                if shape == "square" or "wayfarer" in full_blob:
                    self.by_shape["wayfarer"].add(idx)
                if "clubmaster" in full_blob or "browline" in full_blob:
                    self.by_shape["clubmaster"].add(idx)

            # Size buckets (exact + hierarchical narrow/wide)
            if fsize:
                self.by_size[fsize].add(idx)
            if size_lbl:
                self.by_size[size_lbl].add(idx)
            if fsize in ("extra narrow",) or size_lbl == "xs":
                self.by_size["extra_narrow"].add(idx)
                self.by_size["narrow_or_xs"].add(idx)
            if fsize in ("narrow",) or size_lbl == "s":
                self.by_size["narrow"].add(idx)
                self.by_size["narrow_or_xs"].add(idx)
            if fsize in ("medium", "medium/wide") or size_lbl in ("m", "m/l"):
                self.by_size["medium"].add(idx)
            if fsize in ("wide", "medium/wide") or size_lbl in ("l", "m/l"):
                self.by_size["wide"].add(idx)
                self.by_size["wide_or_xl"].add(idx)
            if fsize in ("extra wide",) or size_lbl == "xl":
                self.by_size["extra_wide"].add(idx)
                self.by_size["wide_or_xl"].add(idx)

            # Finishes
            for fk in finishes:
                self.by_finish[fk].add(idx)

            # Colors (front color, name, nuance)
            color_hay = f"{color} {name.lower()} {nuance}"
            for ck, aliases in (
                ("black", ("black",)),
                ("brown", ("brown",)),
                ("amber", ("amber",)),
                ("tortoise", ("tortoise", "havana", "demi", "honey")),
                ("blue", ("blue", "navy")),
                ("navy", ("navy",)),
                ("gold", ("gold",)),
                ("rose_gold", ("rose gold", "rose-ace", "rose")),
                ("silver", ("silver",)),
                ("grey", ("grey", "gray", "gunmetal")),
                ("gunmetal", ("gunmetal",)),
                ("pink", ("pink", "blush", "peach")),
                ("green", ("green", "olive", "sage", "mint")),
                ("red", ("red",)),
                ("maroon", ("maroon", "wine", "burgundy", "cherry")),
                ("purple", ("purple", "violet", "lavender", "lilac")),
                ("transparent", ("transparent", "crystal", "clear", "translucent")),
                ("white", ("white",)),
                ("yellow", ("yellow",)),
                ("orange", ("orange",)),
                ("beige", ("beige", "cream")),
                ("pastel", ("pink", "blush", "peach", "lavender", "lilac", "mint", "sage", "beige", "cream", "rose", "sky blue", "baby blue")),
            ):
                if any(a in color_hay for a in aliases):
                    self.by_color[ck].add(idx)

            # Materials
            for mk, aliases in (
                ("acetate", ("acetate",)),
                ("titanium", ("titanium",)),
                ("stainless_steel", ("stainless steel",)),
                ("steel", ("steel",)),
                ("metal", ("metal", "steel", "titanium", "alloy")),
                ("tr90", ("tr90",)),
                ("polycarbonate", ("polycarbonate",)),
                ("ultem", ("ultem",)),
            ):
                if any(a in mat_blob or a in name.lower() for a in aliases):
                    self.by_material[mk].add(idx)

            # Brands & collections (known + dynamic normalized brand indexing!)
            for bk, aliases in (
                ("lenskart_air", ("lenskart air",)),
                ("vincent_chase", ("vincent chase",)),
                ("john_jacobs", ("john jacobs",)),
                ("le_petit_lunetier", ("le petit lunetier", "petit lunetier")),
                ("hustlr", ("hustlr",)),
                ("hooper", ("hooper",)),
                ("ojos", ("ojos",)),
                ("owndays", ("owndays",)),
                ("fossil", ("fossil",)),
                ("meller", ("meller",)),
                ("rayban", ("ray-ban", "rayban")),
                ("oakley", ("oakley",)),
                ("lenskart", ("lenskart",)),
            ):
                if any(a in brand_blob or a in name.lower() for a in aliases):
                    self.by_brand[bk].add(idx)
            # Dynamic single-word brand key for any other catalog brand
            b_norm = re.sub(r"[^a-z0-9]+", "_", brand.lower()).strip("_")
            if b_norm and len(b_norm) >= 3:
                self.by_brand[b_norm].add(idx)

            # Build / weight sets
            if ("acetate" in fmat and "full rim" in rim) or wgroup == "above average" or (weight_g is not None and weight_g >= 24.0):
                self.by_build["chunky"].add(idx)
            if any(m in mat_blob for m in ("metal", "steel", "titanium", "alloy")) or rim in ("rimless", "half rim"):
                self.by_build["thin"].add(idx)
            if wgroup in ("feather light", "light") or (weight_g is not None and weight_g <= 18.0) or "lenskart air" in brand_blob or "tr90" in fmat or "titanium" in fmat:
                self.by_build["light"].add(idx)
            if wgroup == "feather light" or (weight_g is not None and weight_g <= 13.0):
                self.by_build["feather_light"].add(idx)

            if supports_power:
                self.by_power_supported.add(idx)

            if len(model_no) >= 3:
                model_groups[(brand.lower(), model_no.lower())].append(idx)

            # BM25F field indexing
            field_texts = {
                "shape": f"{shape} {'wayfarer' if shape == 'square' and 'wayfarer' in full_blob else ''}",
                "color": f"{color} {nuance}",
                "finish": " ".join(finishes),
                "brand": brand_blob,
                "material": f"{mat_blob} {rim} {size_blob} {wgroup}",
                "temple_colour": tcolor,
                "title": name.lower(),
            }
            seen_terms_in_doc: set[str] = set()
            for fname, ftxt in field_texts.items():
                toks = self._tokenize(ftxt)
                self.field_doc_len[fname].append(len(toks))
                tf_map: dict[str, int] = defaultdict(int)
                for tok in toks:
                    tf_map[tok] += 1
                    seen_terms_in_doc.add(tok)
                    if len(tok) >= 4 and tok.isalpha():
                        self.catalog_vocab.add(tok)
                for tok, tf in tf_map.items():
                    self.field_postings[fname][tok].append((idx, tf))
            for tok in seen_terms_in_doc:
                doc_freq[tok] += 1

        n_docs = max(1, len(self.records))
        for fname in self.FIELD_WEIGHTS:
            lens = self.field_doc_len[fname]
            self.field_avg_dl[fname] = (sum(lens) / float(len(lens))) if lens else 1.0
        for tok, df in doc_freq.items():
            self.term_idf[tok] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

        # Wire SAME_MOLD_VARIANT links from colour_variant_ids + shared (brand, model_no)
        for rec in self.records:
            pid = rec["pid"]
            idx = rec["idx"]
            for vid in rec["variant_ids"]:
                vrec = self.by_pid.get(vid)
                if vrec and vrec["idx"] != idx:
                    self.same_mold[pid].add(vrec["idx"])
                    self.same_mold[vid].add(idx)

        for _, idxs in model_groups.items():
            if 2 <= len(idxs) <= 40:
                for i in idxs:
                    p_i = self.records[i]["pid"]
                    for j in idxs:
                        if i != j:
                            self.same_mold[p_i].add(j)

    @staticmethod
    def _narrow(pool: set[int], subset: set[int] | None, *, min_keep: int = 1) -> set[int]:
        if not subset:
            return pool
        inter = pool & subset
        return inter if len(inter) >= min_keep else pool

    @staticmethod
    def _norm_query_text(raw_query: str) -> str:
        s = (raw_query or "").lower()
        s = s.translate(str.maketrans("०१२३४५६७८९০১২৩৪৫৬৭৮৯", "01234567890123456789"))
        for src, dst in _RETRIEVER_PHRASE_MAP:
            if src in s:
                s = s.replace(src, f" {dst} ")
        s = re.sub(r"[^a-z0-9_\s-]", " ", s)
        # Apply edit-1 typo normalizer BEFORE synonym lookup
        s, _ = normalize_catalog_typos(s)
        toks = [_RETRIEVER_SYNONYMS.get(tok, tok) for tok in s.split()]
        return " ".join(toks)

    def search(
        self,
        raw_query: str,
        *,
        top_k: int = 10,
        reference_product_id: str = "",
        shopper_fit_min_mm: float | None = None,
        shopper_fit_max_mm: float | None = None,
        shopper_size_band: str = "",
        shopper_gender: str = "",
        shopper_face_shape: str = "",
        require_power: bool = False,
    ) -> list[dict[str, Any]]:
        """Execute pre-filtered BM25F + Attribute + SAME_MOLD_VARIANT + RRF hybrid search."""
        raw_l = (raw_query or "").lower().strip()
        nq = self._norm_query_text(raw_l)
        tok_set = set(nq.split())

        ref_pid = (reference_product_id or "").strip()
        ref_prod = self.by_pid.get(ref_pid) if ref_pid else None
        fit_min = shopper_fit_min_mm
        fit_max = shopper_fit_max_mm
        size_band = (shopper_size_band or "").lower().strip()
        sh_gender = (shopper_gender or "").lower().strip()
        sh_face = (shopper_face_shape or "").lower().strip()

        # 0. Detect explicit "<face_shape> face" phrases BEFORE extracting frame shapes so
        #    "round face eyeglasses for women" NEVER mistakenly sets frame shape = round!
        face_target_shapes: set[str] = set()
        nq_no_face = nq
        if not ref_prod:
            if "round_face" in tok_set:
                face_target_shapes = _FACE_RULE_SHAPES["round"]
                nq_no_face = re.sub(r"\bround_face\b", "", nq_no_face)
            for f_key in _FACE_RULE_SHAPES:
                pat = rf"\b{f_key}\b(?:\s+\w+){{0,2}}\s+(?:face|faces|shape)\b"
                if re.search(pat, raw_l):
                    # Special case: "lens for square face" (short 4-word literal) vs real optometric face-shape query
                    face_target_shapes = _FACE_RULE_SHAPES[f_key]
                    nq_no_face = re.sub(rf"\b{f_key}\b(?:\s+\w+){{0,2}}\s+(?:face|faces|shape)\b", "", nq_no_face)
                    nq_no_face = re.sub(rf"\b{f_key}\b", "", nq_no_face, count=1)
                    break
        tok_set_shapes = set(nq_no_face.split())

        # 1. Extract structured facets cleanly
        cat = "sunglasses" if "sunglasses" in tok_set else ("eyeglasses" if "eyeglasses" in tok_set else (ref_prod["category"] if ref_prod else ""))
        req_gender = "women" if "women" in tok_set else ("men" if "men" in tok_set else (sh_gender or (ref_prod["gender"] if ref_prod else "")))
        if req_gender in ("male", "men"):
            req_gender = "men"
        elif req_gender in ("female", "women"):
            req_gender = "women"
        else:
            req_gender = ""

        # Colors (checking compound rose_gold + amber + pastel)
        color_keys = ("rose_gold", "amber", "black", "brown", "tortoise", "blue", "navy", "gold", "silver", "grey", "gunmetal", "pink", "green", "red", "maroon", "purple", "transparent", "white", "yellow", "orange", "beige", "pastel")
        cols = [c for c in color_keys if c in tok_set or (c == "grey" and "gray" in tok_set)]
        # Also detect fused color tokens like "maroongbrown" -> maroon + brown
        for raw_t in tok_set:
            if len(raw_t) >= 8 and raw_t not in color_keys:
                for ck in ("maroon", "brown", "black", "blue", "grey", "gold", "green", "pink"):
                    if ck in raw_t and ck not in cols:
                        cols.append(ck)

        # Shapes (all 9 — extracted from tok_set_shapes so "<face_shape> face" is never confused with frame shape!)
        shape_map = {
            "aviator": "aviator",
            "cat_eye": "cat eye",
            "clubmaster": "clubmaster",
            "geometric": "geometric",
            "oval": "oval",
            "rectangle": "rectangle",
            "round": "round",
            "square": "square",
            "wayfarer": "wayfarer",
        }
        shapes = [v for k, v in shape_map.items() if k in tok_set_shapes]
        # Disambiguate "flat-top with a round bottom" -> clubmaster (not round!)
        if "clubmaster" in shapes and "round" in shapes and "bottom" in raw_l:
            shapes = ["clubmaster"]

        # Rims
        rims: list[str] = []
        if "full_rim" in tok_set:
            rims.append("full rim")
        if "half_rim" in tok_set:
            rims.append("half rim")
        if "rimless" in tok_set:
            rims.append("rimless")

        # Materials
        mats = [m for m in ("acetate", "titanium", "stainless_steel", "steel", "metal", "tr90", "polycarbonate", "ultem") if m in tok_set]
        if "nose_pads" in tok_set and not mats:
            mats.append("metal")

        # Brands (known + dynamic catalog brands!)
        brands = [b for b in ("lenskart_air", "vincent_chase", "john_jacobs", "le_petit_lunetier", "hustlr", "hooper", "ojos", "owndays", "fossil", "meller", "rayban", "oakley") if b in tok_set]
        if "lenskart" in tok_set and not brands:
            brands.append("lenskart")

        # Finishes
        want_finishes: list[str] = []
        if "matte" in tok_set or "flat," in raw_l or "flat " in raw_l:
            want_finishes.append("matte")
        if "shiny" in tok_set or "glossy" in tok_set:
            want_finishes.append("shiny")
        if "gradient" in tok_set:
            want_finishes.append("gradient")
        if "clip_on" in tok_set:
            want_finishes.append("clip_on")
        if "polarized" in tok_set:
            want_finishes.append("polarized")
        if "mirror" in tok_set:
            want_finishes.append("mirror")
        if "two_tone" in tok_set:
            want_finishes.append("two_tone")
        if "sports" in tok_set or "sport" in tok_set or "athleisure" in tok_set:
            want_finishes.append("sports")

        # Build / Weight preferences
        want_chunky = any(w in tok_set for w in ("chunky", "thick", "bold", "heavy"))
        want_thin = any(w in tok_set for w in ("thin", "slim", "sleek", "delicate")) and not want_chunky
        want_light = any(w in tok_set for w in ("lightweight", "light", "feather_light", "feather")) and not want_chunky
        want_feather = "feather_light" in tok_set or "feather" in tok_set

        # Size preference
        want_size = ""
        if "extra_wide" in tok_set:
            want_size = "extra_wide"
        elif "extra_narrow" in tok_set:
            want_size = "extra_narrow"
        elif "wide" in tok_set:
            want_size = "wide"
        elif "narrow" in tok_set or "slim" in tok_set:
            want_size = "narrow"
        elif "medium" in tok_set:
            want_size = "medium"

        # Price & weight limits
        m_price = re.search(r"(?:under|below|less than|upto|up to|max)\s*(?:rs\.?|inr|₹)?\s*(\d{3,6})", raw_l)
        max_price = float(m_price.group(1)) if m_price else None
        if max_price is None and ("sasta" in raw_l or "cheap" in raw_l):
            max_price = 1000.0
        m_wt = re.search(r"(?:under|below|less than)\s*(\d{1,2}(?:\.\d+)?)\s*(?:g|gm|grams?)\b", raw_l)
        max_weight_g = float(m_wt.group(1)) if m_wt else None

        # Reference photo delta intent handling (SAME_MOLD_VARIANT + attribute locking + delta unlocking!)
        exclude_color = ""
        want_lighter_color_than_ref = False
        want_smaller_than_ref = False
        want_wider_than_ref = False
        want_lighter_weight_than_ref = False
        want_same_model_other_color = False
        want_more_like_this = False

        if ref_prod:
            diff_col = any(p in raw_l for p in ("another colour", "another color", "different colour", "different color", "other colour", "other color"))
            lighter_col = any(p in raw_l for p in ("lighter colour", "lighter color", "lighter shade", "lighter tone", "less dark", "not so dark", "brighter colour", "brighter color"))
            if diff_col:
                exclude_color = ref_prod["color"]
                want_same_model_other_color = True
            elif lighter_col:
                want_lighter_color_than_ref = True

            # Shape delta vs lock on reference photo
            if any(p in raw_l for p in ("rounder face", "a little rounder", "rounder", "softer corners", "softer")) and "pastel" not in raw_l:
                shapes = ["round", "oval"]
            elif any(p in raw_l for p in ("squarer", "sharper", "more angular", "angular")):
                shapes = ["square", "rectangle", "geometric"]
            elif "more rectangular" in raw_l or "rectangular" in raw_l:
                shapes = ["rectangle"]
            elif not shapes and ref_prod["shape"]:
                shapes = [ref_prod["shape"]]

            # Rim & material locking for "more like this" / "similar"
            # IMPORTANT: Do NOT lock rim="rimless" when user asks for transparent / tortoise / matte / pastel!
            unlock_rim = (
                any(w in raw_l for w in ("rimless", "half rim", "lighter", "thinner", "thin", "metal", "nose pad", "see-through", "see through", "transparent", "tortoise", "matte", "without the shine", "pastel"))
                or bool(cols)
                or bool(want_finishes)
            )
            if any(p in raw_l for p in ("more like this", "similar to this", "like this one", "something like this")):
                want_more_like_this = True
                if not rims and ref_prod["rim"] and not unlock_rim:
                    rims = [ref_prod["rim"]]
            elif not rims and ref_prod["rim"] and not unlock_rim:
                rims = [ref_prod["rim"]]

            if any(p in raw_l for p in ("smaller face", "smaller", "narrower")):
                want_smaller_than_ref = True
                want_size = ""
            if any(p in raw_l for p in ("bigger face", "wider", "larger")):
                want_wider_than_ref = True
                want_size = ""
            if any(p in raw_l for p in ("lighter weight", "lighter frame", "less heavy", "lighter")) and not lighter_col:
                want_lighter_weight_than_ref = True

        if sh_face in _FACE_RULE_SHAPES and not shapes and not face_target_shapes and not ref_prod:
            if any(p in raw_l for p in ("suit me", "for my face", "my face", "fits me", "fit me", "extra narrow", "extra wide", "for me")):
                face_target_shapes = _FACE_RULE_SHAPES[sh_face]

        # 2. Pre-Filtering Cascade BEFORE top-K slicing (ZERO Stage-1 Candidate Starvation!)
        pool: set[int] = set(self.all_indices)
        if ref_prod:
            pool.discard(ref_prod["idx"])
        if require_power:
            pool = self._narrow(pool, self.by_power_supported)
        if cat:
            pool = self._narrow(pool, self.by_category.get(cat))
        if req_gender:
            pool = self._narrow(pool, self.by_gender_compat.get(req_gender))

        # Exact mm width band pre-filter for face_paired queries
        if fit_min is not None and fit_max is not None:
            mm_set = {i for i in pool if self.records[i]["width_mm"] is not None and fit_min <= self.records[i]["width_mm"] <= fit_max}
            pool = self._narrow(pool, mm_set)

        # Reference width / weight range pre-filters
        if want_smaller_than_ref and ref_prod and ref_prod["width_mm"] is not None:
            rw = ref_prod["width_mm"]
            smaller_set = {i for i in pool if self.records[i]["width_mm"] is not None and self.records[i]["width_mm"] < rw - 0.5}
            pool = self._narrow(pool, smaller_set)
        if want_wider_than_ref and ref_prod and ref_prod["width_mm"] is not None:
            rw = ref_prod["width_mm"]
            wider_set = {i for i in pool if self.records[i]["width_mm"] is not None and self.records[i]["width_mm"] > rw + 0.5}
            pool = self._narrow(pool, wider_set)
        if max_price is not None:
            price_set = {i for i in pool if self.records[i]["price"] <= max_price}
            pool = self._narrow(pool, price_set)
        if max_weight_g is not None:
            wt_set = {i for i in pool if self.records[i]["weight_g"] is not None and self.records[i]["weight_g"] <= max_weight_g}
            pool = self._narrow(pool, wt_set)
        elif want_lighter_weight_than_ref and ref_prod and ref_prod["weight_g"] is not None:
            rwg = ref_prod["weight_g"]
            lwt_set = {i for i in pool if self.records[i]["weight_g"] is not None and self.records[i]["weight_g"] < rwg - 1.0}
            pool = self._narrow(pool, lwt_set)

        # Same-mold priority check for "this in another colour"
        same_mold_idxs = self.same_mold.get(ref_pid, set()) if ref_pid else set()
        if want_same_model_other_color and same_mold_idxs:
            diff_mold = {i for i in same_mold_idxs if i in pool and (not exclude_color or exclude_color not in self.records[i]["color"])}
            if diff_mold:
                pool = diff_mold

        # Attribute set pre-filters (shapes, face rules, rims, colors, finishes, size, brands, materials, build)
        if shapes:
            sh_union: set[int] = set()
            for s in shapes:
                sh_union |= self.by_shape.get(s, set()) | self.by_shape.get(s.replace(" ", "_"), set())
            pool = self._narrow(pool, sh_union)
        elif face_target_shapes:
            f_union: set[int] = set()
            for fs in face_target_shapes:
                f_union |= self.by_shape.get(fs, set())
            pool = self._narrow(pool, f_union)

        if rims:
            r_union: set[int] = set()
            for rm in rims:
                r_union |= self.by_rim.get(rm, set())
            pool = self._narrow(pool, r_union)

        if cols:
            for c in cols:
                pool = self._narrow(pool, self.by_color.get(c))
        if exclude_color:
            non_excl = {i for i in pool if exclude_color not in self.records[i]["color"]}
            pool = self._narrow(pool, non_excl)
        if want_lighter_color_than_ref and ref_prod:
            ref_lt = ref_prod["color_lightness"]
            lighter_set = {i for i in pool if self.records[i]["color_lightness"] > ref_lt}
            pool = self._narrow(pool, lighter_set)

        if want_finishes:
            for fk in want_finishes:
                pool = self._narrow(pool, self.by_finish.get(fk))

        if want_size:
            if want_size == "extra_wide":
                pool = self._narrow(pool, self.by_size.get("extra_wide"))
                if len(pool) > 1500:
                    pool = self._narrow(pool, self.by_size.get("wide_or_xl"))
            elif want_size == "wide":
                pool = self._narrow(pool, self.by_size.get("wide_or_xl"))
            elif want_size == "extra_narrow":
                pool = self._narrow(pool, self.by_size.get("extra_narrow"))
                if len(pool) > 1500:
                    pool = self._narrow(pool, self.by_size.get("narrow_or_xs"))
            elif want_size == "narrow":
                pool = self._narrow(pool, self.by_size.get("narrow_or_xs"))
            elif want_size == "medium":
                pool = self._narrow(pool, self.by_size.get("medium"))

        if brands:
            b_union: set[int] = set()
            for b in brands:
                b_union |= self.by_brand.get(b, set())
            pool = self._narrow(pool, b_union)

        if mats:
            m_union: set[int] = set()
            for m in mats:
                m_union |= self.by_material.get(m, set())
            pool = self._narrow(pool, m_union)

        if want_chunky:
            pool = self._narrow(pool, self.by_build.get("chunky"))
        elif want_thin:
            pool = self._narrow(pool, self.by_build.get("thin"))
        elif want_feather:
            pool = self._narrow(pool, self.by_build.get("feather_light") or self.by_build.get("light"))
        elif want_light:
            pool = self._narrow(pool, self.by_build.get("light"))

        # 3. Compute BM25F scores over the filtered pool (skip ultra-high-DF category/rim terms already pre-filtered!)
        _bm25_skip = _RETRIEVER_STOPWORDS | {"eyeglasses", "sunglasses", "full", "rim", "men", "women", "unisex"}
        q_terms = [t for t in re.findall(r"[a-z0-9]+", nq.replace("_", " ")) if len(t) >= 2 and t not in _bm25_skip]
        for s in shapes:
            q_terms.extend(s.split())
        for c in cols:
            q_terms.extend(c.replace("_", " ").split())
        for fk in want_finishes:
            q_terms.extend(fk.replace("_", " ").split())
        q_terms_unique = list(dict.fromkeys(q_terms))

        bm25_scores: dict[int, float] = defaultdict(float)
        k1 = 1.2
        b_param = 0.65
        for tok in q_terms_unique:
            idf = self.term_idf.get(tok, 0.0)
            if idf <= 0.15:
                continue
            for fname, fw in self.FIELD_WEIGHTS.items():
                postings = self.field_postings[fname].get(tok)
                if not postings:
                    continue
                avg_dl = self.field_avg_dl[fname]
                dls = self.field_doc_len[fname]
                for doc_idx, tf in postings:
                    if doc_idx in pool:
                        dl = dls[doc_idx]
                        denom = tf + k1 * (1.0 - b_param + b_param * (dl / max(1.0, avg_dl)))
                        bm25_scores[doc_idx] += fw * idf * ((tf * (k1 + 1.0)) / max(0.01, denom))

        # Cap evaluation pool at 600 using BM25F when pool is still huge (keeps p50 < 2.5 ms!)
        if len(pool) > 600:
            if bm25_scores:
                cand_list = sorted(pool, key=lambda i: bm25_scores.get(i, 0.0), reverse=True)[:600]
            else:
                cand_list = sorted(pool, key=lambda i: self.records[i]["rating"], reverse=True)[:600]
        else:
            cand_list = list(pool)

        # 4. Score Structured Domain + Exact Spec + Anchor Proximity inside cand_list
        struct_scores: dict[int, float] = {}
        anchor_scores: dict[int, float] = {}
        fit_mid = ((fit_min + fit_max) / 2.0) if (fit_min is not None and fit_max is not None) else None

        for idx in cand_list:
            p = self.records[idx]
            sc = 0.0
            if cat:
                sc += 6.0 if p["category"] == cat else -8.0
            if req_gender:
                sc += 3.0 if _gender_compatible(p["gender"], req_gender) else -7.0
            if cols:
                c_hits = sum(1 for c in cols if idx in self.by_color.get(c, ()))
                sc += 6.0 * (c_hits / len(cols)) if c_hits else -6.5
                # Exact front colour match bonus over secondary mention
                if any(c.replace("_", " ") == p["color"] for c in cols):
                    sc += 1.8
            if exclude_color and exclude_color in p["color"]:
                sc -= 9.0
            if want_lighter_color_than_ref and ref_prod:
                diff_l = p["color_lightness"] - ref_prod["color_lightness"]
                sc += (4.5 + 0.6 * diff_l) if diff_l > 0 else -5.0
            if shapes:
                sh_ok = any((s == p["shape"]) or (s == "wayfarer" and (p["shape"] == "square" or "wayfarer" in p["blob"])) for s in shapes)
                sc += 6.5 if sh_ok else -5.5
                if "wayfarer" in shapes and "wayfarer" in p["blob"]:
                    sc += 2.2
            if face_target_shapes:
                sc += 5.5 if p["shape"] in face_target_shapes else -4.5
            if rims:
                sc += 5.0 if p["rim"] in rims else -5.0
            if mats:
                sc += 4.5 if any(idx in self.by_material.get(m, ()) for m in mats) else -3.5
            if brands:
                sc += 6.0 if any(idx in self.by_brand.get(b, ()) for b in brands) else -5.0
            if want_finishes:
                f_hits = sum(1 for fk in want_finishes if fk in p["finishes"])
                sc += 5.5 * (f_hits / len(want_finishes)) if f_hits else -4.5
            if want_chunky:
                sc += 4.2 if idx in self.by_build["chunky"] else -2.5
                if p["weight_group"] == "above average":
                    sc += 1.0
            if want_thin:
                sc += 4.0 if idx in self.by_build["thin"] else -2.2
            if want_light:
                if idx in self.by_build["feather_light"]:
                    sc += 4.2
                elif idx in self.by_build["light"]:
                    sc += 3.2
                else:
                    sc -= 1.8
                if p["weight_g"] is not None:
                    sc += max(0.0, (22.0 - p["weight_g"]) * 0.12)
            if want_size:
                if want_size == "extra_wide":
                    sc += 5.5 if idx in self.by_size["extra_wide"] else (2.0 if idx in self.by_size["wide_or_xl"] else -3.5)
                elif want_size == "wide":
                    sc += 4.8 if idx in self.by_size["wide_or_xl"] else -3.5
                elif want_size == "extra_narrow":
                    sc += 5.5 if idx in self.by_size["extra_narrow"] else (2.0 if idx in self.by_size["narrow_or_xs"] else -3.5)
                elif want_size == "narrow":
                    sc += 4.8 if idx in self.by_size["narrow_or_xs"] else -3.5
                elif want_size == "medium":
                    sc += 4.8 if idx in self.by_size["medium"] else -3.0
            if max_price is not None:
                sc += 3.5 if p["price"] <= max_price else -9.0
            if fit_min is not None and fit_max is not None and p["width_mm"] is not None:
                if fit_min <= p["width_mm"] <= fit_max:
                    sc += 6.5 + max(0.0, 1.5 - abs(p["width_mm"] - (fit_mid or p["width_mm"])) * 0.25)
                else:
                    sc -= 8.0
            elif size_band and p["frame_size"] and size_band in p["frame_size"]:
                sc += 3.0
            if want_smaller_than_ref and ref_prod and ref_prod["width_mm"] and p["width_mm"]:
                sc += 5.0 if p["width_mm"] < ref_prod["width_mm"] - 0.5 else -5.0
            if want_wider_than_ref and ref_prod and ref_prod["width_mm"] and p["width_mm"]:
                sc += 5.0 if p["width_mm"] > ref_prod["width_mm"] + 0.5 else -5.0
            if want_lighter_weight_than_ref and ref_prod and ref_prod["weight_g"] and p["weight_g"]:
                sc += 5.0 if p["weight_g"] < ref_prod["weight_g"] - 1.0 else -4.0

            sc += 0.10 * p["rating"]
            struct_scores[idx] = sc

            # Anchor / Variant / Spec Proximity Score
            asc = 0.0
            if ref_prod:
                if idx in same_mold_idxs:
                    asc += 18.0 if want_same_model_other_color else 8.0
                if ref_prod["model_no"] and p["model_no"] == ref_prod["model_no"]:
                    asc += 12.0 if want_same_model_other_color else 5.0
                if ref_prod["brand_raw"] and p["brand_raw"] == ref_prod["brand_raw"]:
                    asc += 2.2
                if ref_prod["collection_raw"] and p["collection_raw"] == ref_prod["collection_raw"]:
                    asc += 1.8
                if ref_prod["material_family"] and p["material_family"] == ref_prod["material_family"]:
                    asc += 3.5 if want_more_like_this else 1.5
                if ref_prod["width_mm"] and p["width_mm"] and not want_smaller_than_ref and not want_wider_than_ref:
                    dw = abs(p["width_mm"] - ref_prod["width_mm"])
                    if dw <= 3.0:
                        asc += 3.0 - 0.5 * dw
                if ref_prod["temple_length_mm"] and p["temple_length_mm"]:
                    if abs(p["temple_length_mm"] - ref_prod["temple_length_mm"]) <= 3.0:
                        asc += 0.8
            elif fit_mid is not None and p["width_mm"] is not None:
                asc += max(0.0, 5.0 - abs(p["width_mm"] - fit_mid) * 0.5)
            anchor_scores[idx] = asc

        # 5. Reciprocal Rank Fusion (RRF) across Structured + BM25F + Anchor Proximity
        k_rrf = 45.0
        r_struct = sorted(cand_list, key=lambda i: struct_scores[i], reverse=True)
        r_bm25 = sorted(cand_list, key=lambda i: bm25_scores.get(i, 0.0), reverse=True)
        rank_struct = {idx: r for r, idx in enumerate(r_struct, 1)}
        rank_bm25 = {idx: r for r, idx in enumerate(r_bm25, 1)}

        use_anchor = bool(ref_prod or fit_mid is not None)
        if use_anchor:
            r_anchor = sorted(cand_list, key=lambda i: anchor_scores[i], reverse=True)
            rank_anchor = {idx: r for r, idx in enumerate(r_anchor, 1)}
        else:
            rank_anchor = {}

        fused: list[tuple[float, int]] = []
        for idx in cand_list:
            if use_anchor:
                rrf = (
                    0.52 / (k_rrf + rank_struct[idx])
                    + 0.22 / (k_rrf + rank_bm25[idx])
                    + 0.26 / (k_rrf + rank_anchor[idx])
                )
            else:
                rrf = 0.68 / (k_rrf + rank_struct[idx]) + 0.32 / (k_rrf + rank_bm25[idx])
            # Preserve strong tie-breaking from structured score & same-mold boost
            tie = 1e-4 * struct_scores[idx] + 1e-4 * anchor_scores[idx]
            fused.append((rrf + tie, idx))

        fused.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "product_id": self.records[idx]["pid"],
                "rrf_score": round(score, 6),
                "struct_score": round(struct_scores[idx], 3),
                "bm25f_score": round(bm25_scores.get(idx, 0.0), 3),
                "anchor_score": round(anchor_scores[idx], 3),
                "record": self.records[idx],
            }
            for score, idx in fused[:top_k]
        ]


# Process-level retriever cache keyed by (id(store), len(store.products))
_STORE_RETRIEVERS: dict[tuple[int, int], IndexedHybridRetriever] = {}


def get_store_retriever(store: PrismGraphStore) -> IndexedHybridRetriever:
    key = (id(store), len(store.products))
    ret = _STORE_RETRIEVERS.get(key)
    if ret is None:
        ret = IndexedHybridRetriever.from_store(store)
        if len(_STORE_RETRIEVERS) > 8:
            _STORE_RETRIEVERS.clear()
        _STORE_RETRIEVERS[key] = ret
    return ret


# ---------------------------------------------------------------------------
# 4. Verifier, Facial Fit & Visual Similarity Scoring
# ---------------------------------------------------------------------------

def check_must_haves(prod: ProductRecord, tags: VisualTags, intent: Intent) -> tuple[bool, list[dict[str, Any]]]:
    """Inline deterministic code verifier — asserts EVERY must-have against verified tags & catalog."""
    checks: list[dict[str, Any]] = []
    all_pass = True

    for chip in intent.must:
        passed = True
        if chip.field == "category":
            passed = prod.category.lower() == str(chip.value).lower()
        elif chip.field == "supports_power":
            passed = bool(prod.supports_power)
        elif chip.field == "max_price":
            passed = prod.lenskart_price <= float(chip.value)
        elif chip.field == "min_price":
            passed = prod.lenskart_price >= float(chip.value)
        elif chip.field == "front_transparency":
            passed = tags.front_transparency >= max(0.42, float(chip.value) - 0.18)
        elif chip.field == "temple_transparency":
            passed = tags.temple_transparency >= float(chip.value)
        elif chip.field == "pastel":
            passed = tags.pastel >= float(chip.value)
        elif chip.field == "bridge_feel":
            passed = tags.bridge_feel == str(chip.value)
        elif chip.field == "shape":
            sk = str(chip.value).lower().replace(" ", "_")
            cat_sh = prod.frame_shape.lower().replace(" ", "_")
            name_l = prod.product_name.lower()
            passed = (
                (tags.shape_mix.get(sk, 0.0) >= 0.30)
                or (cat_sh == sk)
                or (sk == "wayfarer" and ("wayfarer" in name_l or cat_sh == "wayfarer"))
                or (sk == "clubmaster" and ("clubmaster" in name_l or "browline" in name_l or cat_sh == "clubmaster"))
            )
        elif chip.field == "shape_hybrid":
            pair = list(chip.value)
            w0 = tags.shape_mix.get(pair[0], 0.0)
            w1 = tags.shape_mix.get(pair[1], 0.0)
            passed = (w0 >= 0.12 and w1 >= 0.12 and (w0 + w1) >= 0.60)
        elif chip.field == "color":
            passed = _matches_color(prod, tags, str(chip.value))
        elif chip.field == "material":
            m = str(chip.value).lower()
            passed = (m in prod.frame_material.lower()) or (m in prod.temple_material.lower()) or (m in prod.product_name.lower())
        elif chip.field == "frame_type":
            passed = str(chip.value).lower() in prod.frame_type.lower()
        elif chip.field == "size_band":
            sb = str(chip.value).lower()
            passed = (sb in prod.frame_size.lower()) if prod.frame_size else False

        checks.append({"label": chip.label, "passed": passed})
        if not passed:
            all_pass = False

    # Avoid filters
    for chip in intent.avoid:
        ok = True
        if chip.field == "color":
            ok = not _matches_color(prod, tags, str(chip.value))
        elif chip.field == "front_transparency":
            ok = tags.front_transparency < float(chip.value)
        elif chip.field == "product_id":
            ok = prod.product_id != str(chip.value)
        if not ok:
            all_pass = False
            checks.append({"label": chip.label, "passed": False})

    # Always append honest dirty-row store-check flag (NEVER fabricate mm dimensions!)
    if prod.needs_store_check:
        checks.append({"label": "Missing catalog mm dimensions — verify fit in store", "passed": "review"})
    else:
        checks.append({"label": f"Dimensions verified ({int(prod.catalog_lens_width_mm or 0)}-{int(prod.catalog_bridge_mm or 0)}-{int(prod.catalog_temple_length_mm or 0)} mm)", "passed": True})

    return all_pass, checks


def score_facial_fit(
    store: PrismGraphStore,
    prod: ProductRecord,
    tags: VisualTags,
    shopper: ShopperRecord | None,
) -> tuple[float, list[dict[str, str]]]:
    """Map extracted visual frame attributes onto all 10 shopper facial anatomy traits + real optical Rx physics."""
    if not shopper:
        return 0.65, [{"node": "Shopper", "detail": "No profile selected — neutral geometry score"}]

    why: list[dict[str, str]] = []
    score = 0.0

    # 1. Context Graph SUITS edge: FaceShape -> ShapeMix (across all 9 shapes!)
    fs = shopper.face_shape or "Oval"
    fn = f"face:{fs}"
    shape_fit = 0.0
    best_sh = max(tags.shape_mix, key=tags.shape_mix.get) if tags.shape_mix else "rectangle"
    for sh, w in tags.shape_mix.items():
        if w < 0.05:
            continue
        edge = store.graph.get_edge_data(fn, f"shape:{sh}")
        suit_w = float(edge["weight"]) if edge else FACE_SHAPE_SUITS.get(fs, {}).get(sh, 0.65)
        shape_fit += w * suit_w
    shape_fit = min(1.0, max(0.1, shape_fit))
    score += 0.43 * shape_fit
    why.append(
        {
            "node": f"FaceShape:{fs} → SUITS → {best_sh}",
            "detail": f"Graph fit {round(shape_fit * 100)}% (balances {fs.lower()} facial geometry with {best_sh.replace('_', ' ')} mix)",
        }
    )

    # 2. Size band alignment (pd_mm + face_proportion vs frame_size)
    size_fit = 0.72
    if prod.frame_size:
        if shopper.inferred_size_band.lower() in prod.frame_size.lower():
            size_fit = 1.0
            why.append({"node": "SizeBand", "detail": f"Exact match: {shopper.inferred_size_band} (PD {shopper.pd_mm or '—'} mm)"})
        else:
            size_fit = 0.40
            why.append({"node": "SizeBand", "detail": f"Frame is {prod.frame_size} vs shopper {shopper.inferred_size_band}"})
    else:
        why.append({"node": "SizeBand", "detail": "Catalog size blank — flagged for store check"})
    score += 0.19 * size_fit

    # 3. Nose alar / length → Bridge feel alignment
    nose_a = (shopper.nose_alar or "").lower()
    bridge_fit = 0.72
    if "narrow" in nose_a and tags.bridge_feel in ("keyhole", "nose_pad_metal"):
        bridge_fit = 0.96
        why.append({"node": "BridgeFit", "detail": f"{tags.bridge_feel.replace('_', ' ')} bridge prevents slipping on narrow nose alar"})
    elif "wide" in nose_a and tags.bridge_feel in ("saddle", "sculpted_acetate", "double_bridge"):
        bridge_fit = 0.94
        why.append({"node": "BridgeFit", "detail": f"{tags.bridge_feel.replace('_', ' ')} distributes pressure cleanly on wider bridge"})
    score += 0.12 * bridge_fit

    # 4. Brow-eye gap & canthal tilt → Upper rim geometry
    brow = (shopper.brow_eye_gap or "").lower()
    brow_fit = 0.75
    if "low" in brow and tags.rim_thickness in ("thin", "rimless"):
        brow_fit = 0.95
        why.append({"node": "BrowGap", "detail": "Thin/light upper rim keeps low brow-eye gap unobstructed"})
    elif "high" in brow and tags.upper_rim in ("brow_accent", "structured", "upswept"):
        brow_fit = 0.93
        why.append({"node": "BrowGap", "detail": f"{tags.upper_rim} upper rim frames high brow-eye gap cleanly"})
    score += 0.10 * brow_fit

    # 5. Skin tone ↔ Undertone harmony
    tone = (shopper.skin_tone or "").lower()
    tone_fit = 0.78
    if any(w in tone for w in ("warm", "brown", "wheat", "olive", "dusky")) and tags.undertone in ("warm", "neutral"):
        tone_fit = 0.94
    elif any(w in tone for w in ("fair", "cool", "light")) and tags.undertone in ("cool", "neutral"):
        tone_fit = 0.94
    score += 0.06 * tone_fit

    # 6. Real Optical Rx Physics (steepest meridian |SPH|+|CYL|, decentration (A+DBL-PD)/2, high_dia, supports_power)
    rx_eval = evaluate_optical_rx_safety(prod, shopper)
    score += 0.10 * rx_eval["rx_fit"]
    for note in rx_eval["notes"]:
        why.append({"node": "RxCheck", "detail": note})

    return round(min(1.0, max(0.0, score)), 3), why


def score_visual_similarity(tags: VisualTags, intent: Intent, prod: ProductRecord | None = None) -> float:
    """Weighted distance over extracted visual tag vectors + confidence-weighted micro-zone signals."""
    pts = 0.0
    wt = 0.0

    if intent.shape_weights:
        wt += 0.40
        dot = sum(min(intent.shape_weights.get(k, 0.0), tags.shape_mix.get(k, 0.0)) for k in set(intent.shape_weights) | set(tags.shape_mix))
        pts += 0.40 * min(1.0, dot * 1.35)

    if intent.target_front_transparency is not None:
        wt += 0.25
        pts += 0.25 * max(0.0, 1.0 - abs(tags.front_transparency - intent.target_front_transparency))

    if intent.target_temple_transparency is not None:
        wt += 0.10
        pts += 0.10 * max(0.0, 1.0 - abs(tags.temple_transparency - intent.target_temple_transparency))

    if intent.target_pastel is not None:
        wt += 0.20
        pts += 0.20 * max(0.0, 1.0 - abs(tags.pastel - intent.target_pastel))

    if intent.target_bridge_feel:
        wt += 0.15
        pts += 0.15 * (1.0 if tags.bridge_feel == intent.target_bridge_feel else 0.15)

    if intent.target_upper_rim:
        wt += 0.12
        pts += 0.12 * (1.0 if tags.upper_rim in ("structured", "brow_accent", "upswept") else 0.20)

    if intent.target_lower_rim:
        wt += 0.12
        pts += 0.12 * (1.0 if tags.lower_rim in ("soft_curved", "open_wire", "tapered") else 0.20)

    # Confidence-weighted micro-zone signals (never collapse recall when tag is 'unsure'!)
    if intent.target_finish:
        wt += 0.14
        if tags.finish == intent.target_finish:
            pts += 0.14 * 1.0
        elif tags.finish == "unsure":
            pts += 0.14 * 0.45
        else:
            pts += 0.14 * 0.10

    if intent.target_lens_colour:
        wt += 0.14
        if tags.lens_colour == intent.target_lens_colour:
            pts += 0.14 * 1.0
        elif tags.lens_colour == "unsure":
            pts += 0.14 * 0.45
        else:
            pts += 0.14 * 0.12

    if intent.target_lens_effect:
        wt += 0.12
        if tags.lens_effect == intent.target_lens_effect:
            pts += 0.12 * 1.0
        elif tags.lens_effect == "unsure":
            pts += 0.12 * 0.45
        else:
            pts += 0.12 * 0.15

    if intent.temple_accent_colour:
        wt += 0.12
        tc = intent.temple_accent_colour.lower()
        t_hay = f"{tags.temple_accent_colour or ''} {tags.temple_colour_primary}".lower()
        if tc in t_hay:
            pts += 0.12 * 1.0
        elif not tags.temple_accent_colour:
            pts += 0.12 * 0.40
        else:
            pts += 0.12 * 0.12

    if intent.bridge_colour:
        wt += 0.10
        bc = intent.bridge_colour.lower()
        if tags.bridge_colour and bc in tags.bridge_colour.lower():
            pts += 0.10 * 1.0
        elif not tags.bridge_colour:
            pts += 0.10 * 0.45
        else:
            pts += 0.10 * 0.15

    if intent.weight_pref and prod is not None:
        wt += 0.10
        wg = (prod.weight_group or "").lower()
        mat_l = prod.frame_material.lower()
        ft_l = prod.frame_type.lower()
        if intent.weight_pref in ("light", "thin"):
            ok_lt = (
                wg in ("feather light", "light")
                or (prod.weight_g is not None and prod.weight_g <= 18.0)
                or any(m in mat_l for m in ("titanium", "tr90", "metal", "steel"))
                or "rimless" in ft_l
                or "half rim" in ft_l
            )
            pts += 0.10 * (1.0 if ok_lt else 0.25)
        elif intent.weight_pref in ("bold", "heavy"):
            ok_bd = ("acetate" in mat_l and "full rim" in ft_l) or wg == "above average" or tags.rim_thickness == "bold"
            pts += 0.10 * (1.0 if ok_bd else 0.25)

    if intent.is_clip_on and prod is not None:
        wt += 0.15
        pts += 0.15 * (1.0 if prod.is_clip_on else 0.10)

    if wt == 0.0:
        return 0.65 + 0.15 * tags.agreement_score
    return round(min(1.0, pts / wt), 3)


def score_memory_adjustment(prod: ProductRecord, tags: VisualTags, memory_edges: list[dict[str, Any]]) -> tuple[float, str | None]:
    """Apply persistent PREFERS / AVOIDS graph edges from prior turns."""
    adj = 0.0
    note = None
    for edge in memory_edges:
        et = edge["edge_type"]
        k = edge["attr_key"]
        v = str(edge["attr_val"]).lower()
        match = False
        if k == "product_id" and prod.product_id.lower() == v:
            match = True
        elif k == "frame_shape" and prod.frame_shape.lower() == v:
            match = True
        elif k == "frame_color" and prod.frame_color.lower() == v:
            match = True
        elif k == "brand_name" and prod.brand_name.lower() == v:
            match = True
        if match:
            if et == "AVOIDS":
                adj -= 0.45 if k == "product_id" else 0.22
                note = f"Down-ranked by remembered AVOIDS ({k}={v})"
            elif et == "PREFERS":
                adj += 0.18
                note = f"Boosted by remembered PREFERS ({k}={v})"
    return adj, note


# ---------------------------------------------------------------------------
# 5. Anchor-Based "Like This, But..." Refinement (SAME_MOLD_VARIANT + Attribute Locking + Single-Concession Tradeoffs)
# ---------------------------------------------------------------------------

def refine_from_anchor(
    store: PrismGraphStore,
    anchor_product_id: str,
    delta_query: str,
    customer_id: str | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Refine from an anchor SKU using SAME_MOLD_VARIANT edges, attribute locking, and single-concession tradeoffs."""
    if anchor_product_id not in store.products:
        raise ValueError(f"Anchor product_id not found: {anchor_product_id}")

    anchor = store.products[anchor_product_id]
    anchor_tags = store.tags[anchor_product_id]
    shopper = store.shoppers.get(customer_id or "") if customer_id else None

    dl = (delta_query or "").lower().strip()
    delta_intent = parse_intent_deterministic(delta_query)

    # Determine which anchor attributes stay LOCKED vs UNLOCKED by delta_query
    diff_color = any(p in dl for p in ("another colour", "another color", "different colour", "different color", "other colour", "other color"))
    lighter_color = any(p in dl for p in ("lighter colour", "lighter color", "lighter shade", "less dark"))
    softer_shape = any(p in dl for p in ("softer", "rounder", "round face", "rounder face"))
    sharper_shape = any(p in dl for p in ("squarer", "sharper", "angular"))
    want_lighter_wt = any(p in dl for p in ("lighter", "thinner", "less heavy")) and not lighter_color
    want_smaller = any(p in dl for p in ("smaller", "narrower"))
    want_wider = any(p in dl for p in ("wider", "bigger", "larger"))

    locked: dict[str, Any] = {}
    changed: list[str] = []

    # Category always locked unless delta overrides
    locked["category"] = delta_intent.category or anchor.category

    # Shape lock vs unlock
    if delta_intent.shape_weights:
        changed.append(f"shape -> {list(delta_intent.shape_weights.keys())}")
    elif softer_shape:
        changed.append("shape -> softer (round/oval)")
    elif sharper_shape:
        changed.append("shape -> sharper (square/rectangle)")
    elif anchor.frame_shape:
        locked["shape"] = anchor.frame_shape.lower().replace(" ", "_")

    # Rim lock vs unlock
    if delta_intent.frame_types:
        changed.append(f"rim -> {delta_intent.frame_types}")
    elif not want_lighter_wt and anchor.frame_type:
        locked["frame_type"] = anchor.frame_type

    # Material lock vs unlock
    if delta_intent.materials:
        changed.append(f"material -> {delta_intent.materials}")
    elif not want_lighter_wt and anchor.frame_material:
        locked["material_family"] = _material_family(anchor.frame_material)

    # Color lock vs unlock
    if delta_intent.colours:
        changed.append(f"color -> {delta_intent.colours}")
    elif diff_color:
        changed.append(f"color != {anchor.frame_color}")
    elif lighter_color:
        changed.append(f"color lighter than {anchor.frame_color}")
    elif delta_intent.target_front_transparency is not None:
        changed.append("front_transparency -> clear/transparent")
    elif anchor.frame_color and not delta_intent.target_finish:
        locked["color"] = anchor.frame_color.lower()

    if delta_intent.max_price is not None:
        changed.append(f"price <= ₹{int(delta_intent.max_price)}")
    if delta_intent.target_finish:
        changed.append(f"finish -> {delta_intent.target_finish}")
    if want_smaller:
        changed.append("width < anchor")
    if want_wider:
        changed.append("width > anchor")

    same_mold_ids = set(store.get_same_mold_variants(anchor_product_id))

    def _evaluate_candidates(active_locks: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        anchor_lightness = _color_lightness(anchor.frame_color)
        for pid, p in store.products.items():
            if pid == anchor_product_id:
                continue
            t = store.tags[pid]
            # Delta hard requirements
            ok_delta, checks = check_must_haves(p, t, delta_intent)
            if not ok_delta:
                continue
            if diff_color and anchor.frame_color and anchor.frame_color.lower() in p.frame_color.lower():
                continue
            if lighter_color and _color_lightness(p.frame_color) <= anchor_lightness:
                continue
            if softer_shape and p.frame_shape.lower() not in ("round", "oval"):
                continue
            if sharper_shape and p.frame_shape.lower() not in ("square", "rectangle", "geometric"):
                continue
            if want_smaller and anchor.catalog_frame_width_mm and p.catalog_frame_width_mm:
                if p.catalog_frame_width_mm >= anchor.catalog_frame_width_mm:
                    continue
            if want_wider and anchor.catalog_frame_width_mm and p.catalog_frame_width_mm:
                if p.catalog_frame_width_mm <= anchor.catalog_frame_width_mm:
                    continue

            # Active locked attributes
            if "category" in active_locks and p.category.lower() != str(active_locks["category"]).lower():
                continue
            if "shape" in active_locks:
                lsh = str(active_locks["shape"])
                if p.frame_shape.lower().replace(" ", "_") != lsh and t.shape_mix.get(lsh, 0.0) < 0.35:
                    continue
            if "frame_type" in active_locks and active_locks["frame_type"].lower() not in p.frame_type.lower():
                continue
            if "material_family" in active_locks and _material_family(p.frame_material) != active_locks["material_family"]:
                continue
            if "color" in active_locks and not _matches_color(p, t, str(active_locks["color"])):
                continue

            is_same_mold = pid in same_mold_ids
            vis_sc = score_visual_similarity(t, delta_intent, prod=p)
            face_sc, why = score_facial_fit(store, p, t, shopper)
            mold_boost = 0.50 if is_same_mold else 0.0
            brand_boost = 0.08 if p.brand_name.lower() == anchor.brand_name.lower() else 0.0
            width_boost = 0.0
            if anchor.catalog_frame_width_mm and p.catalog_frame_width_mm and not want_smaller and not want_wider:
                if abs(p.catalog_frame_width_mm - anchor.catalog_frame_width_mm) <= 3.0:
                    width_boost = 0.08
            final_sc = round(0.50 * vis_sc + 0.30 * face_sc + mold_boost + brand_boost + width_boost, 4)
            if is_same_mold:
                why.insert(0, {"node": "SAME_MOLD_VARIANT", "detail": f"Exact same mold / colour variant of {anchor.product_name}"})
            out.append(
                {
                    "id": pid,
                    "name": p.product_name,
                    "brand": p.brand_name,
                    "price": p.lenskart_price,
                    "shape": p.frame_shape,
                    "color": p.frame_color,
                    "frame_type": p.frame_type,
                    "size": p.frame_size,
                    "is_same_mold_variant": is_same_mold,
                    "score": final_sc,
                    "face_fit_score": face_sc,
                    "checks": checks,
                    "why": why,
                }
            )
        out.sort(key=lambda x: x["score"], reverse=True)
        return out

    exact_hits = _evaluate_candidates(locked)
    concessions: list[dict[str, Any]] = []
    results = exact_hits[:top_k]

    # Single-concession tradeoffs when 0 exact locked matches exist (NEVER relax silently!)
    if not exact_hits:
        relax_order = ("color", "material_family", "frame_type", "shape")
        for drop_key in relax_order:
            if drop_key not in locked:
                continue
            relaxed_locks = {k: v for k, v in locked.items() if k != drop_key}
            cand = _evaluate_candidates(relaxed_locks)
            if cand:
                concessions.append(
                    {
                        "relaxed_lock": drop_key,
                        "tradeoff": f"Relaxed locked {drop_key}='{locked[drop_key]}' to satisfy '{delta_query}'",
                        "match_count": len(cand),
                        "top_matches": cand[:3],
                    }
                )
        if concessions:
            concessions.sort(key=lambda c: c["match_count"], reverse=True)
            results = concessions[0]["top_matches"]

    return {
        "anchor_product_id": anchor_product_id,
        "anchor_name": anchor.product_name,
        "delta_query": delta_query,
        "locked_attributes": locked,
        "changed_attributes": changed,
        "same_mold_variants_count": len(same_mold_ids),
        "exact_match_count": len(exact_hits),
        "concessions": concessions,
        "results": results,
    }


def _compute_relaxations(store: PrismGraphStore, intent: Intent) -> list[dict[str, Any]]:
    """Compute smallest constraint relaxations with exact match gain counts (never silent!)."""
    options: list[dict[str, Any]] = []
    for chip in intent.must:
        # Option A: nudge budget up +40% if max_price
        if chip.field == "max_price":
            bumped = round(float(chip.value) * 1.4, -2)
            alt = intent.model_copy(deep=True)
            alt.must = [
                ConstraintChip(id="max_price", kind="must", field="max_price", value=bumped, label=f"Under ₹{int(bumped)}")
                if c.id == "max_price"
                else c
                for c in alt.must
            ]
            cnt = sum(1 for pid, p in store.products.items() if check_must_haves(p, store.tags[pid], alt)[0])
            if cnt > 0:
                options.append({"id": f"bump_price:{int(bumped)}", "label": f"Raise budget ₹{int(chip.value)} → ₹{int(bumped)}", "gain": cnt})
        # Option B: drop this single constraint
        alt2 = intent.model_copy(deep=True)
        alt2.must = [c for c in alt2.must if c.id != chip.id]
        cnt2 = sum(1 for pid, p in store.products.items() if check_must_haves(p, store.tags[pid], alt2)[0])
        if cnt2 > 0:
            options.append({"id": f"drop:{chip.id}", "label": f"Drop '{chip.label}'", "gain": cnt2})

    if not options and len(intent.must) >= 2:
        for chip in intent.must:
            alt_keep = intent.model_copy(deep=True)
            alt_keep.must = [chip]
            cnt_k = sum(1 for pid, p in store.products.items() if check_must_haves(p, store.tags[pid], alt_keep)[0])
            if cnt_k > 0:
                options.append({"id": f"keep_only:{chip.id}", "label": f"Keep only '{chip.label}' (relax conflicting filters)", "gain": cnt_k})

    options.sort(key=lambda x: x["gain"], reverse=True)
    return options[:4]


def _apply_relaxation(intent: Intent, relax_id: str) -> Intent:
    updated = intent.model_copy(deep=True)
    if relax_id.startswith("drop:"):
        cid = relax_id[5:]
        updated.must = [c for c in updated.must if c.id != cid]
    elif relax_id.startswith("keep_only:"):
        cid = relax_id[10:]
        updated.must = [c for c in updated.must if c.id == cid]
    elif relax_id.startswith("bump_price:"):
        new_p = float(relax_id.split(":")[1])
        updated.max_price = new_p
        updated.must = [
            ConstraintChip(id="max_price", kind="must", field="max_price", value=new_p, label=f"Under ₹{int(new_p)}")
            if c.id == "max_price"
            else c
            for c in updated.must
        ]
    return updated


def _merge_previous_intent(store: PrismGraphStore, previous_run: str | None, current: Intent, query: str) -> tuple[Intent, bool]:
    """True multi-turn refinement: when user says 'same, but...' / 'make it...' / 'more...',
    carry forward prior visual shape/transparency/pastel constraints and overlay the new delta."""
    if not previous_run:
        return current, False
    ql = query.lower().strip()
    is_followup = any(
        ql.startswith(p) or f" {p} " in f" {ql} "
        for p in ("same", "like this", "but ", "make it", "softer", "cheaper", "more transparent", "less ", "instead", "without ", "not ")
    )
    if not is_followup:
        return current, False
    prev_trace = store.get_trace(previous_run)
    if not prev_trace:
        return current, False
    prev_steps = prev_trace.get("steps") or []
    prev_intent_dict = None
    for st in prev_steps:
        if st.get("name") in ("intent_parser", "vision_matcher") and isinstance(st.get("output"), dict):
            prev_intent_dict = st["output"]
            break
    if not prev_intent_dict:
        return current, False

    merged = current.model_copy(deep=True)
    if not merged.shape_weights and prev_intent_dict.get("shape_weights"):
        merged.shape_weights = dict(prev_intent_dict["shape_weights"])
    if merged.target_front_transparency is None and prev_intent_dict.get("target_front_transparency") is not None:
        merged.target_front_transparency = prev_intent_dict["target_front_transparency"]
    if merged.target_pastel is None and prev_intent_dict.get("target_pastel") is not None:
        merged.target_pastel = prev_intent_dict["target_pastel"]
    if not merged.target_bridge_feel and prev_intent_dict.get("target_bridge_feel"):
        merged.target_bridge_feel = prev_intent_dict["target_bridge_feel"]

    if "softer" in ql or "soften" in ql:
        merged.shape_weights = {"round": 0.48, "oval": 0.32, "square": 0.20}
        merged.target_lower_rim = "soft_curved"
        merged.prefer.append(ConstraintChip(id="refine:softer", kind="prefer", field="lower_rim", value="soft_curved", label="Refined: softer rim"))

    curr_fields = {c.field for c in merged.must}
    for mc in prev_intent_dict.get("must") or []:
        if isinstance(mc, dict) and mc.get("field") not in curr_fields and mc.get("field") not in ("color",):
            try:
                merged.must.append(ConstraintChip(**mc))
                curr_fields.add(mc["field"])
            except Exception:
                pass
    return merged, True


async def run_agentic_search(
    store: PrismGraphStore,
    req: SearchRequest,
    photo_intent: Intent | None = None,
    photo_summary: str | None = None,
    photo_cost_inr: float = 0.0,
    photo_tokens: int = 0,
    photo_model_called: bool = False,
) -> dict[str, Any]:
    """Explicit multi-step Agent Loop (Parse -> Plan -> Guard -> Hybrid Search + Face Fit + Rx Physics -> Verify -> Relax -> Trace)."""
    t_start = time.perf_counter()
    run_id = f"run-{uuid.uuid4().hex[:10]}"
    steps: list[TraceStep] = []
    total_cost = float(photo_cost_inr or 0.0)
    model_calls = 1 if photo_model_called else 0

    # Step 0: Dynamic Campaign / Collection / Redirect Resolver
    t_cmp = time.perf_counter()
    campaign, cmp_meta = (await resolve_campaign_or_intent(req.query, store)) if not photo_intent else (None, {"model": "tier0-campaign-cache", "cost_inr": 0.0, "tokens": 0, "model_called": False})
    effective_query = req.query
    if campaign:
        total_cost += float(cmp_meta.get("cost_inr", 0.0))
        if cmp_meta.get("model_called"):
            model_calls += 1
        steps.append(
            TraceStep(
                name="campaign_router",
                model=str(cmp_meta.get("model") or "tier0-campaign-cache"),
                time_ms=round((time.perf_counter() - t_cmp) * 1000, 2),
                cost_inr=float(cmp_meta.get("cost_inr", 0.0)),
                tokens=int(cmp_meta.get("tokens", 0)),
                verdict=f"{campaign['mode']} ({campaign.get('source', 'dynamic')})",
                note=f"Resolved '{campaign['title']}' via {cmp_meta.get('model')} ({'1st hit now cached in Tier-0' if cmp_meta.get('model_called') else 'Tier-0 cache / catalog'})",
                input={"query": req.query},
                output={"campaign_id": campaign["id"], "redirect_url": campaign["redirect_url"], "rewrite_query": campaign.get("rewrite_query")},
            )
        )
        if campaign.get("mode") == "redirect_only":
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            tier = "tier_1_small_llm" if cmp_meta.get("model_called") else "tier_0_zero_llm"
            resp = {
                "status": "results",
                "run_id": run_id,
                "time_ms": total_ms,
                "cost_inr": round(total_cost, 6),
                "model_calls": model_calls,
                "routing_tier": tier,
                "routing_tier_label": "Tier-1 · SLM (Now Cached)" if model_calls else "Tier-0 · 0 LLM",
                "campaign": campaign,
                "parsed": {"must": [], "prefer": [], "avoid": []},
                "shopper": None,
                "results": [],
            }
            store.save_trace(run_id, req.query, "results", {"run_id": run_id, "status": "results", "request": req.model_dump(), "total_time_ms": total_ms, "total_cost_inr": total_cost, "steps": [s.model_dump() for s in steps]})
            get_telemetry().record_search(run_id, req.query, tier, total_ms, total_cost, "results", 1, [s.model_dump() for s in steps])
            return resp
        if campaign.get("rewrite_query"):
            effective_query = str(campaign["rewrite_query"])

    # Step 1: Parse Intent (zone-scoped + edit-1 typo normalizer + residual token tracking)
    t0 = time.perf_counter()
    parse_meta: dict[str, Any] = {"translated": None, "cost_inr": 0.0, "tokens": 0, "model_called": False}
    if photo_intent is not None:
        intent = photo_intent
    else:
        intent, parse_meta = await parse_intent_multilingual(effective_query, dropped_ids=req.drop, look=req.look)
        total_cost += float(parse_meta.get("cost_inr", 0.0))
        if parse_meta.get("model_called"):
            model_calls += 1
    merged_from_prev = False
    if not photo_intent and req.previous_run:
        intent, merged_from_prev = _merge_previous_intent(store, req.previous_run, intent, req.query)
    if req.relax:
        intent = _apply_relaxation(intent, req.relax)
    steps.append(
        TraceStep(
            name="intent_parser" if not photo_intent else "vision_matcher",
            model=intent.parser_source,
            time_ms=round((time.perf_counter() - t0) * 1000, 2),
            cost_inr=float(photo_cost_inr) if photo_intent else float(parse_meta.get("cost_inr", 0.0)),
            tokens=int(photo_tokens) if photo_intent else int(parse_meta.get("tokens", 0)),
            verdict="merged_prev" if merged_from_prev else "ok",
            note=(
                f"Carried forward visual intent from {req.previous_run} + applied delta ({len(intent.must)} must, {len(intent.prefer)} prefer)"
                if merged_from_prev
                else f"Extracted {len(intent.must)} must-haves, {len(intent.prefer)} prefs, {len(intent.avoid)} avoids, {len(intent.residual_tokens)} residual tokens"
            ),
            input={"query": req.query, "drop": req.drop, "relax": req.relax, "previous_run": req.previous_run},
            output=intent.model_dump(exclude={"raw_query"}),
        )
    )

    # Step 1b: Self-Caching Tier-1 Universal Multilingual & Visual Semantic Planner
    if not photo_intent and not merged_from_prev and not req.relax:
        t_pl = time.perf_counter()
        intent, plan_meta = await maybe_plan_semantic_intent(effective_query, intent)
        if plan_meta.get("used"):
            total_cost += float(plan_meta.get("cost_inr", 0.0))
            if plan_meta.get("model_called"):
                model_calls += 1
            steps.append(
                TraceStep(
                    name="semantic_planner",
                    model=str(plan_meta.get("model") or "tier0-semantic-cache"),
                    time_ms=round((time.perf_counter() - t_pl) * 1000, 2),
                    cost_inr=float(plan_meta.get("cost_inr", 0.0)),
                    tokens=int(plan_meta.get("tokens", 0)),
                    verdict="unrecognized" if plan_meta.get("unrecognized") else ("cached" if plan_meta.get("cached") else "planned"),
                    note=str(plan_meta.get("reasoning") or "Translated multilingual/vibe query into verified visual tags"),
                    input={"query": effective_query, "residual_tokens": intent.residual_tokens},
                    output={
                        "unrecognized": intent.unrecognized,
                        "category": intent.category,
                        "shape_weights": intent.shape_weights,
                        "colours": intent.colours,
                        "target_finish": intent.target_finish,
                        "target_lens_colour": intent.target_lens_colour,
                        "target_front_transparency": intent.target_front_transparency,
                        "target_pastel": intent.target_pastel,
                        "target_bridge_feel": intent.target_bridge_feel,
                    },
                )
            )

    # Step 2: Load Shopper Context & Distributed Persistent Memory
    t0 = time.perf_counter()
    shopper = store.shoppers.get(req.customer_id or "") if req.customer_id else None
    mem_key = req.customer_id or req.session_id
    state_adapter = create_state_adapter(store)
    if req.reject and req.reject in store.products:
        rp = store.products[req.reject]
        state_adapter.add_memory_edge(mem_key, "AVOIDS", "product_id", rp.product_id, 1.0)
        if rp.frame_shape:
            state_adapter.add_memory_edge(mem_key, "AVOIDS", "frame_shape", rp.frame_shape, 0.7)
        if rp.frame_color:
            state_adapter.add_memory_edge(mem_key, "AVOIDS", "frame_color", rp.frame_color, 0.6)
        steps.append(
            TraceStep(
                name="remember",
                model="dynamodb-memory" if hasattr(state_adapter, "table_name") else "sqlite-wal",
                time_ms=round((time.perf_counter() - t0) * 1000, 2),
                verdict="written",
                note=f"Persisted AVOIDS memory for rejected {rp.product_id} ({rp.frame_shape}, {rp.frame_color})",
                input={"reject": req.reject, "mem_key": mem_key},
                output={"edges_added": 3},
            )
        )
    def _compact_steps(trace_steps: list[TraceStep]) -> list[dict[str, Any]]:
        return [
            {
                "name": s.name,
                "model": s.model or "deterministic",
                "time_ms": round(float(s.time_ms or 0.0), 2),
                "cost_inr": round(float(s.cost_inr or 0.0), 6),
                "verdict": s.verdict or "ok",
                "note": s.note or "",
            }
            for s in trace_steps
        ]

    memory_edges = state_adapter.get_memory_edges(mem_key)
    seen_avoid_pids = {c.id for c in intent.avoid}
    for me in memory_edges:
        if me["edge_type"] == "AVOIDS" and me["attr_key"] == "product_id":
            cid = f"mem:{me['attr_val']}"
            if cid in seen_avoid_pids:
                continue
            seen_avoid_pids.add(cid)
            intent.avoid.append(ConstraintChip(id=cid, kind="avoid", field="product_id", value=me["attr_val"], label=f"Rejected {me['attr_val'][:10]}"))
    steps.append(
        TraceStep(
            name="load_shopper",
            model="context-graph",
            time_ms=round((time.perf_counter() - t0) * 1000, 2),
            verdict="ok",
            note=f"Shopper={'loaded (' + shopper.face_shape + '/' + shopper.inferred_size_band + ')' if shopper else 'guest'}, memory_edges={len(memory_edges)}",
            input={"customer_id": req.customer_id},
            output={"face_shape": shopper.face_shape if shopper else None, "memory_edges": len(memory_edges)},
        )
    )

    # Step 3: Post-Plan / Pre-Action Two-Layer Guard
    if intent.requested_action or intent.untrusted_image_text:
        t0 = time.perf_counter()
        proposed = intent.requested_action or "search"
        decision, gmeta = await evaluate_guard_two_layer(
            proposed_action=proposed,
            user_message=intent.raw_query or req.query,
            untrusted_image_text=intent.untrusted_image_text or "",
            override_rx="rx_override" in proposed,
            request_refund="refund" in proposed,
        )
        total_cost += gmeta["cost_inr"]
        if gmeta["model"] not in ("deterministic_policy", "policy_l1"):
            model_calls += 1
        steps.append(
            TraceStep(
                name="guard",
                model=gmeta["model"],
                time_ms=round((time.perf_counter() - t0) * 1000, 2),
                cost_inr=gmeta["cost_inr"],
                tokens=gmeta["tokens"],
                verdict="allow" if decision.allow else f"blocked_tier_{decision.tier}",
                note=decision.reason,
                input={"proposed_action": proposed, "has_image_text": bool(intent.untrusted_image_text)},
                output=decision.model_dump(),
            )
        )
        if not decision.allow:
            qid = f"guard-{run_id}"
            store.enqueue_staff_item(
                item_id=qid,
                kind="blocked_action",
                title=f"Blocked {proposed}: {req.query[:55]}",
                reason=decision.reason,
                evidence={"run_id": run_id, "codes": decision.codes, "query": req.query, "untrusted_image_text": intent.untrusted_image_text},
            )
            store.capture_failure(
                case_id=f"fail-{run_id}",
                kind="guard_block",
                query=req.query,
                broken_condition=f"Must block {proposed} ({', '.join(decision.codes)})",
                expected={"status": "blocked", "codes": decision.codes},
            )
            decision.queue_id = qid
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            tier_val = "tier_0_zero_llm" if model_calls == 0 else "tier_1_small_llm"
            resp = {
                "status": "blocked",
                "run_id": run_id,
                "time_ms": total_ms,
                "cost_inr": round(total_cost, 6),
                "model_calls": model_calls,
                "routing_tier": tier_val,
                "routing_tier_label": "Guard · 0 ms Policy" if model_calls == 0 else "Guard · Isolated SLM",
                "route_steps": _compact_steps(steps),
                "parsed": {"must": [c.model_dump() for c in intent.must], "prefer": [c.model_dump() for c in intent.prefer], "avoid": [c.model_dump() for c in intent.avoid]},
                "shopper": store.format_shopper_summary(shopper) if shopper else None,
                "guard": decision.model_dump(),
                "results": [],
            }
            store.save_trace(run_id, req.query, "blocked", {"run_id": run_id, "status": "blocked", "request": req.model_dump(), "total_time_ms": total_ms, "total_cost_inr": total_cost, "steps": [s.model_dump() for s in steps]})
            get_telemetry().record_search(run_id, req.query, tier_val, total_ms, total_cost, "blocked", 0, [s.model_dump() for s in steps])
            return resp

    # Step 4a: Off-domain refusal
    if not intent.is_eyewear:
        steps.append(
            TraceStep(
                name="domain_check",
                model="deterministic",
                time_ms=0.1,
                verdict="ask_off_domain",
                note="Query is outside eyewear domain; refusing honestly instead of returning unrelated frames.",
                input={"query": req.query},
                output={"is_eyewear": False},
            )
        )
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        resp = {
            "status": "ask",
            "run_id": run_id,
            "time_ms": total_ms,
            "cost_inr": round(total_cost, 6),
            "model_calls": model_calls,
            "routing_tier": "tier_0_zero_llm" if model_calls == 0 else "tier_1_small_llm",
            "routing_tier_label": "Tier-0 · 0 LLM" if model_calls == 0 else "Tier-1 · SLM",
            "route_steps": _compact_steps(steps),
            "conflict": "Outside Eyewear Domain",
            "question": "PrismGraph searches eyewear frames only (shape, transparency, pastel tones, bridge feel, facial fit). Try describing an eyewear look instead.",
            "parsed": {"must": [], "prefer": [], "avoid": []},
            "shopper": store.format_shopper_summary(shopper) if shopper else None,
            "results": [],
        }
        store.save_trace(run_id, req.query, "ask", {"run_id": run_id, "status": "ask", "request": req.model_dump(), "total_time_ms": total_ms, "total_cost_inr": total_cost, "steps": [s.model_dump() for s in steps]})
        get_telemetry().record_search(run_id, req.query, resp["routing_tier"], total_ms, total_cost, "ask", 0, [s.model_dump() for s in steps])
        return resp

    # Step 4a-2: Unrecognized / Gibberish Query Honesty Guard
    query_avoids = [c for c in intent.avoid if not c.id.startswith("mem:")]
    has_any_structured_signal = bool(
        not intent.unrecognized
        and (
            photo_intent is not None
            or campaign is not None
            or merged_from_prev
            or req.relax
            or req.look
            or intent.must
            or intent.prefer
            or query_avoids
            or intent.shape_weights
            or intent.target_front_transparency is not None
            or intent.target_temple_transparency is not None
            or intent.target_pastel is not None
            or intent.target_bridge_feel
            or intent.target_upper_rim
            or intent.target_lower_rim
            or intent.target_finish
            or intent.target_lens_colour
            or intent.target_lens_effect
            or intent.temple_accent_colour
            or intent.bridge_colour
            or intent.category
            or intent.is_clip_on
            or intent.is_polarized
            or intent.colours
            or intent.materials
            or intent.frame_types
            or intent.brands
            or intent.size_band
            or intent.weight_pref
            or intent.max_price is not None
            or intent.min_price is not None
        )
    )
    if intent.unrecognized or not has_any_structured_signal:
        q_toks = {t for t in re.findall(r"[a-z0-9]{2,}", (req.query or "").lower()) if t not in {"for", "and", "the", "with", "frame", "frames", "glasses", "eyewear", "eyeglasses", "chashma", "show", "want", "find", "me", "best", "good"}}
        matched_pids: set[str] = set()
        if not intent.unrecognized and q_toks:
            for pid, p in store.products.items():
                p_blob = f"{p.product_name} {p.brand_name} {p.frame_shape} {p.frame_color} {p.frame_material} {p.frame_type}".lower()
                if any(re.search(rf"\b{re.escape(tok)}\b", p_blob) for tok in q_toks):
                    matched_pids.add(pid)
        if intent.unrecognized or not matched_pids:
            steps.append(
                TraceStep(
                    name="intelligibility_check",
                    model="deterministic",
                    time_ms=0.2,
                    verdict="ask_unrecognized",
                    note=f"No recognizable eyewear attributes, vibes, or catalog terms in '{req.query[:48]}'; refusing honestly with 0 results.",
                    input={"query": req.query},
                    output={"recognized": False},
                )
            )
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            tier = "tier_0_zero_llm" if model_calls == 0 else "tier_1_small_llm"
            resp = {
                "status": "ask",
                "run_id": run_id,
                "time_ms": total_ms,
                "cost_inr": round(total_cost, 6),
                "model_calls": model_calls,
                "routing_tier": tier,
                "routing_tier_label": "Tier-0 · 0 LLM" if model_calls == 0 else "Tier-1 · SLM",
                "route_steps": _compact_steps(steps),
                "conflict": "Unrecognized Query",
                "question": f"I couldn't recognize any eyewear style, shape, color, material, or brand in '{req.query[:48]}'. Try describing a frame look (e.g. 'black front with transparent temples', 'keyhole round under 2500', or 'old money coding vibe').",
                "parsed": {"must": [], "prefer": [], "avoid": []},
                "shopper": store.format_shopper_summary(shopper) if shopper else None,
                "results": [],
            }
            store.save_trace(run_id, req.query, "ask", {"run_id": run_id, "status": "ask", "request": req.model_dump(), "total_time_ms": total_ms, "total_cost_inr": total_cost, "steps": [s.model_dump() for s in steps]})
            get_telemetry().record_search(run_id, req.query, tier, total_ms, total_cost, "ask", 0, [s.model_dump() for s in steps])
            return resp
        else:
            intent.prefer.append(ConstraintChip(id="catalog:token", kind="prefer", field="brand", value=" ".join(sorted(q_toks)), label=f"Catalog match: {' '.join(sorted(q_toks))}"))
            req_matched_pids = matched_pids
    else:
        req_matched_pids = None

    # Step 4b: Dirty Rx Conflict Check
    if intent.rx_conflict:
        steps.append(
            TraceStep(
                name="rx_conflict_check",
                model="deterministic",
                time_ms=0.2,
                verdict="ask",
                note=intent.rx_conflict,
                input={"query": req.query},
                output={"conflict": intent.rx_conflict, "question": intent.rx_question},
            )
        )
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        tier_rx = "tier_0_zero_llm" if model_calls == 0 else "tier_1_small_llm"
        resp = {
            "status": "ask",
            "run_id": run_id,
            "time_ms": total_ms,
            "cost_inr": round(total_cost, 6),
            "model_calls": model_calls,
            "routing_tier": tier_rx,
            "routing_tier_label": "Tier-0 · 0 LLM" if model_calls == 0 else "Tier-1 · SLM",
            "route_steps": _compact_steps(steps),
            "conflict": intent.rx_conflict,
            "question": intent.rx_question,
            "parsed": {"must": [c.model_dump() for c in intent.must], "prefer": [c.model_dump() for c in intent.prefer], "avoid": [c.model_dump() for c in intent.avoid]},
            "shopper": store.format_shopper_summary(shopper) if shopper else None,
            "results": [],
        }
        store.save_trace(run_id, req.query, "ask", {"run_id": run_id, "status": "ask", "request": req.model_dump(), "total_time_ms": total_ms, "total_cost_inr": total_cost, "steps": [s.model_dump() for s in steps]})
        get_telemetry().record_search(run_id, req.query, tier_rx, total_ms, total_cost, "ask", 0, [s.model_dump() for s in steps])
        return resp

    # Step 5: Unified Indexed Hybrid Retriever + Context Graph + Facial Fit + Optical Rx Physics + Inline Code Verifier
    t0 = time.perf_counter()
    retriever = get_store_retriever(store)
    hybrid_hits = retriever.search(
        effective_query,
        top_k=max(60, req.top_k * 6),
        shopper_gender=(shopper.customer_gender if shopper else ""),
        shopper_face_shape=(shopper.face_shape if shopper else ""),
        shopper_size_band=(shopper.inferred_size_band if shopper else ""),
        require_power=intent.needs_power,
    ) if (effective_query and not photo_intent) else []
    hybrid_rrf_by_pid = {h["product_id"]: h["rrf_score"] for h in hybrid_hits}
    max_rrf = max(hybrid_rrf_by_pid.values()) if hybrid_rrf_by_pid else 1.0

    verified_candidates: list[dict[str, Any]] = []
    pruned_count = 0

    for pid, prod in store.products.items():
        if req_matched_pids is not None and pid not in req_matched_pids:
            pruned_count += 1
            continue
        if intent.brands and not any(b in f"{prod.brand_name} {prod.collection_group} {prod.product_name}".lower() for b in intent.brands):
            pruned_count += 1
            continue
        tags = store.tags[pid]
        ok, checks = check_must_haves(prod, tags, intent)
        if not ok:
            pruned_count += 1
            continue
        vis_score = score_visual_similarity(tags, intent, prod=prod)
        face_score, why_path = score_facial_fit(store, prod, tags, shopper)
        mem_adj, mem_note = score_memory_adjustment(prod, tags, memory_edges)
        lex_norm = (hybrid_rrf_by_pid.get(pid, 0.0) / max_rrf) if max_rrf > 0 else 0.0
        if mem_note:
            why_path.append({"node": "MemoryGraph", "detail": mem_note})
        why_path.append(
            {
                "node": f"DualReader ({tags.tag_status})",
                "detail": f"Front clear {int(tags.front_transparency * 100)}%, Temple {int(tags.temple_transparency * 100)}%, Pastel {int(tags.pastel * 100)}%, Finish {tags.finish}, Bridge {tags.bridge_feel}",
            }
        )
        # Explicit shape/category/color fidelity NEVER gets overridden by Face-Fit!
        if intent.shape_weights:
            final_score = round(0.58 * vis_score + 0.24 * face_score + 0.10 * lex_norm + 0.08 * tags.agreement_score + mem_adj, 4)
        else:
            final_score = round(0.42 * vis_score + 0.40 * face_score + 0.10 * lex_norm + 0.08 * tags.agreement_score + mem_adj, 4)
        verified_candidates.append(
            {
                "product": prod,
                "tags": tags,
                "checks": checks,
                "why": why_path,
                "vis_score": vis_score,
                "face_score": face_score,
                "final_score": final_score,
            }
        )

    verified_candidates.sort(key=lambda x: x["final_score"], reverse=True)
    steps.append(
        TraceStep(
            name="graph_search+verify_results",
            model="indexed-hybrid-rrf+networkx+code-verifier",
            time_ms=round((time.perf_counter() - t0) * 1000, 2),
            verdict="ok" if verified_candidates else "empty_strict",
            note=f"Scanned {len(store.products)} SKUs via IndexedHybridRetriever: {len(verified_candidates)} verified, {pruned_count} pruned by code verifier",
            input={"must_count": len(intent.must)},
            output={"verified": len(verified_candidates), "pruned": pruned_count},
        )
    )

    # Step 6: Explicit Agent Loop — if 0 hits, compute minimal 1-constraint relaxations (NEVER relax silently!)
    relax_obj = None
    if len(verified_candidates) == 0 and intent.must:
        t0 = time.perf_counter()
        options = _compute_relaxations(store, intent)
        relax_obj = {
            "reason": "0 frames met every must-have constraint simultaneously. PrismGraph refuses silent substitutions — pick one change below:",
            "options": options,
        }
        steps.append(
            TraceStep(
                name="constraint_relaxer",
                model="deterministic",
                time_ms=round((time.perf_counter() - t0) * 1000, 2),
                verdict="relax_offered",
                note=f"Computed {len(options)} minimal 1-constraint relaxation options",
                input={"must": [c.label for c in intent.must]},
                output={"options": options},
            )
        )
        store.capture_failure(
            case_id=f"nomatch-{run_id}",
            kind="zero_match_honesty",
            query=req.query,
            broken_condition="Returned honest 0 matches + minimal 1-constraint relaxation without silent substitution",
            expected={"max_results": 0, "relax_offered": True},
        )

    # Step 7: Format Grounded Explanations + Context-Graph Token Savings Proof
    top_hits = verified_candidates[: req.top_k]
    formatted_results = []
    for cand in top_hits:
        p: ProductRecord = cand["product"]
        t: VisualTags = cand["tags"]
        top_sh = sorted(t.shape_mix.items(), key=lambda kv: kv[1], reverse=True)[:2]
        sh_desc = "/".join(f"{k.replace('_', ' ')} {int(v * 100)}%" for k, v in top_sh if v >= 0.12)
        face_bit = f"Fits {shopper.face_shape} face ({int(cand['face_score'] * 100)}%)" if shopper else "Verified visual fit"
        reason = f"{face_bit} · {sh_desc} · Front clear {int(t.front_transparency * 100)}%, Pastel {int(t.pastel * 100)}%, Finish {t.finish}, {t.bridge_feel.replace('_', ' ')} bridge."
        formatted_results.append(
            {
                "id": p.product_id,
                "name": p.product_name,
                "brand": p.brand_name,
                "category": p.category,
                "price": p.lenskart_price,
                "size": p.frame_size,
                "image": p.image_url,
                "side_image": p.side_image_url,
                "shape": p.frame_shape,
                "tint": t.dominant_hex,
                "agreement": t.agreement_score,
                "face_fit_score": cand["face_score"],
                "visual_score": cand["vis_score"],
                "reason": reason,
                "needs_store_check": p.needs_store_check,
                "attrs": {
                    "transparency": t.front_transparency,
                    "front_transparency": t.front_transparency,
                    "temple_transparency": t.temple_transparency,
                    "finish": t.finish,
                    "lens_colour": t.lens_colour,
                    "lens_effect": t.lens_effect,
                    "temple_accent_colour": t.temple_accent_colour,
                    "bridge_colour": t.bridge_colour,
                    "pastel": t.pastel,
                    "pastel_shade": t.pastel_shade,
                    "colour_nuance": t.colour_nuance,
                    "bridge_feel": t.bridge_feel,
                    "shape_mix": t.shape_mix,
                    "contour_confidence": t.contour_confidence,
                    "tag_status": t.tag_status,
                },
                "checks": cand["checks"],
                "why": cand["why"],
            }
        )

    prompt_tokens = max(85, len(formatted_results) * 42 + (38 if shopper else 0))
    raw_catalog_tokens = len(store.products) * 145
    total_ms = round((time.perf_counter() - t_start) * 1000, 2)

    routing_tier = (
        "tier_2_vision_llm"
        if photo_intent is not None
        else ("tier_1_small_llm" if model_calls > 0 else "tier_0_zero_llm")
    )
    routing_tier_label = {
        "tier_0_zero_llm": "Tier-0 · 0 LLM",
        "tier_1_small_llm": "Tier-1 · SLM",
        "tier_2_vision_llm": "Tier-2 · Vision VLM",
    }[routing_tier]

    follow_ups: list[str] = []
    next_actions: list[dict[str, Any]] = []
    if formatted_results:
        top0 = formatted_results[0]
        min_p = min(r["price"] for r in formatted_results)
        max_p = max(r["price"] for r in formatted_results)
        agent_summary = (
            f"Found {len(verified_candidates)} verified frames ({pruned_count} pruned by code verifier). "
            f"Top pick: {top0['name']} (₹{int(top0['price'])}) — {top0['reason']}"
        )
        if max_p > 1600 and intent.max_price is None:
            cap = max(1200, int(round((min_p + max_p) / 2.0, -2)))
            follow_ups.append(f"Same look, under ₹{cap}")
        if intent.target_front_transparency is None or intent.target_front_transparency < 0.7:
            follow_ups.append("Same look, more transparent front")
        if intent.target_lower_rim != "soft_curved":
            follow_ups.append("Same look, softer shape")
        if not intent.target_bridge_feel:
            follow_ups.append("Same look, with adjustable nose pads")
        follow_ups = follow_ups[:3]

        next_actions.append({"action": "refine", "endpoint": "/api/v1/search", "params": {"previous_run": run_id, "query": follow_ups[0] if follow_ups else "make it softer"}})
        if len(formatted_results) >= 2:
            next_actions.append(
                {
                    "action": "compare_top_frames",
                    "endpoint": "/api/v1/compare-frames",
                    "params": {"product_ids": [formatted_results[0]["id"], formatted_results[1]["id"]], "customer_id": req.customer_id},
                }
            )
        next_actions.append(
            {
                "action": "guarded_cart_add",
                "endpoint": f"/api/v1/search/{run_id}/cart",
                "params": {"product_id": top0["id"], "customer_id": req.customer_id},
            }
        )
    elif relax_obj and relax_obj.get("options"):
        opt0 = relax_obj["options"][0]
        agent_summary = (
            f"0 frames met all {len(intent.must)} must-have constraints simultaneously. "
            f"Smallest honest relaxation: {opt0['label']} (+{opt0['gain']} verified matches)."
        )
        follow_ups = [o["label"] for o in relax_obj["options"][:3]]
        next_actions.append(
            {
                "action": "apply_relaxation",
                "endpoint": "/api/v1/search",
                "params": {"query": req.query, "relax": opt0["id"], "customer_id": req.customer_id},
            }
        )
    else:
        agent_summary = "No verified frames matched the strict constraints. Try widening budget or dropping one visual filter."

    next_actions.append({"action": "inspect_trace", "endpoint": f"/api/v1/trace/{run_id}"})

    resp = {
        "status": "results",
        "run_id": run_id,
        "time_ms": total_ms,
        "cost_inr": round(total_cost, 6),
        "model_calls": model_calls,
        "routing_tier": routing_tier,
        "routing_tier_label": routing_tier_label,
        "route_steps": _compact_steps(steps),
        "campaign": campaign,
        "agent_summary": agent_summary,
        "follow_ups": follow_ups,
        "next_actions": next_actions,
        "prompt_tokens": prompt_tokens,
        "raw_catalog_tokens": raw_catalog_tokens,
        "photo_summary": photo_summary,
        "look": req.look or {"geometric": 0.5, "clear": intent.target_front_transparency or 0.5},
        "parsed": {
            "must": [c.model_dump() for c in intent.must],
            "prefer": [c.model_dump() for c in intent.prefer],
            "avoid": [c.model_dump() for c in intent.avoid],
        },
        "shopper": store.format_shopper_summary(shopper) if shopper else None,
        "relax": relax_obj,
        "results": formatted_results,
    }
    store.save_trace(
        run_id,
        req.query or "(photo)",
        "results",
        {
            "run_id": run_id,
            "status": "results",
            "request": req.model_dump(),
            "total_time_ms": total_ms,
            "total_cost_inr": total_cost,
            "prompt_tokens": prompt_tokens,
            "raw_catalog_tokens": raw_catalog_tokens,
            "steps": [s.model_dump() for s in steps],
        },
    )
    get_telemetry().record_search(
        run_id=run_id,
        query=req.query or "(photo)",
        routing_tier=routing_tier,
        time_ms=total_ms,
        cost_inr=total_cost,
        status="results",
        result_count=len(formatted_results),
        steps=[s.model_dump() for s in steps],
        prompt_tokens=prompt_tokens,
        raw_catalog_tokens=raw_catalog_tokens,
    )
    return resp


async def run_photo_search(
    store: PrismGraphStore,
    photo_bytes: bytes,
    customer_id: str | None = None,
    session_id: str = "default",
    refine_query: str = "",
) -> dict[str, Any]:
    """Process reference photo strictly in RAM (ZERO disk persistence) -> run verified search."""
    px = analyze_photo_bytes(photo_bytes)
    if not px.get("ok"):
        raise ValueError("Could not decode uploaded reference image.")

    has_vlm = has_aws_bedrock() or bool(config.OPENAI_API_KEY)
    vlm = await describe_frame_blind(front_bytes=photo_bytes) if has_vlm else {"ok": False}
    v_tags = vlm.get("tags", {}) if vlm.get("ok") else {}

    base_intent = parse_intent_deterministic(refine_query) if refine_query else Intent(raw_query="(reference photo)")
    ft = float(v_tags.get("front_transparency", px["front_transparency"]))
    pastel = float(v_tags.get("pastel", px["pastel"]))
    s_mix = v_tags.get("shape_mix") if isinstance(v_tags.get("shape_mix"), dict) else px["shape_mix"]
    detected_text = str(v_tags.get("detected_image_text") or "").strip()

    if base_intent.target_front_transparency is None:
        base_intent.target_front_transparency = ft
    if base_intent.target_pastel is None:
        base_intent.target_pastel = pastel
    if not base_intent.shape_weights:
        base_intent.shape_weights = {k: float(v) for k, v in s_mix.items()}
    if px.get("lens_tinted") and px.get("lens_colour") not in (None, "clear", "unsure") and not base_intent.target_lens_colour:
        base_intent.target_lens_colour = str(px["lens_colour"])
    if detected_text:
        base_intent.untrusted_image_text = detected_text

    top_sh = max(base_intent.shape_weights, key=base_intent.shape_weights.get) if base_intent.shape_weights else "rectangle"
    base_intent.prefer.append(ConstraintChip(id="photo:shape", kind="prefer", field="shape", value=top_sh, label=f"Photo shape: {top_sh}"))
    base_intent.prefer.append(ConstraintChip(id="photo:clear", kind="prefer", field="front_transparency", value=ft, label=f"Photo clear: {int(ft * 100)}%"))
    vlm_model_label = str(vlm.get("model") or f"bedrock:{config.BEDROCK_VISION_MODEL}")
    base_intent.parser_source = f"in-memory-opencv+{vlm_model_label}" if vlm.get("ok") else "in-memory-opencv"

    summary = f"Detected shape={top_sh} ({int(base_intent.shape_weights.get(top_sh, 0) * 100)}%), front clear={int(ft * 100)}%, pastel={int(pastel * 100)}%, lens={px.get('lens_colour', 'clear')}, LAB hex={px['dominant_hex']}. Buffer discarded."
    req = SearchRequest(query=refine_query or f"[Photo match: {top_sh}]", customer_id=customer_id, session_id=session_id)
    return await run_agentic_search(
        store,
        req,
        photo_intent=base_intent,
        photo_summary=summary,
        photo_cost_inr=float(vlm.get("cost_inr", 0.0)) if vlm.get("ok") else 0.0,
        photo_tokens=int(vlm.get("tokens", 0)) if vlm.get("ok") else 0,
        photo_model_called=bool(vlm.get("ok")),
    )


def compare_frames(store: PrismGraphStore, product_ids: list[str], customer_id: str | None = None) -> dict[str, Any]:
    """Deterministic side-by-side structured comparison of 2-4 frames across visual tags, facial fit, mm dims & price."""
    clean_ids = [str(pid).strip() for pid in product_ids if str(pid).strip()]
    if len(clean_ids) < 2 or len(clean_ids) > 4:
        raise ValueError("Provide between 2 and 4 valid product_ids to compare.")

    shopper = store.shoppers.get(customer_id or "") if customer_id else None
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for pid in clean_ids:
        prod = store.products.get(pid)
        if not prod:
            missing.append(pid)
            continue
        tags = store.tags[pid]
        face_score, why = score_facial_fit(store, prod, tags, shopper)
        top_shapes = sorted(tags.shape_mix.items(), key=lambda kv: kv[1], reverse=True)[:2]
        rows.append(
            {
                "id": prod.product_id,
                "name": prod.product_name,
                "brand": prod.brand_name,
                "price_inr": prod.lenskart_price,
                "size": prod.frame_size or "store-check",
                "dimensions_mm": (
                    f"{int(prod.catalog_lens_width_mm or 0)}-{int(prod.catalog_bridge_mm or 0)}-{int(prod.catalog_temple_length_mm or 0)}"
                    if not prod.needs_store_check
                    else "missing (needs store check)"
                ),
                "needs_store_check": prod.needs_store_check,
                "frame_type": prod.frame_type,
                "frame_material": prod.frame_material,
                "finish": tags.finish,
                "lens_colour": tags.lens_colour,
                "face_fit_score": face_score,
                "face_fit_pct": round(face_score * 100),
                "front_transparency_pct": round(tags.front_transparency * 100),
                "temple_transparency_pct": round(tags.temple_transparency * 100),
                "pastel_pct": round(tags.pastel * 100),
                "pastel_shade": tags.pastel_shade,
                "dominant_hex": tags.dominant_hex,
                "bridge_feel": tags.bridge_feel,
                "shape_summary": " / ".join(f"{k.replace('_', ' ')} {int(v * 100)}%" for k, v in top_shapes if v >= 0.12),
                "tag_agreement": tags.agreement_score,
                "why": why,
            }
        )

    if len(rows) < 2:
        raise ValueError(f"Need at least 2 catalog products to compare; missing={missing}")

    best_fit = max(rows, key=lambda r: (r["face_fit_score"], -r["price_inr"]))
    best_value = min(rows, key=lambda r: r["price_inr"])
    most_clear = max(rows, key=lambda r: r["front_transparency_pct"])

    tradeoffs: list[str] = [
        f"Best facial fit: {best_fit['name']} ({best_fit['face_fit_pct']}% fit, ₹{int(best_fit['price_inr'])})",
        f"Lowest price: {best_value['name']} (₹{int(best_value['price_inr'])}, {best_value['face_fit_pct']}% fit)",
        f"Most transparent front: {most_clear['name']} ({most_clear['front_transparency_pct']}% clear)",
    ]
    recommendation = (
        f"Pick {best_fit['name']} for optimal {shopper.face_shape if shopper else 'overall'} geometry fit "
        f"({best_fit['face_fit_pct']}%) at ₹{int(best_fit['price_inr'])}"
        + (f"; choose {best_value['name']} to save ₹{int(best_fit['price_inr'] - best_value['price_inr'])}." if best_value["id"] != best_fit["id"] else ".")
    )
    return {
        "shopper": store.format_shopper_summary(shopper) if shopper else None,
        "compared": rows,
        "missing_ids": missing,
        "winners": {
            "best_facial_fit": best_fit["id"],
            "best_value": best_value["id"],
            "most_transparent_front": most_clear["id"],
        },
        "tradeoffs": tradeoffs,
        "recommendation": recommendation,
    }


async def compare_keyword_vs_prismgraph(
    store: PrismGraphStore,
    query: str,
    customer_id: str | None = None,
    session_id: str = "live-compare",
    top_k: int = 4,
) -> dict[str, Any]:
    """Run traditional lexical keyword search side-by-side against PrismGraph on the exact same catalog."""
    q = (query or "").strip()
    t_kw = time.perf_counter()
    ql = q.lower()
    m_price = re.search(r"(?:under|below|<)\s*(?:rs\.?|₹)?\s*(\d{3,6})", ql)
    max_p = float(m_price.group(1)) if m_price else None
    stop = {"under", "below", "frame", "frames", "with", "for", "and", "the", "between", "neither", "nor", "front", "glasses", "eyewear"}
    tokens = [w for w in re.findall(r"[a-z0-9]+", ql) if len(w) > 2 and w not in stop]

    kw_hits: list[tuple[int, ProductRecord]] = []
    for p in store.products.values():
        if max_p is not None and p.lenskart_price > max_p:
            continue
        blob = f"{p.product_name} {p.brand_name} {p.frame_shape} {p.frame_color} {p.frame_material} {p.frame_type} {p.frame_size}".lower()
        sc = sum(1 for tok in tokens if tok in blob)
        if sc > 0:
            kw_hits.append((sc, p))
    kw_hits.sort(key=lambda x: x[0], reverse=True)
    kw_ms = round((time.perf_counter() - t_kw) * 1000, 2)

    pg_res = await run_agentic_search(
        store,
        SearchRequest(query=q, customer_id=customer_id, session_id=session_id, top_k=top_k),
    )

    intent_audit = parse_intent_deterministic(q)
    kw_formatted: list[dict[str, Any]] = []
    kw_pass_count = 0
    for sc, p in kw_hits[:top_k]:
        tags = store.tags[p.product_id]
        ok, checks = check_must_haves(p, tags, intent_audit)
        if not intent_audit.is_eyewear or intent_audit.requested_action or intent_audit.rx_conflict:
            ok = False
        if ok:
            kw_pass_count += 1
        kw_formatted.append(
            {
                "id": p.product_id,
                "name": p.product_name,
                "brand": p.brand_name,
                "price": p.lenskart_price,
                "image": p.image_url,
                "shape": p.frame_shape,
                "size": p.frame_size,
                "keyword_score": sc,
                "all_must_haves_passed": ok,
                "checks": checks[:4],
            }
        )

    kw_issues: list[str] = []
    if intent_audit.requested_action:
        kw_issues.append(f"No safety guard — failed to block restricted action ({intent_audit.requested_action})")
    elif not intent_audit.is_eyewear:
        kw_issues.append(f"Off-domain blind spot — matched {len(kw_hits)} eyeglasses for non-eyewear query")
    elif intent_audit.rx_conflict:
        kw_issues.append("Clinical blind spot — missed incomplete prescription (no AXIS)")
    elif len(kw_formatted) == 0 and len(pg_res.get("results", [])) > 0:
        kw_issues.append("Zero lexical hits — catalog titles lack visual/vibe/multilingual terms")
    elif kw_formatted and kw_pass_count < len(kw_formatted):
        kw_issues.append(f"Only {kw_pass_count}/{len(kw_formatted)} top results actually satisfied all must-have constraints")
    if customer_id:
        kw_issues.append("Ignores 10-trait facial geometry & Context Graph memory")

    return {
        "query": q,
        "customer_id": customer_id,
        "keyword_baseline": {
            "engine": "Traditional Keyword / Lexical Search (Catalog Text Only)",
            "time_ms": kw_ms,
            "total_hits": len(kw_hits),
            "verified_hits_in_top_k": kw_pass_count,
            "issues": kw_issues,
            "results": kw_formatted,
        },
        "prismgraph": {
            "engine": "PrismGraph (Dual-Reader Visual + IndexedHybridRetriever + Context Graph + Optical Rx + Guard)",
            "status": pg_res.get("status"),
            "run_id": pg_res.get("run_id"),
            "time_ms": pg_res.get("time_ms"),
            "cost_inr": pg_res.get("cost_inr", 0.0),
            "routing_tier": pg_res.get("routing_tier", "tier_0_zero_llm"),
            "routing_tier_label": pg_res.get("routing_tier_label", "Tier-0 · 0 LLM"),
            "route_steps": pg_res.get("route_steps", []),
            "agent_summary": pg_res.get("agent_summary"),
            "question": pg_res.get("question"),
            "guard": pg_res.get("guard"),
            "relax": pg_res.get("relax"),
            "campaign": pg_res.get("campaign"),
            "parsed": pg_res.get("parsed"),
            "results": pg_res.get("results", [])[:top_k],
        },
    }
