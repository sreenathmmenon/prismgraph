"""Workstream A Verification Suite: Optical Domain, 9 Shapes, Matte Fix, Lens Mask,
Optical Rx Physics (|SPH|+|CYL| + Decentration), Pan-India Residual-Token Multilingual Router,
Gibberish Refusal, Rollbackable Tag Overrides, IndexedHybridRetriever, and refine_from_anchor.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import cv2
import numpy as np
import pytest

import config
from prismgraph.data.loader import build_baseline_tags
from prismgraph.enrichment.pixel_reader import measure_frame_pixels
from prismgraph.graph.store import FACE_SHAPE_SUITS, PrismGraphStore
from prismgraph.schemas import ProductRecord, SearchRequest, SHAPE_KEYS, ShopperRecord
from prismgraph.skills.intent_parser import (
    _L1_INTENT_CACHE,
    normalize_catalog_typos,
    parse_intent_deterministic,
    parse_intent_multilingual,
)
from prismgraph.skills.search_engine import (
    IndexedHybridRetriever,
    check_must_haves,
    evaluate_optical_rx_safety,
    refine_from_anchor,
    run_agentic_search,
)
from prismgraph.skills.semantic_planner import (
    _PLANNER_CACHE,
    maybe_plan_semantic_intent,
    needs_semantic_planning,
)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    db_file = tmp_path_factory.mktemp("db_v2") / "test_v2.sqlite"
    return PrismGraphStore(config.DEFAULT_DATA_CSV, db_file)


# ---------------------------------------------------------------------------
# 1. 9 Shapes + FACE_SHAPE_SUITS + Matte Bug Fix + 4 Clean Visual Zones
# ---------------------------------------------------------------------------

def test_nine_shapes_and_face_shape_suits():
    assert len(SHAPE_KEYS) == 9
    assert "wayfarer" in SHAPE_KEYS
    assert "clubmaster" in SHAPE_KEYS
    for face_shape, suits in FACE_SHAPE_SUITS.items():
        assert "wayfarer" in suits, f"Missing wayfarer in FACE_SHAPE_SUITS[{face_shape}]"
        assert "clubmaster" in suits, f"Missing clubmaster in FACE_SHAPE_SUITS[{face_shape}]"

    it_w = parse_intent_deterministic("black wayfarer sunglasses")
    assert "wayfarer" in it_w.shape_weights
    assert it_w.category == "sunglasses"

    it_b = parse_intent_deterministic("tortoise browline eyeglasses")
    assert "clubmaster" in it_b.shape_weights
    assert it_b.category == "eyeglasses"


def test_matte_bug_fix_and_visual_zones_in_loader():
    matte_prod = ProductRecord(
        product_id="SKU-MATTE-01",
        product_name="Matte Black Full Rim Wayfarer Acetate Eyeglasses",
        brand_name="Vincent Chase",
        frame_shape="Wayfarer",
        frame_type="Full Rim",
        frame_material="Acetate",
        temple_material="Acetate",
        frame_color="Black",
        temple_colour="Red",
        lenskart_price=1999.0,
    )
    tags = build_baseline_tags(matte_prod)
    assert tags.finish == "matte"
    assert tags.front_transparency == 0.0, "Matte frame must NEVER be marked translucent!"
    assert tags.transparency_band == "opaque"
    assert tags.front_colour_primary == "black"
    assert tags.temple_colour_primary == "red"
    assert tags.temple_accent_colour == "red"
    assert tags.shape_mix.get("wayfarer", 0.0) >= 0.70

    # Sunglass lens colour & polarized effect
    sun_prod = ProductRecord(
        product_id="SKU-SUN-01",
        product_name="Green Polarized Black Full Rim Clubmaster Sunglasses",
        brand_name="Vincent Chase",
        category="sunglasses",
        frame_shape="Clubmaster",
        frame_type="Full Rim",
        frame_material="Acetate",
        frame_color="Black",
        is_polarized=True,
        supports_power=False,
        lenskart_price=2499.0,
    )
    sun_tags = build_baseline_tags(sun_prod)
    assert sun_tags.lens_colour == "green"
    assert sun_tags.lens_effect == "polarized"
    assert sun_tags.shape_mix.get("clubmaster", 0.0) >= 0.70


# ---------------------------------------------------------------------------
# 2. Pixel Reader Tinted Sunglass Lens Separation Fix
# ---------------------------------------------------------------------------

def test_pixel_reader_separates_tinted_sunglass_lenses_from_frame_rim():
    # Pure white background, thick dark black rim, saturated green tinted sunglass lens interiors
    img = np.full((260, 520, 3), 255, dtype=np.uint8)
    # Filled green lenses (BGR = (40, 145, 35))
    cv2.rectangle(img, (50, 65), (225, 195), (40, 145, 35), -1)
    cv2.rectangle(img, (295, 65), (470, 195), (40, 145, 35), -1)
    # Thick black frame rim around lenses + bridge
    cv2.rectangle(img, (44, 59), (231, 201), (18, 18, 18), 14)
    cv2.rectangle(img, (289, 59), (476, 201), (18, 18, 18), 14)
    cv2.line(img, (231, 115), (289, 115), (18, 18, 18), 12)

    ok, buf = cv2.imencode(".png", img)
    assert ok
    res = measure_frame_pixels(buf.tobytes(), is_rimless=False)
    assert res["ok"] is True
    assert res["lens_tinted"] is True
    assert res["lens_colour"] == "green", f"Expected green lens, got {res}"
    # Frame rim dominant color must stay dark black (NOT green!)
    assert res["lab_l"] < 30.0, f"Tinted green lens corrupted frame rim lightness: {res}"
    assert res["lab_chroma"] < 15.0, f"Tinted green lens corrupted frame rim chroma: {res}"
    # All 9 shapes present in pixel shape_mix
    assert set(res["shape_mix"].keys()) == set(SHAPE_KEYS)


# ---------------------------------------------------------------------------
# 3. Context Graph SAME_MOLD_VARIANT + Rollbackable Tag Overrides
# ---------------------------------------------------------------------------

def test_store_tag_override_and_atomic_rollback(tmp_path):
    s = PrismGraphStore(config.DEFAULT_DATA_CSV, tmp_path / "ovr.sqlite")
    pid = next(iter(s.products.keys()))
    orig_finish = s.tags[pid].finish
    orig_bridge = s.tags[pid].bridge_feel

    applied = s.apply_tag_override(pid, {"finish": "matte", "bridge_feel": "keyhole"}, override_id="ovr-test-01")
    assert applied["ok"] is True
    assert s.tags[pid].finish == "matte"
    assert s.tags[pid].bridge_feel == "keyhole"
    assert s.graph.has_edge(f"product:{pid}", "bridge:keyhole")

    rb = s.rollback_tag_override("ovr-test-01")
    assert rb["ok"] is True and rb["restored"] is True
    assert s.tags[pid].finish == orig_finish
    assert s.tags[pid].bridge_feel == orig_bridge


# ---------------------------------------------------------------------------
# 4. Edit-1 Typo Normalizer + Zone-Scoped Attributes
# ---------------------------------------------------------------------------

def test_edit1_typo_normalizer_and_zone_scoped_attributes():
    for bad, expected in (
        ("sqquare", "square"),
        ("heexagon", "hexagon"),
        ("tansparent", "transparent"),
        ("wayferer", "wayfarer"),
        ("powred", "powered"),
        ("lence", "lens"),
        ("squre", "square"),
    ):
        norm, corr = normalize_catalog_typos(bad)
        assert norm == expected, f"Expected '{bad}' -> '{expected}', got '{norm}'"
        assert corr.get(bad) == expected

    # Zone-scoped: "black frame with red temple tip" -> black front MUST, red temple accent PREFER (not front color!)
    it1 = parse_intent_deterministic("black frame with red temple tip")
    assert "black" in it1.colours
    assert "red" not in it1.colours
    assert it1.temple_accent_colour == "red"
    assert any(c.field == "temple_accent_colour" and c.value == "red" for c in it1.prefer)

    # Zone-scoped: "gold bridge round frame"
    it2 = parse_intent_deterministic("gold bridge round frame")
    assert it2.bridge_colour == "gold"
    assert "round" in it2.shape_weights
    assert "gold" not in it2.colours

    # Zone-scoped: "green lens polarized sunglasses"
    it3 = parse_intent_deterministic("green lens polarized sunglasses")
    assert it3.category == "sunglasses"
    assert it3.target_lens_colour == "green"
    assert it3.target_lens_effect == "polarized"
    assert it3.is_polarized is True
    assert "green" not in it3.colours

    # Zone-scoped: "matte finish black square" -> matte is finish, NEVER transparent!
    it4 = parse_intent_deterministic("matte finish black square")
    assert it4.target_finish == "matte"
    assert it4.target_front_transparency is None


# ---------------------------------------------------------------------------
# 5. Pan-India Residual-Token Multilingual Router + Gibberish Refusal
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "query,expected_residual",
    [
        ("karuppu round kannadi", "karuppu"),       # Tanglish (Tamil)
        ("katti illatha kannada", "illatha"),       # Manglish (Malayalam)
        ("kappu kannadaka", "kappu"),               # Kanglish (Kannada)
        ("nalla kalladdalu", "kalladdalu"),         # Tenglish (Telugu)
        ("dhoop ka chashma", "dhoop"),              # Hinglish sunglasses
        ("patla rimless", "patla"),                 # Hinglish thin rimless
        ("shaadi ke liye chashma", "shaadi"),       # Hinglish wedding vibe
    ],
)
def test_pan_india_residual_token_escalation(query: str, expected_residual: str):
    it = parse_intent_deterministic(query)
    assert expected_residual in it.residual_tokens, f"Expected '{expected_residual}' in {it.residual_tokens} for '{query}'"
    assert needs_semantic_planning(it, query) is True


def test_understood_english_query_stays_tier0():
    q = "black round acetate eyeglasses under 2500"
    it = parse_intent_deterministic(q)
    assert it.residual_tokens == []
    assert needs_semantic_planning(it, q) is False


def test_semantic_planner_routes_via_slm_adapter_and_caches(tmp_path):
    _PLANNER_CACHE.clear()
    q = "karuppu round kannadi"
    it = parse_intent_deterministic(q)
    mock_resp = {
        "ok": True,
        "data": {
            "category": "eyeglasses",
            "primary_shape": "round",
            "must_colors": ["black"],
            "reasoning": "Tamil 'karuppu' = black, 'kannadi' = eyeglasses",
        },
        "model": "vllm:qwen-3b",
        "tokens": 64,
        "cost_inr": 0.001,
    }
    with patch("prismgraph.skills.semantic_planner.invoke_small_model_json", new=AsyncMock(return_value=mock_resp)) as mocked:
        enriched, meta = asyncio.run(maybe_plan_semantic_intent(q, it))
        assert mocked.call_count == 1
        assert meta["used"] is True and meta["model_called"] is True
        assert enriched.category == "eyeglasses"
        assert "black" in enriched.colours
        assert "round" in enriched.shape_weights

        # Second identical call MUST hit ProductionCache with 0 SLM calls
        enriched2, meta2 = asyncio.run(maybe_plan_semantic_intent(q, it))
        assert mocked.call_count == 1
        assert meta2["cached"] is True and meta2["model_called"] is False
        assert "black" in enriched2.colours


def test_gibberish_unrecognized_refusal_via_slm_and_offline(store):
    _PLANNER_CACHE.clear()
    mock_unrec = {
        "ok": True,
        "data": {"unrecognized": True, "reasoning": "Random keyboard mash"},
        "model": "vllm:qwen-3b",
        "tokens": 20,
        "cost_inr": 0.0002,
    }
    with patch("prismgraph.skills.semantic_planner.invoke_small_model_json", new=AsyncMock(return_value=mock_unrec)):
        res = asyncio.run(run_agentic_search(store, SearchRequest(query="asaaasasa")))
        assert res["status"] == "ask"
        assert res["results"] == []


def test_indic_script_routes_via_slm_adapter():
    mock_tr = {
        "ok": True,
        "data": {"english": "black round eyeglasses under 2000"},
        "model": "vllm:qwen-3b",
        "tokens": 42,
        "cost_inr": 0.0005,
    }
    with patch("prismgraph.skills.intent_parser.invoke_small_model_json", new=AsyncMock(return_value=mock_tr)) as mocked:
        it, meta = asyncio.run(parse_intent_multilingual("काला गोल चश्मा 2000 के अंदर"))
        assert mocked.call_count == 1
        assert meta["model_called"] is True
        assert "black" in it.colours
        assert "round" in it.shape_weights
        assert it.max_price == 2000.0


# ---------------------------------------------------------------------------
# 6. Real Optical Rx Physics (|SPH|+|CYL|, Decentration, High-Dia, Powered Sunglasses)
# ---------------------------------------------------------------------------

def test_optical_rx_steepest_meridian_decentration_and_powered_sunglasses():
    # Shopper has |SPH|=2.50 (<4.0!) + |CYL|=2.00 => steepest meridian = 4.50D (>= 4.0D!) and PD=60mm
    shopper = ShopperRecord(
        customer_id="RX-TEST-1",
        customer_name="Optical Test",
        face_shape="Oval",
        pd_mm=60.0,
        sph_right=-2.50,
        cyl_right=-2.00,
        axis_right=90.0,
        sph_left=-2.00,
        cyl_left=-1.50,
        axis_left=85.0,
    )
    rimless_wide = ProductRecord(
        product_id="SKU-RIM-WIDE",
        product_name="Silver Rimless Rectangle",
        brand_name="John Jacobs",
        frame_type="Rimless",
        catalog_lens_width_mm=58.0,
        catalog_bridge_mm=18.0,  # Decentration = (58 + 18 - 60) / 2 = +8.0 mm (> 5mm!)
        high_dia=False,
    )
    fullrim_centered = ProductRecord(
        product_id="SKU-FULL-CTR",
        product_name="Black Full Rim Acetate",
        brand_name="Vincent Chase",
        frame_type="Full Rim",
        frame_material="Acetate",
        catalog_lens_width_mm=48.0,
        catalog_bridge_mm=16.0,  # Decentration = (48 + 16 - 60) / 2 = +2.0 mm (optimal!)
        high_dia=True,
    )
    non_power_sun = ProductRecord(
        product_id="SKU-SUN-NOPWR",
        product_name="Wraparound Non-Power Sunglasses",
        brand_name="Oakley",
        category="sunglasses",
        frame_type="Full Rim",
        supports_power=False,
    )

    ev_rim = evaluate_optical_rx_safety(rimless_wide, shopper)
    ev_full = evaluate_optical_rx_safety(fullrim_centered, shopper)
    ev_sun = evaluate_optical_rx_safety(non_power_sun, shopper)

    assert ev_rim["steepest_meridian_d"] == 4.5
    assert ev_rim["decentration_mm"] == 8.0
    assert ev_rim["high_dia_needed"] is True
    assert ev_full["decentration_mm"] == 2.0
    assert ev_full["rx_fit"] > ev_rim["rx_fit"] + 0.50
    assert ev_sun["supports_power_ok"] is False
    assert ev_sun["rx_fit"] <= 0.20

    # check_must_haves rejects supports_power=False when user asks for "powered sunglasses"
    it_pwr = parse_intent_deterministic("powered sunglasses")
    assert it_pwr.needs_power is True
    ok_sun, _ = check_must_haves(non_power_sun, build_baseline_tags(non_power_sun), it_pwr)
    assert ok_sun is False


# ---------------------------------------------------------------------------
# 7. Explicit Shape Never Overridden by Face-Fit + refine_from_anchor + IndexedHybridRetriever
# ---------------------------------------------------------------------------

def test_explicit_shape_never_overridden_by_face_fit(store):
    sq_shopper = next(s for s in store.shoppers.values() if s.face_shape == "Square")
    res = asyncio.run(run_agentic_search(store, SearchRequest(query="square eyeglasses", customer_id=sq_shopper.customer_id)))
    assert res["status"] == "results" and len(res["results"]) > 0
    for item in res["results"]:
        assert item["shape"].lower() == "square" or item["attrs"]["shape_mix"].get("square", 0.0) >= 0.30


def test_refine_from_anchor_with_same_mold_and_concessions(tmp_path):
    s = PrismGraphStore(config.DEFAULT_DATA_CSV, tmp_path / "anchor.sqlite")
    # Pick two products and wire an explicit SAME_MOLD_VARIANT edge to prove variant prioritization
    pids = list(s.products.keys())
    anchor_id = pids[0]
    anchor = s.products[anchor_id]
    # Find another product with a DIFFERENT color and same shape if possible
    alt_id = next(
        (pid for pid in pids[1:] if s.products[pid].frame_color.lower() != anchor.frame_color.lower() and s.products[pid].frame_shape == anchor.frame_shape),
        pids[1],
    )
    s.graph.add_edge(f"product:{anchor_id}", f"product:{alt_id}", relation="SAME_MOLD_VARIANT", weight=1.0, source="test")

    ref = refine_from_anchor(s, anchor_id, "like this in another colour")
    assert ref["anchor_product_id"] == anchor_id
    assert all(r["id"] != anchor_id for r in ref["results"])
    assert len(ref["results"]) >= 1
    assert ref["results"][0]["id"] == alt_id
    assert ref["results"][0]["is_same_mold_variant"] is True

    # Test single-concession tradeoff when delta makes exact locked set empty
    ref_impossible = refine_from_anchor(s, anchor_id, "like this in neon green under 50")
    assert ref_impossible["exact_match_count"] == 0


def test_indexed_hybrid_retriever_live_store(store):
    ret = IndexedHybridRetriever.from_store(store)
    hits = ret.search("black sqquare eyeglasses", top_k=5)
    assert len(hits) >= 3
    top_rec = hits[0]["record"]
    assert top_rec["shape"] == "square"
    assert "black" in top_rec["color"] or "black" in top_rec["blob"]
