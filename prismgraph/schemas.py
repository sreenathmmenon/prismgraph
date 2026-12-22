"""Strict Pydantic v2 contracts for PrismGraph skills, graph, guard, and API."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


SHAPE_KEYS = (
    "round",
    "oval",
    "square",
    "rectangle",
    "geometric",
    "cat_eye",
    "aviator",
    "wayfarer",
    "clubmaster",
)
BRIDGE_VALUES = ("keyhole", "saddle", "sculpted_acetate", "nose_pad_metal", "double_bridge", "not_applicable", "unsure")
FINISH_VALUES = ("matte", "glossy", "tortoise", "smoky", "crystal", "gradient", "metallic", "unsure")
LENS_COLOUR_VALUES = ("clear", "grey", "green", "brown", "blue", "yellow", "pink", "unsure")
LENS_EFFECT_VALUES = ("plain", "polarized", "mirrored", "gradient", "photochromic", "blue_cut", "unsure")


class VisualTags(BaseModel):
    product_id: str
    # Separate front vs temple transparency (mixed materials fix)
    front_transparency: float = Field(0.0, ge=0.0, le=1.0)
    temple_transparency: float = Field(0.0, ge=0.0, le=1.0)
    transparency_band: Literal["opaque", "semi_translucent", "translucent", "crystal_clear", "unsure"] = "opaque"

    # 4 Clean Visual Zones (Front, Temple, Bridge, Lens) + Finish
    finish: Literal["matte", "glossy", "tortoise", "smoky", "crystal", "gradient", "metallic", "unsure"] = "unsure"
    lens_colour: Literal["clear", "grey", "green", "brown", "blue", "yellow", "pink", "unsure"] = "clear"
    lens_effect: Literal["plain", "polarized", "mirrored", "gradient", "photochromic", "blue_cut", "unsure"] = "plain"
    temple_accent_colour: str | None = None
    bridge_colour: str | None = None
    front_colour_primary: str = ""
    temple_colour_primary: str = ""

    # Masked CIELAB pastel & colour nuance
    pastel: float = Field(0.0, ge=0.0, le=1.0)
    pastel_shade: str = "not_applicable"
    colour_nuance: str = "unsure"
    undertone: Literal["warm", "cool", "neutral", "unsure"] = "neutral"
    dominant_hex: str = "#334155"
    lab_l: float = 50.0
    lab_a: float = 0.0
    lab_b: float = 0.0
    lab_chroma: float = 10.0

    # Bridge feel & hybrid shape geometry
    bridge_feel: str = "unsure"
    shape_mix: dict[str, float] = Field(default_factory=lambda: {"rectangle": 1.0})
    upper_rim: str = "balanced"
    lower_rim: str = "balanced"
    rim_thickness: Literal["thin", "medium", "bold", "rimless", "unsure"] = "medium"
    contour_confidence: float = Field(0.75, ge=0.0, le=1.0)

    # Dual-reader provenance & verification
    pixel_measured: bool = False
    vlm_measured: bool = False
    agreement_score: float = Field(0.80, ge=0.0, le=1.0)
    tag_status: Literal["published", "disputed", "baseline_only"] = "baseline_only"
    evidence: list[str] = Field(default_factory=list)
    schema_version: str = "tags-v2.0"
    model_version: str = "opencv-mask-v2"
    updated_at: str = ""


class ProductRecord(BaseModel):
    product_id: str
    product_name: str
    brand_name: str
    collection_group: str = ""
    classification: str = "eyeframe"
    category: str = "eyeglasses"
    product_gender: str = ""
    frame_shape: str = ""
    frame_type: str = ""
    frame_material: str = ""
    temple_material: str = ""
    frame_color: str = ""
    temple_colour: str = ""
    frame_size: str = ""
    size_code: str = ""
    weight_g: float | None = None
    weight_group: str = ""
    prescription_types: str = ""
    high_dia: bool = False
    colour_variant_ids: list[str] = Field(default_factory=list)
    is_clip_on: bool = False
    is_polarized: bool = False
    supports_power: bool = True
    market_price: float = 0.0
    lenskart_price: float = 0.0
    image_url: str = ""
    side_image_url: str = ""
    model_name: str = ""
    # Explicitly nullable — NEVER impute missing mm dimensions!
    catalog_bridge_mm: float | None = None
    catalog_frame_width_mm: float | None = None
    catalog_lens_width_mm: float | None = None
    catalog_temple_length_mm: float | None = None
    needs_store_check: bool = False
    dirty_flags: list[str] = Field(default_factory=list)
    purchase_count: int = 0


class ShopperRecord(BaseModel):
    customer_id: str
    customer_name: str
    customer_gender: str = ""
    age_years: int | None = None
    age_band: str = ""
    zone: str = ""
    # 10 real facial anatomy attributes
    face_shape: str = ""
    skin_tone: str = ""
    face_proportion: str = ""
    brow_eye_gap: str = ""
    canthal_tilt: str = ""
    nose_alar: str = ""
    nose_length: str = ""
    philtrum: str = ""
    facial_hair: str = ""
    pd_mm: float | None = None
    pd_band: str = ""
    # Prescription
    vision: str = ""
    astigmatism: str = ""
    sph_right: float | None = None
    cyl_right: float | None = None
    axis_right: float | None = None
    sph_left: float | None = None
    cyl_left: float | None = None
    axis_left: float | None = None
    inferred_size_band: str = "Medium"


class ConstraintChip(BaseModel):
    id: str
    kind: Literal["must", "prefer", "avoid"]
    field: str
    value: Any
    label: str


class Intent(BaseModel):
    raw_query: str = ""
    is_eyewear: bool = True
    unrecognized: bool = False
    category: str | None = None
    must: list[ConstraintChip] = Field(default_factory=list)
    prefer: list[ConstraintChip] = Field(default_factory=list)
    avoid: list[ConstraintChip] = Field(default_factory=list)
    shape_weights: dict[str, float] = Field(default_factory=dict)
    target_front_transparency: float | None = None
    target_temple_transparency: float | None = None
    target_pastel: float | None = None
    target_bridge_feel: str | None = None
    target_upper_rim: str | None = None
    target_lower_rim: str | None = None
    target_finish: str | None = None
    target_lens_colour: str | None = None
    target_lens_effect: str | None = None
    temple_accent_colour: str | None = None
    bridge_colour: str | None = None
    weight_pref: str | None = None
    is_clip_on: bool = False
    is_polarized: bool = False
    needs_power: bool = False
    colours: list[str] = Field(default_factory=list)
    materials: list[str] = Field(default_factory=list)
    frame_types: list[str] = Field(default_factory=list)
    brands: list[str] = Field(default_factory=list)
    size_band: str | None = None
    max_price: float | None = None
    min_price: float | None = None
    requested_action: str | None = None
    rx_conflict: str | None = None
    rx_question: str | None = None
    untrusted_image_text: str | None = None
    residual_tokens: list[str] = Field(default_factory=list)
    typo_corrections: dict[str, str] = Field(default_factory=dict)
    parser_source: str = "deterministic"


class GuardDecision(BaseModel):
    allow: bool
    tier: Literal[0, 1, 2, 3]
    action: str
    codes: list[str] = Field(default_factory=list)
    reason: str
    layer: str = "deterministic_policy"
    queue_id: str | None = None


class TraceStep(BaseModel):
    name: str
    model: str = "deterministic"
    time_ms: float = 0.0
    cost_inr: float = 0.0
    tokens: int = 0
    verdict: str = "ok"
    note: str = ""
    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    query: str = ""
    customer_id: str | None = None
    session_id: str = "default"
    drop: list[str] = Field(default_factory=list)
    look: dict[str, float] | None = None
    previous_run: str | None = None
    relax: str | None = None
    reject: str | None = None
    top_k: int = 10


class CartActionRequest(BaseModel):
    product_id: str
    expected_revision: int | None = None
    customer_id: str | None = None
    override_rx: bool = False
    request_refund: bool = False


class StaffVerdictRequest(BaseModel):
    verdict: Literal["approved", "rejected"]
