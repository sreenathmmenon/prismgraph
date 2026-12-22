"""Tier-1 Self-Caching Universal Multilingual & Visual Semantic Intent Planner.

Zero-latency-regression + Zero-hardcoding-bias rules:
- Fully understood English / catalog / known-Hinglish queries have 0 unexplained residual tokens ->
  stay 100% Tier-0 (~1-3 ms, ₹0.00).
- ANY query with >= 1 unexplained non-brand residual token (Tanglish, Manglish, Kanglish, Tenglish,
  unseen Hinglish, regional code-mixing, or rich vibe/persona/occasion) OR zero extracted visual
  signals on a >= 2-word query escalates once via `slm_adapter.invoke_small_model_json` and
  self-caches in `ProductionCache` (repeat hits ~1 ms, ₹0.00).
- Planner outputs still pass through the exact same deterministic `check_must_haves` verifier and
  two-layer guard, and explicit category/shape/color never get overridden by Face-Fit.
"""

from __future__ import annotations

import re
from typing import Any

import config
from prismgraph.llm.cache import get_cache
from prismgraph.llm.slm_adapter import invoke_small_model_json
from prismgraph.schemas import (
    ConstraintChip,
    FINISH_VALUES,
    Intent,
    LENS_COLOUR_VALUES,
    LENS_EFFECT_VALUES,
    SHAPE_KEYS,
)

_PLANNER_CACHE = get_cache("semantic_planner", max_size=512, ttl_seconds=3600.0)

_PLANNER_SYSTEM = """You are an expert global multilingual eyewear stylist and optometric search planner for PrismGraph.
You fluently understand ANY human language, native script, or Romanized code-mixing worldwide (including English, South Asian, East Asian, Middle Eastern, Southeast Asian, and European languages) PLUS unstructured style vibes, personas, and occasions.
Convert the shopper query into structured visual eyewear metadata.
Return STRICT JSON ONLY with these optional keys:
{
  "unrecognized": false,
  "category": "eyeglasses" | "sunglasses" | "clip_on" | null,
  "primary_shape": "round" | "oval" | "square" | "rectangle" | "geometric" | "cat_eye" | "aviator" | "wayfarer" | "clubmaster" | null,
  "shape_weights": {"<shape_key>": <float 0.1-1.0>},
  "must_colors": ["black" | "gold" | "silver" | "brown" | "tortoise" | "blue" | "pink" | "green" | "gunmetal" | "red" | "maroon" | "grey" | "purple" | "white" | "yellow" | "rose gold"],
  "preferred_colors": ["..."],
  "finish": "matte" | "glossy" | "tortoise" | "smoky" | "crystal" | "gradient" | "metallic" | null,
  "lens_colour": "clear" | "grey" | "green" | "brown" | "blue" | "yellow" | "pink" | null,
  "lens_effect": "plain" | "polarized" | "mirrored" | "gradient" | "photochromic" | "blue_cut" | null,
  "weight_pref": "light" | "thin" | "bold" | "heavy" | null,
  "target_front_transparency": 0.0 to 1.0 or null,
  "target_pastel": 0.0 to 1.0 or null,
  "target_bridge_feel": "keyhole" | "saddle" | "nose_pad_metal" | "double_bridge" | "sculpted_acetate" | null,
  "target_upper_rim": "structured" | "brow_accent" | "upswept" | "soft_curved" | null,
  "target_lower_rim": "soft_curved" | "open_wire" | "tapered" | null,
  "preferred_materials": ["metal" | "titanium" | "acetate" | "tr90" | "stainless steel"],
  "preferred_frame_type": "Full Rim" | "Half Rim" | "Rimless" | null,
  "reasoning": "one concise sentence explaining the multilingual/visual translation"
}
RULES:
- If the query is random gibberish, keyboard mash, or has NO recognizable eyewear meaning/vibe/language intent in any language, return STRICT JSON ONLY: {"unrecognized": true, "reasoning": "Query contains no recognizable eyewear intent."}
- For any non-English or Romanized code-mixed query, translate the full meaning accurately into explicit eyewear attributes (category, shape, colors, finish, lens tint/effect, weight, rim type) without dropping any shopper requirement.
- Valid shape keys (9): round, oval, square, rectangle, geometric, cat_eye, aviator, wayfarer, clubmaster.
- Use must_colors ONLY for colors explicitly named by the shopper in any language; use preferred_colors for soft style suggestions.
- Never invent prices or ignore safety rules."""

# Lightweight deterministic fallback priors ONLY for classic style vibes when SLM is offline/unavailable
_VIBE_PRIORS: list[tuple[tuple[str, ...], dict[str, Any]]] = [
    (
        ("harry potter", "wizard", "scholar", "intellectual", "academia", "dark academia", "vintage nerd", "retro"),
        {
            "primary_shape": "round",
            "shape_weights": {"round": 0.72, "oval": 0.18, "geometric": 0.10},
            "target_front_transparency": 0.20,
            "target_bridge_feel": "nose_pad_metal",
            "preferred_colors": ["gold", "black", "tortoise"],
            "preferred_materials": ["metal", "titanium"],
            "reasoning": "Mapped classic scholarly/vintage look to thin round metal frames with nose pads.",
        },
    ),
    (
        ("steve jobs", "minimalist", "barely there", "invisible", "clean girl", "quiet luxury"),
        {
            "shape_weights": {"round": 0.45, "oval": 0.30, "rectangle": 0.25},
            "target_front_transparency": 0.75,
            "target_bridge_feel": "nose_pad_metal",
            "preferred_frame_type": "Rimless",
            "preferred_materials": ["titanium", "metal"],
            "reasoning": "Mapped minimalist/barely-there aesthetic to lightweight translucent or rimless frames.",
        },
    ),
    (
        ("tony stark", "top gun", "edgy", "bold boss", "rockstar"),
        {
            "primary_shape": "aviator",
            "shape_weights": {"aviator": 0.65, "geometric": 0.20, "square": 0.15},
            "target_bridge_feel": "double_bridge",
            "preferred_colors": ["gold", "gunmetal", "black"],
            "preferred_materials": ["metal", "stainless steel"],
            "reasoning": "Mapped iconic aviator/bold aesthetic to double-bridge metal aviator & geometric silhouettes.",
        },
    ),
    (
        ("coding", "developer", "programmer", "screen", "10 hours", "all day", "work from home", "wfh", "comfort"),
        {
            "shape_weights": {"rectangle": 0.45, "square": 0.30, "round": 0.25},
            "target_bridge_feel": "nose_pad_metal",
            "weight_pref": "light",
            "preferred_materials": ["tr90", "titanium"],
            "reasoning": "Mapped long-hour screen comfort to lightweight TR90/titanium frames with balanced weight distribution.",
        },
    ),
    (
        ("old money", "architect", "executive", "boardroom", "corporate", "lawyer", "ceo", "interview"),
        {
            "shape_weights": {"rectangle": 0.50, "square": 0.30, "clubmaster": 0.20},
            "target_upper_rim": "structured",
            "target_bridge_feel": "keyhole",
            "preferred_colors": ["tortoise", "black", "gold", "brown"],
            "preferred_materials": ["acetate", "titanium"],
            "reasoning": "Mapped executive/architect aesthetic to structured rectangular/square acetate & refined tortoiseshell.",
        },
    ),
    (
        ("korean", "k-drama", "kdrama", "soft aesthetic", "pastel aesthetic", "cute", "dreamy", "summer", "brunch"),
        {
            "shape_weights": {"round": 0.50, "oval": 0.30, "cat_eye": 0.20},
            "target_front_transparency": 0.72,
            "target_pastel": 0.68,
            "target_lower_rim": "soft_curved",
            "reasoning": "Mapped soft contemporary aesthetic to translucent pastel rounded silhouettes.",
        },
    ),
    (
        ("wedding", "shaadi", "festive", "party", "glam", "evening", "date night"),
        {
            "shape_weights": {"cat_eye": 0.40, "geometric": 0.35, "aviator": 0.25},
            "target_upper_rim": "upswept",
            "preferred_colors": ["gold", "rose gold", "black"],
            "preferred_materials": ["metal", "stainless steel"],
            "reasoning": "Mapped festive/evening occasion to sleek metallic geometric and upswept silhouettes.",
        },
    ),
]


def needs_semantic_planning(intent: Intent, query: str) -> bool:
    """Trigger Tier-1 unified multilingual + visual semantic planning whenever:
    (a) `residual_tokens` has >= 1 meaningful non-brand unexplained content token, OR
    (b) zero visual/catalog signals were extracted on a >= 2-word query.
    """
    if not intent.is_eyewear or intent.requested_action or intent.rx_conflict:
        return False
    ql = (query or "").strip().lower()
    if not ql:
        return False

    # (a) Any meaningful unexplained content token (any language/dialect/Romanized code-mixing, vibes, personas)
    meaningful_residuals = [t for t in (intent.residual_tokens or []) if len(t) >= 3]
    if meaningful_residuals:
        return True

    # (b) Zero visual/catalog signals extracted on a >= 2-word query
    words = re.findall(r"[a-z]+", ql)
    if len(words) < 2:
        return False

    has_visual_or_catalog_signal = bool(
        intent.shape_weights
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
    )
    return not has_visual_or_catalog_signal


def _apply_plan_to_intent(intent: Intent, plan: dict[str, Any], source_label: str) -> Intent:
    updated = intent.model_copy(deep=True)

    # Category enforcement (sunglasses / eyeglasses / clip_on)
    cat_raw = plan.get("category")
    if isinstance(cat_raw, str):
        cat_l = cat_raw.strip().lower()
        if cat_l == "clip_on":
            updated.is_clip_on = True
            if not any(c.id == "clip_on" for c in updated.prefer):
                updated.prefer.append(ConstraintChip(id="clip_on", kind="prefer", field="is_clip_on", value=True, label="Clip-On / Switch"))
        elif cat_l in ("sunglasses", "eyeglasses"):
            # Allow explicit planned category if not already specified, OR allow upgrading generic chashma -> sunglasses
            if not updated.category or (cat_l == "sunglasses" and updated.category != "sunglasses"):
                updated.category = cat_l
                updated.must = [c for c in updated.must if c.field != "category"]
                updated.must.append(
                    ConstraintChip(
                        id=f"category:{cat_l}",
                        kind="must",
                        field="category",
                        value=cat_l,
                        label=f"Category: {cat_l.capitalize()}",
                    )
                )

    # Shape enforcement (all 9 shapes — never override explicit user shape!)
    raw_sw = plan.get("shape_weights")
    ps = plan.get("primary_shape")
    ps = ps.strip().lower().replace(" ", "_").replace("-", "_") if isinstance(ps, str) else None
    if ps == "browline":
        ps = "clubmaster"
    if ps not in SHAPE_KEYS:
        ps = None

    if isinstance(raw_sw, dict) and not updated.shape_weights:
        cleaned: dict[str, float] = {}
        for k, v in raw_sw.items():
            kn = str(k).strip().lower().replace(" ", "_").replace("-", "_")
            if kn == "browline":
                kn = "clubmaster"
            if kn in SHAPE_KEYS and isinstance(v, (int, float)) and float(v) > 0.02:
                cleaned[kn] = float(v)
        if ps and cleaned.get(ps, 0.0) < 0.7:
            cleaned[ps] = max(cleaned.get(ps, 0.0), 0.75)
        tot = sum(cleaned.values())
        if tot > 0:
            updated.shape_weights = {k: round(v / tot, 3) for k, v in cleaned.items()}
            top_sh = ps or max(updated.shape_weights, key=updated.shape_weights.get)
            if ps or updated.shape_weights.get(top_sh, 0.0) >= 0.65:
                if not any(c.field == "shape" and c.value == top_sh for c in updated.must):
                    updated.must.append(
                        ConstraintChip(
                            id=f"shape:{top_sh}",
                            kind="must",
                            field="shape",
                            value=top_sh,
                            label=f"Shape: {top_sh.replace('_', ' ')}",
                        )
                    )
            else:
                updated.prefer.append(
                    ConstraintChip(
                        id=f"plan:shape:{top_sh}",
                        kind="prefer",
                        field="shape",
                        value=top_sh,
                        label=f"Planned look: {top_sh.replace('_', ' ')}",
                    )
                )
    elif ps and not updated.shape_weights:
        updated.shape_weights = {ps: 1.0}
        if not any(c.field == "shape" and c.value == ps for c in updated.must):
            updated.must.append(
                ConstraintChip(
                    id=f"shape:{ps}",
                    kind="must",
                    field="shape",
                    value=ps,
                    label=f"Shape: {ps.replace('_', ' ')}",
                )
            )

    # Explicit must_colors (e.g. from Tamil "karuppu", Kannada "kappu", Telugu "nalla" -> "black")
    mcols = plan.get("must_colors")
    if isinstance(mcols, list):
        for c in mcols[:2]:
            if isinstance(c, str) and c.strip():
                cl = c.strip().lower()
                if cl == "transparent":
                    if updated.target_front_transparency is None:
                        updated.target_front_transparency = 0.72
                        updated.must.append(ConstraintChip(id="transparent_front", kind="must", field="front_transparency", value=0.72, label="See-through front"))
                elif cl not in updated.colours:
                    updated.colours.append(cl)
                    updated.must.append(ConstraintChip(id=f"color:{cl}", kind="must", field="color", value=cl, label=f"Color: {cl}"))

    # Finish, Lens colour, Lens effect, Weight preference
    fin = plan.get("finish")
    if isinstance(fin, str) and fin.strip().lower() in FINISH_VALUES and fin.strip().lower() != "unsure" and not updated.target_finish:
        fl = fin.strip().lower()
        updated.target_finish = fl
        updated.prefer.append(ConstraintChip(id=f"finish:{fl}", kind="prefer", field="finish", value=fl, label=f"Finish: {fl}"))

    lc = plan.get("lens_colour")
    if isinstance(lc, str) and lc.strip().lower() in LENS_COLOUR_VALUES and lc.strip().lower() != "unsure" and not updated.target_lens_colour:
        lcl = lc.strip().lower()
        updated.target_lens_colour = lcl
        updated.prefer.append(ConstraintChip(id=f"lens_colour:{lcl}", kind="prefer", field="lens_colour", value=lcl, label=f"Lens colour: {lcl}"))

    le = plan.get("lens_effect")
    if isinstance(le, str) and le.strip().lower() in LENS_EFFECT_VALUES and le.strip().lower() not in ("unsure", "plain") and not updated.target_lens_effect:
        lel = le.strip().lower()
        updated.target_lens_effect = lel
        if lel == "polarized":
            updated.is_polarized = True
        updated.prefer.append(ConstraintChip(id=f"lens_effect:{lel}", kind="prefer", field="lens_effect", value=lel, label=f"Lens: {lel.replace('_', ' ')}"))

    wp = plan.get("weight_pref")
    if isinstance(wp, str) and wp.strip().lower() in ("light", "thin", "bold", "heavy") and not updated.weight_pref:
        wpl = wp.strip().lower()
        updated.weight_pref = wpl
        updated.prefer.append(ConstraintChip(id=f"weight:{wpl}", kind="prefer", field="weight_pref", value=wpl, label=f"Build: {wpl}"))

    ft = plan.get("target_front_transparency")
    if isinstance(ft, (int, float)) and updated.target_front_transparency is None:
        updated.target_front_transparency = round(min(1.0, max(0.0, float(ft))), 2)
        if updated.target_front_transparency >= 0.55:
            updated.prefer.append(
                ConstraintChip(
                    id="plan:clear",
                    kind="prefer",
                    field="front_transparency",
                    value=updated.target_front_transparency,
                    label="Planned look: translucent/light",
                )
            )

    pt = plan.get("target_pastel")
    if isinstance(pt, (int, float)) and updated.target_pastel is None:
        updated.target_pastel = round(min(1.0, max(0.0, float(pt))), 2)

    bf = plan.get("target_bridge_feel")
    if isinstance(bf, str) and bf in ("keyhole", "saddle", "nose_pad_metal", "double_bridge", "sculpted_acetate") and not updated.target_bridge_feel:
        updated.target_bridge_feel = bf
        updated.prefer.append(
            ConstraintChip(
                id=f"plan:bridge:{bf}",
                kind="prefer",
                field="bridge_feel",
                value=bf,
                label=f"Planned bridge: {bf.replace('_', ' ')}",
            )
        )

    ur = plan.get("target_upper_rim")
    if isinstance(ur, str) and ur and not updated.target_upper_rim:
        updated.target_upper_rim = ur

    lr = plan.get("target_lower_rim")
    if isinstance(lr, str) and lr and not updated.target_lower_rim:
        updated.target_lower_rim = lr

    pft = plan.get("preferred_frame_type")
    if isinstance(pft, str) and pft.strip() in ("Full Rim", "Half Rim", "Rimless") and not updated.frame_types:
        updated.prefer.append(
            ConstraintChip(
                id=f"plan:type:{pft.strip().lower()}",
                kind="prefer",
                field="frame_type",
                value=pft.strip(),
                label=f"Planned rim: {pft.strip()}",
            )
        )

    cols = plan.get("preferred_colors")
    if isinstance(cols, list) and not updated.colours:
        for c in cols[:2]:
            if isinstance(c, str) and c.strip():
                updated.prefer.append(
                    ConstraintChip(
                        id=f"plan:color:{c.strip().lower()}",
                        kind="prefer",
                        field="color",
                        value=c.strip().lower(),
                        label=f"Planned tone: {c.strip().lower()}",
                    )
                )

    updated.parser_source = source_label
    return updated


async def maybe_plan_semantic_intent(query: str, intent: Intent) -> tuple[Intent, dict[str, Any]]:
    """Enrich global multilingual / vibe / persona queries via slm_adapter + ProductionCache."""
    if not needs_semantic_planning(intent, query):
        return intent, {"used": False, "model": "tier0-skip", "cost_inr": 0.0, "tokens": 0, "model_called": False}

    norm_key = re.sub(r"\s+", " ", (query or "").strip().lower())
    cached = _PLANNER_CACHE.get(norm_key)
    if isinstance(cached, dict):
        if cached.get("unrecognized"):
            unrec = intent.model_copy(deep=True)
            unrec.unrecognized = True
            unrec.parser_source = "tier0-semantic-cache"
            return unrec, {
                "used": True,
                "cached": True,
                "unrecognized": True,
                "model": "tier0-semantic-cache",
                "cost_inr": 0.0,
                "tokens": 0,
                "model_called": False,
                "reasoning": str(cached.get("reasoning") or "Unrecognized query (cached)"),
            }
        enriched = _apply_plan_to_intent(intent, cached, "tier0-semantic-cache")
        return enriched, {
            "used": True,
            "cached": True,
            "model": "tier0-semantic-cache",
            "cost_inr": 0.0,
            "tokens": 0,
            "model_called": False,
            "reasoning": cached.get("reasoning", "Cached semantic visual plan"),
        }

    # Route ALL small-model calls strictly through slm_adapter.invoke_small_model_json!
    user_payload = (
        f"Shopper query: {query}\n"
        f"Unexplained residual tokens: {intent.residual_tokens}\n"
        f"Already parsed deterministic signals: category={intent.category}, shapes={list(intent.shape_weights.keys())}, "
        f"colors={intent.colours}, rim={intent.frame_types}"
    )
    res = await invoke_small_model_json(
        system_prompt=_PLANNER_SYSTEM,
        user_text=user_payload,
        timeout_s=min(5.0, config.MODEL_TIMEOUT_SECONDS),
    )
    if res.get("ok") and isinstance(res.get("data"), dict):
        plan = res["data"]
        model_label = str(res.get("model") or "slm")
        if plan.get("unrecognized"):
            _PLANNER_CACHE.set(norm_key, {"unrecognized": True, "reasoning": plan.get("reasoning", "Unrecognized query")})
            unrec = intent.model_copy(deep=True)
            unrec.unrecognized = True
            unrec.parser_source = f"{model_label}+semantic-planner"
            return unrec, {
                "used": True,
                "cached": False,
                "unrecognized": True,
                "model": model_label,
                "cost_inr": float(res.get("cost_inr", 0.0)),
                "tokens": int(res.get("tokens", 0)),
                "model_called": True,
                "reasoning": str(plan.get("reasoning") or "Unrecognized query"),
            }
        _PLANNER_CACHE.set(norm_key, plan)
        enriched = _apply_plan_to_intent(intent, plan, f"{model_label}+semantic-planner")
        return enriched, {
            "used": True,
            "cached": False,
            "model": model_label,
            "cost_inr": float(res.get("cost_inr", 0.0)),
            "tokens": int(res.get("tokens", 0)),
            "model_called": True,
            "reasoning": str(plan.get("reasoning") or "Decomposed multilingual/style query into verified eyewear metadata"),
        }

    # Deterministic offline fallback priors ONLY for classic style vibes (guarantees 100% availability offline)
    for keywords, prior in _VIBE_PRIORS:
        if any(k in norm_key for k in keywords):
            _PLANNER_CACHE.set(norm_key, prior)
            enriched = _apply_plan_to_intent(intent, prior, "tier0-vibe-prior")
            return enriched, {
                "used": True,
                "cached": False,
                "model": "tier0-vibe-prior",
                "cost_inr": 0.0,
                "tokens": 0,
                "model_called": False,
                "reasoning": prior["reasoning"],
            }

    return intent, {"used": False, "model": "tier0-pass", "cost_inr": 0.0, "tokens": 0, "model_called": False}
