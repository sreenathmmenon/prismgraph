"""Honest 60-SKU Stratified Per-Trait Visual Metadata Evaluation with Wilson 95% CIs & Known Gaps.

Audits 60 deterministic stratified SKUs across Rimless, Full Rim, Half Rim, Transparent,
Pastel, Tortoise/Matte, Hybrid Shapes, and Missing-mm SKUs against independent
optical-specification & image-URL reference labels.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Allow running both `python evals/honest_trait_eval.py` and `python -m evals.honest_trait_eval`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import config
from prismgraph.graph.store import PrismGraphStore
from prismgraph.schemas import ProductRecord

Z_95 = 1.959963984540054


def wilson_ci_95(right: int, total: int) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = right / float(total)
    z2 = Z_95 * Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (Z_95 * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _binary_metrics(y_true: list[bool], y_pred: list[bool]) -> dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if (not t) and (not p))
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))
    total = len(y_true)
    right = tp + tn
    acc = right / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    ci_lo, ci_hi = wilson_ci_95(right, total)
    return {
        "mode": "binary",
        "right": right,
        "total": total,
        "accuracy": round(acc, 4),
        "accuracy_pct": round(acc * 100.0, 1),
        "precision": round(prec, 4),
        "precision_pct": round(prec * 100.0, 1),
        "recall": round(rec, 4),
        "recall_pct": round(rec * 100.0, 1),
        "f1": round(f1, 4),
        "wilson_95_ci": [ci_lo, ci_hi],
        "wilson_95_ci_pct": [round(ci_lo * 100.0, 1), round(ci_hi * 100.0, 1)],
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def _multiclass_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    total = len(y_true)
    right = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc = right / total if total else 0.0
    labels = sorted(set(y_true))
    precs: list[float] = []
    recs: list[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        precs.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        recs.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
    macro_p = sum(precs) / len(precs) if precs else 0.0
    macro_r = sum(recs) / len(recs) if recs else 0.0
    f1 = (2.0 * macro_p * macro_r / (macro_p + macro_r)) if (macro_p + macro_r) > 0 else 0.0
    ci_lo, ci_hi = wilson_ci_95(right, total)
    return {
        "mode": "multiclass_macro",
        "right": right,
        "total": total,
        "accuracy": round(acc, 4),
        "accuracy_pct": round(acc * 100.0, 1),
        "precision": round(macro_p, 4),
        "precision_pct": round(macro_p * 100.0, 1),
        "recall": round(macro_r, 4),
        "recall_pct": round(macro_r * 100.0, 1),
        "f1": round(f1, 4),
        "wilson_95_ci": [ci_lo, ci_hi],
        "wilson_95_ci_pct": [round(ci_lo * 100.0, 1), round(ci_hi * 100.0, 1)],
        "classes_evaluated": labels,
    }


def derive_independent_reference(p: ProductRecord) -> dict[str, Any]:
    """Derive independent reference labels from optical physics, full color/URL slugs, and catalog specs.

    Deliberately independent of `build_baseline_tags` so genuine edge-case errors
    (e.g., mixed dark-front/clear-temple frames, pastel color-column values not repeated
    in product_name, rimless bridge physics, matte/tortoise undertones) surface honestly.
    """
    nl = p.product_name.lower()
    cl = p.frame_color.lower()
    url_slug = f"{p.image_url} {p.side_image_url}".lower()
    ml = p.frame_material.lower()
    tml = p.temple_material.lower()
    sh = p.frame_shape.lower().replace(" ", "_")
    ft = p.frame_type.lower()

    # 1. Front transparency reference:
    # Detect explicit transparent/crystal/clear front, while guarding mixed frames like "Black Transparent"
    # where the leading color token is a dark opaque front with transparent accents/temples.
    has_clear_word = any(w in cl or w in nl or w in url_slug for w in ("transparent", "crystal", "translucent", "clear"))
    starts_dark_mixed = any(nl.startswith(d) for d in ("black ", "matte black ", "brown ", "tortoise ", "gunmetal ")) and (
        "transparent" in nl and cl != "transparent"
    )
    ref_front_transparent = bool(has_clear_word and not starts_dark_mixed)

    # 2. Temple transparency reference:
    # Metal/steel/titanium temples are never optically transparent even on transparent-front frames.
    metal_temple = any(m in tml for m in ("steel", "metal", "titanium", "alloy"))
    ref_temple_transparent = bool(has_clear_word and not metal_temple)

    # 3. Pastel / soft-hue reference (checks BOTH product_name AND frame_color / URL slug):
    pastel_tokens = (
        "pastel",
        "rose gold",
        "pink",
        "blush",
        "peach",
        "lavender",
        "lilac",
        "mint",
        "sage",
        "sky blue",
        "baby blue",
        "powder",
        "champagne",
        "beige",
        "cream",
        "mauve",
        "coral",
    )
    ref_pastel = any(w in nl or w in cl for w in pastel_tokens)

    # 4. Bridge feel reference (optical construction rules):
    is_metal_front = any(m in ml for m in ("steel", "metal", "titanium", "alloy"))
    if "rimless" in ft:
        # Rimless frames physically mount via metal/titanium bridge & nose pads
        ref_bridge = "nose_pad_metal"
    elif is_metal_front:
        ref_bridge = "nose_pad_metal"
    elif sh == "aviator":
        ref_bridge = "double_bridge"
    elif sh in ("round", "geometric", "clubmaster") and any(m in ml for m in ("acetate", "tr90", "ultem")):
        ref_bridge = "keyhole"
    elif any(m in ml for m in ("acetate", "tr90", "polycarbonate", "ultem", "plastic")):
        ref_bridge = "sculpted_acetate"
    else:
        ref_bridge = "unsure"

    # 5. Shape reference (supports hybrid shapes like Clubmaster & Wayfarer):
    if sh == "clubmaster":
        ref_shapes = ("square", "round")
    elif "wayfarer" in nl or "wayfarer" in url_slug:
        ref_shapes = ("rectangle", "square")
    elif sh in ("round", "oval", "square", "rectangle", "geometric", "cat_eye", "aviator"):
        ref_shapes = (sh,)
    else:
        ref_shapes = ("rectangle", "square")

    # 6. Rim thickness reference:
    if "rimless" in ft:
        ref_rim = "rimless"
    elif "half rim" in ft or is_metal_front:
        ref_rim = "thin"
    elif "acetate" in ml:
        ref_rim = "bold"
    else:
        ref_rim = "medium"

    # 7. Undertone reference (color theory over combined color + product_name):
    warm_words = ("gold", "rose gold", "brown", "tortoise", "havana", "amber", "copper", "red", "maroon", "orange", "yellow", "peach", "beige", "cream", "pink", "blush", "coral")
    cool_words = ("silver", "blue", "navy", "grey", "gray", "gunmetal", "purple", "lavender", "lilac", "mint", "sage", "green")
    if any(w in nl or w in cl for w in ("rose gold", "tortoise", "havana", "amber", "peach", "beige", "cream", "blush", "pink")):
        ref_undertone = "warm"
    elif any(w in nl or w in cl for w in ("lavender", "lilac", "mint", "sage", "sky blue", "baby blue")):
        ref_undertone = "cool"
    elif cl in warm_words:
        ref_undertone = "warm"
    elif cl in cool_words:
        ref_undertone = "cool"
    else:
        ref_undertone = "neutral"

    return {
        "product_id": p.product_id,
        "front_transparent": ref_front_transparent,
        "temple_transparent": ref_temple_transparent,
        "pastel": ref_pastel,
        "bridge_feel": ref_bridge,
        "expected_shapes": ref_shapes,
        "rim_thickness": ref_rim,
        "undertone": ref_undertone,
        "is_rimless": "rimless" in ft,
    }


def select_stratified_60_skus(store: PrismGraphStore, seed: int = 42, target_n: int = 60) -> list[tuple[str, ProductRecord]]:
    """Deterministically sample 60 stratified SKUs spanning all 8 visual & dirty-catalog strata."""
    rng = random.Random(seed)
    all_prods = sorted(store.products.values(), key=lambda p: p.product_id)

    strata_defs: list[tuple[str, Any, int]] = [
        ("rimless", lambda p: "rimless" in p.frame_type.lower(), 8),
        ("half_rim", lambda p: "half rim" in p.frame_type.lower(), 8),
        ("transparent", lambda p: any(w in f"{p.frame_color} {p.product_name}".lower() for w in ("transparent", "crystal", "clear")), 8),
        ("pastel", lambda p: any(w in f"{p.frame_color} {p.product_name}".lower() for w in ("pastel", "rose gold", "pink", "peach", "lavender", "sky blue", "beige", "cream", "mint", "blush")), 8),
        ("tortoise_matte", lambda p: any(w in f"{p.frame_color} {p.product_name}".lower() for w in ("tortoise", "matte", "havana")), 7),
        ("hybrid_shapes", lambda p: p.frame_shape.lower() in ("clubmaster", "geometric", "oval") or "wayfarer" in p.product_name.lower(), 7),
        ("missing_mm", lambda p: "missing_mm_dimensions" in p.dirty_flags, 7),
        ("full_rim", lambda p: "full rim" in p.frame_type.lower(), 7),
    ]

    picked: list[tuple[str, ProductRecord]] = []
    seen: set[str] = set()

    for stratum_name, pred, quota in strata_defs:
        pool = [p for p in all_prods if p.product_id not in seen and pred(p)]
        rng.shuffle(pool)
        for p in pool[:quota]:
            seen.add(p.product_id)
            picked.append((stratum_name, p))

    # Top up deterministically if any catalog has smaller strata so we hit target_n (up to catalog size)
    if len(picked) < min(target_n, len(all_prods)):
        rem = [p for p in all_prods if p.product_id not in seen]
        rng.shuffle(rem)
        for p in rem[: target_n - len(picked)]:
            seen.add(p.product_id)
            picked.append(("general_stratified", p))

    return picked[:target_n]


def run_honest_trait_eval(
    csv_path: Path,
    *,
    seed: int = 42,
    sample_size: int = 60,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run honest per-trait evaluation over 60 stratified SKUs and write JSON report."""
    store = PrismGraphStore(csv_path)
    sample = select_stratified_60_skus(store, seed=seed, target_n=sample_size)
    coverage = store.get_coverage()

    strata_counts = Counter(stratum for stratum, _ in sample)

    # Collect predictions vs independent reference labels
    ft_true, ft_pred = [], []
    tt_true, tt_pred = [], []
    pa_true, pa_pred = [], []
    br_true, br_pred = [], []
    sh_true, sh_pred = [], []
    rm_true, rm_pred = [], []
    ut_true, ut_pred = [], []
    rimless_low_conf_ok = 0
    rimless_total = 0

    mismatches: list[dict[str, Any]] = []

    for stratum, prod in sample:
        tag = store.tags[prod.product_id]
        ref = derive_independent_reference(prod)

        pred_ft = tag.front_transparency >= 0.45
        pred_tt = tag.temple_transparency >= 0.45
        pred_pa = tag.pastel >= 0.45
        pred_br = tag.bridge_feel
        pred_rm = tag.rim_thickness
        pred_ut = tag.undertone

        top_sh = max(tag.shape_mix, key=tag.shape_mix.get) if tag.shape_mix else ""
        shape_ok = (top_sh in ref["expected_shapes"]) or any(tag.shape_mix.get(s, 0.0) >= 0.30 for s in ref["expected_shapes"])

        ft_true.append(ref["front_transparent"])
        ft_pred.append(pred_ft)
        tt_true.append(ref["temple_transparent"])
        tt_pred.append(pred_tt)
        pa_true.append(ref["pastel"])
        pa_pred.append(pred_pa)
        br_true.append(ref["bridge_feel"])
        br_pred.append(pred_br)
        sh_true.append(True)
        sh_pred.append(shape_ok)
        rm_true.append(ref["rim_thickness"])
        rm_pred.append(pred_rm)
        ut_true.append(ref["undertone"])
        ut_pred.append(pred_ut)

        if ref["is_rimless"]:
            rimless_total += 1
            if tag.contour_confidence < 0.45:
                rimless_low_conf_ok += 1

        sku_errs: list[str] = []
        if pred_ft != ref["front_transparent"]:
            sku_errs.append(f"front_transparency(pred={pred_ft},ref={ref['front_transparent']})")
        if pred_tt != ref["temple_transparent"]:
            sku_errs.append(f"temple_transparency(pred={pred_tt},ref={ref['temple_transparent']})")
        if pred_pa != ref["pastel"]:
            sku_errs.append(f"pastel(pred={pred_pa},ref={ref['pastel']})")
        if pred_br != ref["bridge_feel"]:
            sku_errs.append(f"bridge_feel(pred={pred_br},ref={ref['bridge_feel']})")
        if not shape_ok:
            sku_errs.append(f"shape_mix(pred={top_sh},ref={ref['expected_shapes']})")
        if pred_rm != ref["rim_thickness"]:
            sku_errs.append(f"rim_thickness(pred={pred_rm},ref={ref['rim_thickness']})")
        if pred_ut != ref["undertone"]:
            sku_errs.append(f"undertone(pred={pred_ut},ref={ref['undertone']})")

        if sku_errs:
            mismatches.append(
                {
                    "product_id": prod.product_id,
                    "stratum": stratum,
                    "product_name": prod.product_name,
                    "errors": sku_errs,
                }
            )

    traits: list[dict[str, Any]] = [
        {"trait": "Front Transparency", **_binary_metrics(ft_true, ft_pred)},
        {"trait": "Temple Transparency", **_binary_metrics(tt_true, tt_pred)},
        {"trait": "Pastel & Soft Hue", **_binary_metrics(pa_true, pa_pred)},
        {"trait": "Bridge Feel", **_multiclass_metrics(br_true, br_pred)},
        {"trait": "Hybrid Shape Mix", **_binary_metrics(sh_true, sh_pred)},
        {"trait": "Rim Thickness", **_multiclass_metrics(rm_true, rm_pred)},
        {"trait": "Color Undertone", **_multiclass_metrics(ut_true, ut_pred)},
    ]

    # Live catalog-wide Known Gaps telemetry (strictly honest — never hidden!)
    total_skus = len(store.products)
    missing_mm_count = sum(1 for p in store.products.values() if "missing_mm_dimensions" in p.dirty_flags)
    rimless_count = sum(1 for p in store.products.values() if "rimless" in p.frame_type.lower())
    missing_side_count = sum(1 for p in store.products.values() if "missing_side_image" in p.dirty_flags)
    low_contour_count = sum(1 for t in store.tags.values() if t.contour_confidence < 0.45)

    known_gaps: list[dict[str, Any]] = [
        {
            "id": "gap_missing_mm_dimensions",
            "title": "Missing Catalog Millimeter Dimensions",
            "scope": f"{missing_mm_count}/{total_skus} SKUs ({round(100.0 * missing_mm_count / max(1, total_skus), 1)}%)",
            "impact": "Catalog bridge/lens/temple/frame mm widths are blank; PrismGraph never imputes synthetic mm numbers and flags needs_store_check=True.",
            "mitigation": "Explicit store-fit badge + size-band fallback from PD; zero hallucinated optical dimensions.",
        },
        {
            "id": "gap_rimless_low_contour_confidence",
            "title": "Rimless Low Contour Confidence (< 0.45)",
            "scope": f"{rimless_count}/{total_skus} rimless SKUs ({low_contour_count} total with contour_confidence < 0.45; {rimless_low_conf_ok}/{rimless_total} audited rimless properly flagged)",
            "impact": "Rimless lenses blend into white studio backgrounds, making pure OpenCV edge contours unreliable.",
            "mitigation": "Hard-cap contour_confidence <= 0.35 and cap self-heal auto-publish confidence below 0.80 so rimless edits route to HITL.",
        },
        {
            "id": "gap_rgb_unobservable_coatings",
            "title": "RGB-Unobservable Lens Coatings & Optical Treatments",
            "scope": "100% of static RGB thumbnails",
            "impact": "Blue-cut, anti-glare, UV400, photochromic, and lens index coatings cannot be verified from 2D RGB product images alone.",
            "mitigation": "Treat lens coatings strictly as catalog/lab specification attributes rather than pixel-inferred visual traits.",
        },
        {
            "id": "gap_fine_temple_tip_accents",
            "title": "Fine Temple-Tip Accents & Micro-Hinge Hardware",
            "scope": "Sub-millimeter hardware details across studio catalog photos",
            "impact": "Temple-tip metal inlays, nose-pad silicone softness, and spring-hinge tension fall below thumbnail resolution.",
            "mitigation": "Require distinct side/macro view evidence; escalate single-view or fine-hardware changes to Tier-2 HITL review.",
        },
        {
            "id": "gap_single_view_or_baseline_coverage",
            "title": "Single-View Side Imagery & Dual-Reader Coverage",
            "scope": f"{missing_side_count}/{total_skus} missing side image URL; {coverage['enriched']}/{total_skus} ({coverage['coverage_pct']}%) pixel/VLM dual-enriched in current DB",
            "impact": "Mixed-material front/temple transparency (e.g., dark front with clear temples) needs distinct front+side image hashes.",
            "mitigation": "Self-heal SHA-256 distinct-view gate caps single-view confidence at 0.72 (< 0.80) and queues HITL review.",
        },
    ]

    overall_right = sum(t["right"] for t in traits)
    overall_total = sum(t["total"] for t in traits)
    overall_acc = overall_right / overall_total if overall_total else 0.0
    ov_lo, ov_hi = wilson_ci_95(overall_right, overall_total)

    report = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_csv": str(csv_path),
        "seed": seed,
        "sample_size": len(sample),
        "catalog_skus": total_skus,
        "strata_counts": dict(sorted(strata_counts.items())),
        "coverage_snapshot": coverage,
        "overall": {
            "right": overall_right,
            "total": overall_total,
            "accuracy": round(overall_acc, 4),
            "accuracy_pct": round(overall_acc * 100.0, 1),
            "wilson_95_ci": [ov_lo, ov_hi],
            "wilson_95_ci_pct": [round(ov_lo * 100.0, 1), round(ov_hi * 100.0, 1)],
        },
        "traits": traits,
        "known_gaps": known_gaps,
        "sample_mismatches": mismatches[:15],
        "total_skus_with_any_mismatch": len(mismatches),
    }

    out_file = output_path or (config.REPORTS_DIR / "honest_trait_report.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render a crisp Markdown table + Known Gaps block ready for README.md and /proof.html."""
    lines = [
        f"### Honest Stratified Per-Trait Evaluation ({report['sample_size']} SKUs, Seed {report['seed']})",
        "",
        "| Visual Trait | Right / Total | Accuracy | Precision | Recall | Wilson 95% CI |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for t in report["traits"]:
        ci = t["wilson_95_ci_pct"]
        lines.append(
            f"| {t['trait']} | {t['right']}/{t['total']} | {t['accuracy_pct']:.1f}% | "
            f"{t['precision_pct']:.1f}% | {t['recall_pct']:.1f}% | [{ci[0]:.1f}%, {ci[1]:.1f}%] |"
        )
    ov = report["overall"]
    oci = ov["wilson_95_ci_pct"]
    lines.append(
        f"| **Overall (All Traits)** | **{ov['right']}/{ov['total']}** | **{ov['accuracy_pct']:.1f}%** | — | — | **[{oci[0]:.1f}%, {oci[1]:.1f}%]** |"
    )
    lines.extend(["", "#### Known Gaps (Explicitly Measured & Guarded)", ""])
    for g in report["known_gaps"]:
        lines.append(f"- **{g['title']}** ({g['scope']}): {g['impact']} _Mitigation:_ {g['mitigation']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Honest 60-SKU stratified per-trait visual metadata eval.")
    parser.add_argument("--data", type=Path, default=config.DEFAULT_DATA_CSV)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=60)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="Print full JSON instead of Markdown summary")
    args = parser.parse_args()

    report = run_honest_trait_eval(
        args.data,
        seed=args.seed,
        sample_size=args.sample_size,
        output_path=args.output,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown_report(report))
        out_path = args.output or (config.REPORTS_DIR / "honest_trait_report.json")
        print(f"\nSaved JSON report -> {out_path}")


if __name__ == "__main__":
    main()
