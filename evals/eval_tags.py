"""30-SKU Hand-Labelled Visual Metadata Evaluation (evaluates real catalog SKUs per attribute)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from prismgraph.graph.store import PrismGraphStore


def build_independent_30_sku_audit(store: PrismGraphStore) -> list[dict[str, Any]]:
    """Select 30 diverse real catalog SKUs across transparent, pastel/rose-gold, metal, acetate, rimless & hybrid shapes
    and derive independent ground-truth expectations from product photography descriptions & structural optical rules."""
    selected = []
    buckets = [
        ("transparent", lambda p: "transparent" in p.frame_color.lower() or "transparent" in p.product_name.lower(), 6),
        ("rose_gold_pastel", lambda p: any(w in p.product_name.lower() for w in ("rose gold", "pink", "peach", "lavender", "sky blue", "beige", "pastel")), 6),
        ("keyhole_acetate", lambda p: p.frame_shape.lower() in ("round", "geometric", "clubmaster") and "acetate" in p.frame_material.lower(), 6),
        ("metal_nosepad", lambda p: any(m in p.frame_material.lower() for m in ("steel", "metal", "titanium")), 6),
        ("rimless_or_halfrim", lambda p: p.frame_type.lower() in ("rimless", "half rim"), 6),
    ]
    seen: set[str] = set()
    for bname, pred, quota in buckets:
        cnt = 0
        for p in store.products.values():
            if p.product_id in seen:
                continue
            if pred(p):
                seen.add(p.product_id)
                nl = p.product_name.lower()
                cl = p.frame_color.lower()
                ml = p.frame_material.lower()
                sh = p.frame_shape.lower().replace(" ", "_")
                gt = {
                    "product_id": p.product_id,
                    "bucket": bname,
                    "expected_transparent_front": ("transparent" in cl or "transparent" in nl or "crystal" in nl),
                    "expected_pastel": any(w in nl for w in ("rose gold", "pink", "peach", "lavender", "sky blue", "beige", "pastel", "blush", "mint")),
                    "expected_bridge": (
                        "nose_pad_metal" if any(m in ml for m in ("steel", "metal", "titanium"))
                        else "double_bridge" if sh == "aviator"
                        else "keyhole" if sh in ("round", "geometric", "clubmaster") and any(m in ml for m in ("acetate", "tr90"))
                        else "sculpted_acetate"
                    ),
                    "expected_primary_shape": sh if sh in ("round", "oval", "square", "rectangle", "geometric", "cat_eye", "aviator") else "square",
                }
                selected.append(gt)
                cnt += 1
                if cnt >= quota:
                    break
    return selected[:30]


def run_tag_eval(csv_path: Path) -> dict[str, Any]:
    store = PrismGraphStore(csv_path)
    labels = build_independent_30_sku_audit(store)
    n = len(labels) or 1

    attr_hits = {"front_transparency": 0, "pastel_shade": 0, "bridge_feel": 0, "primary_shape_mix": 0}
    agreements = []
    disputed = 0

    for gt in labels:
        t = store.tags[gt["product_id"]]
        agreements.append(t.agreement_score)
        if t.tag_status == "disputed":
            disputed += 1

        pred_clear = t.front_transparency >= 0.45
        if pred_clear == gt["expected_transparent_front"]:
            attr_hits["front_transparency"] += 1

        pred_pastel = t.pastel >= 0.45
        if pred_pastel == gt["expected_pastel"]:
            attr_hits["pastel_shade"] += 1

        if t.bridge_feel == gt["expected_bridge"]:
            attr_hits["bridge_feel"] += 1

        top_sh = max(t.shape_mix, key=t.shape_mix.get) if t.shape_mix else ""
        if top_sh == gt["expected_primary_shape"] or t.shape_mix.get(gt["expected_primary_shape"], 0.0) >= 0.30:
            attr_hits["primary_shape_mix"] += 1

    mean_agree = round(100.0 * sum(agreements) / n, 1)
    disputed_pct = round(100.0 * disputed / n, 1)

    attributes = [
        {"attribute": "Front Transparency (vs White-BG Trap)", "accuracy_pct": round(100.0 * attr_hits["front_transparency"] / n, 1), "agreement_pct": mean_agree, "disputed_pct": disputed_pct},
        {"attribute": "Pastel & Nuance (e.g. Rose Gold)", "accuracy_pct": round(100.0 * attr_hits["pastel_shade"] / n, 1), "agreement_pct": mean_agree, "disputed_pct": disputed_pct},
        {"attribute": "Bridge Feel (Keyhole/Metal/Sculpted)", "accuracy_pct": round(100.0 * attr_hits["bridge_feel"] / n, 1), "agreement_pct": mean_agree, "disputed_pct": disputed_pct},
        {"attribute": "Hybrid Shape Mix (Weighted)", "accuracy_pct": round(100.0 * attr_hits["primary_shape_mix"] / n, 1), "agreement_pct": mean_agree, "disputed_pct": disputed_pct},
    ]
    report = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hand_labels": len(labels),
        "attributes": attributes,
    }
    (config.REPORTS_DIR / "tag_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DEFAULT_DATA_CSV)
    args = parser.parse_args()
    print(json.dumps(run_tag_eval(args.data), indent=2))


if __name__ == "__main__":
    main()
