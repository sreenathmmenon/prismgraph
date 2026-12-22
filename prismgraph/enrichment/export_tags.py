"""Level-1 Lenskart Integration: Export verified visual tags to JSONL & CSV for Elasticsearch/OpenSearch."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import config
from prismgraph.graph.store import PrismGraphStore


def export_tags_files(store: PrismGraphStore, out_dir: Path = config.REPORTS_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "catalog_visual_tags.jsonl"
    csv_path = out_dir / "catalog_visual_tags.csv"

    rows = []
    with jsonl_path.open("w", encoding="utf-8") as jf:
        for pid, prod in store.products.items():
            t = store.tags[pid]
            rec = {
                "product_id": pid,
                "lenskart_price": prod.lenskart_price,
                "frame_size": prod.frame_size,
                "needs_store_check": prod.needs_store_check,
                "front_transparency": t.front_transparency,
                "temple_transparency": t.temple_transparency,
                "transparency_band": t.transparency_band,
                "pastel": t.pastel,
                "pastel_shade": t.pastel_shade,
                "colour_nuance": t.colour_nuance,
                "undertone": t.undertone,
                "dominant_hex": t.dominant_hex,
                "bridge_feel": t.bridge_feel,
                "shape_mix": t.shape_mix,
                "upper_rim": t.upper_rim,
                "lower_rim": t.lower_rim,
                "rim_thickness": t.rim_thickness,
                "contour_confidence": t.contour_confidence,
                "agreement_score": t.agreement_score,
                "tag_status": t.tag_status,
                "schema_version": t.schema_version,
                "model_version": t.model_version,
            }
            jf.write(json.dumps(rec) + "\n")
            flat = {k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in rec.items()}
            rows.append(flat)

    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as cf:
            w = csv.DictWriter(cf, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    return {"count": len(rows), "jsonl": str(jsonl_path), "csv": str(csv_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DEFAULT_DATA_CSV)
    args = parser.parse_args()
    store = PrismGraphStore(args.data)
    res = export_tags_files(store)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
