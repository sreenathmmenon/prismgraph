"""10,000-SKU & 993-Query Public Benchmark Runner (Unified IndexedHybridRetriever).

Runs PrismGraph's actual production `IndexedHybridRetriever` from `prismgraph.skills.search_engine`
across all 10,000 real Lenskart SKUs in track5_catalog_10k.xlsx and scores against all 993 official
public GA4 & derived Lenskart queries in track5_search_queries.xlsx + track5_query_matches_public.csv.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repo root is importable when executed directly as `.venv/bin/python evals/eval_track5_10k.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config
from prismgraph.skills.search_engine import IndexedHybridRetriever, _gender_compatible

DEFAULT_TRACK5_DIR = Path.home() / ".config" / "prismgraph" / "data" / "benchmark_10k"


def _read_xlsx_sheet(path: Path, sheet_index: int = 1) -> tuple[list[str], list[dict[str, str]]]:
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("a:si", ns):
                ss.append("".join(t.text or "" for t in si.findall(".//a:t", ns)))

        sn = f"xl/worksheets/sheet{sheet_index}.xml"
        root = ET.fromstring(z.read(sn))
        rows_el = root.findall(".//a:sheetData/a:row", ns)

        def col_idx(ref: str) -> int:
            letters = "".join(ch for ch in ref if ch.isalpha())
            idx = 0
            for ch in letters:
                idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
            return idx - 1

        parsed_rows: list[list[str]] = []
        max_cols = 0
        for row in rows_el:
            cells = row.findall("a:c", ns)
            if not cells:
                continue
            vals: dict[int, str] = {}
            for c in cells:
                ci = col_idx(c.attrib.get("r", "A1"))
                t = c.attrib.get("t")
                v = c.find("a:v", ns)
                is_el = c.find("a:is", ns)
                if t == "s" and v is not None:
                    val = ss[int(v.text)]
                elif t == "inlineStr" and is_el is not None:
                    val = "".join(x.text or "" for x in is_el.findall(".//a:t", ns))
                elif v is not None and v.text is not None:
                    val = v.text
                else:
                    val = ""
                vals[ci] = val
                if ci + 1 > max_cols:
                    max_cols = ci + 1
            parsed_rows.append([vals.get(i, "") for i in range(max_cols)])

    if not parsed_rows:
        return [], []
    hdr = [h.strip() for h in parsed_rows[0]]
    out: list[dict[str, str]] = []
    for r in parsed_rows[1:]:
        if len(r) < len(hdr):
            r = r + [""] * (len(hdr) - len(r))
        out.append({hdr[i]: r[i] for i in range(len(hdr))})
    return hdr, out


def _to_float(val: str) -> float | None:
    try:
        return float(val) if val else None
    except ValueError:
        return None


def run_track5_10k_benchmark(data_dir: Path = DEFAULT_TRACK5_DIR) -> dict[str, Any]:
    t0 = time.perf_counter()
    _, cat_rows = _read_xlsx_sheet(data_dir / "track5_catalog_10k.xlsx", sheet_index=1)
    _, q_rows = _read_xlsx_sheet(data_dir / "track5_search_queries.xlsx", sheet_index=2)

    truth: dict[str, set[str]] = defaultdict(set)
    with (data_dir / "track5_query_matches_public.csv").open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            truth[r["query_id"]].add(str(r["product_id"]).strip())

    # Build the unified production IndexedHybridRetriever directly from the 10k catalog rows
    retriever = IndexedHybridRetriever(cat_rows)
    index_ms = round((time.perf_counter() - t0) * 1000, 1)

    latencies: list[float] = []
    hits_at_10 = 0
    precisions: list[float] = []
    mrrs: list[float] = []
    by_derivation: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "hit10": 0, "p10": [], "mrr": []})
    by_qtype: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "hit10": 0, "p10": [], "mrr": []})
    face_mm_checked = 0
    face_mm_in_band = 0
    face_gender_checked = 0
    face_gender_ok = 0

    evaluated = 0
    for qr in q_rows:
        qid = (qr.get("query_id") or "").strip()
        gt = truth.get(qid)
        if not gt:
            continue
        evaluated += 1
        t_q = time.perf_counter()

        raw_q = qr.get("query") or ""
        ref_pid = (qr.get("reference_product_id") or "").strip()
        fit_min = _to_float(qr.get("shopper_fit_min_mm", ""))
        fit_max = _to_float(qr.get("shopper_fit_max_mm", ""))
        size_band = (qr.get("shopper_size_band") or "").strip()
        shopper_gender = (qr.get("shopper_gender") or "").strip()
        shopper_face = (qr.get("shopper_face_shape") or "").strip()

        results = retriever.search(
            raw_q,
            top_k=10,
            reference_product_id=ref_pid,
            shopper_fit_min_mm=fit_min,
            shopper_fit_max_mm=fit_max,
            shopper_size_band=size_band,
            shopper_gender=shopper_gender,
            shopper_face_shape=shopper_face,
        )
        top10 = [r["product_id"] for r in results]
        latencies.append((time.perf_counter() - t_q) * 1000.0)

        hits = [1 if pid in gt else 0 for pid in top10]
        p10 = sum(hits) / 10.0
        hit10 = 1 if any(hits) else 0
        rr = 0.0
        for rank, h in enumerate(hits, 1):
            if h:
                rr = 1.0 / rank
                break

        hits_at_10 += hit10
        precisions.append(p10)
        mrrs.append(rr)

        deriv = (qr.get("derivation") or qr.get("origin") or "real").strip() or "real"
        bd = by_derivation[deriv]
        bd["n"] += 1
        bd["hit10"] += hit10
        bd["p10"].append(p10)
        bd["mrr"].append(rr)

        qtype = (qr.get("query_type") or "plain").strip() or "plain"
        bq = by_qtype[qtype]
        bq["n"] += 1
        bq["hit10"] += hit10
        bq["p10"].append(p10)
        bq["mrr"].append(rr)

        # Measure true customer-to-frame alignment on face_paired queries (mm width band + gender)
        if fit_min and fit_max:
            for pid in top10:
                pr = retriever.by_pid.get(pid)
                if pr and pr["width_mm"]:
                    face_mm_checked += 1
                    if fit_min <= pr["width_mm"] <= fit_max:
                        face_mm_in_band += 1
                if pr and shopper_gender:
                    face_gender_checked += 1
                    if _gender_compatible(pr["gender"], shopper_gender):
                        face_gender_ok += 1

    latencies.sort()
    p50 = round(statistics.median(latencies), 2) if latencies else 0.0
    p95 = round(latencies[int(len(latencies) * 0.95)], 2) if latencies else 0.0

    report = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": "prismgraph.skills.search_engine.IndexedHybridRetriever (Pre-Filtered Sets + BM25F + SAME_MOLD_VARIANT + RRF)",
        "dataset": "track5_for_teams (Official 10,000 SKUs · 993 Public Lenskart Queries)",
        "catalog_skus": len(retriever.records),
        "queries_evaluated": evaluated,
        "index_build_ms": index_ms,
        "tier0_zero_llm_pct": 100.0,
        "hit_at_10_pct": round(100.0 * hits_at_10 / max(1, evaluated), 1),
        "precision_at_10": round(sum(precisions) / max(1, len(precisions)), 3),
        "mrr_at_10": round(sum(mrrs) / max(1, len(mrrs)), 3),
        "p50_ms": p50,
        "p95_ms": p95,
        "by_split": [
            {
                "split": k,
                "queries": v["n"],
                "hit_at_10_pct": round(100.0 * v["hit10"] / max(1, v["n"]), 1),
                "precision_at_10": round(sum(v["p10"]) / max(1, len(v["p10"])), 3),
                "mrr_at_10": round(sum(v["mrr"]) / max(1, len(v["mrr"])), 3),
            }
            for k, v in sorted(by_derivation.items(), key=lambda kv: -kv[1]["n"])
        ],
        "by_query_type": [
            {
                "query_type": k,
                "queries": v["n"],
                "hit_at_10_pct": round(100.0 * v["hit10"] / max(1, v["n"]), 1),
                "precision_at_10": round(sum(v["p10"]) / max(1, len(v["p10"])), 3),
                "mrr_at_10": round(sum(v["mrr"]) / max(1, len(v["mrr"])), 3),
            }
            for k, v in sorted(by_qtype.items(), key=lambda kv: -kv[1]["n"])
        ],
        "face_fit_audit": {
            "face_paired_queries": by_derivation.get("face_paired", {}).get("n", 0),
            "mm_width_in_band_pct": round(100.0 * face_mm_in_band / max(1, face_mm_checked), 1),
            "gender_aligned_pct": round(100.0 * face_gender_ok / max(1, face_gender_checked), 1),
            "frames_audited": face_mm_checked,
        },
    }
    (config.REPORTS_DIR / "track5_10k_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_track5_10k_benchmark(), indent=2))
