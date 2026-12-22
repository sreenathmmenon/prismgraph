"""SQLite WAL persistent ledger + In-Memory NetworkX Context Graph."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx

from config import AWS_REGION, DB_PATH
from prismgraph.data.loader import build_baseline_tags, load_dataset
from prismgraph.schemas import ProductRecord, ShopperRecord, VisualTags


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# Optometric facial-geometry SUITS priors across all 9 optical shapes (paired with empirical purchase signal)
FACE_SHAPE_SUITS: dict[str, dict[str, float]] = {
    "Square": {
        "round": 0.96, "oval": 0.92, "cat_eye": 0.86, "aviator": 0.80,
        "clubmaster": 0.74, "geometric": 0.62, "wayfarer": 0.54, "rectangle": 0.48, "square": 0.35,
    },
    "Round": {
        "rectangle": 0.96, "square": 0.92, "wayfarer": 0.92, "geometric": 0.90,
        "clubmaster": 0.88, "cat_eye": 0.86, "aviator": 0.78, "oval": 0.52, "round": 0.34,
    },
    "Heart": {
        "round": 0.92, "oval": 0.92, "aviator": 0.88, "cat_eye": 0.84,
        "rectangle": 0.78, "geometric": 0.74, "wayfarer": 0.72, "clubmaster": 0.70, "square": 0.68,
    },
    "Oblong": {
        "square": 0.92, "wayfarer": 0.92, "round": 0.90, "aviator": 0.88,
        "clubmaster": 0.86, "geometric": 0.84, "cat_eye": 0.80, "oval": 0.70, "rectangle": 0.55,
    },
    "Oval": {
        "rectangle": 0.90, "square": 0.88, "wayfarer": 0.88, "round": 0.88,
        "geometric": 0.88, "clubmaster": 0.87, "cat_eye": 0.86, "aviator": 0.85, "oval": 0.82,
    },
    "Diamond": {
        "oval": 0.94, "cat_eye": 0.92, "round": 0.88, "clubmaster": 0.84,
        "aviator": 0.82, "rectangle": 0.76, "wayfarer": 0.74, "square": 0.68, "geometric": 0.64,
    },
}


class PrismGraphStore:
    """Thread-safe SQLite WAL store + in-memory Context Graph."""

    def __init__(self, csv_path: Path, db_path: Path = DB_PATH) -> None:
        self.csv_path = csv_path
        self.db_path = db_path
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_tables()

        loaded = load_dataset(csv_path)
        self.total_rows: int = loaded["total_rows"]
        self.products: dict[str, ProductRecord] = loaded["products"]
        self.shoppers: dict[str, ShopperRecord] = loaded["shoppers"]
        self.empirical_suits: dict[str, dict[str, float]] = loaded["empirical_suits"]
        self.tags: dict[str, VisualTags] = {}
        self.graph: nx.DiGraph = nx.DiGraph()

        self._hydrate_tags_and_graph()
        self.demo_shoppers: list[dict[str, Any]] = self._pick_demo_shoppers()

    def _init_tables(self) -> None:
        with self._lock:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS visual_tags (
                    product_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    tag_status TEXT NOT NULL,
                    pixel_measured INTEGER NOT NULL DEFAULT 0,
                    vlm_measured INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memory_edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    customer_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    attr_key TEXT NOT NULL,
                    attr_val TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS carts (
                    session_id TEXT PRIMARY KEY,
                    items_json TEXT NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS idempotency_keys (
                    idem_key TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS staff_queue (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                );
                CREATE TABLE IF NOT EXISTS captured_failures (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    query TEXT NOT NULL,
                    broken_condition TEXT NOT NULL,
                    expected_json TEXT NOT NULL,
                    promoted INTEGER NOT NULL DEFAULT 0,
                    replay_status TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS traces (
                    run_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tag_overrides (
                    override_id TEXT PRIMARY KEY,
                    product_id TEXT NOT NULL,
                    patch_json TEXT NOT NULL,
                    previous_tags_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    rolled_back_at TEXT
                );
                """
            )
            self.conn.commit()

    def _hydrate_tags_and_graph(self) -> None:
        with self._lock:
            rows = self.conn.execute("SELECT product_id, payload_json FROM visual_tags").fetchall()
            stored = {r["product_id"]: VisualTags.model_validate_json(r["payload_json"]) for r in rows}

        for pid, prod in self.products.items():
            if pid in stored:
                self.tags[pid] = stored[pid]
            else:
                self.tags[pid] = build_baseline_tags(prod)

        # Build NetworkX Context Graph (Products, Tags, ShapeMix, FaceFeatures, SUITS)
        g = nx.DiGraph()
        for fs, shape_scores in FACE_SHAPE_SUITS.items():
            fn = f"face:{fs}"
            g.add_node(fn, kind="FaceFeature", trait="face_shape", value=fs)
            emp = self.empirical_suits.get(fs, {})
            for sh, prior in shape_scores.items():
                sn = f"shape:{sh}"
                g.add_node(sn, kind="ShapeMix", value=sh)
                blended = round(0.75 * prior + 0.25 * min(1.0, emp.get(sh, 0.1) * 2.5), 3)
                g.add_edge(fn, sn, relation="SUITS", weight=blended, prior=prior, empirical=emp.get(sh, 0.0))

        for pid, prod in self.products.items():
            pn = f"product:{pid}"
            t = self.tags[pid]
            g.add_node(pn, kind="Product", name=prod.product_name, price=prod.lenskart_price, size=prod.frame_size)
            for sh, w in t.shape_mix.items():
                if w >= 0.12:
                    g.add_edge(pn, f"shape:{sh}", relation="HAS_SHAPE", weight=w)
            g.add_edge(pn, f"bridge:{t.bridge_feel}", relation="HAS_BRIDGE", weight=1.0)

        # Build SAME_MOLD_VARIANT edges from explicit colour_variant_ids and shared (brand, model_name)
        model_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        for pid, prod in self.products.items():
            pn = f"product:{pid}"
            for vid in prod.colour_variant_ids:
                if vid != pid and vid in self.products:
                    vn = f"product:{vid}"
                    g.add_edge(pn, vn, relation="SAME_MOLD_VARIANT", weight=1.0, source="colour_variant_ids")
                    g.add_edge(vn, pn, relation="SAME_MOLD_VARIANT", weight=1.0, source="colour_variant_ids")
            mname = (prod.model_name or "").strip().lower()
            bname = (prod.brand_name or "").strip().lower()
            if len(mname) >= 3:
                model_groups[(bname, mname)].append(pid)

        for _, pids in model_groups.items():
            if len(pids) < 2 or len(pids) > 30:
                continue
            for i, p1 in enumerate(pids):
                for p2 in pids[i + 1 :]:
                    n1, n2 = f"product:{p1}", f"product:{p2}"
                    if not g.has_edge(n1, n2):
                        g.add_edge(n1, n2, relation="SAME_MOLD_VARIANT", weight=0.95, source="model_no")
                    if not g.has_edge(n2, n1):
                        g.add_edge(n2, n1, relation="SAME_MOLD_VARIANT", weight=0.95, source="model_no")

        self.graph = g

    def _pick_demo_shoppers(self) -> list[dict[str, Any]]:
        """Pick contrasting Medium-size shoppers (Square vs Round vs Heart) for 1-click 2-Face Shift proof."""
        picked: list[dict[str, Any]] = []
        wanted = [
            ("Square", "Square Face · Medium"),
            ("Round", "Round Face · Medium"),
            ("Heart", "Heart Face · Medium"),
            ("Oblong", "Oblong Face · High Rx"),
        ]
        for target_fs, label in wanted:
            best: ShopperRecord | None = None
            for s in self.shoppers.values():
                if s.face_shape != target_fs:
                    continue
                if target_fs in ("Square", "Round", "Heart") and s.inferred_size_band != "Medium":
                    continue
                if target_fs == "Oblong" and (abs(s.sph_right or 0) < 3.0):
                    continue
                best = s
                break
            if not best:
                best = next((s for s in self.shoppers.values() if s.face_shape == target_fs), None)
            if best:
                picked.append(self.format_shopper_summary(best, label=label))
        return picked

    def format_shopper_summary(self, s: ShopperRecord, label: str | None = None) -> dict[str, Any]:
        rx_parts = []
        if s.sph_right is not None or s.cyl_right is not None:
            rx_parts.append(f"OD {s.sph_right or 0:+.2f}/{s.cyl_right or 0:+.2f}@{int(s.axis_right or 0)}°")
        if s.sph_left is not None or s.cyl_left is not None:
            rx_parts.append(f"OS {s.sph_left or 0:+.2f}/{s.cyl_left or 0:+.2f}@{int(s.axis_left or 0)}°")
        if s.pd_mm:
            rx_parts.append(f"PD {s.pd_mm}mm")
        return {
            "customer_id": s.customer_id,
            "label": label or f"{s.face_shape} · {s.inferred_size_band}",
            "name": s.customer_name,
            "size_band": s.inferred_size_band,
            "rx_summary": " · ".join(rx_parts) if rx_parts else s.vision or "Plano",
            "face": [
                f"Face: {s.face_shape}",
                f"Size: {s.inferred_size_band}",
                f"Tone: {s.skin_tone}",
                f"Prop: {s.face_proportion}",
                f"Brow: {s.brow_eye_gap}",
                f"Tilt: {s.canthal_tilt}",
                f"Nose: {s.nose_alar}/{s.nose_length}",
                f"Philtrum: {s.philtrum}",
                f"Hair: {s.facial_hair}",
                f"PD: {s.pd_mm}mm" if s.pd_mm else "PD: —",
            ],
        }

    def upsert_visual_tags(self, tags: VisualTags) -> None:
        tags.updated_at = _utc_now()
        self.tags[tags.product_id] = tags
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO visual_tags (product_id, payload_json, tag_status, pixel_measured, vlm_measured, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(product_id) DO UPDATE SET
                  payload_json=excluded.payload_json,
                  tag_status=excluded.tag_status,
                  pixel_measured=excluded.pixel_measured,
                  vlm_measured=excluded.vlm_measured,
                  updated_at=excluded.updated_at
                """,
                (
                    tags.product_id,
                    tags.model_dump_json(),
                    tags.tag_status,
                    int(tags.pixel_measured),
                    int(tags.vlm_measured),
                    tags.updated_at,
                ),
            )
            self.conn.commit()
        # Update attribute graph edges for this product (preserve SAME_MOLD_VARIANT edges!)
        pn = f"product:{tags.product_id}"
        if self.graph.has_node(pn):
            for nbr in list(self.graph.successors(pn)):
                ed = self.graph.get_edge_data(pn, nbr) or {}
                if ed.get("relation") in ("HAS_SHAPE", "HAS_BRIDGE"):
                    self.graph.remove_edge(pn, nbr)
            for sh, w in tags.shape_mix.items():
                if w >= 0.12:
                    self.graph.add_edge(pn, f"shape:{sh}", relation="HAS_SHAPE", weight=w)
            self.graph.add_edge(pn, f"bridge:{tags.bridge_feel}", relation="HAS_BRIDGE", weight=1.0)

    def get_same_mold_variants(self, product_id: str) -> list[str]:
        """Return product_ids linked via SAME_MOLD_VARIANT edges in the Context Graph."""
        pn = f"product:{product_id}"
        if not self.graph.has_node(pn):
            return []
        variants: list[tuple[float, str]] = []
        for nbr in self.graph.successors(pn):
            ed = self.graph.get_edge_data(pn, nbr) or {}
            if ed.get("relation") == "SAME_MOLD_VARIANT" and nbr.startswith("product:"):
                variants.append((float(ed.get("weight", 1.0)), nbr.split(":", 1)[1]))
        variants.sort(key=lambda x: x[0], reverse=True)
        return [vid for _, vid in variants]

    # Rollbackable Graph-Edge Tag Override Store (used by self_heal.py & ops remediation)
    def apply_tag_override(
        self,
        product_id: str,
        patch: dict[str, Any],
        override_id: str | None = None,
    ) -> dict[str, Any]:
        """Apply a validated, auditable, rollbackable VisualTags override and refresh graph edges."""
        if product_id not in self.tags:
            raise KeyError(f"Unknown product_id: {product_id}")
        oid = (override_id or f"ovr-{uuid.uuid4().hex[:10]}").strip()
        with self._lock:
            prev_tags = self.tags[product_id].model_copy(deep=True)
            merged = prev_tags.model_dump()
            valid_fields = set(VisualTags.model_fields.keys()) - {"product_id"}
            applied: dict[str, Any] = {}
            for k, v in (patch or {}).items():
                if k in valid_fields:
                    merged[k] = v
                    applied[k] = v
            ev = list(merged.get("evidence") or [])
            ev.append(f"tag_override:{oid}")
            merged["evidence"] = ev
            new_tags = VisualTags.model_validate(merged)

            self.conn.execute(
                """
                INSERT OR REPLACE INTO tag_overrides
                  (override_id, product_id, patch_json, previous_tags_json, status, created_at, rolled_back_at)
                VALUES (?, ?, ?, ?, 'active', ?, NULL)
                """,
                (oid, product_id, json.dumps(applied), prev_tags.model_dump_json(), _utc_now()),
            )
            self.conn.commit()
            self.upsert_visual_tags(new_tags)
        return {
            "ok": True,
            "override_id": oid,
            "product_id": product_id,
            "applied_fields": applied,
            "status": "active",
            "tags": new_tags.model_dump(),
        }

    def rollback_tag_override(self, override_id: str) -> dict[str, Any]:
        """Atomically revert a previously applied tag override back to its exact pre-override VisualTags."""
        with self._lock:
            row = self.conn.execute(
                "SELECT override_id, product_id, previous_tags_json, status FROM tag_overrides WHERE override_id = ?",
                (override_id,),
            ).fetchone()
            if not row:
                return {"ok": False, "override_id": override_id, "error": "override_not_found"}
            pid = row["product_id"]
            if row["status"] == "rolled_back":
                return {"ok": True, "override_id": override_id, "product_id": pid, "already_rolled_back": True}
            prev_tags = VisualTags.model_validate_json(row["previous_tags_json"])
            self.conn.execute(
                "UPDATE tag_overrides SET status = 'rolled_back', rolled_back_at = ? WHERE override_id = ?",
                (_utc_now(), override_id),
            )
            self.conn.commit()
            self.upsert_visual_tags(prev_tags)
        return {
            "ok": True,
            "override_id": override_id,
            "product_id": pid,
            "status": "rolled_back",
            "restored": True,
            "tags": prev_tags.model_dump(),
        }

    def list_tag_overrides(self, active_only: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            q = "SELECT override_id, product_id, patch_json, status, created_at, rolled_back_at FROM tag_overrides"
            if active_only:
                q += " WHERE status = 'active'"
            q += " ORDER BY created_at DESC LIMIT 50"
            rows = self.conn.execute(q).fetchall()
        return [
            {
                "override_id": r["override_id"],
                "product_id": r["product_id"],
                "patch": json.loads(r["patch_json"]),
                "status": r["status"],
                "created_at": r["created_at"],
                "rolled_back_at": r["rolled_back_at"],
            }
            for r in rows
        ]

    def get_coverage(self) -> dict[str, Any]:
        total = len(self.products)
        indexed = len(self.tags)
        pixel = sum(1 for t in self.tags.values() if t.pixel_measured)
        vlm = sum(1 for t in self.tags.values() if t.vlm_measured)
        dual = sum(1 for t in self.tags.values() if t.pixel_measured or t.vlm_measured)
        published = sum(1 for t in self.tags.values() if t.tag_status == "published")
        disputed = sum(1 for t in self.tags.values() if t.tag_status == "disputed")
        return {
            "total": total,
            "indexed": indexed,
            "enriched": dual,
            "pixel_enriched": pixel,
            "vlm_enriched": vlm,
            "published": published,
            "disputed": disputed,
            "coverage_pct": round((dual / total) * 100.0, 1) if total else 0.0,
        }

    # Persistent shopper memory (PREFERS / AVOIDS)
    def add_memory_edge(self, customer_id: str, edge_type: str, attr_key: str, attr_val: str, weight: float = 1.0) -> None:
        with self._lock:
            self.conn.execute(
                "DELETE FROM memory_edges WHERE customer_id = ? AND edge_type = ? AND attr_key = ? AND attr_val = ?",
                (customer_id, edge_type, attr_key, attr_val),
            )
            self.conn.execute(
                "INSERT INTO memory_edges (customer_id, edge_type, attr_key, attr_val, weight, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (customer_id, edge_type, attr_key, attr_val, weight, _utc_now()),
            )
            self.conn.commit()

    def get_memory_edges(self, customer_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT edge_type, attr_key, attr_val, weight, created_at FROM memory_edges WHERE customer_id = ? ORDER BY id DESC LIMIT 80",
                (customer_id,),
            ).fetchall()
        deduped: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for r in rows:
            key = (str(r["edge_type"]), str(r["attr_key"]), str(r["attr_val"]))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(dict(r))
            if len(deduped) >= 40:
                break
        return deduped

    def get_graph_stats(self) -> dict[str, Any]:
        """Return live Context Graph topology, node/edge distributions, and blended optometric+empirical SUITS matrix."""
        node_counts: dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            kind = str(data.get("kind") or "Attribute")
            node_counts[kind] = node_counts.get(kind, 0) + 1

        edge_counts: dict[str, int] = {}
        suits_matrix: dict[str, list[dict[str, Any]]] = {}
        for u, v, data in self.graph.edges(data=True):
            rel = str(data.get("relation") or "LINK")
            edge_counts[rel] = edge_counts.get(rel, 0) + 1
            if rel == "SUITS" and u.startswith("face:") and v.startswith("shape:"):
                fs = u.split(":", 1)[1]
                suits_matrix.setdefault(fs, []).append(
                    {
                        "shape": v.split(":", 1)[1],
                        "blended_weight": round(float(data.get("weight", 0.0)), 3),
                        "optometric_prior": round(float(data.get("prior", 0.0)), 3),
                        "empirical_order_rate": round(float(data.get("empirical", 0.0)), 3),
                    }
                )
        for fs in suits_matrix:
            suits_matrix[fs].sort(key=lambda x: x["blended_weight"], reverse=True)

        return {
            "engine": "NetworkX DiGraph + Distributed Memory",
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "nodes_by_kind": node_counts,
            "edges_by_relation": edge_counts,
            "historical_orders_modeled": self.total_rows,
            "shoppers_profiled": len(self.shoppers),
            "suits_blend_formula": "0.75 * optometric_prior + 0.25 * min(1.0, empirical_order_rate * 2.5)",
            "suits_matrix": suits_matrix,
        }

    def get_shopper_subgraph(self, customer_id: str, memory_edges: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Return the active Context Graph neighborhood for a specific shopper."""
        sh = self.shoppers.get(customer_id)
        if not sh:
            return None
        fn = f"face:{sh.face_shape}"
        suited_shapes: list[dict[str, Any]] = []
        if self.graph.has_node(fn):
            for nbr in self.graph.successors(fn):
                ed = self.graph.get_edge_data(fn, nbr) or {}
                if ed.get("relation") == "SUITS":
                    suited_shapes.append(
                        {
                            "shape": nbr.split(":", 1)[1],
                            "weight": round(float(ed.get("weight", 0.0)), 3),
                            "optometric_prior": round(float(ed.get("prior", 0.0)), 3),
                            "empirical_order_rate": round(float(ed.get("empirical", 0.0)), 3),
                        }
                    )
        suited_shapes.sort(key=lambda x: x["weight"], reverse=True)
        nose_a = (sh.nose_alar or "").lower()
        bridges = ["keyhole", "nose_pad_metal"] if "narrow" in nose_a else (["saddle", "sculpted_acetate", "double_bridge"] if "wide" in nose_a else ["keyhole", "saddle", "nose_pad_metal"])
        return {
            "shopper": self.format_shopper_summary(sh),
            "top_suited_shapes": suited_shapes[:4],
            "recommended_bridges": bridges,
            "memory_edges": memory_edges,
            "memory_edges_count": len(memory_edges),
        }

    # Idempotency & Revision-Locked Cart Writes (P4 3-case proof)
    def get_idempotent_response(self, idem_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute("SELECT response_json FROM idempotency_keys WHERE idem_key = ?", (idem_key,)).fetchone()
        return json.loads(row["response_json"]) if row else None

    def save_idempotent_response(self, idem_key: str, response: dict[str, Any]) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT OR IGNORE INTO idempotency_keys (idem_key, response_json, created_at) VALUES (?, ?, ?)",
                (idem_key, json.dumps(response), _utc_now()),
            )
            self.conn.commit()

    def mutate_cart_atomic(self, session_id: str, product_id: str, expected_revision: int | None = None) -> dict[str, Any]:
        with self._lock:
            row = self.conn.execute("SELECT items_json, revision FROM carts WHERE session_id = ?", (session_id,)).fetchone()
            if row is None:
                items = [product_id]
                new_rev = 1
                self.conn.execute(
                    "INSERT INTO carts (session_id, items_json, revision, updated_at) VALUES (?, ?, ?, ?)",
                    (session_id, json.dumps(items), new_rev, _utc_now()),
                )
            else:
                curr_rev = int(row["revision"])
                if expected_revision is not None and expected_revision != curr_rev:
                    return {"conflict": True, "current_revision": curr_rev}
                items = json.loads(row["items_json"])
                items.append(product_id)
                new_rev = curr_rev + 1
                self.conn.execute(
                    "UPDATE carts SET items_json = ?, revision = ?, updated_at = ? WHERE session_id = ?",
                    (json.dumps(items), new_rev, _utc_now(), session_id),
                )
            self.conn.commit()
            return {"conflict": False, "items": items, "cart_count": len(items), "revision": new_rev}

    # Tier-3 Staff Review Queue
    def enqueue_staff_item(self, item_id: str, kind: str, title: str, reason: str, evidence: dict[str, Any]) -> str:
        with self._lock:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO staff_queue (id, kind, title, reason, evidence_json, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (item_id, kind, title, reason, json.dumps(evidence), _utc_now()),
            )
            self.conn.commit()
        return item_id

    def list_staff_queue(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute("SELECT * FROM staff_queue ORDER BY created_at DESC LIMIT 60").fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "id": r["id"],
                    "kind": r["kind"],
                    "title": r["title"],
                    "reason": r["reason"],
                    "evidence": json.loads(r["evidence_json"]),
                    "status": r["status"],
                    "created_at": r["created_at"],
                }
            )
        return out

    def resolve_staff_item(self, item_id: str, verdict: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM staff_queue WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return None
            self.conn.execute(
                "UPDATE staff_queue SET status = ?, resolved_at = ? WHERE id = ?",
                (verdict, _utc_now(), item_id),
            )
            self.conn.commit()
            ev = json.loads(row["evidence_json"])
            if row["kind"] == "disputed_tag" and verdict == "approved" and ev.get("product_id") in self.tags:
                t = self.tags[ev["product_id"]]
                t.tag_status = "published"
                self.upsert_visual_tags(t)
            return {"id": item_id, "status": verdict}

    # Captured failures for Closed-Loop Post-Deploy Regression
    def capture_failure(self, case_id: str, kind: str, query: str, broken_condition: str, expected: dict[str, Any]) -> None:
        with self._lock:
            self.conn.execute(
                """
                INSERT OR IGNORE INTO captured_failures (id, kind, query, broken_condition, expected_json, promoted, created_at)
                VALUES (?, ?, ?, ?, ?, 0, ?)
                """,
                (case_id, kind, query, broken_condition, json.dumps(expected), _utc_now()),
            )
            self.conn.commit()

    def list_captured_failures(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute("SELECT * FROM captured_failures ORDER BY created_at DESC LIMIT 30").fetchall()
        return [
            {
                "id": r["id"],
                "kind": r["kind"],
                "query": r["query"],
                "broken_condition": r["broken_condition"],
                "expected": json.loads(r["expected_json"]),
                "promoted": bool(r["promoted"]),
                "replay_status": r["replay_status"],
            }
            for r in rows
        ]

    def mark_failure_promoted(self, case_id: str, replay_status: str) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE captured_failures SET promoted = 1, replay_status = ? WHERE id = ?",
                (replay_status, case_id),
            )
            self.conn.commit()

    # Traces (SQLite WAL + optional private S3 mirror for stateless multi-instance Lambda/ECS)
    @staticmethod
    def _trace_s3_cfg() -> tuple[str, str] | None:
        import os

        uri = os.environ.get("PRISM_TRACES_S3_PREFIX", "").strip()
        if not uri.startswith("s3://"):
            return None
        b, p = uri[5:].split("/", 1)
        return b, p.rstrip("/") + "/"

    @staticmethod
    def _s3_client():
        import boto3

        endpoint = (os.environ.get("PRISM_S3_ENDPOINT_URL") or os.environ.get("AWS_ENDPOINT_URL") or "").strip() or None
        ak = os.environ.get("PRISM_S3_ACCESS_KEY_ID", "").strip() or None
        sk = os.environ.get("PRISM_S3_SECRET_ACCESS_KEY", "").strip() or None
        region = os.environ.get("PRISM_S3_REGION", "").strip() or AWS_REGION
        kwargs: dict[str, Any] = {"region_name": region, "endpoint_url": endpoint}
        if ak and sk:
            kwargs["aws_access_key_id"] = ak
            kwargs["aws_secret_access_key"] = sk
        return boto3.client("s3", **kwargs)

    def save_trace(self, run_id: str, query: str, status: str, payload: dict[str, Any]) -> None:
        now = _utc_now()
        raw = json.dumps(payload)
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO traces (run_id, query, status, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (run_id, query, status, raw, now),
            )
            self.conn.commit()
        s3cfg = self._trace_s3_cfg()
        if s3cfg:
            try:
                b, p = s3cfg
                safe_q = query.encode("ascii", "ignore").decode("ascii")[:100]
                self._s3_client().put_object(
                    Bucket=b,
                    Key=f"{p}{run_id}.json",
                    Body=raw.encode("utf-8"),
                    ContentType="application/json",
                    Metadata={"query": safe_q, "status": status, "created_at": now},
                )
            except Exception:
                pass

    def get_trace(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute("SELECT payload_json FROM traces WHERE run_id = ?", (run_id,)).fetchone()
        if row:
            return json.loads(row["payload_json"])
        s3cfg = self._trace_s3_cfg()
        if s3cfg:
            try:
                b, p = s3cfg
                obj = self._s3_client().get_object(Bucket=b, Key=f"{p}{run_id}.json")
                return json.loads(obj["Body"].read().decode("utf-8"))
            except Exception:
                return None
        return None

    def list_recent_traces(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute("SELECT run_id, query, status, created_at FROM traces ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        out = [dict(r) for r in rows]
        s3cfg = self._trace_s3_cfg()
        if s3cfg and len(out) < 5:
            try:
                b, p = s3cfg
                s3 = self._s3_client()
                listed = s3.list_objects_v2(Bucket=b, Prefix=p, MaxKeys=30).get("Contents", [])
                listed.sort(key=lambda x: x["LastModified"], reverse=True)
                seen = {x["run_id"] for x in out}
                for item in listed[:limit]:
                    key = item["Key"]
                    if not key.endswith(".json"):
                        continue
                    rid = key.rsplit("/", 1)[-1][:-5]
                    if rid in seen:
                        continue
                    obj = s3.get_object(Bucket=b, Key=key)
                    data = json.loads(obj["Body"].read().decode("utf-8"))
                    out.append(
                        {
                            "run_id": rid,
                            "query": str(data.get("query") or ""),
                            "status": str(data.get("status") or "results"),
                            "created_at": item["LastModified"].isoformat(),
                        }
                    )
                    seen.add(rid)
                    if len(out) >= limit:
                        break
            except Exception:
                pass
        return out

    def list_recent_trace_flows(self, limit: int = 15) -> list[dict[str, Any]]:
        """Return recent search runs with exact step-by-step flow, engine/model hit, latency (ms), and cost (INR)."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT run_id, query, status, payload_json, created_at FROM traces ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        flows: list[dict[str, Any]] = []
        seen: set[str] = set()

        def _format_flow(rid: str, query: str, status: str, created_at: str, payload: dict[str, Any]) -> dict[str, Any]:
            steps = payload.get("steps") or []
            models_hit = [str(s.get("model") or "deterministic") for s in steps]
            has_vision = any("nova-lite" in m or "vision" in m or "gpt-4o" in m for m in models_hit)
            has_small_llm = any("nova-micro" in m or "bedrock:" in m or "isolated_guard_l2" in m for m in models_hit)
            if has_vision:
                tier = "Tier-2 · Vision VLM"
            elif has_small_llm:
                tier = "Tier-1 · Small LLM (Bedrock)"
            else:
                tier = "Tier-0 · Zero-LLM Local"
            return {
                "run_id": rid,
                "query": query or str((payload.get("request") or {}).get("query") or "(photo)"),
                "status": status,
                "created_at": created_at,
                "total_time_ms": round(float(payload.get("total_time_ms") or 0.0), 2),
                "total_cost_inr": round(float(payload.get("total_cost_inr") or 0.0), 6),
                "prompt_tokens": payload.get("prompt_tokens"),
                "raw_catalog_tokens": payload.get("raw_catalog_tokens"),
                "routing_tier": tier,
                "steps": [
                    {
                        "name": s.get("name"),
                        "model": s.get("model") or "deterministic",
                        "time_ms": round(float(s.get("time_ms") or 0.0), 2),
                        "cost_inr": round(float(s.get("cost_inr") or 0.0), 6),
                        "tokens": int(s.get("tokens") or 0),
                        "verdict": s.get("verdict") or "ok",
                        "note": s.get("note") or "",
                    }
                    for s in steps
                ],
            }

        for r in rows:
            rid = r["run_id"]
            seen.add(rid)
            try:
                payload = json.loads(r["payload_json"])
            except Exception:
                payload = {}
            flows.append(_format_flow(rid, r["query"], r["status"], r["created_at"], payload))

        s3cfg = self._trace_s3_cfg()
        if s3cfg and len(flows) < limit:
            try:
                import boto3

                b, p = s3cfg
                s3 = boto3.client("s3", region_name=AWS_REGION)
                listed = s3.list_objects_v2(Bucket=b, Prefix=p, MaxKeys=30).get("Contents", [])
                listed.sort(key=lambda x: x["LastModified"], reverse=True)
                for item in listed:
                    key = item["Key"]
                    if not key.endswith(".json"):
                        continue
                    rid = key.rsplit("/", 1)[-1][:-5]
                    if rid in seen:
                        continue
                    obj = s3.get_object(Bucket=b, Key=key)
                    data = json.loads(obj["Body"].read().decode("utf-8"))
                    q = str((data.get("request") or {}).get("query") or data.get("query") or "(photo)")
                    st = str(data.get("status") or "results")
                    flows.append(_format_flow(rid, q, st, item["LastModified"].isoformat(), data))
                    seen.add(rid)
                    if len(flows) >= limit:
                        break
            except Exception:
                pass
        return flows
