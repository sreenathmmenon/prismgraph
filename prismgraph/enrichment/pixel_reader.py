"""Deterministic OpenCV Dual-Reader (Pixel) with 4 Vision Safeguards.

Safeguards implemented:
1. White-background, lens-interior, and specular-glare masking BEFORE CIELAB pastel calculation.
2. Separate `front_transparency` and `temple_transparency` measurements (side-view show-through).
3. Aspect-ratio-preserving contour analysis with `contour_confidence` (rejects rimless/tilted/cropped).
4. Pure in-memory decoding (`analyze_photo_bytes`) — ZERO disk writes for user photos.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def _decode_bytes(buf: bytes) -> np.ndarray | None:
    if not buf:
        return None
    arr = np.frombuffer(buf, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _resize_preserve_aspect(img: np.ndarray, max_dim: int = 480) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    scale = max_dim / float(max(h, w))
    return cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def _detect_tinted_lens_mask(
    img: np.ndarray,
    non_bg: np.ndarray,
    glare: np.ndarray,
) -> np.ndarray:
    """Detect enclosed tinted sunglass lens interiors separately from the outer frame rim ring.

    Combines enclosed contour / inner-ellipse seed region growing against Lab color + gradient barriers
    so tinted sunglass lenses (green, grey, brown, blue, yellow, pink) do NOT corrupt `frame_rim_mask`
    or `dominant_hex`, while still allowing exact `lens_colour` measurement.
    """
    h, w = non_bg.shape
    lens_mask = np.zeros((h, w), dtype=bool)
    non_bg_u8 = (non_bg.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(non_bg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return lens_mask

    # Compute overall frame bounding box across meaningful foreground contours
    fg_pts = np.vstack([c for c in contours if cv2.contourArea(c) >= 60]) if any(cv2.contourArea(c) >= 60 for c in contours) else max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(fg_pts)
    if bw < 40 or bh < 20:
        return lens_mask

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Strong rim/inner-edge barrier via Sobel gradient magnitude
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    edge_barrier = grad > 38.0

    # Sample outer rim reference color from the top/side outer stroke inside bounding box
    rim_ring = np.zeros((h, w), dtype=bool)
    eroded_fg = cv2.erode(non_bg_u8, np.ones((7, 7), np.uint8), iterations=1) > 0
    rim_ring = non_bg & (~eroded_fg) & (~glare)

    # Inner ellipse candidates for left and right lenses
    half_w = max(1, bw // 2)
    lens_centers = [
        (x + int(round(0.24 * bw)), y + int(round(0.50 * bh))),
        (x + int(round(0.76 * bw)), y + int(round(0.50 * bh))),
    ]
    rx = max(6, int(round(0.16 * bw)))
    ry = max(6, int(round(0.32 * bh)))

    for cx, cy in lens_centers:
        if not (0 <= cx < w and 0 <= cy < h):
            continue
        # Only consider if center pixel is non-bg (tinted lens) and low gradient
        if not non_bg[cy, cx] or edge_barrier[cy, cx]:
            continue

        # Build an inner ellipse ROI for this lens
        ell_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(ell_u8, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
        ell_mask = ell_u8 > 0

        seed_lab = lab[cy, cx]
        # Pixels inside frame that are smooth (not rim edge) and photometrically close to lens center
        delta_e = np.sqrt(np.sum((lab - seed_lab) ** 2, axis=2))
        similar = non_bg & (~edge_barrier) & (delta_e < 18.0)

        # Flood-connected component containing (cx, cy)
        sim_u8 = (similar.astype(np.uint8)) * 255
        n_labels, labels = cv2.connectedComponents(sim_u8, connectivity=4)
        seed_lbl = int(labels[cy, cx])
        if seed_lbl <= 0:
            continue
        region = labels == seed_lbl

        # Must be strictly enclosed (must NOT leak to outer perimeter rim_ring extensively)
        region_area = int(np.sum(region))
        max_single_lens_area = int(0.45 * bw * bh)
        min_single_lens_area = max(80, int(0.03 * bw * bh))
        if region_area < min_single_lens_area or region_area > max_single_lens_area:
            continue

        # Check perimeter overlap: a true lens interior is mostly inside the eroded foreground
        boundary_leak = float(np.sum(region & rim_ring)) / max(1.0, float(region_area))
        if boundary_leak > 0.22:
            continue

        # Ensure region overlaps the inner ellipse well
        ell_overlap = float(np.sum(region & ell_mask)) / max(1.0, float(np.sum(ell_mask)))
        if ell_overlap < 0.25:
            continue

        # Verify distinctness from rim OR strong smooth enclosed interior
        if int(np.sum(rim_ring)) >= 30:
            rim_med_lab = np.median(lab[rim_ring], axis=0)
            lens_med_lab = np.median(lab[region], axis=0)
            rim_vs_lens_de = float(np.linalg.norm(rim_med_lab - lens_med_lab))
            # If the interior has identical color to rim AND small, skip; otherwise it is a tinted lens interior
            if rim_vs_lens_de < 10.0 and ell_overlap < 0.65:
                continue

        lens_mask |= region

    return lens_mask


def _classify_lens_colour(img: np.ndarray, lens_mask: np.ndarray, glare: np.ndarray) -> tuple[str, str | None, bool]:
    """Classify measured tinted lens pixels into clean optical lens_colour vocabulary."""
    valid = lens_mask & (~glare)
    if int(np.sum(valid)) < 40:
        return "clear", None, False

    bgr_pix = img[valid]
    med_bgr = np.median(bgr_pix, axis=0)
    lens_hex = _rgb_to_hex(med_bgr)

    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv_pix = hsv_img[valid]
    med_h = float(np.median(hsv_pix[:, 0]))  # OpenCV hue: 0..179 (2 deg per unit)
    med_s = float(np.median(hsv_pix[:, 1]))
    med_v = float(np.median(hsv_pix[:, 2]))

    # Very bright and low saturation -> clear/un-tinted lens
    if med_v > 220.0 and med_s < 22.0:
        return "clear", lens_hex, False

    # Low saturation tinted lens -> grey / smoke
    if med_s < 32.0:
        return "grey", lens_hex, True

    # Hue classification (OpenCV H in [0, 179])
    if 36.0 <= med_h <= 88.0:
        return "green", lens_hex, True
    if 89.0 <= med_h <= 132.0:
        return "blue", lens_hex, True
    if 21.0 <= med_h < 36.0:
        return "yellow" if med_v >= 145.0 else "brown", lens_hex, True
    if 6.0 <= med_h < 21.0:
        return "brown" if med_v < 190.0 else "yellow", lens_hex, True
    if med_h >= 133.0 or med_h < 6.0:
        return "pink" if med_v >= 130.0 else "brown", lens_hex, True

    return "unsure", lens_hex, True


def _segment_frame_mask(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (frame_rim_mask, non_bg_mask, glare_fraction) masking out white background, tinted lenses, & glare."""
    rim_mask, non_bg, _, glare_frac = _segment_frame_and_lens_masks(img)
    return rim_mask, non_bg, glare_frac


def _segment_frame_and_lens_masks(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (frame_rim_mask, non_bg_mask, lens_mask, glare_fraction)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. White studio background mask: very bright & very low saturation
    bg_mask = (hsv[:, :, 2] > 236) & (hsv[:, :, 1] < 18)
    # Also flood-fill borders so white background connected to edges is strictly removed
    h, w = gray.shape
    flood = np.zeros((h + 2, w + 2), np.uint8)
    bg_u8 = (bg_mask.astype(np.uint8)) * 255
    for seed in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if bg_u8[seed[1], seed[0]] > 0:
            cv2.floodFill(bg_u8, flood, seed, 128)
    exterior_bg = bg_u8 == 128
    non_bg = (~exterior_bg) & (~bg_mask)

    # 2. Specular glare mask: bright low-sat highlights inside the frame
    glare = (hsv[:, :, 2] > 242) & (hsv[:, :, 1] < 22)
    glare_frac = float(np.sum(glare & non_bg)) / max(1.0, float(np.sum(non_bg)))

    # 3. Tinted sunglass lens interior segmentation (enclosed interior vs outer rim ring)
    lens_mask = _detect_tinted_lens_mask(img, non_bg, glare)

    # 4. Frame rim pixels: non-bg, non-glare, EXCLUDING tinted lens interiors!
    edges = cv2.Canny(gray, 35, 110)
    edge_dilated = cv2.dilate(edges, np.ones((9, 9), np.uint8), iterations=1) > 0
    pigmented = (hsv[:, :, 1] >= 24) | (hsv[:, :, 2] <= 215)
    raw_rim_mask = non_bg & (~glare) & (edge_dilated | pigmented)
    frame_rim_mask = raw_rim_mask & (~lens_mask)
    if int(np.sum(frame_rim_mask)) < 40:
        frame_rim_mask = raw_rim_mask
    return frame_rim_mask, non_bg, lens_mask, glare_frac


def _rgb_to_hex(bgr: np.ndarray) -> str:
    b, g, r = [int(max(0, min(255, round(x)))) for x in bgr]
    return f"#{r:02x}{g:02x}{b:02x}"


def _estimate_shape_mix_and_confidence(frame_mask: np.ndarray, is_rimless: bool = False) -> tuple[dict[str, float], float, str, str]:
    """Aspect-ratio-preserving contour geometry with honest contour_confidence."""
    if is_rimless:
        return ({"rectangle": 0.45, "round": 0.30, "oval": 0.25}, 0.25, "rimless", "rimless")

    mask_u8 = (frame_mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return ({"rectangle": 0.50, "square": 0.50}, 0.20, "unsure", "unsure")

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    h_img, w_img = frame_mask.shape
    area_ratio = area / max(1.0, float(h_img * w_img))
    if area_ratio < 0.015 or area_ratio > 0.85:
        return ({"rectangle": 0.50, "square": 0.50}, 0.30, "unsure", "unsure")

    x, y, bw, bh = cv2.boundingRect(largest)
    # Reject severely cropped or oddly tilted frames
    touches_edge = (x <= 2) or (y <= 2) or (x + bw >= w_img - 2) or (y + bh >= h_img - 2)
    aspect = bw / max(1.0, float(bh))  # Full frame width / height (typically 2.2 - 3.6)

    # Measure single-lens-half boxiness using left half of the bounding box
    half_mask = mask_u8[y : y + bh, x : x + max(1, bw // 2)]
    half_cnts, _ = cv2.findContours(half_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if half_cnts:
        hc = max(half_cnts, key=cv2.contourArea)
        peri = cv2.arcLength(hc, True)
        harea = max(1.0, float(cv2.contourArea(hc)))
        circularity = min(1.0, (4.0 * math.pi * harea) / max(1.0, peri * peri))
        _, _, hbw, hbh = cv2.boundingRect(hc)
        lens_aspect = hbw / max(1.0, float(hbh))
        extent = harea / max(1.0, float(hbw * hbh))
    else:
        circularity, lens_aspect, extent = 0.55, 1.25, 0.65

    # Compare upper vs lower half pixel width to detect cat-eye / aviator / softened bottom
    mid_y = y + bh // 2
    upper_w = float(np.sum(mask_u8[y:mid_y, x : x + bw] > 0))
    lower_w = float(np.sum(mask_u8[mid_y : y + bh, x : x + bw] > 0))
    upper_ratio = upper_w / max(1.0, upper_w + lower_w)

    # Compute continuous shape weights summing to 1.0 across all 9 optical shapes
    w_rect = max(0.04, min(0.85, (lens_aspect - 1.05) * 0.9 + (extent - 0.5) * 0.5))
    w_sq = max(0.04, min(0.85, (1.0 - abs(lens_aspect - 1.12)) * 0.75 + (extent - 0.55) * 0.5))
    w_round = max(0.04, min(0.85, circularity * 0.85 + (1.0 - abs(lens_aspect - 1.02)) * 0.3))
    w_oval = max(0.03, min(0.70, circularity * 0.55 + max(0.0, lens_aspect - 1.15) * 0.45))
    w_cat = max(0.03, min(0.80, max(0.0, upper_ratio - 0.54) * 3.5))
    w_geom = max(0.04, min(0.75, (1.0 - circularity) * 0.45 + 0.15))
    w_avi = max(0.03, min(0.75, max(0.0, 0.48 - upper_ratio) * 3.2))
    w_wayf = max(0.03, min(0.75, (1.0 - abs(lens_aspect - 1.22)) * 0.45 + max(0.0, upper_ratio - 0.51) * 1.4))
    w_club = max(0.03, min(0.75, max(0.0, upper_ratio - 0.55) * 2.2 + circularity * 0.25))

    raw = {
        "rectangle": w_rect,
        "square": w_sq,
        "round": w_round,
        "oval": w_oval,
        "geometric": w_geom,
        "cat_eye": w_cat,
        "aviator": w_avi,
        "wayfarer": w_wayf,
        "clubmaster": w_club,
    }
    total = sum(raw.values()) or 1.0
    mix = {k: round(v / total, 3) for k, v in raw.items()}

    conf = 0.86 if not touches_edge else 0.48
    if aspect < 1.5 or aspect > 5.0:
        conf = min(conf, 0.42)

    upper_rim = "upswept" if upper_ratio > 0.57 else ("structured" if extent > 0.62 else "soft_curved")
    lower_rim = "tapered" if upper_ratio > 0.56 else ("soft_curved" if circularity > 0.62 else "straight")
    return mix, round(conf, 3), upper_rim, lower_rim


def measure_frame_pixels(front_bytes: bytes | None, side_bytes: bytes | None = None, is_rimless: bool = False) -> dict[str, Any]:
    """Run masked OpenCV pixel measurement on front + optional side image bytes (in-memory only)."""
    front_img = _decode_bytes(front_bytes) if front_bytes else None
    if front_img is None:
        return {"ok": False, "error": "front_decode_failed"}

    front = _resize_preserve_aspect(front_img, 480)
    rim_mask, non_bg, lens_mask, glare_frac = _segment_frame_and_lens_masks(front)
    hsv_front = cv2.cvtColor(front, cv2.COLOR_BGR2HSV)
    glare_mask = (hsv_front[:, :, 2] > 242) & (hsv_front[:, :, 1] < 22)
    lens_colour, lens_hex, lens_tinted = _classify_lens_colour(front, lens_mask, glare_mask)

    rim_pixels_bgr = front[rim_mask]
    if len(rim_pixels_bgr) < 40:
        rim_pixels_bgr = front[non_bg] if int(np.sum(non_bg)) >= 40 else front.reshape(-1, 3)

    # Masked CIELAB pastel & colour nuance (excludes background, tinted lenses, specular glare)
    lab_img = cv2.cvtColor(front, cv2.COLOR_BGR2LAB)
    lab_pixels = lab_img[rim_mask] if int(np.sum(rim_mask)) >= 40 else lab_img.reshape(-1, 3)

    # OpenCV LAB scales: L in [0,255] -> [0,100]; a,b centered at 128
    L_vals = lab_pixels[:, 0].astype(np.float32) * (100.0 / 255.0)
    a_vals = lab_pixels[:, 1].astype(np.float32) - 128.0
    b_vals = lab_pixels[:, 2].astype(np.float32) - 128.0
    chroma_vals = np.sqrt(a_vals * a_vals + b_vals * b_vals)

    med_l = float(np.median(L_vals))
    med_a = float(np.median(a_vals))
    med_b = float(np.median(b_vals))
    med_chroma = float(np.median(chroma_vals))
    med_bgr = np.median(rim_pixels_bgr, axis=0)
    dom_hex = _rgb_to_hex(med_bgr)

    # Pastel score: high lightness (L* 62-92) WITH genuine soft chroma (C* 7-36) — rejects pure white (C* < 5) & dark/neon!
    if med_chroma < 5.5 or med_l < 48.0:
        pastel_score = 0.08
    else:
        l_term = max(0.0, 1.0 - abs(med_l - 76.0) / 26.0)
        c_term = max(0.0, 1.0 - abs(med_chroma - 19.0) / 22.0)
        pastel_score = round(max(0.05, min(0.96, 0.55 * l_term + 0.45 * c_term)), 3)

    # Undertone from masked a* and b*
    if med_chroma < 5.0:
        undertone = "neutral"
    elif med_b > 5.0 or med_a > 6.0:
        undertone = "warm"
    elif med_b < -4.0 or med_a < -4.0:
        undertone = "cool"
    else:
        undertone = "neutral"

    # Front transparency proxy: high L*, low chroma, moderate internal edge translucency
    front_bright_low_sat = float(np.mean((L_vals > 74.0) & (chroma_vals < 16.0)))
    front_transparency = round(min(0.92, max(0.04, front_bright_low_sat * 0.95)), 3)

    # Side-view temple transparency & show-through check (defeats white-on-white front illusion!)
    temple_transparency = front_transparency * 0.85
    side_measured = False
    if side_bytes:
        side_img = _decode_bytes(side_bytes)
        if side_img is not None:
            side = _resize_preserve_aspect(side_img, 480)
            s_mask, s_non_bg, _ = _segment_frame_mask(side)
            s_lab = cv2.cvtColor(side, cv2.COLOR_BGR2LAB)
            s_pix = s_lab[s_mask] if int(np.sum(s_mask)) >= 40 else s_lab.reshape(-1, 3)
            s_L = s_pix[:, 0].astype(np.float32) * (100.0 / 255.0)
            s_a = s_pix[:, 1].astype(np.float32) - 128.0
            s_b = s_pix[:, 2].astype(np.float32) - 128.0
            s_C = np.sqrt(s_a * s_a + s_b * s_b)
            # Detect internal metal core wire inside translucent temple via high-contrast interior edges
            s_gray = cv2.cvtColor(side, cv2.COLOR_BGR2GRAY)
            s_edges = cv2.Canny(s_gray, 45, 130)
            interior_edge_density = float(np.mean(s_edges[s_mask] > 0)) if int(np.sum(s_mask)) >= 40 else 0.0
            side_clear_ratio = float(np.mean((s_L > 68.0) & (s_C < 20.0)))
            temple_transparency = round(min(0.95, max(0.03, side_clear_ratio * 0.78 + min(0.25, interior_edge_density * 1.4))), 3)
            # If side view proves solidly dark/opaque white paint without core-wire show-through, damp front white-on-white false positive
            if temple_transparency < 0.22 and front_transparency > 0.60:
                front_transparency = round(front_transparency * 0.55, 3)
            side_measured = True

    shape_mix, contour_conf, upper_rim, lower_rim = _estimate_shape_mix_and_confidence(rim_mask, is_rimless=is_rimless)

    return {
        "ok": True,
        "front_transparency": round(front_transparency, 3),
        "temple_transparency": round(temple_transparency, 3),
        "pastel": round(pastel_score, 3),
        "undertone": undertone,
        "dominant_hex": dom_hex,
        "lens_colour": lens_colour,
        "lens_hex": lens_hex,
        "lens_tinted": lens_tinted,
        "lab_l": round(med_l, 2),
        "lab_a": round(med_a, 2),
        "lab_b": round(med_b, 2),
        "lab_chroma": round(med_chroma, 2),
        "glare_fraction": round(glare_frac, 3),
        "shape_mix": shape_mix,
        "contour_confidence": contour_conf,
        "upper_rim": upper_rim,
        "lower_rim": lower_rim,
        "side_measured": side_measured,
    }


def analyze_photo_bytes(photo_bytes: bytes) -> dict[str, Any]:
    """Strictly in-memory photo analysis for user uploads / live camera (ZERO disk persistence)."""
    return measure_frame_pixels(photo_bytes, side_bytes=None, is_rimless=False)
