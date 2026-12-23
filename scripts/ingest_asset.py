#!/usr/bin/env python3
"""
ingest_asset.py - Automated raw-asset ingestion pipeline for YS-01 (Way A).

Reads genuine PNG raw assets from sets/<SKU>/00_raw_ingest/:
  - ys01_main_raw.png
  - ys01_spoon_raw.png
  - ys01_fork_raw.png

Performs:
  1) Subject alpha extraction (uses PNG alpha if present; otherwise strict pure-white
     corner flood-fill so cream cake interiors & pale-blue borders are never mis-cut)
  2) Main board 12 bright-green (#00FF00) circular photo-slot detection, anti-fringe
     punch-out, cream-white seam ring (1.4mm, clear of 1-12 month labels), and writeback
     of exact (cx_mm, cy_mm, r_mm) into config/ys01_defaults.json
  3) Bottom sky-blue pill nickname box detection & writeback of nickname_box_mm
  4) Strict proportional scaling of left_spoon / right_fork (no horizontal stretch;
     auto-widens config trim/canvas width if ribbon width exceeds 280mm)
  5) Smooth Euclidean-offset closed vector cutlines (main: +5mm, spoon/fork: +10mm)
     exported as cubic Bezier SVG paths (#FF00FF, 0.25pt, fill=none)
  6) Replaces placeholder templates in sets/<SKU>/02_master/ with real master artworks
     and layered Figma-compatible SVGs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from lxml import etree
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from common import (
    MM_PER_INCH,
    SVG_NS,
    XLINK_NS,
    get_project_root,
    get_set_paths,
    load_json,
    load_sku_defaults,
    mm_to_px,
    save_json,
    sku_slug,
)


def detect_external_tools(project_root: Path) -> dict[str, Path | None]:
    """Detect optional standalone .exe CLI tools without modifying Python environment."""
    tools: dict[str, Path | None] = {
        "realesrgan": None,
        "vtracer": None,
        "inkscape": None,
    }
    search_dirs = [
        project_root / "tools",
        Path(r"D:\Tools"),
        Path(r"C:\Tools"),
        Path(r"C:\Program Files\Inkscape\bin"),
        Path(r"C:\Program Files\Inkscape"),
    ]
    candidates = {
        "realesrgan": ["realesrgan-ncnn-vulkan.exe", "realesrgan-ncnn-vulkan"],
        "vtracer": ["vtracer.exe", "vtracer"],
        "inkscape": ["inkscape.exe", "inkscape"],
    }
    for key, names in candidates.items():
        for name in names:
            found = shutil.which(name)
            if found:
                tools[key] = Path(found)
                break
        if tools[key] is None:
            for d in search_dirs:
                for name in names:
                    p = d / name
                    if p.exists():
                        tools[key] = p
                        break
                if tools[key] is not None:
                    break
    return tools


def extract_subject_rgba(raw_path: Path, white_tol: int = 12) -> tuple[np.ndarray, str]:
    """
    Return (RGBA uint8 numpy array, mask_method).
    Uses genuine PNG alpha when present; otherwise performs strict pure-white corner flood-fill.
    """
    with Image.open(raw_path) as im:
        rgba = np.asarray(im.convert("RGBA")).copy()

    alpha = rgba[..., 3]
    # Check if image genuinely has transparent background (e.g. corners or >1% transparent pixels)
    h, w = alpha.shape
    corner_alphas = [alpha[0, 0], alpha[0, w - 1], alpha[h - 1, 0], alpha[h - 1, w - 1]]
    if min(corner_alphas) < 20 and float((alpha < 20).mean()) > 0.01:
        # Clean faint bottom/edge stray alpha dust (< 40) and tiny detached speckles (< 0.08% area)
        bin_mask = (alpha > 40).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
        min_keep = max(128, int(h * w * 0.0008))
        keep = np.zeros_like(bin_mask)
        for i in range(1, n_lbl):
            if stats[i, cv2.CC_STAT_AREA] >= min_keep:
                keep[labels == i] = 1
        rgba[keep == 0, 3] = 0
        return rgba, "png_alpha_channel"

    # Fallback: strict pure-white connected flood-fill from all 4 canvas corners
    rgb = rgba[..., :3]
    pure_white = (
        (rgb[..., 0] >= 255 - white_tol)
        & (rgb[..., 1] >= 255 - white_tol)
        & (rgb[..., 2] >= 255 - white_tol)
    ).astype(np.uint8)
    bg_flood = np.zeros((h + 2, w + 2), dtype=np.uint8)
    work = pure_white.copy()
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if work[sy, sx] == 1:
            cv2.floodFill(work, bg_flood, (sx, sy), 2)
    bg_mask = work == 2
    rgba[bg_mask, 3] = 0
    return rgba, f"strict_white_corner_floodfill(tol={white_tol})"


def tight_crop_rgba(rgba: np.ndarray, alpha_thresh: int = 18) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    mask = rgba[..., 3] > alpha_thresh
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise RuntimeError("Empty subject alpha mask after background extraction.")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return rgba[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)


def upscale_rgba_clean(
    rgba: np.ndarray,
    target_w: int,
    target_h: int,
    realesrgan_exe: Path | None = None,
    unsharp_radius: float = 1.4,
    unsharp_percent: int = 85,
    unsharp_threshold: int = 3,
) -> tuple[Image.Image, str]:
    """
    Upscale RGBA image cleanly without dark edge haloing.
    Uses realesrgan-ncnn-vulkan.exe if installed; otherwise Pillow LANCZOS + gentle UnsharpMask.
    """
    h, w = rgba.shape[:2]
    # Premultiply/bleed RGB into transparent pixels so LANCZOS/UnsharpMask never pulls dark halo at alpha edge
    rgb_arr = rgba[..., :3].copy()
    alpha_arr = rgba[..., 3].copy()
    opaque = alpha_arr > 20
    if np.any(~opaque) and np.any(opaque):
        # Fill transparent RGB pixels with nearest opaque neighbor color via distanceTransform Voronoi
        _, nearest_idx = cv2.distanceTransformWithLabels(
            (~opaque).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        # Simpler fast bleed: iterative 5px dilation of opaque colors onto transparent border
        bleed_rgb = rgb_arr.copy()
        bleed_mask = opaque.copy()
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        for _ in range(4):
            dil = cv2.dilate(bleed_rgb, kernel)
            new_area = (cv2.dilate(bleed_mask.astype(np.uint8), kernel) > 0) & (~bleed_mask)
            bleed_rgb[new_area] = dil[new_area]
            bleed_mask = bleed_mask | new_area
        # Fill remaining far transparent pixels with white so any soft halo stays clean white
        bleed_rgb[~bleed_mask] = 255
        rgb_arr = bleed_rgb

    engine_used = "pillow_lanczos_unsharp"
    pil_rgb = Image.fromarray(rgb_arr, mode="RGB")
    pil_a = Image.fromarray(alpha_arr, mode="L")

    if realesrgan_exe is not None and (target_w > w or target_h > h):
        try:
            with tempfile.TemporaryDirectory(prefix="kt_esrgan_") as tmpdir:
                in_p = Path(tmpdir) / "in.png"
                out_p = Path(tmpdir) / "out.png"
                pil_rgb.save(in_p, format="PNG")
                subprocess.run(
                    [str(realesrgan_exe), "-i", str(in_p), "-o", str(out_p), "-s", "4"],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                with Image.open(out_p) as up:
                    pil_rgb = up.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
                engine_used = f"realesrgan_ncnn_vulkan({realesrgan_exe.name})"
        except Exception:
            pil_rgb = pil_rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
            pil_rgb = pil_rgb.filter(
                ImageFilter.UnsharpMask(radius=unsharp_radius, percent=unsharp_percent, threshold=unsharp_threshold)
            )
    else:
        pil_rgb = pil_rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
        if target_w > w or target_h > h:
            pil_rgb = pil_rgb.filter(
                ImageFilter.UnsharpMask(radius=unsharp_radius, percent=unsharp_percent, threshold=unsharp_threshold)
            )

    pil_a = pil_a.resize((target_w, target_h), Image.Resampling.LANCZOS)
    out_rgba = pil_rgb.convert("RGBA")
    out_rgba.putalpha(pil_a)
    return out_rgba, engine_used


def detect_12_green_holes(
    rgba: np.ndarray,
    start_angle_cw_deg: float = 290.0,
) -> list[dict[str, float]]:
    """
    Detect 12 pure bright-green (#00FF00) circular photo slots using RGB + HSV mask,
    verify count == 12, and order clockwise starting at start_angle_cw_deg (0 = 12 o'clock).
    """
    rgb = rgba[..., :3]
    alpha = rgba[..., 3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h_ch, s_ch, v_ch = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    green_mask = (
        (alpha > 128)
        & (g > 180)
        & (r < 120)
        & (b < 120)
        & (h_ch >= 38)
        & (h_ch <= 85)
        & (s_ch >= 120)
        & (v_ch >= 140)
    ).astype(np.uint8)

    # Clean tiny stray green pixels
    green_mask = cv2.morphologyEx(
        green_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(green_mask, connectivity=8)
    raw_circles: list[dict[str, float]] = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 1000:
            continue
        circularity = area / max(1.0, math.pi * (max(bw, bh) / 2.0) ** 2)
        if circularity < 0.70:
            continue
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        rad = float(math.sqrt(area / math.pi))
        raw_circles.append({"cx": cx, "cy": cy, "r": rad, "area": float(area)})

    if len(raw_circles) != 12:
        raise RuntimeError(
            f"Expected exactly 12 bright-green circular photo slots, detected {len(raw_circles)}! "
            "Check green chroma threshold or raw artwork."
        )

    # Sort clockwise around the ring center starting from start_angle_cw_deg (0 = 12 o'clock)
    ring_cx = float(np.mean([c["cx"] for c in raw_circles]))
    ring_cy = float(np.mean([c["cy"] for c in raw_circles]))

    def clock_order_key(c: dict[str, float]) -> float:
        ang_cw_from_12 = (math.degrees(math.atan2(c["cy"] - ring_cy, c["cx"] - ring_cx)) + 90.0) % 360.0
        return (ang_cw_from_12 - start_angle_cw_deg) % 360.0

    ordered = sorted(raw_circles, key=clock_order_key)
    for idx, c in enumerate(ordered, start=1):
        c["month"] = idx
        c["angle_cw_12"] = round(
            (math.degrees(math.atan2(c["cy"] - ring_cy, c["cx"] - ring_cx)) + 90.0) % 360.0, 1
        )
    return ordered


def punch_green_holes_and_defringe(
    rgba: np.ndarray,
    circles: list[dict[str, float]],
    extra_radius_px: float = 2.0,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """
    Punch the 12 green holes to transparent alpha, strip 1-2px green anti-aliasing fringe,
    and return (cleaned_rgba, sampled_cake_cream_rgb).
    """
    out = rgba.copy()
    h, w = out.shape[:2]

    # Sample actual cake cream RGB near the center of the ring (avoiding candle/green)
    ring_cx = int(round(np.mean([c["cx"] for c in circles])))
    ring_cy = int(round(np.mean([c["cy"] for c in circles])))
    sample_patch = out[max(0, ring_cy - 260) : max(1, ring_cy - 180), max(0, ring_cx - 60) : min(w, ring_cx + 60), :3]
    cream_pixels = sample_patch[(sample_patch[..., 0] > 235) & (sample_patch[..., 1] > 230) & (sample_patch[..., 2] > 220)]
    if len(cream_pixels) > 50:
        med = np.median(cream_pixels, axis=0).astype(int)
        cream_rgb = (int(med[0]), int(med[1]), int(med[2]))
    else:
        cream_rgb = (250, 245, 237)

    yy, xx = np.ogrid[:h, :w]
    for c in circles:
        cx, cy, r = c["cx"], c["cy"], c["r"]
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2

        # 1. Punch clean transparent hole (r + extra_radius_px removes the 1-2px green AA rim)
        hole_mask = dist2 <= (r + extra_radius_px) ** 2
        out[hole_mask, 3] = 0
        out[hole_mask, 0] = cream_rgb[0]
        out[hole_mask, 1] = cream_rgb[1]
        out[hole_mask, 2] = cream_rgb[2]

        # 2. Neutralize any faint residual green tint in the immediate 2px outer ring
        fringe_ring = (dist2 > (r + extra_radius_px) ** 2) & (dist2 <= (r + extra_radius_px + 3.0) ** 2)
        g_dom = fringe_ring & (out[..., 1].astype(int) > np.maximum(out[..., 0], out[..., 2]).astype(int) + 12)
        out[g_dom, 0] = cream_rgb[0]
        out[g_dom, 1] = cream_rgb[1]
        out[g_dom, 2] = cream_rgb[2]

    return out, cream_rgb


def detect_bottom_nickname_box(rgba: np.ndarray) -> dict[str, float]:
    """Detect the inner bounds of the bottom sky-blue rounded-pill nickname box in raw pixels."""
    h, w = rgba.shape[:2]
    y_start = int(h * 0.84)
    y_end = int(h * 0.98)
    sub = rgba[y_start:y_end, :, :]
    sr, sg, sb, sa = sub[..., 0], sub[..., 1], sub[..., 2], sub[..., 3]

    # Sky-blue outline stroke: blue clearly higher than red, mid-high brightness
    blue_outline = (
        (sb.astype(int) - sr.astype(int) > 35)
        & (sb > 155)
        & (sr < 190)
        & (sa > 128)
    ).astype(np.uint8)

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(blue_outline, connectivity=8)
    candidates: list[tuple[float, int, int, int, int]] = []
    for i in range(1, n_lbl):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP]) + y_start
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        # Pill box characteristics: centered horizontally, moderate width (12%..45% of canvas), hollow outline
        if not (w * 0.12 <= bw <= w * 0.45 and h * 0.03 <= bh <= h * 0.12):
            continue
        fill_ratio = area / max(1.0, bw * bh)
        if fill_ratio > 0.45:
            continue
        center_dist = abs((bx + bw / 2.0) - (w / 2.0)) / w
        if center_dist > 0.15:
            continue
        candidates.append((center_dist, bx, by, bw, bh))

    if not candidates:
        raise RuntimeError("Could not detect bottom sky-blue nickname box on main artwork.")

    candidates.sort(key=lambda item: item[0])
    _, bx, by, bw, bh = candidates[0]

    # Estimate stroke thickness (~8-12px in raw image) and inset to clean interior writing box
    inset_x = max(12.0, bw * 0.06)
    inset_y = max(10.0, bh * 0.12)
    return {
        "outer_x": float(bx),
        "outer_y": float(by),
        "outer_w": float(bw),
        "outer_h": float(bh),
        "inner_x": float(bx + inset_x),
        "inner_y": float(by + inset_y),
        "inner_w": float(bw - 2.0 * inset_x),
        "inner_h": float(bh - 2.0 * inset_y),
    }


def points_to_smooth_closed_bezier_d(points_mm: np.ndarray, tension: float = 0.16) -> str:
    """Convert an ordered loop of (x_mm, y_mm) vertices into a smooth closed SVG cubic Bezier path without corner loops."""
    raw = np.asarray(points_mm, dtype=np.float64)
    # Remove near-duplicate vertices (< 2.5mm apart) to prevent Bezier handle loops at sharp corners
    filtered: list[np.ndarray] = [raw[0]]
    for pt in raw[1:]:
        if float(np.linalg.norm(pt - filtered[-1])) >= 2.5:
            filtered.append(pt)
    if len(filtered) > 3 and float(np.linalg.norm(filtered[-1] - filtered[0])) < 2.5:
        filtered.pop()
    pts = np.asarray(filtered, dtype=np.float64)
    n = len(pts)
    if n < 3:
        raise ValueError("Contour has fewer than 3 vertices.")

    parts = [f"M {pts[0, 0]:.2f} {pts[0, 1]:.2f}"]
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]

        seg_len = float(np.linalg.norm(p2 - p1))
        # Dampen tension at sharp corners (< 115 deg) so standee base corners stay crisp with ZERO loops
        v_in1 = p1 - p0
        v_out1 = p2 - p1
        n1 = float(np.linalg.norm(v_in1) * np.linalg.norm(v_out1))
        cos1 = float(np.dot(v_in1, v_out1) / n1) if n1 > 1e-6 else 1.0
        t1 = 0.0 if cos1 < 0.35 else tension

        v_in2 = p2 - p1
        v_out2 = p3 - p2
        n2 = float(np.linalg.norm(v_in2) * np.linalg.norm(v_out2))
        cos2 = float(np.dot(v_in2, v_out2) / n2) if n2 > 1e-6 else 1.0
        t2 = 0.0 if cos2 < 0.35 else tension

        h1 = (p2 - p0) * t1
        h2 = (p3 - p1) * t2
        max_h = seg_len * 0.33
        if float(np.linalg.norm(h1)) > max_h and float(np.linalg.norm(h1)) > 1e-6:
            h1 = h1 * (max_h / float(np.linalg.norm(h1)))
        if float(np.linalg.norm(h2)) > max_h and float(np.linalg.norm(h2)) > 1e-6:
            h2 = h2 * (max_h / float(np.linalg.norm(h2)))

        c1 = p1 + h1
        c2 = p2 - h2
        parts.append(
            f"C {c1[0]:.2f} {c1[1]:.2f} {c2[0]:.2f} {c2[1]:.2f} {p2[0]:.2f} {p2[1]:.2f}"
        )
    parts.append("Z")
    return " ".join(parts)


def generate_smooth_cutline_path(
    canvas_alpha_mask: np.ndarray,
    canvas_w_mm: float,
    canvas_h_mm: float,
    cut_offset_mm: float,
    close_bridge_mm: float,
    bleed_margin_mm: float = 2.0,
    pre_close_rx_mm: float = 0.0,
    pre_close_ry_mm: float = 0.0,
) -> tuple[str, dict[str, float]]:
    """
    Generate a single smooth closed die-cut SVG path in mm coordinates:
      1) Resize alpha mask to 2 px/mm working grid
      2) Optional pre-offset elliptical closing to smoothly fill deep U-shaped ribbon/tine
         concavities WITHOUT expanding convex extremities or flattening top/bottom
      3) Exact Euclidean outward offset via cv2.distanceTransform (uniform round white border)
      4) Optional light post-close + Gaussian smoothing + Douglas-Peucker simplification
      5) Periodic Catmull-Rom cubic Bezier SVG path
    """
    px_per_mm = 2.0
    gw = int(round(canvas_w_mm * px_per_mm))
    gh = int(round(canvas_h_mm * px_per_mm))

    small_mask = cv2.resize(
        (canvas_alpha_mask > 20).astype(np.uint8) * 255,
        (gw, gh),
        interpolation=cv2.INTER_AREA,
    )
    fg = (small_mask > 127).astype(np.uint8)

    # Pre-offset closing fills deep U-shaped ribbon-tail/handle notches & fork-tine gaps
    # while preserving exact outer extremities before applying the uniform Euclidean offset.
    if pre_close_rx_mm > 0 and pre_close_ry_mm > 0:
        kx = max(3, int(round(pre_close_rx_mm * 2.0 * px_per_mm)) | 1)
        ky = max(3, int(round(pre_close_ry_mm * 2.0 * px_per_mm)) | 1)
        pre_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky))
        fg = (cv2.morphologyEx(fg * 255, cv2.MORPH_CLOSE, pre_kernel) > 127).astype(np.uint8)

    # Exact Euclidean distance transform outward from subject foreground -> uniform white border
    inv_fg = (1 - fg).astype(np.uint8)
    dist = cv2.distanceTransform(inv_fg, cv2.DIST_L2, 5)
    offset_mask = (dist <= cut_offset_mm * px_per_mm).astype(np.uint8) * 255

    # Light post-offset circular closing softens any remaining tight concave creases
    if close_bridge_mm > 0:
        k_diam = max(3, int(round(close_bridge_mm * 2.0 * px_per_mm)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_diam, k_diam))
        offset_mask = cv2.morphologyEx(offset_mask, cv2.MORPH_CLOSE, kernel)

    # Gentle Gaussian smooth + re-threshold eliminates sharp kinks & pixel staircasing
    sigma = max(1.5, 2.6 * px_per_mm)
    blurred = cv2.GaussianBlur(offset_mask.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    smooth_bin = (blurred >= 127.5).astype(np.uint8)

    # Keep safely inside outer canvas bleed bounds
    pad_px = max(2, int(round(bleed_margin_mm * px_per_mm)))
    smooth_bin[:pad_px, :] = 0
    smooth_bin[-pad_px:, :] = 0
    smooth_bin[:, :pad_px] = 0
    smooth_bin[:, -pad_px:] = 0

    contours, _ = cv2.findContours(smooth_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError("No external contour found for cutline generation.")

    largest = max(contours, key=cv2.contourArea)
    # Simplify contour with gentle epsilon (1.2 mm) so Bezier curve stays silky smooth without jagged nodes
    epsilon = 1.2 * px_per_mm
    approx = cv2.approxPolyDP(largest, epsilon=epsilon, closed=True)
    pts_mm = approx.reshape(-1, 2).astype(np.float64) / px_per_mm

    # Clamp to safe bleed bounds
    pts_mm[:, 0] = np.clip(pts_mm[:, 0], bleed_margin_mm, canvas_w_mm - bleed_margin_mm)
    pts_mm[:, 1] = np.clip(pts_mm[:, 1], bleed_margin_mm, canvas_h_mm - bleed_margin_mm)

    path_d = points_to_smooth_closed_bezier_d(pts_mm, tension=0.18)
    stats = {
        "anchor_nodes": int(len(pts_mm)),
        "bbox_x0_mm": round(float(pts_mm[:, 0].min()), 2),
        "bbox_y0_mm": round(float(pts_mm[:, 1].min()), 2),
        "bbox_x1_mm": round(float(pts_mm[:, 0].max()), 2),
        "bbox_y1_mm": round(float(pts_mm[:, 1].max()), 2),
        "bbox_w_mm": round(float(pts_mm[:, 0].max() - pts_mm[:, 0].min()), 2),
        "bbox_h_mm": round(float(pts_mm[:, 1].max() - pts_mm[:, 1].min()), 2),
    }
    return path_d, stats


def build_main_master_svg(
    canvas_w_mm: float,
    canvas_h_mm: float,
    artwork_filename: str,
    slots_mm: list[dict[str, Any]],
    nickname_box_mm: dict[str, float],
    default_nickname: str,
    cutline_d: str,
) -> bytes:
    """Create Figma-compatible layered master SVG for YS-01 main board."""
    nsmap = {None: SVG_NS, "xlink": XLINK_NS}
    svg = etree.Element(
        f"{{{SVG_NS}}}svg",
        nsmap=nsmap,
        width=f"{canvas_w_mm:g}mm",
        height=f"{canvas_h_mm:g}mm",
        viewBox=f"0 0 {canvas_w_mm:g} {canvas_h_mm:g}",
    )
    title = etree.SubElement(svg, f"{{{SVG_NS}}}title")
    title.text = f"YS-01 Main Board Real Master Template ({canvas_w_mm:g}x{canvas_h_mm:g}mm, 1 unit = 1 mm)"

    defs = etree.SubElement(svg, f"{{{SVG_NS}}}defs")
    for s in slots_mm:
        cp = etree.SubElement(defs, f"{{{SVG_NS}}}clipPath", id=s["clip_id"])
        # Clip slightly larger (+1.0mm) so photo sits seamlessly behind the punched artwork hole
        etree.SubElement(
            cp,
            f"{{{SVG_NS}}}circle",
            cx=f"{s['cx_mm']:.2f}",
            cy=f"{s['cy_mm']:.2f}",
            r=f"{s['r_mm'] + 1.0:.2f}",
        )

    # 1. Full-bleed opaque white background (for clean white die-cut safety border & zero alpha)
    g_bg = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="bg_bleed_layer")
    etree.SubElement(
        g_bg,
        f"{{{SVG_NS}}}rect",
        x="0",
        y="0",
        width=f"{canvas_w_mm:g}",
        height=f"{canvas_h_mm:g}",
        fill="#FFFFFF",
    )

    # 2. 12-Month Photo Slots Layer (sits BEHIND punched artwork layer for razor-sharp seam)
    g_slots = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="photo_slots_layer")
    for s in slots_mm:
        r_clip = s["r_mm"] + 1.2
        img_el = etree.SubElement(
            g_slots,
            f"{{{SVG_NS}}}image",
            id=s["image_id"],
            x=f"{s['cx_mm'] - r_clip:.2f}",
            y=f"{s['cy_mm'] - r_clip:.2f}",
            width=f"{r_clip * 2.0:.2f}",
            height=f"{r_clip * 2.0:.2f}",
            preserveAspectRatio="xMidYMid slice",
        )
        img_el.set("clip-path", f"url(#{s['clip_id']})")
        img_el.set("href", "")

    # 3. Real High-Res Punched Artwork Layer
    g_art = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="artwork_layer")
    art_el = etree.SubElement(
        g_art,
        f"{{{SVG_NS}}}image",
        id="master_artwork_image",
        x="0",
        y="0",
        width=f"{canvas_w_mm:g}",
        height=f"{canvas_h_mm:g}",
        preserveAspectRatio="none",
    )
    art_el.set("href", artwork_filename)
    art_el.set(f"{{{XLINK_NS}}}href", artwork_filename)

    # 4. Editable Nickname Text Layer (centered in detected sky-blue pill box)
    g_txt = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="text_layer")
    cx_nick = nickname_box_mm["x"] + nickname_box_mm["w"] / 2.0
    cy_nick = nickname_box_mm["y"] + nickname_box_mm["h"] / 2.0
    base_fs = round(nickname_box_mm["h"] * 0.62, 1)

    nick_el = etree.SubElement(
        g_txt,
        f"{{{SVG_NS}}}text",
        id="nickname_text",
        x=f"{cx_nick:.2f}",
        y=f"{cy_nick:.2f}",
        fill="#2F6DA3",
    )
    nick_el.set("text-anchor", "middle")
    nick_el.set("dominant-baseline", "central")
    nick_el.set("font-size", f"{base_fs:g}")
    nick_el.set("font-weight", "700")
    nick_el.set("letter-spacing", "6")
    nick_el.text = default_nickname

    sub_el = etree.SubElement(
        g_txt,
        f"{{{SVG_NS}}}text",
        id="subtitle_text",
        x=f"{cx_nick:.2f}",
        y=f"{nickname_box_mm['y'] + nickname_box_mm['h'] + 24:.2f}",
        fill="#6B9AC4",
    )
    sub_el.set("text-anchor", "middle")
    sub_el.set("font-size", "26")
    sub_el.set("font-weight", "500")
    sub_el.text = ""

    # 5. Standalone 1:1 Closed Vector Die-Cut Contour Layer
    g_cut = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="cutline_contour")
    cut_el = etree.SubElement(
        g_cut,
        f"{{{SVG_NS}}}path",
        id="cutline_path",
        d=cutline_d,
        fill="none",
        stroke="#FF00FF",
    )
    cut_el.set("stroke-width", "0.25pt")

    return etree.tostring(svg, xml_declaration=True, encoding="utf-8", pretty_print=True)


def build_side_master_svg(
    piece_title: str,
    canvas_w_mm: float,
    canvas_h_mm: float,
    artwork_filename: str,
    cutline_d: str,
) -> bytes:
    """Create Figma-compatible layered master SVG for left_spoon or right_fork."""
    nsmap = {None: SVG_NS, "xlink": XLINK_NS}
    svg = etree.Element(
        f"{{{SVG_NS}}}svg",
        nsmap=nsmap,
        width=f"{canvas_w_mm:g}mm",
        height=f"{canvas_h_mm:g}mm",
        viewBox=f"0 0 {canvas_w_mm:g} {canvas_h_mm:g}",
    )
    title = etree.SubElement(svg, f"{{{SVG_NS}}}title")
    title.text = f"{piece_title} ({canvas_w_mm:g}x{canvas_h_mm:g}mm, 1 unit = 1 mm)"

    g_bg = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="bg_bleed_layer")
    etree.SubElement(
        g_bg,
        f"{{{SVG_NS}}}rect",
        x="0",
        y="0",
        width=f"{canvas_w_mm:g}",
        height=f"{canvas_h_mm:g}",
        fill="#FFFFFF",
    )

    g_art = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="artwork_layer")
    art_el = etree.SubElement(
        g_art,
        f"{{{SVG_NS}}}image",
        id="master_artwork_image",
        x="0",
        y="0",
        width=f"{canvas_w_mm:g}",
        height=f"{canvas_h_mm:g}",
        preserveAspectRatio="none",
    )
    art_el.set("href", artwork_filename)
    art_el.set(f"{{{XLINK_NS}}}href", artwork_filename)

    g_cut = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="cutline_contour")
    cut_el = etree.SubElement(
        g_cut,
        f"{{{SVG_NS}}}path",
        id="cutline_path",
        d=cutline_d,
        fill="none",
        stroke="#FF00FF",
    )
    cut_el.set("stroke-width", "0.25pt")

    return etree.tostring(svg, xml_declaration=True, encoding="utf-8", pretty_print=True)


def build_rect_main_master_svg(
    piece_title: str,
    canvas_w_mm: float,
    canvas_h_mm: float,
    bleed_mm: float,
    artwork_filename: str,
) -> bytes:
    """Create layered master SVG for a full-bleed rectangular main board with standard trim cutline."""
    nsmap = {None: SVG_NS, "xlink": XLINK_NS}
    svg = etree.Element(
        f"{{{SVG_NS}}}svg",
        nsmap=nsmap,
        width=f"{canvas_w_mm:g}mm",
        height=f"{canvas_h_mm:g}mm",
        viewBox=f"0 0 {canvas_w_mm:g} {canvas_h_mm:g}",
    )
    title = etree.SubElement(svg, f"{{{SVG_NS}}}title")
    title.text = f"{piece_title} ({canvas_w_mm:g}x{canvas_h_mm:g}mm, rect trim cutline)"

    g_bg = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="bg_bleed_layer")
    etree.SubElement(
        g_bg,
        f"{{{SVG_NS}}}rect",
        x="0",
        y="0",
        width=f"{canvas_w_mm:g}",
        height=f"{canvas_h_mm:g}",
        fill="#FFFFFF",
    )

    g_art = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="artwork_layer")
    art_el = etree.SubElement(
        g_art,
        f"{{{SVG_NS}}}image",
        id="master_artwork_image",
        x="0",
        y="0",
        width=f"{canvas_w_mm:g}",
        height=f"{canvas_h_mm:g}",
        preserveAspectRatio="none",
    )
    art_el.set("href", artwork_filename)
    art_el.set(f"{{{XLINK_NS}}}href", artwork_filename)

    x0, y0 = bleed_mm, bleed_mm
    x1, y1 = canvas_w_mm - bleed_mm, canvas_h_mm - bleed_mm
    rect_d = f"M {x0:g} {y0:g} L {x1:g} {y0:g} L {x1:g} {y1:g} L {x0:g} {y1:g} Z"
    g_cut = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="cutline_contour")
    cut_el = etree.SubElement(
        g_cut,
        f"{{{SVG_NS}}}path",
        id="cutline_path",
        d=rect_d,
        fill="none",
        stroke="#FF00FF",
    )
    cut_el.set("stroke-width", "0.25pt")
    return etree.tostring(svg, xml_declaration=True, encoding="utf-8", pretty_print=True)


def split_standees_sheet_and_clean_guides(
    sheet_path: Path,
    white_tol: int = 12,
) -> list[dict[str, Any]]:
    """
    Split a white-background standees sheet into 3 independent RGBA components:
      1) Leftmost large piece (left apple)
      2) Top small piece (top apple slice)
      3) Rightmost tall stacked piece (right 6-slice apple collage with lettering)
    Removes any thin outer neutral-grey mockup hairline from the print raster while
    preserving the exact outer contour mask for 1:1 vector cutline extraction.
    """
    with Image.open(sheet_path) as im:
        rgb = np.asarray(im.convert("RGB")).copy()
    h, w = rgb.shape[:2]

    white = (
        (rgb[..., 0] >= 255 - white_tol)
        & (rgb[..., 1] >= 255 - white_tol)
        & (rgb[..., 2] >= 255 - white_tol)
    ).astype(np.uint8)
    work = white.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if work[sy, sx] == 1:
            cv2.floodFill(work, ff_mask, (sx, sy), 2)
    fg = (work != 2).astype(np.uint8)

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)
    min_area = max(10000, int(h * w * 0.01))
    comps: list[dict[str, Any]] = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x0 = int(stats[i, cv2.CC_STAT_LEFT])
        y0 = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        comps.append({"label_id": i, "x0": x0, "y0": y0, "bw": bw, "bh": bh, "area": area, "cx": cx, "cy": cy})

    if len(comps) != 3:
        raise RuntimeError(
            f"Expected exactly 3 standee components on {sheet_path.name}, found {len(comps)}."
        )

    # Sort left-to-right by x0: [0]=left large apple, [1]=top small slice, [2]=right 6-slice stack
    comps.sort(key=lambda c: c["x0"])

    results: list[dict[str, Any]] = []
    for comp in comps:
        lid = comp["label_id"]
        x0, y0, bw, bh = comp["x0"], comp["y0"], comp["bw"], comp["bh"]
        pad = 8
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(w, x0 + bw + pad), min(h, y0 + bh + pad)

        sub_rgb = rgb[ry0:ry1, rx0:rx1].copy()
        sub_mask = (labels[ry0:ry1, rx0:rx1] == lid).astype(np.uint8)
        # Fill any tiny interior white holes inside the component silhouette
        contours, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled_mask = np.zeros_like(sub_mask)
        cv2.drawContours(filled_mask, contours, -1, 1, thickness=cv2.FILLED)

        # Erase ONLY the thin outer neutral-grey mockup hairline (within outermost 6px border band)
        # so the print raster has a spotless pure-white safety border while red/watercolor art stays 100% intact.
        eroded = cv2.erode(filled_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        border_band = (filled_mask == 1) & (eroded == 0)
        r_ch = sub_rgb[..., 0].astype(np.int16)
        g_ch = sub_rgb[..., 1].astype(np.int16)
        b_ch = sub_rgb[..., 2].astype(np.int16)
        max_diff = np.maximum(np.abs(r_ch - g_ch), np.maximum(np.abs(g_ch - b_ch), np.abs(r_ch - b_ch)))
        grey_guide = border_band & (max_diff <= 18) & (np.minimum(r_ch, np.minimum(g_ch, b_ch)) < 245)
        sub_rgb[grey_guide] = 255
        # Outside filled mask is pure white transparent
        sub_rgb[filled_mask == 0] = 255

        sub_rgba = np.dstack([sub_rgb, (filled_mask * 255).astype(np.uint8)])
        # Tight-crop to exact filled mask
        ys, xs = np.where(filled_mask > 0)
        tx0, tx1 = int(xs.min()), int(xs.max()) + 1
        ty0, ty1 = int(ys.min()), int(ys.max()) + 1
        results.append(
            {
                "rgba": sub_rgba[ty0:ty1, tx0:tx1].copy(),
                "tight_w": tx1 - tx0,
                "tight_h": ty1 - ty0,
                "sheet_bbox": [x0, y0, bw, bh],
            }
        )
    return results


def ingest_fixed_sheet_sku(
    project_root: Path,
    sku: str,
    defaults_path: Path,
    defaults: dict[str, Any],
    raw_dir: Path,
    master_dir: Path,
    dpi: int,
    bleed_mm: float,
    tools: dict[str, Path | None],
) -> None:
    """Ingest a fixed ready-to-print SKU composed of main_board_raw + 3-piece standees_sheet_raw."""
    slug = sku.replace("-", "").lower()

    main_raw = next(
        (raw_dir / f"main_board_raw{ext}" for ext in (".jpg", ".jpeg", ".png") if (raw_dir / f"main_board_raw{ext}").exists()),
        None,
    )
    sheet_raw = next(
        (raw_dir / f"standees_sheet_raw{ext}" for ext in (".jpg", ".jpeg", ".png") if (raw_dir / f"standees_sheet_raw{ext}").exists()),
        None,
    )
    if main_raw is None or sheet_raw is None:
        raise FileNotFoundError(f"Expected main_board_raw.* and standees_sheet_raw.* in {raw_dir}")

    ingest_report: dict[str, Any] = {
        "sku": sku,
        "mode": "fixed_backdrop_plus_3_standees_sheet",
        "ingested_at": dt.datetime.now().isoformat(timespec="seconds"),
        "dpi": dpi,
        "external_tools": {k: (str(v) if v else None) for k, v in tools.items()},
        "pieces": {},
    }

    pieces_cfg: dict[str, Any] = {}

    # 1. Main rectangular backdrop (3:4 -> 1500x2000mm trim + 10mm bleed = 1520x2020mm)
    with Image.open(main_raw) as m_im:
        mw, mh = m_im.size
        m_rgb = ImageOps.exif_transpose(m_im).convert("RGB")
        # Maintain natural aspect ratio (for 3:4 -> 1500x2000mm)
        trim_h_mm = 2000.0
        trim_w_mm = round(trim_h_mm * (mw / mh) / 10.0) * 10.0  # 1500.0 mm for 3:4
        canvas_w_mm = trim_w_mm + 2.0 * bleed_mm
        canvas_h_mm = trim_h_mm + 2.0 * bleed_mm
        target_w_px = mm_to_px(canvas_w_mm, dpi)
        target_h_px = mm_to_px(canvas_h_mm, dpi)

        fitted = ImageOps.fit(m_rgb, (target_w_px, target_h_px), method=Image.Resampling.LANCZOS)
        if target_w_px > mw or target_h_px > mh:
            fitted = fitted.filter(ImageFilter.UnsharpMask(radius=1.3, percent=75, threshold=3))

        main_art_name = f"{slug}_main_artwork.png"
        fitted.save(master_dir / main_art_name, format="PNG", dpi=(dpi, dpi), optimize=True)

    main_tpl_name = f"{slug}_main_template.svg"
    main_svg = build_rect_main_master_svg(
        piece_title=f"{sku} Main Backdrop Board",
        canvas_w_mm=canvas_w_mm,
        canvas_h_mm=canvas_h_mm,
        bleed_mm=bleed_mm,
        artwork_filename=main_art_name,
    )
    (master_dir / main_tpl_name).write_bytes(main_svg)

    pieces_cfg["main_board"] = {
        "label": "圣诞平安果主背景板（矩形裁切）",
        "template_file": main_tpl_name,
        "trim_width_mm": trim_w_mm,
        "trim_height_mm": trim_h_mm,
        "bleed_mm": bleed_mm,
        "canvas_width_mm": canvas_w_mm,
        "canvas_height_mm": canvas_h_mm,
        "cutline_layer_id": "cutline_contour",
        "cutline_type": "rectangle",
        "cut_offset_mm": 0.0,
        "photo_slots": [],
    }
    ingest_report["pieces"]["main_board"] = {
        "raw_file": main_raw.name,
        "raw_size_px": [mw, mh],
        "trim_mm": [trim_w_mm, trim_h_mm],
        "canvas_mm": [canvas_w_mm, canvas_h_mm],
        "canvas_px": [target_w_px, target_h_px],
        "cutline_type": "rectangle",
        "upscale_engine": "pillow_lanczos_unsharp",
    }
    print(
        f"[INGEST] main_board (rect): raw={mw}x{mh}px -> trim={trim_w_mm:g}x{trim_h_mm:g}mm | "
        f"canvas={canvas_w_mm:g}x{canvas_h_mm:g}mm ({target_w_px}x{target_h_px}px @ {dpi}DPI)"
    )

    # 2. Split 3-piece standees sheet and build individual 100 DPI masters + 1:1 closed vector cutlines
    split_items = split_standees_sheet_and_clean_guides(sheet_raw, white_tol=12)
    standee_specs = [
        ("standee_left_apple", "左侧大苹果立牌", 720.0),
        ("standee_top_slice", "顶部小苹果瓣立牌", 320.0),
        ("standee_right_stack", "右侧六片叠拼立牌（含聖誕節）", 960.0),
    ]

    for (pkey, label, target_art_h_mm), item in zip(standee_specs, split_items):
        rgba = item["rgba"]
        sw, sh = item["tight_w"], item["tight_h"]

        # Strictly proportional scaling (zero horizontal stretch)
        art_h_mm = target_art_h_mm
        art_w_mm = art_h_mm * (sw / sh)
        # Round trim box cleanly to nearest 20mm with >= 20mm breathing room around the silhouette
        trim_w_mm = float(math.ceil((art_w_mm + 40.0) / 20.0) * 20)
        trim_h_mm = float(math.ceil((art_h_mm + 40.0) / 20.0) * 20)
        c_w_mm = trim_w_mm + 2.0 * bleed_mm
        c_h_mm = trim_h_mm + 2.0 * bleed_mm

        t_w_px = mm_to_px(c_w_mm, dpi)
        t_h_px = mm_to_px(c_h_mm, dpi)
        p_w_px = mm_to_px(art_w_mm, dpi)
        p_h_px = mm_to_px(art_h_mm, dpi)
        ox_px = (t_w_px - p_w_px) // 2
        oy_px = (t_h_px - p_h_px) // 2

        up_img, up_engine = upscale_rgba_clean(rgba, p_w_px, p_h_px, realesrgan_exe=tools["realesrgan"])
        canvas_img = Image.new("RGBA", (t_w_px, t_h_px), (255, 255, 255, 0))
        canvas_img.paste(up_img, (ox_px, oy_px))

        # The raw sheet silhouette ALREADY includes ~6-8mm white border around watercolor & 聖誕節;
        # apply a gentle +1.5mm smooth contour pass so cutline hugs cleanly with zero jagged edges.
        alpha_mask = np.asarray(canvas_img)[..., 3]
        cut_d, cut_stats = generate_smooth_cutline_path(
            canvas_alpha_mask=alpha_mask,
            canvas_w_mm=c_w_mm,
            canvas_h_mm=c_h_mm,
            cut_offset_mm=1.5,
            close_bridge_mm=6.0,
            bleed_margin_mm=bleed_mm,
            pre_close_rx_mm=8.0,
            pre_close_ry_mm=8.0,
        )

        art_name = f"{slug}_{pkey}_artwork.png"
        tpl_name = f"{slug}_{pkey}_template.svg"
        canvas_img.save(master_dir / art_name, format="PNG", dpi=(dpi, dpi), optimize=True)
        svg_bytes = build_side_master_svg(
            piece_title=f"{sku} {pkey}",
            canvas_w_mm=c_w_mm,
            canvas_h_mm=c_h_mm,
            artwork_filename=art_name,
            cutline_d=cut_d,
        )
        (master_dir / tpl_name).write_bytes(svg_bytes)

        pieces_cfg[pkey] = {
            "label": label,
            "template_file": tpl_name,
            "trim_width_mm": trim_w_mm,
            "trim_height_mm": trim_h_mm,
            "bleed_mm": bleed_mm,
            "canvas_width_mm": c_w_mm,
            "canvas_height_mm": c_h_mm,
            "cutline_layer_id": "cutline_contour",
            "cutline_type": "die_cut",
            "cut_offset_mm": 6.0,
            "artwork_placed_mm": [round(art_w_mm, 2), round(art_h_mm, 2)],
            "cutline_outer_bbox_mm": [cut_stats["bbox_w_mm"], cut_stats["bbox_h_mm"]],
            "photo_slots": [],
        }
        ingest_report["pieces"][pkey] = {
            "raw_sheet": sheet_raw.name,
            "sheet_bbox_px": item["sheet_bbox"],
            "tight_crop_px": [sw, sh],
            "artwork_placed_mm": [round(art_w_mm, 2), round(art_h_mm, 2)],
            "trim_mm": [trim_w_mm, trim_h_mm],
            "canvas_mm": [c_w_mm, c_h_mm],
            "canvas_px": [t_w_px, t_h_px],
            "cutline_stats": cut_stats,
            "upscale_engine": up_engine,
        }
        print(
            f"[INGEST] {pkey}: tight={sw}x{sh}px -> art={art_w_mm:.1f}x{art_h_mm:.1f}mm | "
            f"cut_bbox={cut_stats['bbox_w_mm']:.1f}x{cut_stats['bbox_h_mm']:.1f}mm | "
            f"canvas={c_w_mm:g}x{c_h_mm:g}mm ({t_w_px}x{t_h_px}px) | nodes={cut_stats['anchor_nodes']}"
        )

    # Update defaults config cleanly for fixed ready-to-print 4-piece set
    defaults["delivery_mode"] = "A_FIXED_PRINT_PACK_ONLY"
    defaults["has_dynamic_text"] = False
    defaults["has_photo_slots"] = False
    defaults["pieces"] = pieces_cfg
    frags = set(defaults["delivery_security"].get("forbidden_name_fragments", []))
    frags.update(["00_raw_ingest", "01_ref", "02_master", "qa_visual", "artwork", "raw", "template", "master", "manifest"])
    defaults["delivery_security"]["forbidden_name_fragments"] = sorted(frags)

    save_json(defaults_path, defaults)
    save_json(master_dir / "ingest_manifest.json", ingest_report)
    print(f"[DONE] Updated {defaults_path} (4 fixed pieces, 0 photo slots, 0 dynamic text)")
    print(f"[DONE] Real master artworks & layered templates written to {master_dir}")


def split_4piece_toast_sheet(
    sheet_path: Path,
    white_tol: int = 12,
) -> list[dict[str, Any]]:
    """
    Split a pure-white 4-piece sheet (e.g. ys03_sheet_raw.jpg) into 4 strictly disconnected
    RGBA components ordered left-to-right:
      0: standee_spoon, 1: main_toast, 2: standee_jam_jar, 3: standee_fork
    Erases ONLY the outermost thin grey mockup hairline while keeping artwork & white border clean.
    """
    with Image.open(sheet_path) as im:
        rgb = np.asarray(im.convert("RGB")).copy()
    h, w = rgb.shape[:2]

    white = (
        (rgb[..., 0] >= 255 - white_tol)
        & (rgb[..., 1] >= 255 - white_tol)
        & (rgb[..., 2] >= 255 - white_tol)
    ).astype(np.uint8)
    work = white.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if work[sy, sx] == 1:
            cv2.floodFill(work, ff_mask, (sx, sy), 2)
    fg = (work != 2).astype(np.uint8)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    min_area = max(10000, int(h * w * 0.01))
    comps: list[dict[str, Any]] = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x0 = int(stats[i, cv2.CC_STAT_LEFT])
        y0 = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        comps.append({"label_id": i, "x0": x0, "y0": y0, "bw": bw, "bh": bh, "area": area})

    if len(comps) != 4:
        raise RuntimeError(
            f"Expected exactly 4 disconnected pieces on {sheet_path.name} (tol={white_tol}), found {len(comps)}."
        )

    comps.sort(key=lambda c: c["x0"])

    results: list[dict[str, Any]] = []
    for comp in comps:
        lid = comp["label_id"]
        x0, y0, bw, bh = comp["x0"], comp["y0"], comp["bw"], comp["bh"]
        pad = 8
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(w, x0 + bw + pad), min(h, y0 + bh + pad)

        sub_rgb = rgb[ry0:ry1, rx0:rx1].copy()
        sub_mask = (labels[ry0:ry1, rx0:rx1] == lid).astype(np.uint8)
        contours, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled_mask = np.zeros_like(sub_mask)
        cv2.drawContours(filled_mask, contours, -1, 1, thickness=cv2.FILLED)

        # Erase ONLY the outermost neutral-grey mockup hairline (6px perimeter band)
        # plus any neutral-grey mockup guide hairlines inside narrow upper fork-tine gaps
        eroded = cv2.erode(filled_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        border_band = (filled_mask == 1) & (eroded == 0)
        r_ch = sub_rgb[..., 0].astype(np.int16)
        g_ch = sub_rgb[..., 1].astype(np.int16)
        b_ch = sub_rgb[..., 2].astype(np.int16)
        max_diff = np.maximum(np.abs(r_ch - g_ch), np.maximum(np.abs(g_ch - b_ch), np.abs(r_ch - b_ch)))
        grey_guide = border_band & (max_diff <= 18) & (np.minimum(r_ch, np.minimum(g_ch, b_ch)) < 245)
        sub_rgb[grey_guide] = 255

        # On narrow tall spoon/fork standees (aspect < 0.35), also clear neutral-grey mockup guide strokes
        # inside white pockets between fork tines & under ribbon tails (wood is warm brown R-B>30, ribbon is red/blue)
        if bw / max(1, bh) < 0.35:
            neutral_inner = (filled_mask == 1) & (max_diff <= 14) & (np.minimum(r_ch, np.minimum(g_ch, b_ch)) < 235)
            # Keep handle bottom hole border untouched (only clear upper 70% where tines/ribbons live)
            sh_sub = sub_rgb.shape[0]
            neutral_inner[int(sh_sub * 0.72) :, :] = False
            sub_rgb[neutral_inner] = 255

        sub_rgb[filled_mask == 0] = 255

        sub_rgba = np.dstack([sub_rgb, (filled_mask * 255).astype(np.uint8)])
        ys, xs = np.where(filled_mask > 0)
        tx0, tx1 = int(xs.min()), int(xs.max()) + 1
        ty0, ty1 = int(ys.min()), int(ys.max()) + 1
        results.append(
            {
                "rgba": sub_rgba[ty0:ty1, tx0:tx1].copy(),
                "tight_w": tx1 - tx0,
                "tight_h": ty1 - ty0,
                "sheet_bbox": [x0, y0, bw, bh],
            }
        )
    return results


def clean_toast_age_placeholder_and_detect_slots(toast_rgba: np.ndarray) -> tuple[np.ndarray, list[dict[str, float]], dict[str, float]]:
    """
    On main_toast:
      1) Detect 5 scalloped circular cream photo frames + 1 top-center 'PLACE AGE HERE' dashed circle
      2) Smoothly clean the dashed circle & 'PLACE AGE HERE' text back into natural warm toasted bread color
      3) Return (cleaned_rgba, 5 photo_slots in local px, age_box in local px)
    """
    out = toast_rgba.copy()
    rgb = out[..., :3]
    th, tw = rgb.shape[:2]

    cream = ((rgb[..., 0] >= 235) & (rgb[..., 1] >= 228) & (rgb[..., 2] >= 198)).astype(np.uint8)
    cream_open = cv2.morphologyEx(cream, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    nc, _, cstats, ccent = cv2.connectedComponentsWithStats(cream_open, connectivity=8)

    cands: list[dict[str, float]] = []
    for i in range(1, nc):
        area = int(cstats[i, cv2.CC_STAT_AREA])
        bw = int(cstats[i, cv2.CC_STAT_WIDTH])
        bh = int(cstats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(ccent[i][0]), float(ccent[i][1])
        if area > 8000 and bw < 320 and bh < 320:
            cands.append({"cx": cx, "cy": cy, "r": float(math.sqrt(area / math.pi)), "area": float(area)})

    if len(cands) != 6:
        raise RuntimeError(f"Expected 6 circular regions on main_toast (5 photo slots + 1 age circle), found {len(cands)}.")

    # Top-center largest area circle is the 'PLACE AGE HERE' placeholder
    age_cand = max(cands, key=lambda c: c["area"])
    photo_cands = [c for c in cands if c is not age_cand]
    # Deterministic reading order: top-left, top-right, center, bottom-left, bottom-right
    photo_cands.sort(key=lambda c: (round(c["cy"] / 120.0), c["cx"]))

    # Clean 'PLACE AGE HERE' dashed circle & text smoothly using surrounding toasted bread texture
    yy, xx = np.mgrid[:th, :tw].astype(np.float32)
    acx, acy = 485.0, 333.0  # refined from dashed ring center; keep close to detected centroid
    if abs(age_cand["cx"] - acx) > 35 or abs(age_cand["cy"] - acy) > 35:
        acx, acy = age_cand["cx"], age_cand["cy"]
    dist = np.sqrt((xx - acx) ** 2 + (yy - acy) ** 2)

    # Sample natural warm toasted-bread color from ring just outside the dashed circle
    sample_ring = (dist >= 122.0) & (dist <= 138.0) & (rgb[..., 0] > 215) & (rgb[..., 1] > 180)
    if np.any(sample_ring):
        bread_rgb = np.median(rgb[sample_ring], axis=0).astype(np.float32)
    else:
        bread_rgb = np.array([252.0, 235.0, 197.0], dtype=np.float32)

    # First inpaint the dashed stroke & text letters, then softly blend with warm toasted bread fill
    # so there is zero faint ring ghosting while preserving soft natural bread tone!
    inpaint_mask = ((dist <= 122.0) & (rgb.mean(axis=2) < 236.0)).astype(np.uint8) * 255
    inpaint_mask = cv2.dilate(inpaint_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    inpainted = cv2.inpaint(rgb, inpaint_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)

    # Softly harmonize the pale inner circle disk to surrounding warm bread color with feathered boundary
    alpha_blend = np.clip((118.0 - dist) / 18.0, 0.0, 1.0)[..., None]
    # Add tiny organic warm bread grain so the cleaned area blends seamlessly with watercolor toast
    rng = np.random.default_rng(303)
    subtle_grain = rng.normal(0.0, 2.2, size=(th, tw, 3)).astype(np.float32)
    target_fill = np.clip(bread_rgb[None, None, :] + subtle_grain, 0, 255)
    # Blend 82% warm bread + 18% smoothly blurred inpainted base inside the circle
    smooth_base = cv2.GaussianBlur(inpainted.astype(np.float32), (0, 0), sigmaX=9.0, sigmaY=9.0)
    blended_inner = target_fill * 0.78 + smooth_base * 0.22
    final_rgb = np.clip(inpainted.astype(np.float32) * (1.0 - alpha_blend) + blended_inner * alpha_blend, 0, 255).astype(np.uint8)
    out[..., :3] = final_rgb

    age_r = 104.0
    age_box = {
        "x": acx - age_r,
        "y": acy - age_r,
        "w": age_r * 2.0,
        "h": age_r * 2.0,
    }
    # Slightly expand photo slot radius by +2.5px so photo fills cleanly up to the inner golden scalloped rim
    for pc in photo_cands:
        pc["r"] = pc["r"] + 2.5
    return out, photo_cands, age_box


def clean_jam_jar_eves_and_detect_slot(jar_rgba: np.ndarray) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    """
    On standee_jam_jar:
      1) Smoothly erase the red 'Eve's' placeholder text (y=236..316, x=145..418) back to cream label
         without touching strawberry jam above (y<=219) or 'ALL NATURAL' below (y>=319)
      2) Detect the 1 scalloped circular photo frame inside the label
      3) Return (cleaned_rgba, photo_slot in local px, name_box in local px)
    """
    out = jar_rgba.copy()
    rgb = out[..., :3]
    jh, jw = rgb.shape[:2]

    # Locate 'Eve's' red letters strictly inside the label band (y: 26%..38% of jar height)
    y_min, y_max = int(round(jh * 0.27)), int(round(jh * 0.372))
    x_min, x_max = int(round(jw * 0.25)), int(round(jw * 0.78))
    roi = rgb[y_min:y_max, x_min:x_max]

    # Sample clean cream label background in the ROI
    bright_cream = roi[(roi[..., 0] > 235) & (roi[..., 1] > 228) & (roi[..., 2] > 210)]
    label_rgb = np.median(bright_cream, axis=0).astype(np.float32) if len(bright_cream) > 50 else np.array([250.0, 242.0, 224.0], dtype=np.float32)

    # Mask all non-cream pixels of "Eve's" (red letters + anti-aliased fringe)
    text_mask_roi = (
        ((roi[..., 0].astype(int) - roi[..., 2].astype(int) > 35) & (roi[..., 1] < 210))
        | (roi.mean(axis=2) < 215)
    ).astype(np.uint8) * 255
    text_mask_roi = cv2.dilate(text_mask_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    ry, rx = np.where(text_mask_roi > 0)
    if len(rx) == 0:
        raise RuntimeError("Could not locate 'Eve's' placeholder text on standee_jam_jar.")

    full_mask = np.zeros((jh, jw), dtype=np.uint8)
    full_mask[y_min:y_max, x_min:x_max] = text_mask_roi
    inpainted = cv2.inpaint(rgb, full_mask, inpaintRadius=6, flags=cv2.INPAINT_TELEA)

    # Softly harmonize inpainted glyphs with exact cream label RGB so zero pink halo remains
    soft = cv2.GaussianBlur((full_mask > 0).astype(np.float32), (0, 0), sigmaX=2.5, sigmaY=2.5)[..., None]
    cleaned_rgb = np.clip(inpainted.astype(np.float32) * (1.0 - soft * 0.85) + label_rgb[None, None, :] * (soft * 0.85), 0, 255).astype(np.uint8)
    out[..., :3] = cleaned_rgb

    # Compute exact dynamic name box centered where "Eve's" sat (generous width for Chinese/English names)
    ex0 = float(rx.min() + x_min)
    ex1 = float(rx.max() + x_min)
    ey0 = float(ry.min() + y_min)
    ey1 = float(ry.max() + y_min)
    name_cx = (ex0 + ex1) / 2.0
    name_cy = (ey0 + ey1) / 2.0
    name_w = max(270.0, (ex1 - ex0) * 1.06)
    name_h = max(72.0, (ey1 - ey0) * 1.04)
    name_box = {
        "x": name_cx - name_w / 2.0,
        "y": name_cy - name_h / 2.0,
        "w": name_w,
        "h": name_h,
    }

    # Detect the 1 golden scalloped circular photo frame in middle of label (y: 42%..68%)
    fy1, fy2 = int(round(jh * 0.42)), int(round(jh * 0.68))
    fx1, fx2 = int(round(jw * 0.30)), int(round(jw * 0.72))
    sub_f = rgb[fy1:fy2, fx1:fx2]
    gold = (
        (sub_f[..., 0] > 185)
        & (sub_f[..., 0] < 245)
        & (sub_f[..., 1] > 155)
        & (sub_f[..., 2] < 175)
        & (sub_f[..., 0].astype(int) - sub_f[..., 2].astype(int) > 40)
    ).astype(np.uint8)
    gy, gx = np.where(gold > 0)
    if len(gx) == 0:
        raise RuntimeError("Could not detect scalloped circular photo frame on standee_jam_jar.")

    fcx = float((gx.min() + gx.max()) / 2.0 + fx1)
    fcy = float((gy.min() + gy.max()) / 2.0 + fy1)
    # Inner dashed cream circle radius is ~77% of the outer scalloped ring half-width
    outer_r = float(min(gx.max() - gx.min(), gy.max() - gy.min()) / 2.0)
    inner_r = outer_r * 0.785
    jar_slot = {"cx": fcx, "cy": fcy, "r": inner_r}
    return out, jar_slot, name_box


def build_photo_custom_piece_svg(
    piece_title: str,
    canvas_w_mm: float,
    canvas_h_mm: float,
    artwork_filename: str,
    slots_mm: list[dict[str, Any]],
    dynamic_texts: list[dict[str, Any]],
    cutline_d: str,
) -> bytes:
    """Build layered Figma-compatible SVG for a photo_custom piece with circle slots + dynamic texts."""
    nsmap = {None: SVG_NS, "xlink": XLINK_NS}
    svg = etree.Element(
        f"{{{SVG_NS}}}svg",
        nsmap=nsmap,
        width=f"{canvas_w_mm:g}mm",
        height=f"{canvas_h_mm:g}mm",
        viewBox=f"0 0 {canvas_w_mm:g} {canvas_h_mm:g}",
    )
    title = etree.SubElement(svg, f"{{{SVG_NS}}}title")
    title.text = f"{piece_title} ({canvas_w_mm:g}x{canvas_h_mm:g}mm, 1 unit = 1 mm)"

    if slots_mm:
        defs = etree.SubElement(svg, f"{{{SVG_NS}}}defs")
        for s in slots_mm:
            cp = etree.SubElement(defs, f"{{{SVG_NS}}}clipPath", id=s["clip_id"])
            etree.SubElement(
                cp,
                f"{{{SVG_NS}}}circle",
                cx=f"{s['cx_mm']:.2f}",
                cy=f"{s['cy_mm']:.2f}",
                r=f"{s['r_mm']:.2f}",
            )

    g_bg = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="bg_bleed_layer")
    etree.SubElement(
        g_bg, f"{{{SVG_NS}}}rect", x="0", y="0", width=f"{canvas_w_mm:g}", height=f"{canvas_h_mm:g}", fill="#FFFFFF"
    )

    g_art = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="artwork_layer")
    art_el = etree.SubElement(
        g_art,
        f"{{{SVG_NS}}}image",
        id="master_artwork_image",
        x="0",
        y="0",
        width=f"{canvas_w_mm:g}",
        height=f"{canvas_h_mm:g}",
        preserveAspectRatio="none",
    )
    art_el.set("href", artwork_filename)
    art_el.set(f"{{{XLINK_NS}}}href", artwork_filename)

    if slots_mm:
        g_slots = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="photo_slots_layer")
        for s in slots_mm:
            r = s["r_mm"]
            img_el = etree.SubElement(
                g_slots,
                f"{{{SVG_NS}}}image",
                id=s["image_id"],
                x=f"{s['cx_mm'] - r:.2f}",
                y=f"{s['cy_mm'] - r:.2f}",
                width=f"{r * 2.0:.2f}",
                height=f"{r * 2.0:.2f}",
                preserveAspectRatio="xMidYMid slice",
            )
            img_el.set("clip-path", f"url(#{s['clip_id']})")
            img_el.set("href", "")

    if dynamic_texts:
        g_txt = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="text_layer")
        for dt_item in dynamic_texts:
            b = dt_item["box_mm"]
            t_el = etree.SubElement(
                g_txt,
                f"{{{SVG_NS}}}text",
                id=dt_item["element_id"],
                x=f"{b['x'] + b['w'] / 2.0:.2f}",
                y=f"{b['y'] + b['h'] / 2.0:.2f}",
                fill=dt_item.get("color", "#B8322A"),
            )
            t_el.set("text-anchor", "middle")
            t_el.set("dominant-baseline", "central")
            t_el.set("font-size", f"{dt_item['base_font_size_mm']:g}")
            t_el.set("font-weight", "700")
            t_el.text = dt_item.get("default_value", "")

    g_cut = etree.SubElement(svg, f"{{{SVG_NS}}}g", id="cutline_contour")
    cut_el = etree.SubElement(
        g_cut, f"{{{SVG_NS}}}path", id="cutline_path", d=cutline_d, fill="none", stroke="#FF00FF"
    )
    cut_el.set("stroke-width", "0.25pt")
    return etree.tostring(svg, xml_declaration=True, encoding="utf-8", pretty_print=True)


def ingest_4piece_toast_sheet_sku(
    project_root: Path,
    sku: str,
    defaults_path: Path,
    defaults: dict[str, Any],
    sheet_raw: Path,
    master_dir: Path,
    dpi: int,
    bleed_mm: float,
    tools: dict[str, Path | None],
) -> None:
    """Ingest YS-03 4-piece toast & jam birthday set (photo_custom, 6 circle slots, 2 dynamic texts)."""
    slug = sku_slug(sku)
    split_items = split_4piece_toast_sheet(sheet_raw, white_tol=12)

    # Order left-to-right: 0=standee_spoon, 1=main_toast, 2=standee_jam_jar, 3=standee_fork
    # Config order puts main_toast first for clean primary preview, followed by the 3 standees
    piece_specs = [
        ("main_toast", "烤吐司主板（5照片槽+岁数）", 1, 1500.0, 2.0, 8.0),
        ("standee_spoon", "左侧红格蝴蝶结木勺立牌", 0, 800.0, 2.0, 12.0),
        ("standee_jam_jar", "果酱瓶立牌（1照片槽+姓名）", 2, 1000.0, 2.0, 8.0),
        ("standee_fork", "右侧蓝格蝴蝶结木叉立牌", 3, 800.0, 2.0, 14.0),
    ]

    pieces_cfg: dict[str, Any] = {}
    ingest_report: dict[str, Any] = {
        "sku": sku,
        "mode": "photo_custom_4piece_sheet",
        "ingested_at": dt.datetime.now().isoformat(timespec="seconds"),
        "dpi": dpi,
        "raw_sheet": sheet_raw.name,
        "external_tools": {k: (str(v) if v else None) for k, v in tools.items()},
        "pieces": {},
    }

    toast_slot_labels = ["Lovely", "Sweet", "Center", "Confident", "Special"]

    for pkey, label, comp_idx, target_art_h_mm, cut_pad_mm, close_mm in piece_specs:
        item = split_items[comp_idx]
        rgba = item["rgba"]
        sw, sh = item["tight_w"], item["tight_h"]

        raw_slots_px: list[dict[str, float]] = []
        raw_texts_px: list[dict[str, Any]] = []

        if pkey == "main_toast":
            rgba, raw_slots_px, age_box_px = clean_toast_age_placeholder_and_detect_slots(rgba)
            raw_texts_px.append(
                {
                    "field": "age",
                    "element_id": "age_text",
                    "default_value": "5",
                    "box_px": age_box_px,
                    "color": "#B8322A",
                    "font_scale_h": 0.72,
                    "letter_spacing_ratio": 0.02,
                }
            )
        elif pkey == "standee_jam_jar":
            rgba, jar_slot_px, name_box_px = clean_jam_jar_eves_and_detect_slot(rgba)
            raw_slots_px = [jar_slot_px]
            raw_texts_px.append(
                {
                    "field": "name",
                    "element_id": "name_text",
                    "default_value": "Eve's",
                    "box_px": name_box_px,
                    "color": "#B8322A",
                    "font_scale_h": 0.78,
                    "letter_spacing_ratio": 0.04,
                }
            )

        # Strictly proportional scaling (zero horizontal stretch)
        art_h_mm = target_art_h_mm
        mm_per_px = art_h_mm / sh
        art_w_mm = sw * mm_per_px

        trim_w_mm = float(math.ceil((art_w_mm + 40.0) / 20.0) * 20)
        trim_h_mm = float(math.ceil((art_h_mm + 40.0) / 20.0) * 20)
        if pkey in ("standee_spoon", "standee_fork"):
            trim_w_mm = max(280.0, trim_w_mm)
            trim_h_mm = max(840.0, trim_h_mm)
        c_w_mm = trim_w_mm + 2.0 * bleed_mm
        c_h_mm = trim_h_mm + 2.0 * bleed_mm

        t_w_px = mm_to_px(c_w_mm, dpi)
        t_h_px = mm_to_px(c_h_mm, dpi)
        p_w_px = mm_to_px(art_w_mm, dpi)
        p_h_px = mm_to_px(art_h_mm, dpi)
        ox_mm = (c_w_mm - art_w_mm) / 2.0
        oy_mm = (c_h_mm - art_h_mm) / 2.0
        ox_px = mm_to_px(ox_mm, dpi)
        oy_px = mm_to_px(oy_mm, dpi)

        up_img, up_engine = upscale_rgba_clean(rgba, p_w_px, p_h_px, realesrgan_exe=tools["realesrgan"])
        canvas_img = Image.new("RGBA", (t_w_px, t_h_px), (255, 255, 255, 0))
        canvas_img.paste(up_img, (ox_px, oy_px))

        # Generate smooth 1:1 closed vector cutline hugging the cleaned white-bordered outer contour
        alpha_mask = np.asarray(canvas_img)[..., 3]
        pre_rx = 16.0 if pkey in ("standee_spoon", "standee_fork") else 8.0
        pre_ry = 12.0 if pkey in ("standee_spoon", "standee_fork") else 8.0
        cut_d, cut_stats = generate_smooth_cutline_path(
            canvas_alpha_mask=alpha_mask,
            canvas_w_mm=c_w_mm,
            canvas_h_mm=c_h_mm,
            cut_offset_mm=cut_pad_mm,
            close_bridge_mm=close_mm,
            bleed_margin_mm=bleed_mm,
            pre_close_rx_mm=pre_rx,
            pre_close_ry_mm=pre_ry,
        )

        # Map photo slots & dynamic text boxes to exact canvas mm coordinates
        slots_mm: list[dict[str, Any]] = []
        if pkey == "main_toast":
            for idx, sc in enumerate(raw_slots_px, start=1):
                slots_mm.append(
                    {
                        "id": f"slot_{idx:02d}",
                        "image_id": f"img_slot_{idx:02d}",
                        "clip_id": f"clip_slot_{idx:02d}",
                        "order": idx,
                        "shape": "circle",
                        "overlay_on_top": True,
                        "label": toast_slot_labels[idx - 1],
                        "cx_mm": round(ox_mm + sc["cx"] * mm_per_px, 2),
                        "cy_mm": round(oy_mm + sc["cy"] * mm_per_px, 2),
                        "r_mm": round(sc["r"] * mm_per_px, 2),
                    }
                )
        elif pkey == "standee_jam_jar":
            sc = raw_slots_px[0]
            slots_mm.append(
                {
                    "id": "slot_06",
                    "image_id": "img_slot_06",
                    "clip_id": "clip_slot_06",
                    "order": 6,
                    "shape": "circle",
                    "overlay_on_top": True,
                    "label": "Jam Jar",
                    "cx_mm": round(ox_mm + sc["cx"] * mm_per_px, 2),
                    "cy_mm": round(oy_mm + sc["cy"] * mm_per_px, 2),
                    "r_mm": round(sc["r"] * mm_per_px, 2),
                }
            )

        dynamic_texts_mm: list[dict[str, Any]] = []
        for dt_raw in raw_texts_px:
            bp = dt_raw["box_px"]
            bw_mm = round(bp["w"] * mm_per_px, 2)
            bh_mm = round(bp["h"] * mm_per_px, 2)
            dynamic_texts_mm.append(
                {
                    "field": dt_raw["field"],
                    "element_id": dt_raw["element_id"],
                    "default_value": dt_raw["default_value"],
                    "color": dt_raw["color"],
                    "base_font_size_mm": round(bh_mm * float(dt_raw["font_scale_h"]), 1),
                    "letter_spacing_ratio": dt_raw["letter_spacing_ratio"],
                    "box_mm": {
                        "x": round(ox_mm + bp["x"] * mm_per_px, 2),
                        "y": round(oy_mm + bp["y"] * mm_per_px, 2),
                        "w": bw_mm,
                        "h": bh_mm,
                    },
                }
            )

        art_name = f"{slug}_{pkey}_artwork.png"
        tpl_name = f"{slug}_{pkey}_template.svg"
        canvas_img.save(master_dir / art_name, format="PNG", dpi=(dpi, dpi), optimize=True)

        if slots_mm or dynamic_texts_mm:
            svg_bytes = build_photo_custom_piece_svg(
                piece_title=f"{sku} {pkey}",
                canvas_w_mm=c_w_mm,
                canvas_h_mm=c_h_mm,
                artwork_filename=art_name,
                slots_mm=slots_mm,
                dynamic_texts=dynamic_texts_mm,
                cutline_d=cut_d,
            )
        else:
            svg_bytes = build_side_master_svg(
                piece_title=f"{sku} {pkey}",
                canvas_w_mm=c_w_mm,
                canvas_h_mm=c_h_mm,
                artwork_filename=art_name,
                cutline_d=cut_d,
            )
        (master_dir / tpl_name).write_bytes(svg_bytes)

        piece_entry: dict[str, Any] = {
            "label": label,
            "template_file": tpl_name,
            "trim_width_mm": trim_w_mm,
            "trim_height_mm": trim_h_mm,
            "bleed_mm": bleed_mm,
            "canvas_width_mm": c_w_mm,
            "canvas_height_mm": c_h_mm,
            "cutline_layer_id": "cutline_contour",
            "cutline_type": "die_cut",
            "cut_offset_mm": 6.0,
            "artwork_placed_mm": [round(art_w_mm, 2), round(art_h_mm, 2)],
            "cutline_outer_bbox_mm": [cut_stats["bbox_w_mm"], cut_stats["bbox_h_mm"]],
            "photo_slots": slots_mm,
        }
        if dynamic_texts_mm:
            piece_entry["dynamic_texts"] = dynamic_texts_mm
        pieces_cfg[pkey] = piece_entry

        ingest_report["pieces"][pkey] = {
            "sheet_bbox_px": item["sheet_bbox"],
            "tight_crop_px": [sw, sh],
            "artwork_placed_mm": [round(art_w_mm, 2), round(art_h_mm, 2)],
            "trim_mm": [trim_w_mm, trim_h_mm],
            "canvas_mm": [c_w_mm, c_h_mm],
            "canvas_px": [t_w_px, t_h_px],
            "slots_count": len(slots_mm),
            "dynamic_texts": [d["field"] for d in dynamic_texts_mm],
            "cutline_stats": cut_stats,
            "upscale_engine": up_engine,
        }
        print(
            f"[INGEST] {pkey}: tight={sw}x{sh}px -> art={art_w_mm:.1f}x{art_h_mm:.1f}mm | "
            f"canvas={c_w_mm:g}x{c_h_mm:g}mm ({t_w_px}x{t_h_px}px) | slots={len(slots_mm)} | "
            f"texts={[d['field'] for d in dynamic_texts_mm]} | cut_nodes={cut_stats['anchor_nodes']}"
        )

    defaults["sku_mode"] = "photo_custom"
    defaults["delivery_mode"] = "A_CUSTOM_PRINT_PACK_ONLY"
    defaults["has_photo_slots"] = True
    defaults["has_dynamic_text"] = True
    defaults["pieces"] = pieces_cfg
    frags = set(defaults["delivery_security"].get("forbidden_name_fragments", []))
    frags.update(["00_raw_ingest", "01_ref", "02_master", "qa_visual", "artwork", "raw", "template", "master", "manifest"])
    defaults["delivery_security"]["forbidden_name_fragments"] = sorted(frags)

    save_json(defaults_path, defaults)
    save_json(master_dir / "ingest_manifest.json", ingest_report)
    print(f"[DONE] Updated {defaults_path} (4 pieces, mode=photo_custom, 6 circle slots, 2 dynamic texts)")
    print(f"[DONE] Real master artworks & layered templates written to {master_dir}")


def ingest_sku(
    project_root: Path,
    sku: str,
    dpi_override: int | None,
    cut_offset_main_mm: float,
    cut_offset_side_mm: float,
) -> None:
    slug = sku_slug(sku)
    defaults_path, defaults = load_sku_defaults(project_root, sku)
    dpi = int(dpi_override or defaults["dpi"])
    bleed_mm = float(defaults.get("bleed_mm", 10.0))

    sp = get_set_paths(project_root, sku)
    raw_dir = sp["raw_dir"]
    master_dir = sp["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    tools = detect_external_tools(project_root)
    print(
        "[INFO] External CLI tools: "
        + ", ".join(f"{k}={v if v else 'NOT_INSTALLED'}" for k, v in tools.items())
    )

    # Auto-detect 4-piece toast/jam sheet workflow (<slug>_sheet_raw.*)
    toast_sheet_raw = next(
        (raw_dir / f"{slug}_sheet_raw{ext}" for ext in (".jpg", ".jpeg", ".png") if (raw_dir / f"{slug}_sheet_raw{ext}").exists()),
        None,
    )
    if toast_sheet_raw is not None:
        ingest_4piece_toast_sheet_sku(
            project_root=project_root,
            sku=sku,
            defaults_path=defaults_path,
            defaults=defaults,
            sheet_raw=toast_sheet_raw,
            master_dir=master_dir,
            dpi=dpi,
            bleed_mm=bleed_mm,
            tools=tools,
        )
        return

    # Auto-detect 2-file fixed sheet workflow (main_board_raw.* + standees_sheet_raw.*)
    has_sheet_raw = any((raw_dir / f"standees_sheet_raw{ext}").exists() for ext in (".jpg", ".jpeg", ".png"))
    if has_sheet_raw:
        ingest_fixed_sheet_sku(
            project_root=project_root,
            sku=sku,
            defaults_path=defaults_path,
            defaults=defaults,
            raw_dir=raw_dir,
            master_dir=master_dir,
            dpi=dpi,
            bleed_mm=bleed_mm,
            tools=tools,
        )
        return

    ingest_report: dict[str, Any] = {
        "sku": sku,
        "ingested_at": dt.datetime.now().isoformat(timespec="seconds"),
        "dpi": dpi,
        "external_tools": {k: (str(v) if v else None) for k, v in tools.items()},
        "pieces": {},
    }

    # =========================================================================
    # 1. Process main_board (1700x2100mm trim + 10mm bleed = 1720x2120mm)
    # =========================================================================
    main_raw_path = raw_dir / f"{slug}_main_raw.png"
    if not main_raw_path.exists():
        raise FileNotFoundError(f"Missing main raw asset: {main_raw_path}")

    main_cfg = defaults["pieces"]["main_board"]
    main_trim_w = float(main_cfg["trim_width_mm"])
    main_trim_h = float(main_cfg["trim_height_mm"])
    main_bleed = float(main_cfg.get("bleed_mm", bleed_mm))
    main_canvas_w = main_trim_w + 2.0 * main_bleed
    main_canvas_h = main_trim_h + 2.0 * main_bleed
    main_target_w_px = mm_to_px(main_canvas_w, dpi)
    main_target_h_px = mm_to_px(main_canvas_h, dpi)

    main_rgba, main_mask_method = extract_subject_rgba(main_raw_path)
    main_tight, main_crop_box = tight_crop_rgba(main_rgba)
    th, tw = main_tight.shape[:2]

    # Detect 12 bright-green circular photo slots (slot_01 = 1 month at ~10 o'clock, clockwise)
    slot_start_deg = float(main_cfg.get("slot_start_angle_cw_deg", 290.0))
    raw_circles = detect_12_green_holes(main_tight, start_angle_cw_deg=slot_start_deg)
    raw_nick_box = detect_bottom_nickname_box(main_tight)

    # Punch 12 green holes + strip 1-2px green anti-aliasing fringe
    main_punched, cream_rgb = punch_green_holes_and_defringe(main_tight, raw_circles, extra_radius_px=2.0)

    # Strictly proportional placement inside (trim - 2*cut_offset) so cutline stays within trim & bleed
    avail_w_mm = main_trim_w - 2.0 * cut_offset_main_mm
    avail_h_mm = main_trim_h - 2.0 * cut_offset_main_mm
    mm_per_raw_px = min(avail_w_mm / tw, avail_h_mm / th)
    placed_w_mm = tw * mm_per_raw_px
    placed_h_mm = th * mm_per_raw_px
    offset_x_mm = (main_canvas_w - placed_w_mm) / 2.0
    offset_y_mm = (main_canvas_h - placed_h_mm) / 2.0

    placed_w_px = mm_to_px(placed_w_mm, dpi)
    placed_h_px = mm_to_px(placed_h_mm, dpi)
    offset_x_px = mm_to_px(offset_x_mm, dpi)
    offset_y_px = mm_to_px(offset_y_mm, dpi)

    up_main, main_up_engine = upscale_rgba_clean(
        main_punched, placed_w_px, placed_h_px, realesrgan_exe=tools["realesrgan"]
    )

    # Compose onto exact full-canvas transparent RGBA layer (6772x8346 @ 100 DPI)
    main_canvas_img = Image.new("RGBA", (main_target_w_px, main_target_h_px), (255, 255, 255, 0))
    main_canvas_img.paste(up_main, (offset_x_px, offset_y_px))

    # Map 12 slots & nickname box to exact canvas mm coordinates and draw 1.4mm cream-white seam ring
    draw_main = ImageDraw.Draw(main_canvas_img)
    seam_stroke_mm = 1.4
    seam_stroke_px = max(3, int(round(seam_stroke_mm / MM_PER_INCH * dpi)))
    slots_mm: list[dict[str, Any]] = []
    for c in raw_circles:
        m = int(c["month"])
        cx_mm = offset_x_mm + c["cx"] * mm_per_raw_px
        cy_mm = offset_y_mm + c["cy"] * mm_per_raw_px
        r_mm = c["r"] * mm_per_raw_px
        # Draw crisp 1.4mm cream-white ring strictly covering the circular seam (far above black month labels)
        cx_px = cx_mm / MM_PER_INCH * dpi
        cy_px = cy_mm / MM_PER_INCH * dpi
        r_px = (r_mm + 0.6) / MM_PER_INCH * dpi
        bbox = [
            cx_px - r_px - seam_stroke_px * 0.5,
            cy_px - r_px - seam_stroke_px * 0.5,
            cx_px + r_px + seam_stroke_px * 0.5,
            cy_px + r_px + seam_stroke_px * 0.5,
        ]
        draw_main.ellipse(bbox, outline=(cream_rgb[0], cream_rgb[1], cream_rgb[2], 255), width=seam_stroke_px)

        slots_mm.append(
            {
                "id": f"slot_{m:02d}",
                "image_id": f"img_slot_{m:02d}",
                "clip_id": f"clip_slot_{m:02d}",
                "month": m,
                "label": f"{m} month",
                "cx_mm": round(cx_mm, 2),
                "cy_mm": round(cy_mm, 2),
                "r_mm": round(r_mm, 2),
                "angle_cw_12": c["angle_cw_12"],
            }
        )

    nickname_box_mm = {
        "x": round(offset_x_mm + raw_nick_box["inner_x"] * mm_per_raw_px, 2),
        "y": round(offset_y_mm + raw_nick_box["inner_y"] * mm_per_raw_px, 2),
        "w": round(raw_nick_box["inner_w"] * mm_per_raw_px, 2),
        "h": round(raw_nick_box["inner_h"] * mm_per_raw_px, 2),
        "outer_x": round(offset_x_mm + raw_nick_box["outer_x"] * mm_per_raw_px, 2),
        "outer_y": round(offset_y_mm + raw_nick_box["outer_y"] * mm_per_raw_px, 2),
        "outer_w": round(raw_nick_box["outer_w"] * mm_per_raw_px, 2),
        "outer_h": round(raw_nick_box["outer_h"] * mm_per_raw_px, 2),
    }

    # Generate smooth +5mm closed vector cutline from the cake's original un-punched outer alpha silhouette
    orig_canvas_mask = np.zeros((main_target_h_px, main_target_w_px), dtype=np.uint8)
    orig_alpha_up = cv2.resize(main_tight[..., 3], (placed_w_px, placed_h_px), interpolation=cv2.INTER_AREA)
    orig_canvas_mask[offset_y_px : offset_y_px + placed_h_px, offset_x_px : offset_x_px + placed_w_px] = orig_alpha_up
    main_cutline_d, main_cut_stats = generate_smooth_cutline_path(
        canvas_alpha_mask=orig_canvas_mask,
        canvas_w_mm=main_canvas_w,
        canvas_h_mm=main_canvas_h,
        cut_offset_mm=cut_offset_main_mm,
        close_bridge_mm=8.0,
        bleed_margin_mm=main_bleed,
    )

    main_art_name = f"{slug}_main_artwork.png"
    main_art_path = master_dir / main_art_name
    main_canvas_img.save(main_art_path, format="PNG", dpi=(dpi, dpi), optimize=True)

    main_svg_bytes = build_main_master_svg(
        canvas_w_mm=main_canvas_w,
        canvas_h_mm=main_canvas_h,
        artwork_filename=main_art_name,
        slots_mm=slots_mm,
        nickname_box_mm=nickname_box_mm,
        default_nickname=str(defaults["typography"]["default_nickname"]),
        cutline_d=main_cutline_d,
    )
    (master_dir / main_cfg["template_file"]).write_bytes(main_svg_bytes)

    # Update config/ys01_defaults.json for main_board
    main_cfg["cut_offset_mm"] = cut_offset_main_mm
    main_cfg["slot_start_angle_cw_deg"] = slot_start_deg
    main_cfg["artwork_placed_mm"] = [round(placed_w_mm, 2), round(placed_h_mm, 2)]
    main_cfg["nickname_box_mm"] = nickname_box_mm
    main_cfg["photo_slots"] = slots_mm
    defaults["typography"]["base_font_size_mm"] = round(nickname_box_mm["h"] * 0.62, 1)

    ingest_report["pieces"]["main_board"] = {
        "raw_file": main_raw_path.name,
        "raw_size_px": [int(main_rgba.shape[1]), int(main_rgba.shape[0])],
        "tight_crop_px": [tw, th],
        "mask_method": main_mask_method,
        "upscale_engine": main_up_engine,
        "cream_rgb": list(cream_rgb),
        "placed_mm": [round(placed_w_mm, 2), round(placed_h_mm, 2)],
        "canvas_mm": [main_canvas_w, main_canvas_h],
        "canvas_px": [main_target_w_px, main_target_h_px],
        "cut_offset_mm": cut_offset_main_mm,
        "cutline_stats": main_cut_stats,
        "slots_detected": len(slots_mm),
        "nickname_box_mm": nickname_box_mm,
    }
    print(
        f"[INGEST] main_board: 12 green holes detected & punched | cream={cream_rgb} | "
        f"nick_box={nickname_box_mm['w']:.1f}x{nickname_box_mm['h']:.1f}mm | "
        f"cutline_nodes={main_cut_stats['anchor_nodes']} | engine={main_up_engine}"
    )

    # =========================================================================
    # 2. Process left_spoon and right_fork (strict proportional scaling, +10mm cut offset)
    # =========================================================================
    side_specs = [
        ("left_spoon", f"{slug}_spoon_raw.png", f"{slug}_spoon_artwork.png", f"{sku} Left Spoon Real Master Template"),
        ("right_fork", f"{slug}_fork_raw.png", f"{slug}_fork_artwork.png", f"{sku} Right Fork Real Master Template"),
    ]
    for piece_key, raw_name, art_name, svg_title in side_specs:
        raw_path = raw_dir / raw_name
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing side raw asset: {raw_path}")

        pcfg = defaults["pieces"][piece_key]
        trim_h = float(pcfg["trim_height_mm"])
        # Give side toppers a generous 300mm minimum trim width (+20mm wider than 280mm)
        # so the +10mm white border never clips or flattens near canvas edges.
        base_trim_w = max(300.0, float(pcfg["trim_width_mm"]))
        p_bleed = float(pcfg.get("bleed_mm", bleed_mm))

        rgba, mask_method = extract_subject_rgba(raw_path)
        tight, _ = tight_crop_rgba(rgba)
        sh, sw = tight.shape[:2]

        # Strict proportional scaling: target artwork height = 664mm inside 720mm trim
        # -> leaves 28mm top/bottom clearance -> after +10mm cut offset, still 18mm inside trim!
        art_h_mm = min(664.0, trim_h - 2.0 * cut_offset_side_mm - 20.0)
        mm_per_px = art_h_mm / sh
        art_w_mm = sw * mm_per_px

        needed_trim_w = math.ceil(art_w_mm + 2.0 * cut_offset_side_mm + 20.0)
        final_trim_w = float(max(base_trim_w, needed_trim_w))
        canvas_w_mm = final_trim_w + 2.0 * p_bleed
        canvas_h_mm = trim_h + 2.0 * p_bleed

        target_w_px = mm_to_px(canvas_w_mm, dpi)
        target_h_px = mm_to_px(canvas_h_mm, dpi)

        placed_w_px = mm_to_px(art_w_mm, dpi)
        placed_h_px = mm_to_px(art_h_mm, dpi)
        ox_px = (target_w_px - placed_w_px) // 2
        oy_px = (target_h_px - placed_h_px) // 2

        up_side, side_up_engine = upscale_rgba_clean(
            tight, placed_w_px, placed_h_px, realesrgan_exe=tools["realesrgan"]
        )

        side_canvas_img = Image.new("RGBA", (target_w_px, target_h_px), (255, 255, 255, 0))
        side_canvas_img.paste(up_side, (ox_px, oy_px))

        # Generate smooth +10mm closed vector cutline:
        # pre_close (rx=44mm, ry=26mm) bridges deep U-shaped ribbon-tail/handle notches & fork tines
        # BEFORE applying the uniform +10mm Euclidean white border so all 4 sides stay plump & unclipped.
        side_alpha_mask = np.asarray(side_canvas_img)[..., 3]
        side_cutline_d, side_cut_stats = generate_smooth_cutline_path(
            canvas_alpha_mask=side_alpha_mask,
            canvas_w_mm=canvas_w_mm,
            canvas_h_mm=canvas_h_mm,
            cut_offset_mm=cut_offset_side_mm,
            close_bridge_mm=12.0,
            bleed_margin_mm=p_bleed,
            pre_close_rx_mm=44.0,
            pre_close_ry_mm=26.0,
        )

        side_canvas_img.save(master_dir / art_name, format="PNG", dpi=(dpi, dpi), optimize=True)
        side_svg_bytes = build_side_master_svg(
            piece_title=svg_title,
            canvas_w_mm=canvas_w_mm,
            canvas_h_mm=canvas_h_mm,
            artwork_filename=art_name,
            cutline_d=side_cutline_d,
        )
        (master_dir / pcfg["template_file"]).write_bytes(side_svg_bytes)

        # Update config with proportional dimensions
        pcfg["trim_width_mm"] = final_trim_w
        pcfg["trim_height_mm"] = trim_h
        pcfg["canvas_width_mm"] = canvas_w_mm
        pcfg["canvas_height_mm"] = canvas_h_mm
        pcfg["cut_offset_mm"] = cut_offset_side_mm
        pcfg["artwork_placed_mm"] = [round(art_w_mm, 2), round(art_h_mm, 2)]
        pcfg["cutline_outer_bbox_mm"] = [side_cut_stats["bbox_w_mm"], side_cut_stats["bbox_h_mm"]]

        ingest_report["pieces"][piece_key] = {
            "raw_file": raw_path.name,
            "raw_size_px": [int(rgba.shape[1]), int(rgba.shape[0])],
            "tight_crop_px": [sw, sh],
            "mask_method": mask_method,
            "upscale_engine": side_up_engine,
            "artwork_placed_mm": [round(art_w_mm, 2), round(art_h_mm, 2)],
            "trim_mm": [final_trim_w, trim_h],
            "canvas_mm": [canvas_w_mm, canvas_h_mm],
            "canvas_px": [target_w_px, target_h_px],
            "cut_offset_mm": cut_offset_side_mm,
            "cutline_stats": side_cut_stats,
        }
        print(
            f"[INGEST] {piece_key}: tight={sw}x{sh}px -> art={art_w_mm:.1f}x{art_h_mm:.1f}mm | "
            f"cut_bbox={side_cut_stats['bbox_w_mm']:.1f}x{side_cut_stats['bbox_h_mm']:.1f}mm | "
            f"trim={final_trim_w:g}x{trim_h:g}mm | canvas={canvas_w_mm:g}x{canvas_h_mm:g}mm | "
            f"nodes={side_cut_stats['anchor_nodes']}"
        )

    # Ensure delivery_security blocks 00_raw_ingest and qa_visual as well
    frags = set(defaults["delivery_security"].get("forbidden_name_fragments", []))
    frags.update(["00_raw_ingest", "01_ref", "02_master", "qa_visual", "artwork", "raw", "template", "master", "manifest"])
    defaults["delivery_security"]["forbidden_name_fragments"] = sorted(frags)

    save_json(defaults_path, defaults)
    save_json(master_dir / "ingest_manifest.json", ingest_report)
    print(f"[DONE] Updated {defaults_path}")
    print(f"[DONE] Real master artworks & layered templates written to {master_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest raw YS-01 PNG assets into 02_master/ and update config.")
    parser.add_argument("--sku", default="YS-01", help="SKU folder name under sets/ (default: YS-01)")
    parser.add_argument("--dpi", type=int, default=None, help="Target print DPI (default from config)")
    parser.add_argument("--cut-offset-main", type=float, default=5.0, help="Main board cutline white-border offset mm")
    parser.add_argument("--cut-offset-side", type=float, default=10.0, help="Spoon/fork cutline white-border offset mm")
    args = parser.parse_args()

    project_root = get_project_root()
    ingest_sku(
        project_root=project_root,
        sku=args.sku,
        dpi_override=args.dpi,
        cut_offset_main_mm=args.cut_offset_main,
        cut_offset_side_mm=args.cut_offset_side,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
