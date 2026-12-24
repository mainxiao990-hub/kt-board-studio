#!/usr/bin/env python3
"""
render_scene.py - Realistic 1:1 physical-scale 3:4 studio scene mockup renderer.

Strictly enforces Way-A asset isolation:
  - Reads engineering dimensions ONLY from config/ys*_defaults.json via common.py
  - Reads finished print PNGs & 1:1 vector cutline SVGs ONLY from
    sets/<SET_ID>/03_orders/<ORDER_ID>/output_print/
    (NEVER reads 00_raw_ingest/, 01_ref/, or 02_master/)
  - Defaults to shared empty-room backdrop assets/scenes/hotel_private_room_3x4.jpg
    (supports --bg-image and --floor-y overrides for any future room photo)
  - Outputs preview images to sets/<SET_ID>/04_showcase_xhs/scene_mockups/
    (isolated from build_menu.py and qa_check.py non-recursive scans)
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from lxml import etree
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from common import (
    get_order_paths,
    get_project_root,
    load_json,
    load_sku_defaults,
    order_prefix,
    sku_slug,
)

DEFAULT_SCENE_REL = Path("assets") / "scenes" / "hotel_private_room_3x4.jpg"

# ---------------------------------------------------------------------------
# 1. SVG 1:1 Vector Cutline Parser & Anti-Aliased Mask Extractor
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[MmLlHhVvCcQqZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def sample_svg_path_points(path_d: str, curve_steps: int = 32) -> list[np.ndarray]:
    """Evaluate SVG path commands (M/L/H/V/C/Q/Z) into dense polyline contours (float64 Nx2)."""
    tokens = _TOKEN_RE.findall(path_d)
    contours: list[list[tuple[float, float]]] = []
    cur_contour: list[tuple[float, float]] = []

    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    cmd = ""
    i = 0
    n = len(tokens)

    def read_f() -> float:
        nonlocal i
        val = float(tokens[i])
        i += 1
        return val

    while i < n:
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                if cur_contour:
                    contours.append(cur_contour)
                    cur_contour = []
                cx, cy = sx, sy
                continue

        if cmd in ("M", "m"):
            x, y = read_f(), read_f()
            if cmd == "m":
                x += cx
                y += cy
            if cur_contour:
                contours.append(cur_contour)
            cur_contour = [(x, y)]
            cx, cy = x, y
            sx, sy = x, y
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = read_f(), read_f()
            if cmd == "l":
                x += cx
                y += cy
            cur_contour.append((x, y))
            cx, cy = x, y
        elif cmd in ("H", "h"):
            x = read_f()
            if cmd == "h":
                x += cx
            cur_contour.append((x, cy))
            cx = x
        elif cmd in ("V", "v"):
            y = read_f()
            if cmd == "v":
                y += cy
            cur_contour.append((cx, y))
            cy = y
        elif cmd in ("C", "c"):
            x1, y1 = read_f(), read_f()
            x2, y2 = read_f(), read_f()
            x3, y3 = read_f(), read_f()
            if cmd == "c":
                x1 += cx
                y1 += cy
                x2 += cx
                y2 += cy
                x3 += cx
                y3 += cy
            p0x, p0y = cx, cy
            seg_len = math.hypot(x3 - p0x, y3 - p0y)
            c1_dist = math.hypot(x1 - p0x, y1 - p0y)
            c2_dist = math.hypot(x2 - x3, y2 - y3)
            # Guard against legacy Catmull-Rom sharp-corner Bezier overshoot loops
            if c1_dist > max(25.0, seg_len * 2.5) or c2_dist > max(25.0, seg_len * 2.5):
                cur_contour.append((x3, y3))
            else:
                ts = np.linspace(0.0, 1.0, curve_steps + 1, dtype=np.float64)[1:]
                omt = 1.0 - ts
                xs = (omt**3) * p0x + 3.0 * (omt**2) * ts * x1 + 3.0 * omt * (ts**2) * x2 + (ts**3) * x3
                ys = (omt**3) * p0y + 3.0 * (omt**2) * ts * y1 + 3.0 * omt * (ts**2) * y2 + (ts**3) * y3
                cur_contour.extend(zip(xs.tolist(), ys.tolist()))
            cx, cy = x3, y3
        elif cmd in ("Q", "q"):
            x1, y1 = read_f(), read_f()
            x2, y2 = read_f(), read_f()
            if cmd == "q":
                x1 += cx
                y1 += cy
                x2 += cx
                y2 += cy
            p0x, p0y = cx, cy
            ts = np.linspace(0.0, 1.0, curve_steps + 1, dtype=np.float64)[1:]
            omt = 1.0 - ts
            xs = (omt**2) * p0x + 2.0 * omt * ts * x1 + (ts**2) * x2
            ys = (omt**2) * p0y + 2.0 * omt * ts * y1 + (ts**2) * y2
            cur_contour.extend(zip(xs.tolist(), ys.tolist()))
            cx, cy = x2, y2
        else:
            raise ValueError(f"Unsupported SVG path command '{cmd}' in cutline.")

    if cur_contour:
        contours.append(cur_contour)

    return [np.asarray(c, dtype=np.float64) for c in contours if len(c) >= 3]


def extract_diecut_piece_rgba(
    print_png_path: Path,
    cutline_svg_path: Path,
    piece_cfg: dict[str, Any],
) -> dict[str, Any]:
    """
    Mask a finished print PNG using its exact 1:1 vector cutline SVG to remove outer bleed.
    Returns tightly cropped RGBA image + exact physical mm dimensions of the die-cut piece.
    """
    if not print_png_path.exists():
        raise FileNotFoundError(f"Finished print PNG not found: {print_png_path}")
    if not cutline_svg_path.exists():
        raise FileNotFoundError(f"1:1 vector cutline SVG not found: {cutline_svg_path}")

    tree = etree.parse(str(cutline_svg_path))
    root = tree.getroot()
    vb_parts = [float(v) for v in (root.get("viewBox") or "").split()]
    if len(vb_parts) != 4:
        vb_w = float(piece_cfg["canvas_width_mm"])
        vb_h = float(piece_cfg["canvas_height_mm"])
        vb_x, vb_y = 0.0, 0.0
    else:
        vb_x, vb_y, vb_w, vb_h = vb_parts

    path_ds = root.xpath(".//*[local-name()='path']/@d")
    contours_mm: list[np.ndarray] = []
    for d_str in path_ds:
        contours_mm.extend(sample_svg_path_points(str(d_str), curve_steps=32))
    if not contours_mm:
        raise ValueError(f"No closed vector path found in cutline SVG: {cutline_svg_path}")

    # Clamp evaluated contour coordinates to canvas bounds (protects against legacy Bezier handle overshoot)
    clamped_contours: list[np.ndarray] = []
    for c in contours_mm:
        cc = c.copy()
        cc[:, 0] = np.clip(cc[:, 0], vb_x, vb_x + vb_w)
        cc[:, 1] = np.clip(cc[:, 1], vb_y, vb_y + vb_h)
        clamped_contours.append(cc)
    contours_mm = clamped_contours

    all_mm = np.vstack(contours_mm)
    min_x_mm, min_y_mm = float(all_mm[:, 0].min()), float(all_mm[:, 1].min())
    max_x_mm, max_y_mm = float(all_mm[:, 0].max()), float(all_mm[:, 1].max())
    cut_w_mm = max_x_mm - min_x_mm
    cut_h_mm = max_y_mm - min_y_mm

    with Image.open(print_png_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    img_h, img_w = rgb.shape[:2]

    sx = img_w / vb_w
    sy = img_h / vb_h

    pad_px = 6
    x0 = max(0, int(math.floor((min_x_mm - vb_x) * sx)) - pad_px)
    y0 = max(0, int(math.floor((min_y_mm - vb_y) * sy)) - pad_px)
    x1 = min(img_w, int(math.ceil((max_x_mm - vb_x) * sx)) + pad_px)
    y1 = min(img_h, int(math.ceil((max_y_mm - vb_y) * sy)) + pad_px)

    crop_rgb = rgb[y0:y1, x0:x1]
    cw, ch = x1 - x0, y1 - y0

    # 2x supersampled rasterization for smooth anti-aliased cutline edges
    ss = 2
    mask_hi = np.zeros((ch * ss, cw * ss), dtype=np.uint8)
    polys_hi = []
    for c_mm in contours_mm:
        pts = np.empty_like(c_mm)
        pts[:, 0] = ((c_mm[:, 0] - vb_x) * sx - x0) * ss
        pts[:, 1] = ((c_mm[:, 1] - vb_y) * sy - y0) * ss
        polys_hi.append(np.round(pts).astype(np.int32))
    cv2.fillPoly(mask_hi, polys_hi, 255, lineType=cv2.LINE_AA)
    mask = cv2.resize(mask_hi, (cw, ch), interpolation=cv2.INTER_AREA)

    ys, xs = np.where(mask > 4)
    tx0 = max(0, int(xs.min()) - 2)
    ty0 = max(0, int(ys.min()) - 2)
    tx1 = min(cw, int(xs.max()) + 3)
    ty1 = min(ch, int(ys.max()) + 3)

    final_rgba = np.dstack([crop_rgb[ty0:ty1, tx0:tx1], mask[ty0:ty1, tx0:tx1]])
    actual_w_mm = (tx1 - tx0) / sx
    actual_h_mm = (ty1 - ty0) / sy

    return {
        "rgba": Image.fromarray(final_rgba, mode="RGBA"),
        "cut_w_mm": cut_w_mm,
        "cut_h_mm": cut_h_mm,
        "actual_w_mm": actual_w_mm,
        "actual_h_mm": actual_h_mm,
        "trim_w_mm": float(piece_cfg["trim_width_mm"]),
        "trim_h_mm": float(piece_cfg["trim_height_mm"]),
    }


def extract_multi_cutout_pieces_rgba(
    print_png_path: Path,
    cutline_svg_path: Path,
    piece_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Extract EACH individual closed vector path from a multi-piece accessory sheet
    (e.g. YS-04 standee_binder_rings with 7 closed capsule paths), sorted top-to-bottom.
    """
    tree = etree.parse(str(cutline_svg_path))
    root = tree.getroot()
    vb_parts = [float(v) for v in (root.get("viewBox") or "").split()]
    if len(vb_parts) != 4:
        vb_x, vb_y = 0.0, 0.0
        vb_w, vb_h = float(piece_cfg["canvas_width_mm"]), float(piece_cfg["canvas_height_mm"])
    else:
        vb_x, vb_y, vb_w, vb_h = vb_parts

    path_ds = root.xpath(".//*[local-name()='path']/@d")
    with Image.open(print_png_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    img_h, img_w = rgb.shape[:2]
    sx = img_w / vb_w
    sy = img_h / vb_h

    items: list[dict[str, Any]] = []
    for d_str in path_ds:
        contours = sample_svg_path_points(str(d_str), curve_steps=32)
        if not contours:
            continue
        c_mm = contours[0]
        min_x_mm, min_y_mm = float(c_mm[:, 0].min()), float(c_mm[:, 1].min())
        max_x_mm, max_y_mm = float(c_mm[:, 0].max()), float(c_mm[:, 1].max())
        pad_px = 4
        x0 = max(0, int(math.floor((min_x_mm - vb_x) * sx)) - pad_px)
        y0 = max(0, int(math.floor((min_y_mm - vb_y) * sy)) - pad_px)
        x1 = min(img_w, int(math.ceil((max_x_mm - vb_x) * sx)) + pad_px)
        y1 = min(img_h, int(math.ceil((max_y_mm - vb_y) * sy)) + pad_px)
        crop_rgb = rgb[y0:y1, x0:x1]
        cw, ch = x1 - x0, y1 - y0
        ss = 2
        mask_hi = np.zeros((ch * ss, cw * ss), dtype=np.uint8)
        pts = np.empty_like(c_mm)
        pts[:, 0] = ((c_mm[:, 0] - vb_x) * sx - x0) * ss
        pts[:, 1] = ((c_mm[:, 1] - vb_y) * sy - y0) * ss
        cv2.fillPoly(mask_hi, [np.round(pts).astype(np.int32)], 255, lineType=cv2.LINE_AA)
        mask = cv2.resize(mask_hi, (cw, ch), interpolation=cv2.INTER_AREA)

        ys, xs = np.where(mask > 4)
        tx0, ty0 = max(0, int(xs.min()) - 1), max(0, int(ys.min()) - 1)
        tx1, ty1 = min(cw, int(xs.max()) + 2), min(ch, int(ys.max()) + 2)
        rgba = np.dstack([crop_rgb[ty0:ty1, tx0:tx1], mask[ty0:ty1, tx0:tx1]])
        items.append(
            {
                "rgba": Image.fromarray(rgba, mode="RGBA"),
                "cy_mm": (min_y_mm + max_y_mm) / 2.0,
                "actual_w_mm": (tx1 - tx0) / sx,
                "actual_h_mm": (ty1 - ty0) / sy,
            }
        )
    items.sort(key=lambda d: d["cy_mm"])
    return items


# ---------------------------------------------------------------------------
# 2. Scene Backdrop Loader (Real Room Photo + Crisp Upscale)
# ---------------------------------------------------------------------------

def load_scene_bg_image(bg_path: Path, width: int, height: int) -> Image.Image:
    if not bg_path.exists():
        raise FileNotFoundError(f"Scene background image not found: {bg_path}")
    with Image.open(bg_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        fitted = ImageOps.fit(im, (width, height), method=Image.Resampling.LANCZOS)
        # Gentle micro-sharpen when upscaling from <1200px source so architectural lines stay crisp
        if raw.size[0] < width:
            fitted = fitted.filter(ImageFilter.UnsharpMask(radius=1.1, percent=38, threshold=3))
        return fitted


# ---------------------------------------------------------------------------
# 3. Physical 5mm KT Board Thickness, Subtle Harmonization & Natural Shadows
# ---------------------------------------------------------------------------

def render_5mm_kt_board_layer(
    rgba: Image.Image,
    thickness_px: int = 3,
    shadow_dir_x: float = 1.0,
) -> tuple[Image.Image, int, int]:
    """
    Build a realistic physical 5mm matte white KT foam-core board layer:
      - Subtle 5mm white foam-core edge visible along the shadow side (shadow_dir_x: +1 right, -1 left)
      - Restrained ambient daylight & warm tone harmonization (zero yellowing or dull greying)
    Returns (composite_rgba, offset_x, offset_y).
    """
    arr = np.asarray(rgba, dtype=np.float32)
    h, w = arr.shape[:2]
    pad = thickness_px + 4
    out_w, out_h = w + pad * 2, h + pad * 2

    alpha = arr[:, :, 3] / 255.0
    rgb = arr[:, :, 0:3].copy()

    # Physically plausible matte-KT studio illumination matching room light (right window + top cove wash)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(max(1, w))
    yn = yy / float(max(1, h))
    lit_grad = xn if shadow_dir_x > 0 else (1.0 - xn)

    # Match real hotel room ambient exposure (avoid glowing digital screen white; gentle top-right -> bottom-left falloff)
    shade = 0.968 - 0.058 * (0.58 * lit_grad + 0.42 * yn)
    # Subtle warm beige carpet bounce along bottom 9% of matte KT board
    floor_bounce = np.clip((yn - 0.90) / 0.10, 0.0, 1.0)
    rgb[:, :, 0] = np.clip(rgb[:, :, 0] * shade + floor_bounce * 3.0, 0, 242)
    rgb[:, :, 1] = np.clip(rgb[:, :, 1] * (shade * 0.994) + floor_bounce * 1.4, 0, 238)
    rgb[:, :, 2] = np.clip(rgb[:, :, 2] * (shade * 0.985) - floor_bounce * 1.8, 0, 231)

    # Build 5mm extruded foam-core edge stepping along shadow side
    edge_canvas = np.zeros((out_h, out_w, 4), dtype=np.float32)
    steps = max(2, thickness_px)
    for s in range(steps, 0, -1):
        t = s / float(steps)
        dx = int(round(s * 1.05 * shadow_dir_x))
        dy = int(round(s * 0.32))
        er = 232.0 - 22.0 * t
        eg = 228.0 - 23.0 * t
        eb = 221.0 - 24.0 * t
        y0, x0 = pad + dy, pad + dx
        sub = edge_canvas[y0 : y0 + h, x0 : x0 + w]
        src_a = alpha * 0.96
        inv_a = 1.0 - src_a
        sub[:, :, 0] = er * src_a + sub[:, :, 0] * inv_a
        sub[:, :, 1] = eg * src_a + sub[:, :, 1] * inv_a
        sub[:, :, 2] = eb * src_a + sub[:, :, 2] * inv_a
        sub[:, :, 3] = np.clip(src_a + sub[:, :, 3] * inv_a, 0.0, 1.0)

    # Composite front printed face over the 5mm foam-core extrusion
    front_sub = edge_canvas[pad : pad + h, pad : pad + w]
    inv_f = 1.0 - alpha
    front_sub[:, :, 0] = rgb[:, :, 0] * alpha + front_sub[:, :, 0] * inv_f
    front_sub[:, :, 1] = rgb[:, :, 1] * alpha + front_sub[:, :, 1] * inv_f
    front_sub[:, :, 2] = rgb[:, :, 2] * alpha + front_sub[:, :, 2] * inv_f
    front_sub[:, :, 3] = np.clip(alpha + front_sub[:, :, 3] * inv_f, 0.0, 1.0)

    # Crisp subtle highlight rim on the lit perimeter
    alpha_u8 = (alpha * 255.0).astype(np.uint8)
    eroded = cv2.erode(alpha_u8, np.ones((3, 3), np.uint8), iterations=1)
    rim = np.clip((alpha_u8.astype(np.float32) - eroded.astype(np.float32)) / 255.0, 0.0, 1.0)
    lit_weight = np.clip(1.05 - 0.75 * lit_grad - 0.35 * yn, 0.15, 0.80)
    rim_boost = rim * lit_weight * 10.0
    front_sub[:, :, 0] = np.clip(front_sub[:, :, 0] + rim_boost, 0, 252)
    front_sub[:, :, 1] = np.clip(front_sub[:, :, 1] + rim_boost, 0, 250)
    front_sub[:, :, 2] = np.clip(front_sub[:, :, 2] + rim_boost * 0.9, 0, 246)

    out_u8 = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    out_u8[:, :, 0:3] = np.clip(edge_canvas[:, :, 0:3], 0, 255).astype(np.uint8)
    out_u8[:, :, 3] = np.clip(edge_canvas[:, :, 3] * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGBA"), pad, pad


def add_shadow_layer(
    scene_rgb: np.ndarray,
    shadow_alpha: np.ndarray,
    shadow_color_rgb: tuple[float, float, float],
) -> None:
    """Multiply-tinted realistic shadow blend in-place (preserves wood/carpet warmth)."""
    a = np.clip(shadow_alpha, 0.0, 0.92)[:, :, None]
    sr, sg, sb = shadow_color_rgb
    target = np.empty_like(scene_rgb)
    target[:, :, 0] = scene_rgb[:, :, 0] * (sr / 255.0)
    target[:, :, 1] = scene_rgb[:, :, 1] * (sg / 255.0)
    target[:, :, 2] = scene_rgb[:, :, 2] * (sb / 255.0)
    scene_rgb[:] = scene_rgb * (1.0 - a) + target * a


def compute_piece_bottom_span(alpha_u8: np.ndarray) -> tuple[int, int, int]:
    """Find exact bottom contact row and horizontal contact span [x_left, x_right] of a die-cut silhouette."""
    h, w = alpha_u8.shape
    ys = np.where(alpha_u8.max(axis=1) > 40)[0]
    bottom_y = int(ys.max()) if len(ys) > 0 else h - 1
    band_top = max(0, bottom_y - max(5, int(round(h * 0.015))))
    band = alpha_u8[band_top : bottom_y + 1, :] > 40
    xs = np.where(band.any(axis=0))[0]
    if len(xs) == 0:
        return bottom_y, 0, w - 1
    return bottom_y, int(xs.min()), int(xs.max())


def render_natural_room_shadows(
    scene_rgb: np.ndarray,
    placements: list[dict[str, Any]],
    wall_floor_y: int,
    shadow_dir_x: float = 1.0,
) -> None:
    """
    Synthesize physically grounded, ultra-soft studio shadows matching the room's natural light:
      1) Very soft diffused back-wall ambient occlusion / shadow (clipped strictly to y <= wall_floor_y)
      2) Soft diffused directional floor cast shadow (gently stretching back toward shadow_dir_x)
      3) Tight, grounded dark contact shadow directly hugging the floor under each standee base
    """
    H, W = scene_rgb.shape[:2]

    wall_shadow_acc = np.zeros((H, W), dtype=np.float32)
    floor_cast_acc = np.zeros((H, W), dtype=np.float32)
    floor_penumbra_acc = np.zeros((H, W), dtype=np.float32)
    contact_ao_acc = np.zeros((H, W), dtype=np.float32)

    for p in placements:
        alpha_u8 = np.asarray(p["rgba"].split()[-1], dtype=np.uint8)
        ph, pw = alpha_u8.shape
        x0 = p["x"]
        y0 = p["y"]
        bottom_rel, bx_l, bx_r = compute_piece_bottom_span(alpha_u8)
        ground_y = y0 + bottom_rel
        depth_from_wall = max(35.0, float(ground_y - wall_floor_y))

        # --- Layer 1: Soft Diffused Back-Wall AO & Gentle Cast Shadow (y <= wall_floor_y) ---
        # Top cove wash + right sheer curtain produces a very soft, understated AO & gentle drift toward shadow_dir_x
        shift_x = int(round((16.0 + depth_from_wall * 0.16) * shadow_dir_x))
        shift_y = int(round(6.0 + depth_from_wall * 0.08))
        wall_sil = np.zeros((H, W), dtype=np.float32)
        src_x0 = max(0, x0 + shift_x)
        src_y0 = max(0, y0 + shift_y)
        src_x1 = min(W, x0 + shift_x + pw)
        src_y1 = min(H, y0 + shift_y + ph)
        if src_x1 > src_x0 and src_y1 > src_y0:
            crop_a = alpha_u8[
                src_y0 - (y0 + shift_y) : src_y1 - (y0 + shift_y),
                src_x0 - (x0 + shift_x) : src_x1 - (x0 + shift_x),
            ]
            wall_sil[src_y0:src_y1, src_x0:src_x1] = crop_a.astype(np.float32) / 255.0

        sigma_wall = 24.0 + depth_from_wall * 0.10
        wall_blur = cv2.GaussianBlur(wall_sil, (0, 0), sigmaX=sigma_wall, sigmaY=sigma_wall)
        wall_blur[wall_floor_y:, :] = 0.0
        wall_shadow_acc = np.maximum(wall_shadow_acc, wall_blur * 0.11)

        # --- Layer 2: Ultra-Soft Diffused Directional Carpet Cast Shadow ---
        # Soft overhead wash + diffused curtain light -> short, gentle, ultra-soft directional floor shadow
        shear_x = 0.20 * shadow_dir_x
        squash_y = 0.13
        src_pts = np.float32([[0.0, float(bottom_rel)], [float(pw), float(bottom_rel)], [0.0, 0.0]])
        dst_pts = np.float32(
            [
                [float(x0), float(ground_y)],
                [float(x0 + pw), float(ground_y)],
                [float(x0) + float(ph) * shear_x, float(ground_y) - float(ph) * squash_y],
            ]
        )
        M = cv2.getAffineTransform(src_pts, dst_pts)
        proj = cv2.warpAffine(
            alpha_u8.astype(np.float32) / 255.0,
            M,
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        yy_grid = np.arange(H, dtype=np.float32)[:, None]
        dist_back = np.clip((ground_y - yy_grid) / max(24.0, ph * squash_y), 0.0, 1.0)
        near_proj = cv2.GaussianBlur(proj, (0, 0), sigmaX=10.0, sigmaY=5.5)
        far_proj = cv2.GaussianBlur(proj, (0, 0), sigmaX=24.0, sigmaY=13.0)
        cast_mix = near_proj * (1.0 - dist_back) + far_proj * dist_back
        cast_fade = np.clip(1.0 - 0.65 * dist_back, 0.18, 1.0)
        cast_mix *= cast_fade * 0.22
        cast_mix[:wall_floor_y, :] = 0.0
        floor_cast_acc = np.clip(floor_cast_acc + cast_mix * 0.85, 0.0, 0.30)

        # Soft carpet ambient cushion directly around standee footprint (slightly shifted toward shadow_dir_x)
        cx_base = x0 + (bx_l + bx_r) // 2
        half_span = max(18, (bx_r - bx_l) // 2)
        pen = np.zeros((H, W), dtype=np.float32)
        cv2.ellipse(
            pen,
            (cx_base + int(round(10 * shadow_dir_x)), ground_y + 4),
            (half_span + 20, max(11, int(round(half_span * 0.14)))),
            0,
            0,
            360,
            1.0,
            -1,
            lineType=cv2.LINE_AA,
        )
        pen = cv2.GaussianBlur(pen, (0, 0), sigmaX=18.0, sigmaY=9.0)
        pen[:wall_floor_y, :] = 0.0
        floor_penumbra_acc = np.maximum(floor_penumbra_acc, pen * 0.25)

        # --- Layer 3: Tight Soft-Edged Contact Shadow Hugging Short-Pile Carpet ---
        c_tight = np.zeros((H, W), dtype=np.float32)
        x_l = max(0, x0 + bx_l - 2)
        x_r = min(W - 1, x0 + bx_r + 2)
        cv2.line(c_tight, (x_l, ground_y), (x_r, ground_y), 1.0, thickness=5, lineType=cv2.LINE_AA)
        c_tight_blur = cv2.GaussianBlur(c_tight, (0, 0), sigmaX=4.2, sigmaY=2.3)

        c_mid = np.zeros((H, W), dtype=np.float32)
        off_l = -2 if shadow_dir_x > 0 else -11
        off_r = 11 if shadow_dir_x > 0 else 2
        cv2.line(c_mid, (max(0, x_l + off_l), ground_y + 2), (min(W - 1, x_r + off_r), ground_y + 1), 1.0, thickness=9, lineType=cv2.LINE_AA)
        c_mid_blur = cv2.GaussianBlur(c_mid, (0, 0), sigmaX=11.0, sigmaY=4.8)

        contact_comb = np.clip(c_tight_blur * 0.72 + c_mid_blur * 0.30, 0.0, 0.80)
        contact_comb[:wall_floor_y, :] = 0.0
        contact_ao_acc = np.maximum(contact_ao_acc, contact_comb)

    add_shadow_layer(scene_rgb, wall_shadow_acc, (124.0, 117.0, 108.0))
    add_shadow_layer(scene_rgb, floor_cast_acc, (104.0, 95.0, 84.0))
    add_shadow_layer(scene_rgb, floor_penumbra_acc, (98.0, 89.0, 78.0))
    add_shadow_layer(scene_rgb, contact_ao_acc, (54.0, 46.0, 38.0))


def composite_rgba_onto_rgb(
    dst_rgb: np.ndarray,
    src_rgba: Image.Image,
    x: int,
    y: int,
    cast_depth_shadow_onto_prev: bool = False,
    shadow_dir_x: float = -1.0,
) -> None:
    """Alpha-composite an RGBA layer onto float32 RGB canvas, with optional subtle depth shadow onto board behind."""
    H, W = dst_rgb.shape[:2]
    src = np.asarray(src_rgba, dtype=np.float32)
    sh, sw = src.shape[:2]

    if cast_depth_shadow_onto_prev:
        sil = np.zeros((H, W), dtype=np.float32)
        ox = int(round(10 * shadow_dir_x))
        oy = 4
        sx0, sy0 = max(0, x + ox), max(0, y + oy)
        sx1, sy1 = min(W, x + ox + sw), min(H, y + oy + sh)
        if sx1 > sx0 and sy1 > sy0:
            crop = src[sy0 - (y + oy) : sy1 - (y + oy), sx0 - (x + ox) : sx1 - (x + ox), 3] / 255.0
            sil[sy0:sy1, sx0:sx1] = crop
        sil = cv2.GaussianBlur(sil, (0, 0), sigmaX=12.0, sigmaY=12.0)
        add_shadow_layer(dst_rgb, sil * 0.16, (96.0, 86.0, 76.0))

    dx0 = max(0, x)
    dy0 = max(0, y)
    dx1 = min(W, x + sw)
    dy1 = min(H, y + sh)
    if dx1 <= dx0 or dy1 <= dy0:
        return

    crop = src[dy0 - y : dy1 - y, dx0 - x : dx1 - x]
    a = (crop[:, :, 3:4]) / 255.0
    dst_rgb[dy0:dy1, dx0:dx1] = crop[:, :, 0:3] * a + dst_rgb[dy0:dy1, dx0:dx1] * (1.0 - a)


# ---------------------------------------------------------------------------
# 4. Brand Diagonal Watermark + Restrained Bottom Frosted Boundary Bar
# ---------------------------------------------------------------------------

def load_studio_font(project_root: Path, defaults: dict[str, Any], size_px: int) -> ImageFont.FreeTypeFont:
    # Always prefer ResourceHanRoundedCN-Bold.ttf for uniform studio watermark & UI chrome (full CJK + · glyph coverage)
    candidates = [project_root / "assets" / "fonts" / "ResourceHanRoundedCN-Bold.ttf"]
    font_file = str((defaults.get("typography") or {}).get("nickname_font_file") or "").strip()
    if font_file:
        candidates.append(project_root / "assets" / "fonts" / font_file)
    for p in candidates:
        if p.exists():
            return ImageFont.truetype(str(p), size=size_px)
    return ImageFont.load_default()


def draw_spaced_text(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    center_y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    tracking: float = 1.0,
) -> tuple[float, float]:
    """Draw horizontally centered text with custom letter tracking; returns (total_w, text_h)."""
    advances = []
    for ch in text:
        bbox = font.getbbox(ch)
        adv = font.getlength(ch) if hasattr(font, "getlength") else (bbox[2] - bbox[0])
        advances.append(adv)
    total_w = sum(advances) + tracking * max(0, len(text) - 1)
    sample_bbox = font.getbbox("Hg形")
    text_h = sample_bbox[3] - sample_bbox[1]

    cur_x = center_x - total_w / 2.0
    y_top = center_y - text_h / 2.0 - sample_bbox[1]
    for ch, adv in zip(text, advances):
        draw.text((cur_x, y_top), ch, font=font, fill=fill)
        cur_x += adv + tracking
    return total_w, text_h


def apply_diagonal_watermark(
    img_rgb: Image.Image,
    project_root: Path,
    defaults: dict[str, Any],
    wm_cfg: dict[str, Any],
) -> Image.Image:
    """Apply consistent studio diagonal semi-transparent watermark matching watermark_config.json."""
    W, H = img_rgb.size
    wm_text = str(wm_cfg.get("watermark_text") or wm_cfg.get("brand_name") or "FORM & MOOD · 形绪视觉").strip()
    angle_deg = float(wm_cfg.get("angle_deg", -28))
    opacity = float(wm_cfg.get("opacity", 0.14))
    scene_opacity = min(opacity, 0.125)
    r, g, b = wm_cfg.get("text_color_rgb", [74, 118, 158])
    scale = W / 1080.0
    font_size = max(18, int(round(int(wm_cfg.get("font_size_px", 21)) * scale)))
    step_x = int(round(int(wm_cfg.get("tile_spacing_x", 500)) * scale))
    step_y = int(round(int(wm_cfg.get("tile_spacing_y", 230)) * scale))

    font = load_studio_font(project_root, defaults, font_size)

    diag = int(math.ceil(math.hypot(W, H))) + 240
    wm_layer = Image.new("RGBA", (diag, diag), (0, 0, 0, 0))
    draw = ImageDraw.Draw(wm_layer)
    fill = (int(r), int(g), int(b), int(round(255 * scene_opacity)))

    row_idx = 0
    for ty in range(-step_y, diag + step_y, step_y):
        x_shift = (step_x // 2) if (row_idx % 2 == 1) else 0
        for tx in range(-step_x, diag + step_x, step_x):
            draw.text((tx + x_shift, ty), wm_text, font=font, fill=fill)
        row_idx += 1

    rotated = wm_layer.rotate(-angle_deg, resample=Image.Resampling.BICUBIC, expand=False)
    cx = (diag - W) // 2
    cy = (diag - H) // 2
    cropped_wm = rotated.crop((cx, cy, cx + W, cy + H))

    # Gently fade watermark out only over the bottom frosted bar zone
    wm_arr = np.asarray(cropped_wm, dtype=np.float32)
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    bot_fade = np.clip((0.925 - yy) / 0.04, 0.0, 1.0)
    wm_arr[:, :, 3] *= bot_fade
    cropped_wm = Image.fromarray(np.clip(wm_arr, 0, 255).astype(np.uint8), mode="RGBA")

    return Image.alpha_composite(img_rgb.convert("RGBA"), cropped_wm).convert("RGB")


def apply_bottom_frosted_bar(
    img_rgb: Image.Image,
    project_root: Path,
    defaults: dict[str, Any],
    set_id: str,
    set_name: str,
    custom_footer: str = "",
) -> Image.Image:
    """
    Overlay a restrained bottom frosted glass boundary declaration bar (well below standee feet):
      YS-03 吐司果酱生日 · 1:1 物理比例示意｜仅售电子设计稿，不含气球/道具等实体
    """
    W, H = img_rgb.size
    out = img_rgb.convert("RGBA")

    bar_h = max(56, int(round(H * 0.032)))
    bar_margin_x = int(round(W * 0.05))
    bar_bottom_margin = int(round(H * 0.025))
    bx0 = bar_margin_x
    bx1 = W - bar_margin_x
    by1 = H - bar_bottom_margin
    by0 = by1 - bar_h
    radius = bar_h // 2

    region = out.crop((bx0, by0, bx1, by1)).convert("RGB")
    blurred = region.filter(ImageFilter.GaussianBlur(radius=14))
    tint = Image.new("RGB", blurred.size, (250, 246, 239))
    frosted = Image.blend(blurred, tint, alpha=0.68).convert("RGBA")

    pill_mask = Image.new("L", (bx1 - bx0, by1 - by0), 0)
    pm_draw = ImageDraw.Draw(pill_mask)
    pm_draw.rounded_rectangle([0, 0, bx1 - bx0 - 1, by1 - by0 - 1], radius=radius, fill=240)
    frosted.putalpha(pill_mask)

    bar_shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bs_draw = ImageDraw.Draw(bar_shadow)
    bs_draw.rounded_rectangle([bx0, by0 + 3, bx1, by1 + 3], radius=radius, fill=(45, 34, 24, 24))
    bar_shadow = bar_shadow.filter(ImageFilter.GaussianBlur(radius=6))
    out = Image.alpha_composite(out, bar_shadow)
    out.alpha_composite(frosted, dest=(bx0, by0))

    ui_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ui_draw = ImageDraw.Draw(ui_layer)
    ui_draw.rounded_rectangle(
        [bx0, by0, bx1 - 1, by1 - 1],
        radius=radius,
        outline=(255, 255, 255, 170),
        width=2,
    )

    footer_text = (
        custom_footer.strip()
        if custom_footer.strip()
        else f"{set_id} {set_name} · 1:1 物理比例示意｜仅售电子设计稿，不含气球/道具等实体"
    )
    # Auto-fit restrained font size to fit comfortably inside pill padding
    max_text_w = (bx1 - bx0) - 64
    font_size = max(18, int(round(W * 0.0155)))
    font = load_studio_font(project_root, defaults, font_size)
    while font_size > 14:
        est_w = sum(
            (font.getlength(ch) if hasattr(font, "getlength") else (font.getbbox(ch)[2] - font.getbbox(ch)[0]))
            for ch in footer_text
        ) + 0.8 * max(0, len(footer_text) - 1)
        if est_w <= max_text_w:
            break
        font_size -= 1
        font = load_studio_font(project_root, defaults, font_size)

    draw_spaced_text(
        ui_draw,
        center_x=W / 2.0,
        center_y=(by0 + by1) / 2.0,
        text=footer_text,
        font=font,
        fill=(56, 48, 42, 232),
        tracking=0.8,
    )
    out = Image.alpha_composite(out, ui_layer)
    return out.convert("RGB")


# ---------------------------------------------------------------------------
# 5. Scene Composition Orchestrator (Exact 1:1 Physical Ratio)
# ---------------------------------------------------------------------------

def render_scene_for_order(
    project_root: Path,
    set_id: str,
    order_id: str,
    width: int = 1500,
    height: int = 2000,
    bg_image: Path | None = None,
    floor_y_ratio: float = 0.79,
    wall_y_ratio: float = 0.770,
    width_fill: float = 0.74,
    x_center_ratio: float = 0.512,
    gap_mm: float = 60.0,
    light_side: str = "right",
    output_path: Path | None = None,
) -> dict[str, Any]:
    _, defaults = load_sku_defaults(project_root, set_id)
    op = get_order_paths(project_root, set_id, order_id)
    prefix = order_prefix(set_id, order_id)
    output_dir = op["output_dir"]

    wm_cfg_path = project_root / "assets" / "watermark_logo" / "watermark_config.json"
    wm_cfg = load_json(wm_cfg_path) if wm_cfg_path.exists() else {}

    resolved_bg = bg_image if bg_image is not None else (project_root / DEFAULT_SCENE_REL)

    # 1) Extract exact 1:1 die-cut RGBA pieces from finished print PNGs + 1:1 cutline SVGs
    pieces_cfg = defaults["pieces"]
    cutouts: dict[str, dict[str, Any]] = {}
    for pkey, pcfg in pieces_cfg.items():
        print_png = output_dir / f"{prefix}_{pkey}_print.png"
        cutline_svg = output_dir / f"{prefix}_{pkey}_cutline.svg"
        cutouts[pkey] = extract_diecut_piece_rgba(print_png, cutline_svg, pcfg)

    # 2) Compute clean real-scale 1:1 physical layout in mm (single uniform px_per_mm scale!)
    piece_keys = list(pieces_cfg.keys())
    layout_plan: list[dict[str, Any]] = []
    is_ys04_notebook = set(piece_keys) == {"left_page", "right_page", "standee_binder_rings"}
    if is_ys04_notebook:
        # YS-04: Assembled giant open spiral notebook (left_page + 76mm binding gap + right_page;
        # 7 colorful 3D binder rings extracted individually and mounted across the exact punch holes!)
        asm = defaults.get("assembly_meta") or {}
        asm_gap_mm = float(asm.get("assembled_gap_mm", 76.0))
        w_left = cutouts["left_page"]["actual_w_mm"]
        w_right = cutouts["right_page"]["actual_w_mm"]
        total_w_mm = w_left + asm_gap_mm + w_right
        layout_plan = [
            {"key": "left_page", "x_mm": 0.0, "z_order": 0, "ground_offset_px": 0, "depth_shadow": False},
            {"key": "right_page", "x_mm": w_left + asm_gap_mm, "z_order": 1, "ground_offset_px": 0, "depth_shadow": False},
        ]
    elif set(piece_keys) == {"main_toast", "standee_spoon", "standee_jam_jar", "standee_fork"}:
        # YS-03: 4-piece side-by-side toast & jam party set
        cur_x_mm = 0.0
        for idx, key in enumerate(["standee_spoon", "main_toast", "standee_jam_jar", "standee_fork"]):
            layout_plan.append({"key": key, "x_mm": cur_x_mm, "z_order": idx, "ground_offset_px": 0, "depth_shadow": False})
            cur_x_mm += cutouts[key]["actual_w_mm"] + gap_mm
        total_w_mm = max(1.0, cur_x_mm - gap_mm)
    elif set(piece_keys) == {"main_board", "left_spoon", "right_fork"}:
        # YS-01: 3-piece 1st-birthday cake set (left spoon + 2.1m hero cake + right fork)
        cur_x_mm = 0.0
        for idx, key in enumerate(["left_spoon", "main_board", "right_fork"]):
            layout_plan.append({"key": key, "x_mm": cur_x_mm, "z_order": idx, "ground_offset_px": 0, "depth_shadow": False})
            cur_x_mm += cutouts[key]["actual_w_mm"] + max(gap_mm, 65.0)
        total_w_mm = max(1.0, cur_x_mm - max(gap_mm, 65.0))
    elif set(piece_keys) == {"main_board", "standee_left_apple", "standee_top_slice", "standee_right_stack"}:
        # YS-02: 4-piece Christmas apple set (left apple + 2.0m main board + right 6-slice stack,
        # with the compact 32cm apple wedge placed slightly forward in front of main_board's blank bottom-right corner)
        w_left = cutouts["standee_left_apple"]["actual_w_mm"]
        w_main = cutouts["main_board"]["actual_w_mm"]
        w_slice = cutouts["standee_top_slice"]["actual_w_mm"]
        w_right = cutouts["standee_right_stack"]["actual_w_mm"]
        side_gap = 48.0
        x_left = 0.0
        x_main = x_left + w_left + side_gap
        x_right = x_main + w_main + side_gap
        # Place 32cm apple slice neatly in front of main_board's clean bottom-right negative space (0 text overlap)
        x_slice = x_main + w_main - w_slice * 0.92
        total_w_mm = x_right + w_right
        layout_plan = [
            {"key": "main_board", "x_mm": x_main, "z_order": 0, "ground_offset_px": 0, "depth_shadow": False},
            {"key": "standee_left_apple", "x_mm": x_left, "z_order": 1, "ground_offset_px": 2, "depth_shadow": False},
            {"key": "standee_right_stack", "x_mm": x_right, "z_order": 1, "ground_offset_px": 2, "depth_shadow": False},
            {"key": "standee_top_slice", "x_mm": x_slice, "z_order": 2, "ground_offset_px": 14, "depth_shadow": True},
        ]
    elif set(piece_keys) == {
        "main_clipboard",
        "standee_left_tree",
        "standee_animal_trio",
        "standee_right_arch_lion",
        "standee_right_tree",
    }:
        # YS-06: 5-piece layered forest clipboard & storybook animal friends assembly
        w_ltree = cutouts["standee_left_tree"]["actual_w_mm"]
        w_clip = cutouts["main_clipboard"]["actual_w_mm"]
        w_trio = cutouts["standee_animal_trio"]["actual_w_mm"]
        w_arch = cutouts["standee_right_arch_lion"]["actual_w_mm"]
        w_rtree = cutouts["standee_right_tree"]["actual_w_mm"]
        x_ltree = 0.0
        x_clip = x_ltree + w_ltree * 0.86
        # Curved arch with yellow lion attaches near upper-right edge of clipboard so lion peeks ABOVE bunny ears
        x_arch = x_clip + w_clip * 0.88
        # Animal trio stands warmly in front of lower-right clipboard (below HAPPY BIRTHDAY)
        x_trio = x_clip + w_clip * 0.42
        # Small mint pine tree anchors the far-right foreground
        x_rtree = x_arch + w_arch * 0.56
        total_w_mm = max(x_arch + w_arch, x_trio + w_trio, x_rtree + w_rtree)
        layout_plan = [
            {"key": "standee_right_arch_lion", "x_mm": x_arch, "z_order": 0, "ground_offset_px": -175, "depth_shadow": False},
            {"key": "main_clipboard", "x_mm": x_clip, "z_order": 1, "ground_offset_px": 0, "depth_shadow": False},
            {"key": "standee_left_tree", "x_mm": x_ltree, "z_order": 2, "ground_offset_px": 6, "depth_shadow": True},
            {"key": "standee_right_tree", "x_mm": x_rtree, "z_order": 2, "ground_offset_px": 8, "depth_shadow": True},
            {"key": "standee_animal_trio", "x_mm": x_trio, "z_order": 3, "ground_offset_px": 14, "depth_shadow": True},
        ]
    else:
        cur_x_mm = 0.0
        for idx, key in enumerate(piece_keys):
            layout_plan.append({"key": key, "x_mm": cur_x_mm, "z_order": idx, "ground_offset_px": 0, "depth_shadow": False})
            cur_x_mm += cutouts[key]["actual_w_mm"] + gap_mm
        total_w_mm = max(1.0, cur_x_mm - gap_mm)

    max_h_mm = max(cutouts[item["key"]]["actual_h_mm"] for item in layout_plan)

    # Uniform physical scale fitting target width fraction AND realistic ~3.1-3.2m hotel wall height (~68% max)
    usable_w = width * width_fill
    usable_h = height * 0.425  # 850 px max on 2000 px -> ~68% of 1250 px clean wall (2.1m board in 3.1m room)
    px_per_mm = min(usable_w / total_w_mm, usable_h / max_h_mm)

    wall_floor_y = int(round(height * wall_y_ratio))
    base_ground_y = int(round(height * floor_y_ratio))
    # Shadow goes opposite primary window light side (+1 right for left window; -1 left for right window)
    shadow_dir_x = 1.0 if light_side.lower() == "left" else -1.0

    # 3) Load real room backdrop
    bg_pil = load_scene_bg_image(resolved_bg, width, height)
    scene_rgb = np.asarray(bg_pil, dtype=np.float32).copy()

    # 4) Scale all pieces uniformly with exact px_per_mm, aligned level on floor_y
    group_w_px = total_w_mm * px_per_mm
    group_x0 = width * x_center_ratio - group_w_px / 2.0
    # Safety clamp so no piece ever encroaches on left wood slats (<12.8%) or right curtain (>89.5%)
    min_x_wall = width * 0.130
    max_x_wall = width * 0.892
    if group_w_px <= (max_x_wall - min_x_wall):
        group_x0 = max(min_x_wall, min(max_x_wall - group_w_px, group_x0))
    else:
        group_x0 = max(24.0, min(width - 24.0 - group_w_px, group_x0))

    kt_thickness_px = max(3, int(round(5.2 * px_per_mm)))

    placements: list[dict[str, Any]] = []
    for item in sorted(layout_plan, key=lambda d: d["z_order"]):
        key = item["key"]
        co = cutouts[key]
        target_w = max(8, int(round(co["actual_w_mm"] * px_per_mm)))
        target_h = max(8, int(round(co["actual_h_mm"] * px_per_mm)))
        scaled_rgba = co["rgba"].resize((target_w, target_h), Image.Resampling.LANCZOS)

        alpha_u8 = np.asarray(scaled_rgba.split()[-1], dtype=np.uint8)
        bottom_rel, bx_l, bx_r = compute_piece_bottom_span(alpha_u8)

        piece_ground_y = base_ground_y + int(item.get("ground_offset_px", 0))
        px_x = int(round(group_x0 + item["x_mm"] * px_per_mm))
        px_y = piece_ground_y - bottom_rel

        board_rgba, pad_x, pad_y = render_5mm_kt_board_layer(
            scaled_rgba,
            thickness_px=kt_thickness_px,
            shadow_dir_x=shadow_dir_x,
        )

        placements.append(
            {
                "key": key,
                "z_order": item["z_order"],
                "x": px_x,
                "y": px_y,
                "w": target_w,
                "h": target_h,
                "ground_y": piece_ground_y,
                "bx_l": bx_l,
                "bx_r": bx_r,
                "rgba": scaled_rgba,
                "board_rgba": board_rgba,
                "pad_x": pad_x,
                "pad_y": pad_y,
                "depth_shadow": bool(item.get("depth_shadow", False)),
                "trim_mm": (co["trim_w_mm"], co["trim_h_mm"]),
                "cut_mm": (round(co["cut_w_mm"], 1), round(co["cut_h_mm"], 1)),
            }
        )

    # 5) Render physically grounded room shadows (wall AO, soft floor cast, tight contact shadow)
    render_natural_room_shadows(
        scene_rgb,
        placements,
        wall_floor_y=wall_floor_y,
        shadow_dir_x=shadow_dir_x,
    )

    # 5b) YS-04 assembled mode: realistic deep ambient-occlusion shadow trapped inside the narrow 7cm binding gap!
    if is_ys04_notebook:
        lp = next(p for p in placements if p["key"] == "left_page")
        rp = next(p for p in placements if p["key"] == "right_page")
        H, W = scene_rgb.shape[:2]
        gap_x0 = max(0, lp["x"] + lp["w"] - 4)
        gap_x1 = min(W, rp["x"] + 4)
        gap_y0 = max(0, lp["y"] + 2)
        gap_y1 = min(H, lp["ground_y"] + 4)
        if gap_x1 > gap_x0 and gap_y1 > gap_y0:
            gap_ao = np.zeros((H, W), dtype=np.float32)
            # Stronger trapped ambient shadow inside the deep narrow slot between the two 2m boards
            gap_ao[gap_y0:gap_y1, gap_x0:gap_x1] = 1.0
            gap_ao = cv2.GaussianBlur(gap_ao, (0, 0), sigmaX=7.0, sigmaY=8.0)
            # Gradually slightly deeper toward bottom where floor/board blocks ceiling cove light
            yy_norm = np.clip((np.arange(H, dtype=np.float32)[:, None] - gap_y0) / max(1.0, float(gap_y1 - gap_y0)), 0.0, 1.0)
            gap_ao *= (0.36 + 0.16 * yy_norm)
            add_shadow_layer(scene_rgb, gap_ao, (72.0, 64.0, 56.0))

    # 6) Composite 5mm matte KT boards cleanly onto scene (back-to-front)
    for p in placements:
        composite_rgba_onto_rgb(
            scene_rgb,
            p["board_rgba"],
            x=p["x"] - p["pad_x"],
            y=p["y"] - p["pad_y"],
            cast_depth_shadow_onto_prev=p["depth_shadow"],
            shadow_dir_x=shadow_dir_x,
        )

    # 6b) YS-04 assembled mode: mount the 7 extracted 3D matte cylindrical binder rings curling INTO the punch holes!
    if is_ys04_notebook:
        ring_png = output_dir / f"{prefix}_standee_binder_rings_print.png"
        ring_svg = output_dir / f"{prefix}_standee_binder_rings_cutline.svg"
        rings = extract_multi_cutout_pieces_rgba(ring_png, ring_svg, pieces_cfg["standee_binder_rings"])
        asm = defaults.get("assembly_meta") or {}
        hole_ys = list(asm.get("hole_y_mm") or [455.0, 655.0, 855.0, 1055.0, 1255.0, 1455.0, 1655.0])
        lp = next(p for p in placements if p["key"] == "left_page")
        rp = next(p for p in placements if p["key"] == "right_page")
        bleed_mm = float(pieces_cfg["left_page"].get("bleed_mm", 10.0))
        hole_inset_mm = float(asm.get("hole_inset_from_inner_trim_mm", 78.0))
        seam_cx = ((lp["x"] + lp["w"]) + rp["x"]) / 2.0

        # True hole-insertion width: ends stop near hole centers so dark black hole crescents wrap around BOTH tips!
        left_hole_cx = (lp["x"] + lp["w"]) - hole_inset_mm * px_per_mm
        right_hole_cx = rp["x"] + hole_inset_mm * px_per_mm
        mounted_rw = max(12, int(round((right_hole_cx - left_hole_cx) + 6.0 * px_per_mm)))

        H, W = scene_rgb.shape[:2]
        for ring_item, hy_canvas_mm in zip(rings, hole_ys):
            rh = max(6, int(round(ring_item["actual_h_mm"] * px_per_mm * 0.90)))
            ring_scaled = ring_item["rgba"].resize((mounted_rw, rh), Image.Resampling.LANCZOS)

            # Apply subtle 3D curved-tube end shading & ambient exposure match so tips genuinely curve INTO the holes
            rarr = np.asarray(ring_scaled, dtype=np.float32)
            rx_n = np.linspace(-1.0, 1.0, mounted_rw, dtype=np.float32)[None, :]
            # Soft cylindrical curvature darkening at far left/right tips where ring dives into the punch holes
            end_curve = 1.0 - 0.24 * (np.abs(rx_n) ** 3.2)
            # Gentle room light match (brighter right curtain, slightly shaded left)
            room_lit = 0.97 + 0.04 * (rx_n if shadow_dir_x < 0 else -rx_n)
            mod = (end_curve * room_lit)[:, :, None]
            rarr[:, :, 0:3] = np.clip(rarr[:, :, 0:3] * mod, 0, 245)
            ring_shaded = Image.fromarray(rarr.astype(np.uint8), mode="RGBA")

            rx0 = int(round(seam_cx - mounted_rw / 2.0))
            ry_center = lp["y"] + (float(hy_canvas_mm) - bleed_mm) * px_per_mm
            ry0 = int(round(ry_center - rh / 2.0))

            # Realistic downward + slight-left cast shadow onto pages & deep inside the center binding gap
            sh = np.zeros((H, W), dtype=np.float32)
            ring_a = np.asarray(ring_shaded.split()[-1], dtype=np.float32) / 255.0
            sx0 = rx0 + int(round(2.5 * shadow_dir_x))
            sy0 = ry0 + 7
            dx0, dy0 = max(0, sx0), max(0, sy0)
            dx1, dy1 = min(W, sx0 + mounted_rw), min(H, sy0 + rh)
            if dx1 > dx0 and dy1 > dy0:
                sh[dy0:dy1, dx0:dx1] = ring_a[dy0 - sy0 : dy1 - sy0, dx0 - sx0 : dx1 - sx0]
            sh = cv2.GaussianBlur(sh, (0, 0), sigmaX=5.5, sigmaY=5.0)
            add_shadow_layer(scene_rgb, sh * 0.42, (42.0, 35.0, 28.0))

            # Tight AO dark crease directly under the ring's lower rim
            sh_tight = np.zeros((H, W), dtype=np.float32)
            sy_t = ry0 + 3
            dy0_t, dy1_t = max(0, sy_t), min(H, sy_t + rh)
            dx0_t, dx1_t = max(0, rx0), min(W, rx0 + mounted_rw)
            if dx1_t > dx0_t and dy1_t > dy0_t:
                sh_tight[dy0_t:dy1_t, dx0_t:dx1_t] = ring_a[dy0_t - sy_t : dy1_t - sy_t, dx0_t - rx0 : dx1_t - rx0]
            sh_tight = cv2.GaussianBlur(sh_tight, (0, 0), sigmaX=2.2, sigmaY=2.0)
            add_shadow_layer(scene_rgb, sh_tight * 0.30, (32.0, 26.0, 20.0))

            composite_rgba_onto_rgb(scene_rgb, ring_shaded, x=rx0, y=ry0)

    final_rgb = Image.fromarray(np.clip(scene_rgb, 0, 255).astype(np.uint8), mode="RGB")

    # Resolve concise display title for bottom bar (avoids verbose engineering suffixes)
    raw_name = str(defaults.get("set_name") or set_id).strip()
    short_name = raw_name.split("（")[0].split("·")[0].strip() if len(raw_name) > 14 else raw_name

    # 7) Overlay diagonal brand watermark + restrained bottom frosted boundary bar
    final_rgb = apply_diagonal_watermark(final_rgb, project_root, defaults, wm_cfg)
    final_rgb = apply_bottom_frosted_bar(
        final_rgb,
        project_root=project_root,
        defaults=defaults,
        set_id=set_id,
        set_name=short_name,
    )

    # 8) Save isolated preview PNG + lightweight JPG
    slug_upper = sku_slug(set_id).upper()
    out_png = output_path or (op["xhs_dir"] / "scene_mockups" / f"{slug_upper}_scene_preview.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    final_rgb.save(out_png, format="PNG", optimize=True)

    out_jpg = out_png.with_suffix(".jpg")
    final_rgb.save(out_jpg, format="JPEG", quality=90, optimize=True, progressive=True)

    return {
        "png_path": out_png,
        "jpg_path": out_jpg,
        "size_px": (width, height),
        "px_per_mm": round(px_per_mm, 4),
        "wall_floor_y": wall_floor_y,
        "base_ground_y": base_ground_y,
        "group_span_px": (round(group_x0), round(group_x0 + group_w_px)),
        "bg_path": resolved_bg,
        "light_side": light_side,
        "pieces": [
            {
                "key": p["key"],
                "trim_mm": p["trim_mm"],
                "cut_mm": p["cut_mm"],
                "rendered_px": (p["w"], p["h"]),
                "bbox_px": (p["x"], p["y"], p["x"] + p["w"], p["y"] + p["h"]),
            }
            for p in placements
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render a 1:1 physical-scale 3:4 studio scene mockup from finished print outputs & 1:1 cutlines."
    )
    parser.add_argument("--set", dest="set_id", default="YS-03", help="Product SKU ID (default: YS-03)")
    parser.add_argument("--order", dest="order_id", default="TEST_001", help="Order ID (default: TEST_001)")
    parser.add_argument(
        "--bg-image",
        type=Path,
        default=None,
        help="Optional room background image path (default: assets/scenes/hotel_private_room_3x4.jpg)",
    )
    parser.add_argument(
        "--floor-y",
        type=float,
        default=0.79,
        help="Standee ground contact line ratio (0.0-1.0, default: 0.79)",
    )
    parser.add_argument(
        "--wall-y",
        type=float,
        default=0.770,
        help="Wall-floor baseboard seam ratio for shadow clipping (default: 0.770)",
    )
    parser.add_argument(
        "--width-fill",
        type=float,
        default=0.74,
        help="Target horizontal width ratio occupied by full set (default: 0.74)",
    )
    parser.add_argument(
        "--x-center",
        type=float,
        default=0.512,
        help="Horizontal center ratio of set alignment (default: 0.512)",
    )
    parser.add_argument("--gap-mm", type=float, default=60.0, help="Gap between adjacent pieces in mm (default: 60.0)")
    parser.add_argument(
        "--light-side",
        choices=("left", "right"),
        default="right",
        help="Primary window light side in background photo (default: right)",
    )
    parser.add_argument("--width", type=int, default=1500, help="Output canvas width in px (default: 1500)")
    parser.add_argument("--height", type=int, default=2000, help="Output canvas height in px (default: 2000)")
    parser.add_argument(
        "--staged-photo",
        type=Path,
        default=None,
        help="Optional pre-staged photorealistic venue image to wrap with unified studio watermark & bottom boundary bar",
    )
    parser.add_argument("--footer-note", type=str, default="", help="Optional custom bottom frosted bar text")
    parser.add_argument("--output", type=Path, default=None, help="Optional explicit output PNG path")
    args = parser.parse_args()

    project_root = get_project_root()
    if args.staged_photo is not None:
        _, defaults = load_sku_defaults(project_root, args.set_id)
        op = get_order_paths(project_root, args.set_id, args.order_id)
        wm_cfg_path = project_root / "assets" / "watermark_logo" / "watermark_config.json"
        wm_cfg = load_json(wm_cfg_path) if wm_cfg_path.exists() else {}
        staged_rgb = load_scene_bg_image(args.staged_photo, args.width, args.height)
        raw_name = str(defaults.get("set_name") or args.set_id).strip()
        short_name = raw_name.split("（")[0].split("·")[0].strip() if len(raw_name) > 14 else raw_name
        out_rgb = apply_diagonal_watermark(staged_rgb, project_root, defaults, wm_cfg)
        out_rgb = apply_bottom_frosted_bar(
            out_rgb,
            project_root=project_root,
            defaults=defaults,
            set_id=args.set_id,
            set_name=short_name,
            custom_footer=args.footer_note,
        )
        slug_upper = sku_slug(args.set_id).upper()
        out_png = args.output or (op["xhs_dir"] / "scene_mockups" / f"{slug_upper}_scene_preview.png")
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_rgb.save(out_png, format="PNG", optimize=True)
        out_jpg = out_png.with_suffix(".jpg")
        out_rgb.save(out_jpg, format="JPEG", quality=90, optimize=True, progressive=True)
        print(f"[DONE] Wrapped staged scene photo -> {out_png} ({out_png.stat().st_size/1024/1024:.2f} MB) & {out_jpg} ({out_jpg.stat().st_size/1024:.1f} KB)")
        return 0

    info = render_scene_for_order(
        project_root=project_root,
        set_id=args.set_id,
        order_id=args.order_id,
        width=args.width,
        height=args.height,
        bg_image=args.bg_image,
        floor_y_ratio=args.floor_y,
        wall_y_ratio=args.wall_y,
        width_fill=args.width_fill,
        x_center_ratio=args.x_center,
        gap_mm=args.gap_mm,
        light_side=args.light_side,
        output_path=args.output,
    )

    png_mb = info["png_path"].stat().st_size / (1024 * 1024)
    jpg_kb = info["jpg_path"].stat().st_size / 1024
    print("=" * 88)
    print(f"SCENE MOCKUP RENDERED | Set: {args.set_id} | Order: {args.order_id}")
    print("=" * 88)
    print(f"  Canvas    : {info['size_px'][0]}x{info['size_px'][1]} px (3:4) | scale = {info['px_per_mm']:.4f} px/mm")
    print(
        f"  Backdrop  : {info['bg_path']} (wall_y={info['wall_floor_y']}px, floor_y={info['base_ground_y']}px, "
        f"light={info['light_side']}, span_x={info['group_span_px']})"
    )
    for p in info["pieces"]:
        tw, th = p["trim_mm"]
        cw, ch = p["cut_mm"]
        rw, rh = p["rendered_px"]
        print(
            f"  - {p['key']:16s} | trim {tw:g}x{th:g}mm | diecut {cw}x{ch}mm -> {rw}x{rh} px | bbox={p['bbox_px']}"
        )
    print(f"  PNG Output: {info['png_path']} ({png_mb:.2f} MB)")
    print(f"  JPG Output: {info['jpg_path']} ({jpg_kb:.1f} KB)")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
