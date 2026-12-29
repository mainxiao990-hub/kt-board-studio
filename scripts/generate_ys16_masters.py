#!/usr/bin/env python3
"""
generate_ys16_masters.py - Zero-AI-Quota 3-Piece 100 DPI Print Master & Cutline Builder
for YS-16 (KT猫手账本宝宝周岁 · Hello Kitty Double-Page Notebook 1st Birthday 3-Piece Photo/Text Custom Set, ¥59).

Reads the 3 part images archived in sets/YS-16/00_raw_ingest/:
  1. YS16_02_part_main_notebook.jpg       -> main_board (2400x1660mm double-page spiral notebook backdrop;
     outer & center-seam simulated grey hairlines cleanly stripped while preserving ring shadows;
     razor-straight outer notebook edges + smooth unified closed contour; 0 interior holes)
  2. YS16_03_part_left_kitty_standee.jpg  -> standee_left_kitty (820x820mm blue-overalls Kitty + love envelope + bear;
     outer grey hairline stripped safely outside the white moat without touching Kitty's white face/ears/whiskers;
     1:1 smooth closed outer contour; 0 interior holes)
  3. YS16_04_part_right_kitty_standee.jpg -> standee_right_kitty (720x1000mm light-blue-overalls party-hat Kitty;
     outer grey hairline stripped safely; 1:1 smooth closed outer contour; 0 interior holes)

Uses local Real-ESRGAN-ncnn-vulkan (realesrgan-x4plus for main_board with photorealistic baby portraits;
realesrgan-x4plus-anime for crisp cartoon Kitty standees) with zero AI image-generation quota cost.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

from common import get_project_root, get_set_paths, mm_to_px

DPI = 100
BLEED_MM = 10.0


def upscale_realesrgan(src_img: Path, project_root: Path, model: str = "realesrgan-x4plus") -> Image.Image:
    """Upscale an input image 4x with local Real-ESRGAN-ncnn-vulkan (0 API cost)."""
    esr_exe = project_root / "tools" / "realesrgan" / "realesrgan-ncnn-vulkan.exe"
    if esr_exe.exists():
        with tempfile.TemporaryDirectory(prefix="ys16_esr_") as td:
            in_png = Path(td) / "in.png"
            out_png = Path(td) / "out.png"
            Image.open(src_img).convert("RGB").save(in_png, "PNG")
            cmd = [
                str(esr_exe),
                "-i",
                str(in_png),
                "-o",
                str(out_png),
                "-n",
                model,
                "-s",
                "4",
                "-f",
                "png",
            ]
            proc = subprocess.run(cmd, cwd=str(esr_exe.parent), capture_output=True, text=True, errors="replace")
            if proc.returncode == 0 and out_png.exists():
                im = Image.open(out_png).convert("RGB")
                print(f"[UPSCALER] {src_img.name} -> {im.size[0]}x{im.size[1]} px ({model})")
                return im
            print(f"[WARN] Real-ESRGAN failed ({proc.returncode}): {(proc.stderr or proc.stdout).strip()[:180]}")

    im = Image.open(src_img).convert("RGB")
    up = im.resize((im.size[0] * 3, im.size[1] * 3), Image.Resampling.LANCZOS)
    return up.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=3))


def pad_white(rgb_arr: np.ndarray, pad: int = 40) -> np.ndarray:
    return cv2.copyMakeBorder(rgb_arr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def extract_border_flood_mask(rgb_arr: np.ndarray, white_min: int = 240, sat_max: int = 12) -> np.ndarray:
    """Return 255 foreground / 0 exterior-background mask via strict border flood-fill (0 interior holes)."""
    h, w = rgb_arr.shape[:2]
    min_ch = rgb_arr.min(axis=2)
    max_ch = rgb_arr.max(axis=2)
    is_bg = ((min_ch >= white_min) & ((max_ch - min_ch) <= sat_max)).astype(np.uint8)

    ff = is_bg.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for x in range(0, w, 6):
        if ff[0, x] == 1:
            cv2.floodFill(ff, ff_mask, (x, 0), 2)
        if ff[h - 1, x] == 1:
            cv2.floodFill(ff, ff_mask, (x, h - 1), 2)
    for y in range(0, h, 6):
        if ff[y, 0] == 1:
            cv2.floodFill(ff, ff_mask, (0, y), 2)
        if ff[y, w - 1] == 1:
            cv2.floodFill(ff, ff_mask, (w - 1, y), 2)

    fg = (ff != 2).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return fg


def clean_notebook_hairlines(rgb_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strip outer AND center-seam simulated grey hairlines on YS16_02 while preserving rings & shadows."""
    fg = extract_border_flood_mask(rgb_arr, white_min=240, sat_max=12)
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    solid = np.zeros_like(fg)
    cv2.drawContours(solid, [max(cnts, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)

    # 1. Strip thin grey hairline around outer perimeter & top/bottom V-notches
    strip_px = 26
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner = cv2.erode(solid, k_erode, iterations=1)
    rim = cv2.subtract(solid, inner) > 0

    r = rgb_arr[:, :, 0].astype(np.float32)
    g = rgb_arr[:, :, 1].astype(np.float32)
    b = rgb_arr[:, :, 2].astype(np.float32)
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = rgb_arr.max(axis=2).astype(np.int16) - rgb_arr.min(axis=2).astype(np.int16)

    is_outer_hair = rim & (luma > 100) & (luma < 248) & (chroma <= 26)
    hair_u8 = cv2.dilate(
        is_outer_hair.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        iterations=1,
    )
    cleaned = rgb_arr.copy()
    cleaned[(hair_u8 > 0) & rim] = [255, 255, 255]

    # 2. Clean faint neutral-grey vertical hairlines inside the center seam between left & right red borders
    h, w = cleaned.shape[:2]
    ys_s, xs_s = np.where(solid > 0)
    y_probe = int(ys_s.min() + (ys_s.max() - ys_s.min()) * 0.14)
    row = cleaned[y_probe]
    red_xs = np.where((row[:, 0] > 160) & (row[:, 1] < 90) & (row[:, 2] < 90))[0]
    seam_x0, seam_x1 = None, None
    if len(red_xs) > 10:
        diffs = np.diff(red_xs)
        for gi in np.where(diffs > 30)[0]:
            a, b_x = int(red_xs[gi]), int(red_xs[gi + 1])
            if w * 0.42 < a < w * 0.56 and (b_x - a) < w * 0.08:
                seam_x0, seam_x1 = a + 8, b_x - 8
                break
    if seam_x0 is not None and seam_x1 is not None and seam_x1 > seam_x0 + 8:
        chan = cleaned[:, seam_x0:seam_x1]
        c_chroma = chan.max(axis=2).astype(np.int16) - chan.min(axis=2).astype(np.int16)
        c_luma = (
            0.299 * chan[:, :, 0].astype(np.float32)
            + 0.587 * chan[:, :, 1].astype(np.float32)
            + 0.114 * chan[:, :, 2].astype(np.float32)
        )
        # Protect colored binder rings AND their soft drop shadows directly beneath each ring
        ring_mask = (c_chroma > 35).astype(np.uint8) * 255
        # Dilate downward by ~48px (at 4x) to protect the soft drop shadows directly BELOW each ring
        # In cv2.dilate, dst(y,x)=max src(y+dy,x+dx); setting dy<=0 ([:49, :]) looks UP for a ring so dst protects BELOW!
        k_below = np.zeros((97, 15), dtype=np.uint8)
        k_below[:49, :] = 1
        ring_protect = cv2.dilate(ring_mask, k_below, iterations=1) > 0
        seam_hair = (~ring_protect) & (c_chroma <= 24) & (c_luma > 105) & (c_luma < 252)
        seam_hair_u8 = cv2.dilate(
            seam_hair.astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        )
        chan[(seam_hair_u8 > 0) & (~ring_protect)] = [255, 255, 255]
        cleaned[:, seam_x0:seam_x1] = chan

    # 3. Build unified solid mask tightly hugging both red-bordered pages + binder rings (0 interior holes)
    fg2 = extract_border_flood_mask(cleaned, white_min=238, sat_max=14)
    # Close tiny gaps across the center seam so left & right pages remain 1 unified solid mask
    fg2 = cv2.morphologyEx(fg2, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65)))
    cnts2, _ = cv2.findContours(fg2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    final_mask = np.zeros_like(fg2)
    cv2.drawContours(final_mask, [max(cnts2, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    return cleaned, final_mask


def clean_kitty_standee_hairline(rgb_arr: np.ndarray, strip_px: int = 34) -> tuple[np.ndarray, np.ndarray]:
    """Strip outer thin grey sticker outline safely without touching white Kitty face/ears/whiskers."""
    outer_fg = extract_border_flood_mask(rgb_arr, white_min=242, sat_max=10)
    cnts_o, _ = cv2.findContours(outer_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer_solid = np.zeros_like(outer_fg)
    cv2.drawContours(outer_solid, [max(cnts_o, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)

    # Erase ONLY light/medium neutral grey hairline inside the outer rim (never touches black whiskers luma < 70)
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner = cv2.erode(outer_solid, k_erode, iterations=1)
    rim = cv2.subtract(outer_solid, inner) > 0

    r = rgb_arr[:, :, 0].astype(np.float32)
    g = rgb_arr[:, :, 1].astype(np.float32)
    b = rgb_arr[:, :, 2].astype(np.float32)
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = rgb_arr.max(axis=2).astype(np.int16) - rgb_arr.min(axis=2).astype(np.int16)

    is_hairline = rim & (luma > 90) & (luma < 250) & (chroma <= 24)
    hair_u8 = cv2.dilate(
        is_hairline.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        iterations=1,
    )
    cleaned = rgb_arr.copy()
    cleaned[(hair_u8 > 0) & rim] = [255, 255, 255]

    # Build solid artwork mask from all ink/color strokes (black outlines + whiskers + bows + outfits)
    # Close tiny intentional cartoon line gaps (e.g., ear outline gap) BEFORE RETR_EXTERNAL fill so white face stays 100% solid!
    c2_luma = (
        0.299 * cleaned[:, :, 0].astype(np.float32)
        + 0.587 * cleaned[:, :, 1].astype(np.float32)
        + 0.114 * cleaned[:, :, 2].astype(np.float32)
    )
    c2_chroma = cleaned.max(axis=2).astype(np.int16) - cleaned.min(axis=2).astype(np.int16)
    ink = (((c2_luma < 215) | (c2_chroma > 22)) & (outer_solid > 0)).astype(np.uint8) * 255
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (75, 75)))

    cnts_a, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    art_mask = np.zeros_like(ink)
    kept = [c for c in cnts_a if cv2.contourArea(c) >= 5000]
    cv2.drawContours(art_mask, kept, -1, 255, thickness=cv2.FILLED)
    return cleaned, art_mask


def extract_smooth_closed_cutline_path(
    rgba_img: Image.Image,
    canvas_w_mm: float,
    canvas_h_mm: float,
    offset_mm: float = 7.0,
    close_gap_mm: float = 20.0,
    straight_edge_mm: float = 55.0,
    blur_mm: float = 4.2,
) -> tuple[str, tuple[float, float]]:
    """Extract a single smooth closed outer die-cut SVG <path> (0 interior holes, razor-straight long edges)."""
    arr = np.array(rgba_img)
    w_px = arr.shape[1]
    mask = (arr[:, :, 3] > 28).astype(np.uint8) * 255

    cnts_init, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts_init:
        raise ValueError("Empty alpha mask when extracting cutline.")
    solid = np.zeros_like(mask)
    cv2.drawContours(solid, cnts_init, -1, 255, thickness=cv2.FILLED)

    px_per_mm = w_px / canvas_w_mm
    if close_gap_mm > 0:
        k_close = max(3, int(round(close_gap_mm * px_per_mm)) | 1)
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    k_dil = max(3, int(round(offset_mm * 2.0 * px_per_mm)) | 1)
    dilated = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)), iterations=1)

    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(dilated)
    if num_lbl > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        main_idx = int(np.argmax(areas)) + 1
        main_pts = np.column_stack(np.where(lbls == main_idx))
        main_sub = main_pts[:: max(1, len(main_pts) // 1500)]
        bridge_thick = max(12, int(round(offset_mm * 1.4 * px_per_mm)))
        for ci in range(1, num_lbl):
            if ci == main_idx:
                continue
            c_pts = np.column_stack(np.where(lbls == ci))
            c_sub = c_pts[:: max(1, len(c_pts) // 500)]
            d2 = ((c_sub[:, None, :] - main_sub[None, :, :]) ** 2).sum(axis=2)
            idx_flat = int(np.argmin(d2))
            ic, im_i = divmod(idx_flat, len(main_sub))
            cv2.line(
                dilated,
                (int(c_sub[ic, 1]), int(c_sub[ic, 0])),
                (int(main_sub[im_i, 1]), int(main_sub[im_i, 0])),
                255,
                thickness=bridge_thick,
            )

    k_blur = max(5, int(round(blur_mm * px_per_mm)) | 1)
    blurred = cv2.GaussianBlur(dilated, (k_blur, k_blur), 0)
    _, smooth_mask = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    # Strictly 1 closed outer contour (0 interior holes!)
    cnts, _ = cv2.findContours(smooth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = max(cnts, key=cv2.contourArea)

    peri = cv2.arcLength(outer, True)
    eps = max(1.3, peri * 0.00075)
    approx = cv2.approxPolyDP(outer, eps, True).reshape(-1, 2).astype(np.float64)

    pts_mm = np.zeros_like(approx)
    pts_mm[:, 0] = np.clip(approx[:, 0] / px_per_mm, BLEED_MM + 0.5, canvas_w_mm - BLEED_MM - 0.5)
    pts_mm[:, 1] = np.clip(approx[:, 1] / px_per_mm, BLEED_MM + 0.5, canvas_h_mm - BLEED_MM - 0.5)

    bw_mm = round(float(pts_mm[:, 0].max() - pts_mm[:, 0].min()), 1)
    bh_mm = round(float(pts_mm[:, 1].max() - pts_mm[:, 1].min()), 1)

    n = len(pts_mm)
    segs: list[str] = [f"M {pts_mm[0, 0]:.2f} {pts_mm[0, 1]:.2f}"]
    tension = 0.20
    for i in range(n):
        p0 = pts_mm[(i - 1) % n]
        p1 = pts_mm[i]
        p2 = pts_mm[(i + 1) % n]
        p3 = pts_mm[(i + 2) % n]
        seg_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if straight_edge_mm > 0 and seg_len >= straight_edge_mm:
            segs.append(f"L {p2[0]:.2f} {p2[1]:.2f}")
            continue
        c1 = p1 + (p2 - p0) * tension
        c2 = p2 - (p3 - p1) * tension
        for cp, anchor in ((c1, p1), (c2, p2)):
            dv = cp - anchor
            d = math.hypot(dv[0], dv[1])
            max_d = min(seg_len * 0.32, 13.0)
            if d > max_d and d > 1e-6:
                cp[:] = anchor + dv * (max_d / d)
        c1[0] = min(max(c1[0], BLEED_MM), canvas_w_mm - BLEED_MM)
        c1[1] = min(max(c1[1], BLEED_MM), canvas_h_mm - BLEED_MM)
        c2[0] = min(max(c2[0], BLEED_MM), canvas_w_mm - BLEED_MM)
        c2[1] = min(max(c2[1], BLEED_MM), canvas_h_mm - BLEED_MM)
        segs.append(f"C {c1[0]:.2f} {c1[1]:.2f}, {c2[0]:.2f} {c2[1]:.2f}, {p2[0]:.2f} {p2[1]:.2f}")
    segs.append("Z")
    return " ".join(segs), (bw_mm, bh_mm)


def build_master_template_svg(piece_key: str, art_filename: str, w_mm: float, h_mm: float, cutline_d: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{w_mm:g}mm" height="{h_mm:g}mm"
     viewBox="0 0 {w_mm:g} {h_mm:g}">
  <title>YS-16 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
  <g id="artwork_layer">
    <image id="master_artwork_image"
           href="{art_filename}"
           xlink:href="{art_filename}"
           x="0" y="0"
           width="{w_mm:g}" height="{h_mm:g}"
           preserveAspectRatio="none"/>
  </g>
  <g id="cutline_contour" fill="none" stroke="#FF00FF" stroke-width="0.25pt">
    <path id="cutline_path" d="{cutline_d}"/>
  </g>
</svg>
"""


def render_piece(
    master_dir: Path,
    piece_key: str,
    cleaned_rgb: np.ndarray,
    solid_mask: np.ndarray,
    tw_mm: float,
    th_mm: float,
    off_mm: float,
    close_gap_mm: float,
    straight_edge_mm: float,
    label: str,
    short_label: str,
    install_mode: str,
    stand_note: str,
) -> dict:
    ys, xs = np.where(solid_mask > 0)
    pad_crop = 10
    x0 = max(0, int(xs.min()) - pad_crop)
    x1 = min(cleaned_rgb.shape[1], int(xs.max()) + pad_crop)
    y0 = max(0, int(ys.min()) - pad_crop)
    y1 = min(cleaned_rgb.shape[0], int(ys.max()) + pad_crop)

    sub_rgb = cleaned_rgb[y0:y1, x0:x1].copy()
    sub_mask = solid_mask[y0:y1, x0:x1].copy()
    # Keep exterior cleanly pure white while preserving anti-aliased edge
    sub_a = cv2.GaussianBlur(sub_mask, (3, 3), 0)
    piece_rgba = Image.fromarray(np.dstack([sub_rgb, sub_a]), mode="RGBA")
    ratio = piece_rgba.size[0] / piece_rgba.size[1]

    cw_mm = tw_mm + 2.0 * BLEED_MM
    ch_mm = th_mm + 2.0 * BLEED_MM
    safe_margin = off_mm + 9.0
    avail_w = tw_mm - 2.0 * safe_margin
    avail_h = th_mm - 2.0 * safe_margin
    if avail_w / avail_h >= ratio:
        ah_mm = avail_h
        aw_mm = ah_mm * ratio
    else:
        aw_mm = avail_w
        ah_mm = aw_mm / ratio

    cw_px, ch_px = mm_to_px(cw_mm, DPI), mm_to_px(ch_mm, DPI)
    aw_px, ah_px = mm_to_px(aw_mm, DPI), mm_to_px(ah_mm, DPI)

    canv_rgba = Image.new("RGBA", (cw_px, ch_px), (255, 255, 255, 0))
    canv_rgba.alpha_composite(
        piece_rgba.resize((aw_px, ah_px), Image.Resampling.LANCZOS),
        ((cw_px - aw_px) // 2, (ch_px - ah_px) // 2),
    )

    cut_d, (cut_bw, cut_bh) = extract_smooth_closed_cutline_path(
        canv_rgba,
        cw_mm,
        ch_mm,
        offset_mm=off_mm,
        close_gap_mm=close_gap_mm,
        straight_edge_mm=straight_edge_mm,
    )

    flat_rgb = Image.new("RGB", (cw_px, ch_px), (255, 255, 255))
    flat_rgb.paste(canv_rgba, (0, 0), canv_rgba)

    art_file = f"ys16_{piece_key}_artwork.png"
    tpl_file = f"ys16_{piece_key}_template.svg"
    flat_rgb.save(master_dir / art_file, format="PNG", dpi=(DPI, DPI), optimize=True)
    (master_dir / tpl_file).write_text(
        build_master_template_svg(piece_key, art_file, cw_mm, ch_mm, cut_d), encoding="utf-8"
    )

    print(f"[MASTER] {piece_key:22s} -> {cw_px}x{ch_px}px | trim={tw_mm:g}x{th_mm:g}mm | diecut={cut_bw}x{cut_bh}mm")
    return {
        "label": label,
        "short_label": short_label,
        "display_dim": f"{int(tw_mm // 10)}×{int(th_mm // 10)}cm",
        "install_mode": install_mode,
        "template_file": tpl_file,
        "trim_width_mm": tw_mm,
        "trim_height_mm": th_mm,
        "bleed_mm": BLEED_MM,
        "canvas_width_mm": cw_mm,
        "canvas_height_mm": ch_mm,
        "cutline_layer_id": "cutline_contour",
        "cutline_type": "die_cut",
        "cut_offset_mm": off_mm,
        "artwork_placed_mm": [round(aw_mm, 2), round(ah_mm, 2)],
        "cutline_outer_bbox_mm": [cut_bw, cut_bh],
        "stand_note": stand_note,
        "photo_slots": [],
    }


def main() -> int:
    project_root = get_project_root()
    set_paths = get_set_paths(project_root, "YS-16")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    for stale in ("ys16_main_template.svg", "ys16_spoon_template.svg", "ys16_fork_template.svg"):
        sp = master_dir / stale
        if sp.exists():
            sp.unlink()

    p_main = raw_dir / "YS16_02_part_main_notebook.jpg"
    p_left = raw_dir / "YS16_03_part_left_kitty_standee.jpg"
    p_right = raw_dir / "YS16_04_part_right_kitty_standee.jpg"
    for req_p in (p_main, p_left, p_right):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required YS-16 source: {req_p}")

    pieces_cfg: dict[str, dict] = {}

    # 1. main_board: Double-page spiral notebook backdrop (realesrgan-x4plus preserves photorealistic baby faces!)
    nb_up = upscale_realesrgan(p_main, project_root, model="realesrgan-x4plus")
    nb_clean, nb_mask = clean_notebook_hairlines(pad_white(np.array(nb_up), pad=40))
    pieces_cfg["main_board"] = render_piece(
        master_dir=master_dir,
        piece_key="main_board",
        cleaned_rgb=nb_clean,
        solid_mask=nb_mask,
        tw_mm=2400.0,
        th_mm=1660.0,
        off_mm=7.0,
        close_gap_mm=78.0,
        straight_edge_mm=65.0,
        label="后层·双页活页手账本主背景板",
        short_label="双页活页手账本主板",
        install_mode="落地支架",
        stand_note="背面配双组落地加重支架/背景架；支持宽幅整体出片或沿中缝拆分为左右两块常规 120cm 幅宽无缝拼合",
    )

    # 2. standee_left_kitty: Blue-overalls Kitty + love envelope + bear (realesrgan-x4plus-anime)
    lk_up = upscale_realesrgan(p_left, project_root, model="realesrgan-x4plus-anime")
    lk_clean, lk_mask = clean_kitty_standee_hairline(pad_white(np.array(lk_up), pad=40), strip_px=34)
    pieces_cfg["standee_left_kitty"] = render_piece(
        master_dir=master_dir,
        piece_key="standee_left_kitty",
        cleaned_rgb=lk_clean,
        solid_mask=lk_mask,
        tw_mm=820.0,
        th_mm=820.0,
        off_mm=8.0,
        close_gap_mm=30.0,
        straight_edge_mm=0.0,
        label="左前·蓝背带裤 KT 猫捧爱心信封与小熊连体立牌",
        short_label="蓝背带KT猫与小熊立牌",
        install_mode="三角支架",
        stand_note="背面配双槽落地 KT 板三角支架；完整连体顺滑白边裁切，角色与胡须间隙不掏空",
    )

    # 3. standee_right_kitty: Light-blue-overalls party-hat Kitty waving (realesrgan-x4plus-anime)
    rk_up = upscale_realesrgan(p_right, project_root, model="realesrgan-x4plus-anime")
    rk_clean, rk_mask = clean_kitty_standee_hairline(pad_white(np.array(rk_up), pad=40), strip_px=34)
    pieces_cfg["standee_right_kitty"] = render_piece(
        master_dir=master_dir,
        piece_key="standee_right_kitty",
        cleaned_rgb=rk_clean,
        solid_mask=rk_mask,
        tw_mm=720.0,
        th_mm=1000.0,
        off_mm=8.0,
        close_gap_mm=28.0,
        straight_edge_mm=0.0,
        label="右前·浅蓝背带裤戴生日帽 KT 猫招手立牌",
        short_label="生日帽KT猫招手立牌",
        install_mode="三角支架",
        stand_note="背面配双槽落地 KT 板三角支架；完整连体顺滑白边裁切，角色与帽顶绒球间隙不掏空",
    )

    cfg_path = project_root / "config" / "ys16_defaults.json"
    cfg = {
        "set_id": "YS-16",
        "set_name": "KT猫手账本宝宝周岁",
        "delivery_mode": "A_CUSTOM_PRINT_PACK_ONLY",
        "sku_mode": "photo_custom",
        "has_photo_slots": False,
        "has_dynamic_text": False,
        "dpi": DPI,
        "bleed_mm": BLEED_MM,
        "color_mode": "RGB",
        "alpha_policy": "opaque_rgb",
        "typography": {
            "nickname_font_file": "ResourceHanRoundedCN-Bold.ttf",
            "nickname_font_family": "YS16RoundedFont",
            "fallback_font_stack": "'ResourceHanRoundedCN-Bold', 'Microsoft YaHei', sans-serif",
            "default_nickname": "派派",
            "default_subtitle": "",
            "base_font_size_mm": 64.0,
            "max_chars_before_shrink": 4,
        },
        "pieces": pieces_cfg,
        "extra_guide_sections": [
            {
                "title": "三、定制说明、分幅出片与交付内容边界",
                "bullets": [
                    "正式接单定制范围：本套支持正式接单时按客户需求替换宝宝昵称（如「派派」）、岁数（如「1岁」「百天」「2岁」）及左页 2 处宝宝照片，成交后并可按实际宴会场地墙面等比定制尺寸。",
                    "手账本主板分幅提示：后层双页活页手账本主板（标准示范净尺寸 240×166cm）支持宽幅无缝整体出片，也支持快印店/广告加工店沿正中活页装订缝拆分为左右两块常规 120cm 幅宽 KT 板无缝拼合制作。",
                    "交付内容边界与工艺：本套电子设计稿交付【仅含 3 块 KT 板高清印刷稿 + 1:1 闭合平滑外轮廓矢量刀线】（后层双页手账本主板、左前蓝背带裤 KT 猫与小熊连体立牌、右前戴生日帽 KT 猫招手立牌；手账本中缝活页环间隙与角色内部空隙均绝不掏空，保留完整顺滑连体白边）。实景效果图中的马卡龙气球、白粉玫瑰地排花艺、「聪明门」木架与抓周道具均为现场氛围搭配参考，不含于本电子设计稿交付范围内。",
                ],
            }
        ],
        "showcase": {
            "width_px": 1080,
            "height_px": 1440,
            "aspect_ratio": "3:4",
            "background_hex": "#F8F3EC",
            "hide_fixed_dimensions": True,
        },
        "delivery_security": {
            "forbidden_extensions": [".fig", ".json", ".ttf", ".otf", ".woff", ".woff2", ".py", ".md"],
            "forbidden_name_fragments": [
                "00_raw_ingest",
                "01_ref",
                "02_master",
                "artwork",
                "defaults",
                "input_photos",
                "manifest",
                "master",
                "order.json",
                "qa_visual",
                "raw",
                "template",
            ],
        },
    }
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] YS-16 3-piece masters & config written -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
