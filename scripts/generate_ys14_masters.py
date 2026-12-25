#!/usr/bin/env python3
"""
generate_ys14_masters.py - Zero-AI-Quota 4-Piece 100 DPI Print Master & Cutline Builder
for YS-14 (奶油红丝绒茉莉周岁 · Cream & Crimson Velvet 1st Birthday 4-Piece Photo/Text Custom Set, ¥59).

Reads the 3 part images archived in sets/YS-14/00_raw_ingest/:
  1. YS14_02_part_left_main_board.jpg  -> main_board (1340x2000mm cream doodle growth board + 3 breakout baby heads;
     faint right/bottom drop shadow cleanly stripped; razor-straight board edges + smooth 3 breakout contours; 0 interior holes)
  2. YS14_03_part_curtain_signs.jpg    -> auto-split into 2 independent connected burgundy-calligraphy white-border signs:
     - standee_sign_name    (540x300mm '茉莉' smooth connected white silhouette, 0 interior holes)
     - standee_sign_welcome (840x280mm 'welcome' smooth connected white silhouette, 0 interior holes)
  3. YS14_04_part_right_oval_board.jpg -> standee_right_oval (800x1240mm crimson velvet ruffle oval board,
     outer simulated grey hairline cleanly stripped; smooth closed ruffle cutline; 0 interior holes)

Uses local Real-ESRGAN-ncnn-vulkan (realesrgan-x4plus for photorealistic baby portraits & velvet ruffles;
realesrgan-x4plus-anime for ultra-crisp calligraphy signs) with zero AI image-generation quota cost.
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
        with tempfile.TemporaryDirectory(prefix="ys14_esr_") as td:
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


def strip_simulated_outer_hairline(
    rgb_arr: np.ndarray, solid_mask: np.ndarray, strip_px: int = 22, max_chroma: int = 34
) -> tuple[np.ndarray, np.ndarray]:
    """Erase outer thin neutral-grey simulated die-cut line cleanly while leaving crimson ruffle intact."""
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner = cv2.erode(solid_mask, k_erode, iterations=1)
    rim = cv2.subtract(solid_mask, inner) > 0

    r, g, b = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = rgb_arr.max(axis=2).astype(np.int16) - rgb_arr.min(axis=2).astype(np.int16)
    is_hairline = rim & (luma < 242) & (chroma <= max_chroma)
    hair_u8 = cv2.dilate(is_hairline.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)

    cleaned_rgb = rgb_arr.copy()
    cleaned_rgb[(hair_u8 > 0) & rim] = [255, 255, 255]

    fg2 = extract_border_flood_mask(cleaned_rgb, white_min=238, sat_max=16)
    cnts, _ = cv2.findContours(fg2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    largest = max(cnts, key=cv2.contourArea)
    final_mask = np.zeros_like(fg2)
    cv2.drawContours(final_mask, [largest], -1, 255, thickness=cv2.FILLED)
    return cleaned_rgb, final_mask


def extract_smooth_closed_cutline_path(
    rgba_img: Image.Image,
    canvas_w_mm: float,
    canvas_h_mm: float,
    offset_mm: float = 7.0,
    close_gap_mm: float = 16.0,
    straight_edge_mm: float = 55.0,
    blur_mm: float = 4.0,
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

    # Ensure strictly 1 connected component (e.g. '茉莉' or 'welcome' letters fused into 1 continuous sign)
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

    # Fill any interior holes (e.g. inside 'e', 'o', '茉', '莉') strictly via RETR_EXTERNAL!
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
  <title>YS-14 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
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


def main() -> int:
    project_root = get_project_root()
    set_paths = get_set_paths(project_root, "YS-14")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    for stale in ("ys14_main_template.svg", "ys14_spoon_template.svg", "ys14_fork_template.svg"):
        sp = master_dir / stale
        if sp.exists():
            sp.unlink()

    p_main = raw_dir / "YS14_02_part_left_main_board.jpg"
    p_curtain = raw_dir / "YS14_03_part_curtain_signs.jpg"
    p_oval = raw_dir / "YS14_04_part_right_oval_board.jpg"
    for req_p in (p_main, p_curtain, p_oval):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required YS-14 source: {req_p}")

    pieces_cfg: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 1. main_board (Cream doodle growth board + 3 breakout baby heads; strip faint grey drop shadow!)
    # ------------------------------------------------------------------
    main_up = upscale_realesrgan(p_main, project_root, model="realesrgan-x4plus")
    m_arr = pad_white(np.array(main_up), pad=40)
    # Strip ONLY pure white & faint neutral-grey drop shadow (min_ch >= 220, chroma <= 6)
    # AND keep ALL major components (cream board + all 3 breakout baby heads, even if separated by a white sticker rim!)
    fg_m = extract_border_flood_mask(m_arr, white_min=220, sat_max=6)
    cnts_m, _ = cv2.findContours(fg_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    solid_m = np.zeros_like(fg_m)
    kept_m = [c for c in cnts_m if cv2.contourArea(c) >= 15000]
    cv2.drawContours(solid_m, kept_m, -1, 255, thickness=cv2.FILLED)
    # Gently close thin white sticker rim (~20px at 4x) between breakout baby heads and cream board
    solid_m = cv2.morphologyEx(solid_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    cnts_m2, _ = cv2.findContours(solid_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    solid_m = np.zeros_like(solid_m)
    cv2.drawContours(solid_m, [max(cnts_m2, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)

    ys_m, xs_m = np.where(solid_m > 0)
    x0, x1 = max(0, int(xs_m.min()) - 4), min(m_arr.shape[1], int(xs_m.max()) + 4)
    y0, y1 = max(0, int(ys_m.min()) - 4), min(m_arr.shape[0], int(ys_m.max()) + 4)
    sub_rgb_m = m_arr[y0:y1, x0:x1].copy()
    sub_a_m = cv2.GaussianBlur(solid_m[y0:y1, x0:x1], (3, 3), 0)
    piece_m_rgba = Image.fromarray(np.dstack([sub_rgb_m, sub_a_m]), mode="RGBA")
    ratio_m = piece_m_rgba.size[0] / piece_m_rgba.size[1]

    tw_m, th_m = 1360.0, 2000.0
    cw_m, ch_m = tw_m + 2.0 * BLEED_MM, th_m + 2.0 * BLEED_MM
    off_m = 6.0
    safe_m = off_m + 8.0
    if (tw_m - 2 * safe_m) / (th_m - 2 * safe_m) >= ratio_m:
        ah_m = th_m - 2 * safe_m
        aw_m = ah_m * ratio_m
    else:
        aw_m = tw_m - 2 * safe_m
        ah_m = aw_m / ratio_m

    cw_px_m, ch_px_m = mm_to_px(cw_m, DPI), mm_to_px(ch_m, DPI)
    aw_px_m, ah_px_m = mm_to_px(aw_m, DPI), mm_to_px(ah_m, DPI)
    canv_m = Image.new("RGBA", (cw_px_m, ch_px_m), (255, 255, 255, 0))
    canv_m.alpha_composite(
        piece_m_rgba.resize((aw_px_m, ah_px_m), Image.Resampling.LANCZOS),
        ((cw_px_m - aw_px_m) // 2, (ch_px_m - ah_px_m) // 2),
    )
    cut_d_m, (cut_bw_m, cut_bh_m) = extract_smooth_closed_cutline_path(
        canv_m, cw_m, ch_m, offset_mm=off_m, close_gap_mm=14.0, straight_edge_mm=55.0
    )
    flat_m = Image.new("RGB", (cw_px_m, ch_px_m), (255, 255, 255))
    flat_m.paste(canv_m, (0, 0), canv_m)
    art_m, tpl_m = "ys14_main_board_artwork.png", "ys14_main_board_template.svg"
    flat_m.save(master_dir / art_m, format="PNG", dpi=(DPI, DPI), optimize=True)
    (master_dir / tpl_m).write_text(build_master_template_svg("main_board", art_m, cw_m, ch_m, cut_d_m), encoding="utf-8")
    pieces_cfg["main_board"] = {
        "label": "左·奶油手绘涂鸦成长文字与 3 破框头像主板",
        "short_label": "奶油成长涂鸦主板",
        "display_dim": f"{int(tw_m//10)}×{int(th_m//10)}cm",
        "install_mode": "落地支架",
        "template_file": tpl_m,
        "trim_width_mm": tw_m,
        "trim_height_mm": th_m,
        "bleed_mm": BLEED_MM,
        "canvas_width_mm": cw_m,
        "canvas_height_mm": ch_m,
        "cutline_layer_id": "cutline_contour",
        "cutline_type": "die_cut",
        "cut_offset_mm": off_m,
        "artwork_placed_mm": [round(aw_m, 2), round(ah_m, 2)],
        "cutline_outer_bbox_mm": [cut_bw_m, cut_bh_m],
        "stand_note": "背面配落地加重支架/T型底座；正式接单支持替换 3 张宝宝破框头像、日期及岁数文字",
        "photo_slots": [],
    }
    print(f"[MASTER] {'main_board':24s} -> {cw_px_m}x{ch_px_m}px | trim={tw_m:g}x{th_m:g}mm | diecut={cut_bw_m}x{cut_bh_m}mm")

    # ------------------------------------------------------------------
    # 2. standee_right_oval (Crimson velvet ruffle oval board; strip simulated grey hairline!)
    # ------------------------------------------------------------------
    oval_up = upscale_realesrgan(p_oval, project_root, model="realesrgan-x4plus")
    o_arr = pad_white(np.array(oval_up), pad=40)
    fg_o = extract_border_flood_mask(o_arr, white_min=240, sat_max=12)
    cnts_o, _ = cv2.findContours(fg_o, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    solid_o = np.zeros_like(fg_o)
    cv2.drawContours(solid_o, [max(cnts_o, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    o_arr, clean_o = strip_simulated_outer_hairline(o_arr, solid_o, strip_px=22, max_chroma=34)

    ys_o, xs_o = np.where(clean_o > 0)
    x0, x1 = max(0, int(xs_o.min()) - 4), min(o_arr.shape[1], int(xs_o.max()) + 4)
    y0, y1 = max(0, int(ys_o.min()) - 4), min(o_arr.shape[0], int(ys_o.max()) + 4)
    piece_o_rgba = Image.fromarray(np.dstack([o_arr[y0:y1, x0:x1], cv2.GaussianBlur(clean_o[y0:y1, x0:x1], (3, 3), 0)]), mode="RGBA")
    ratio_o = piece_o_rgba.size[0] / piece_o_rgba.size[1]

    tw_o, th_o = 800.0, 1240.0
    cw_o, ch_o = tw_o + 2.0 * BLEED_MM, th_o + 2.0 * BLEED_MM
    off_o = 7.0
    safe_o = off_o + 8.0
    if (tw_o - 2 * safe_o) / (th_o - 2 * safe_o) >= ratio_o:
        ah_o = th_o - 2 * safe_o
        aw_o = ah_o * ratio_o
    else:
        aw_o = tw_o - 2 * safe_o
        ah_o = aw_o / ratio_o

    cw_px_o, ch_px_o = mm_to_px(cw_o, DPI), mm_to_px(ch_o, DPI)
    aw_px_o, ah_px_o = mm_to_px(aw_o, DPI), mm_to_px(ah_o, DPI)
    canv_o = Image.new("RGBA", (cw_px_o, ch_px_o), (255, 255, 255, 0))
    canv_o.alpha_composite(
        piece_o_rgba.resize((aw_px_o, ah_px_o), Image.Resampling.LANCZOS),
        ((cw_px_o - aw_px_o) // 2, (ch_px_o - ah_px_o) // 2),
    )
    cut_d_o, (cut_bw_o, cut_bh_o) = extract_smooth_closed_cutline_path(
        canv_o, cw_o, ch_o, offset_mm=off_o, close_gap_mm=14.0, straight_edge_mm=0.0
    )
    flat_o = Image.new("RGB", (cw_px_o, ch_px_o), (255, 255, 255))
    flat_o.paste(canv_o, (0, 0), canv_o)
    art_o, tpl_o = "ys14_standee_right_oval_artwork.png", "ys14_standee_right_oval_template.svg"
    flat_o.save(master_dir / art_o, format="PNG", dpi=(DPI, DPI), optimize=True)
    (master_dir / tpl_o).write_text(build_master_template_svg("standee_right_oval", art_o, cw_o, ch_o, cut_d_o), encoding="utf-8")
    pieces_cfg["standee_right_oval"] = {
        "label": "右·深红荷叶边椭圆立牌（-BABY- 茉莉1岁生日宴）",
        "short_label": "深红荷叶边椭圆立牌",
        "display_dim": f"{int(tw_o//10)}×{int(th_o//10)}cm",
        "install_mode": "三角支架",
        "template_file": tpl_o,
        "trim_width_mm": tw_o,
        "trim_height_mm": th_o,
        "bleed_mm": BLEED_MM,
        "canvas_width_mm": cw_o,
        "canvas_height_mm": ch_o,
        "cutline_layer_id": "cutline_contour",
        "cutline_type": "die_cut",
        "cut_offset_mm": off_o,
        "artwork_placed_mm": [round(aw_o, 2), round(ah_o, 2)],
        "cutline_outer_bbox_mm": [cut_bw_o, cut_bh_o],
        "stand_note": "背面配双槽落地 KT 板三角支架；正式接单支持替换宝宝姓名与岁数",
        "photo_slots": [],
    }
    print(f"[MASTER] {'standee_right_oval':24s} -> {cw_px_o}x{ch_px_o}px | trim={tw_o:g}x{th_o:g}mm | diecut={cut_bw_o}x{cut_bh_o}mm")

    # ------------------------------------------------------------------
    # 3 & 4. Auto-split YS14_03_part_curtain_signs.jpg into '茉莉' + 'welcome'
    #        Each gets a smooth connected white silhouette & 1:1 closed die-cut path (0 interior holes!)
    # ------------------------------------------------------------------
    curt_up = upscale_realesrgan(p_curtain, project_root, model="realesrgan-x4plus-anime")
    c_arr = np.array(curt_up)
    ch_c, cw_c = c_arr.shape[:2]
    split_y = ch_c // 2  # Clean pure-white horizontal gutter between 茉莉 (top) and welcome (bottom)

    sign_jobs = [
        (
            "standee_sign_name",
            "中·酒红手写体「茉莉」连体异形字牌",
            "手写「茉莉」字牌",
            c_arr[:split_y, :],
            560.0,
            300.0,
            18.0,  # Generous smooth white connected contour around 茉莉 matching cover look
            55.0,  # Smoothly fuse 茉 and 莉 into 1 sturdy continuous white silhouette!
            True,  # Gently tighten inter-character gap so 茉 & 莉 fuse organically without awkward bar
        ),
        (
            "standee_sign_welcome",
            "中·酒红手写体「welcome」连体异形字牌",
            "手写「welcome」字牌",
            c_arr[split_y:, :],
            860.0,
            280.0,
            15.0,  # Uniform smooth white connected contour around welcome matching cover look
            32.0,  # Fuse all 7 letters organically into 1 sturdy white KT sign, 0 interior holes!
            False,
        ),
    ]

    for key, label, short_label, band_rgb, tw_s, th_s, off_s, close_s, tighten_two_chars in sign_jobs:
        b_pad = pad_white(band_rgb, pad=40)
        # Burgundy ink pixels (chroma > 25 or luma < 220)
        is_ink = ((b_pad.max(axis=2).astype(np.int16) - b_pad.min(axis=2).astype(np.int16)) > 25) | (b_pad.min(axis=2) < 215)
        ink_u8 = is_ink.astype(np.uint8) * 255
        ys_i, xs_i = np.where(ink_u8 > 0)
        ix0, ix1 = max(0, int(xs_i.min()) - 6), min(b_pad.shape[1], int(xs_i.max()) + 6)
        iy0, iy1 = max(0, int(ys_i.min()) - 6), min(b_pad.shape[0], int(ys_i.max()) + 6)
        crop_rgb = b_pad[iy0:iy1, ix0:ix1].copy()
        crop_m = ink_u8[iy0:iy1, ix0:ix1].copy()

        # For '茉莉', gently bring the left & right characters slightly closer so their white borders fuse naturally!
        if tighten_two_chars:
            col_has = (crop_m > 0).any(axis=0)
            # Find middle pure-white gap between 茉 and 莉
            w_cr = crop_rgb.shape[1]
            mid_zero = [x for x in range(int(w_cr * 0.30), int(w_cr * 0.70)) if not col_has[x]]
            if len(mid_zero) > 60:
                gap_l, gap_r = mid_zero[0], mid_zero[-1]
                # Keep ~24% of the gap (clean visual breathing room that organically merges under 18mm white border)
                new_gap = max(24, int(round((gap_r - gap_l) * 0.28)))
                left_part = crop_rgb[:, :gap_l]
                right_part = crop_rgb[:, gap_r:]
                left_m = crop_m[:, :gap_l]
                right_m = crop_m[:, gap_r:]
                h_cr = crop_rgb.shape[0]
                crop_rgb = np.hstack([left_part, np.full((h_cr, new_gap, 3), 255, dtype=np.uint8), right_part])
                crop_m = np.hstack([left_m, np.zeros((h_cr, new_gap), dtype=np.uint8), right_m])

        # Clean exterior pixels to pure white
        crop_rgb[crop_m == 0] = [255, 255, 255]
        sign_rgba = Image.fromarray(np.dstack([crop_rgb, cv2.GaussianBlur(crop_m, (3, 3), 0)]), mode="RGBA")
        ratio_s = sign_rgba.size[0] / sign_rgba.size[1]

        cw_s, ch_s = tw_s + 2.0 * BLEED_MM, th_s + 2.0 * BLEED_MM
        safe_s = off_s + 10.0
        avail_ws, avail_hs = tw_s - 2.0 * safe_s, th_s - 2.0 * safe_s
        if avail_ws / avail_hs >= ratio_s:
            ah_s = avail_hs
            aw_s = ah_s * ratio_s
        else:
            aw_s = avail_ws
            ah_s = aw_s / ratio_s

        cw_px_s, ch_px_s = mm_to_px(cw_s, DPI), mm_to_px(ch_s, DPI)
        aw_px_s, ah_px_s = mm_to_px(aw_s, DPI), mm_to_px(ah_s, DPI)
        canv_s = Image.new("RGBA", (cw_px_s, ch_px_s), (255, 255, 255, 0))
        canv_s.alpha_composite(
            sign_rgba.resize((aw_px_s, ah_px_s), Image.Resampling.LANCZOS),
            ((cw_px_s - aw_px_s) // 2, (ch_px_s - ah_px_s) // 2),
        )

        cut_d_s, (cut_bw_s, cut_bh_s) = extract_smooth_closed_cutline_path(
            canv_s, cw_s, ch_s, offset_mm=off_s, close_gap_mm=close_s, straight_edge_mm=0.0, blur_mm=5.5
        )
        flat_s = Image.new("RGB", (cw_px_s, ch_px_s), (255, 255, 255))
        flat_s.paste(canv_s, (0, 0), canv_s)

        art_s, tpl_s = f"ys14_{key}_artwork.png", f"ys14_{key}_template.svg"
        flat_s.save(master_dir / art_s, format="PNG", dpi=(DPI, DPI), optimize=True)
        (master_dir / tpl_s).write_text(build_master_template_svg(key, art_s, cw_s, ch_s, cut_d_s), encoding="utf-8")
        pieces_cfg[key] = {
            "label": label,
            "short_label": short_label,
            "display_dim": f"{int(tw_s//10)}×{int(th_s//10)}cm",
            "install_mode": "泡沫双面胶",
            "template_file": tpl_s,
            "trim_width_mm": tw_s,
            "trim_height_mm": th_s,
            "bleed_mm": BLEED_MM,
            "canvas_width_mm": cw_s,
            "canvas_height_mm": ch_s,
            "cutline_layer_id": "cutline_contour",
            "cutline_type": "die_cut",
            "cut_offset_mm": off_s,
            "artwork_placed_mm": [round(aw_s, 2), round(ah_s, 2)],
            "cutline_outer_bbox_mm": [cut_bw_s, cut_bh_s],
            "stand_note": "连体顺滑白边异形字牌（字内孔洞绝不掏空），背面用厚泡沫双面胶/别针固定于布幔",
            "photo_slots": [],
        }
        print(f"[MASTER] {key:24s} -> {cw_px_s}x{ch_px_s}px | trim={tw_s:g}x{th_s:g}mm | diecut={cut_bw_s}x{cut_bh_s}mm")

    cfg_path = project_root / "config" / "ys14_defaults.json"
    cfg = {
        "set_id": "YS-14",
        "set_name": "奶油红丝绒茉莉周岁",
        "delivery_mode": "A_CUSTOM_PRINT_PACK_ONLY",
        "sku_mode": "photo_custom",
        "has_photo_slots": False,
        "has_dynamic_text": False,
        "dpi": DPI,
        "bleed_mm": BLEED_MM,
        "color_mode": "RGB",
        "alpha_policy": "opaque_rgb",
        "typography": {
            "nickname_font_file": "LXGWWenKai-Bold.ttf",
            "nickname_font_family": "YS14KaiFont",
            "fallback_font_stack": "'ResourceHanRoundedCN-Bold', 'Microsoft YaHei', sans-serif",
            "default_nickname": "茉莉",
            "default_subtitle": "",
            "base_font_size_mm": 64.0,
            "max_chars_before_shrink": 4,
        },
        "pieces": pieces_cfg,
        "extra_guide_sections": [
            {
                "title": "三、定制说明与交付内容边界",
                "bullets": [
                    "正式接单定制范围：本套支持按客户需求替换宝宝姓名（如「茉莉」及布幔姓名牌）、岁数（如 1 岁 / 百天 / 2 岁）、生日日期及左主板 3 张宝宝破框头像，成交后并可按实际宴会场地等比微调尺寸。",
                    "交付内容边界：本套电子设计稿交付【仅含 4 组 KT 板高清印刷稿 + 1:1 闭合矢量刀线】（左·奶油成长涂鸦 3 头像破框主板、右·深红荷叶边椭圆立牌、中·酒红手写「茉莉」连体字牌、中·酒红手写「welcome」连体字牌）。实景效果图中的奶油层叠布幔与小红球、心形气球、毛绒太阳与红格箱、鲜花、红丝绒圆球、红色小推车及圆形地垫均为现场氛围搭配参考，不含于本电子设计稿交付范围内。",
                    "工艺与布幔固定提示：全部 4 组板件均按外轮廓平滑闭合白边裁切（字内封闭孔洞与荷叶边绝不掏空）；两块手写连体字牌重量轻、挺括不易折断，背面用厚泡沫双面胶或曲别针/双面胶贴固定于奶油布幔即可。",
                ],
            }
        ],
        "showcase": {
            "width_px": 1080,
            "height_px": 1440,
            "aspect_ratio": "3:4",
            "background_hex": "#FAF3EC",
            "hide_fixed_dimensions": True,
            "dual_main_keys": ["main_board", "standee_right_oval"],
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
    print(f"[DONE] YS-14 4-piece masters & config written -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
