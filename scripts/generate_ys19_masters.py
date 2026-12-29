#!/usr/bin/env python3
"""
generate_ys19_masters.py - Zero-AI-Quota 6-Piece 100 DPI Print Master & Cutline Builder
for YS-19 (粉白手绘涂鸦小动物周岁 · Pink & Cream Doodle Animals 1st Birthday 6-Piece Text Custom Set, ¥49).

Reads the 3 part images archived in sets/YS-19/00_raw_ingest/:
  1. YS19_02_part_left_main_board.jpg  -> main_left_board (1060x2000mm full-bleed warm cream hand-drawn doodle board
     '郭书钰 / Happy 1st Birthday / you are a gift from heaven / we love you very much'; pure rectangular cutline)
  2. YS19_03_part_right_arch_board.jpg -> main_right_arch (1000x2000mm pastel pink impasto texture arch 'Happy Birthday';
     seamless 10mm outward color bleed around the arch so CNC cuts flush along the exact pink arch edge; 0 interior holes)
  3. YS19_04_part_animals_pack.jpg     -> auto-split 2x2 into 4 independent pastel watercolor animal floor standees:
     - standee_party_bear    (540x680mm birthday-hat brown bear, outer grey hairline stripped, 0 interior holes)
     - standee_white_bunny   (460x700mm long-ear white bunny, moat-safe stripping preserves bright white fur)
     - standee_cream_cub     (420x520mm light apricot bear cub, outer grey hairline stripped, 0 interior holes)
     - standee_pink_elephant (680x560mm pastel pink elephant, trunk/ear valleys closed smoothly, 0 interior holes)

Uses local Real-ESRGAN-ncnn-vulkan (realesrgan-x4plus-anime for crisp doodle linework; realesrgan-x4plus for
tactile pink impasto & pastel watercolor animals) with zero AI image-generation quota cost.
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
        with tempfile.TemporaryDirectory(prefix="ys19_esr_") as td:
            in_png = Path(td) / "in.png"
            out_png = Path(td) / "out.png"
            Image.open(src_img).convert("RGB").save(in_png, "PNG")
            cmd = [str(esr_exe), "-i", str(in_png), "-o", str(out_png), "-n", model, "-s", "4", "-f", "png"]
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


def extract_border_flood_mask(rgb_arr: np.ndarray, white_min: int = 242, sat_max: int = 10) -> np.ndarray:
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


def strip_hairline_erode_safe(
    rgb_arr: np.ndarray,
    strip_px: int = 22,
    erode_moat_px: int = 22,
    max_chroma: int = 18,
    luma_min: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strip thin outer grey hairline AND shrink mask past moat without eating pale white watercolor fur."""
    outer_fg = extract_border_flood_mask(rgb_arr, white_min=242, sat_max=10)
    cnts_o, _ = cv2.findContours(outer_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer_solid = np.zeros_like(outer_fg)
    cv2.drawContours(outer_solid, [max(cnts_o, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)

    k_strip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner_strip = cv2.erode(outer_solid, k_strip, iterations=1)
    rim = cv2.subtract(outer_solid, inner_strip) > 0

    r = rgb_arr[:, :, 0].astype(np.float32)
    g = rgb_arr[:, :, 1].astype(np.float32)
    b = rgb_arr[:, :, 2].astype(np.float32)
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = rgb_arr.max(axis=2).astype(np.int16) - rgb_arr.min(axis=2).astype(np.int16)

    is_hair = rim & (luma > luma_min) & (luma < 250) & (chroma <= max_chroma)
    hair_u8 = cv2.dilate(
        is_hair.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        iterations=1,
    )
    cleaned = rgb_arr.copy()
    cleaned[(hair_u8 > 0) & rim] = [255, 255, 255]

    k_moat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_moat_px * 2 + 1, erode_moat_px * 2 + 1))
    final_mask = cv2.erode(outer_solid, k_moat, iterations=1)
    cnts_f, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    solid_f = np.zeros_like(final_mask)
    cv2.drawContours(solid_f, [max(cnts_f, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    return cleaned, solid_f


def extract_smooth_closed_cutline_path(
    mask_u8: np.ndarray,
    canvas_w_mm: float,
    canvas_h_mm: float,
    offset_mm: float = 7.0,
    close_gap_mm: float = 20.0,
    straight_edge_mm: float = 55.0,
    blur_mm: float = 4.0,
) -> tuple[str, tuple[float, float]]:
    """Extract a single smooth closed outer die-cut SVG <path> (0 interior holes, razor-straight long edges)."""
    w_px = mask_u8.shape[1]
    cnts_init, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts_init:
        raise ValueError("Empty mask when extracting cutline.")
    solid = np.zeros_like(mask_u8)
    cv2.drawContours(solid, cnts_init, -1, 255, thickness=cv2.FILLED)

    px_per_mm = w_px / canvas_w_mm
    if close_gap_mm > 0:
        k_close = max(3, int(round(close_gap_mm * px_per_mm)) | 1)
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    if offset_mm > 0:
        k_dil = max(3, int(round(offset_mm * 2.0 * px_per_mm)) | 1)
        dilated = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)), iterations=1)
    elif offset_mm < 0:
        k_er = max(3, int(round(abs(offset_mm) * 2.0 * px_per_mm)) | 1)
        dilated = cv2.erode(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er)), iterations=1)
    else:
        dilated = solid.copy()

    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(dilated)
    if num_lbl > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        main_idx = int(np.argmax(areas)) + 1
        main_pts = np.column_stack(np.where(lbls == main_idx))
        main_sub = main_pts[:: max(1, len(main_pts) // 1500)]
        bridge_thick = max(12, int(round(max(6.0, abs(offset_mm)) * 1.4 * px_per_mm)))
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
  <title>YS-19 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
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


def render_diecut_piece(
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

    alpha_u8 = (np.array(canv_rgba)[:, :, 3] > 28).astype(np.uint8) * 255
    cut_d, (cut_bw, cut_bh) = extract_smooth_closed_cutline_path(
        alpha_u8,
        cw_mm,
        ch_mm,
        offset_mm=off_mm,
        close_gap_mm=close_gap_mm,
        straight_edge_mm=straight_edge_mm,
    )

    flat_rgb = Image.new("RGB", (cw_px, ch_px), (255, 255, 255))
    flat_rgb.paste(canv_rgba, (0, 0), canv_rgba)

    art_file = f"ys19_{piece_key}_artwork.png"
    tpl_file = f"ys19_{piece_key}_template.svg"
    flat_rgb.save(master_dir / art_file, format="PNG", dpi=(DPI, DPI), optimize=True)
    (master_dir / tpl_file).write_text(
        build_master_template_svg(piece_key, art_file, cw_mm, ch_mm, cut_d), encoding="utf-8"
    )

    print(f"[MASTER] {piece_key:24s} -> {cw_px}x{ch_px}px | trim={tw_mm:g}x{th_mm:g}mm | diecut={cut_bw}x{cut_bh}mm")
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
    set_paths = get_set_paths(project_root, "YS-19")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    for stale in ("ys19_main_template.svg", "ys19_spoon_template.svg", "ys19_fork_template.svg"):
        sp = master_dir / stale
        if sp.exists():
            sp.unlink()

    p_left = raw_dir / "YS19_02_part_left_main_board.jpg"
    p_arch = raw_dir / "YS19_03_part_right_arch_board.jpg"
    p_anim = raw_dir / "YS19_04_part_animals_pack.jpg"
    for req_p in (p_left, p_arch, p_anim):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required YS-19 source: {req_p}")

    pieces_cfg: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 1. main_left_board: Full-bleed vertical cream doodle rectangle (1060x2000mm trim, 1080x2020mm bleed canvas)
    # ------------------------------------------------------------------
    left_up = upscale_realesrgan(p_left, project_root, model="realesrgan-x4plus-anime")
    l_arr = np.array(left_up)
    fg_l = extract_border_flood_mask(l_arr, white_min=244, sat_max=8)
    ys_l, xs_l = np.where(fg_l > 0)
    # Inset slightly by 10px (at 4x = ~2.5px at 1x) to eliminate any faint white anti-alias fringe on rectangle border
    inset = 10
    crop_l = l_arr[int(ys_l.min()) + inset : int(ys_l.max()) - inset, int(xs_l.min()) + inset : int(xs_l.max()) - inset]

    tw_l, th_l = 1060.0, 2000.0
    cw_l, ch_l = tw_l + 2.0 * BLEED_MM, th_l + 2.0 * BLEED_MM
    cw_px_l, ch_px_l = mm_to_px(cw_l, DPI), mm_to_px(ch_l, DPI)
    tw_px_l, th_px_l = mm_to_px(tw_l, DPI), mm_to_px(th_l, DPI)
    bleed_px = (cw_px_l - tw_px_l) // 2

    # Resize artwork to trim area and replicate edge pixels cleanly into the 10mm full bleed!
    trim_l = np.array(Image.fromarray(crop_l).resize((tw_px_l, th_px_l), Image.Resampling.LANCZOS))
    full_l = cv2.copyMakeBorder(
        trim_l,
        bleed_px,
        ch_px_l - th_px_l - bleed_px,
        bleed_px,
        cw_px_l - tw_px_l - bleed_px,
        cv2.BORDER_REPLICATE,
    )
    art_l, tpl_l = "ys19_main_left_board_artwork.png", "ys19_main_left_board_template.svg"
    Image.fromarray(full_l, mode="RGB").save(master_dir / art_l, format="PNG", dpi=(DPI, DPI), optimize=True)
    rect_d = f"M {BLEED_MM:.2f} {BLEED_MM:.2f} L {tw_l + BLEED_MM:.2f} {BLEED_MM:.2f} L {tw_l + BLEED_MM:.2f} {th_l + BLEED_MM:.2f} L {BLEED_MM:.2f} {th_l + BLEED_MM:.2f} Z"
    (master_dir / tpl_l).write_text(build_master_template_svg("main_left_board", art_l, cw_l, ch_l, rect_d), encoding="utf-8")
    pieces_cfg["main_left_board"] = {
        "label": "左·暖米白手绘涂鸦「郭书钰 / Happy 1st Birthday」竖矩形主板",
        "short_label": "暖米白手绘涂鸦主板",
        "display_dim": f"{int(tw_l // 10)}×{int(th_l // 10)}cm",
        "install_mode": "落地支架",
        "template_file": tpl_l,
        "trim_width_mm": tw_l,
        "trim_height_mm": th_l,
        "bleed_mm": BLEED_MM,
        "canvas_width_mm": cw_l,
        "canvas_height_mm": ch_l,
        "cutline_layer_id": "cutline_contour",
        "cutline_type": "rectangle",
        "cut_offset_mm": 0.0,
        "artwork_placed_mm": [tw_l, th_l],
        "cutline_outer_bbox_mm": [tw_l, th_l],
        "stand_note": "背面配落地加重支架；满幅出血标准矩形直切，正式接单支持替换宝宝姓名与岁数",
        "photo_slots": [],
    }
    print(f"[MASTER] {'main_left_board':24s} -> {cw_px_l}x{ch_px_l}px | trim={tw_l:g}x{th_l:g}mm | rect_cut={tw_l:g}x{th_l:g}mm")

    # ------------------------------------------------------------------
    # 2. main_right_arch: Pastel pink impasto arch (1000x2000mm trim, flush-cut arch with 10mm seamless color bleed!)
    # ------------------------------------------------------------------
    arch_up = upscale_realesrgan(p_arch, project_root, model="realesrgan-x4plus")
    a_arr = pad_white(np.array(arch_up), pad=40)
    fg_a = extract_border_flood_mask(a_arr, white_min=244, sat_max=8)
    cnts_a, _ = cv2.findContours(fg_a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    solid_a = np.zeros_like(fg_a)
    cv2.drawContours(solid_a, [max(cnts_a, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    # Slightly erode by 10px (at 4x) to strip any white anti-alias fringe before extending seamless pink bleed
    solid_a_clean = cv2.erode(solid_a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)), iterations=1)
    ys_a, xs_a = np.where(solid_a_clean > 0)
    crop_a_rgb = a_arr[int(ys_a.min()) : int(ys_a.max()) + 1, int(xs_a.min()) : int(xs_a.max()) + 1]
    crop_a_m = solid_a_clean[int(ys_a.min()) : int(ys_a.max()) + 1, int(xs_a.min()) : int(xs_a.max()) + 1]

    tw_a, th_a = 1000.0, 2000.0
    cw_a, ch_a = tw_a + 2.0 * BLEED_MM, th_a + 2.0 * BLEED_MM
    cw_px_a, ch_px_a = mm_to_px(cw_a, DPI), mm_to_px(ch_a, DPI)
    tw_px_a, th_px_a = mm_to_px(tw_a, DPI), mm_to_px(th_a, DPI)
    bx_a = (cw_px_a - tw_px_a) // 2
    by_a = (ch_px_a - th_px_a) // 2

    trim_a_rgb = np.array(Image.fromarray(crop_a_rgb).resize((tw_px_a, th_px_a), Image.Resampling.LANCZOS))
    trim_a_m = cv2.resize(crop_a_m, (tw_px_a, th_px_a), interpolation=cv2.INTER_NEAREST)

    canv_a_rgb = np.full((ch_px_a, cw_px_a, 3), 255, dtype=np.uint8)
    canv_a_m = np.zeros((ch_px_a, cw_px_a), dtype=np.uint8)
    canv_a_rgb[by_a : by_a + th_px_a, bx_a : bx_a + tw_px_a] = trim_a_rgb
    canv_a_m[by_a : by_a + th_px_a, bx_a : bx_a + tw_px_a] = trim_a_m

    # Extend seamless pink impasto bleed outward by 10mm (39px @ 100 DPI) around the arch contour
    bleed_rad_px = mm_to_px(BLEED_MM, DPI)
    # Nearest-interior-pixel lookup for pixels within bleed_rad_px outside canv_a_m
    inv_m = (canv_a_m == 0).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(inv_m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    fg_coords = np.argwhere(canv_a_m > 0)  # (N, 2) in (y, x), labels are 1-indexed into foreground pixels!
    # Map distanceTransformWithLabels correctly: label index -> nearest foreground coordinate
    # Wait: verify label mapping via direct coordinate lookup
    # Note: OpenCV DIST_LABEL_PIXEL numbers zero pixels in inv_m (i.e. canv_a_m > 0) in row-major order starting from 1!
    ring_bleed = (inv_m > 0) & (dist <= bleed_rad_px + 2)
    by_idx, bx_idx = np.where(ring_bleed)
    nearest_lbl = labels[by_idx, bx_idx] - 1
    nearest_lbl = np.clip(nearest_lbl, 0, len(fg_coords) - 1)
    src_y = fg_coords[nearest_lbl, 0]
    src_x = fg_coords[nearest_lbl, 1]
    canv_a_rgb[by_idx, bx_idx] = canv_a_rgb[src_y, src_x]

    # Cutline sits right along the true flush arch perimeter (offset_mm = 0.0 -> cleanly inside the 10mm pink bleed!)
    cut_d_a, (cut_bw_a, cut_bh_a) = extract_smooth_closed_cutline_path(
        canv_a_m,
        cw_a,
        ch_a,
        offset_mm=0.0,
        close_gap_mm=12.0,
        straight_edge_mm=60.0,
        blur_mm=3.5,
    )
    art_a, tpl_a = "ys19_main_right_arch_artwork.png", "ys19_main_right_arch_template.svg"
    Image.fromarray(canv_a_rgb, mode="RGB").save(master_dir / art_a, format="PNG", dpi=(DPI, DPI), optimize=True)
    (master_dir / tpl_a).write_text(build_master_template_svg("main_right_arch", art_a, cw_a, ch_a, cut_d_a), encoding="utf-8")
    pieces_cfg["main_right_arch"] = {
        "label": "右·浅粉波浪肌理「Happy Birthday」拱形主背景板",
        "short_label": "浅粉肌理拱形主板",
        "display_dim": f"{int(tw_a // 10)}×{int(th_a // 10)}cm",
        "install_mode": "落地支架",
        "template_file": tpl_a,
        "trim_width_mm": tw_a,
        "trim_height_mm": th_a,
        "bleed_mm": BLEED_MM,
        "canvas_width_mm": cw_a,
        "canvas_height_mm": ch_a,
        "cutline_layer_id": "cutline_contour",
        "cutline_type": "die_cut",
        "cut_offset_mm": 0.0,
        "artwork_placed_mm": [tw_a, th_a],
        "cutline_outer_bbox_mm": [cut_bw_a, cut_bh_a],
        "stand_note": "背面配落地加重支架；四周含 10mm 同色肌理满幅出血，按 1:1 拱形刀线齐边巡边裁切无白边",
        "photo_slots": [],
    }
    print(f"[MASTER] {'main_right_arch':24s} -> {cw_px_a}x{ch_px_a}px | trim={tw_a:g}x{th_a:g}mm | arch_cut={cut_bw_a}x{cut_bh_a}mm")

    # ------------------------------------------------------------------
    # 3~6. Auto-split 2x2 pastel watercolor animals from YS19_04_part_animals_pack.jpg
    # ------------------------------------------------------------------
    anim_up = upscale_realesrgan(p_anim, project_root, model="realesrgan-x4plus")
    an_arr = np.array(anim_up)
    ah_full, aw_full = an_arr.shape[:2]
    mid_x, mid_y = aw_full // 2, ah_full // 2

    animal_jobs = [
        (
            "standee_party_bear",
            "前景·戴生日帽招手棕熊立牌",
            "生日帽棕熊立牌",
            an_arr[:mid_y, :mid_x],
            540.0,
            680.0,
            7.0,
            26.0,
        ),
        (
            "standee_white_bunny",
            "前景·长耳白兔立牌",
            "长耳白兔立牌",
            an_arr[:mid_y, mid_x:],
            460.0,
            700.0,
            7.0,
            34.0,
        ),
        (
            "standee_cream_cub",
            "前景·浅杏小熊仔立牌",
            "浅杏小熊仔立牌",
            an_arr[mid_y:, :mid_x],
            420.0,
            520.0,
            7.0,
            24.0,
        ),
        (
            "standee_pink_elephant",
            "前景·浅粉小象立牌",
            "浅粉小象立牌",
            an_arr[mid_y:, mid_x:],
            680.0,
            560.0,
            7.0,
            32.0,
        ),
    ]

    for key, label, short_label, quad_rgb, tw_q, th_q, off_q, close_q in animal_jobs:
        q_clean, q_mask = strip_hairline_erode_safe(
            pad_white(quad_rgb, pad=40),
            strip_px=22,
            erode_moat_px=22,
            max_chroma=18,
            luma_min=100.0,
        )
        pieces_cfg[key] = render_diecut_piece(
            master_dir=master_dir,
            piece_key=key,
            cleaned_rgb=q_clean,
            solid_mask=q_mask,
            tw_mm=tw_q,
            th_mm=th_q,
            off_mm=off_q,
            close_gap_mm=close_q,
            straight_edge_mm=0.0,
            label=label,
            short_label=short_label,
            install_mode="三角支架",
            stand_note="背面配双槽落地 KT 板三角支架；完整顺滑白边裁切，耳朵/四肢/象鼻空隙绝不掏空",
        )

    cfg_path = project_root / "config" / "ys19_defaults.json"
    cfg = {
        "set_id": "YS-19",
        "set_name": "粉白手绘涂鸦小动物周岁",
        "delivery_mode": "A_CUSTOM_PRINT_PACK_ONLY",
        "sku_mode": "text_custom",
        "has_photo_slots": False,
        "has_dynamic_text": False,
        "dpi": DPI,
        "bleed_mm": BLEED_MM,
        "color_mode": "RGB",
        "alpha_policy": "opaque_rgb",
        "typography": {
            "nickname_font_file": "ResourceHanRoundedCN-Bold.ttf",
            "nickname_font_family": "YS19RoundedFont",
            "fallback_font_stack": "'ResourceHanRoundedCN-Bold', 'Microsoft YaHei', sans-serif",
            "default_nickname": "郭书钰",
            "default_subtitle": "",
            "base_font_size_mm": 64.0,
            "max_chars_before_shrink": 4,
        },
        "pieces": pieces_cfg,
        "extra_guide_sections": [
            {
                "title": "三、改字定制说明与交付内容边界",
                "bullets": [
                    "正式接单改字范围：本套支持正式接单时替换左主板宝宝姓名（如「郭书钰」）与岁数（如「1st Birthday」改 2nd / 百天 / 满月），成交后并可按实际宴会场地墙面等比定制尺寸。",
                    "交付内容边界：本套电子设计稿交付【仅含 6 块 KT 板高清印刷稿 + 1:1 闭合平滑外轮廓矢量刀线】（左暖米白手绘涂鸦矩形主板、右浅粉波浪肌理拱形主板、戴生日帽棕熊立牌、长耳白兔立牌、浅杏小熊仔立牌、浅粉小象立牌；小熊腿间、兔耳间及小象象鼻空隙均绝不掏空，保留完整顺滑白边）。实景效果图中的玫瑰金数字「1」气球、奶茶色蝴蝶结铝膜气球、白粉橙乳胶气球、粉色花艺与白色罗马柱、「岁岁平安/周岁快乐」礼盒、粉色圆地垫及「聪明门」木架挂布均为现场氛围搭配参考，不含于本电子设计稿交付范围内。",
                    "拱形与矩形主板出片提示：左主板为满幅出血标准矩形直切，右浅粉肌理拱形主板已内置 10mm 同色肌理满幅出血，快印店直接按 1:1 拱形刀线齐边巡边裁切即可无缝对接无白边。",
                ],
            }
        ],
        "showcase": {
            "width_px": 1080,
            "height_px": 1440,
            "aspect_ratio": "3:4",
            "background_hex": "#FAF3F0",
            "hide_fixed_dimensions": True,
            "dual_main_keys": ["main_left_board", "main_right_arch"],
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
    print(f"[DONE] YS-19 6-piece masters & config written -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
