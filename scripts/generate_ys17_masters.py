#!/usr/bin/env python3
"""
generate_ys17_masters.py - Zero-AI-Quota 5-Piece 100 DPI Print Master & Cutline Builder
for YS-17 (玉桂狗十岁生日迎宾区 · Cinnamoroll 10th Birthday Welcome Zone 5-Piece Set, ¥39).

Reads the 4 part images archived in sets/YS-17/00_raw_ingest/:
  1. YS17_02_part_main_board.jpg      -> main_board (1500x1980mm cream scalloped board + Cinnamoroll holding macaron;
     faint right-side 3D grey edge stripped cleanly; straight left/right/bottom edges + scalloped top; 0 interior holes)
  2. YS17_03_part_signpost.jpg        -> standee_signpost (820x1360mm 3-tier WELCOME / HAPPY 10TH / PARTY signpost;
     outer simulated grey hairline stripped; smooth closed outer contour, 0 interior holes)
  3. YS17_04_part_cupcake_standee.jpg -> standee_cupcake (640x760mm cherry bow cupcake foreground standee;
     outer simulated grey hairline stripped; smooth closed outer contour, 0 interior holes)
  4. YS17_05_part_clouds_pack.jpg     -> auto-split into 2 independent star-cloud overlay pieces:
     - standee_cloud_left  (620x440mm cream cloud with pink & yellow stars, foam double-sided tape)
     - standee_cloud_right (560x440mm cream cloud with yellow star, foam double-sided tape)

Uses local Real-ESRGAN-ncnn-vulkan (realesrgan-x4plus-anime) with zero AI image-generation quota cost.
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


def upscale_realesrgan(src_img: Path, project_root: Path, model: str = "realesrgan-x4plus-anime") -> Image.Image:
    """Upscale an input image 4x with local Real-ESRGAN-ncnn-vulkan (0 API cost)."""
    esr_exe = project_root / "tools" / "realesrgan" / "realesrgan-ncnn-vulkan.exe"
    if esr_exe.exists():
        with tempfile.TemporaryDirectory(prefix="ys17_esr_") as td:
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


def strip_outer_grey_hairline(
    rgb_arr: np.ndarray,
    strip_px: int = 28,
    max_chroma: int = 18,
    luma_min: float = 80.0,
    refill_white_min: int = 242,
    refill_sat_max: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Erase outer thin neutral-grey simulated die-cut line cleanly and re-extract solid mask."""
    outer_fg = extract_border_flood_mask(rgb_arr, white_min=242, sat_max=10)
    cnts_o, _ = cv2.findContours(outer_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer_solid = np.zeros_like(outer_fg)
    cv2.drawContours(outer_solid, [max(cnts_o, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)

    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner = cv2.erode(outer_solid, k_erode, iterations=1)
    rim = cv2.subtract(outer_solid, inner) > 0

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

    fg2 = extract_border_flood_mask(cleaned, white_min=refill_white_min, sat_max=refill_sat_max)
    cnts2, _ = cv2.findContours(fg2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    final_mask = np.zeros_like(fg2)
    cv2.drawContours(final_mask, [max(cnts2, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    return cleaned, final_mask


def extract_smooth_closed_cutline_path(
    rgba_img: Image.Image,
    canvas_w_mm: float,
    canvas_h_mm: float,
    offset_mm: float = 7.0,
    close_gap_mm: float = 18.0,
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
  <title>YS-17 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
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

    art_file = f"ys17_{piece_key}_artwork.png"
    tpl_file = f"ys17_{piece_key}_template.svg"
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
    set_paths = get_set_paths(project_root, "YS-17")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    for stale in ("ys17_main_template.svg", "ys17_spoon_template.svg", "ys17_fork_template.svg"):
        sp = master_dir / stale
        if sp.exists():
            sp.unlink()

    p_main = raw_dir / "YS17_02_part_main_board.jpg"
    p_sign = raw_dir / "YS17_03_part_signpost.jpg"
    p_cup = raw_dir / "YS17_04_part_cupcake_standee.jpg"
    p_clouds = raw_dir / "YS17_05_part_clouds_pack.jpg"
    for req_p in (p_main, p_sign, p_cup, p_clouds):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required YS-17 source: {req_p}")

    pieces_cfg: dict[str, dict] = {}

    # 1. main_board: Cream scalloped board + Cinnamoroll holding macaron (strip right 3D grey edge)
    m_up = upscale_realesrgan(p_main, project_root)
    m_clean, m_mask = strip_outer_grey_hairline(
        pad_white(np.array(m_up), pad=40),
        strip_px=28,
        max_chroma=16,
        luma_min=110.0,
        refill_white_min=240,
        refill_sat_max=10,
    )
    pieces_cfg["main_board"] = render_piece(
        master_dir=master_dir,
        piece_key="main_board",
        cleaned_rgb=m_clean,
        solid_mask=m_mask,
        tw_mm=1500.0,
        th_mm=1980.0,
        off_mm=6.0,
        close_gap_mm=16.0,
        straight_edge_mm=65.0,
        label="主背景·奶油波浪顶玉桂狗捧马卡龙主板",
        short_label="玉桂狗波浪顶主板",
        install_mode="落地支架",
        stand_note="背面配落地加重支架/背景架；标配平滑波浪顶闭合外轮廓刀线，接单可按需改岁数与等比调尺寸",
    )

    # 2. standee_signpost: 3-tier WELCOME / HAPPY 10TH / PARTY signpost
    s_up = upscale_realesrgan(p_sign, project_root)
    s_clean, s_mask = strip_outer_grey_hairline(
        pad_white(np.array(s_up), pad=40),
        strip_px=28,
        max_chroma=18,
        luma_min=80.0,
        refill_white_min=244,
        refill_sat_max=8,
    )
    pieces_cfg["standee_signpost"] = render_piece(
        master_dir=master_dir,
        piece_key="standee_signpost",
        cleaned_rgb=s_clean,
        solid_mask=s_mask,
        tw_mm=820.0,
        th_mm=1360.0,
        off_mm=8.0,
        close_gap_mm=22.0,
        straight_edge_mm=45.0,
        label="右侧·三层箭头 WELCOME/HAPPY 10TH/PARTY 路标立牌",
        short_label="三层箭头路标立牌",
        install_mode="三角支架",
        stand_note="背面配双槽落地 KT 板三角支架；路标杆与箭头间隙绝不掏空，保留完整顺滑白边",
    )

    # 3. standee_cupcake: Cherry bow cupcake foreground standee
    c_up = upscale_realesrgan(p_cup, project_root)
    c_clean, c_mask = strip_outer_grey_hairline(
        pad_white(np.array(c_up), pad=40),
        strip_px=30,
        max_chroma=18,
        luma_min=75.0,
        refill_white_min=242,
        refill_sat_max=8,
    )
    pieces_cfg["standee_cupcake"] = render_piece(
        master_dir=master_dir,
        piece_key="standee_cupcake",
        cleaned_rgb=c_clean,
        solid_mask=c_mask,
        tw_mm=640.0,
        th_mm=760.0,
        off_mm=8.0,
        close_gap_mm=24.0,
        straight_edge_mm=0.0,
        label="右前·樱桃蝴蝶结纸杯蛋糕立牌",
        short_label="樱桃纸杯蛋糕立牌",
        install_mode="三角支架",
        stand_note="背面配双槽落地 KT 板三角支架；樱桃果蒂与奶油边平滑闭合白边裁切",
    )

    # 4 & 5. Auto-split YS17_05_part_clouds_pack.jpg into left & right star clouds
    cl_up = upscale_realesrgan(p_clouds, project_root)
    cl_arr = np.array(cl_up)
    mid_x = cl_arr.shape[1] // 2

    cloud_jobs = [
        (
            "standee_cloud_left",
            "左上叠贴·粉星奶油云朵装饰片",
            "左上粉星云朵片",
            cl_arr[:, :mid_x],
            620.0,
            440.0,
        ),
        (
            "standee_cloud_right",
            "右下叠贴·黄星奶油云朵装饰片",
            "右下黄星云朵片",
            cl_arr[:, mid_x:],
            560.0,
            440.0,
        ),
    ]
    for key, label, short_label, half_rgb, tw_c, th_c in cloud_jobs:
        padded = pad_white(half_rgb, pad=40)
        fg_c = extract_border_flood_mask(padded, white_min=244, sat_max=8)
        cnts_c, _ = cv2.findContours(fg_c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        mask_c = np.zeros_like(fg_c)
        cv2.drawContours(mask_c, [max(cnts_c, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
        pieces_cfg[key] = render_piece(
            master_dir=master_dir,
            piece_key=key,
            cleaned_rgb=padded,
            solid_mask=mask_c,
            tw_mm=tw_c,
            th_mm=th_c,
            off_mm=7.0,
            close_gap_mm=16.0,
            straight_edge_mm=0.0,
            label=label,
            short_label=short_label,
            install_mode="泡沫双面胶",
            stand_note="背面贴厚泡沫双面胶立体叠贴于主板左上/右下位置",
        )

    cfg_path = project_root / "config" / "ys17_defaults.json"
    cfg = {
        "set_id": "YS-17",
        "set_name": "玉桂狗十岁生日迎宾区",
        "delivery_mode": "A_CUSTOM_PRINT_PACK_ONLY",
        "sku_mode": "fixed_set",
        "has_photo_slots": False,
        "has_dynamic_text": False,
        "dpi": DPI,
        "bleed_mm": BLEED_MM,
        "color_mode": "RGB",
        "alpha_policy": "opaque_rgb",
        "typography": {
            "nickname_font_file": "ResourceHanRoundedCN-Bold.ttf",
            "nickname_font_family": "YS17RoundedFont",
            "fallback_font_stack": "'ResourceHanRoundedCN-Bold', 'Microsoft YaHei', sans-serif",
            "default_nickname": "十岁迎宾区",
            "default_subtitle": "",
            "base_font_size_mm": 64.0,
            "max_chars_before_shrink": 6,
        },
        "pieces": pieces_cfg,
        "extra_guide_sections": [
            {
                "title": "三、按需定制与交付内容边界",
                "bullets": [
                    "岁数与尺寸按需微调：本款标配 10 岁成长宴主题（Welcome to Our Little Princess 10th Birthday Party / HAPPY 10TH），成交后支持按客户场地等比定制尺寸，亦可按需代改其他岁数或称呼。",
                    "交付内容边界：本套电子设计稿交付【仅含 5 块 KT 板高清印刷稿 + 1:1 闭合平滑外轮廓矢量刀线】（奶油波浪顶玉桂狗主板、三层箭头路标立牌、樱桃蝴蝶结纸杯蛋糕立牌、左上粉星云朵装饰片、右下黄星云朵装饰片；画面内部与路标杆空隙均绝不掏空，保留完整顺滑连体白边）。实景效果图中的气球、马卡龙皇冠雕塑、发光云朵灯牌、立体数字「10」与粉色礼盒均为现场氛围搭配参考，不含于本电子设计稿交付范围内。",
                    "叠贴安装提示：两块云朵装饰片建议背面贴 5mm–10mm 厚泡沫双面胶或小块废 KT 板垫高，立体叠贴在主板左上与右下位置以还原封面层次感。",
                ],
            }
        ],
        "showcase": {
            "width_px": 1080,
            "height_px": 1440,
            "aspect_ratio": "3:4",
            "background_hex": "#FAF3E8",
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
    print(f"[DONE] YS-17 5-piece masters & config written -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
