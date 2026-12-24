#!/usr/bin/env python3
"""
generate_ys09_masters.py - Zero-AI-Quota 3-Piece 100 DPI Print Master & Cutline Builder
for YS-09 (繁花福禄六十寿宴 · 60th Birthday Peony & Gold Gourd 3-Piece Fixed Set, ¥39).

Reads the 3 individual part images archived in sets/YS-09/00_raw_ingest/:
  1. YS09_02_part_main_board.jpg          -> main_board (1660x2100mm overall die-cut incl. top-right blossom & left peony breakout; core burgundy board ~100x195cm; 6mm safety outer cutline, 0 interior holes)
  2. YS09_03_part_gourd_standee.jpg       -> standee_gourd (850x1200mm golden peony '福' gourd standee, outer hairline stripped, 6mm safety cutline, 0 interior holes)
  3. YS09_04_part_ruyi_floral_standee.jpg -> standee_ruyi_floral (1050x750mm auspicious cloud & twin floral ground standee, outer hairline stripped, unified bottom-bridged 6mm safety cutline, 0 interior holes)

Uses local Real-ESRGAN-ncnn-vulkan (realesrgan-x4plus-anime, 4x GPU super-resolution) with
zero external AI image-generation quota consumption.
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
CUT_OFFSET_MM = 6.0


def upscale_realesrgan(src_img: Path, project_root: Path, model: str = "realesrgan-x4plus-anime") -> Image.Image:
    """Upscale an input image 4x with local Real-ESRGAN-ncnn-vulkan (0 API cost)."""
    esr_exe = project_root / "tools" / "realesrgan" / "realesrgan-ncnn-vulkan.exe"
    if esr_exe.exists():
        with tempfile.TemporaryDirectory(prefix="ys09_esr_") as td:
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


def pad_white(rgb_arr: np.ndarray, pad: int = 32) -> np.ndarray:
    return cv2.copyMakeBorder(rgb_arr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def extract_border_flood_mask(rgb_arr: np.ndarray, white_min: int = 238, sat_max: int = 16) -> np.ndarray:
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
    rgb_arr: np.ndarray,
    solid_mask: np.ndarray,
    strip_px: int = 24,
    max_chroma: int = 34,
    keep_all_major: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Remove thin dark-grey simulated die-cut hairline along the outermost `strip_px` rim
    of sticker-style source images, then re-flood-fill so the foreground mask hugs the real artwork.
    When `keep_all_major=True`, keeps all major foreground components (for multi-cluster bridged pieces).
    """
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner = cv2.erode(solid_mask, k_erode, iterations=1)
    rim = cv2.subtract(solid_mask, inner) > 0

    r, g, b = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = rgb_arr.max(axis=2).astype(np.int16) - rgb_arr.min(axis=2).astype(np.int16)
    is_hairline = rim & (luma < 236) & (chroma <= max_chroma)
    hair_u8 = cv2.dilate(is_hairline.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)

    cleaned_rgb = rgb_arr.copy()
    cleaned_rgb[(hair_u8 > 0) & rim] = [255, 255, 255]

    # Re-run border flood-fill on cleaned RGB so the exposed white gap between hairline and artwork becomes background
    fg2 = extract_border_flood_mask(cleaned_rgb, white_min=238, sat_max=16)
    cnts, _ = cv2.findContours(fg2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise RuntimeError("No contours remained after hairline stripping.")

    final_mask = np.zeros_like(fg2)
    if keep_all_major:
        max_area = max(cv2.contourArea(c) for c in cnts)
        kept = [c for c in cnts if cv2.contourArea(c) >= max(400.0, max_area * 0.0008)]
        cv2.drawContours(final_mask, kept, -1, 255, thickness=cv2.FILLED)
    else:
        largest = max(cnts, key=cv2.contourArea)
        cv2.drawContours(final_mask, [largest], -1, 255, thickness=cv2.FILLED)

    return cleaned_rgb, final_mask


def extract_smooth_closed_cutline_path(
    rgba_img: Image.Image,
    canvas_w_mm: float,
    canvas_h_mm: float,
    offset_mm: float = CUT_OFFSET_MM,
    close_gap_mm: float = 20.0,
    bridge_bottom_mm: float = 0.0,
) -> tuple[str, tuple[float, float]]:
    """Extract a single smooth closed outer die-cut SVG <path> (0 interior holes)."""
    arr = np.array(rgba_img)
    h_px, w_px = arr.shape[:2]
    mask = (arr[:, :, 3] > 28).astype(np.uint8) * 255

    cnts_init, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts_init:
        raise ValueError("Empty alpha mask when extracting cutline.")
    solid = np.zeros_like(mask)
    cv2.drawContours(solid, cnts_init, -1, 255, thickness=cv2.FILLED)

    px_per_mm = w_px / canvas_w_mm

    # Optional bottom-base bridge for multi-cluster ground standees (e.g. YS09_04 left floral + right floral)
    if bridge_bottom_mm > 0:
        ys, xs = np.where(solid > 0)
        y_base = int(np.percentile(ys, 98.5))
        bridge_h = max(8, int(round(bridge_bottom_mm * px_per_mm)))
        # Bridge across the flat grass base connecting left & right floral clusters
        y_band_top = max(0, y_base - int(round(75.0 * px_per_mm)))
        ys_b, xs_b = np.where(solid[y_band_top : y_base + 1, :] > 0)
        if len(xs_b) > 0:
            bx0, bx1 = int(xs_b.min()), int(xs_b.max())
            cv2.rectangle(solid, (bx0, max(0, y_base - bridge_h)), (bx1, y_base), 255, thickness=-1)

    if close_gap_mm > 0:
        k_close = max(3, int(round(close_gap_mm * px_per_mm)) | 1)
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    # Ensure strictly 1 connected component before dilation if tiny isolated blossom petals sit near twigs
    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(solid)
    if num_lbl > 2:
        # Bridge any smaller components to the main component via minimal straight line
        areas = stats[1:, cv2.CC_STAT_AREA]
        main_idx = int(np.argmax(areas)) + 1
        main_pts = np.column_stack(np.where(lbls == main_idx))
        step_m = max(1, len(main_pts) // 2000)
        main_sub = main_pts[::step_m]
        thick_px = max(6, int(round(8.0 * px_per_mm)))
        for ci in range(1, num_lbl):
            if ci == main_idx:
                continue
            c_pts = np.column_stack(np.where(lbls == ci))
            if len(c_pts) == 0:
                continue
            step_c = max(1, len(c_pts) // 400)
            c_sub = c_pts[::step_c]
            # Find nearest pair
            d2 = ((c_sub[:, None, :] - main_sub[None, :, :]) ** 2).sum(axis=2)
            idx_flat = int(np.argmin(d2))
            ic, im_i = divmod(idx_flat, len(main_sub))
            pt1 = (int(c_sub[ic, 1]), int(c_sub[ic, 0]))
            pt2 = (int(main_sub[im_i, 1]), int(main_sub[im_i, 0]))
            cv2.line(solid, pt1, pt2, 255, thickness=thick_px)

    k_dil = max(3, int(round(offset_mm * 2.0 * px_per_mm)) | 1)
    dilated = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)), iterations=1)

    k_blur = max(5, int(round(4.0 * px_per_mm)) | 1)
    blurred = cv2.GaussianBlur(dilated, (k_blur, k_blur), 0)
    _, smooth_mask = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    cnts, _ = cv2.findContours(smooth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = max(cnts, key=cv2.contourArea)

    peri = cv2.arcLength(outer, True)
    eps = max(1.2, peri * 0.00055)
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
        # Keep long straight board edges (e.g. burgundy rectangle sides) razor-straight without Bezier pillow bow!
        if seg_len >= 55.0:
            segs.append(f"L {p2[0]:.2f} {p2[1]:.2f}")
            continue
        c1 = p1 + (p2 - p0) * tension
        c2 = p2 - (p3 - p1) * tension
        for cp, anchor in ((c1, p1), (c2, p2)):
            dv = cp - anchor
            d = math.hypot(dv[0], dv[1])
            max_d = min(seg_len * 0.30, 12.0)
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
  <title>YS-09 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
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
    set_paths = get_set_paths(project_root, "YS-09")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    for stale in ("ys09_main_template.svg", "ys09_spoon_template.svg", "ys09_fork_template.svg"):
        sp = master_dir / stale
        if sp.exists():
            sp.unlink()

    p_main = raw_dir / "YS09_02_part_main_board.jpg"
    p_gourd = raw_dir / "YS09_03_part_gourd_standee.jpg"
    p_ruyi = raw_dir / "YS09_04_part_ruyi_floral_standee.jpg"
    for req_p in (p_main, p_gourd, p_ruyi):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required YS-09 source part: {req_p}")

    # 3 die-cut pieces (all 6mm safety outer cutline, 0 interior holes, native 1:1 aspect ratio)
    jobs = [
        {
            "key": "main_board",
            "label": "繁花福禄六十寿宴破框主背景板",
            "short_label": "繁花六十寿宴主背景板",
            "install_mode": "落地支架",
            "src": p_main,
            "trim_w_mm": 1660.0,  # Core burgundy board ~100x195cm + left peony & top-right blossom breakout -> exact 1:1 native ratio
            "trim_h_mm": 2100.0,
            "strip_px": 0,  # Pure artwork on white, no outer simulated hairline
            "keep_all_major": True,  # Keep delicate outer peach-blossom petals
            "close_gap_mm": 38.0,  # Smoothly connect delicate left peach twigs into solid board
            "bridge_bottom_mm": 0.0,
            "stand_note": "背面配 2 组落地加重铁艺支架/T型底座（支持成交后按场地等比定制尺寸）",
        },
        {
            "key": "standee_gourd",
            "label": "国潮金葫芦福字异形立牌",
            "short_label": "国潮金葫芦福字立牌",
            "install_mode": "三角支架",
            "src": p_gourd,
            "trim_w_mm": 850.0,
            "trim_h_mm": 1200.0,
            "strip_px": 24,  # Strip thin grey simulated die-cut hairline cleanly
            "keep_all_major": False,
            "close_gap_mm": 14.0,
            "bridge_bottom_mm": 0.0,
            "stand_note": "背面配双槽落地 KT 板三角支架",
        },
        {
            "key": "standee_ruyi_floral",
            "label": "如意祥云繁花地置异形牌",
            "short_label": "如意祥云繁花地置牌",
            "install_mode": "三角支架",
            "src": p_ruyi,
            "trim_w_mm": 1050.0,
            "trim_h_mm": 750.0,
            "strip_px": 22,  # Strip thin grey simulated die-cut hairline cleanly
            "keep_all_major": True,  # Preserve BOTH left floral+ruyi AND right floral cluster
            "close_gap_mm": 26.0,  # Smoothly join delicate twigs & leaves into solid contour
            "bridge_bottom_mm": 22.0,  # Connect left & right clusters cleanly along grass base
            "stand_note": "背面配双组 KT 板矮三角支架（稳固地置，画面内部不掏空）",
        },
    ]

    pieces_cfg: dict[str, dict] = {}
    for job in jobs:
        key = job["key"]
        up_im = upscale_realesrgan(job["src"], project_root)
        arr = pad_white(np.array(up_im), pad=32)

        fg = extract_border_flood_mask(arr, white_min=238, sat_max=16)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        solid = np.zeros_like(fg)
        if job["keep_all_major"]:
            max_a = max(cv2.contourArea(c) for c in cnts)
            kept = [c for c in cnts if cv2.contourArea(c) >= max(400.0, max_a * 0.0005)]
            cv2.drawContours(solid, kept, -1, 255, thickness=cv2.FILLED)
        else:
            largest = max(cnts, key=cv2.contourArea)
            cv2.drawContours(solid, [largest], -1, 255, thickness=cv2.FILLED)

        if job["strip_px"] > 0:
            arr, clean_mask = strip_simulated_outer_hairline(
                arr, solid, strip_px=job["strip_px"], keep_all_major=job["keep_all_major"]
            )
        else:
            clean_mask = solid

        ys, xs = np.where(clean_mask > 0)
        x0, x1 = max(0, int(xs.min()) - 4), min(arr.shape[1], int(xs.max()) + 4)
        y0, y1 = max(0, int(ys.min()) - 4), min(arr.shape[0], int(ys.max()) + 4)
        sub_rgb = arr[y0:y1, x0:x1]
        sub_a = cv2.GaussianBlur(clean_mask[y0:y1, x0:x1], (3, 3), 0)
        piece_rgba = Image.fromarray(np.dstack([sub_rgb, sub_a]), mode="RGBA")
        pw, ph = piece_rgba.size
        ratio = pw / ph

        trim_w_mm = float(job["trim_w_mm"])
        trim_h_mm = float(job["trim_h_mm"])
        canvas_w_mm = trim_w_mm + 2.0 * BLEED_MM
        canvas_h_mm = trim_h_mm + 2.0 * BLEED_MM

        # Fit artwork strictly inside trim box minus 6mm safety offset + 6mm breathing room, keeping 100% native aspect ratio
        safe_pad_mm = CUT_OFFSET_MM + 8.0
        avail_w = trim_w_mm - 2.0 * safe_pad_mm
        avail_h = trim_h_mm - 2.0 * safe_pad_mm
        if avail_w / avail_h >= ratio:
            art_h_mm = avail_h
            art_w_mm = art_h_mm * ratio
        else:
            art_w_mm = avail_w
            art_h_mm = art_w_mm / ratio

        cw_px, ch_px = mm_to_px(canvas_w_mm, DPI), mm_to_px(canvas_h_mm, DPI)
        aw_px, ah_px = mm_to_px(art_w_mm, DPI), mm_to_px(art_h_mm, DPI)

        canvas_rgba = Image.new("RGBA", (cw_px, ch_px), (255, 255, 255, 0))
        resized = piece_rgba.resize((aw_px, ah_px), Image.Resampling.LANCZOS)
        canvas_rgba.alpha_composite(resized, ((cw_px - aw_px) // 2, (ch_px - ah_px) // 2))

        cut_d, (cut_bw, cut_bh) = extract_smooth_closed_cutline_path(
            canvas_rgba,
            canvas_w_mm,
            canvas_h_mm,
            offset_mm=CUT_OFFSET_MM,
            close_gap_mm=job["close_gap_mm"],
            bridge_bottom_mm=job["bridge_bottom_mm"],
        )

        flat_rgb = Image.new("RGB", (cw_px, ch_px), (255, 255, 255))
        flat_rgb.paste(canvas_rgba, (0, 0), canvas_rgba)

        art_name = f"ys09_{key}_artwork.png"
        tpl_name = f"ys09_{key}_template.svg"
        flat_rgb.save(master_dir / art_name, format="PNG", dpi=(DPI, DPI), optimize=True)
        (master_dir / tpl_name).write_text(
            build_master_template_svg(key, art_name, canvas_w_mm, canvas_h_mm, cut_d), encoding="utf-8"
        )
        pieces_cfg[key] = {
            "label": job["label"],
            "short_label": job["short_label"],
            "display_dim": f"{int(trim_w_mm//10)}×{int(trim_h_mm//10)}cm",
            "install_mode": job["install_mode"],
            "template_file": tpl_name,
            "trim_width_mm": trim_w_mm,
            "trim_height_mm": trim_h_mm,
            "bleed_mm": BLEED_MM,
            "canvas_width_mm": canvas_w_mm,
            "canvas_height_mm": canvas_h_mm,
            "cutline_layer_id": "cutline_contour",
            "cutline_type": "die_cut",
            "cut_offset_mm": CUT_OFFSET_MM,
            "artwork_placed_mm": [round(art_w_mm, 2), round(art_h_mm, 2)],
            "cutline_outer_bbox_mm": [cut_bw, cut_bh],
            "stand_note": job["stand_note"],
            "photo_slots": [],
        }
        print(f"[MASTER] {key:22s} -> {cw_px}x{ch_px}px | trim={trim_w_mm:g}x{trim_h_mm:g}mm | diecut={cut_bw}x{cut_bh}mm")

    cfg_path = project_root / "config" / "ys09_defaults.json"
    cfg = {
        "set_id": "YS-09",
        "set_name": "繁花福禄六十寿宴",
        "delivery_mode": "A_FIXED_PRINT_PACK_ONLY",
        "sku_mode": "fixed_set",
        "has_photo_slots": False,
        "has_dynamic_text": False,
        "dpi": DPI,
        "bleed_mm": BLEED_MM,
        "color_mode": "RGB",
        "alpha_policy": "opaque_rgb",
        "typography": {
            "nickname_font_file": "ResourceHanRoundedCN-Bold.ttf",
            "nickname_font_family": "YS01CommercialFont",
            "fallback_font_stack": "'Microsoft YaHei', sans-serif",
            "default_nickname": "",
            "default_subtitle": "",
            "base_font_size_mm": 52.8,
            "max_chars_before_shrink": 4,
        },
        "pieces": pieces_cfg,
        "showcase": {
            "width_px": 1080,
            "height_px": 1440,
            "aspect_ratio": "3:4",
            "background_hex": "#F9F2EC",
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
    print(f"[DONE] YS-09 3-piece masters & config written -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
