#!/usr/bin/env python3
"""
generate_ys10_masters.py - Zero-AI-Quota 7-Piece 100 DPI Print Master & Cutline Builder
for YS-10 (油画棒大苹果摇头萌娃 · Interactive Bobble-Head Apple Birthday 7-Piece Photo-Custom Set).

Reads archived sources in sets/YS-10/00_raw_ingest/:
  1. YS10_02_part_apple_board.jpg -> main_board (1760x1800mm blank oil-pastel apple backdrop; outer thin grey hairline stripped;
     0 interior holes / no pre-cut holes; dynamic center age '4th' + 6 customizable semicircular labels + subtle mount micro-dots)
  2. YS10_03_part_demo_heads.jpg  -> 2x3 auto-split into 6 independent die-cut bobble-head standees (360x360mm each,
     coral outline preserved, smooth 7mm outer white-rim cutline, 0 interior holes) AND exported into
     sets/YS-10/03_orders/TEST_001/input_photos/ (01_lovely.png .. 06_active.png) for TEST_001 & future client photo swaps.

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


def upscale_realesrgan(src_img: Path, project_root: Path, model: str = "realesrgan-x4plus-anime") -> Image.Image:
    """Upscale an input image 4x with local Real-ESRGAN-ncnn-vulkan (0 API cost)."""
    esr_exe = project_root / "tools" / "realesrgan" / "realesrgan-ncnn-vulkan.exe"
    if esr_exe.exists():
        with tempfile.TemporaryDirectory(prefix="ys10_esr_") as td:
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
    rgb_arr: np.ndarray, solid_mask: np.ndarray, strip_px: int = 18, max_chroma: int = 34
) -> tuple[np.ndarray, np.ndarray]:
    """Strip ultra-thin neutral-grey simulated die-cut outline strictly in outermost `strip_px` rim."""
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner = cv2.erode(solid_mask, k_erode, iterations=1)
    rim = cv2.subtract(solid_mask, inner) > 0

    r, g, b = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = rgb_arr.max(axis=2).astype(np.int16) - rgb_arr.min(axis=2).astype(np.int16)
    is_hairline = rim & (luma < 238) & (chroma <= max_chroma)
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
    offset_mm: float,
    close_gap_mm: float = 14.0,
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
    if close_gap_mm > 0:
        k_close = max(3, int(round(close_gap_mm * px_per_mm)) | 1)
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    k_dil = max(3, int(round(offset_mm * 2.0 * px_per_mm)) | 1)
    dilated = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)), iterations=1)

    k_blur = max(5, int(round(3.8 * px_per_mm)) | 1)
    blurred = cv2.GaussianBlur(dilated, (k_blur, k_blur), 0)
    _, smooth_mask = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    cnts, _ = cv2.findContours(smooth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = max(cnts, key=cv2.contourArea)

    peri = cv2.arcLength(outer, True)
    eps = max(1.6, peri * 0.0011)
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
        c1 = p1 + (p2 - p0) * tension
        c2 = p2 - (p3 - p1) * tension
        for cp, anchor in ((c1, p1), (c2, p2)):
            dv = cp - anchor
            d = math.hypot(dv[0], dv[1])
            max_d = min(seg_len * 0.34, 14.0)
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
  <title>YS-10 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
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
    set_paths = get_set_paths(project_root, "YS-10")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    for stale in ("ys10_main_template.svg", "ys10_spoon_template.svg", "ys10_fork_template.svg"):
        sp = master_dir / stale
        if sp.exists():
            sp.unlink()

    p_apple = raw_dir / "YS10_02_part_apple_board.jpg"
    p_heads = raw_dir / "YS10_03_part_demo_heads.jpg"
    for req_p in (p_apple, p_heads):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required YS-10 source image: {req_p}")

    pieces_cfg: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 1. main_board (Blank Oil-Pastel Apple Backdrop, 1760x1800mm trim, 0 interior holes)
    # ------------------------------------------------------------------
    apple_up = upscale_realesrgan(p_apple, project_root)
    apple_arr = pad_white(np.array(apple_up), pad=32)
    fg_a = extract_border_flood_mask(apple_arr, white_min=238, sat_max=16)
    cnts_a, _ = cv2.findContours(fg_a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    solid_a = np.zeros_like(fg_a)
    cv2.drawContours(solid_a, [max(cnts_a, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)

    # Strip thin outer grey simulated die-cut hairline cleanly
    apple_arr, clean_a = strip_simulated_outer_hairline(apple_arr, solid_a, strip_px=20, max_chroma=34)

    ys_a, xs_a = np.where(clean_a > 0)
    x0, x1 = max(0, int(xs_a.min()) - 4), min(apple_arr.shape[1], int(xs_a.max()) + 4)
    y0, y1 = max(0, int(ys_a.min()) - 4), min(apple_arr.shape[0], int(ys_a.max()) + 4)
    sub_rgb_a = apple_arr[y0:y1, x0:x1]
    sub_mask_a = cv2.GaussianBlur(clean_a[y0:y1, x0:x1], (3, 3), 0)
    apple_rgba = Image.fromarray(np.dstack([sub_rgb_a, sub_mask_a]), mode="RGBA")

    trim_w_mm = 1760.0
    trim_h_mm = 1800.0
    canvas_w_mm = trim_w_mm + 2.0 * BLEED_MM
    canvas_h_mm = trim_h_mm + 2.0 * BLEED_MM
    apple_offset_mm = 8.0
    safe_pad = apple_offset_mm + 8.0
    ratio_a = apple_rgba.size[0] / apple_rgba.size[1]
    avail_w = trim_w_mm - 2.0 * safe_pad
    avail_h = trim_h_mm - 2.0 * safe_pad
    if avail_w / avail_h >= ratio_a:
        art_h_mm = avail_h
        art_w_mm = art_h_mm * ratio_a
    else:
        art_w_mm = avail_w
        art_h_mm = art_w_mm / ratio_a

    cw_px, ch_px = mm_to_px(canvas_w_mm, DPI), mm_to_px(canvas_h_mm, DPI)
    aw_px, ah_px = mm_to_px(art_w_mm, DPI), mm_to_px(art_h_mm, DPI)
    canvas_a = Image.new("RGBA", (cw_px, ch_px), (255, 255, 255, 0))
    canvas_a.alpha_composite(
        apple_rgba.resize((aw_px, ah_px), Image.Resampling.LANCZOS),
        ((cw_px - aw_px) // 2, (ch_px - ah_px) // 2),
    )

    cut_d_a, (cut_bw_a, cut_bh_a) = extract_smooth_closed_cutline_path(
        canvas_a, canvas_w_mm, canvas_h_mm, offset_mm=apple_offset_mm, close_gap_mm=18.0
    )
    flat_a = Image.new("RGB", (cw_px, ch_px), (255, 255, 255))
    flat_a.paste(canvas_a, (0, 0), canvas_a)
    art_name_a = "ys10_main_board_artwork.png"
    tpl_name_a = "ys10_main_board_template.svg"
    flat_a.save(master_dir / art_name_a, format="PNG", dpi=(DPI, DPI), optimize=True)
    (master_dir / tpl_name_a).write_text(
        build_master_template_svg("main_board", art_name_a, canvas_w_mm, canvas_h_mm, cut_d_a), encoding="utf-8"
    )
    print(f"[MASTER] main_board             -> {cw_px}x{ch_px}px | trim={trim_w_mm:g}x{trim_h_mm:g}mm | diecut={cut_bw_a}x{cut_bh_a}mm")

    # Semicircular 6-head mount coordinates & labels on canvas (1780 x 1820 mm)
    # Tuned cleanly inside the blank cream apple interior with zero collision against oil-pastel rim
    head_specs = [
        ("01", "lovely", ":) LOVELY", 485.0, 800.0, 975.0),
        ("02", "cute", ":) CUTE", 890.0, 725.0, 895.0),
        ("03", "chubby", ":) CHUBBY", 1295.0, 800.0, 975.0),
        ("04", "clever", ":) CLEVER", 545.0, 1210.0, 1385.0),
        ("05", "innocent", ":) INNOCENT", 890.0, 1370.0, 1545.0),
        ("06", "active", ":) ACTIVE", 1235.0, 1210.0, 1385.0),
    ]

    dynamic_texts_main = [
        {
            "field": "age",
            "element_id": "age_text",
            "default_value": "4th",
            "color": "#F07462",
            "font_file": "DynaPuff-Bold.ttf",
            "font_family": "YS10AgeBubbleFont",
            "base_font_size_mm": 275.0,
            "letter_spacing_ratio": 0.04,
            "style_preset": "pastel_3d",
            "box_mm": {
                "x": 585.0,
                "y": 970.0,
                "w": 610.0,
                "h": 295.0,
            },
        }
    ]
    guide_dots_main = []
    for num, slug, default_lbl, cx, cy_head, cy_lbl in head_specs:
        guide_dots_main.append({"id": f"mount_{num}", "label": default_lbl, "cx_mm": cx, "cy_mm": cy_head})
        dynamic_texts_main.append(
            {
                "field": f"label_{num}",
                "element_id": f"label_{num}_text",
                "default_value": default_lbl,
                "color": "#382E29",
                "font_file": "ResourceHanRoundedCN-Bold.ttf",
                "font_family": "YS10LabelRoundedFont",
                "base_font_size_mm": 38.0,
                "letter_spacing_ratio": 0.04,
                "halo_color": "#FFFDF9",
                "halo_width_px": 14.0,
                "box_mm": {
                    "x": round(cx - 155.0, 1),
                    "y": round(cy_lbl - 30.0, 1),
                    "w": 310.0,
                    "h": 60.0,
                },
            }
        )

    pieces_cfg["main_board"] = {
        "label": "油画棒大苹果主背景板（不开孔通用版 · 含动态岁数与6枚标签）",
        "short_label": "油画棒大苹果主背景板",
        "display_dim": f"{int(trim_w_mm//10)}×{int(trim_h_mm//10)}cm",
        "install_mode": "落地支架（主板不开孔）",
        "template_file": tpl_name_a,
        "trim_width_mm": trim_w_mm,
        "trim_height_mm": trim_h_mm,
        "bleed_mm": BLEED_MM,
        "canvas_width_mm": canvas_w_mm,
        "canvas_height_mm": canvas_h_mm,
        "cutline_layer_id": "cutline_contour",
        "cutline_type": "die_cut",
        "cut_offset_mm": apple_offset_mm,
        "artwork_placed_mm": [round(art_w_mm, 2), round(art_h_mm, 2)],
        "cutline_outer_bbox_mm": [cut_bw_a, cut_bh_a],
        "stand_note": "主板内部绝不掏空，背面配落地加重支架/背景架；正面含极淡 6 点定位微标，支持弹簧摇摇乐免打孔贴装或电动摇摆机芯穿孔安装",
        "show_guide_dots": True,
        "guide_dots_mm": guide_dots_main,
        "photo_slots": [],
        "dynamic_texts": dynamic_texts_main,
    }

    # ------------------------------------------------------------------
    # 2. Split YS10_03_part_demo_heads.jpg (2x3) -> 6 standalone die-cut head standees
    # ------------------------------------------------------------------
    heads_up = upscale_realesrgan(p_heads, project_root)
    h_arr = np.array(heads_up)
    hh, hw = h_arr.shape[:2]
    fg_h = extract_border_flood_mask(h_arr, white_min=240, sat_max=14)
    cnts_h, _ = cv2.findContours(fg_h, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    major = [c for c in cnts_h if cv2.contourArea(c) > 80000]
    if len(major) != 6:
        raise RuntimeError(f"Expected 6 head cutouts in YS10_03_part_demo_heads.jpg, found {len(major)}")
    # Sort 2 rows x 3 columns
    major.sort(key=lambda c: (0 if cv2.boundingRect(c)[1] < hh // 2 else 1, cv2.boundingRect(c)[0]))

    test_photos_dir = raw_dir / "demo_heads_split"
    test_photos_dir.mkdir(parents=True, exist_ok=True)
    for old_f in test_photos_dir.glob("*"):
        if old_f.is_file():
            old_f.unlink()

    head_trim_mm = 360.0
    head_canvas_mm = head_trim_mm + 2.0 * BLEED_MM  # 380mm
    head_offset_mm = 7.0
    head_pad_mm = 18.0
    hcw_px = mm_to_px(head_canvas_mm, DPI)

    for idx, (cnt, (num, slug, default_lbl, _, _, _)) in enumerate(zip(major, head_specs), start=1):
        bx, by, bw, bh = cv2.boundingRect(cnt)
        pad_c = 16
        x0 = max(0, bx - pad_c)
        y0 = max(0, by - pad_c)
        x1 = min(hw, bx + bw + pad_c)
        y1 = min(hh, by + bh + pad_c)

        # Clean mask strictly for this component (preserving coral outline & 0 interior holes)
        comp_mask = np.zeros((hh, hw), dtype=np.uint8)
        cv2.drawContours(comp_mask, [cnt], -1, 255, thickness=cv2.FILLED)
        sub_rgb = h_arr[y0:y1, x0:x1].copy()
        sub_m = comp_mask[y0:y1, x0:x1]
        # Clean exterior pixels around component to pure white
        sub_rgb[sub_m == 0] = [255, 255, 255]

        # Save high-res split cutout photo into TEST_001/input_photos/ (upscaled slightly if needed to stay >= 1350px)
        photo_out = test_photos_dir / f"{num}_{slug}.png"
        sub_im = Image.fromarray(sub_rgb, mode="RGB")
        if min(sub_im.size) < 1380:
            sc_up = 1380.0 / min(sub_im.size)
            sub_im = sub_im.resize((int(round(sub_im.size[0] * sc_up)), int(round(sub_im.size[1] * sc_up))), Image.Resampling.LANCZOS)
        sub_im.save(photo_out, format="PNG", optimize=True)

        # Build clean blank white master background (so build_order composites input_photos cleanly on top!)
        # AND extract exact matching 1:1 smooth closed outer cutline from this demo head
        piece_rgba = Image.fromarray(np.dstack([sub_rgb, cv2.GaussianBlur(sub_m, (3, 3), 0)]), mode="RGBA")
        avail_px = hcw_px - 2 * mm_to_px(head_pad_mm, DPI)
        sc = min(avail_px / piece_rgba.size[0], avail_px / piece_rgba.size[1])
        nw, nh = int(round(piece_rgba.size[0] * sc)), int(round(piece_rgba.size[1] * sc))
        canvas_h_rgba = Image.new("RGBA", (hcw_px, hcw_px), (255, 255, 255, 0))
        canvas_h_rgba.alpha_composite(
            piece_rgba.resize((nw, nh), Image.Resampling.LANCZOS),
            ((hcw_px - nw) // 2, (hcw_px - nh) // 2),
        )
        cut_d_h, (cut_bw_h, cut_bh_h) = extract_smooth_closed_cutline_path(
            canvas_h_rgba, head_canvas_mm, head_canvas_mm, offset_mm=head_offset_mm, close_gap_mm=10.0
        )

        # Blank pure-white master artwork (actual head photo comes from order's input_photos via standalone_cutout!)
        key = f"standee_head_{num}"
        art_name = f"ys10_{key}_artwork.png"
        tpl_name = f"ys10_{key}_template.svg"
        Image.new("RGB", (hcw_px, hcw_px), (255, 255, 255)).save(
            master_dir / art_name, format="PNG", dpi=(DPI, DPI), optimize=True
        )
        (master_dir / tpl_name).write_text(
            build_master_template_svg(key, art_name, head_canvas_mm, head_canvas_mm, cut_d_h), encoding="utf-8"
        )
        pieces_cfg[key] = {
            "label": f"独立摇头萌娃头像 #{idx}（{default_lbl}）",
            "short_label": f"摇头头像 {default_lbl}",
            "display_dim": f"{int(head_trim_mm//10)}×{int(head_trim_mm//10)}cm",
            "install_mode": "摇摇乐/摇摆机芯件",
            "template_file": tpl_name,
            "trim_width_mm": head_trim_mm,
            "trim_height_mm": head_trim_mm,
            "bleed_mm": BLEED_MM,
            "canvas_width_mm": head_canvas_mm,
            "canvas_height_mm": head_canvas_mm,
            "cutline_layer_id": "cutline_contour",
            "cutline_type": "die_cut",
            "cut_offset_mm": head_offset_mm,
            "cutline_outer_bbox_mm": [cut_bw_h, cut_bh_h],
            "stand_note": "独立异形摇头头像件（不印死在主板上），配透明弹簧摇摇乐底座或电动摇摆机芯使用",
            "photo_slots": [
                {
                    "id": f"slot_{num}",
                    "order": idx,
                    "shape": "standalone_cutout",
                    "overlay_on_top": True,
                    "pad_mm": head_pad_mm,
                    "label": default_lbl,
                }
            ],
        }
        print(f"[MASTER] {key:22s} -> {hcw_px}x{hcw_px}px | diecut={cut_bw_h}x{cut_bh_h}mm | photo={photo_out.name}")

    cfg_path = project_root / "config" / "ys10_defaults.json"
    cfg = {
        "set_id": "YS-10",
        "set_name": "油画棒大苹果摇头萌娃",
        "delivery_mode": "A_CUSTOM_PRINT_PACK_ONLY",
        "sku_mode": "photo_custom",
        "has_photo_slots": True,
        "has_dynamic_text": True,
        "dpi": DPI,
        "bleed_mm": BLEED_MM,
        "color_mode": "RGB",
        "alpha_policy": "opaque_rgb",
        "typography": {
            "nickname_font_file": "DynaPuff-Bold.ttf",
            "nickname_font_family": "YS10AgeBubbleFont",
            "fallback_font_stack": "'ResourceHanRoundedCN-Bold', 'Microsoft YaHei', sans-serif",
            "default_nickname": "",
            "default_subtitle": "",
            "base_font_size_mm": 215.0,
            "max_chars_before_shrink": 4,
        },
        "pieces": pieces_cfg,
        "extra_guide_sections": [
            {
                "title": "三、摇头互动配件安装指引（左右摇晃效果二选一）",
                "bullets": [
                    "主板出厂为【不开孔通用版】，画面内部绝不掏空；6 个宝宝头像均为独立异形小板（不印死在主板上），主板正面 6 个标签上方已印制极淡微点定位辅助标，装上头像后完全遮挡。",
                    "方案① 免打孔省事版（推荐）：淘宝/拼多多自购 6 个「透明弹簧摇摇乐底座」（约 ¥1~2/个），撕开底座背胶贴在主板对应微点定位处，再把 6 块独立宝宝头像贴到弹簧顶面，轻碰或微风吹拂即可左右摇晃。",
                    "方案② 电动持续摇摆版：自购 6 个「电池/太阳能 KT 板摇摆机芯」，用美工刀/剪刀在主板 6 处微点定位中心戳约 1–1.5cm 小圆孔，将机芯粘在主板背面并把摆臂穿过圆孔粘在对应宝宝头像背面，开机即可持续自动左右摇摆。",
                ],
            }
        ],
        "showcase": {
            "width_px": 1080,
            "height_px": 1440,
            "aspect_ratio": "3:4",
            "background_hex": "#FBF6F0",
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
    print(f"[DONE] YS-10 7-piece masters, TEST_001 split head photos & config written -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
