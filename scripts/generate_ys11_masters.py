#!/usr/bin/env python3
"""
generate_ys11_masters.py - Zero-AI-Quota 3-Piece 100 DPI Print Master & Cutline Builder
for YS-11 (红丝绒奶油婚礼迎宾 · Vintage Burgundy Velvet & Cream Lace Wedding 3-Piece Text-Custom Set, ¥49).

Reads the 3 individual part images archived in sets/YS-11/00_raw_ingest/:
  1. YS11_02_part_main_board.jpg  -> main_board (1400x2100mm warm ivory matte rectangular backdrop, 10mm mirror bleed,
     5 editable deep-burgundy wedding typography fields supporting both EN & CN customization)
  2. YS11_03_part_heart_left.jpg  -> standee_heart_left (620x700mm top-left large crimson velvet white-lace breakout heart,
     outer simulated hairline surgically stripped while preserving 100% of eyelet lace; 0 interior holes; 7mm smooth outer cutline)
  3. YS11_04_part_heart_right.jpg -> standee_heart_right (540x610mm mid-right medium crimson velvet white-lace breakout heart,
     outer simulated hairline surgically stripped while preserving 100% of eyelet lace; 0 interior holes; 7mm smooth outer cutline)

Uses local Real-ESRGAN-ncnn-vulkan (realesrgan-x4plus photorealistic texture model, 4x GPU super-resolution)
with zero external AI image-generation quota consumption.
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
        with tempfile.TemporaryDirectory(prefix="ys11_esr_") as td:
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


def extract_border_flood_mask(rgb_arr: np.ndarray, white_min: int = 242, sat_max: int = 12) -> np.ndarray:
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


def strip_simulated_outer_hairline_lace(
    rgb_arr: np.ndarray, solid_mask: np.ndarray, strip_px: int = 20, max_chroma: int = 28
) -> tuple[np.ndarray, np.ndarray]:
    """
    Surgically erase the thin neutral-grey simulated die-cut hairline sitting ~36px outside the
    white eyelet lace (at 4x scale), leaving 100% of the delicate cream-white eyelet lace intact.
    """
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner = cv2.erode(solid_mask, k_erode, iterations=1)
    rim = cv2.subtract(solid_mask, inner) > 0

    r, g, b = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = rgb_arr.max(axis=2).astype(np.int16) - rgb_arr.min(axis=2).astype(np.int16)
    is_hairline = rim & (luma < 240) & (chroma <= max_chroma)
    hair_u8 = cv2.dilate(is_hairline.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)

    cleaned_rgb = rgb_arr.copy()
    cleaned_rgb[(hair_u8 > 0) & rim] = [255, 255, 255]

    # Re-flood-fill with slightly gentler threshold (white_min=243, sat_max=10) so cream-white lace edges stay 100% solid!
    fg2 = extract_border_flood_mask(cleaned_rgb, white_min=243, sat_max=10)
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
    close_gap_mm: float = 12.0,
) -> tuple[str, tuple[float, float]]:
    """Extract a single smooth closed outer die-cut SVG <path> (0 interior holes, lace eyelets never punched)."""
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

    k_blur = max(5, int(round(4.0 * px_per_mm)) | 1)
    blurred = cv2.GaussianBlur(dilated, (k_blur, k_blur), 0)
    _, smooth_mask = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    cnts, _ = cv2.findContours(smooth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = max(cnts, key=cv2.contourArea)

    peri = cv2.arcLength(outer, True)
    eps = max(1.6, peri * 0.0014)
    approx = cv2.approxPolyDP(outer, eps, True).reshape(-1, 2).astype(np.float64)

    pts_mm = np.zeros_like(approx)
    pts_mm[:, 0] = np.clip(approx[:, 0] / px_per_mm, BLEED_MM + 0.5, canvas_w_mm - BLEED_MM - 0.5)
    pts_mm[:, 1] = np.clip(approx[:, 1] / px_per_mm, BLEED_MM + 0.5, canvas_h_mm - BLEED_MM - 0.5)

    bw_mm = round(float(pts_mm[:, 0].max() - pts_mm[:, 0].min()), 1)
    bh_mm = round(float(pts_mm[:, 1].max() - pts_mm[:, 1].min()), 1)

    n = len(pts_mm)
    segs: list[str] = [f"M {pts_mm[0, 0]:.2f} {pts_mm[0, 1]:.2f}"]
    tension = 0.22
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
            max_d = min(seg_len * 0.35, 16.0)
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
  <title>YS-11 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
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
    set_paths = get_set_paths(project_root, "YS-11")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    for stale in ("ys11_main_template.svg", "ys11_spoon_template.svg", "ys11_fork_template.svg"):
        sp = master_dir / stale
        if sp.exists():
            sp.unlink()

    p_main = raw_dir / "YS11_02_part_main_board.jpg"
    p_left = raw_dir / "YS11_03_part_heart_left.jpg"
    p_right = raw_dir / "YS11_04_part_heart_right.jpg"
    for req_p in (p_main, p_left, p_right):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required YS-11 source part: {req_p}")

    pieces_cfg: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 1. main_board (Warm cream paper rectangular backdrop, 1400x2100mm trim, 10mm mirror bleed)
    # ------------------------------------------------------------------
    main_up = upscale_realesrgan(p_main, project_root, model="realesrgan-x4plus")
    trim_w_mm = 1400.0
    trim_h_mm = 2100.0
    canvas_w_mm = trim_w_mm + 2.0 * BLEED_MM  # 1420mm
    canvas_h_mm = trim_h_mm + 2.0 * BLEED_MM  # 2120mm
    tw_px, th_px = mm_to_px(trim_w_mm, DPI), mm_to_px(trim_h_mm, DPI)
    cw_px, ch_px = mm_to_px(canvas_w_mm, DPI), mm_to_px(canvas_h_mm, DPI)
    bx_l = (cw_px - tw_px) // 2
    bx_r = cw_px - tw_px - bx_l
    by_t = (ch_px - th_px) // 2
    by_b = ch_px - th_px - by_t

    trim_resized = np.array(main_up.resize((tw_px, th_px), Image.Resampling.LANCZOS))
    full_bleed = cv2.copyMakeBorder(trim_resized, by_t, by_b, bx_l, bx_r, cv2.BORDER_REFLECT_101)
    art_name_m = "ys11_main_board_artwork.png"
    tpl_name_m = "ys11_main_board_template.svg"
    Image.fromarray(full_bleed).save(master_dir / art_name_m, format="PNG", dpi=(DPI, DPI), optimize=True)
    rect_d = f"M {BLEED_MM:g} {BLEED_MM:g} L {BLEED_MM + trim_w_mm:g} {BLEED_MM:g} L {BLEED_MM + trim_w_mm:g} {BLEED_MM + trim_h_mm:g} L {BLEED_MM:g} {BLEED_MM + trim_h_mm:g} Z"
    (master_dir / tpl_name_m).write_text(
        build_master_template_svg("main_board", art_name_m, canvas_w_mm, canvas_h_mm, rect_d), encoding="utf-8"
    )
    print(f"[MASTER] main_board             -> {cw_px}x{ch_px}px | trim={trim_w_mm:g}x{trim_h_mm:g}mm")

    # 5 customizable deep-burgundy editorial wedding text fields matching YS11_01_scene_cover.jpg
    # Leaves generous clear area at top-left (for large lace heart) & mid-right (for medium lace heart)
    burgundy = "#7B131D"
    dynamic_texts_main = [
        {
            "field": "couple_names",
            "element_id": "couple_names_text",
            "default_value": "Lin & Chen",
            "color": burgundy,
            "font_file": "Pacifico-Regular.ttf",
            "font_family": "YS11ScriptFont",
            "cjk_font_file": "LXGWWenKai-Bold.ttf",
            "cjk_font_family": "YS11CJKScriptFont",
            "base_font_size_mm": 152.0,
            "letter_spacing_ratio": 0.03,
            "font_weight": 400,
            "rotate_deg": -3.8,
            "box_mm": {
                "x": 280.0,
                "y": 485.0,
                "w": 1030.0,
                "h": 310.0,
            },
        },
        {
            "field": "welcome_line",
            "element_id": "welcome_line_text",
            "default_value": "Welcome",
            "color": burgundy,
            "font_file": "PlayfairDisplay-Bold.ttf",
            "font_family": "YS11SerifFont",
            "cjk_font_file": "NotoSerifSC-Bold.ttf",
            "cjk_font_family": "YS11CJKSerifFont",
            "base_font_size_mm": 120.0,
            "letter_spacing_ratio": 0.03,
            "rotate_deg": 6.2,
            "box_mm": {
                "x": 95.0,
                "y": 890.0,
                "w": 720.0,
                "h": 215.0,
            },
        },
        {
            "field": "accent_word",
            "element_id": "accent_word_text",
            "default_value": "LOVE",
            "color": burgundy,
            "font_file": "PlayfairDisplay-Bold.ttf",
            "font_family": "YS11SerifFont",
            "cjk_font_file": "NotoSerifSC-Bold.ttf",
            "cjk_font_family": "YS11CJKSerifFont",
            "base_font_size_mm": 134.0,
            "letter_spacing_ratio": 0.08,
            "rotate_deg": 6.2,
            "box_mm": {
                "x": 295.0,
                "y": 1065.0,
                "w": 570.0,
                "h": 220.0,
            },
        },
        {
            "field": "wedding_date",
            "element_id": "wedding_date_text",
            "default_value": "2027.05.20",
            "color": burgundy,
            "font_file": "PlayfairDisplay-Bold.ttf",
            "font_family": "YS11SerifFont",
            "cjk_font_file": "NotoSerifSC-Bold.ttf",
            "cjk_font_family": "YS11CJKSerifFont",
            "base_font_size_mm": 86.0,
            "letter_spacing_ratio": 0.05,
            "rotate_deg": 3.5,
            "box_mm": {
                "x": 310.0,
                "y": 1485.0,
                "w": 770.0,
                "h": 145.0,
            },
        },
        {
            "field": "event_title",
            "element_id": "event_title_text",
            "default_value": "Wedding Banquet",
            "color": burgundy,
            "font_file": "PlayfairDisplay-Bold.ttf",
            "font_family": "YS11SerifFont",
            "cjk_font_file": "NotoSerifSC-Bold.ttf",
            "cjk_font_family": "YS11CJKSerifFont",
            "base_font_size_mm": 84.0,
            "letter_spacing_ratio": 0.03,
            "font_style": "italic",
            "rotate_deg": 3.5,
            "box_mm": {
                "x": 215.0,
                "y": 1615.0,
                "w": 960.0,
                "h": 160.0,
            },
        },
    ]

    pieces_cfg["main_board"] = {
        "label": "暖米白复古婚礼迎宾主背景板（支持姓名/主题/日期定制）",
        "short_label": "暖米白婚礼迎宾主板",
        "display_dim": f"{int(trim_w_mm//10)}×{int(trim_h_mm//10)}cm",
        "install_mode": "落地支架",
        "template_file": tpl_name_m,
        "trim_width_mm": trim_w_mm,
        "trim_height_mm": trim_h_mm,
        "bleed_mm": BLEED_MM,
        "canvas_width_mm": canvas_w_mm,
        "canvas_height_mm": canvas_h_mm,
        "cutline_layer_id": "cutline_contour",
        "cutline_type": "rectangle",
        "cut_offset_mm": 0.0,
        "stand_note": "背面配落地加重支架/T型底座（成交后支持按酒店场地等比定制尺寸）",
        "photo_slots": [],
        "dynamic_texts": dynamic_texts_main,
    }

    # ------------------------------------------------------------------
    # 2 & 3. Red velvet white-lace breakout hearts (0 interior holes, hairline stripped)
    # ------------------------------------------------------------------
    heart_jobs = [
        (
            "standee_heart_left",
            "左上大号红丝绒白蕾丝爱心破框牌",
            "大号红丝绒蕾丝爱心",
            p_left,
            620.0,
            700.0,
            "背面用厚泡沫双面胶/纳米胶破框叠贴于主板左上角（蕾丝镂空不掏空）",
        ),
        (
            "standee_heart_right",
            "右中号红丝绒白蕾丝爱心破框牌",
            "中号红丝绒蕾丝爱心",
            p_right,
            540.0,
            610.0,
            "背面用厚泡沫双面胶/纳米胶破框叠贴于主板右侧中段（蕾丝镂空不掏空）",
        ),
    ]

    for key, label, short_label, src_p, tw_mm, th_mm, stand_note in heart_jobs:
        up_im = upscale_realesrgan(src_p, project_root, model="realesrgan-x4plus")
        arr = pad_white(np.array(up_im), pad=32)
        fg = extract_border_flood_mask(arr, white_min=242, sat_max=12)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        solid = np.zeros_like(fg)
        cv2.drawContours(solid, [max(cnts, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)

        arr, clean_mask = strip_simulated_outer_hairline_lace(arr, solid, strip_px=20, max_chroma=28)

        ys, xs = np.where(clean_mask > 0)
        x0, x1 = max(0, int(xs.min()) - 4), min(arr.shape[1], int(xs.max()) + 4)
        y0, y1 = max(0, int(ys.min()) - 4), min(arr.shape[0], int(ys.max()) + 4)
        sub_rgb = arr[y0:y1, x0:x1]
        sub_a = cv2.GaussianBlur(clean_mask[y0:y1, x0:x1], (3, 3), 0)
        piece_rgba = Image.fromarray(np.dstack([sub_rgb, sub_a]), mode="RGBA")
        ratio = piece_rgba.size[0] / piece_rgba.size[1]

        cw_mm = tw_mm + 2.0 * BLEED_MM
        ch_mm = th_mm + 2.0 * BLEED_MM
        offset_mm = 7.0
        safe_pad = offset_mm + 8.0
        avail_w = tw_mm - 2.0 * safe_pad
        avail_h = th_mm - 2.0 * safe_pad
        if avail_w / avail_h >= ratio:
            art_h_mm = avail_h
            art_w_mm = art_h_mm * ratio
        else:
            art_w_mm = avail_w
            art_h_mm = art_w_mm / ratio

        cw_px_h, ch_px_h = mm_to_px(cw_mm, DPI), mm_to_px(ch_mm, DPI)
        aw_px_h, ah_px_h = mm_to_px(art_w_mm, DPI), mm_to_px(art_h_mm, DPI)
        canvas_rgba = Image.new("RGBA", (cw_px_h, ch_px_h), (255, 255, 255, 0))
        canvas_rgba.alpha_composite(
            piece_rgba.resize((aw_px_h, ah_px_h), Image.Resampling.LANCZOS),
            ((cw_px_h - aw_px_h) // 2, (ch_px_h - ah_px_h) // 2),
        )

        cut_d, (cut_bw, cut_bh) = extract_smooth_closed_cutline_path(
            canvas_rgba, cw_mm, ch_mm, offset_mm=offset_mm, close_gap_mm=12.0
        )
        flat_rgb = Image.new("RGB", (cw_px_h, ch_px_h), (255, 255, 255))
        flat_rgb.paste(canvas_rgba, (0, 0), canvas_rgba)

        art_name = f"ys11_{key}_artwork.png"
        tpl_name = f"ys11_{key}_template.svg"
        flat_rgb.save(master_dir / art_name, format="PNG", dpi=(DPI, DPI), optimize=True)
        (master_dir / tpl_name).write_text(
            build_master_template_svg(key, art_name, cw_mm, ch_mm, cut_d), encoding="utf-8"
        )
        pieces_cfg[key] = {
            "label": label,
            "short_label": short_label,
            "display_dim": f"{int(tw_mm//10)}×{int(th_mm//10)}cm",
            "install_mode": "泡沫双面胶",
            "template_file": tpl_name,
            "trim_width_mm": tw_mm,
            "trim_height_mm": th_mm,
            "bleed_mm": BLEED_MM,
            "canvas_width_mm": cw_mm,
            "canvas_height_mm": ch_mm,
            "cutline_layer_id": "cutline_contour",
            "cutline_type": "die_cut",
            "cut_offset_mm": offset_mm,
            "artwork_placed_mm": [round(art_w_mm, 2), round(art_h_mm, 2)],
            "cutline_outer_bbox_mm": [cut_bw, cut_bh],
            "stand_note": stand_note,
            "photo_slots": [],
        }
        print(f"[MASTER] {key:22s} -> {cw_px_h}x{ch_px_h}px | trim={tw_mm:g}x{th_mm:g}mm | diecut={cut_bw}x{cut_bh}mm")

    cfg_path = project_root / "config" / "ys11_defaults.json"
    cfg = {
        "set_id": "YS-11",
        "set_name": "红丝绒奶油婚礼迎宾",
        "delivery_mode": "A_CUSTOM_PRINT_PACK_ONLY",
        "sku_mode": "text_custom",
        "has_photo_slots": False,
        "has_dynamic_text": True,
        "dpi": DPI,
        "bleed_mm": BLEED_MM,
        "color_mode": "RGB",
        "alpha_policy": "opaque_rgb",
        "typography": {
            "nickname_font_file": "PlayfairDisplay-Bold.ttf",
            "nickname_font_family": "YS11SerifFont",
            "fallback_font_stack": "'NotoSerifSC-Bold', 'Microsoft YaHei', serif",
            "default_nickname": "",
            "default_subtitle": "",
            "base_font_size_mm": 120.0,
            "max_chars_before_shrink": 12,
        },
        "pieces": pieces_cfg,
        "extra_guide_sections": [
            {
                "title": "三、交付内容边界与立体叠贴指引",
                "bullets": [
                    "交付内容边界：本套电子设计稿交付【仅含 3 块 KT 板高清印刷稿 + 1:1 矢量刀线】（暖米白文字主板 1 块 + 左上大号/右中号红丝绒白蕾丝爱心破框牌 2 块）。实景效果图中的酒红/米白绒布幔、巨型布艺蝴蝶结、鲜花花艺、香槟塔与蜡烛花瓣均为现场氛围搭配参考，不含于本电子设计稿交付范围内。",
                    "蕾丝外轮廓工艺说明：两块红丝绒爱心牌均按外轮廓约 7mm 平滑闭合白边裁切，白蕾丝内部花纹孔洞直接高精度印刷呈现、绝不掏空，保证板件挺括不翘边、不易折断。",
                    "立体破框叠贴建议：主背景板使用落地支架立稳后，用 3–5mm 加厚泡沫双面胶或纳米无痕胶将大号爱心破框叠贴于主板左上角、中号爱心破框叠贴于主板右侧中段，即可呈现丰富层次立体感。",
                ],
            }
        ],
        "showcase": {
            "width_px": 1080,
            "height_px": 1440,
            "aspect_ratio": "3:4",
            "background_hex": "#F8F2EC",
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
    print(f"[DONE] YS-11 3-piece masters & config written -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
