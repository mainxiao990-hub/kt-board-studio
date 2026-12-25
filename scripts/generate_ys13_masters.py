#!/usr/bin/env python3
"""
generate_ys13_masters.py - Zero-AI-Quota 5-Piece 100 DPI Print Master & Cutline Builder
for YS-13 (波浪门头红白格苹果 · Scalloped Arch & Gingham Apple Birthday 5-Piece Fixed Set, ¥39).

Reads the 5 individual part images archived in sets/YS-13/00_raw_ingest/:
  1. YS13_02_part_top_banner.jpg          -> main_top_banner (2100x700mm red scalloped 'HAPPY BIRTHDAY' 4-bow arch)
  2. YS13_04_part_front_red_apple.jpg     -> main_board (1300x1300mm front tilted red 'HAPPY BIRTHDAY' apple backdrop)
  3. YS13_03_part_back_gingham_apple.jpg  -> standee_back_gingham_apple (1120x1200mm back diagonal red-white gingham apple)
  4. YS13_05_part_bottom_red_arch.jpg     -> standee_bottom_red_arch (1200x720mm lower-right deep-red connecting arch)
  5. YS13_06_part_stars_pack.jpg          -> standee_stars_pack (660x640mm 2x2 sheet of 4 cream-yellow 4-point stars,
     automatically extracted into 4 independent closed vector cutline paths, expected_cutline_paths=4)

Uses local Real-ESRGAN-ncnn-vulkan (realesrgan-x4plus-anime, 4x GPU super-resolution) with
zero external AI image-generation quota consumption. All interior regions remain 100% solid.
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
        with tempfile.TemporaryDirectory(prefix="ys13_esr_") as td:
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


def pad_white(rgb_arr: np.ndarray, pad: int = 36) -> np.ndarray:
    return cv2.copyMakeBorder(rgb_arr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def extract_border_flood_mask(rgb_arr: np.ndarray, white_min: int = 240, sat_max: int = 14) -> np.ndarray:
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


def strip_outer_grey_rim(
    rgb_arr: np.ndarray,
    solid_mask: np.ndarray,
    strip_px: int = 20,
    max_chroma: int = 36,
    erode_moat_px: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Erase outer thin grey/white 3D thickness hairline without touching saturated red/brown artwork."""
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner = cv2.erode(solid_mask, k_erode, iterations=1)
    rim = cv2.subtract(solid_mask, inner) > 0

    r, g, b = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = rgb_arr.max(axis=2).astype(np.int16) - rgb_arr.min(axis=2).astype(np.int16)
    is_grey_rim = rim & (luma < 245) & (chroma <= max_chroma)
    grey_u8 = cv2.dilate(is_grey_rim.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)

    cleaned_rgb = rgb_arr.copy()
    cleaned_rgb[(grey_u8 > 0) & rim] = [255, 255, 255]

    if erode_moat_px > 0:
        # For checkerboard gingham edges: keep smooth silhouette shrunk just past the grey rim
        k_moat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_moat_px * 2 + 1, erode_moat_px * 2 + 1))
        shrunk = cv2.erode(solid_mask, k_moat, iterations=1)
        cnts, _ = cv2.findContours(shrunk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        largest = max(cnts, key=cv2.contourArea)
        final_mask = np.zeros_like(shrunk)
        cv2.drawContours(final_mask, [largest], -1, 255, thickness=cv2.FILLED)
        return cleaned_rgb, final_mask

    fg2 = extract_border_flood_mask(cleaned_rgb, white_min=238, sat_max=16)
    cnts, _ = cv2.findContours(fg2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    largest = max(cnts, key=cv2.contourArea)
    final_mask = np.zeros_like(fg2)
    cv2.drawContours(final_mask, [largest], -1, 255, thickness=cv2.FILLED)
    return cleaned_rgb, final_mask


def contour_to_smooth_svg_d(
    contour: np.ndarray,
    px_per_mm: float,
    canvas_w_mm: float,
    canvas_h_mm: float,
    eps_ratio: float = 0.0010,
    straight_edge_mm: float = 55.0,
) -> tuple[str, tuple[float, float]]:
    peri = cv2.arcLength(contour, True)
    eps = max(1.3, peri * eps_ratio)
    approx = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2).astype(np.float64)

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


def extract_smooth_closed_cutline_path(
    rgba_img: Image.Image,
    canvas_w_mm: float,
    canvas_h_mm: float,
    offset_mm: float = 7.0,
    close_gap_mm: float = 16.0,
    straight_edge_mm: float = 55.0,
) -> tuple[str, tuple[float, float]]:
    arr = np.array(rgba_img)
    w_px = arr.shape[1]
    mask = (arr[:, :, 3] > 28).astype(np.uint8) * 255
    cnts_init, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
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
    return contour_to_smooth_svg_d(outer, px_per_mm, canvas_w_mm, canvas_h_mm, straight_edge_mm=straight_edge_mm)


def build_master_template_svg(piece_key: str, art_filename: str, w_mm: float, h_mm: float, cutline_paths: list[str]) -> str:
    paths_xml = "\n".join(
        f'    <path id="cutline_path_{i:02d}" d="{d}"/>' if len(cutline_paths) > 1 else f'    <path id="cutline_path" d="{d}"/>'
        for i, d in enumerate(cutline_paths, start=1)
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{w_mm:g}mm" height="{h_mm:g}mm"
     viewBox="0 0 {w_mm:g} {h_mm:g}">
  <title>YS-13 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
  <g id="artwork_layer">
    <image id="master_artwork_image"
           href="{art_filename}"
           xlink:href="{art_filename}"
           x="0" y="0"
           width="{w_mm:g}" height="{h_mm:g}"
           preserveAspectRatio="none"/>
  </g>
  <g id="cutline_contour" fill="none" stroke="#FF00FF" stroke-width="0.25pt">
{paths_xml}
  </g>
</svg>
"""


def main() -> int:
    project_root = get_project_root()
    set_paths = get_set_paths(project_root, "YS-13")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    for stale in ("ys13_main_template.svg", "ys13_spoon_template.svg", "ys13_fork_template.svg"):
        sp = master_dir / stale
        if sp.exists():
            sp.unlink()

    single_jobs = [
        {
            "key": "main_top_banner",
            "label": "顶部波浪弧形 HAPPY BIRTHDAY 四蝴蝶结门头牌",
            "short_label": "波浪蝴蝶结门头牌",
            "install_mode": "挂装/泡沫胶",
            "src": raw_dir / "YS13_02_part_top_banner.jpg",
            "trim_w_mm": 2100.0,
            "trim_h_mm": 720.0,
            "offset_mm": 7.0,
            "strip_px": 22,
            "erode_moat_px": 0,
            "close_gap_mm": 14.0,
            "straight_edge_mm": 0.0,
            "stand_note": "顶部悬吊挂装或高强度泡沫双面胶固定于背景架顶部",
        },
        {
            "key": "main_board",
            "label": "前层左倾大红苹果 HAPPY BIRTHDAY 主板",
            "short_label": "大红苹果生日主板",
            "install_mode": "落地支架",
            "src": raw_dir / "YS13_04_part_front_red_apple.jpg",
            "trim_w_mm": 1300.0,
            "trim_h_mm": 1300.0,
            "offset_mm": 8.0,
            "strip_px": 24,
            "erode_moat_px": 0,
            "close_gap_mm": 18.0,
            "straight_edge_mm": 0.0,
            "stand_note": "背面配落地加重支架/T型底座，置前层左倾主视觉位",
        },
        {
            "key": "standee_back_gingham_apple",
            "label": "后层斜向红白格苹果背景板",
            "short_label": "斜向红白格苹果板",
            "install_mode": "落地支架",
            "src": raw_dir / "YS13_03_part_back_gingham_apple.jpg",
            "trim_w_mm": 1120.0,
            "trim_h_mm": 1200.0,
            "offset_mm": 8.0,
            "strip_px": 22,
            "erode_moat_px": 18,  # Keep buttery smooth gingham apple edge without flood-fill biting white squares!
            "close_gap_mm": 64.0,  # Smoothly bridge across any single white gingham tile sitting on the outer rim!
            "straight_edge_mm": 0.0,
            "stand_note": "背面配落地支架，置红苹果后层右上方错落叠放",
        },
        {
            "key": "standee_bottom_red_arch",
            "label": "右下深红弧形衔接底板",
            "short_label": "右下深红弧形底板",
            "install_mode": "三角支架",
            "src": raw_dir / "YS13_05_part_bottom_red_arch.jpg",
            "trim_w_mm": 1200.0,
            "trim_h_mm": 720.0,
            "offset_mm": 7.0,
            "strip_px": 22,
            "erode_moat_px": 0,
            "close_gap_mm": 12.0,
            "straight_edge_mm": 75.0,  # Keep flat bottom edge razor-straight!
            "stand_note": "背面配双槽落地 KT 板三角支架，置右下方衔接整体构图",
        },
    ]

    p_stars = raw_dir / "YS13_06_part_stars_pack.jpg"
    for job in single_jobs:
        if not job["src"].exists():
            raise FileNotFoundError(f"Missing required YS-13 source: {job['src']}")
    if not p_stars.exists():
        raise FileNotFoundError(f"Missing required YS-13 stars pack: {p_stars}")

    pieces_cfg: dict[str, dict] = {}

    # 1~4: Single-contour die-cut pieces
    for job in single_jobs:
        key = job["key"]
        up_im = upscale_realesrgan(job["src"], project_root, model="realesrgan-x4plus-anime")
        arr = pad_white(np.array(up_im), pad=36)
        fg = extract_border_flood_mask(arr, white_min=242, sat_max=12)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        solid = np.zeros_like(fg)
        cv2.drawContours(solid, [max(cnts, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)

        arr, clean_mask = strip_outer_grey_rim(
            arr, solid, strip_px=job["strip_px"], max_chroma=38, erode_moat_px=job["erode_moat_px"]
        )

        ys, xs = np.where(clean_mask > 0)
        x0, x1 = max(0, int(xs.min()) - 4), min(arr.shape[1], int(xs.max()) + 4)
        y0, y1 = max(0, int(ys.min()) - 4), min(arr.shape[0], int(ys.max()) + 4)
        sub_rgb = arr[y0:y1, x0:x1]
        sub_a = cv2.GaussianBlur(clean_mask[y0:y1, x0:x1], (3, 3), 0)
        piece_rgba = Image.fromarray(np.dstack([sub_rgb, sub_a]), mode="RGBA")
        ratio = piece_rgba.size[0] / piece_rgba.size[1]

        tw_mm, th_mm = float(job["trim_w_mm"]), float(job["trim_h_mm"])
        cw_mm, ch_mm = tw_mm + 2.0 * BLEED_MM, th_mm + 2.0 * BLEED_MM
        offset_mm = float(job["offset_mm"])
        safe_pad = offset_mm + 8.0
        avail_w, avail_h = tw_mm - 2.0 * safe_pad, th_mm - 2.0 * safe_pad
        if avail_w / avail_h >= ratio:
            art_h_mm = avail_h
            art_w_mm = art_h_mm * ratio
        else:
            art_w_mm = avail_w
            art_h_mm = art_w_mm / ratio

        cw_px, ch_px = mm_to_px(cw_mm, DPI), mm_to_px(ch_mm, DPI)
        aw_px, ah_px = mm_to_px(art_w_mm, DPI), mm_to_px(art_h_mm, DPI)
        canvas_rgba = Image.new("RGBA", (cw_px, ch_px), (255, 255, 255, 0))
        canvas_rgba.alpha_composite(
            piece_rgba.resize((aw_px, ah_px), Image.Resampling.LANCZOS),
            ((cw_px - aw_px) // 2, (ch_px - ah_px) // 2),
        )

        cut_d, (cut_bw, cut_bh) = extract_smooth_closed_cutline_path(
            canvas_rgba, cw_mm, ch_mm, offset_mm=offset_mm, close_gap_mm=job["close_gap_mm"], straight_edge_mm=job["straight_edge_mm"]
        )
        flat_rgb = Image.new("RGB", (cw_px, ch_px), (255, 255, 255))
        flat_rgb.paste(canvas_rgba, (0, 0), canvas_rgba)

        art_name = f"ys13_{key}_artwork.png"
        tpl_name = f"ys13_{key}_template.svg"
        flat_rgb.save(master_dir / art_name, format="PNG", dpi=(DPI, DPI), optimize=True)
        (master_dir / tpl_name).write_text(
            build_master_template_svg(key, art_name, cw_mm, ch_mm, [cut_d]), encoding="utf-8"
        )
        pieces_cfg[key] = {
            "label": job["label"],
            "short_label": job["short_label"],
            "display_dim": f"{int(tw_mm//10)}×{int(th_mm//10)}cm",
            "install_mode": job["install_mode"],
            "template_file": tpl_name,
            "trim_width_mm": tw_mm,
            "trim_height_mm": th_mm,
            "bleed_mm": BLEED_MM,
            "canvas_width_mm": cw_mm,
            "canvas_height_mm": ch_mm,
            "cutline_layer_id": "cutline_contour",
            "cutline_type": "die_cut",
            "cut_offset_mm": offset_mm,
            "expected_cutline_paths": 1,
            "artwork_placed_mm": [round(art_w_mm, 2), round(art_h_mm, 2)],
            "cutline_outer_bbox_mm": [cut_bw, cut_bh],
            "stand_note": job["stand_note"],
            "photo_slots": [],
        }
        print(f"[MASTER] {key:28s} -> {cw_px}x{ch_px}px | trim={tw_mm:g}x{th_mm:g}mm | diecut={cut_bw}x{cut_bh}mm")

    # 5: 2x2 Stars Pack (4 independent closed star die-cut paths on 1 sheet, expected_cutline_paths=4)
    stars_up = upscale_realesrgan(p_stars, project_root, model="realesrgan-x4plus-anime")
    s_arr = pad_white(np.array(stars_up), pad=36)
    s_fg = extract_border_flood_mask(s_arr, white_min=244, sat_max=12)
    s_cnts, _ = cv2.findContours(s_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    major_stars = [c for c in s_cnts if cv2.contourArea(c) > 40000]
    if len(major_stars) != 4:
        raise RuntimeError(f"Expected 4 star components in YS13_06_part_stars_pack.jpg, found {len(major_stars)}")

    # Crop tight bounding box across all 4 stars and place onto 660x640mm trim sheet
    all_mask = np.zeros_like(s_fg)
    cv2.drawContours(all_mask, major_stars, -1, 255, thickness=cv2.FILLED)
    ys_s, xs_s = np.where(all_mask > 0)
    x0, x1 = max(0, int(xs_s.min()) - 8), min(s_arr.shape[1], int(xs_s.max()) + 8)
    y0, y1 = max(0, int(ys_s.min()) - 8), min(s_arr.shape[0], int(ys_s.max()) + 8)
    sub_rgb_s = s_arr[y0:y1, x0:x1].copy()
    sub_m_s = all_mask[y0:y1, x0:x1]
    sub_rgb_s[sub_m_s == 0] = [255, 255, 255]
    stars_rgba = Image.fromarray(np.dstack([sub_rgb_s, cv2.GaussianBlur(sub_m_s, (3, 3), 0)]), mode="RGBA")

    tw_s, th_s = 660.0, 640.0
    cw_s, ch_s = tw_s + 2.0 * BLEED_MM, th_s + 2.0 * BLEED_MM
    star_offset_mm = 7.0
    safe_pad_s = star_offset_mm + 10.0
    ratio_s = stars_rgba.size[0] / stars_rgba.size[1]
    avail_ws, avail_hs = tw_s - 2.0 * safe_pad_s, th_s - 2.0 * safe_pad_s
    if avail_ws / avail_hs >= ratio_s:
        ah_s = avail_hs
        aw_s = ah_s * ratio_s
    else:
        aw_s = avail_ws
        ah_s = aw_s / ratio_s

    cw_px_s, ch_px_s = mm_to_px(cw_s, DPI), mm_to_px(ch_s, DPI)
    aw_px_s, ah_px_s = mm_to_px(aw_s, DPI), mm_to_px(ah_s, DPI)
    canvas_s = Image.new("RGBA", (cw_px_s, ch_px_s), (255, 255, 255, 0))
    canvas_s.alpha_composite(
        stars_rgba.resize((aw_px_s, ah_px_s), Image.Resampling.LANCZOS),
        ((cw_px_s - aw_px_s) // 2, (ch_px_s - ah_px_s) // 2),
    )

    # Extract 4 independent smooth closed outer paths (one per star!)
    s_alpha = (np.array(canvas_s)[:, :, 3] > 28).astype(np.uint8) * 255
    px_per_mm_s = cw_px_s / cw_s
    k_dil_s = max(3, int(round(star_offset_mm * 2.0 * px_per_mm_s)) | 1)
    k_blur_s = max(5, int(round(3.2 * px_per_mm_s)) | 1)
    comp_cnts, _ = cv2.findContours(s_alpha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    comp_cnts = [c for c in comp_cnts if cv2.contourArea(c) > 2000]
    comp_cnts.sort(key=lambda c: (0 if cv2.boundingRect(c)[1] < ch_px_s // 2 else 1, cv2.boundingRect(c)[0]))
    if len(comp_cnts) != 4:
        raise RuntimeError(f"Expected 4 star cutline components on canvas, got {len(comp_cnts)}")

    star_paths: list[str] = []
    for c in comp_cnts:
        single_m = np.zeros_like(s_alpha)
        cv2.drawContours(single_m, [c], -1, 255, thickness=cv2.FILLED)
        dil = cv2.dilate(single_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil_s, k_dil_s)), iterations=1)
        blur = cv2.GaussianBlur(dil, (k_blur_s, k_blur_s), 0)
        _, sm = cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY)
        oc, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        d_str, _ = contour_to_smooth_svg_d(
            max(oc, key=cv2.contourArea), px_per_mm_s, cw_s, ch_s, eps_ratio=0.0022, straight_edge_mm=0.0
        )
        star_paths.append(d_str)

    flat_s = Image.new("RGB", (cw_px_s, ch_px_s), (255, 255, 255))
    flat_s.paste(canvas_s, (0, 0), canvas_s)
    art_name_s = "ys13_standee_stars_pack_artwork.png"
    tpl_name_s = "ys13_standee_stars_pack_template.svg"
    flat_s.save(master_dir / art_name_s, format="PNG", dpi=(DPI, DPI), optimize=True)
    (master_dir / tpl_name_s).write_text(
        build_master_template_svg("standee_stars_pack", art_name_s, cw_s, ch_s, star_paths), encoding="utf-8"
    )
    pieces_cfg["standee_stars_pack"] = {
        "label": "奶黄色四角星异形配件板（4 枚独立刀线）",
        "short_label": "奶黄四角星 4 枚装",
        "display_dim": f"{int(tw_s//10)}×{int(th_s//10)}cm",
        "install_mode": "泡沫双面胶",
        "template_file": tpl_name_s,
        "trim_width_mm": tw_s,
        "trim_height_mm": th_s,
        "bleed_mm": BLEED_MM,
        "canvas_width_mm": cw_s,
        "canvas_height_mm": ch_s,
        "cutline_layer_id": "cutline_contour",
        "cutline_type": "die_cut",
        "cut_offset_mm": star_offset_mm,
        "expected_cutline_paths": 4,
        "stand_note": "单板排 4 枚独立闭合外轮廓星星刀线，切出后用泡沫双面胶点缀于苹果左缘与雨丝帘两侧",
        "photo_slots": [],
    }
    print(f"[MASTER] {'standee_stars_pack':28s} -> {cw_px_s}x{ch_px_s}px | 4 independent closed star paths")

    cfg_path = project_root / "config" / "ys13_defaults.json"
    cfg = {
        "set_id": "YS-13",
        "set_name": "波浪门头红白格苹果",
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
        "extra_guide_sections": [
            {
                "title": "三、交付内容边界与 5 组立体安装指引",
                "bullets": [
                    "交付内容边界：本套电子设计稿交付【仅含 5 组 KT 板高清印刷稿 + 1:1 闭合矢量刀线】（顶部波浪四蝴蝶结门头牌、前层左倾大红苹果主板、后层斜向红白格苹果背景板、右下深红弧形衔接底板、以及 2×2 共 4 枚独立奶黄四角星配件板）。实景效果图中的金色雨丝帘、香槟塔、气球、鲜花、红白格心形抱枕、红色小推车及圆形地垫均为现场氛围搭配参考，不含于本电子设计稿交付范围内。",
                    "四角星配件板刀线说明：standee_stars_pack 单板内置 4 条独立平滑闭合外轮廓星星刀线（2 大 2 小），巡边切出后直接用泡沫双面胶点缀于大红苹果左缘及背景雨丝帘两侧即可。",
                    "立体叠放层次建议：后排立放斜向红白格苹果，前排左倾叠放大红苹果主板与右下深红弧形底板，顶部挂装或架装波浪门头牌，即可轻松还原高级复古红金派对层次。",
                ],
            }
        ],
        "showcase": {
            "width_px": 1080,
            "height_px": 1440,
            "aspect_ratio": "3:4",
            "background_hex": "#FBF3ED",
            "hide_fixed_dimensions": True,
            "dual_main_keys": ["main_top_banner", "main_board"],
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
    print(f"[DONE] YS-13 5-piece masters & config written -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
