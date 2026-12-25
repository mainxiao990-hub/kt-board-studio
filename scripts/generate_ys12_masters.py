#!/usr/bin/env python3
"""
generate_ys12_masters.py - Zero-AI-Quota 6-Piece 100 DPI Print Master & Cutline Builder
for YS-12 (红白格苹果小马派对 · Red/White Gingham Apple & Pony 100-Day/1st-Birthday 6-Piece Text-Custom Set, ¥49).

Reads the 6 individual part images archived in sets/YS-12/00_raw_ingest/:
  1. YS12_02_part_left_apple_house.jpg    -> main_board (1700x1140mm blue-gingham house + tilted big red apple,
     outer thin grey hairline stripped; tilted white 3D dynamic text 'HAPPY / 100 DAYS')
  2. YS12_03_part_right_main_board.jpg    -> main_right_board (1360x1700mm crimson board with star & daisy breakout,
     straight-edge-safe cutline, 2 cream-yellow 4-point sparkles + playful cream-yellow dynamic text 'Welcome / to / my / party')
  3. YS12_04_part_back_gingham_apple.jpg  -> standee_back_gingham_apple (1100x1400mm fine red-white gingham apple backdrop)
  4. YS12_05_part_front_gingham_apple.jpg -> standee_front_gingham_apple (940x1000mm bold red-white gingham front apple standee)
  5. YS12_06_part_left_pony_cloud.jpg     -> standee_left_pony_cloud (750x1100mm yellow cloud + green-cape white pony standee)
  6. YS12_07_part_right_pony.jpg          -> standee_right_pony (920x800mm yellow-mane teal-tail cartoon pony standee,
     leg gaps smoothly bridged so 0 interior holes and sturdy base!)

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
from PIL import Image, ImageDraw, ImageFilter

from common import get_project_root, get_set_paths, mm_to_px

DPI = 100
BLEED_MM = 10.0


def upscale_realesrgan(src_img: Path, project_root: Path, model: str = "realesrgan-x4plus-anime") -> Image.Image:
    """Upscale an input image 4x with local Real-ESRGAN-ncnn-vulkan (0 API cost)."""
    esr_exe = project_root / "tools" / "realesrgan" / "realesrgan-ncnn-vulkan.exe"
    if esr_exe.exists():
        with tempfile.TemporaryDirectory(prefix="ys12_esr_") as td:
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


def strip_simulated_outer_hairline(
    rgb_arr: np.ndarray,
    solid_mask: np.ndarray,
    strip_px: int = 18,
    max_chroma: int = 30,
    refill_white_min: int = 242,
    refill_sat_max: int = 12,
    erode_moat_px: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Erase outermost thin grey/black simulated die-cut hairline without touching colored or warm-cream artwork.
    When `erode_moat_px > 0` (for checkerboard gingham edges where edge tiles are pure white), shrinks
    `solid_mask` cleanly inward past the hairline+moat instead of re-flood-filling into white gingham squares!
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

    if erode_moat_px > 0:
        k_moat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_moat_px * 2 + 1, erode_moat_px * 2 + 1))
        shrunk = cv2.erode(solid_mask, k_moat, iterations=1)
        cnts, _ = cv2.findContours(shrunk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        largest = max(cnts, key=cv2.contourArea)
        final_mask = np.zeros_like(shrunk)
        cv2.drawContours(final_mask, [largest], -1, 255, thickness=cv2.FILLED)
        return cleaned_rgb, final_mask

    fg2 = extract_border_flood_mask(cleaned_rgb, white_min=refill_white_min, sat_max=refill_sat_max)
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
    bridge_bottom_mm: float = 0.0,
) -> tuple[str, tuple[float, float]]:
    """Extract a single smooth closed outer die-cut SVG <path> (0 interior holes, razor-straight long edges)."""
    arr = np.array(rgba_img)
    h_px, w_px = arr.shape[:2]
    mask = (arr[:, :, 3] > 28).astype(np.uint8) * 255

    cnts_init, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts_init:
        raise ValueError("Empty alpha mask when extracting cutline.")
    solid = np.zeros_like(mask)
    cv2.drawContours(solid, cnts_init, -1, 255, thickness=cv2.FILLED)

    px_per_mm = w_px / canvas_w_mm

    # Optional bottom-base bridge (bridges inner pony leg gaps while keeping outer hooves rounded!)
    if bridge_bottom_mm > 0:
        ys, xs = np.where(solid > 0)
        y_base = int(np.percentile(ys, 99.0))
        y_band_top = max(0, y_base - int(round(bridge_bottom_mm * px_per_mm)))
        ys_b, xs_b = np.where(solid[y_band_top : y_base + 1, :] > 0)
        if len(xs_b) > 0:
            inset = int(round(48.0 * px_per_mm))
            bx0 = int(xs_b.min()) + inset
            bx1 = int(xs_b.max()) - inset
            if bx1 > bx0:
                cv2.rectangle(solid, (bx0, y_band_top), (bx1, y_base), 255, thickness=-1)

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


def draw_four_point_sparkle(img_rgb: Image.Image, cx: int, cy: int, rx: int, ry: int, fill: tuple[int, int, int]) -> None:
    """Draw a crisp anti-aliased 4-point star sparkle onto an RGB PIL image (4x supersampled)."""
    s = 4
    w, h = rx * 2 + 12, ry * 2 + 12
    patch = Image.new("RGBA", (w * s, h * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    ox, oy = (w * s) // 2, (h * s) // 2
    # Concave 4-point sparkle polygon with slender graceful points (matching YS12_01_scene_cover)
    pts = []
    for k in range(48):
        ang = 2.0 * math.pi * k / 48.0
        ca, sa = math.cos(ang), math.sin(ang)
        px = ox + math.copysign(abs(ca) ** 2.75, ca) * (rx * s)
        py = oy + math.copysign(abs(sa) ** 2.75, sa) * (ry * s)
        pts.append((px, py))
    d.polygon(pts, fill=(fill[0], fill[1], fill[2], 255))
    small = patch.resize((w, h), Image.Resampling.LANCZOS)
    img_rgb.paste(small, (cx - w // 2, cy - h // 2), small)


def build_master_template_svg(piece_key: str, art_filename: str, w_mm: float, h_mm: float, cutline_d: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{w_mm:g}mm" height="{h_mm:g}mm"
     viewBox="0 0 {w_mm:g} {h_mm:g}">
  <title>YS-12 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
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
    set_paths = get_set_paths(project_root, "YS-12")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    for stale in ("ys12_main_template.svg", "ys12_spoon_template.svg", "ys12_fork_template.svg"):
        sp = master_dir / stale
        if sp.exists():
            sp.unlink()

    jobs = [
        {
            "key": "main_board",
            "label": "左·蓝白格小屋与倾斜大红苹果连体主板（支持改字）",
            "short_label": "蓝白格小屋大苹果主板",
            "install_mode": "落地支架",
            "src": raw_dir / "YS12_02_part_left_apple_house.jpg",
            "trim_w_mm": 1700.0,
            "trim_h_mm": 1140.0,
            "offset_mm": 8.0,
            "strip_px": 18,
            "erode_moat_px": 24,  # Preserve laser-straight blue-white gingham cottage left & bottom edges!
            "max_chroma": 30,
            "refill_w": 242,
            "refill_s": 12,
            "close_gap_mm": 18.0,
            "straight_edge_mm": 65.0,
            "bridge_bottom_mm": 0.0,
            "stand_note": "背面配 2 组落地加重支架/T型底座（左侧蓝白格小屋+倾斜大红苹果连体，支持一键定制字样）",
        },
        {
            "key": "main_right_board",
            "label": "右·星星雏菊破框红底主板（支持改字）",
            "short_label": "星星雏菊红底主板",
            "install_mode": "落地支架",
            "src": raw_dir / "YS12_03_part_right_main_board.jpg",
            "trim_w_mm": 1360.0,
            "trim_h_mm": 1700.0,
            "offset_mm": 7.0,
            "strip_px": 0,  # Cream border & white daisy touch crisp contour line directly; preserve 100% intact
            "max_chroma": 25,
            "refill_w": 244,
            "refill_s": 10,
            "close_gap_mm": 16.0,
            "straight_edge_mm": 55.0,
            "bridge_bottom_mm": 0.0,
            "stand_note": "背面配落地加重支架/T型底座（顶部星星与雏菊绿叶破框，支持一键定制中英文欢迎语）",
        },
        {
            "key": "standee_back_gingham_apple",
            "label": "中后·细红白格弯蒂大苹果背景板",
            "short_label": "细红白格大苹果板",
            "install_mode": "落地支架",
            "src": raw_dir / "YS12_04_part_back_gingham_apple.jpg",
            "trim_w_mm": 1100.0,
            "trim_h_mm": 1400.0,
            "offset_mm": 8.0,
            "strip_px": 16,
            "erode_moat_px": 20,  # Preserve buttery smooth outer contour on fine red-white gingham apple!
            "max_chroma": 30,
            "refill_w": 240,
            "refill_s": 14,
            "close_gap_mm": 22.0,
            "straight_edge_mm": 0.0,
            "bridge_bottom_mm": 0.0,
            "stand_note": "背面配落地支架，置中后方错落衬底",
        },
        {
            "key": "standee_front_gingham_apple",
            "label": "左下·粗红白格红边苹果前景立牌",
            "short_label": "粗红白格前景苹果",
            "install_mode": "三角支架",
            "src": raw_dir / "YS12_05_part_front_gingham_apple.jpg",
            "trim_w_mm": 940.0,
            "trim_h_mm": 1000.0,
            "offset_mm": 7.0,
            "strip_px": 20,
            "max_chroma": 30,
            "refill_w": 242,
            "refill_s": 12,
            "close_gap_mm": 18.0,
            "straight_edge_mm": 0.0,
            "bridge_bottom_mm": 0.0,
            "stand_note": "背面配双槽落地 KT 板三角支架，置左下前景错层",
        },
        {
            "key": "standee_left_pony_cloud",
            "label": "左前·黄云朵与绿斗篷小白马落地立牌",
            "short_label": "黄云朵小白马立牌",
            "install_mode": "三角支架",
            "src": raw_dir / "YS12_06_part_left_pony_cloud.jpg",
            "trim_w_mm": 750.0,
            "trim_h_mm": 1100.0,
            "offset_mm": 7.0,
            "strip_px": 20,
            "max_chroma": 26,
            "refill_w": 247,  # Preserve warm-cream pony body & white rim 100% solid!
            "refill_s": 8,
            "close_gap_mm": 20.0,
            "straight_edge_mm": 75.0,
            "bridge_bottom_mm": 0.0,
            "stand_note": "背面配双槽落地 KT 板三角支架，置左前景",
        },
        {
            "key": "standee_right_pony",
            "label": "右前·黄鬃蓝绿尾卡通小马独立立牌",
            "short_label": "蓝绿尾卡通小马",
            "install_mode": "三角支架",
            "src": raw_dir / "YS12_07_part_right_pony.jpg",
            "trim_w_mm": 920.0,
            "trim_h_mm": 800.0,
            "offset_mm": 7.0,
            "strip_px": 20,
            "max_chroma": 26,
            "refill_w": 247,  # Preserve cream pony body 100% solid!
            "refill_s": 8,
            "close_gap_mm": 30.0,
            "straight_edge_mm": 75.0,
            "bridge_bottom_mm": 135.0,  # Bridge leg gaps solidly so legs never snap and 0 interior holes!
            "stand_note": "背面配落地 KT 板三角支架（小马腿间空隙保留连体白边不掏空，立板稳固不易断）",
        },
    ]

    for job in jobs:
        if not job["src"].exists():
            raise FileNotFoundError(f"Missing required YS-12 source: {job['src']}")

    pieces_cfg: dict[str, dict] = {}

    for job in jobs:
        key = job["key"]
        up_im = upscale_realesrgan(job["src"], project_root, model="realesrgan-x4plus-anime")
        arr = pad_white(np.array(up_im), pad=36)
        fg = extract_border_flood_mask(arr, white_min=242, sat_max=12)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        solid = np.zeros_like(fg)
        cv2.drawContours(solid, [max(cnts, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)

        if job["strip_px"] > 0:
            arr, clean_mask = strip_simulated_outer_hairline(
                arr,
                solid,
                strip_px=job["strip_px"],
                max_chroma=job["max_chroma"],
                refill_white_min=job["refill_w"],
                refill_sat_max=job["refill_s"],
                erode_moat_px=int(job.get("erode_moat_px", 0)),
            )
        else:
            clean_mask = solid

        ys, xs = np.where(clean_mask > 0)
        x0, x1 = max(0, int(xs.min()) - 4), min(arr.shape[1], int(xs.max()) + 4)
        y0, y1 = max(0, int(ys.min()) - 4), min(arr.shape[0], int(ys.max()) + 4)
        sub_rgb = arr[y0:y1, x0:x1]
        sub_a = cv2.GaussianBlur(clean_mask[y0:y1, x0:x1], (3, 3), 0)
        piece_rgba = Image.fromarray(np.dstack([sub_rgb, sub_a]), mode="RGBA")
        ratio = piece_rgba.size[0] / piece_rgba.size[1]

        tw_mm = float(job["trim_w_mm"])
        th_mm = float(job["trim_h_mm"])
        cw_mm = tw_mm + 2.0 * BLEED_MM
        ch_mm = th_mm + 2.0 * BLEED_MM
        offset_mm = float(job["offset_mm"])
        safe_pad = offset_mm + 8.0
        avail_w = tw_mm - 2.0 * safe_pad
        avail_h = th_mm - 2.0 * safe_pad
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
            canvas_rgba,
            cw_mm,
            ch_mm,
            offset_mm=offset_mm,
            close_gap_mm=job["close_gap_mm"],
            straight_edge_mm=job["straight_edge_mm"],
            bridge_bottom_mm=job["bridge_bottom_mm"],
        )
        flat_rgb = Image.new("RGB", (cw_px, ch_px), (255, 255, 255))
        flat_rgb.paste(canvas_rgba, (0, 0), canvas_rgba)

        # Add the two signature cream-yellow 4-point sparkle stars on main_right_board (matching YS12_01_scene_cover.jpg)
        if key == "main_right_board":
            spark_col = (247, 223, 126)
            # Top-right smaller sparkle & mid-left larger slender sparkle inside the crimson panel
            draw_four_point_sparkle(flat_rgb, mm_to_px(1035.0, DPI), mm_to_px(675.0, DPI), mm_to_px(36.0, DPI), mm_to_px(42.0, DPI), spark_col)
            draw_four_point_sparkle(flat_rgb, mm_to_px(370.0, DPI), mm_to_px(890.0, DPI), mm_to_px(68.0, DPI), mm_to_px(82.0, DPI), spark_col)

        art_name = f"ys12_{key}_artwork.png"
        tpl_name = f"ys12_{key}_template.svg"
        flat_rgb.save(master_dir / art_name, format="PNG", dpi=(DPI, DPI), optimize=True)
        (master_dir / tpl_name).write_text(
            build_master_template_svg(key, art_name, cw_mm, ch_mm, cut_d), encoding="utf-8"
        )

        entry: dict = {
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
            "artwork_placed_mm": [round(art_w_mm, 2), round(art_h_mm, 2)],
            "cutline_outer_bbox_mm": [cut_bw, cut_bh],
            "stand_note": job["stand_note"],
            "photo_slots": [],
        }

        # Dynamic editable typography on the 2 main boards (aligning 1:1 with YS12_01_scene_cover.jpg)
        if key == "main_board":
            entry["dynamic_texts"] = [
                {
                    "field": "left_line_1",
                    "element_id": "left_line_1_text",
                    "default_value": "HAPPY",
                    "color": "#FFFDFB",
                    "font_file": "DynaPuff-Bold.ttf",
                    "font_family": "YS12AppleBubbleFont",
                    "cjk_font_file": "ResourceHanRoundedCN-Bold.ttf",
                    "cjk_font_family": "YS12AppleCJKFont",
                    "base_font_size_mm": 122.0,
                    "letter_spacing_ratio": 0.06,
                    "style_preset": "white_3d",
                    "rotate_deg": -20.5,
                    "box_mm": {
                        "x": 625.0,
                        "y": 405.0,
                        "w": 740.0,
                        "h": 345.0,
                    },
                },
                {
                    "field": "left_line_2",
                    "element_id": "left_line_2_text",
                    "default_value": "100 DAYS",
                    "color": "#FFFDFB",
                    "font_file": "DynaPuff-Bold.ttf",
                    "font_family": "YS12AppleBubbleFont",
                    "cjk_font_file": "ResourceHanRoundedCN-Bold.ttf",
                    "cjk_font_family": "YS12AppleCJKFont",
                    "base_font_size_mm": 124.0,
                    "letter_spacing_ratio": 0.05,
                    "style_preset": "white_3d",
                    "rotate_deg": -20.5,
                    "box_mm": {
                        "x": 665.0,
                        "y": 545.0,
                        "w": 845.0,
                        "h": 415.0,
                    },
                },
            ]
        elif key == "main_right_board":
            cream_y = "#F8DF7E"
            entry["dynamic_texts"] = [
                {
                    "field": "right_line_1",
                    "element_id": "right_line_1_text",
                    "default_value": "Welcome",
                    "color": cream_y,
                    "font_file": "Pacifico-Regular.ttf",
                    "font_family": "YS12PartyScriptFont",
                    "cjk_font_file": "ZCOOLKuaiLe-Regular.ttf",
                    "cjk_font_family": "YS12PartyCJKFont",
                    "base_font_size_mm": 106.0,
                    "letter_spacing_ratio": 0.04,
                    "font_weight": 400,
                    "rotate_deg": -2.0,
                    "box_mm": {"x": 385.0, "y": 640.0, "w": 635.0, "h": 175.0},
                },
                {
                    "field": "right_line_2",
                    "element_id": "right_line_2_text",
                    "default_value": "to",
                    "color": cream_y,
                    "font_file": "Pacifico-Regular.ttf",
                    "font_family": "YS12PartyScriptFont",
                    "cjk_font_file": "ZCOOLKuaiLe-Regular.ttf",
                    "cjk_font_family": "YS12PartyCJKFont",
                    "base_font_size_mm": 94.0,
                    "letter_spacing_ratio": 0.04,
                    "font_weight": 400,
                    "rotate_deg": -1.5,
                    "box_mm": {"x": 465.0, "y": 780.0, "w": 475.0, "h": 145.0},
                },
                {
                    "field": "right_line_3",
                    "element_id": "right_line_3_text",
                    "default_value": "my",
                    "color": cream_y,
                    "font_file": "Pacifico-Regular.ttf",
                    "font_family": "YS12PartyScriptFont",
                    "cjk_font_file": "ZCOOLKuaiLe-Regular.ttf",
                    "cjk_font_family": "YS12PartyCJKFont",
                    "base_font_size_mm": 98.0,
                    "letter_spacing_ratio": 0.04,
                    "font_weight": 400,
                    "rotate_deg": -1.5,
                    "box_mm": {"x": 455.0, "y": 905.0, "w": 495.0, "h": 155.0},
                },
                {
                    "field": "right_line_4",
                    "element_id": "right_line_4_text",
                    "default_value": "party",
                    "color": cream_y,
                    "font_file": "Pacifico-Regular.ttf",
                    "font_family": "YS12PartyScriptFont",
                    "cjk_font_file": "ZCOOLKuaiLe-Regular.ttf",
                    "cjk_font_family": "YS12PartyCJKFont",
                    "base_font_size_mm": 108.0,
                    "letter_spacing_ratio": 0.04,
                    "font_weight": 400,
                    "rotate_deg": -2.0,
                    "box_mm": {"x": 425.0, "y": 1040.0, "w": 555.0, "h": 175.0},
                },
            ]

        pieces_cfg[key] = entry
        print(f"[MASTER] {key:28s} -> {cw_px}x{ch_px}px | trim={tw_mm:g}x{th_mm:g}mm | diecut={cut_bw}x{cut_bh}mm")

    cfg_path = project_root / "config" / "ys12_defaults.json"
    cfg = {
        "set_id": "YS-12",
        "set_name": "红白格苹果小马派对",
        "delivery_mode": "A_CUSTOM_PRINT_PACK_ONLY",
        "sku_mode": "text_custom",
        "has_photo_slots": False,
        "has_dynamic_text": True,
        "dpi": DPI,
        "bleed_mm": BLEED_MM,
        "color_mode": "RGB",
        "alpha_policy": "opaque_rgb",
        "typography": {
            "nickname_font_file": "DynaPuff-Bold.ttf",
            "nickname_font_family": "YS12AppleBubbleFont",
            "fallback_font_stack": "'ResourceHanRoundedCN-Bold', 'Microsoft YaHei', sans-serif",
            "default_nickname": "",
            "default_subtitle": "",
            "base_font_size_mm": 120.0,
            "max_chars_before_shrink": 10,
        },
        "pieces": pieces_cfg,
        "extra_guide_sections": [
            {
                "title": "三、交付内容边界与 6 件套层次摆位指引",
                "bullets": [
                    "交付内容边界：本套电子设计稿交付【仅含 6 块 KT 板高清印刷稿 + 1:1 异形闭合矢量刀线】（左·蓝白格小屋大苹果主板、右·星星雏菊红底主板、中后·细红白格大苹果板、左下·粗红白格前景苹果、左前·黄云朵小白马、右前·蓝绿尾卡通小马）。实景效果图中的奶油布幔、鲜花花艺、中间立体红装饰道具/针织南瓜、藤编苹果小推车、红丝绒甜品台及气球均为现场氛围搭配参考，不含于本电子设计稿交付范围内。",
                    "全套 0 内部掏空工艺：所有果蒂弯折处、星星/雏菊破框边及卡通小马腿间空隙均保留完整顺滑连体白边（仅裁外轮廓），确保 5mm–8mm KT 板挺括稳固不易折断。",
                    "现场三层立体摆位参考：① 后排：中后细红白格大苹果板垫底；② 中排：左蓝白格小屋大苹果主板与右星星雏菊红底主板分居左右；③ 前排：粗红白格苹果、黄云朵小白马与蓝绿尾卡通小马用三角支架立于最前方错层即可还原封面层次。",
                ],
            }
        ],
        "showcase": {
            "width_px": 1080,
            "height_px": 1440,
            "aspect_ratio": "3:4",
            "background_hex": "#FBF5EE",
            "hide_fixed_dimensions": True,
            "dual_main_keys": ["main_board", "main_right_board"],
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
    print(f"[DONE] YS-12 6-piece masters & config written -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
