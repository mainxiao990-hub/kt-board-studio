#!/usr/bin/env python3
"""
generate_ys07_masters.py - Zero-AI-Quota 5-Piece 100 DPI Print Master & Cutline Builder
for YS-07 (羊年大吉新春派对 · 2027 Year of the Goat Chinese New Year 5-Piece Fixed Set).

Reads ONLY the 4 individual part images archived in sets/YS-07/00_raw_ingest/
(ignoring YS06_02_breakdown_overview.jpg so the generated XHS breakdown overview is rebuilt
100% consistently from the actual 5 print pieces!):
  1. YS06_03_part_main_board.jpg     -> main_board (rectangular red banner, 10mm mirror-extended bleed)
  2. YS06_04_part_lantern_pillar.jpg -> standee_lantern_pillar (5-tier orange-red lantern pillar)
  3. YS06_05_part_fu_standee.jpg     -> standee_fu_kids (diamond '福' kids standee, outer hairline cleaned)
  4. YS06_06_part_round_plaques.jpg  -> split cleanly into 2 independent circular plaques:
       - standee_plaque_koi          (koi fish circular plaque, 580x580mm)
       - standee_plaque_persimmon    ('柿柿如意' circular plaque, 580x580mm)

Uses local Real-ESRGAN-ncnn-vulkan (realesrgan-x4plus-anime, 4x GPU super-resolution) with
zero external AI image-generation quota consumption. All interior cutouts remain 100% solid
(outer silhouette die-cut only, 1 closed vector path per piece).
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
        with tempfile.TemporaryDirectory(prefix="ys07_esr_") as td:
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


def extract_border_flood_mask(rgb_arr: np.ndarray, white_min: int = 238, sat_max: int = 16) -> np.ndarray:
    """Return 255 foreground / 0 exterior-background mask via strict border flood-fill (0 interior holes!)."""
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
    # Remove tiny dust
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return fg


def clean_outer_simulated_hairline(rgb_arr: np.ndarray, solid_mask: np.ndarray, strip_px: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """
    Strip thin dark/grey simulated die-cut outline lying strictly along the outermost `strip_px`
    rim of a die-cut standee (like YS06_04 & YS06_05), replacing only dark outer-rim pixels with
    clean white/cream so the printed KT board has a spotless rim before the real vector cutline!
    """
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner = cv2.erode(solid_mask, k_erode, iterations=1)
    rim = cv2.subtract(solid_mask, inner) > 0

    # Detect thin dark/grey simulated cutline strokes only inside the outermost rim
    r, g, b = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = rgb_arr.max(axis=2).astype(np.int16) - rgb_arr.min(axis=2).astype(np.int16)
    is_hairline = rim & (luma < 218) & (chroma < 55)

    # Dilate hairline slightly within rim to remove anti-aliased grey halo
    hair_u8 = is_hairline.astype(np.uint8) * 255
    hair_u8 = cv2.dilate(hair_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    clean_cut = (hair_u8 > 0) & rim

    out_mask = solid_mask.copy()
    out_mask[clean_cut] = 0
    # Re-keep single largest external contour and fill interior
    cnts, _ = cv2.findContours(out_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    largest = max(cnts, key=cv2.contourArea)
    final_mask = np.zeros_like(out_mask)
    cv2.drawContours(final_mask, [largest], -1, 255, thickness=cv2.FILLED)
    return rgb_arr, final_mask


def extract_smooth_closed_cutline_path(
    rgba_img: Image.Image,
    canvas_w_mm: float,
    canvas_h_mm: float,
    offset_mm: float,
    close_gap_mm: float = 10.0,
) -> tuple[str, tuple[float, float]]:
    """Extract a single smooth closed outer die-cut SVG <path> (0 inner holes!)."""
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
    eps = max(2.0, peri * 0.0014)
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
            max_d = seg_len * 0.38
            if d > max_d and d > 1e-6:
                cp[:] = anchor + dv * (max_d / d)
        c1[0] = min(max(c1[0], BLEED_MM), canvas_w_mm - BLEED_MM)
        c1[1] = min(max(c1[1], BLEED_MM), canvas_h_mm - BLEED_MM)
        c2[0] = min(max(c2[0], BLEED_MM), canvas_w_mm - BLEED_MM)
        c2[1] = min(max(c2[1], BLEED_MM), canvas_h_mm - BLEED_MM)
        segs.append(f"C {c1[0]:.2f} {c1[1]:.2f}, {c2[0]:.2f} {c2[1]:.2f}, {p2[0]:.2f} {p2[1]:.2f}")
    segs.append("Z")
    return " ".join(segs), (bw_mm, bh_mm)


def make_circle_cutline_path(cx_mm: float, cy_mm: float, r_mm: float) -> str:
    """Pure 4-segment cubic Bezier exact closed circle path (compatible with all SVG/PDF/CDR/DXF parsers)."""
    k = 0.5522847498 * r_mm
    return (
        f"M {cx_mm + r_mm:.2f} {cy_mm:.2f} "
        f"C {cx_mm + r_mm:.2f} {cy_mm + k:.2f}, {cx_mm + k:.2f} {cy_mm + r_mm:.2f}, {cx_mm:.2f} {cy_mm + r_mm:.2f} "
        f"C {cx_mm - k:.2f} {cy_mm + r_mm:.2f}, {cx_mm - r_mm:.2f} {cy_mm + k:.2f}, {cx_mm - r_mm:.2f} {cy_mm:.2f} "
        f"C {cx_mm - r_mm:.2f} {cy_mm - k:.2f}, {cx_mm - k:.2f} {cy_mm - r_mm:.2f}, {cx_mm:.2f} {cy_mm - r_mm:.2f} "
        f"C {cx_mm + k:.2f} {cy_mm - r_mm:.2f}, {cx_mm + r_mm:.2f} {cy_mm - k:.2f}, {cx_mm + r_mm:.2f} {cy_mm:.2f} Z"
    )


def build_master_template_svg(piece_key: str, art_filename: str, w_mm: float, h_mm: float, cutline_d: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{w_mm:g}mm" height="{h_mm:g}mm"
     viewBox="0 0 {w_mm:g} {h_mm:g}">
  <title>YS-07 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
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
    set_paths = get_set_paths(project_root, "YS-07")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    # Clean stale new_set.py placeholder templates
    for stale in ("ys07_main_template.svg", "ys07_spoon_template.svg", "ys07_fork_template.svg"):
        sp = master_dir / stale
        if sp.exists():
            sp.unlink()

    p_main = raw_dir / "YS06_03_part_main_board.jpg"
    p_lantern = raw_dir / "YS06_04_part_lantern_pillar.jpg"
    p_fu = raw_dir / "YS06_05_part_fu_standee.jpg"
    p_plaques = raw_dir / "YS06_06_part_round_plaques.jpg"
    for req_p in (p_main, p_lantern, p_fu, p_plaques):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required YS-07 source part: {req_p}")

    pieces_cfg: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 1. main_board (Rectangular red banner '新年快乐', full-bleed mirror edge)
    # ------------------------------------------------------------------
    main_up = upscale_realesrgan(p_main, project_root)
    main_arr = np.array(main_up)
    fg_main = extract_border_flood_mask(main_arr, white_min=235, sat_max=20)
    ys, xs = np.where(fg_main > 0)
    # Inset 4px from detected red rectangle edge to ensure zero white sliver along any border
    x0, x1 = int(xs.min()) + 4, int(xs.max()) - 4
    y0, y1 = int(ys.min()) + 4, int(ys.max()) - 4
    red_crop = main_arr[y0:y1, x0:x1]
    rh, rw = red_crop.shape[:2]
    aspect_main = rw / rh

    trim_h_mm = 2100.0
    trim_w_mm = round((trim_h_mm * aspect_main) / 10.0) * 10.0  # Proportional width (approx 1000mm)
    canvas_w_mm = trim_w_mm + 2.0 * BLEED_MM
    canvas_h_mm = trim_h_mm + 2.0 * BLEED_MM
    tw_px = mm_to_px(trim_w_mm, DPI)
    th_px = mm_to_px(trim_h_mm, DPI)
    cw_px = mm_to_px(canvas_w_mm, DPI)
    ch_px = mm_to_px(canvas_h_mm, DPI)
    bx_l = (cw_px - tw_px) // 2
    bx_r = cw_px - tw_px - bx_l
    by_t = (ch_px - th_px) // 2
    by_b = ch_px - th_px - by_t

    trim_resized = np.array(Image.fromarray(red_crop).resize((tw_px, th_px), Image.Resampling.LANCZOS))
    # Mirror-extend 10mm full bleed so red banner cuts edge-to-edge cleanly without white gaps!
    full_bleed_arr = cv2.copyMakeBorder(trim_resized, by_t, by_b, bx_l, bx_r, cv2.BORDER_REFLECT_101)
    art_name = "ys07_main_board_artwork.png"
    tpl_name = "ys07_main_board_template.svg"
    Image.fromarray(full_bleed_arr).save(master_dir / art_name, format="PNG", dpi=(DPI, DPI), optimize=True)
    rect_d = f"M {BLEED_MM:g} {BLEED_MM:g} L {BLEED_MM + trim_w_mm:g} {BLEED_MM:g} L {BLEED_MM + trim_w_mm:g} {BLEED_MM + trim_h_mm:g} L {BLEED_MM:g} {BLEED_MM + trim_h_mm:g} Z"
    (master_dir / tpl_name).write_text(build_master_template_svg("main_board", art_name, canvas_w_mm, canvas_h_mm, rect_d), encoding="utf-8")
    pieces_cfg["main_board"] = {
        "label": "新年快乐主背景板（矩形裁切）",
        "template_file": tpl_name,
        "trim_width_mm": float(trim_w_mm),
        "trim_height_mm": float(trim_h_mm),
        "bleed_mm": BLEED_MM,
        "canvas_width_mm": float(canvas_w_mm),
        "canvas_height_mm": float(canvas_h_mm),
        "cutline_layer_id": "cutline_contour",
        "cutline_type": "rectangle",
        "cut_offset_mm": 0.0,
        "stand_note": "背面配 2 组落地加重铁艺支架/T型 KT 板底座",
        "photo_slots": [],
    }
    print(f"[MASTER] main_board             -> {cw_px}x{ch_px}px | trim={trim_w_mm:g}x{trim_h_mm:g}mm (ratio={aspect_main:.3f})")

    # ------------------------------------------------------------------
    # 2 & 3. Die-cut floor standees: lantern_pillar ('羊年大吉') & fu_kids ('福')
    # ------------------------------------------------------------------
    standee_jobs = [
        (
            "standee_lantern_pillar",
            "五层橙红灯笼柱立牌（羊年大吉）",
            p_lantern,
            1680.0,
            6.0,
            10.0,
            10,
            "背面配双槽落地 KT 板三角支架（宽底座防倾倒）",
        ),
        (
            "standee_fu_kids",
            "菱形福字萌娃立牌",
            p_fu,
            1080.0,
            6.0,
            12.0,
            12,
            "背面配双槽落地 KT 板三角支架",
        ),
    ]
    for key, label, src_p, target_h_mm, offset_mm, close_gap_mm, strip_px, stand_note in standee_jobs:
        up_im = upscale_realesrgan(src_p, project_root)
        arr = np.array(up_im)
        fg = extract_border_flood_mask(arr, white_min=238, sat_max=16)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outer = max(cnts, key=cv2.contourArea)
        solid = np.zeros_like(fg)
        cv2.drawContours(solid, [outer], -1, 255, thickness=cv2.FILLED)

        arr, clean_mask = clean_outer_simulated_hairline(arr, solid, strip_px=strip_px)
        ys, xs = np.where(clean_mask > 0)
        x0, x1 = max(0, int(xs.min()) - 4), min(arr.shape[1], int(xs.max()) + 4)
        y0, y1 = max(0, int(ys.min()) - 4), min(arr.shape[0], int(ys.max()) + 4)
        sub_rgb = arr[y0:y1, x0:x1]
        sub_a = cv2.GaussianBlur(clean_mask[y0:y1, x0:x1], (3, 3), 0)
        piece_rgba = Image.fromarray(np.dstack([sub_rgb, sub_a]), mode="RGBA")
        pw, ph = piece_rgba.size

        art_h_mm = target_h_mm - 2.0 * (offset_mm + 8.0)
        art_w_mm = art_h_mm * (pw / ph)
        trim_w_mm = math.ceil((art_w_mm + 2.0 * (offset_mm + 12.0)) / 20.0) * 20.0
        trim_h_mm = target_h_mm
        canvas_w_mm = trim_w_mm + 2.0 * BLEED_MM
        canvas_h_mm = trim_h_mm + 2.0 * BLEED_MM
        cw_px, ch_px = mm_to_px(canvas_w_mm, DPI), mm_to_px(canvas_h_mm, DPI)
        aw_px, ah_px = mm_to_px(art_w_mm, DPI), mm_to_px(art_h_mm, DPI)

        canvas_rgba = Image.new("RGBA", (cw_px, ch_px), (255, 255, 255, 0))
        resized = piece_rgba.resize((aw_px, ah_px), Image.Resampling.LANCZOS)
        canvas_rgba.alpha_composite(resized, ((cw_px - aw_px) // 2, (ch_px - ah_px) // 2))

        cut_d, (cut_bw, cut_bh) = extract_smooth_closed_cutline_path(
            canvas_rgba, canvas_w_mm, canvas_h_mm, offset_mm=offset_mm, close_gap_mm=close_gap_mm
        )
        flat_rgb = Image.new("RGB", (cw_px, ch_px), (255, 255, 255))
        flat_rgb.paste(canvas_rgba, (0, 0), canvas_rgba)

        art_name = f"ys07_{key}_artwork.png"
        tpl_name = f"ys07_{key}_template.svg"
        flat_rgb.save(master_dir / art_name, format="PNG", dpi=(DPI, DPI), optimize=True)
        (master_dir / tpl_name).write_text(build_master_template_svg(key, art_name, canvas_w_mm, canvas_h_mm, cut_d), encoding="utf-8")
        pieces_cfg[key] = {
            "label": label,
            "template_file": tpl_name,
            "trim_width_mm": float(trim_w_mm),
            "trim_height_mm": float(trim_h_mm),
            "bleed_mm": BLEED_MM,
            "canvas_width_mm": float(canvas_w_mm),
            "canvas_height_mm": float(canvas_h_mm),
            "cutline_layer_id": "cutline_contour",
            "cutline_type": "die_cut",
            "cut_offset_mm": offset_mm,
            "artwork_placed_mm": [round(art_w_mm, 2), round(art_h_mm, 2)],
            "cutline_outer_bbox_mm": [cut_bw, cut_bh],
            "stand_note": stand_note,
            "photo_slots": [],
        }
        print(f"[MASTER] {key:24s} -> {cw_px}x{ch_px}px | trim={trim_w_mm:g}x{trim_h_mm:g}mm | diecut={cut_bw}x{cut_bh}mm")

    # ------------------------------------------------------------------
    # 4 & 5. Split YS06_06_part_round_plaques.jpg into 2 independent circular plaques
    # ------------------------------------------------------------------
    plaques_up = upscale_realesrgan(p_plaques, project_root)
    p_arr = np.array(plaques_up)
    fg_p = extract_border_flood_mask(p_arr, white_min=238, sat_max=16)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(fg_p, connectivity=8)
    min_a = (p_arr.shape[0] * p_arr.shape[1]) * 0.05
    p_comps = [
        (int(stats[lb, 0]), int(stats[lb, 1]), int(stats[lb, 2]), int(stats[lb, 3]), lb, int(stats[lb, 4]))
        for lb in range(1, num_l)
        if int(stats[lb, 4]) >= min_a
    ]
    p_comps.sort(key=lambda t: t[5], reverse=True)
    if len(p_comps) < 2:
        raise RuntimeError(f"Expected 2 circular plaques in YS06_06_part_round_plaques.jpg, found {len(p_comps)}")
    top2 = sorted(p_comps[:2], key=lambda t: t[0])  # Left = Koi, Right = Persimmon

    plaque_specs = [
        (0, "standee_plaque_koi", "锦鲤圆形挂牌", "背面配厚泡沫双面胶/纳米胶立体贴于主板右上角"),
        (1, "standee_plaque_persimmon", "柿柿如意圆形挂牌", "背面配厚泡沫双面胶/纳米胶立体贴于主板右侧中段"),
    ]
    diam_mm = 580.0
    offset_c_mm = 4.0
    trim_c_mm = diam_mm + 2.0 * (offset_c_mm + 6.0)  # 600mm trim
    canvas_c_mm = trim_c_mm + 2.0 * BLEED_MM  # 620mm canvas
    cw_c_px = mm_to_px(canvas_c_mm, DPI)
    ch_c_px = mm_to_px(canvas_c_mm, DPI)
    art_d_px = mm_to_px(diam_mm, DPI)

    for idx, key, label, stand_note in plaque_specs:
        x, y, cw, ch, lb, _ = top2[idx]
        sub_rgb = p_arr[y : y + ch, x : x + cw]
        sub_m = ((labels[y : y + ch, x : x + cw] == lb).astype(np.uint8)) * 255
        # Fill completely solid & trim to crisp inscribed circle
        cnts, _ = cv2.findContours(sub_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        solid_c = np.zeros_like(sub_m)
        cv2.drawContours(solid_c, cnts, -1, 255, thickness=cv2.FILLED)

        # Center square crop and resize cleanly to art_d_px x art_d_px
        s = max(cw, ch)
        sq_rgb = np.full((s, s, 3), 255, dtype=np.uint8)
        sq_a = np.zeros((s, s), dtype=np.uint8)
        ox0, oy0 = (s - cw) // 2, (s - ch) // 2
        sq_rgb[oy0 : oy0 + ch, ox0 : ox0 + cw] = sub_rgb
        sq_a[oy0 : oy0 + ch, ox0 : ox0 + cw] = solid_c

        # Clean anti-aliased circular mask slightly inset (1.5px) to avoid any stray outer fringe
        yy, xx = np.ogrid[:art_d_px, :art_d_px]
        c_mid = (art_d_px - 1) / 2.0
        r_pix = art_d_px / 2.0 - 2.0
        dist = np.sqrt((xx - c_mid) ** 2 + (yy - c_mid) ** 2)
        circ_a = np.clip((r_pix + 1.0 - dist) * 255.0, 0, 255).astype(np.uint8)

        res_rgb = np.array(Image.fromarray(sq_rgb).resize((art_d_px, art_d_px), Image.Resampling.LANCZOS))
        res_a = np.minimum(
            np.array(Image.fromarray(sq_a).resize((art_d_px, art_d_px), Image.Resampling.LANCZOS)),
            circ_a,
        )
        tile_rgba = Image.fromarray(np.dstack([res_rgb, res_a]), mode="RGBA")

        canvas_rgb = Image.new("RGB", (cw_c_px, ch_c_px), (255, 255, 255))
        canvas_rgb.paste(tile_rgba, ((cw_c_px - art_d_px) // 2, (ch_c_px - art_d_px) // 2), tile_rgba)

        r_cut_mm = diam_mm / 2.0 + offset_c_mm
        cut_d = make_circle_cutline_path(canvas_c_mm / 2.0, canvas_c_mm / 2.0, r_cut_mm)
        cut_diam_mm = round(r_cut_mm * 2.0, 1)

        art_name = f"ys07_{key}_artwork.png"
        tpl_name = f"ys07_{key}_template.svg"
        canvas_rgb.save(master_dir / art_name, format="PNG", dpi=(DPI, DPI), optimize=True)
        (master_dir / tpl_name).write_text(build_master_template_svg(key, art_name, canvas_c_mm, canvas_c_mm, cut_d), encoding="utf-8")
        pieces_cfg[key] = {
            "label": label,
            "template_file": tpl_name,
            "trim_width_mm": float(trim_c_mm),
            "trim_height_mm": float(trim_c_mm),
            "bleed_mm": BLEED_MM,
            "canvas_width_mm": float(canvas_c_mm),
            "canvas_height_mm": float(canvas_c_mm),
            "cutline_layer_id": "cutline_contour",
            "cutline_type": "die_cut",
            "cut_offset_mm": offset_c_mm,
            "artwork_placed_mm": [diam_mm, diam_mm],
            "cutline_outer_bbox_mm": [cut_diam_mm, cut_diam_mm],
            "stand_note": stand_note,
            "photo_slots": [],
        }
        print(f"[MASTER] {key:24s} -> {cw_c_px}x{ch_c_px}px | trim={trim_c_mm:g}x{trim_c_mm:g}mm | circle_cut={cut_diam_mm}mm")

    cfg_path = project_root / "config" / "ys07_defaults.json"
    cfg = {
        "set_id": "YS-07",
        "set_name": "羊年大吉新春派对",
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
    print(f"[DONE] YS-07 5-piece masters & config written -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
