#!/usr/bin/env python3
"""
generate_ys06_masters.py - 1:1 Fidelity Asset-Sheet Splitter + Real-ESRGAN 4x Print Upscaler
for YS-06 (森系画板动物派对 · 5-Piece Fixed Birthday KT Board Set).

Pipeline:
  1. Reads the clean 5-piece pure-white-background 1:1 replicated asset sheet
     sets/YS-06/00_raw_ingest/ys06_sheet_raw.png
  2. Runs local Real-ESRGAN-ncnn-vulkan (realesrgan-x4plus-anime, 4x GPU super-resolution)
     for razor-sharp print edges (falls back cleanly to Pillow LANCZOS + UnsharpMask if absent)
  3. Extracts all 5 separated pieces via strict pure-white border flood-fill & connected components
     (sorted left-to-right):
       1. standee_left_tree       ( 880 x 1500 mm trim)
       2. main_clipboard          (1150 x 2050 mm trim; top clip hanging hole printed only, NOT cut out)
       3. standee_animal_trio     (1180 x 1120 mm trim)
       4. standee_right_arch_lion ( 760 x 1260 mm trim)
       5. standee_right_tree      ( 620 x  860 mm trim)
  4. Places each piece proportionally onto its 100 DPI full-bleed canvas (10mm bleed), extracts
     a single smooth closed 1:1 outer vector die-cut path (0 inner holes!), and writes
     sets/YS-06/02_master/ + config/ys06_defaults.json.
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


def upscale_with_realesrgan(src_png: Path, project_root: Path) -> Image.Image:
    """Run local Real-ESRGAN-ncnn-vulkan (realesrgan-x4plus-anime) for crisp 4x print upscaling."""
    esr_exe = project_root / "tools" / "realesrgan" / "realesrgan-ncnn-vulkan.exe"
    if esr_exe.exists():
        with tempfile.TemporaryDirectory(prefix="ys06_esr_") as td:
            out_png = Path(td) / "sheet_4x.png"
            cmd = [
                str(esr_exe),
                "-i",
                str(src_png),
                "-o",
                str(out_png),
                "-n",
                "realesrgan-x4plus-anime",
                "-s",
                "4",
                "-f",
                "png",
            ]
            print(f"[UPSCALER] Running Real-ESRGAN 4x anime -> {src_png.name} ...")
            proc = subprocess.run(cmd, cwd=str(esr_exe.parent), capture_output=True, text=True, errors="replace")
            if proc.returncode == 0 and out_png.exists():
                im = Image.open(out_png).convert("RGB")
                print(f"[UPSCALER] Real-ESRGAN 4x succeeded -> {im.size[0]}x{im.size[1]} px")
                return im
            print(f"[WARN] Real-ESRGAN exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}")

    print("[UPSCALER] Fallback Pillow LANCZOS 3x + UnsharpMask")
    im = Image.open(src_png).convert("RGB")
    up = im.resize((im.size[0] * 3, im.size[1] * 3), Image.Resampling.LANCZOS)
    return up.filter(ImageFilter.UnsharpMask(radius=1.5, percent=70, threshold=3))


def extract_five_pieces_from_sheet(sheet_rgb: Image.Image) -> list[Image.Image]:
    """
    Separate the 5 white-background pieces cleanly via strict pure-white border flood-fill
    so cream-white paper / white sheep / cream arch interiors remain 100% solid opaque!
    """
    arr = np.array(sheet_rgb)
    h, w = arr.shape[:2]

    # Strict near-pure-white background candidate (leaves cream #FBF9F2 & light-outlined arch intact!)
    min_ch = arr.min(axis=2)
    max_ch = arr.max(axis=2)
    is_pure_white = ((min_ch >= 241) & ((max_ch - min_ch) <= 12)).astype(np.uint8)

    # Flood-fill from all 4 canvas borders to mark exterior pure white background
    ff = is_pure_white.copy()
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

    fg_mask = (ff != 2).astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_clean = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, k_open)

    # Check if clipboard and animal_trio touched across a narrow vertical white gutter:
    # if only 4 major components exist, split the widest component along its cleanest vertical white valley
    def find_major_comps(mask_u8: np.ndarray) -> list[tuple[int, int, int, int, int, int]]:
        n_lbl, lbls, st, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        min_a = (w * h) * 0.008
        out = []
        for lb in range(1, n_lbl):
            ar = int(st[lb, cv2.CC_STAT_AREA])
            if ar >= min_a:
                out.append((int(st[lb, 0]), int(st[lb, 1]), int(st[lb, 2]), int(st[lb, 3]), lb, ar))
        return out

    comps = find_major_comps(fg_clean)
    if len(comps) == 4:
        # Find the merged clipboard+animals component (widest one)
        widest = max(comps, key=lambda t: t[2])
        wx, wy, wcw, wch, _, _ = widest
        # Search middle 30%..65% of widest component for cleanest vertical white gutter column
        x_lo = wx + int(wcw * 0.35)
        x_hi = wx + int(wcw * 0.65)
        col_fg_counts = (fg_clean[wy : wy + wch, x_lo:x_hi] > 0).sum(axis=0)
        best_rel = int(np.argmin(col_fg_counts))
        split_x = x_lo + best_rel
        print(f"  [SPLIT-GUARD] Cutting narrow gutter at x={split_x} (fg_px={int(col_fg_counts[best_rel])})")
        fg_clean[:, max(0, split_x - 2) : min(w, split_x + 3)] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_clean, connectivity=8)
    comps = []
    min_area = (w * h) * 0.008
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_area:
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            comps.append((x, y, cw, ch, lbl, area))

    comps.sort(key=lambda t: t[5], reverse=True)
    if len(comps) < 5:
        raise RuntimeError(f"Expected 5 separated pieces in YS-06 sheet, found {len(comps)}: {comps}")
    top5 = sorted(comps[:5], key=lambda t: t[0])  # Sort strictly left-to-right!

    piece_rgbas: list[Image.Image] = []
    for idx, (x, y, cw, ch, lbl, area) in enumerate(top5, start=1):
        pad = 6
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + cw + pad), min(h, y + ch + pad)
        sub_rgb = arr[y0:y1, x0:x1]
        sub_mask = ((labels[y0:y1, x0:x1] == lbl).astype(np.uint8)) * 255

        # Fill all interior holes inside the piece (including clip round hole!) so piece is 100% solid
        ext_cnts, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        solid_mask = np.zeros_like(sub_mask)
        cv2.drawContours(solid_mask, ext_cnts, -1, 255, thickness=cv2.FILLED)

        # Gentle 1px anti-alias alpha smoothing along outer edge
        alpha = cv2.GaussianBlur(solid_mask, (3, 3), 0)
        rgba = np.dstack([sub_rgb, alpha])
        piece_rgbas.append(Image.fromarray(rgba, mode="RGBA"))
        print(f"  [SPLIT {idx}/5] bbox=({x0},{y0})-({x1},{y1}) size={x1-x0}x{y1-y0} px area={area}")

    return piece_rgbas


def extract_smooth_closed_cutline_path(
    rgba_img: Image.Image,
    canvas_w_mm: float,
    canvas_h_mm: float,
    offset_mm: float,
    close_gap_mm: float = 10.0,
) -> tuple[str, tuple[float, float]]:
    """Extract a single clean, smooth, closed outer die-cut SVG <path> (0 inner holes!)."""
    arr = np.array(rgba_img)
    h_px, w_px = arr.shape[:2]
    mask = (arr[:, :, 3] > 28).astype(np.uint8) * 255

    contours_init, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours_init:
        raise ValueError("Empty alpha mask when extracting cutline.")
    solid = np.zeros_like(mask)
    cv2.drawContours(solid, contours_init, -1, 255, thickness=cv2.FILLED)

    px_per_mm = w_px / canvas_w_mm
    if close_gap_mm > 0:
        k_close = max(3, int(round(close_gap_mm * px_per_mm)) | 1)
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    k_dil = max(3, int(round(offset_mm * 2.0 * px_per_mm)) | 1)
    dilated = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)), iterations=1)

    k_blur = max(5, int(round(4.0 * px_per_mm)) | 1)
    blurred = cv2.GaussianBlur(dilated, (k_blur, k_blur), 0)
    _, smooth_mask = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(smooth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = max(contours, key=cv2.contourArea)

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


def build_master_template_svg(piece_key: str, art_filename: str, w_mm: float, h_mm: float, cutline_d: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{w_mm:g}mm" height="{h_mm:g}mm"
     viewBox="0 0 {w_mm:g} {h_mm:g}">
  <title>YS-06 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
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
    set_paths = get_set_paths(project_root, "YS-06")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    sheet_path = raw_dir / "ys06_sheet_raw.png"
    if not sheet_path.exists():
        raise FileNotFoundError(f"Missing YS-06 5-piece asset sheet: {sheet_path}")

    upscaled_sheet = upscale_with_realesrgan(sheet_path, project_root)
    split_pieces = extract_five_pieces_from_sheet(upscaled_sheet)

    # Order left-to-right in ys06_sheet_raw.png:
    # [0] left_tree, [1] main_clipboard, [2] animal_trio, [3] right_arch_lion, [4] right_tree
    # Store config with main_clipboard first as primary piece!
    piece_defs = [
        (1, "main_clipboard", "写字夹板主背景板（HAPPY BIRTHDAY）", 1150.0, 2050.0, 6.0, 6.0),
        (0, "standee_left_tree", "左侧深绿波浪松树立牌", 880.0, 1500.0, 6.0, 10.0),
        (2, "standee_animal_trio", "小羊小熊小兔三宝合影立牌", 1180.0, 1120.0, 6.0, 12.0),
        (3, "standee_right_arch_lion", "右侧小黄狮弧形立牌", 760.0, 1260.0, 6.0, 10.0),
        (4, "standee_right_tree", "右侧浅绿波浪小松树立牌", 620.0, 860.0, 6.0, 10.0),
    ]

    pieces_cfg: dict[str, dict] = {}
    for split_idx, key, label, target_w_mm, target_h_mm, offset_mm, close_gap_mm in piece_defs:
        piece_rgba = split_pieces[split_idx]
        pw, ph = piece_rgba.size
        # Compute proportional trim size matching target height, widening cleanly if needed
        art_h_mm = target_h_mm - 2.0 * (offset_mm + 8.0)
        art_w_mm = art_h_mm * (pw / ph)
        trim_w_mm = max(target_w_mm, math.ceil((art_w_mm + 2.0 * (offset_mm + 12.0)) / 20.0) * 20.0)
        trim_h_mm = target_h_mm
        canvas_w_mm = trim_w_mm + 2.0 * BLEED_MM
        canvas_h_mm = trim_h_mm + 2.0 * BLEED_MM

        cw_px = mm_to_px(canvas_w_mm, DPI)
        ch_px = mm_to_px(canvas_h_mm, DPI)
        aw_px = mm_to_px(art_w_mm, DPI)
        ah_px = mm_to_px(art_h_mm, DPI)

        resized_rgba = piece_rgba.resize((aw_px, ah_px), Image.Resampling.LANCZOS)
        canvas_rgba = Image.new("RGBA", (cw_px, ch_px), (255, 255, 255, 0))
        ox = (cw_px - aw_px) // 2
        oy = (ch_px - ah_px) // 2
        canvas_rgba.alpha_composite(resized_rgba, (ox, oy))

        cutline_d, (cut_bw, cut_bh) = extract_smooth_closed_cutline_path(
            canvas_rgba, canvas_w_mm, canvas_h_mm, offset_mm=offset_mm, close_gap_mm=close_gap_mm
        )

        flat_rgb = Image.new("RGB", (cw_px, ch_px), (255, 255, 255))
        flat_rgb.paste(canvas_rgba, (0, 0), canvas_rgba)

        art_filename = f"ys06_{key}_artwork.png"
        tpl_filename = f"ys06_{key}_template.svg"
        flat_rgb.save(master_dir / art_filename, format="PNG", dpi=(DPI, DPI), optimize=True)
        (master_dir / tpl_filename).write_text(
            build_master_template_svg(key, art_filename, canvas_w_mm, canvas_h_mm, cutline_d),
            encoding="utf-8",
        )

        pieces_cfg[key] = {
            "label": label,
            "template_file": tpl_filename,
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
            "photo_slots": [],
        }
        print(
            f"[MASTER] {key:24s} -> {cw_px}x{ch_px}px | trim={trim_w_mm:g}x{trim_h_mm:g}mm | diecut={cut_bw}x{cut_bh}mm"
        )

    cfg_path = project_root / "config" / "ys06_defaults.json"
    cfg = {
        "set_id": "YS-06",
        "set_name": "森系画板动物派对",
        "delivery_mode": "A_FIXED_PRINT_PACK_ONLY",
        "sku_mode": "fixed_set",
        "has_photo_slots": False,
        "has_dynamic_text": False,
        "dpi": DPI,
        "bleed_mm": BLEED_MM,
        "color_mode": "RGB",
        "alpha_policy": "opaque_rgb",
        "typography": {
            "nickname_font_file": "DynaPuff-Bold.ttf",
            "nickname_font_family": "YS06DynaPuffFont",
            "fallback_font_stack": "'ResourceHanRoundedCN-Bold', 'Microsoft YaHei', sans-serif",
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
            "background_hex": "#F7F4EC",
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
    print(f"[DONE] 1:1 Fidelity YS-06 5-piece masters & config saved -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
