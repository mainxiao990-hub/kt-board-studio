#!/usr/bin/env python3
"""
generate_ys08_masters.py - Zero-AI-Quota 4-Piece 100 DPI Print Master & Cutline Builder
for YS-08 (红黑蝴蝶结小猫 · Sweet-Cool Red/Black Bow Kitty 4-Piece Fixed Set, ¥39).

Reads the 4 individual part images archived in sets/YS-08/00_raw_ingest/:
  1. YS08_02_part_main_board.jpg     -> main_board (2200x1760mm red bow rectangular backdrop, 10mm mirror bleed)
  2. YS08_03_part_top_arch.jpg       -> standee_top_arch ('Happy Birthday' bow kitty top patch, solid white border)
  3. YS08_04_part_lets_party.jpg     -> standee_lets_party ('Let's party' connected cutout, outer hairline stripped)
  4. YS08_05_part_floor_standee.jpg  -> standee_floor_kitty (red-dress kitty + bear floor standee, outer hairline stripped)

Uses local Real-ESRGAN-ncnn-vulkan (realesrgan-x4plus-anime, 4x GPU super-resolution) with
zero external AI image-generation quota consumption. All interior regions remain 100% solid
(outer silhouette die-cut only, 1 closed vector path per piece, never punch interior holes).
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
        with tempfile.TemporaryDirectory(prefix="ys08_esr_") as td:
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
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return fg


def strip_simulated_outer_hairline(rgb_arr: np.ndarray, solid_mask: np.ndarray, strip_px: int = 22) -> tuple[np.ndarray, np.ndarray]:
    """
    Strip thin dark simulated die-cut outline lying strictly along the outermost `strip_px`
    margin of sticker-style source images (YS08_04 & YS08_05), leaving the thick inner black
    character/letter strokes 100% untouched!
    """
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner = cv2.erode(solid_mask, k_erode, iterations=1)
    rim = cv2.subtract(solid_mask, inner) > 0

    r, g, b = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = rgb_arr.max(axis=2).astype(np.int16) - rgb_arr.min(axis=2).astype(np.int16)
    # Only dark/grey simulated border line inside outer rim (never touch saturated red/tan artwork)
    is_hairline = rim & (luma < 210) & (chroma < 45)
    hair_u8 = cv2.dilate(is_hairline.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)

    cleaned_rgb = rgb_arr.copy()
    # Paint stripped outer hairline pixels pure crisp white so even if inside mask, zero dark line remains
    cleaned_rgb[(hair_u8 > 0) & rim] = [255, 255, 255]

    out_mask = solid_mask.copy()
    out_mask[(hair_u8 > 0) & rim] = 0
    cnts, _ = cv2.findContours(out_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    largest = max(cnts, key=cv2.contourArea)
    final_mask = np.zeros_like(out_mask)
    cv2.drawContours(final_mask, [largest], -1, 255, thickness=cv2.FILLED)

    # Also re-flood-fill from newly exposed outer white rim so cream/white outer margin tightens evenly around artwork
    return cleaned_rgb, final_mask


def extract_smooth_closed_cutline_path(
    rgba_img: Image.Image,
    canvas_w_mm: float,
    canvas_h_mm: float,
    offset_mm: float,
    close_gap_mm: float = 16.0,
) -> tuple[str, tuple[float, float]]:
    """Extract a single smooth closed outer die-cut SVG <path> (0 inner holes, solid connected border!)."""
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

    k_blur = max(5, int(round(4.5 * px_per_mm)) | 1)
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


def build_master_template_svg(piece_key: str, art_filename: str, w_mm: float, h_mm: float, cutline_d: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{w_mm:g}mm" height="{h_mm:g}mm"
     viewBox="0 0 {w_mm:g} {h_mm:g}">
  <title>YS-08 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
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
    set_paths = get_set_paths(project_root, "YS-08")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    for stale in ("ys08_main_template.svg", "ys08_spoon_template.svg", "ys08_fork_template.svg"):
        sp = master_dir / stale
        if sp.exists():
            sp.unlink()

    p_main = raw_dir / "YS08_02_part_main_board.jpg"
    p_arch = raw_dir / "YS08_03_part_top_arch.jpg"
    p_party = raw_dir / "YS08_04_part_lets_party.jpg"
    p_kitty = raw_dir / "YS08_05_part_floor_standee.jpg"
    for req_p in (p_main, p_arch, p_party, p_kitty):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required YS-08 source part: {req_p}")

    pieces_cfg: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 1. main_board (Full-bleed red polka-dot bow rectangular backdrop)
    # ------------------------------------------------------------------
    main_up = upscale_realesrgan(p_main, project_root)
    main_arr = np.array(main_up)
    mh, mw = main_arr.shape[:2]
    aspect_main = mw / mh  # ~1.251

    trim_w_mm = 2200.0
    trim_h_mm = round((trim_w_mm / aspect_main) / 10.0) * 10.0  # 1760mm
    canvas_w_mm = trim_w_mm + 2.0 * BLEED_MM
    canvas_h_mm = trim_h_mm + 2.0 * BLEED_MM
    tw_px, th_px = mm_to_px(trim_w_mm, DPI), mm_to_px(trim_h_mm, DPI)
    cw_px, ch_px = mm_to_px(canvas_w_mm, DPI), mm_to_px(canvas_h_mm, DPI)
    bx_l = (cw_px - tw_px) // 2
    bx_r = cw_px - tw_px - bx_l
    by_t = (ch_px - th_px) // 2
    by_b = ch_px - th_px - by_t

    trim_resized = np.array(main_up.resize((tw_px, th_px), Image.Resampling.LANCZOS))
    full_bleed = cv2.copyMakeBorder(trim_resized, by_t, by_b, bx_l, bx_r, cv2.BORDER_REFLECT_101)
    art_name = "ys08_main_board_artwork.png"
    tpl_name = "ys08_main_board_template.svg"
    Image.fromarray(full_bleed).save(master_dir / art_name, format="PNG", dpi=(DPI, DPI), optimize=True)
    rect_d = f"M {BLEED_MM:g} {BLEED_MM:g} L {BLEED_MM + trim_w_mm:g} {BLEED_MM:g} L {BLEED_MM + trim_w_mm:g} {BLEED_MM + trim_h_mm:g} L {BLEED_MM:g} {BLEED_MM + trim_h_mm:g} Z"
    (master_dir / tpl_name).write_text(build_master_template_svg("main_board", art_name, canvas_w_mm, canvas_h_mm, rect_d), encoding="utf-8")
    pieces_cfg["main_board"] = {
        "label": "红黑波点蝴蝶结主背景板",
        "short_label": "波点蝴蝶结主背景板",
        "display_dim": f"{int(trim_w_mm//10)}×{int(trim_h_mm//10)}cm",
        "install_mode": "落地支架",
        "template_file": tpl_name,
        "trim_width_mm": float(trim_w_mm),
        "trim_height_mm": float(trim_h_mm),
        "bleed_mm": BLEED_MM,
        "canvas_width_mm": float(canvas_w_mm),
        "canvas_height_mm": float(canvas_h_mm),
        "cutline_layer_id": "cutline_contour",
        "cutline_type": "rectangle",
        "cut_offset_mm": 0.0,
        "stand_note": "背面配 2 组落地加重铁艺支架/T型底座（支持按场地等比定制）",
        "photo_slots": [],
    }
    print(f"[MASTER] main_board             -> {cw_px}x{ch_px}px | trim={trim_w_mm:g}x{trim_h_mm:g}mm")

    # ------------------------------------------------------------------
    # 2, 3, 4. Die-cut pieces (solid connected outer white rim, 0 interior holes!)
    # ------------------------------------------------------------------
    diecut_jobs = [
        # (key, label, short_label, install_mode, src_path, target_max_mm, is_width_driven, offset_mm, close_gap_mm, strip_hairline_px, stand_note)
        (
            "standee_top_arch",
            "顶部 Happy Birthday 蝴蝶结小猫破框异形牌",
            "顶部蝴蝶结小猫牌",
            "泡沫双面胶",
            p_arch,
            1060.0,
            True,
            10.0,
            24.0,
            0,  # Pure clean artwork with bold black strokes; no thin simulated hairline to strip
            "背面厚泡沫双面胶/纳米胶破框粘贴于主板顶边",
        ),
        (
            "standee_lets_party",
            "左侧 Let's party 连体异形字牌",
            "Let's party 字牌",
            "泡沫双面胶",
            p_party,
            720.0,
            True,
            8.0,
            20.0,
            24,  # Strip outermost thin black simulated cutline around cream rim
            "背面厚泡沫双面胶/纳米胶粘贴于主板左侧边",
        ),
        (
            "standee_floor_kitty",
            "头顶小熊红裙小猫前景落地立牌",
            "头顶小熊红裙小猫",
            "三角支架",
            p_kitty,
            1040.0,
            False,
            8.0,
            18.0,
            22,  # Strip outermost thin black simulated cutline around cream rim
            "背面配双槽落地 KT 板三角支架",
        ),
    ]

    for key, label, short_label, install_mode, src_p, target_mm, width_driven, offset_mm, close_gap_mm, strip_px, stand_note in diecut_jobs:
        up_im = upscale_realesrgan(src_p, project_root)
        arr = np.array(up_im)
        fg = extract_border_flood_mask(arr, white_min=238, sat_max=16)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outer = max(cnts, key=cv2.contourArea)
        solid = np.zeros_like(fg)
        cv2.drawContours(solid, [outer], -1, 255, thickness=cv2.FILLED)

        if strip_px > 0:
            arr, clean_mask = strip_simulated_outer_hairline(arr, solid, strip_px=strip_px)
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

        margin_each = offset_mm + 10.0
        if width_driven:
            art_w_mm = target_mm - 2.0 * margin_each
            art_h_mm = art_w_mm / ratio
            trim_w_mm = target_mm
            trim_h_mm = math.ceil((art_h_mm + 2.0 * margin_each) / 20.0) * 20.0
        else:
            art_h_mm = target_mm - 2.0 * margin_each
            art_w_mm = art_h_mm * ratio
            trim_h_mm = target_mm
            trim_w_mm = math.ceil((art_w_mm + 2.0 * margin_each) / 20.0) * 20.0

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

        art_name = f"ys08_{key}_artwork.png"
        tpl_name = f"ys08_{key}_template.svg"
        flat_rgb.save(master_dir / art_name, format="PNG", dpi=(DPI, DPI), optimize=True)
        (master_dir / tpl_name).write_text(build_master_template_svg(key, art_name, canvas_w_mm, canvas_h_mm, cut_d), encoding="utf-8")
        pieces_cfg[key] = {
            "label": label,
            "short_label": short_label,
            "display_dim": f"{int(trim_w_mm//10)}×{int(trim_h_mm//10)}cm",
            "install_mode": install_mode,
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

    cfg_path = project_root / "config" / "ys08_defaults.json"
    cfg = {
        "set_id": "YS-08",
        "set_name": "红黑蝴蝶结小猫",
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
    print(f"[DONE] YS-08 4-piece masters & config written -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
