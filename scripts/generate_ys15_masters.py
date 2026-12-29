#!/usr/bin/env python3
"""
generate_ys15_masters.py - Zero-AI-Quota 2-Piece 100 DPI Print Master & Cutline Builder
for YS-15 (奶油红白苹果生日宴 · Cream & Burgundy Apple 2-Piece Fixed Set, ¥39).

Reads the 2 individual part images archived in sets/YS-15/00_raw_ingest/:
  1. YS15_02_part_apple_board.jpg   -> main_board (1300x1440mm burgundy-rimmed cream 'Happy Birthday' apple backdrop,
     outer simulated grey hairline cleanly stripped; smooth closed outer contour incl. leaf & stem cleft; 0 interior holes)
  2. YS15_03_part_welcome_board.jpg -> main_welcome_board (960x2080mm wavy burgundy-border vertical welcome board with
     top apple breakout '欢迎来到 生日宴 / Happy Birthday'; outer grey hairline stripped; smooth closed contour; 0 interior holes)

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
        with tempfile.TemporaryDirectory(prefix="ys15_esr_") as td:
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


def pad_white(rgb_arr: np.ndarray, pad: int = 40) -> np.ndarray:
    return cv2.copyMakeBorder(rgb_arr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def extract_border_flood_mask(rgb_arr: np.ndarray, white_min: int = 240, sat_max: int = 12) -> np.ndarray:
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
    rgb_arr: np.ndarray, solid_mask: np.ndarray, strip_px: int = 20, max_chroma: int = 34
) -> tuple[np.ndarray, np.ndarray]:
    """Surgically erase thin neutral-grey simulated die-cut hairline strictly along outermost rim."""
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner = cv2.erode(solid_mask, k_erode, iterations=1)
    rim = cv2.subtract(solid_mask, inner) > 0

    r, g, b = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = rgb_arr.max(axis=2).astype(np.int16) - rgb_arr.min(axis=2).astype(np.int16)
    is_hairline = rim & (luma < 242) & (chroma <= max_chroma)
    hair_u8 = cv2.dilate(is_hairline.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)

    cleaned_rgb = rgb_arr.copy()
    cleaned_rgb[(hair_u8 > 0) & rim] = [255, 255, 255]

    fg2 = extract_border_flood_mask(cleaned_rgb, white_min=238, sat_max=14)
    cnts, _ = cv2.findContours(fg2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    largest = max(cnts, key=cv2.contourArea)
    final_mask = np.zeros_like(fg2)
    cv2.drawContours(final_mask, [largest], -1, 255, thickness=cv2.FILLED)
    return cleaned_rgb, final_mask


def extract_smooth_closed_cutline_path(
    rgba_img: Image.Image,
    canvas_w_mm: float,
    canvas_h_mm: float,
    offset_mm: float = 8.0,
    close_gap_mm: float = 20.0,
) -> tuple[str, tuple[float, float]]:
    """Extract a single smooth closed outer die-cut SVG <path> (0 interior holes)."""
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

    k_blur = max(5, int(round(4.0 * px_per_mm)) | 1)
    blurred = cv2.GaussianBlur(dilated, (k_blur, k_blur), 0)
    _, smooth_mask = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    cnts, _ = cv2.findContours(smooth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = max(cnts, key=cv2.contourArea)

    peri = cv2.arcLength(outer, True)
    eps = max(1.4, peri * 0.00085)
    approx = cv2.approxPolyDP(outer, eps, True).reshape(-1, 2).astype(np.float64)

    pts_mm = np.zeros_like(approx)
    pts_mm[:, 0] = np.clip(approx[:, 0] / px_per_mm, BLEED_MM + 0.5, canvas_w_mm - BLEED_MM - 0.5)
    pts_mm[:, 1] = np.clip(approx[:, 1] / px_per_mm, BLEED_MM + 0.5, canvas_h_mm - BLEED_MM - 0.5)

    bw_mm = round(float(pts_mm[:, 0].max() - pts_mm[:, 0].min()), 1)
    bh_mm = round(float(pts_mm[:, 1].max() - pts_mm[:, 1].min()), 1)

    n = len(pts_mm)
    segs: list[str] = [f"M {pts_mm[0, 0]:.2f} {pts_mm[0, 1]:.2f}"]
    tension = 0.21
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
            max_d = min(seg_len * 0.34, 15.0)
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
  <title>YS-15 {piece_key} Master Template ({w_mm:g}x{h_mm:g}mm)</title>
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
    set_paths = get_set_paths(project_root, "YS-15")
    raw_dir = set_paths["raw_dir"]
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    for stale in ("ys15_main_template.svg", "ys15_spoon_template.svg", "ys15_fork_template.svg"):
        sp = master_dir / stale
        if sp.exists():
            sp.unlink()

    jobs = [
        {
            "key": "main_board",
            "label": "左·红边奶油苹果 Happy Birthday 主板",
            "short_label": "红边奶油苹果主板",
            "install_mode": "落地支架",
            "src": raw_dir / "YS15_02_part_apple_board.jpg",
            "trim_w_mm": 1300.0,
            "trim_h_mm": 1440.0,
            "offset_mm": 8.0,
            "strip_px": 22,
            "close_gap_mm": 22.0,
            "stand_note": "背面配落地加重支架/T型底座（苹果叶蒂凹口顺滑包边、画面内部绝不掏空）",
        },
        {
            "key": "main_welcome_board",
            "label": "右·顶部苹果破框波浪边「欢迎来到 生日宴」竖版迎宾主板",
            "short_label": "苹果破框波浪迎宾板",
            "install_mode": "落地支架",
            "src": raw_dir / "YS15_03_part_welcome_board.jpg",
            "trim_w_mm": 960.0,
            "trim_h_mm": 2080.0,
            "offset_mm": 7.0,
            "strip_px": 18,
            "close_gap_mm": 20.0,
            "stand_note": "背面配落地加重支架/T型底座（顶部苹果破框与四周波浪边顺滑闭合、画面内部不掏空）",
        },
    ]

    for job in jobs:
        if not job["src"].exists():
            raise FileNotFoundError(f"Missing required YS-15 source: {job['src']}")

    pieces_cfg: dict[str, dict] = {}
    for job in jobs:
        key = job["key"]
        up_im = upscale_realesrgan(job["src"], project_root, model="realesrgan-x4plus-anime")
        arr = pad_white(np.array(up_im), pad=40)
        fg = extract_border_flood_mask(arr, white_min=240, sat_max=12)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        solid = np.zeros_like(fg)
        cv2.drawContours(solid, [max(cnts, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)

        arr, clean_mask = strip_simulated_outer_hairline(arr, solid, strip_px=job["strip_px"], max_chroma=34)

        ys, xs = np.where(clean_mask > 0)
        x0, x1 = max(0, int(xs.min()) - 4), min(arr.shape[1], int(xs.max()) + 4)
        y0, y1 = max(0, int(ys.min()) - 4), min(arr.shape[0], int(ys.max()) + 4)
        sub_rgb = arr[y0:y1, x0:x1]
        sub_a = cv2.GaussianBlur(clean_mask[y0:y1, x0:x1], (3, 3), 0)
        piece_rgba = Image.fromarray(np.dstack([sub_rgb, sub_a]), mode="RGBA")
        ratio = piece_rgba.size[0] / piece_rgba.size[1]

        tw_mm, th_mm = float(job["trim_w_mm"]), float(job["trim_h_mm"])
        cw_mm, ch_mm = tw_mm + 2.0 * BLEED_MM, th_mm + 2.0 * BLEED_MM
        off_mm = float(job["offset_mm"])
        safe_pad = off_mm + 8.0
        avail_w, avail_h = tw_mm - 2.0 * safe_pad, th_mm - 2.0 * safe_pad
        if avail_w / avail_h >= ratio:
            ah_mm = avail_h
            aw_mm = ah_mm * ratio
        else:
            aw_mm = avail_w
            ah_mm = aw_mm / ratio

        cw_px, ch_px = mm_to_px(cw_mm, DPI), mm_to_px(ch_mm, DPI)
        aw_px, ah_px = mm_to_px(aw_mm, DPI), mm_to_px(ah_mm, DPI)
        canv = Image.new("RGBA", (cw_px, ch_px), (255, 255, 255, 0))
        canv.alpha_composite(
            piece_rgba.resize((aw_px, ah_px), Image.Resampling.LANCZOS),
            ((cw_px - aw_px) // 2, (ch_px - ah_px) // 2),
        )

        cut_d, (cut_bw, cut_bh) = extract_smooth_closed_cutline_path(
            canv, cw_mm, ch_mm, offset_mm=off_mm, close_gap_mm=job["close_gap_mm"]
        )
        flat = Image.new("RGB", (cw_px, ch_px), (255, 255, 255))
        flat.paste(canv, (0, 0), canv)

        art_name = f"ys15_{key}_artwork.png"
        tpl_name = f"ys15_{key}_template.svg"
        flat.save(master_dir / art_name, format="PNG", dpi=(DPI, DPI), optimize=True)
        (master_dir / tpl_name).write_text(
            build_master_template_svg(key, art_name, cw_mm, ch_mm, cut_d), encoding="utf-8"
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
            "cut_offset_mm": off_mm,
            "artwork_placed_mm": [round(aw_mm, 2), round(ah_mm, 2)],
            "cutline_outer_bbox_mm": [cut_bw, cut_bh],
            "stand_note": job["stand_note"],
            "photo_slots": [],
        }
        print(f"[MASTER] {key:22s} -> {cw_px}x{ch_px}px | trim={tw_mm:g}x{th_mm:g}mm | diecut={cut_bw}x{cut_bh}mm")

    cfg_path = project_root / "config" / "ys15_defaults.json"
    cfg = {
        "set_id": "YS-15",
        "set_name": "奶油红白苹果生日宴",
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
                "title": "三、交付内容边界与现场摆位参考",
                "bullets": [
                    "交付内容边界：本套电子设计稿交付【仅含 2 块 KT 板高清印刷稿 + 1:1 异形闭合矢量刀线】（左·红边奶油苹果 Happy Birthday 主板 + 右·顶部苹果破框波浪边「欢迎来到 生日宴 / Happy Birthday」竖版迎宾主板）。实景效果图中的奶油垂感布幔与红丝带、绿植枝叶、红白及波波气球、甜品圆桌与礼盒均为现场氛围搭配参考，不含于本电子设计稿交付范围内。",
                    "顺滑闭合刀线工艺：两块板件均按外轮廓顺滑白边裁切，苹果叶蒂凹口与波浪外边平滑包边、画面内部绝不掏空，保证 5mm–8mm KT 板挺括耐用不易折断。",
                    "现场摆位建议：左置红边奶油苹果主板、右置苹果破框波浪迎宾竖板，两板均配落地加重支架立稳，中间可自由搭配甜品圆桌、礼盒或红白气球链还原法式奶油质感。",
                ],
            }
        ],
        "showcase": {
            "width_px": 1080,
            "height_px": 1440,
            "aspect_ratio": "3:4",
            "background_hex": "#FAF4EC",
            "hide_fixed_dimensions": True,
            "dual_main_keys": ["main_board", "main_welcome_board"],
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
    print(f"[DONE] YS-15 2-piece masters & config written -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
