#!/usr/bin/env python3
"""
generate_ys05_masters.py - Native 100 DPI Vector + Hand-Drawn Master Generator for YS-05
(红线派对周岁板 · Minimalist Korean Red-Line Wavy 1st Birthday Photo Board).

Generates production assets strictly inside sets/YS-05/02_master/ and updates
config/ys05_defaults.json:
  - main_board: 1500x2100 mm trim (1520x2120 mm with 10mm bleed -> 5984x8346 px @ 100 DPI)
    * Warm matte gallery-white background (#FAF9F7)
    * Organic hand-drawn bear-ear wavy red outline frame (#D6261E)
    * Arched playful bold red PARTY lettering (DynaPuff-Bold.ttf, SIL OFL 1.1)
    * Clean blank center zone for dynamic age numeral ('1' by default, customizable via build_order.py)
    * Soft-feathered circular portrait punch-hole (cx=760, cy=1370, r=175 mm) with tilted
      red-and-white diagonal-striped birthday party hat + fluffy cotton pom-pom layered cleanly ON TOP
    * Standalone 1:1 pure vector rectangular cutline (0 bitmaps, 1 closed path, #FF00FF, 0.25pt)
"""

from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

from common import get_project_root, get_set_paths, mm_to_px

DPI = 100
TRIM_W_MM = 1500.0
TRIM_H_MM = 2100.0
BLEED_MM = 10.0
CANVAS_W_MM = TRIM_W_MM + 2.0 * BLEED_MM  # 1520.0
CANVAS_H_MM = TRIM_H_MM + 2.0 * BLEED_MM  # 2120.0

SLOT_CX_MM = 760.0
SLOT_CY_MM = 1370.0
SLOT_R_MM = 184.0

RED_HEX = "#D6261E"
PAPER_HEX = "#FAF9F7"


def encode_font_data_uri(font_path: Path) -> str:
    b64 = base64.b64encode(font_path.read_bytes()).decode("ascii")
    return f"data:font/ttf;base64,{b64}"


def build_base_board_svg(dynapuff_uri: str) -> str:
    """
    Build the full-bleed 1520x2120mm vector SVG for the base artwork (without the party hat,
    which is rendered on a separate RGBA overlay layer so the circular photo window can be
    punched cleanly with a feathered edge and the hat sits crisply ON TOP of the baby portrait).
    """
    # Organic hand-drawn wavy bear-ear border path (clockwise, faithful to ref_01.jpg)
    # Coordinates in mm on 1520x2120 canvas (trim x=10..1510, y=10..2110)
    wavy_frame_d = (
        "M 142 204 "
        # Top-left playful bear-ear bump with tiny left pinch
        "C 116 188, 120 158, 134 134 "
        "C 158 92, 214 74, 276 82 "
        "C 346 92, 398 136, 488 154 "
        # Top gentle wave across to right bear ear
        "C 624 182, 876 184, 1034 152 "
        "C 1122 134, 1176 90, 1252 82 "
        "C 1332 74, 1386 110, 1396 174 "
        # Right edge flowing organic S-waves down to bottom-right
        "C 1408 254, 1358 324, 1348 412 "
        "C 1332 532, 1392 624, 1398 746 "
        "C 1404 872, 1346 980, 1356 1112 "
        "C 1368 1250, 1416 1346, 1406 1478 "
        "C 1394 1612, 1340 1708, 1354 1828 "
        "C 1364 1906, 1336 1960, 1266 1962 "
        # Bottom gentle organic wave right-to-left
        "C 1152 1966, 1044 1908, 912 1914 "
        "C 772 1920, 666 1970, 526 1958 "
        "C 386 1946, 286 1900, 192 1922 "
        "C 140 1934, 114 1904, 124 1846 "
        # Left edge flowing organic S-waves back up to top-left bear ear
        "C 138 1762, 196 1682, 192 1568 "
        "C 188 1442, 128 1340, 128 1212 "
        "C 128 1080, 186 988, 188 858 "
        "C 190 730, 134 628, 132 504 "
        "C 130 388, 174 308, 142 204 Z"
    )

    # Arched individual letters for "PARTY" (tight, punchy hand-drawn curve faithful to ref_01.jpg)
    party_letters = [
        ("P", 422, 492, -13.0),
        ("A", 586, 456, -6.0),
        ("R", 760, 444, 0.0),
        ("T", 934, 456, 6.5),
        ("Y", 1098, 494, 13.5),
    ]
    party_svg = "\n".join(
        f'  <text x="{lx}" y="{ly}" transform="rotate({rot} {lx} {ly})" '
        f'text-anchor="middle" dominant-baseline="central" '
        f'font-family="YS05DynaPuff, sans-serif" font-size="198" font-weight="700" '
        f'fill="{RED_HEX}" stroke="{RED_HEX}" stroke-width="6.0" stroke-linejoin="round" '
        f'paint-order="stroke fill">{ch}</text>'
        for ch, lx, ly, rot in party_letters
    )

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{CANVAS_W_MM:g}mm" height="{CANVAS_H_MM:g}mm"
     viewBox="0 0 {CANVAS_W_MM:g} {CANVAS_H_MM:g}">
  <defs>
    <style>
      @font-face {{
        font-family: 'YS05DynaPuff';
        src: url('{dynapuff_uri}') format('truetype');
        font-weight: 700;
        font-style: normal;
      }}
    </style>
  </defs>
  <!-- Pure warm matte gallery-white KT board ground -->
  <rect x="0" y="0" width="{CANVAS_W_MM:g}" height="{CANVAS_H_MM:g}" fill="{PAPER_HEX}"/>

  <!-- Organic hand-drawn red bear-ear wavy outline frame -->
  <path d="{wavy_frame_d}"
        fill="none"
        stroke="{RED_HEX}"
        stroke-width="25"
        stroke-linecap="round"
        stroke-linejoin="round"/>

  <!-- Curved playful bold red PARTY header -->
{party_svg}
</svg>
"""


def build_party_hat_overlay_svg() -> str:
    """
    Render ONLY the charming tilted red-and-white diagonal-striped birthday party hat
    with fluffy white pom-pom + subtle soft drop shadow on a transparent 1520x2120mm canvas,
    positioned cleanly on the upper-left crown of the circular baby portrait slot.
    """
    # Anchor hat base snugly on the upper-left curve of the baby's head inside portrait circle
    hat_cx = 674.0
    hat_cy = 1266.0
    hat_rot = -36.0
    hat_scale = 0.86

    # Local hat coordinates (origin at center of hat brim, y negative goes up to tip):
    # Cone width ~148mm at base, height ~185mm to tip
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{CANVAS_W_MM:g}mm" height="{CANVAS_H_MM:g}mm"
     viewBox="0 0 {CANVAS_W_MM:g} {CANVAS_H_MM:g}">
  <defs>
    <clipPath id="hat_cone_clip">
      <path d="M -72 8 C -24 22, 24 22, 72 8 L 6 -174 C 3 -182, -3 -182, -6 -174 Z"/>
    </clipPath>
    <filter id="hat_soft_shadow" x="-30%" y="-30%" width="160%" height="160%">
      <feDropShadow dx="3" dy="6" stdDeviation="6" flood-color="#5A302A" flood-opacity="0.22"/>
    </filter>
  </defs>

  <g transform="translate({hat_cx:g}, {hat_cy:g}) rotate({hat_rot:g}) scale({hat_scale:g})" filter="url(#hat_soft_shadow)">
    <!-- White cone base -->
    <path d="M -72 8 C -24 22, 24 22, 72 8 L 6 -174 C 3 -182, -3 -182, -6 -174 Z"
          fill="#FFFFFF"/>

    <!-- Playful red diagonal candy stripes clipped inside cone -->
    <g clip-path="url(#hat_cone_clip)">
      <path d="M -110 -12 L 110 -78" stroke="{RED_HEX}" stroke-width="18" stroke-linecap="round"/>
      <path d="M -110 -58 L 110 -124" stroke="{RED_HEX}" stroke-width="18" stroke-linecap="round"/>
      <path d="M -110 -104 L 110 -170" stroke="{RED_HEX}" stroke-width="18" stroke-linecap="round"/>
      <path d="M -110 34 L 110 -32" stroke="{RED_HEX}" stroke-width="18" stroke-linecap="round"/>
      <!-- Soft inner shading on right slope of cone for tactile paper realism -->
      <path d="M 10 -180 L 76 14 L 42 18 L 2 -180 Z" fill="#8C1A14" fill-opacity="0.10"/>
    </g>

    <!-- Crisp subtle red outline around cone -->
    <path d="M -72 8 C -24 22, 24 22, 72 8 L 6 -174 C 3 -182, -3 -182, -6 -174 Z"
          fill="none" stroke="{RED_HEX}" stroke-width="5.2" stroke-linejoin="round"/>

    <!-- Cute scalloped white trim ruffle along brim -->
    <g fill="#FFFFFF" stroke="#E5DDD8" stroke-width="2.5">
      <circle cx="-58" cy="12" r="10.5"/>
      <circle cx="-39" cy="17" r="11"/>
      <circle cx="-19" cy="20" r="11.5"/>
      <circle cx="0" cy="21" r="11.5"/>
      <circle cx="19" cy="20" r="11.5"/>
      <circle cx="39" cy="17" r="11"/>
      <circle cx="58" cy="12" r="10.5"/>
    </g>

    <!-- Fluffy white cotton pom-pom on top tip -->
    <g transform="translate(0, -184)">
      <circle cx="-10" cy="4" r="15" fill="#F4F0EC"/>
      <circle cx="11" cy="3" r="15" fill="#F2EEEA"/>
      <circle cx="-8" cy="-10" r="14.5" fill="#FAF8F6"/>
      <circle cx="9" cy="-9" r="14.5" fill="#F7F4F1"/>
      <circle cx="0" cy="-2" r="17.5" fill="#FFFFFF"/>
      <circle cx="-3" cy="-5" r="10" fill="#FFFFFF"/>
    </g>
  </g>
</svg>
"""


def render_svg_to_rgba_playwright(page, svg_text: str, target_w_px: int, target_h_px: int, transparent_bg: bool) -> Image.Image:
    bg_css = "transparent" if transparent_bg else PAPER_HEX
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        f"@page {{ size: {CANVAS_W_MM:g}mm {CANVAS_H_MM:g}mm; margin: 0; }}"
        f"html, body {{ margin: 0; padding: 0; width: {CANVAS_W_MM:g}mm; height: {CANVAS_H_MM:g}mm; overflow: hidden; background: {bg_css}; }}"
        f"svg {{ display: block; width: {CANVAS_W_MM:g}mm; height: {CANVAS_H_MM:g}mm; }}"
        "</style></head><body>"
        f"{svg_text}"
        "</body></html>"
    )
    page.set_content(html, wait_until="load")
    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
    pdf_bytes = page.pdf(
        width=f"{CANVAS_W_MM:g}mm",
        height=f"{CANVAS_H_MM:g}mm",
        margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
        print_background=not transparent_bg,
    )
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pg = doc[0]
    sx = target_w_px / pg.rect.width
    sy = target_h_px / pg.rect.height
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sx, sy), alpha=True)
    img = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
    doc.close()
    if img.size != (target_w_px, target_h_px):
        img = img.resize((target_w_px, target_h_px), Image.Resampling.LANCZOS)
    return img


def build_master_template_svg(art_filename: str) -> str:
    # Exact 1:1 trim rectangle cutline at (10, 10) -> (1510, 2110)
    x0, y0 = BLEED_MM, BLEED_MM
    x1, y1 = BLEED_MM + TRIM_W_MM, BLEED_MM + TRIM_H_MM
    rect_path_d = f"M {x0:g} {y0:g} L {x1:g} {y0:g} L {x1:g} {y1:g} L {x0:g} {y1:g} Z"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{CANVAS_W_MM:g}mm" height="{CANVAS_H_MM:g}mm"
     viewBox="0 0 {CANVAS_W_MM:g} {CANVAS_H_MM:g}">
  <title>YS-05 main_board Master Template ({TRIM_W_MM:g}x{TRIM_H_MM:g}mm + {BLEED_MM:g}mm bleed)</title>
  <g id="artwork_layer">
    <image id="master_artwork_image"
           href="{art_filename}"
           xlink:href="{art_filename}"
           x="0" y="0"
           width="{CANVAS_W_MM:g}" height="{CANVAS_H_MM:g}"
           preserveAspectRatio="none"/>
  </g>
  <g id="cutline_contour" fill="none" stroke="#FF00FF" stroke-width="0.25pt">
    <path id="cutline_path" d="{rect_path_d}"/>
  </g>
</svg>
"""


def main() -> int:
    project_root = get_project_root()
    set_paths = get_set_paths(project_root, "YS-05")
    master_dir = set_paths["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)

    fonts_dir = project_root / "assets" / "fonts"
    dynapuff_path = fonts_dir / "DynaPuff-Bold.ttf"
    if not dynapuff_path.exists():
        raise FileNotFoundError(f"Required commercial font missing: {dynapuff_path}")
    dynapuff_uri = encode_font_data_uri(dynapuff_path)

    target_w_px = mm_to_px(CANVAS_W_MM, DPI)
    target_h_px = mm_to_px(CANVAS_H_MM, DPI)
    print(f"[YS-05] Rendering native 100 DPI master ({target_w_px}x{target_h_px} px) ...")

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        base_rgba = render_svg_to_rgba_playwright(
            page, build_base_board_svg(dynapuff_uri), target_w_px, target_h_px, transparent_bg=False
        )
        hat_rgba = render_svg_to_rgba_playwright(
            page, build_party_hat_overlay_svg(), target_w_px, target_h_px, transparent_bg=True
        )
        browser.close()

    # Punch soft-feathered circular portrait window out of base_rgba so baby photo composites
    # cleanly BEHIND the master layer, then composite the crisp party hat RIGHT ON TOP!
    cx_px = SLOT_CX_MM / 25.4 * DPI
    cy_px = SLOT_CY_MM / 25.4 * DPI
    r_px = SLOT_R_MM / 25.4 * DPI
    feather_px = 14.0 / 25.4 * DPI  # ~55 px soft vignette edge so baby studio photo blends seamlessly

    yy, xx = np.ogrid[:target_h_px, :target_w_px]
    dist = np.sqrt((xx - cx_px) ** 2 + (yy - cy_px) ** 2)
    # Alpha = 0 inside (r - feather), ramps smoothly 0->255 across [r - feather, r], 255 outside r
    alpha_f = np.clip((dist - (r_px - feather_px)) / max(1.0, feather_px), 0.0, 1.0)
    # Smoothstep curve for natural dreamy circular edge
    alpha_f = alpha_f * alpha_f * (3.0 - 2.0 * alpha_f)
    alpha_u8 = np.round(alpha_f * 255.0).astype(np.uint8)

    base_arr = np.array(base_rgba)
    base_arr[:, :, 3] = alpha_u8
    punched_rgba = Image.fromarray(base_arr, mode="RGBA")
    punched_rgba.alpha_composite(hat_rgba, (0, 0))

    art_filename = "ys05_main_board_artwork.png"
    art_path = master_dir / art_filename
    punched_rgba.save(art_path, format="PNG", dpi=(DPI, DPI), optimize=True)

    tpl_filename = "ys05_main_template.svg"
    tpl_path = master_dir / tpl_filename
    tpl_path.write_text(build_master_template_svg(art_filename), encoding="utf-8")

    # Remove stale placeholder templates from new_set.py if any
    for stale_name in ("ys05_spoon_template.svg", "ys05_fork_template.svg"):
        stale_p = master_dir / stale_name
        if stale_p.exists():
            stale_p.unlink()

    # Write clean config/ys05_defaults.json
    cfg_path = project_root / "config" / "ys05_defaults.json"
    cfg = {
        "set_id": "YS-05",
        "set_name": "红线派对周岁板",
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
            "nickname_font_family": "YS05DynaPuffFont",
            "fallback_font_stack": "'ResourceHanRoundedCN-Bold', 'Microsoft YaHei', sans-serif",
            "default_nickname": "",
            "default_subtitle": "",
            "base_font_size_mm": 430.0,
            "max_chars_before_shrink": 2,
        },
        "pieces": {
            "main_board": {
                "label": "红线波浪周岁主背景板（1照片位+动态岁数）",
                "template_file": tpl_filename,
                "trim_width_mm": TRIM_W_MM,
                "trim_height_mm": TRIM_H_MM,
                "bleed_mm": BLEED_MM,
                "canvas_width_mm": CANVAS_W_MM,
                "canvas_height_mm": CANVAS_H_MM,
                "cutline_layer_id": "cutline_contour",
                "cutline_type": "rectangle",
                "cut_offset_mm": 0.0,
                "photo_slots": [
                    {
                        "id": "slot_01",
                        "image_id": "img_slot_01",
                        "clip_id": "clip_slot_01",
                        "order": 1,
                        "shape": "circle",
                        "overlay_on_top": False,
                        "label": "Baby Portrait",
                        "cx_mm": SLOT_CX_MM,
                        "cy_mm": SLOT_CY_MM,
                        "r_mm": SLOT_R_MM,
                    }
                ],
                "dynamic_texts": [
                    {
                        "field": "age",
                        "element_id": "age_text",
                        "default_value": "1",
                        "color": RED_HEX,
                        "font_file": "DynaPuff-Bold.ttf",
                        "font_family": "YS05DynaPuffFont",
                        "base_font_size_mm": 430.0,
                        "letter_spacing_ratio": 0.02,
                        "box_mm": {
                            "x": 460.0,
                            "y": 655.0,
                            "w": 600.0,
                            "h": 465.0,
                        },
                    }
                ],
            }
        },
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

    print(f"[DONE] Saved YS-05 master artwork -> {art_path} ({art_path.stat().st_size/1024/1024:.2f} MB)")
    print(f"[DONE] Saved YS-05 master template -> {tpl_path}")
    print(f"[DONE] Updated config -> {cfg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
