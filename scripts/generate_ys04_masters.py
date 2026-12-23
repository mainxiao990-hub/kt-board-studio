#!/usr/bin/env python3
"""
generate_ys04_masters.py - Full-bleed high-impact 100 DPI RGB master generator for YS-04
("今日头条活页手账本" · 3-piece text-custom birthday set).

Matched closely to reference poster density, stroke weight, color vibrancy, and punch-hole span:
  - Left page: edge-to-edge giant bouncy HAPPY / BIRTHDAY / TO / YOU + hand-drawn strawberry & apple
  - Right page: bold newspaper brush typography 让我们 / 祝福 / 这位 / [dynamic recipient] / 生日快乐
    + tall vertical 全场唯一 | 真·寿星 + hand-drawn vintage candle & 2-tier cake sketches
  - Binder rings: 7 chunky glossy-satin 3D cylindrical rings (Yellow/Blue/Pink cycle) with 7 closed 1:1 cutlines
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from PIL import Image
from playwright.sync_api import sync_playwright

from common import (
    get_project_root,
    get_set_paths,
    load_sku_defaults,
    mm_to_px,
)

# 7 punch holes spanning from top of HAPPY down to bottom of 生日快乐 (210mm pitch)
HOLE_Y_MM = [485.0, 695.0, 905.0, 1115.0, 1325.0, 1535.0, 1745.0]
HOLE_RADIUS_MM = 29.0

# Vibrant saturated 3D binder ring palette matching reference photo (Yellow, Blue, Pink, Yellow, Blue, Pink, Yellow)
RING_PALETTE = [
    ("#FFE885", "#F8CE3B", "#DFA917", "#B58109"),  # 1 Yellow
    ("#7BB2FF", "#3472E8", "#1F50B8", "#153988"),  # 2 Blue
    ("#FF93C4", "#E84B92", "#BE296D", "#921B51"),  # 3 Pink
    ("#FFE885", "#F8CE3B", "#DFA917", "#B58109"),  # 4 Yellow
    ("#7BB2FF", "#3472E8", "#1F50B8", "#153988"),  # 5 Blue
    ("#FF93C4", "#E84B92", "#BE296D", "#921B51"),  # 6 Pink
    ("#FFE885", "#F8CE3B", "#DFA917", "#B58109"),  # 7 Yellow
]


def build_ofl_fonts_css(fonts_dir: Path) -> str:
    font_specs = [
        ("YS04DynaPuff", "DynaPuff-Bold.ttf"),
        ("YS04KuaiLe", "ZCOOLKuaiLe-Regular.ttf"),
        ("YS04Brush", "MaShanZheng-Regular.ttf"),
        ("YS04Lilita", "LilitaOne-Regular.ttf"),
        ("YS04Pacifico", "Pacifico-Regular.ttf"),
        ("YS04Rounded", "ResourceHanRoundedCN-Bold.ttf"),
    ]
    blocks = []
    for fam, fname in font_specs:
        fpath = fonts_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Required SIL OFL font missing in assets/fonts/: {fpath}")
        b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
        blocks.append(
            f"@font-face {{\n"
            f"  font-family: '{fam}';\n"
            f"  src: url('data:font/ttf;base64,{b64}') format('truetype');\n"
            f"  font-weight: 100 900;\n"
            f"  font-style: normal;\n"
            f"}}\n"
        )
    return "\n".join(blocks)


def load_doodle_data_uri(doodles_dir: Path, filename: str) -> str:
    p = doodles_dir / filename
    if not p.exists():
        raise FileNotFoundError(f"Hand-drawn doodle asset missing: {p}")
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def punch_holes_svg(x_mm: float) -> str:
    elems = []
    for idx, hy in enumerate(HOLE_Y_MM, start=1):
        elems.append(
            f"<g id='hole_{idx:02d}'>"
            f"  <circle cx='{x_mm:.1f}' cy='{hy:.1f}' r='{HOLE_RADIUS_MM:.1f}' fill='#222222'/>"
            f"  <circle cx='{x_mm:.1f}' cy='{hy + 2.0:.1f}' r='{HOLE_RADIUS_MM - 2.4:.1f}' fill='#2C2C2C'/>"
            f"  <path d='M {x_mm - 23:.1f} {hy - 3:.1f} A 25 25 0 0 1 {x_mm + 23:.1f} {hy - 3:.1f}' "
            f"        fill='none' stroke='#101010' stroke-width='5.2' stroke-linecap='round' opacity='0.80'/>"
            f"</g>"
        )
    return "\n".join(elems)


def bouncy_word_svg(
    letters: list[tuple[str, float, float, float, float]],
    color: str,
    font_family: str = "YS04DynaPuff",
    stroke_w: float = 0.0,
) -> str:
    out = []
    stroke_attr = (
        f" stroke='{color}' stroke-width='{stroke_w:.1f}' stroke-linejoin='round' paint-order='stroke fill'"
        if stroke_w > 0
        else ""
    )
    for ch, x, y, fs, rot in letters:
        out.append(
            f"<text x='{x:.1f}' y='{y:.1f}' text-anchor='middle' dominant-baseline='central' "
            f"font-family='{font_family}' font-weight='700' font-size='{fs:.1f}' fill='{color}'{stroke_attr} "
            f"transform='rotate({rot:.1f} {x:.1f} {y:.1f})'>{ch}</text>"
        )
    return "\n".join(out)


def build_left_page_svg(fonts_css: str, doodles_dir: Path) -> str:
    w_mm, h_mm = 1020.0, 2020.0
    holes = punch_holes_svg(936.0)

    straw_uri = load_doodle_data_uri(doodles_dir, "doodle_strawberry.png")
    apple_uri = load_doodle_data_uri(doodles_dir, "doodle_apple.png")

    # FULL-BLEED GIANT edge-to-edge bouncy poster typography (~90% page width, tight energetic rhythm!)
    happy_letters = bouncy_word_svg(
        [
            ("H", 138, 636, 268, -6.5),
            ("A", 304, 618, 268, 4.5),
            ("P", 472, 630, 270, -3.5),
            ("P", 630, 620, 270, 5.0),
            ("Y", 790, 632, 272, -5.5),
        ],
        color="#1A1918",
        stroke_w=9.5,
    )
    birthday_letters = bouncy_word_svg(
        [
            ("B", 84, 922, 178, -5.0),
            ("I", 178, 938, 176, 4.0),
            ("R", 268, 916, 178, -4.0),
            ("T", 372, 936, 176, 5.0),
            ("H", 482, 916, 178, -3.5),
            ("D", 598, 932, 178, 4.5),
            ("A", 712, 914, 178, -4.5),
            ("Y", 814, 926, 182, 6.0),
        ],
        color="#E04E91",
        stroke_w=6.2,
    )
    to_letters = bouncy_word_svg(
        [
            ("T", 342, 1244, 336, -6.0),
            ("O", 554, 1236, 336, 6.5),
        ],
        color="#F07B2D",
        stroke_w=9.5,
    )
    you_letters = bouncy_word_svg(
        [
            ("Y", 224, 1590, 342, -7.0),
            ("O", 456, 1574, 342, 4.5),
            ("U", 696, 1588, 342, -4.5),
        ],
        color="#2050B3",
        stroke_w=9.5,
    )

    return f"""<?xml version="1.0" encoding="utf-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.0f}mm" height="{h_mm:.0f}mm" viewBox="0 0 {w_mm:.0f} {h_mm:.0f}">
  <defs>
    <style><![CDATA[
{fonts_css}
    ]]></style>
    <filter id="marker_soft" x="-6%" y="-15%" width="112%" height="130%">
      <feGaussianBlur stdDeviation="2.5"/>
    </filter>
  </defs>
  <!-- Warm off-white newspaper base -->
  <rect x="0" y="0" width="{w_mm:.0f}" height="{h_mm:.0f}" fill="#F4F1EA"/>

  <!-- Top newspaper rules & condensed bold masthead -->
  <line x1="56" y1="126" x2="964" y2="126" stroke="#B62824" stroke-width="5.5"/>
  <g transform="translate(508, 224) scale(0.88, 1.24)">
    <text x="0" y="0" text-anchor="middle" dominant-baseline="central"
          font-family="YS04Brush" font-size="112" letter-spacing="4"
          fill="#B62824" stroke="#B62824" stroke-width="3.6" stroke-linejoin="round" paint-order="stroke fill">今日头条·请你开心报</text>
  </g>
  <line x1="56" y1="306" x2="964" y2="306" stroke="#B62824" stroke-width="5.8"/>
  <line x1="56" y1="324" x2="964" y2="324" stroke="#B62824" stroke-width="2.4"/>

  <!-- Sub-masthead English notes -->
  <text x="58" y="368" font-family="YS04Lilita" font-size="27" fill="#C44642" letter-spacing="0.4">Grow up on time,</text>
  <text x="58" y="402" font-family="YS04Lilita" font-size="27" fill="#C44642" letter-spacing="0.4">happy birthday.</text>
  <text x="962" y="368" text-anchor="end" font-family="YS04Lilita" font-size="27" fill="#C44642" letter-spacing="0.4">New age, peace and joy.</text>

  <!-- Flowing cursive 'party time' accent -->
  <text x="456" y="454" text-anchor="middle" font-family="YS04Pacifico" font-size="64"
        fill="#C6A3A3" opacity="0.88" transform="rotate(-2.5 456 454)">party time</text>
  <path d="M 300 470 Q 456 456 616 466" fill="none" stroke="#DEC2C2" stroke-width="3.2" stroke-linecap="round"/>

  <!-- Wide bold butter-yellow marker highlighter sweeps behind HAPPY -->
  <g filter="url(#marker_soft)">
    <path d="M 52 598 C 220 554 530 546 862 568 C 896 572 904 652 872 680 C 680 712 296 716 74 696 C 42 692 32 606 52 598 Z"
          fill="#F5D04E" opacity="0.78"/>
    <path d="M 86 664 C 316 640 626 648 878 658 C 902 660 892 714 854 724 C 620 740 296 738 86 716 C 58 712 64 666 86 664 Z"
          fill="#FAE07D" opacity="0.68"/>
  </g>

  <!-- Authentic hand-drawn colored-pencil strawberry & crimson halved apple tucked beside TO -->
  <image href="{straw_uri}" x="36" y="1090" width="218" height="252" preserveAspectRatio="xMidYMid meet"
         style="mix-blend-mode: multiply;" transform="rotate(-10 145 1216)"/>
  <image href="{apple_uri}" x="668" y="1140" width="212" height="230" preserveAspectRatio="xMidYMid meet"
         style="mix-blend-mode: multiply;" transform="rotate(10 774 1255)"/>

  <!-- 4-Row Giant Full-Bleed Bouncy Cartoon Typography -->
  {happy_letters}
  {birthday_letters}
  {to_letters}
  {you_letters}

  <!-- Bottom-right micro editorial English accent -->
  <text x="874" y="1802" text-anchor="end" font-family="YS04Lilita" font-size="27" fill="#C44642" letter-spacing="0.4">Grow up on time,</text>
  <text x="874" y="1836" text-anchor="end" font-family="YS04Lilita" font-size="27" fill="#C44642" letter-spacing="0.4">happy birthday.</text>

  <!-- Bottom newspaper double rule -->
  <line x1="56" y1="1888" x2="964" y2="1888" stroke="#B62824" stroke-width="2.4"/>
  <line x1="56" y1="1906" x2="964" y2="1906" stroke="#B62824" stroke-width="5.8"/>

  <!-- 7 Right-edge punch holes -->
  {holes}
</svg>
"""


def build_right_page_svg(fonts_css: str, doodles_dir: Path) -> str:
    w_mm, h_mm = 1020.0, 2020.0
    holes = punch_holes_svg(84.0)

    candle_uri = load_doodle_data_uri(doodles_dir, "doodle_candle.png")
    cake_uri = load_doodle_data_uri(doodles_dir, "doodle_cake.png")

    # Tall bold vertical stamp column: 全场唯一 | 真·寿星
    yellow_col = "\n".join(
        f"<text x='780' y='{y}' text-anchor='middle' dominant-baseline='central' "
        f"font-family='YS04Brush' font-size='98' fill='#EBB930' stroke='#EBB930' stroke-width='3.2' "
        f"paint-order='stroke fill'>{ch}</text>"
        for ch, y in [("全", 464), ("场", 566), ("唯", 668), ("一", 770)]
    )
    red_col = "\n".join(
        f"<text x='910' y='{y}' text-anchor='middle' dominant-baseline='central' "
        f"font-family='YS04Brush' font-size='108' fill='#B62824' stroke='#B62824' stroke-width='3.8' "
        f"paint-order='stroke fill'>{ch}</text>"
        for ch, y in [("真", 468), ("·", 566), ("寿", 668), ("星", 784)]
    )

    return f"""<?xml version="1.0" encoding="utf-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.0f}mm" height="{h_mm:.0f}mm" viewBox="0 0 {w_mm:.0f} {h_mm:.0f}">
  <defs>
    <style><![CDATA[
{fonts_css}
    ]]></style>
  </defs>
  <!-- Warm off-white newspaper base -->
  <rect x="0" y="0" width="{w_mm:.0f}" height="{h_mm:.0f}" fill="#F4F1EA"/>

  <!-- Top newspaper rules & bold cobalt-blue header -->
  <line x1="56" y1="126" x2="964" y2="126" stroke="#B62824" stroke-width="5.5"/>

  <!-- Hand-sketched cobalt-blue cake icon box -->
  <g fill="none" stroke="#214FA8" stroke-linecap="round" stroke-linejoin="round">
    <line x1="264" y1="142" x2="264" y2="294" stroke-width="2.6" opacity="0.65"/>
    <path d="M 88 232 C 86 254 89 270 90 278 C 134 286 190 286 232 277 C 234 264 235 246 233 233" stroke-width="3.8"/>
    <path d="M 87 232 C 106 216 218 217 234 232 C 216 245 104 246 87 232 Z" stroke-width="3.6"/>
    <path d="M 90 250 C 102 262 118 262 128 251 C 140 263 158 262 168 251 C 180 263 198 262 208 251 C 218 261 228 260 233 250" stroke-width="3.0"/>
    <path d="M 72 284 C 134 297 196 296 248 283" stroke-width="3.2"/>
    <path d="M 155 228 L 156 194 C 156 191 168 191 168 194 L 167 228" stroke-width="3.4"/>
    <path d="M 162 166 C 152 178 155 189 162 190 C 169 189 172 178 162 166 Z" stroke-width="3.0"/>
    <path d="M 104 182 C 95 168 115 158 121 173 M 138 168 L 134 154 M 190 168 L 199 156" stroke-width="2.6"/>
    <path d="M 222 170 C 222 161 210 161 210 170 C 210 180 222 187 222 187 C 222 187 234 180 234 170 C 234 161 222 161 222 170 Z" stroke-width="2.6"/>
  </g>

  <g transform="translate(620, 218) scale(0.92, 1.22)">
    <text x="0" y="0" text-anchor="middle" dominant-baseline="central"
          font-family="YS04Brush" font-size="136" letter-spacing="10"
          fill="#214FA8" stroke="#214FA8" stroke-width="3.4" stroke-linejoin="round" paint-order="stroke fill">今日有大事</text>
  </g>
  <line x1="292" y1="286" x2="946" y2="286" stroke="#214FA8" stroke-width="3.4"/>
  <line x1="56" y1="306" x2="964" y2="306" stroke="#B62824" stroke-width="5.8"/>
  <line x1="56" y1="324" x2="964" y2="324" stroke="#B62824" stroke-width="2.4"/>

  <!-- Hand-drawn dusty-rose editorial sketches multiply-blended BEHIND huge bold foreground text -->
  <image href="{candle_uri}" x="108" y="838" width="415" height="560" preserveAspectRatio="xMidYMid meet"
         opacity="0.72" style="mix-blend-mode: multiply;"/>
  <image href="{cake_uri}" x="660" y="1140" width="320" height="385" preserveAspectRatio="xMidYMid meet"
         opacity="0.74" style="mix-blend-mode: multiply;" transform="rotate(-5 820 1332)"/>

  <!-- Delicate sketchy champagne flutes -->
  <g fill="none" stroke="#2B2B2B" stroke-width="3.0" stroke-linecap="round" stroke-linejoin="round" opacity="0.88">
    <path d="M 526 1130 L 546 1130 L 542 1192 C 540 1205 533 1205 531 1192 Z"/>
    <line x1="536" y1="1203" x2="536" y2="1256"/>
    <ellipse cx="536" cy="1258" rx="15" ry="4.5"/>
    <path d="M 530 1158 Q 536 1162 542 1158" stroke-width="2.0" opacity="0.6"/>
    <path d="M 574 1130 L 594 1130 L 590 1192 C 588 1205 581 1205 579 1192 Z"/>
    <line x1="584" y1="1203" x2="584" y2="1256"/>
    <ellipse cx="584" cy="1258" rx="15" ry="4.5"/>
    <path d="M 578 1158 Q 584 1162 590 1158" stroke-width="2.0" opacity="0.6"/>
  </g>

  <!-- Subtle floating hollow stars -->
  <g fill="none" stroke="#C9879B" stroke-width="3.0" stroke-linejoin="round" opacity="0.72">
    <path d="M 505 648 L 514 670 L 538 672 L 520 688 L 525 710 L 505 698 L 485 710 L 490 688 L 472 672 L 496 670 Z"/>
    <path d="M 800 886 L 807 901 L 823 903 L 811 914 L 814 930 L 800 921 L 786 930 L 789 914 L 777 903 L 793 901 Z"/>
  </g>

  <!-- Tall vertical side stamp column: 全场唯一 | 真·寿星 -->
  {yellow_col}
  <line x1="846" y1="408" x2="846" y2="854" stroke="#B62824" stroke-width="4.6" stroke-linecap="round"/>
  {red_col}

  <!-- FULL-BLEED GIANT BOLD BRUSH POSTER TYPOGRAPHY (tight vertical rhythm, zero collision with 全场唯一!) -->
  <text x="412" y="546" text-anchor="middle" dominant-baseline="central"
        font-family="YS04Brush" font-size="214" letter-spacing="4"
        fill="#1A1918" stroke="#1A1918" stroke-width="7.8" stroke-linejoin="round" paint-order="stroke fill">让我们</text>

  <text x="478" y="818" text-anchor="middle" dominant-baseline="central"
        font-family="YS04Brush" font-size="264" letter-spacing="14"
        fill="#2050B3" stroke="#2050B3" stroke-width="9.0" stroke-linejoin="round" paint-order="stroke fill">祝福</text>

  <text x="738" y="1062" text-anchor="middle" dominant-baseline="central"
        font-family="YS04Brush" font-size="210" letter-spacing="10"
        fill="#1A1918" stroke="#1A1918" stroke-width="7.6" stroke-linejoin="round" paint-order="stroke fill">这位</text>

  <!-- Reserved clean blank area at box_mm=(145, 1300, 755, 270) for dynamic [recipient] rendering -->

  <text x="572" y="1736" text-anchor="middle" dominant-baseline="central"
        font-family="YS04Brush" font-size="216" letter-spacing="5"
        fill="#B62824" stroke="#B62824" stroke-width="7.8" stroke-linejoin="round" paint-order="stroke fill">生日快乐</text>

  <!-- Bottom newspaper double rule -->
  <line x1="56" y1="1888" x2="964" y2="1888" stroke="#B62824" stroke-width="2.4"/>
  <line x1="56" y1="1906" x2="964" y2="1906" stroke="#B62824" stroke-width="5.8"/>

  <!-- 7 Left-edge punch holes -->
  {holes}
</svg>
"""


def build_binder_rings_artwork_and_cutlines() -> tuple[str, list[str]]:
    """Build 7 chunky vibrant matte-satin 3D cylindrical binder rings + 7 closed 1:1 cutlines."""
    w_mm, h_mm = 500.0, 1220.0
    ring_w, ring_h = 270.0, 64.0
    cx = w_mm / 2.0
    y_centers = [160.0, 310.0, 460.0, 610.0, 760.0, 910.0, 1060.0]

    defs_parts = []
    rings_parts = []
    cutline_paths: list[str] = []

    for idx, (cy, (c_hi, c_mid, c_shd, c_rim)) in enumerate(zip(y_centers, RING_PALETTE), start=1):
        gid = f"ring_cyl_{idx:02d}"
        defs_parts.append(
            f"<linearGradient id='{gid}' x1='0%' y1='0%' x2='0%' y2='100%'>\n"
            f"  <stop offset='0%' stop-color='{c_hi}'/>\n"
            f"  <stop offset='28%' stop-color='{c_mid}'/>\n"
            f"  <stop offset='78%' stop-color='{c_shd}'/>\n"
            f"  <stop offset='100%' stop-color='{c_rim}'/>\n"
            f"</linearGradient>"
        )
        bleed_extra = 4.0
        ax = cx - (ring_w + bleed_extra * 2) / 2.0
        ay = cy - (ring_h + bleed_extra * 2) / 2.0
        aw = ring_w + bleed_extra * 2
        ah = ring_h + bleed_extra * 2
        arx = ah / 2.0
        rings_parts.append(
            f"<g id='binder_ring_{idx:02d}'>\n"
            f"  <rect x='{ax:.2f}' y='{ay:.2f}' width='{aw:.2f}' height='{ah:.2f}' rx='{arx:.2f}' ry='{arx:.2f}' fill='url(#{gid})'/>\n"
            f"</g>"
        )

        cw, ch = ring_w, ring_h
        r = ch / 2.0
        k = 0.55228475 * r
        x_l, x_r = cx - cw / 2.0, cx + cw / 2.0
        y_t, y_b = cy - r, cy + r
        xl_c, xr_c = x_l + r, x_r - r
        d_str = (
            f"M {xl_c:.2f} {y_t:.2f} "
            f"L {xr_c:.2f} {y_t:.2f} "
            f"C {xr_c + k:.2f} {y_t:.2f} {x_r:.2f} {cy - k:.2f} {x_r:.2f} {cy:.2f} "
            f"C {x_r:.2f} {cy + k:.2f} {xr_c + k:.2f} {y_b:.2f} {xr_c:.2f} {y_b:.2f} "
            f"L {xl_c:.2f} {y_b:.2f} "
            f"C {xl_c - k:.2f} {y_b:.2f} {x_l:.2f} {cy + k:.2f} {x_l:.2f} {cy:.2f} "
            f"C {x_l:.2f} {cy - k:.2f} {xl_c - k:.2f} {y_t:.2f} {xl_c:.2f} {y_t:.2f} Z"
        )
        cutline_paths.append(d_str)

    svg = f"""<?xml version="1.0" encoding="utf-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.0f}mm" height="{h_mm:.0f}mm" viewBox="0 0 {w_mm:.0f} {h_mm:.0f}">
  <defs>{"".join(defs_parts)}</defs>
  <rect x="0" y="0" width="{w_mm:.0f}" height="{h_mm:.0f}" fill="#FFFFFF"/>
  {"".join(rings_parts)}
</svg>
"""
    return svg, cutline_paths


def rasterize_vector_svg_to_native_png(
    page: Any,
    svg_text: str,
    w_mm: float,
    h_mm: float,
    dpi: int,
    out_png: Path,
    add_cotton_paper_texture: bool = False,
) -> tuple[int, int]:
    html_doc = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{ size: {w_mm}mm {h_mm}mm; margin: 0; }}
  html, body {{
    margin: 0; padding: 0; width: {w_mm}mm; height: {h_mm}mm;
    overflow: hidden; background: #FFFFFF;
  }}
  svg {{ display: block; width: {w_mm}mm; height: {h_mm}mm; }}
</style>
</head>
<body>{svg_text}</body>
</html>"""
    page.set_content(html_doc, wait_until="load")
    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
    pdf_bytes = page.pdf(
        width=f"{w_mm}mm",
        height=f"{h_mm}mm",
        margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
        print_background=True,
        prefer_css_page_size=True,
    )

    target_w = mm_to_px(w_mm, dpi)
    target_h = mm_to_px(h_mm, dpi)

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pg = doc[0]
    sx = target_w / pg.rect.width
    sy = target_h / pg.rect.height
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sx, sy), alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    doc.close()

    if img.size != (target_w, target_h):
        img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    if add_cotton_paper_texture:
        rng = np.random.default_rng(20260405)
        arr = np.asarray(img, dtype=np.float32)
        h_px, w_px = arr.shape[:2]
        broad = cv2.resize(rng.normal(0.0, 1.0, (24, 14)).astype(np.float32), (w_px, h_px), interpolation=cv2.INTER_CUBIC)
        fine = rng.normal(0.0, 1.0, (h_px, w_px)).astype(np.float32)
        tex = broad * 2.2 + fine * 2.4
        is_paper = (arr[:, :, 0] > 225) & (arr[:, :, 1] > 220) & (arr[:, :, 2] > 210)
        for c in range(3):
            arr[:, :, c] = np.where(is_paper, np.clip(arr[:, :, c] + tex, 0, 255), arr[:, :, c])
        img = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, format="PNG", dpi=(dpi, dpi), optimize=True)
    return img.size


def write_master_template_svg(
    out_svg: Path,
    w_mm: float,
    h_mm: float,
    artwork_filename: str,
    cutline_paths: list[str],
) -> None:
    paths_xml = "\n".join(
        f'    <path id="cutline_path_{i:02d}" d="{d}" fill="none" stroke="#FF00FF" stroke-width="0.25pt"/>'
        if len(cutline_paths) > 1
        else f'    <path id="cutline_path" d="{d}" fill="none" stroke="#FF00FF" stroke-width="0.25pt"/>'
        for i, d in enumerate(cutline_paths, start=1)
    )
    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.0f}mm" height="{h_mm:.0f}mm" viewBox="0 0 {w_mm:.0f} {h_mm:.0f}">
  <title>YS-04 Native Master Template ({w_mm:.0f}x{h_mm:.0f}mm)</title>
  <g id="artwork_layer">
    <image id="master_artwork_image" href="{artwork_filename}" x="0" y="0" width="{w_mm:.0f}" height="{h_mm:.0f}" preserveAspectRatio="none"/>
  </g>
  <g id="cutline_contour">
{paths_xml}
  </g>
</svg>
"""
    out_svg.write_text(xml, encoding="utf-8")


def main() -> int:
    project_root = get_project_root()
    _, defaults = load_sku_defaults(project_root, "YS-04")
    sp = get_set_paths(project_root, "YS-04")
    master_dir = sp["master_dir"]
    master_dir.mkdir(parents=True, exist_ok=True)
    doodles_dir = master_dir / "doodles"
    dpi = int(defaults["dpi"])

    fonts_css = build_ofl_fonts_css(project_root / "assets" / "fonts")

    left_svg = build_left_page_svg(fonts_css, doodles_dir)
    right_svg = build_right_page_svg(fonts_css, doodles_dir)
    rings_svg, rings_cutlines = build_binder_rings_artwork_and_cutlines()

    rect_cut = ["M 10 10 L 1010 10 L 1010 2010 L 10 2010 Z"]

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()

        lp_png = master_dir / "ys04_left_page_artwork.png"
        lp_sz = rasterize_vector_svg_to_native_png(page, left_svg, 1020.0, 2020.0, dpi, lp_png, add_cotton_paper_texture=True)
        write_master_template_svg(master_dir / "ys04_left_page_template.svg", 1020.0, 2020.0, lp_png.name, rect_cut)
        print(f"[MASTER] left_page -> {lp_png.name} ({lp_sz[0]}x{lp_sz[1]} px @ {dpi} DPI)")

        rp_png = master_dir / "ys04_right_page_artwork.png"
        rp_sz = rasterize_vector_svg_to_native_png(page, right_svg, 1020.0, 2020.0, dpi, rp_png, add_cotton_paper_texture=True)
        write_master_template_svg(master_dir / "ys04_right_page_template.svg", 1020.0, 2020.0, rp_png.name, rect_cut)
        print(f"[MASTER] right_page -> {rp_png.name} ({rp_sz[0]}x{rp_sz[1]} px @ {dpi} DPI)")

        br_png = master_dir / "ys04_standee_binder_rings_artwork.png"
        br_sz = rasterize_vector_svg_to_native_png(page, rings_svg, 500.0, 1220.0, dpi, br_png, add_cotton_paper_texture=False)
        write_master_template_svg(
            master_dir / "ys04_standee_binder_rings_template.svg", 500.0, 1220.0, br_png.name, rings_cutlines
        )
        print(f"[MASTER] standee_binder_rings -> {br_png.name} ({br_sz[0]}x{br_sz[1]} px @ {dpi} DPI, 7 cutline paths)")

        browser.close()

    vec_dir = master_dir / "vector_src"
    vec_dir.mkdir(exist_ok=True)
    (vec_dir / "ys04_left_page_vector.svg").write_text(left_svg, encoding="utf-8")
    (vec_dir / "ys04_right_page_vector.svg").write_text(right_svg, encoding="utf-8")
    (vec_dir / "ys04_binder_rings_vector.svg").write_text(rings_svg, encoding="utf-8")
    print("[DONE] YS-04 full-bleed 100 DPI masters generated successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
