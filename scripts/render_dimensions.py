#!/usr/bin/env python3
"""
render_dimensions.py - Reusable Architectural Dimension Callout Overlay Renderer
for KT Board Studio (0 AI image-generation cost).

Overlays sleek architectural ruler lines (1.8px warm-white / champagne-gold + dot anchors)
and frosted dark rounded pill labels directly onto an existing scene preview image
(sets/<SET_ID>/04_showcase_xhs/scene_mockups/<SKU_NODASH>_scene_preview.png) WITHOUT
redrawing or altering the underlying scene artwork.

Outputs:
  sets/<SET_ID>/04_showcase_xhs/<SKU_NODASH>_scene_dimensions.png (and lightweight .jpg)

Driven declaratively by config/ys*_defaults.json ("dimension_overlay") & config/menu_catalog.json,
with automatic fallback callout generation for future SKUs that haven't defined custom coordinates yet.
"""

from __future__ import annotations

import argparse
import base64
import html
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from common import get_project_root, get_set_paths, load_json, load_sku_defaults, sku_slug


def encode_file_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def find_sans_font_css(project_root: Path) -> tuple[str, str]:
    fonts_dir = project_root / "assets" / "fonts"
    candidates = [
        ("NotoSansSC-Bold.ttf", "StudioDimSans", "truetype"),
        ("ResourceHanRoundedCN-Bold.ttf", "StudioDimSans", "truetype"),
    ]
    for fname, fam, fmt in candidates:
        fp = fonts_dir / fname
        if fp.exists():
            b64 = encode_file_b64(fp)
            css = (
                f"@font-face {{\n"
                f"  font-family: '{fam}';\n"
                f"  src: url('data:font/ttf;base64,{b64}') format('{fmt}');\n"
                f"  font-weight: 400 900;\n"
                f"  font-style: normal;\n"
                f"}}\n"
            )
            return css, f"'{fam}', 'Microsoft YaHei', 'PingFang SC', sans-serif"
    return "", "'Microsoft YaHei', 'PingFang SC', sans-serif"


def build_auto_dimension_spec(defaults: dict[str, Any]) -> dict[str, Any]:
    """Fallback declarative spec when a future SKU has no explicit dimension_overlay in defaults."""
    pieces = defaults.get("pieces") or {}
    total_w_m = sum(float(p["trim_width_mm"]) for p in pieces.values()) / 1000.0
    max_h_m = max((float(p["trim_height_mm"]) for p in pieces.values()), default=2000.0) / 1000.0
    w_lo = round(max(1.6, total_w_m * 0.72), 1)
    w_hi = round(w_lo + 0.3, 1)
    h_min = round(max_h_m + 0.1, 1)
    callouts = []
    keys = list(pieces.keys())
    n = max(1, len(keys))
    for i, k in enumerate(keys):
        p = pieces[k]
        title = str(p.get("short_label") or p.get("label") or k)
        dim = str(p.get("display_dim") or f"{int(p['trim_width_mm']//10)} × {int(p['trim_height_mm']//10)} cm")
        nx = 0.22 + (0.56 * i / max(1, n - 1)) if n > 1 else 0.50
        ny_anchor = 0.34 if i % 2 == 0 else 0.44
        callouts.append(
            {
                "title": title,
                "dim": dim,
                "anchor_xy": [round(nx, 3), ny_anchor],
                "elbow_xy": [round(nx, 3), round(ny_anchor - 0.08, 3)],
                "label_xy": [round(nx, 3), round(ny_anchor - 0.08, 3)],
                "align": "center",
            }
        )
    return {
        "wall_banner": f"整体建议预留墙面：宽 {w_lo:.1f}–{w_hi:.1f}m × 高 ≥{h_min:.1f}m",
        "wall_span_x_norm": [0.12, 0.88],
        "wall_bar_y_norm": 0.14,
        "footer_note": f"交付内容：{len(keys)} 块 KT 板高清印刷稿 + 1:1 异形刀线（不含布帘、地垫、花艺、气球等实景道具）",
        "callouts": callouts,
    }


def build_dimension_overlay_html(
    bg_data_uri: str,
    width: int,
    height: int,
    spec: dict[str, Any],
    font_css: str,
    font_family: str,
) -> str:
    span_x0, span_x1 = spec.get("wall_span_x_norm", [0.12, 0.88])
    bar_y = float(spec.get("wall_bar_y_norm", 0.14))
    wx0 = round(span_x0 * width, 1)
    wx1 = round(span_x1 * width, 1)
    wy = round(bar_y * height, 1)
    wmid = round((wx0 + wx1) / 2.0, 1)
    wall_banner = html.escape(str(spec.get("wall_banner") or ""))
    footer_note = html.escape(str(spec.get("footer_note") or ""))

    svg_lines: list[str] = []
    pill_divs: list[str] = []

    # Top overall wall-clearance architectural ruler line with crisp tick ends & dots
    svg_lines.append(
        f"""
    <g filter="url(#lineShadow)">
      <line x1="{wx0}" y1="{wy - 14}" x2="{wx0}" y2="{wy + 14}" stroke="#FFF5DF" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="{wx1}" y1="{wy - 14}" x2="{wx1}" y2="{wy + 14}" stroke="#FFF5DF" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="{wx0}" y1="{wy}" x2="{wx1}" y2="{wy}" stroke="#FFF5DF" stroke-width="2.0" stroke-dasharray="7 5" opacity="0.92"/>
      <circle cx="{wx0}" cy="{wy}" r="5.0" fill="#F6DBA0" stroke="#241B18" stroke-width="1.5"/>
      <circle cx="{wx1}" cy="{wy}" r="5.0" fill="#F6DBA0" stroke="#241B18" stroke-width="1.5"/>
    </g>"""
    )

    # Individual piece leader lines + frosted dark pill labels
    for c in spec.get("callouts", []):
        ax = round(float(c["anchor_xy"][0]) * width, 1)
        ay = round(float(c["anchor_xy"][1]) * height, 1)
        ex = round(float(c.get("elbow_xy", c["label_xy"])[0]) * width, 1)
        ey = round(float(c.get("elbow_xy", c["label_xy"])[1]) * height, 1)
        lx = round(float(c["label_xy"][0]) * width, 1)
        ly = round(float(c["label_xy"][1]) * height, 1)

        # Main crisp polyline from anchor -> elbow -> label
        pts = f"{ax},{ay} {ex},{ey} {lx},{ly}"
        svg_lines.append(
            f"""
    <g filter="url(#lineShadow)">
      <polyline points="{pts}" fill="none" stroke="#FFF6E3" stroke-width="2.0" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="{ax}" cy="{ay}" r="5.5" fill="#F8DC9F" stroke="#241B18" stroke-width="1.8"/>
      <circle cx="{ax}" cy="{ay}" r="10.5" fill="none" stroke="#FFF6E3" stroke-width="1.4" opacity="0.65"/>
    </g>"""
        )

        # Optional secondary anchor dot (e.g., linking both circular plaques cleanly along right rim)
        for ext in c.get("extra_anchors") or []:
            x2 = round(float(ext[0]) * width, 1)
            y2 = round(float(ext[1]) * height, 1)
            # Route cleanly around the right side of the two plaques so line NEVER crosses artwork
            bend_x = round(max(ax, x2, lx) + 46.0, 1)
            svg_lines.append(
                f"""
    <g filter="url(#lineShadow)">
      <polyline points="{lx},{ly} {bend_x},{ly} {bend_x},{y2} {x2},{y2}"
                fill="none" stroke="#FFF6E3" stroke-width="1.8" stroke-dasharray="5 4"
                stroke-linecap="round" stroke-linejoin="round" opacity="0.92"/>
      <circle cx="{x2}" cy="{y2}" r="5.5" fill="#F8DC9F" stroke="#241B18" stroke-width="1.8"/>
      <circle cx="{x2}" cy="{y2}" r="10.5" fill="none" stroke="#FFF6E3" stroke-width="1.4" opacity="0.65"/>
    </g>"""
            )

        title_h = html.escape(str(c.get("title") or ""))
        dim_h = html.escape(str(c.get("dim") or ""))
        align = str(c.get("align") or "center").lower()
        tx = "-50%" if align == "center" else ("0%" if align == "left" else "-100%")
        pill_divs.append(
            f'<div class="dim-pill" style="left:{lx}px; top:{ly}px; transform:translate({tx}, -50%);">'
            f'  <span class="dim-title">{title_h}</span>'
            f'  <span class="dim-sep">·</span>'
            f'  <span class="dim-val">{dim_h}</span>'
            f"</div>"
        )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  {font_css}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    width: {width}px;
    height: {height}px;
    overflow: hidden;
    position: relative;
    font-family: {font_family};
    background: #1B1614;
  }}
  .bg-img {{
    position: absolute;
    inset: 0;
    width: {width}px;
    height: {height}px;
    object-fit: cover;
    display: block;
  }}
  .overlay-svg {{
    position: absolute;
    inset: 0;
    width: {width}px;
    height: {height}px;
    pointer-events: none;
  }}
  .wall-pill {{
    position: absolute;
    left: {wmid}px;
    top: {wy}px;
    transform: translate(-50%, -50%);
    background: rgba(24, 18, 16, 0.84);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1.5px solid rgba(246, 219, 160, 0.85);
    border-radius: 999px;
    padding: 11px 28px;
    color: #FFF7E8;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: 1px;
    white-space: nowrap;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.28);
  }}
  .dim-pill {{
    position: absolute;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(26, 20, 18, 0.82);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1.4px solid rgba(245, 220, 168, 0.82);
    border-radius: 999px;
    padding: 9px 20px;
    color: #FFFFFF;
    font-size: 21px;
    font-weight: 700;
    letter-spacing: 0.5px;
    white-space: nowrap;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.26);
  }}
  .dim-title {{ color: #FFF8EE; }}
  .dim-sep {{ color: rgba(246, 219, 160, 0.72); }}
  .dim-val {{ color: #FFE19C; font-weight: 800; }}
  .bottom-mask {{
    position: absolute;
    left: 48px;
    right: 48px;
    bottom: 30px;
    height: 82px;
    background: rgba(24, 18, 16, 0.86);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1.5px solid rgba(246, 219, 160, 0.75);
    border-radius: 999px;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0 28px;
    color: #FFF7EA;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 0.8px;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.30);
    white-space: nowrap;
  }}
</style>
</head>
<body>
  <img class="bg-img" src="{bg_data_uri}" alt="scene"/>
  <svg class="overlay-svg" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <filter id="lineShadow" x="-15%" y="-15%" width="130%" height="130%">
        <feDropShadow dx="0" dy="2" stdDeviation="2.4" flood-color="#120B09" flood-opacity="0.65"/>
      </filter>
    </defs>
    {"".join(svg_lines)}
  </svg>
  <div class="wall-pill">{wall_banner}</div>
  {"".join(pill_divs)}
  <div class="bottom-mask">{footer_note}</div>
</body>
</html>
"""


def render_dimensions_for_sku(project_root: Path, set_id: str, output_path: Path | None = None) -> tuple[Path, Path]:
    _, defaults = load_sku_defaults(project_root, set_id)
    sp = get_set_paths(project_root, set_id)
    slug_upper = sku_slug(set_id).upper()
    scene_png = sp["xhs_dir"] / "scene_mockups" / f"{slug_upper}_scene_preview.png"
    if not scene_png.exists():
        raise FileNotFoundError(f"Base scene preview not found: {scene_png}")

    with Image.open(scene_png) as im:
        width, height = im.size

    bg_uri = "data:image/png;base64," + encode_file_b64(scene_png)
    spec = defaults.get("dimension_overlay") or build_auto_dimension_spec(defaults)
    font_css, font_family = find_sans_font_css(project_root)
    html_doc = build_dimension_overlay_html(bg_uri, width, height, spec, font_css, font_family)

    out_png = output_path or (sp["xhs_dir"] / f"{slug_upper}_scene_dimensions.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_jpg = out_png.with_suffix(".jpg")

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": height, "device_scale_factor": 1})
        page.set_content(html_doc, wait_until="load")
        page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
        page.screenshot(path=str(out_png), type="png")
        browser.close()

    with Image.open(out_png) as raw_out:
        rgb = raw_out.convert("RGB")
        rgb.save(out_png, format="PNG", optimize=True)
        rgb.save(out_jpg, format="JPEG", quality=92, optimize=True, progressive=True)

    print(
        f"[DONE] Scene dimension callout image rendered -> {out_png} "
        f"({width}x{height}px, {out_png.stat().st_size/1024/1024:.2f} MB) & {out_jpg.name} ({out_jpg.stat().st_size/1024:.1f} KB)"
    )
    return out_png, out_jpg


def main() -> int:
    parser = argparse.ArgumentParser(description="Overlay architectural net-dimension callouts onto an existing scene preview.")
    parser.add_argument("--set", dest="set_id", required=True, help="SKU ID (e.g. YS-07)")
    parser.add_argument("--output", type=Path, default=None, help="Optional explicit PNG output path")
    args = parser.parse_args()

    project_root = get_project_root()
    render_dimensions_for_sku(project_root, args.set_id, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
