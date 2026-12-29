#!/usr/bin/env python3
"""
pack_and_watermark.py - Step 2 of YS-01 Way-A local production pipeline.

1) Generates pre-press print guide (印前说明单: .txt + .pdf) tailored for CDR / PS / 蒙泰(Maintop)
2) Generates 3:4 (1080x1440 px) Xiaohongshu composite showcase PNG with diagonal
   semi-transparent watermark in sets/<SET_ID>/04_showcase_xhs/
3) Batch-watermarks all showcase/concept images placed in sets/<SET_ID>/01_ref/
   into sets/<SET_ID>/04_showcase_xhs/ using the exact same unified diagonal watermark
4) Packs buyer delivery ZIP in sets/<SET_ID>/05_delivery_zip/ using a strict whitelist
   (PNG + JPG + TIFF LZW + PDF/SVG cutlines + print guide) and Way-A security assertions
   (NEVER includes 00_raw_ingest/, 01_ref/, 02_master/, qa_visual/, templates, .fig,
   .json, fonts, ICC profiles, or raw client input photos).
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import io
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

from lxml import etree
from PIL import Image, ImageOps
from playwright.sync_api import sync_playwright

from common import (
    IMAGE_EXTS,
    collect_forbidden_hashes,
    expected_delivery_whitelist,
    get_dynamic_text_fields,
    get_order_paths,
    get_primary_piece_key,
    get_project_root,
    get_sku_mode,
    get_total_photo_slots,
    load_json,
    load_sku_defaults,
    natural_sort_key,
    order_prefix,
    sha256_file,
    validate_delivery_member,
)


def build_print_guide_text(
    defaults: dict[str, Any],
    order_cfg: dict[str, Any],
    manifest: dict[str, Any],
    dpi: int,
    prefix: str,
) -> str:
    has_dynamic_text = get_sku_mode(defaults) in ("photo_custom", "text_only", "text_custom")
    dyn_fields = get_dynamic_text_fields(defaults)
    if dyn_fields:
        parts = []
        for f in dyn_fields:
            key = f["field"]
            val = order_cfg.get(key) or (order_cfg.get("dynamic_fields") or {}).get(key) or f.get("default_value", "")
            parts.append(f"{key}={val}")
        nickname = " / ".join(parts)
    else:
        nickname = str(order_cfg.get("baby_nickname") or defaults["typography"]["default_nickname"]) if has_dynamic_text else "固定成品套装（无需改字填图）"
    bleed_default = int(defaults.get("bleed_mm", 10))
    color_mode = str(manifest.get("color_mode_effective", "srgb")).upper()
    icc_used = manifest.get("icc_profile_used")
    color_desc = f"CMYK（已通过 ICC 配置 {icc_used} 专业转换）" if icc_used else "标准 sRGB（未使用无配置粗暴公式转 CMYK，建议加工店按自家写真机/UV机 ICC 曲线输出）"
    primary_key = get_primary_piece_key(defaults)
    main_cfg = defaults["pieces"][primary_key]
    main_cm = f"{int(main_cfg['trim_width_mm']//10)}×{int(main_cfg['trim_height_mm']//10)}cm"
    side_count = len([k for k in defaults["pieces"].keys() if k != primary_key])

    lines = [
        "============================================================",
        f"KT 板印前交付说明单 | 款式：{defaults['set_id']} | 订单：{order_cfg['order_id']}",
        "============================================================",
        f"款式名称：{defaults['set_name']}",
        f"定制信息：{nickname}",
        f"生成日期：{dt.date.today().isoformat()}",
        f"色彩模式：{color_mode} — {color_desc}",
        "交付模式：方式 A 印刷成品包（含独立 1:1 矢量刀线，不含可编辑母版源文件）",
        "",
        "一、交付文件清单（请直接将本包发给广告喷绘店 / 快印店）",
        "  [01_print_files/] 印刷成品大图（已展平、无透明通道、不含刀线，每件均提供 TIFF/JPG/PNG 三格式）",
    ]
    for piece_key, pcfg in defaults["pieces"].items():
        w_trim = int(pcfg["trim_width_mm"])
        h_trim = int(pcfg["trim_height_mm"])
        w_canv = int(pcfg["canvas_width_mm"])
        h_canv = int(pcfg["canvas_height_mm"])
        bleed = int(pcfg["bleed_mm"])
        cut_note = "标准矩形裁切" if pcfg.get("cutline_type") == "rectangle" else f"安全白边约{pcfg.get('cut_offset_mm', 5):g}mm"
        lines.append(
            f"    - {prefix}_{piece_key}_print.tif / .jpg / .png"
            f" | {pcfg['label']} | 净尺寸 {w_trim}x{h_trim}mm | 含{bleed}mm出血画布 {w_canv}x{h_canv}mm | {cut_note} | {dpi} DPI"
        )
    lines.extend(
        [
            "",
            "  [02_cutlines/] 独立 1:1 闭合矢量刀线（洋红 #FF00FF / 0.25pt / 无填充 / 无位图）",
        ]
    )
    for piece_key, pcfg in defaults["pieces"].items():
        lines.append(
            f"    - {prefix}_{piece_key}_cutline.pdf / .svg | 对应 {pcfg['label']} 1:1 矢量刀线"
        )
    lines.extend(
        [
            "",
            "二、CDR / PS / 蒙泰（Maintop）印前制作与异形裁切指引",
            "  1. 画面导入：01_print_files/ 下的 TIFF（LZW 压缩，无 Alpha）与高画质 JPG（quality=95）可直接拖入 Photoshop / 蒙泰（Maintop）排版，或直接置入 CorelDRAW（CDR）使用。",
            f"  2. 刀线导入：02_cutlines/ 下的矢量刀线推荐用 CorelDRAW（CDR）直接导入 PDF 格式（也可导入 SVG）；其页面物理尺寸与印刷图含 {bleed_default}mm 出血画布严格 1:1 对齐，左上角 (0, 0) 直接叠放即可。",
            "  3. 严禁印刀线：洋红色闭合轮廓仅用于 CNC / 巡边雕刻机裁切路径，【切勿将刀线层印刷到 KT 板画面上】。",
            "  4. 定位点说明：机器巡边定位点（Mark 点 / 靶标点）请由加工店根据自家裁切机型号（如经纬/爱科/瑞洲等）按常规自行添加。",
            f"  5. 材质建议：主背景板（{main_cm}）建议 5mm–8mm 高密度 KT 板或 5mm PVC 雪弗板，覆【哑光膜】防闪光灯反光；配加厚落地背板支架或背景架。其余 {side_count} 件异形立牌配对应尺寸立式背板支架或纳米无痕胶固定。",
        ]
    )
    extra_secs = defaults.get("extra_guide_sections") or []
    for sec in extra_secs:
        lines.append("")
        lines.append(str(sec.get("title") or "附加安装指引"))
        for bullet in sec.get("bullets") or []:
            lines.append(f"  - {bullet}")
    copyright_num = "四" if extra_secs else "三"
    lines.extend(
        [
            "",
            f"{copyright_num}、版权与使用说明",
            "  本成品包仅限本次个人活动自用印刷，禁止二次转售、拆解复刻、公开分享或用于其他商业用途。",
            "============================================================",
        ]
    )
    return "\n".join(lines) + "\n"


def build_print_guide_html(
    defaults: dict[str, Any],
    order_cfg: dict[str, Any],
    manifest: dict[str, Any],
    dpi: int,
    prefix: str,
) -> str:
    has_dynamic_text = get_sku_mode(defaults) in ("photo_custom", "text_only", "text_custom")
    dyn_fields = get_dynamic_text_fields(defaults)
    if dyn_fields:
        parts = []
        for f in dyn_fields:
            key = f["field"]
            val = order_cfg.get(key) or (order_cfg.get("dynamic_fields") or {}).get(key) or f.get("default_value", "")
            parts.append(f"{key}={val}")
        nickname = html.escape(" / ".join(parts))
    else:
        nickname = (
            html.escape(str(order_cfg.get("baby_nickname") or defaults["typography"]["default_nickname"]))
            if has_dynamic_text
            else "固定成品套装（无改字填图）"
        )
    order_id = html.escape(str(order_cfg["order_id"]))
    set_id = html.escape(str(defaults["set_id"]))
    set_name = html.escape(str(defaults["set_name"]))
    bleed_default = int(defaults.get("bleed_mm", 10))
    primary_key = get_primary_piece_key(defaults)
    main_cfg = defaults["pieces"][primary_key]
    main_cm = f"{int(main_cfg['trim_width_mm']//10)}×{int(main_cfg['trim_height_mm']//10)}cm"
    side_count = len([k for k in defaults["pieces"].keys() if k != primary_key])
    icc_used = manifest.get("icc_profile_used")
    color_badge = (
        f"CMYK（ICC: {html.escape(str(icc_used))}）"
        if icc_used
        else "sRGB（未做无 ICC 粗暴转色，按加工店写真机 ICC 输出）"
    )

    rows_html = []
    for piece_key, pcfg in defaults["pieces"].items():
        cut_sub = "标准矩形裁切" if pcfg.get("cutline_type") == "rectangle" else f"白边偏置 {pcfg.get('cut_offset_mm', 5):g}mm"
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(pcfg['label'])}</td>"
            f"<td><code>{html.escape(prefix)}_{piece_key}_print.tif / .jpg / .png</code><br>"
            f"<code>{html.escape(prefix)}_{piece_key}_cutline.pdf / .svg</code></td>"
            f"<td>{int(pcfg['trim_width_mm'])} × {int(pcfg['trim_height_mm'])} mm<br>({cut_sub})</td>"
            f"<td>{int(pcfg['canvas_width_mm'])} × {int(pcfg['canvas_height_mm'])} mm<br>(单边 {int(pcfg['bleed_mm'])}mm 出血)</td>"
            f"<td>{dpi} DPI</td>"
            "</tr>"
        )

    extra_sections_html = []
    for sec in defaults.get("extra_guide_sections") or []:
        sec_title = html.escape(str(sec.get("title") or "附加安装指引"))
        sec_items = "".join(f"<li>{html.escape(str(b))}</li>" for b in (sec.get("bullets") or []))
        extra_sections_html.append(f"<h2>{sec_title}</h2><div class='box'><ul>{sec_items}</ul></div>")
    extra_guide_block = "\n  ".join(extra_sections_html)

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  @page {{ size: A4; margin: 15mm; }}
  body {{
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    color: #2B3A4A;
    font-size: 12.5px;
    line-height: 1.6;
    margin: 0;
  }}
  .header {{
    background: linear-gradient(135deg, #E8F4FD 0%, #FFF9F0 100%);
    border: 1.5px solid #AED5F5;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 16px;
  }}
  .header h1 {{ margin: 0 0 6px 0; font-size: 19px; color: #2F5D87; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: #4D6A85; }}
  h2 {{
    font-size: 14.5px;
    color: #2F5D87;
    border-left: 4px solid #7FB2DF;
    padding-left: 10px;
    margin: 16px 0 8px 0;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; margin-bottom: 10px; }}
  th, td {{ border: 1px solid #CFE0EE; padding: 7px 9px; text-align: left; vertical-align: top; }}
  th {{ background: #EFF6FC; color: #2F5D87; font-weight: 700; }}
  code {{ font-family: Consolas, monospace; font-size: 10.8px; color: #244766; }}
  .box {{ background: #FFFDF8; border: 1px solid #E5DAC8; border-radius: 10px; padding: 11px 15px; }}
  .warn {{
    background: #FFF5F5;
    border: 1px solid #F3B8B8;
    border-radius: 8px;
    padding: 9px 13px;
    color: #8A2C2C;
    margin-top: 8px;
    font-weight: 600;
  }}
  ul {{ margin: 5px 0; padding-left: 19px; }}
  li {{ margin-bottom: 5px; }}
  .footer {{ margin-top: 18px; padding-top: 8px; border-top: 1px dashed #CBD9E6; font-size: 11px; color: #6E8194; }}
</style>
</head>
<body>
  <div class="header">
    <h1>KT 板印前交付说明单（CDR / PS / 蒙泰通用）</h1>
    <div class="meta">
      <span><strong>款式编号：</strong>{set_id}</span>
      <span><strong>订单编号：</strong>{order_id}</span>
      <span><strong>定制昵称：</strong>{nickname}</span>
      <span><strong>日期：</strong>{dt.date.today().isoformat()}</span>
    </div>
    <div style="margin-top:5px;font-size:11.8px;color:#5D758D;">{set_name}</div>
    <div style="margin-top:4px;font-size:11.5px;color:#356794;"><strong>色彩空间：</strong>{color_badge}</div>
  </div>

  <h2>一、成品文件与规格对照表</h2>
  <table>
    <thead>
      <tr>
        <th style="width:17%;">板件</th>
        <th style="width:39%;">印刷成品（TIFF / JPG / PNG）及矢量刀线</th>
        <th style="width:16%;">净尺寸 / 白边</th>
        <th style="width:18%;">含出血画布尺寸</th>
        <th style="width:10%;">分辨率</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>

  <h2>二、快印店 / 广告加工店制作与巡边指引</h2>
  <div class="box">
    <ul>
      <li><strong>PS / 蒙泰 / CDR 画面导入（<code>01_print_files/</code>）：</strong>已提供展平无 Alpha 通道的 <strong>LZW 压缩 TIFF</strong> 与 <strong>高画质 JPG（quality=95）</strong> 及无损 PNG；<code>TIFF / JPG</code> 可直接拖入 Photoshop / 蒙泰（Maintop）排版输出，或置入 CorelDRAW（CDR）与刀线叠放。</li>
      <li><strong>CDR 1:1 矢量刀线导入（<code>02_cutlines/</code>）：</strong><strong>推荐用 CorelDRAW（CDR）直接导入 <code>PDF</code> 格式</strong>（同步附带 <code>SVG</code>）；页面尺寸与印刷图含 {bleed_default}mm 出血画布严格 1:1 对齐，洋红色（<code>#FF00FF</code>、<code>0.25pt</code>）闭合平滑曲线即为 CNC / 巡边裁切路径。</li>
      <li><strong>机器定位点（Mark 点）：</strong>巡边切割定位点请由加工店根据实际设备型号自行添加，本包不包含特定机型的专有定位标。</li>
      <li><strong>材质与配件建议：</strong>主背景板（{main_cm}）推荐 5mm–8mm 高密度 KT 板或 5mm PVC 发泡板，表面覆<strong>哑光膜</strong>防闪光灯反光；配加厚落地背板支架或背景架，其余 {side_count} 件异形立牌配对应背板支架或纳米无痕胶固定。</li>
    </ul>
    <div class="warn">重要提醒：洋红色刀线仅用于异形切割对位，请务必在打印前隐藏刀线层，切勿将刀线印刷到 KT 板成品表面！</div>
  </div>

  {extra_guide_block}

  <div class="footer">
    本交付包为方式 A 定制印刷成品包，仅限本次个人周岁宴自用印刷，禁止转售、二次分发或商业传播。
  </div>
</body>
</html>
"""


def extract_cutline_path_d(cutline_svg_path: Path) -> tuple[str, str]:
    tree = etree.parse(str(cutline_svg_path))
    root = tree.getroot()
    view_box = root.get("viewBox") or "0 0 100 100"
    paths = root.xpath(".//*[local-name()='path']/@d")
    return view_box, " ".join(str(p) for p in paths)


def image_to_resized_data_uri(img_path: Path, max_dim: int) -> str:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def image_to_cover_3x4_data_uri(img_path: Path, target_w: int, target_h: int) -> str:
    with Image.open(img_path) as raw:
        im = ImageOps.exif_transpose(raw)
        if im.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        fitted = ImageOps.fit(im, (target_w, target_h), method=Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        fitted.save(buf, format="PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_watermark_svg_overlay(
    w_px: int,
    h_px: int,
    wm_cfg: dict[str, Any],
    order_cfg: dict[str, Any],
    watermark_logo_dir: Path,
) -> str:
    if order_cfg.get("watermark_text"):
        raw_wm_text = str(order_cfg["watermark_text"]).strip()
    elif wm_cfg.get("watermark_text"):
        raw_wm_text = str(wm_cfg["watermark_text"]).strip()
    else:
        brand = str(order_cfg.get("brand_watermark") or wm_cfg.get("brand_name") or "KT_BOARD_STUDIO")
        suffix = str(wm_cfg.get("watermark_suffix") or "仅电子稿")
        raw_wm_text = f"{brand} · {suffix}"
    wm_text = html.escape(raw_wm_text)
    angle_deg = float(wm_cfg.get("angle_deg", -28))
    opacity = float(wm_cfg.get("opacity", 0.16))
    r, g, b = wm_cfg.get("text_color_rgb", [74, 118, 158])
    font_size = int(wm_cfg.get("font_size_px", 22))

    logo_file = str(wm_cfg.get("logo_png_file") or "").strip()
    logo_data_uri = ""
    if logo_file and (watermark_logo_dir / logo_file).exists():
        raw_logo = (watermark_logo_dir / logo_file).read_bytes()
        logo_data_uri = "data:image/png;base64," + base64.b64encode(raw_logo).decode("ascii")

    est_text_px = int(sum(font_size * (1.05 if ord(ch) > 127 else 0.65) for ch in raw_wm_text)) + 110
    tile_w = max(int(wm_cfg.get("tile_spacing_x", 520)), est_text_px)
    tile_h = int(wm_cfg.get("tile_spacing_y", 220))

    if logo_data_uri:
        wm_pattern_inner = (
            f"<image href='{logo_data_uri}' x='{tile_w // 2 - 90}' y='28' width='180' height='70' opacity='{opacity}'/>"
            f"<text x='{tile_w // 2}' y='{tile_h // 2 + 40}' text-anchor='middle' "
            f"font-size='{max(14, font_size - 2)}' font-weight='700' letter-spacing='2' "
            f"fill='rgba({r},{g},{b},{opacity})'>{wm_text}</text>"
        )
    else:
        wm_pattern_inner = (
            f"<text x='{tile_w // 2}' y='{tile_h // 2}' text-anchor='middle' "
            f"font-size='{font_size}' font-weight='700' letter-spacing='2' "
            f"fill='rgba({r},{g},{b},{opacity})'>{wm_text}</text>"
        )

    return (
        f"<svg class='watermark-overlay' width='{w_px}' height='{h_px}' viewBox='0 0 {w_px} {h_px}' "
        "xmlns='http://www.w3.org/2000/svg'>\n"
        "  <defs>\n"
        f"    <pattern id='diag_wm' width='{tile_w}' height='{tile_h}' patternUnits='userSpaceOnUse' "
        f"patternTransform='rotate({angle_deg})'>\n"
        f"      {wm_pattern_inner}\n"
        "    </pattern>\n"
        "  </defs>\n"
        f"  <rect x='0' y='0' width='{w_px}' height='{h_px}' fill='url(#diag_wm)'/>\n"
        "</svg>"
    )


def build_xhs_showcase_html(
    defaults: dict[str, Any],
    order_cfg: dict[str, Any],
    wm_cfg: dict[str, Any],
    watermark_logo_dir: Path,
    output_dir: Path,
    dpi: int,
    prefix: str,
) -> str:
    w_px = int(defaults["showcase"]["width_px"])
    h_px = int(defaults["showcase"]["height_px"])
    bg_hex = str(defaults["showcase"].get("background_hex", "#F7F3EC"))
    wm_svg = build_watermark_svg_overlay(w_px, h_px, wm_cfg, order_cfg, watermark_logo_dir)
    piece_keys = list(defaults["pieces"].keys())
    primary_key = get_primary_piece_key(defaults)
    set_id = html.escape(str(defaults["set_id"]))
    main_cfg = defaults["pieces"][primary_key]
    main_cm = f"{int(main_cfg['trim_width_mm'] // 10)}×{int(main_cfg['trim_height_mm'] // 10)}cm"
    bleed_mm = int(main_cfg["bleed_mm"])

    # Dedicated 3-piece cake + spoon + fork layout for YS-01
    if set(piece_keys) == {"main_board", "left_spoon", "right_fork"}:
        preview_data: dict[str, dict[str, str]] = {}
        for piece_key, max_dim in [("main_board", 1200), ("left_spoon", 700), ("right_fork", 700)]:
            png_path = output_dir / f"{prefix}_{piece_key}_print.png"
            cut_svg = output_dir / f"{prefix}_{piece_key}_cutline.svg"
            vb, path_d = extract_cutline_path_d(cut_svg)
            vb_parts = vb.split()
            preview_data[piece_key] = {
                "img_uri": image_to_resized_data_uri(png_path, max_dim),
                "vb": vb,
                "vb_w": vb_parts[2],
                "vb_h": vb_parts[3],
                "path_d": path_d,
            }

        side_cfg = defaults["pieces"]["left_spoon"]
        side_cm = f"{int(side_cfg['trim_width_mm'] // 10)}×{int(side_cfg['trim_height_mm'] // 10)}cm"
        nickname = html.escape(str(order_cfg.get("baby_nickname") or defaults["typography"]["default_nickname"]))

        return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    width: {w_px}px;
    height: {h_px}px;
    overflow: hidden;
    background: radial-gradient(circle at 50% 28%, #FFFDF9 0%, {bg_hex} 75%, #EFE7D8 100%);
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    position: relative;
  }}
  .frame {{
    position: relative;
    width: 100%;
    height: 100%;
    padding: 56px 42px 46px 42px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .top-header {{ text-align: center; }}
  .pill {{
    display: inline-block;
    background: #E4F2FC;
    color: #356794;
    border: 1.5px solid #B5D7F3;
    border-radius: 999px;
    padding: 7px 22px;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 2px;
  }}
  .title {{ margin: 14px 0 6px 0; font-size: 38px; font-weight: 800; color: #2E567B; letter-spacing: 2px; }}
  .subtitle {{ font-size: 20px; color: #6B869E; letter-spacing: 1px; }}
  .stage {{
    position: relative;
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    padding: 16px 0;
  }}
  .board-wrap {{ filter: drop-shadow(0 18px 24px rgba(56, 86, 114, 0.22)); }}
  .board-side {{ width: 170px; margin-top: 130px; }}
  .board-main {{ width: 625px; }}
  .board-wrap svg {{ display: block; width: 100%; height: auto; }}
  .footer-card {{
    background: rgba(255, 253, 248, 0.92);
    border: 1.5px solid #D9E8F5;
    border-radius: 22px;
    padding: 18px 26px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .footer-left {{ color: #365C80; font-size: 22px; font-weight: 700; }}
  .footer-sub {{ color: #7890A6; font-size: 16.5px; font-weight: 500; margin-top: 4px; }}
  .footer-badge {{
    background: #6FA6D6;
    color: #FFFFFF;
    padding: 10px 18px;
    border-radius: 14px;
    font-size: 18px;
    font-weight: 700;
  }}
  .watermark-overlay {{ position: absolute; inset: 0; pointer-events: none; z-index: 99; }}
</style>
</head>
<body>
  <div class="frame">
    <div class="top-header">
      <div class="pill">{set_id} · 奶油蓝手绘蛋糕落地背景板</div>
      <div class="title">12月龄成长蛋糕 3件套</div>
      <div class="subtitle">代改宝宝昵称（示例：{nickname}）+ 12张月龄照精裁填入 · 含独立异形刀线</div>
    </div>

    <div class="stage">
      <div class="board-wrap board-side">
        <svg viewBox="{preview_data['left_spoon']['vb']}" xmlns="http://www.w3.org/2000/svg">
          <defs><clipPath id="xhs_clip_spoon"><path d="{preview_data['left_spoon']['path_d']}"/></clipPath></defs>
          <image href="{preview_data['left_spoon']['img_uri']}" x="0" y="0"
                 width="{preview_data['left_spoon']['vb_w']}" height="{preview_data['left_spoon']['vb_h']}"
                 clip-path="url(#xhs_clip_spoon)"/>
          <path d="{preview_data['left_spoon']['path_d']}" fill="none" stroke="#FFFFFF" stroke-width="5"/>
        </svg>
      </div>

      <div class="board-wrap board-main">
        <svg viewBox="{preview_data['main_board']['vb']}" xmlns="http://www.w3.org/2000/svg">
          <defs><clipPath id="xhs_clip_main"><path d="{preview_data['main_board']['path_d']}"/></clipPath></defs>
          <image href="{preview_data['main_board']['img_uri']}" x="0" y="0"
                 width="{preview_data['main_board']['vb_w']}" height="{preview_data['main_board']['vb_h']}"
                 clip-path="url(#xhs_clip_main)"/>
          <path d="{preview_data['main_board']['path_d']}" fill="none" stroke="#FFFFFF" stroke-width="10"/>
        </svg>
      </div>

      <div class="board-wrap board-side">
        <svg viewBox="{preview_data['right_fork']['vb']}" xmlns="http://www.w3.org/2000/svg">
          <defs><clipPath id="xhs_clip_fork"><path d="{preview_data['right_fork']['path_d']}"/></clipPath></defs>
          <image href="{preview_data['right_fork']['img_uri']}" x="0" y="0"
                 width="{preview_data['right_fork']['vb_w']}" height="{preview_data['right_fork']['vb_h']}"
                 clip-path="url(#xhs_clip_fork)"/>
          <path d="{preview_data['right_fork']['path_d']}" fill="none" stroke="#FFFFFF" stroke-width="5"/>
        </svg>
      </div>
    </div>

    <div class="footer-card">
      <div>
        <div class="footer-left">落地主板 {main_cm} + 左勺/右叉 {side_cm}</div>
        <div class="footer-sub">{dpi}DPI TIFF/JPG/PNG（单边{bleed_mm}mm出血）+ 1:1 矢量刀线（兼容CDR）+ 印前说明单</div>
      </div>
      <div class="footer-badge">成品印刷包交付</div>
    </div>
  </div>

  {wm_svg}
</body>
</html>
"""

    # Dedicated 3-piece open-notebook layout for YS-04 (left_page + right_page + 7 binder rings)
    if set(piece_keys) == {"left_page", "right_page", "standee_binder_rings"}:
        lp_png = output_dir / f"{prefix}_left_page_print.png"
        rp_png = output_dir / f"{prefix}_right_page_print.png"
        br_png = output_dir / f"{prefix}_standee_binder_rings_print.png"
        lp_vb, lp_d = extract_cutline_path_d(output_dir / f"{prefix}_left_page_cutline.svg")
        rp_vb, rp_d = extract_cutline_path_d(output_dir / f"{prefix}_right_page_cutline.svg")
        br_vb, br_d = extract_cutline_path_d(output_dir / f"{prefix}_standee_binder_rings_cutline.svg")
        lp_vbp, rp_vbp, br_vbp = lp_vb.split(), rp_vb.split(), br_vb.split()
        lp_uri = image_to_resized_data_uri(lp_png, 900)
        rp_uri = image_to_resized_data_uri(rp_png, 900)
        br_uri = image_to_resized_data_uri(br_png, 700)
        rec_raw = str(order_cfg.get("recipient") or order_cfg.get("baby_nickname") or "朋友").strip()
        rec_disp = html.escape(rec_raw if (rec_raw.startswith("[") and rec_raw.endswith("]")) else f"[{rec_raw}]")
        set_name = html.escape(str(defaults["set_name"]))
        return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; width: {w_px}px; height: {h_px}px; overflow: hidden;
    background: radial-gradient(circle at 50% 24%, #FFFDF9 0%, #F7F3EC 72%, #EDE5D7 100%);
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    position: relative;
  }}
  .frame {{
    position: relative; width: 100%; height: 100%; padding: 54px 42px 46px 42px;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .top-header {{ text-align: center; }}
  .pill {{
    display: inline-block; background: #FDECE9; color: #A62925; border: 1.5px solid #F0BDB8;
    border-radius: 999px; padding: 7px 22px; font-size: 20px; font-weight: 700; letter-spacing: 2px;
  }}
  .title {{ margin: 14px 0 6px 0; font-size: 38px; font-weight: 800; color: #24211E; letter-spacing: 2px; }}
  .subtitle {{ font-size: 20px; color: #6B625A; letter-spacing: 1px; }}
  .stage-nb {{
    flex: 1; display: flex; align-items: center; justify-content: center; gap: 24px; padding: 14px 0;
  }}
  .pages-pair {{ display: flex; align-items: center; gap: 18px; }}
  .page-card {{
    width: 350px; filter: drop-shadow(0 16px 24px rgba(52, 42, 34, 0.20));
    border-radius: 6px; overflow: hidden; background: #F6F3EC;
  }}
  .page-card svg {{ display: block; width: 100%; height: auto; }}
  .rings-col {{
    display: flex; flex-direction: column; align-items: center; gap: 10px;
  }}
  .rings-wrap {{
    width: 210px; padding: 14px 10px; background: rgba(255,255,255,0.88);
    border: 1.5px dashed #DFC9BE; border-radius: 14px;
    filter: drop-shadow(0 10px 16px rgba(52, 42, 34, 0.14));
  }}
  .rings-wrap svg {{ display: block; width: 100%; height: auto; }}
  .cap {{
    font-size: 14px; font-weight: 700; color: #7C302B; background: rgba(255,253,248,0.9);
    padding: 4px 12px; border-radius: 999px; border: 1px solid #EED5D0; white-space: nowrap;
  }}
  .footer-card {{
    background: rgba(255, 253, 248, 0.94); border: 1.5px solid #E6DCD0; border-radius: 22px;
    padding: 18px 26px; display: flex; justify-content: space-between; align-items: center;
  }}
  .footer-left {{ color: #24211E; font-size: 21px; font-weight: 700; }}
  .footer-sub {{ color: #6E655D; font-size: 16px; font-weight: 500; margin-top: 4px; }}
  .footer-badge {{
    background: #B82925; color: #FFFFFF; padding: 10px 18px; border-radius: 14px; font-size: 18px; font-weight: 700;
  }}
  .watermark-overlay {{ position: absolute; inset: 0; pointer-events: none; z-index: 99; }}
</style>
</head>
<body>
  <div class="frame">
    <div class="top-header">
      <div class="pill">{set_id} · {set_name}</div>
      <div class="title">{set_name} 3件套</div>
      <div class="subtitle">改字定制款（示例称呼：{rec_disp}）· 左右双页 100×200cm + 7根彩色活页环配件</div>
    </div>
    <div class="stage-nb">
      <div class="pages-pair">
        <div class="page-card">
          <svg viewBox="{lp_vb}" xmlns="http://www.w3.org/2000/svg">
            <defs><clipPath id="xhs_clip_lp"><path d="{lp_d}"/></clipPath></defs>
            <image href="{lp_uri}" x="0" y="0" width="{lp_vbp[2]}" height="{lp_vbp[3]}" clip-path="url(#xhs_clip_lp)"/>
          </svg>
        </div>
        <div class="page-card">
          <svg viewBox="{rp_vb}" xmlns="http://www.w3.org/2000/svg">
            <defs><clipPath id="xhs_clip_rp"><path d="{rp_d}"/></clipPath></defs>
            <image href="{rp_uri}" x="0" y="0" width="{rp_vbp[2]}" height="{rp_vbp[3]}" clip-path="url(#xhs_clip_rp)"/>
          </svg>
        </div>
      </div>
      <div class="rings-col">
        <div class="rings-wrap">
          <svg viewBox="{br_vb}" xmlns="http://www.w3.org/2000/svg">
            <defs><clipPath id="xhs_clip_br"><path d="{br_d}"/></clipPath></defs>
            <image href="{br_uri}" x="0" y="0" width="{br_vbp[2]}" height="{br_vbp[3]}" clip-path="url(#xhs_clip_br)"/>
          </svg>
        </div>
        <div class="cap">7根活页环配件 · 48×120cm</div>
      </div>
    </div>
    <div class="footer-card">
      <div>
        <div class="footer-left">左/右双页各 100×200cm + 7根彩色活页环独立刀线</div>
        <div class="footer-sub">{dpi}DPI TIFF/JPG/PNG（单边{bleed_mm}mm出血）+ 1:1 矢量刀线（兼容CDR）+ 印前说明单</div>
      </div>
      <div class="footer-badge">成品印刷包交付</div>
    </div>
  </div>
  {wm_svg}
</body>
</html>
"""

    # Generic gallery layout for multi-piece sets (e.g. YS-02, YS-03, YS-05, YS-06, YS-07)
    # Link automatically with config/menu_catalog.json for unified title / category / pricing metadata
    project_root = get_project_root()
    catalog_path = project_root / "config" / "menu_catalog.json"
    catalog_item: dict[str, Any] = {}
    if catalog_path.exists():
        try:
            cat_data = load_json(catalog_path)
            for it in cat_data.get("items") or []:
                if str(it.get("set_id", "")).upper() == str(defaults["set_id"]).upper():
                    catalog_item = it
                    break
        except Exception:
            catalog_item = {}

    # Embed SIL OFL sans-serif Chinese font (NotoSansSC-Bold.ttf) for razor-crisp labels
    sans_font_css = ""
    sans_family = "'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', sans-serif"
    for cand_f in ("NotoSansSC-Bold.ttf", "ResourceHanRoundedCN-Bold.ttf"):
        fp = project_root / "assets" / "fonts" / cand_f
        if fp.exists():
            b64_f = base64.b64encode(fp.read_bytes()).decode("ascii")
            sans_font_css = (
                f"@font-face {{ font-family: 'XhsSpecSans'; src: url('data:font/ttf;base64,{b64_f}') format('truetype'); "
                f"font-weight: 400 900; font-style: normal; }}\n"
            )
            sans_family = "'XhsSpecSans', 'Microsoft YaHei', 'PingFang SC', sans-serif"
            break

    dual_main_keys = [k for k in ((defaults.get("showcase") or {}).get("dual_main_keys") or []) if k in piece_keys]
    if len(dual_main_keys) == 2:
        side_keys = [k for k in piece_keys if k not in dual_main_keys]
    else:
        dual_main_keys = []
        side_keys = [k for k in piece_keys if k != primary_key]
    main_png = output_dir / f"{prefix}_{primary_key}_print.png"
    main_cut_svg = output_dir / f"{prefix}_{primary_key}_cutline.svg"
    main_vb, main_d = extract_cutline_path_d(main_cut_svg)
    main_vb_parts = main_vb.split()
    main_uri = image_to_resized_data_uri(main_png, 1100)

    is_single_piece = len(piece_keys) == 1
    is_dual_only = len(dual_main_keys) == 2 and len(side_keys) == 0
    is_rect_main = main_cfg.get("cutline_type") == "rectangle"
    total_slots = get_total_photo_slots(defaults)
    sku_mode = get_sku_mode(defaults)
    has_install_specs = any(bool(pc.get("install_mode")) for pc in defaults["pieces"].values())

    main_short = str(main_cfg.get("short_label") or main_cfg.get("label") or "主背景板").split("（")[0].strip()
    main_dim_disp = str(main_cfg.get("display_dim") or main_cm)
    main_install = str(main_cfg.get("install_mode") or "").strip()
    hide_fixed_dims = bool((defaults.get("showcase") or {}).get("hide_fixed_dimensions", False))

    if is_single_piece:
        sub_desc = (
            f"照片定制单板（净尺寸 {main_dim_disp}，不含出血）：含 {total_slots} 个圆形照片位 + 动态改字"
            if sku_mode == "photo_custom"
            else f"单板成品（净尺寸 {main_dim_disp}，不含出血）· 标配 1:1 矢量刀线（兼容CDR）"
        )
    elif hide_fixed_dims:
        sub_desc = f"全套 {len(piece_keys)} 块 KT 板独立拆件总览 · 尺寸成交后按场地等比定制 · 标配 1:1 矢量刀线"
    elif has_install_specs:
        sub_desc = f"全套 {len(piece_keys)} 块 KT 板净尺寸拆件总览（标注均为净尺寸，不含单边 {bleed_mm}mm 出血）"
    else:
        sub_desc = (
            f"照片定制 {len(piece_keys)}件套：含 {total_slots} 个圆形照片槽 + 定制文字 · 标配 1:1 矢量刀线"
            if sku_mode == "photo_custom"
            else f"固定成品套装：主背景板（{main_cm}）+ {len(side_keys)}件独立异形立牌 · 含 1:1 矢量刀线"
        )

    standees_html = []
    use_grid_standees = len(side_keys) >= 5
    compact_row = len(side_keys) >= 4
    for idx, skey in enumerate(side_keys, start=1):
        s_png = output_dir / f"{prefix}_{skey}_print.png"
        s_svg = output_dir / f"{prefix}_{skey}_cutline.svg"
        svb, sd = extract_cutline_path_d(s_svg)
        svb_parts = svb.split()
        suri = image_to_resized_data_uri(s_png, 700)
        scfg = defaults["pieces"][skey]
        s_cm = str(scfg.get("display_dim") or f"{int(scfg['trim_width_mm']//10)}×{int(scfg['trim_height_mm']//10)}cm")
        s_name = str(scfg.get("short_label") or scfg["label"]).split("（")[0].strip()
        s_inst = str(scfg.get("install_mode") or "").strip()
        if use_grid_standees:
            rel_h = 152
        else:
            rel_h = max(155, min(285 if has_install_specs else 310, int(round(float(scfg["trim_height_mm"]) * (0.26 if has_install_specs else 0.29)))))
        if s_inst and hide_fixed_dims:
            cap_inner = (
                f"<div class='cap-line1'>{html.escape(s_name)}</div>"
                f"<div class='cap-line2'>{html.escape(s_inst)} · 1:1 异形刀线</div>"
            )
            cap_cls = "standee-cap-2line"
        elif s_inst:
            cap_inner = (
                f"<div class='cap-line1'>{html.escape(s_name)}</div>"
                f"<div class='cap-line2'>{html.escape(s_cm)} · {html.escape(s_inst)}</div>"
            )
            cap_cls = "standee-cap-2line"
        else:
            cap_inner = f"{html.escape(scfg['label'])} · {html.escape(s_cm)}"
            cap_cls = "standee-cap"
        standees_html.append(
            f"<div class='standee-item'>"
            f"  <div class='standee-svg-wrap' style='height:{rel_h}px;'>"
            f"    <svg viewBox='{svb}' style='height:100%;width:auto;' xmlns='http://www.w3.org/2000/svg'>"
            f"      <defs><clipPath id='xhs_clip_s{idx}'><path d='{sd}'/></clipPath></defs>"
            f"      <image href='{suri}' x='0' y='0' width='{svb_parts[2]}' height='{svb_parts[3]}' clip-path='url(#xhs_clip_s{idx})'/>"
            f"      <path d='{sd}' fill='none' stroke='#FFFFFF' stroke-width='6'/>"
            f"    </svg>"
            f"  </div>"
            f"  <div class='{cap_cls}'>{cap_inner}</div>"
            f"</div>"
        )

    set_name = html.escape(str(catalog_item.get("title") or defaults["set_name"]))
    total_cnt = len(piece_keys)
    title_text = f"{set_name}" if is_single_piece else f"{set_name} {total_cnt}件套"
    if main_install and hide_fixed_dims:
        main_cap_html = (
            f"<div class='main-spec-pill'><span class='ms-name'>{html.escape(main_short)}</span>"
            f"<span class='ms-sep'>｜</span><span class='ms-inst'>{html.escape(main_install)} · 按场地定制尺寸</span></div>"
        )
    elif main_install:
        main_cap_html = (
            f"<div class='main-spec-pill'><span class='ms-name'>{html.escape(main_short)}</span>"
            f"<span class='ms-sep'>·</span><span class='ms-dim'>{html.escape(main_dim_disp)}（净尺寸）</span>"
            f"<span class='ms-sep'>｜</span><span class='ms-inst'>{html.escape(main_install)}</span></div>"
        )
    else:
        main_cap_html = ""
    footer_left_text = (
        f"落地主背景板 {main_dim_disp}（标准矩形裁切）"
        if is_single_piece
        else (
            f"全套 {total_cnt} 块 KT 板独立成品稿 · 尺寸成交后按场地等比定制"
            if hide_fixed_dims
            else (
                f"净尺寸总览：主板 {main_dim_disp} + {len(side_keys)} 件异形立牌/圆牌（不含出血）"
                if has_install_specs
                else f"主背景板 {main_cm} + {len(side_keys)}件异形立牌"
            )
        )
    )
    standees_cls = "standees-grid" if use_grid_standees else "standees-row"
    standees_block_html = (
        ""
        if (is_single_piece or len(side_keys) == 0)
        else f'<div class="{standees_cls}">{"".join(standees_html)}</div>'
    )
    main_stroke_svg = "" if is_rect_main else f"<path d='{main_d}' fill='none' stroke='#FFFFFF' stroke-width='10'/>"

    if len(dual_main_keys) == 2:
        dm_cards = []
        for dm_idx, dm_key in enumerate(dual_main_keys):
            dm_cfg = defaults["pieces"][dm_key]
            dm_png = output_dir / f"{prefix}_{dm_key}_print.png"
            dm_svg = output_dir / f"{prefix}_{dm_key}_cutline.svg"
            dm_vb, dm_d = extract_cutline_path_d(dm_svg)
            dm_vbp = dm_vb.split()
            dm_uri = image_to_resized_data_uri(dm_png, 900)
            dm_short = str(dm_cfg.get("short_label") or dm_cfg["label"]).split("（")[0].strip()
            dm_inst = str(dm_cfg.get("install_mode") or "落地支架").strip()
            dm_stroke = "" if dm_cfg.get("cutline_type") == "rectangle" else f"<path d='{dm_d}' fill='none' stroke='#FFFFFF' stroke-width='8'/>"
            dm_cap = (
                f"<div class='standee-cap-2line'><div class='cap-line1'>{html.escape(dm_short)}</div>"
                f"<div class='cap-line2'>{html.escape(dm_inst)} · 1:1 异形刀线</div></div>"
            )
            dm_cards.append(
                f"<div class='dual-main-item'>"
                f"  <div class='dual-main-svg-wrap'>"
                f"    <svg viewBox='{dm_vb}' xmlns='http://www.w3.org/2000/svg'>"
                f"      <defs><clipPath id='xhs_clip_dm{dm_idx}'><path d='{dm_d}'/></clipPath></defs>"
                f"      <image href='{dm_uri}' x='0' y='0' width='{dm_vbp[2]}' height='{dm_vbp[3]}' clip-path='url(#xhs_clip_dm{dm_idx})'/>"
                f"      {dm_stroke}"
                f"    </svg>"
                f"  </div>"
                f"  {dm_cap}"
                f"</div>"
            )
        top_main_stage_html = f"<div class='dual-mains-row'>{''.join(dm_cards)}</div>"
    else:
        top_main_stage_html = (
            f"<div class='main-block'>"
            f"  <div class='main-poster'>"
            f"    <svg viewBox='{main_vb}' xmlns='http://www.w3.org/2000/svg'>"
            f"      <defs><clipPath id='xhs_clip_main_fixed'><path d='{main_d}'/></clipPath></defs>"
            f"      <image href='{main_uri}' x='0' y='0' width='{main_vb_parts[2]}' height='{main_vb_parts[3]}' clip-path='url(#xhs_clip_main_fixed)'/>"
            f"      {main_stroke_svg}"
            f"    </svg>"
            f"  </div>"
            f"  {main_cap_html}"
            f"</div>"
        )
    if is_single_piece:
        main_poster_w = "650px"
    else:
        main_aspect = float(main_cfg["canvas_width_mm"]) / max(1.0, float(main_cfg["canvas_height_mm"]))
        if main_aspect >= 1.25 and not use_grid_standees:
            base_w = 820
        else:
            base_w = 430 if use_grid_standees else (470 if is_rect_main else 540)
        max_h_cap = 450.0 if use_grid_standees else (550.0 if has_install_specs else 610.0)
        capped_w = min(base_w, int(round(max_h_cap * main_aspect)))
        main_poster_w = f"{max(240, capped_w)}px"
    row_gap_px = "10px" if compact_row else "14px"
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  {sans_font_css}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    width: {w_px}px;
    height: {h_px}px;
    overflow: hidden;
    background: radial-gradient(circle at 50% 24%, #FFFDF9 0%, #F9F2EC 70%, #F1E5DC 100%);
    font-family: {sans_family};
    position: relative;
  }}
  .frame {{
    position: relative;
    width: 100%;
    height: 100%;
    padding: 50px 36px 42px 36px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .top-header {{ text-align: center; }}
  .pill {{
    display: inline-block;
    background: #FDECE9;
    color: #A63429;
    border: 1.5px solid #F2BEB7;
    border-radius: 999px;
    padding: 7px 22px;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 2px;
  }}
  .title {{ margin: 12px 0 6px 0; font-size: 38px; font-weight: 800; color: #7C241B; letter-spacing: 2px; }}
  .subtitle {{ font-size: 19px; color: #8D5B54; letter-spacing: 0.8px; }}
  .stage-fixed {{
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 14px;
    padding: 8px 0;
  }}
  .main-block {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
  }}
  .dual-mains-row {{
    width: 100%;
    display: flex;
    align-items: flex-end;
    justify-content: center;
    gap: 24px;
    padding: 0 8px;
  }}
  .dual-main-item {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }}
  .dual-main-svg-wrap {{
    height: {"740px" if is_dual_only else "455px"};
    display: flex;
    align-items: flex-end;
    justify-content: center;
    filter: drop-shadow(0 16px 24px rgba(95, 42, 34, 0.22));
  }}
  .dual-main-svg-wrap svg {{
    display: block;
    max-height: 100%;
    max-width: 470px;
    width: auto;
    height: 100%;
  }}
  .main-poster {{
    width: {main_poster_w};
    filter: drop-shadow(0 16px 24px rgba(95, 42, 34, 0.22));
    border-radius: 8px;
    overflow: hidden;
  }}
  .main-poster svg {{ display: block; width: 100%; height: auto; }}
  .main-spec-pill {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 253, 249, 0.94);
    border: 1.4px solid #EBC7C0;
    border-radius: 999px;
    padding: 6px 18px;
    font-size: 16px;
    font-weight: 700;
    color: #7C241B;
    box-shadow: 0 4px 12px rgba(124, 36, 27, 0.08);
    white-space: nowrap;
  }}
  .ms-dim {{ color: #B82E22; font-weight: 800; }}
  .ms-sep {{ color: #D4A7A0; }}
  .ms-inst {{ color: #6E4A44; font-weight: 600; }}
  .standees-row {{
    width: 100%;
    display: flex;
    align-items: flex-end;
    justify-content: space-evenly;
    gap: {row_gap_px};
    padding: 4px 4px 0 4px;
  }}
  .standees-grid {{
    width: 100%;
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px 14px;
    padding: 4px 12px 0 12px;
    align-items: end;
    justify-items: center;
  }}
  .standee-item {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
    min-width: 0;
  }}
  .standee-svg-wrap {{
    display: flex;
    align-items: flex-end;
    justify-content: center;
    filter: drop-shadow(0 12px 18px rgba(95, 42, 34, 0.20));
  }}
  .standee-cap {{
    font-size: 13.5px;
    font-weight: 600;
    color: #824B44;
    background: rgba(255, 252, 248, 0.85);
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid #EED6D1;
    white-space: nowrap;
  }}
  .standee-cap-2line {{
    background: rgba(255, 253, 249, 0.94);
    border: 1.2px solid #ECD0CA;
    border-radius: 14px;
    padding: 6px 12px;
    text-align: center;
    box-shadow: 0 4px 10px rgba(124, 36, 27, 0.07);
    white-space: nowrap;
  }}
  .cap-line1 {{
    font-size: 14.5px;
    font-weight: 800;
    color: #7C241B;
    line-height: 1.3;
  }}
  .cap-line2 {{
    font-size: 13px;
    font-weight: 600;
    color: #A63B2F;
    line-height: 1.35;
    margin-top: 2px;
  }}
  .footer-card {{
    background: rgba(255, 253, 248, 0.92);
    border: 1.5px solid #EED5D0;
    border-radius: 22px;
    padding: 18px 26px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .footer-left {{ color: #7C241B; font-size: 21px; font-weight: 700; }}
  .footer-sub {{ color: #90615B; font-size: 16px; font-weight: 500; margin-top: 4px; }}
  .footer-badge {{
    background: #C44336;
    color: #FFFFFF;
    padding: 10px 18px;
    border-radius: 14px;
    font-size: 18px;
    font-weight: 700;
  }}
  .watermark-overlay {{ position: absolute; inset: 0; pointer-events: none; z-index: 99; }}
</style>
</head>
<body>
  <div class="frame">
    <div class="top-header">
      <div class="pill">{set_id} · {set_name}</div>
      <div class="title">{title_text}</div>
      <div class="subtitle">{sub_desc}</div>
    </div>

    <div class="stage-fixed">
      {top_main_stage_html}
      {standees_block_html}
    </div>

    <div class="footer-card">
      <div>
        <div class="footer-left">{footer_left_text}</div>
        <div class="footer-sub">{dpi}DPI TIFF/JPG/PNG（单边{bleed_mm}mm出血）+ 1:1 矢量刀线（兼容CDR）+ 印前说明单</div>
      </div>
      <div class="footer-badge">成品印刷包交付</div>
    </div>
  </div>

  {wm_svg}
</body>
</html>
"""


def build_ref_watermark_html(img_data_uri: str, w_px: int, h_px: int, wm_svg: str) -> str:
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  html, body {{
    margin: 0; padding: 0; width: {w_px}px; height: {h_px}px; overflow: hidden;
    position: relative; background: #FFFFFF;
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
  }}
  .bg-photo {{ display: block; width: {w_px}px; height: {h_px}px; object-fit: cover; }}
  .watermark-overlay {{ position: absolute; inset: 0; pointer-events: none; z-index: 99; }}
</style>
</head>
<body>
  <img class="bg-photo" src="{img_data_uri}" alt="ref"/>
  {wm_svg}
</body>
</html>
"""


def pack_delivery_zip(
    project_root: Path,
    defaults: dict[str, Any],
    set_id: str,
    order_id: str,
    output_dir: Path,
    zip_path: Path,
    prefix: str,
) -> None:
    """Pack strictly whitelisted buyer deliverables (PNG/JPG/TIFF + PDF/SVG cutlines + print guide)."""
    whitelist = expected_delivery_whitelist(defaults, set_id, order_id, output_dir)
    for src, _ in whitelist:
        if not src.exists():
            raise FileNotFoundError(f"Expected deliverable missing before zipping: {src}")

    forbidden_hash_map = collect_forbidden_hashes(project_root, set_id, order_id)

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arcname in whitelist:
            violations = validate_delivery_member(arcname, sha256_file(src), defaults, forbidden_hash_map)
            if violations:
                raise RuntimeError(f"SECURITY BLOCK: {'; '.join(violations)}")
            zf.write(src, arcname=arcname)


def run_pack_and_watermark(project_root: Path, set_id: str, order_id: str) -> None:
    _, defaults = load_sku_defaults(project_root, set_id)
    wm_cfg = load_json(project_root / "assets" / "watermark_logo" / "watermark_config.json")

    op = get_order_paths(project_root, set_id, order_id)
    ref_dir = op["ref_dir"]
    order_cfg = load_json(op["order_json"])
    output_dir = op["output_dir"]

    manifest = load_json(op["manifest_json"]) if op["manifest_json"].exists() else {}
    dpi = int(manifest.get("dpi") or order_cfg.get("dpi") or defaults["dpi"])

    set_clean = set_id.replace("-", "")
    prefix = order_prefix(set_id, order_id)
    w_px = int(defaults["showcase"]["width_px"])
    h_px = int(defaults["showcase"]["height_px"])

    guide_txt_path = output_dir / f"{prefix}_print_guide.txt"
    guide_pdf_path = output_dir / f"{prefix}_print_guide.pdf"
    guide_txt = build_print_guide_text(defaults, order_cfg, manifest, dpi, prefix)
    guide_txt_path.write_text(guide_txt, encoding="utf-8")

    guide_html = build_print_guide_html(defaults, order_cfg, manifest, dpi, prefix)
    xhs_html = build_xhs_showcase_html(
        defaults=defaults,
        order_cfg=order_cfg,
        wm_cfg=wm_cfg,
        watermark_logo_dir=project_root / "assets" / "watermark_logo",
        output_dir=output_dir,
        dpi=dpi,
        prefix=prefix,
    )

    xhs_dir = op["xhs_dir"]
    xhs_dir.mkdir(parents=True, exist_ok=True)
    xhs_png_path = op["xhs_showcase"]

    ref_images = (
        sorted(
            [p for p in ref_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=natural_sort_key,
        )
        if ref_dir.exists()
        else []
    )
    wm_svg = build_watermark_svg_overlay(
        w_px, h_px, wm_cfg, order_cfg, project_root / "assets" / "watermark_logo"
    )

    for stale in xhs_dir.glob(f"{set_clean}_ref_*_xhs_wm.png"):
        if stale.is_file():
            stale.unlink()

    exported_refs: list[Path] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()

        pdf_page = browser.new_page()
        pdf_page.set_content(guide_html, wait_until="load")
        pdf_page.pdf(
            path=str(guide_pdf_path),
            format="A4",
            print_background=True,
            margin={"top": "14mm", "right": "14mm", "bottom": "14mm", "left": "14mm"},
        )
        pdf_page.close()

        xhs_page = browser.new_page(viewport={"width": w_px, "height": h_px}, device_scale_factor=1)
        xhs_page.set_content(xhs_html, wait_until="load")
        raw_png = xhs_page.screenshot(type="png", full_page=False)
        with Image.open(io.BytesIO(raw_png)) as im:
            rgb = im.convert("RGB")
            if rgb.size != (w_px, h_px):
                rgb = rgb.resize((w_px, h_px), Image.Resampling.LANCZOS)
            rgb.save(xhs_png_path, format="PNG", optimize=True)

        for idx, ref_img in enumerate(ref_images, start=1):
            safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", ref_img.stem).strip("_") or f"img_{idx:02d}"
            out_ref_wm = xhs_dir / f"{set_clean}_ref_{idx:02d}_{safe_stem}_xhs_wm.png"
            data_uri = image_to_cover_3x4_data_uri(ref_img, w_px, h_px)
            ref_html = build_ref_watermark_html(data_uri, w_px, h_px, wm_svg)
            xhs_page.set_content(ref_html, wait_until="load")
            raw_ref_png = xhs_page.screenshot(type="png", full_page=False)
            with Image.open(io.BytesIO(raw_ref_png)) as im:
                rgb = im.convert("RGB")
                if rgb.size != (w_px, h_px):
                    rgb = rgb.resize((w_px, h_px), Image.Resampling.LANCZOS)
                rgb.save(out_ref_wm, format="PNG", optimize=True)
            exported_refs.append(out_ref_wm)

        xhs_page.close()
        browser.close()

    print(f"[DONE] Print guide generated: {guide_pdf_path.name}, {guide_txt_path.name}")
    print(f"[DONE] 3:4 Watermarked XHS composite showcase generated: {xhs_png_path}")
    if exported_refs:
        print(f"[DONE] Batch-watermarked {len(exported_refs)} ref image(s) from 01_ref/ -> 04_showcase_xhs/:")
        for p_out in exported_refs:
            print(f"       - {p_out.name}")

    zip_path = op["delivery_zip"]
    pack_delivery_zip(
        project_root=project_root,
        defaults=defaults,
        set_id=set_id,
        order_id=order_id,
        output_dir=output_dir,
        zip_path=zip_path,
        prefix=prefix,
    )
    print(f"[DONE] Buyer delivery ZIP packed (Way-A isolated): {zip_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate print guide, XHS watermarked showcase(s), and buyer ZIP.")
    parser.add_argument("--order", required=True, help="Order ID folder name under 03_orders/ (e.g. TEST_001)")
    parser.add_argument("--set", dest="set_id", default="YS-01", help="Product set ID (default: YS-01)")
    args = parser.parse_args()

    project_root = get_project_root()
    run_pack_and_watermark(project_root=project_root, set_id=args.set_id, order_id=args.order)
    return 0


if __name__ == "__main__":
    sys.exit(main())
