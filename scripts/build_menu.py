#!/usr/bin/env python3
"""
build_menu.py - Offline Static Electronic Catalog Builder for FORM & MOOD · 形绪视觉.

Strictly enforces Way-A security isolation:
  - Reads engineering specs ONLY from config/ys*_defaults.json
  - Reads operational fields ONLY from config/menu_catalog.json
  - Sources cover images EXCLUSIVELY from sets/<SKU>/04_showcase_xhs/ (NEVER reads
    00_raw_ingest/, 01_ref/, 02_master/, or 03_orders/output_print/)
  - Compresses covers to lightweight RGB JPG (max edge <= 1080px, quality=85) in
    menu_site/images/<slug>_cover.jpg
  - Emits 100% offline, zero-CDN, zero-external-link menu_site/index.html
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from common import (
    assert_path_within,
    discover_sku_configs,
    get_project_root,
    get_set_paths,
    get_sku_mode,
    get_total_photo_slots,
    load_json,
    natural_sort_key,
    sku_slug,
)

MAX_IMAGE_EDGE_PX = 960
JPG_QUALITY = 80


def resolve_watermarked_cover(project_root: Path, set_id: str, cover_override: str = "") -> Path:
    """
    Strictly locate a watermarked showcase image inside sets/<SET_ID>/04_showcase_xhs/.
    Refuses any path outside 04_showcase_xhs/.
    """
    xhs_dir = get_set_paths(project_root, set_id)["xhs_dir"].resolve()
    if not xhs_dir.exists():
        raise FileNotFoundError(
            f"Watermarked showcase directory missing for {set_id}: {xhs_dir}. "
            f"Run run_order.py --set {set_id} --order TEST_001 first."
        )

    if cover_override:
        cand = assert_path_within(xhs_dir / cover_override, xhs_dir, label="cover_filename")
        if not cand.exists():
            raise FileNotFoundError(f"Configured cover_filename not found in 04_showcase_xhs/: {cand}")
        return cand

    # Priority 1: composite showcase (*_xhs_showcase.png)
    showcases = sorted(xhs_dir.glob("*_xhs_showcase.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    if showcases:
        return showcases[0]

    # Priority 2: batch watermarked concept image (*_xhs_wm.png)
    wm_imgs = sorted(xhs_dir.glob("*_xhs_wm.png"), key=lambda p: natural_sort_key(p.name))
    if wm_imgs:
        return wm_imgs[0]

    raise FileNotFoundError(
        f"No watermarked showcase image (*_xhs_showcase.png / *_xhs_wm.png) found in {xhs_dir}."
    )


def resolve_scene_preview(project_root: Path, set_id: str) -> Path | None:
    """
    Locate optional watermarked studio scene preview strictly inside
    sets/<SET_ID>/04_showcase_xhs/scene_mockups/<SKU_NODASH>_scene_preview.jpg.
    Returns None if not yet generated (automatic fallback to flat showcase).
    """
    xhs_dir = get_set_paths(project_root, set_id)["xhs_dir"].resolve()
    sku_nodash = set_id.replace("-", "").upper()
    cand = xhs_dir / "scene_mockups" / f"{sku_nodash}_scene_preview.jpg"
    if not cand.exists():
        return None
    return assert_path_within(cand, xhs_dir, label="scene_preview")


def compress_image_to_base64_and_file(src_path: Path, dst_path: Path) -> tuple[str, dict[str, Any]]:
    """
    Compress a watermarked showcase/scene image to mobile-friendly RGB JPG
    (max edge <= MAX_IMAGE_EDGE_PX, quality=JPG_QUALITY), save to dst_path,
    and return (data_uri, metadata_dict) for 100% single-file offline embedding.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = img.size
        if max(w, h) > MAX_IMAGE_EDGE_PX:
            img.thumbnail((MAX_IMAGE_EDGE_PX, MAX_IMAGE_EDGE_PX), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(
            buf,
            format="JPEG",
            quality=JPG_QUALITY,
            optimize=True,
            progressive=True,
        )
        jpg_bytes = buf.getvalue()
        out_w, out_h = img.size
    dst_path.write_bytes(jpg_bytes)
    size_kb = round(len(jpg_bytes) / 1024, 1)
    data_uri = "data:image/jpeg;base64," + base64.b64encode(jpg_bytes).decode("ascii")
    return data_uri, {"width": out_w, "height": out_h, "size_kb": size_kb, "source": src_path.name}


def build_product_records(
    project_root: Path,
    catalog_cfg: dict[str, Any],
    sku_configs: dict[str, dict[str, Any]],
    images_dir: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Merge menu_catalog.json + ys*_defaults.json and export compressed cover JPGs."""
    records: list[dict[str, Any]] = []
    hidden_ids: list[str] = []
    kept_image_names: set[str] = set()

    raw_items = list(catalog_cfg.get("items") or [])
    raw_items.sort(key=lambda it: (int(it.get("sort_order", 999)), str(it.get("set_id", ""))))

    for item in raw_items:
        set_id = str(item.get("set_id") or "").strip()
        if not set_id:
            continue
        if not bool(item.get("visible", True)):
            hidden_ids.append(set_id)
            continue

        eng = sku_configs.get(set_id.upper())
        if eng is None:
            raise FileNotFoundError(
                f"SKU '{set_id}' listed in menu_catalog.json has no matching config/ys*_defaults.json."
            )

        slug = sku_slug(set_id)
        src_spec = resolve_watermarked_cover(project_root, set_id, str(item.get("cover_filename") or "").strip())
        dst_spec_name = f"{slug}_spec.jpg"
        spec_data_uri, spec_meta = compress_image_to_base64_and_file(src_spec, images_dir / dst_spec_name)
        kept_image_names.add(dst_spec_name)

        src_scene = resolve_scene_preview(project_root, set_id)
        scene_data_uri = ""
        scene_meta: dict[str, Any] | None = None
        if src_scene is not None:
            dst_scene_name = f"{slug}_scene.jpg"
            scene_data_uri, scene_meta = compress_image_to_base64_and_file(src_scene, images_dir / dst_scene_name)
            kept_image_names.add(dst_scene_name)

        # Keep JSON lean: avoid duplicating Base64 strings; JS picks scene_src with spec_src fallback
        primary_cover_meta = scene_meta if scene_meta is not None else spec_meta

        pieces_list: list[dict[str, Any]] = []
        total_photo_slots = 0
        for pkey, pcfg in (eng.get("pieces") or {}).items():
            slots = pcfg.get("photo_slots") or []
            total_photo_slots += len(slots)
            cut_type = "标准矩形裁切" if pcfg.get("cutline_type") == "rectangle" else "1:1 异形闭合刀线"
            pieces_list.append(
                {
                    "key": pkey,
                    "label": str(pcfg.get("label") or pkey),
                    "trim_mm": f"{int(pcfg['trim_width_mm'])} × {int(pcfg['trim_height_mm'])} mm",
                    "trim_cm": f"{int(pcfg['trim_width_mm'] // 10)} × {int(pcfg['trim_height_mm'] // 10)} cm",
                    "canvas_mm": f"{int(pcfg['canvas_width_mm'])} × {int(pcfg['canvas_height_mm'])} mm",
                    "bleed_mm": int(pcfg.get("bleed_mm", eng.get("bleed_mm", 10))),
                    "cut_type": cut_type,
                }
            )

        total_photo_slots = get_total_photo_slots(eng)
        sku_mode = get_sku_mode(eng)
        has_photo_slots = sku_mode == "photo_custom"
        has_dynamic_text = sku_mode in ("photo_custom", "text_only", "text_custom")
        dpi = int(eng.get("dpi", 100))
        bleed_mm = int(eng.get("bleed_mm", 10))

        deliverables = [
            f"{len(pieces_list)} 件套高清印刷成品图（{dpi} DPI 无 Alpha RGB，含单边 {bleed_mm}mm 出血；同步提供 TIFF LZW / JPG / PNG 三格式）",
            f"{len(pieces_list)} 组 1:1 闭合矢量刀线（PDF + SVG 双格式，兼容 CorelDRAW / 巡边雕刻机）",
            "印前交付说明单（PDF + TXT，直接转发广告喷绘店/快印店即可制作）",
        ]
        if has_photo_slots or has_dynamic_text:
            custom_parts = []
            if has_dynamic_text:
                custom_parts.append("代改专属称呼/昵称")
            if has_photo_slots:
                custom_parts.append(f"{total_photo_slots} 张照片精裁填入")
            custom_summary = " + ".join(custom_parts) if has_photo_slots else "改字定制款（代改专属称呼，无需提供照片）"
        else:
            custom_summary = "固定成品电子包（无需改字填图，拍下即发）"

        tags = [str(t).strip() for t in (item.get("tags") or []) if str(t).strip()]
        category = str(item.get("category") or "").strip()

        records.append(
            {
                "set_id": set_id,
                "title": str(item.get("title") or eng.get("set_name") or set_id),
                "subtitle": str(item.get("subtitle") or custom_summary),
                "category": category,
                "tags": tags,
                "badge": str(item.get("badge") or ("照片定制款" if has_photo_slots else "固定成品款")),
                "price": str(item.get("price") or "私信询价"),
                "description": str(item.get("description") or ""),
                "scene_src": scene_data_uri,
                "spec_src": spec_data_uri,
                "has_scene": bool(scene_data_uri),
                "cover_meta": primary_cover_meta,
                "scene_meta": scene_meta,
                "spec_meta": spec_meta,
                "dpi": dpi,
                "bleed_mm": bleed_mm,
                "piece_count": len(pieces_list),
                "pieces": pieces_list,
                "has_photo_slots": has_photo_slots,
                "photo_slot_count": total_photo_slots,
                "has_dynamic_text": has_dynamic_text,
                "custom_summary": custom_summary,
                "deliverables": deliverables,
            }
        )

    # Clean stale images in menu_site/images/ from removed or hidden SKUs
    if images_dir.exists():
        for existing in images_dir.glob("*.jpg"):
            if existing.name not in kept_image_names:
                existing.unlink()

    return records, hidden_ids


def render_offline_html(catalog_cfg: dict[str, Any], products: list[dict[str, Any]]) -> str:
    """Generate 100% self-contained offline HTML (zero CDN, zero external URLs)."""
    brand = catalog_cfg.get("brand") or {}
    monogram = html.escape(str(brand.get("monogram") or "G·G"))
    name_en = html.escape(str(brand.get("name_en") or "FORM & MOOD"))
    name_cn = html.escape(str(brand.get("name_cn") or "形绪视觉"))
    tagline = html.escape(str(brand.get("tagline") or "独立派对视觉电子稿工作室"))
    boundary_notice = html.escape(
        str(brand.get("boundary_notice") or "仅售电子设计稿 · 不发实体板 · 标配 1:1 矢量刀线（兼容CDR）")
    )
    copy_tpl = str(
        brand.get("copy_message_template") or "你好，我想选【{set_id}】{title}（{price}），请问怎么下单？"
    )
    order_steps = brand.get("order_steps") or []

    # Build dynamic filter pills: "全部" + unique categories + key tags
    filter_labels: list[str] = ["全部"]
    for p in products:
        if p["category"] and p["category"] not in filter_labels:
            filter_labels.append(p["category"])
        for t in p["tags"]:
            if t not in filter_labels:
                filter_labels.append(t)

    steps_html = []
    for st in order_steps:
        steps_html.append(
            "<div class='step-card'>"
            f"  <div class='step-num'>{html.escape(str(st.get('step', '')))}</div>"
            f"  <div class='step-title'>{html.escape(str(st.get('title', '')))}</div>"
            f"  <div class='step-desc'>{html.escape(str(st.get('desc', '')))}</div>"
            "</div>"
        )

    # Safe embedded JSON payload (escape '</' to prevent script tag termination)
    payload_json = json.dumps(
        {
            "filters": filter_labels,
            "copyTemplate": copy_tpl,
            "updatedDate": dt.date.today().isoformat(),
            "products": products,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{name_en} · {name_cn} | 电子选款目录</title>
<style>
  :root {{
    --paper: #F6F2E9;
    --paper-card: #FCF9F3;
    --paper-soft: #EFE9DC;
    --red: #C9211B;
    --red-soft: rgba(201, 33, 27, 0.08);
    --red-border: rgba(201, 33, 27, 0.35);
    --ink: #1E1B18;
    --ink-muted: #655D55;
    --ink-faint: #8F867C;
    --line: #E3DBCC;
    --serif: "Songti SC", "STSong", "Noto Serif CJK SC", "Source Han Serif SC", "SimSun", Georgia, "Times New Roman", serif;
    --sans: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", sans-serif;
    --mono: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
  }}

  * {{ box-sizing: border-box; -webkit-tap-highlight-color: transparent; }}

  html, body {{
    margin: 0;
    padding: 0;
    background-color: var(--paper);
    color: var(--ink);
    font-family: var(--sans);
    line-height: 1.55;
    min-height: 100vh;
    -webkit-font-smoothing: antialiased;
  }}

  /* Subtle matte paper grain texture using pure CSS gradients (0 external assets) */
  body {{
    background-image:
      radial-gradient(rgba(30, 27, 24, 0.025) 1px, transparent 0),
      radial-gradient(rgba(201, 33, 27, 0.015) 1px, transparent 0);
    background-size: 22px 22px, 31px 31px;
    background-position: 0 0, 11px 13px;
  }}

  .container {{
    width: 100%;
    max-width: 1080px;
    margin: 0 auto;
    padding: 0 16px;
  }}

  /* Header / Brand Identity */
  .site-header {{
    padding: 36px 0 22px 0;
    text-align: center;
  }}

  .monogram-wrap {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 6px 18px;
    border-radius: 999px;
    border: 1.25px dashed var(--red);
    background: rgba(252, 249, 243, 0.85);
    margin-bottom: 14px;
    position: relative;
  }}

  .monogram {{
    font-family: var(--serif);
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 3px;
    color: var(--red);
    line-height: 1;
  }}

  .brand-title {{
    margin: 0;
    font-family: var(--serif);
    font-size: clamp(24px, 5vw, 34px);
    font-weight: 700;
    letter-spacing: 0.12em;
    color: var(--ink);
    line-height: 1.25;
  }}

  .brand-title .dot {{
    color: var(--red);
    margin: 0 6px;
  }}

  .brand-tagline {{
    margin: 8px 0 18px 0;
    font-size: 13px;
    color: var(--ink-muted);
    letter-spacing: 0.14em;
  }}

  .boundary-bar {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-wrap: wrap;
    gap: 8px;
    padding: 9px 18px;
    border-radius: 10px;
    background: var(--paper-card);
    border: 1px solid var(--red-border);
    color: var(--ink);
    font-size: 12.5px;
    font-weight: 600;
    letter-spacing: 0.04em;
    box-shadow: 0 2px 10px rgba(30, 27, 24, 0.04);
  }}

  .boundary-dot {{
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--red);
    vertical-align: middle;
    margin-right: 7px;
    transform: translateY(-1px);
  }}

  /* Sticky Category Filter Bar */
  .filter-sticky {{
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(246, 242, 233, 0.92);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border-top: 1px solid var(--line);
    border-bottom: 1px solid var(--line);
    margin-bottom: 24px;
  }}

  .filter-inner {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 11px 0;
  }}

  .filter-pills {{
    display: flex;
    align-items: center;
    gap: 8px;
    overflow-x: auto;
    scrollbar-width: none;
    padding-bottom: 1px;
  }}

  .filter-pills::-webkit-scrollbar {{ display: none; }}

  .pill-btn {{
    appearance: none;
    border: 1px solid var(--line);
    background: var(--paper-card);
    color: var(--ink-muted);
    font-family: var(--sans);
    font-size: 13px;
    font-weight: 500;
    padding: 6px 14px;
    border-radius: 999px;
    cursor: pointer;
    white-space: nowrap;
    transition: all 0.16s ease;
  }}

  .pill-btn:hover {{
    border-color: var(--red-border);
    color: var(--ink);
  }}

  .pill-btn.active {{
    background: var(--red);
    border-color: var(--red);
    color: #FFFFFF;
    font-weight: 600;
  }}

  .count-hint {{
    font-size: 12px;
    color: var(--ink-faint);
    white-space: nowrap;
    flex-shrink: 0;
  }}

  /* Responsive 3:4 Product Grid (Mobile 2 cols / Desktop 3 cols) */
  .catalog-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    padding-bottom: 40px;
  }}

  @media (min-width: 768px) {{
    .container {{ padding: 0 24px; }}
    .catalog-grid {{
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 24px;
    }}
  }}

  .card {{
    background: var(--paper-card);
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    box-shadow: 0 4px 14px rgba(30, 27, 24, 0.04);
  }}

  .card:hover {{
    transform: translateY(-3px);
    border-color: var(--red-border);
    box-shadow: 0 12px 26px rgba(30, 27, 24, 0.09);
  }}

  .card-media {{
    position: relative;
    width: 100%;
    aspect-ratio: 3 / 4;
    background: var(--paper-soft);
    overflow: hidden;
  }}

  .card-media img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 0.3s ease;
  }}

  .card:hover .card-media img {{ transform: scale(1.025); }}

  .card-sku {{
    position: absolute;
    top: 10px;
    left: 10px;
    background: rgba(30, 27, 24, 0.84);
    color: #F6F2E9;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    padding: 3px 8px;
    border-radius: 6px;
  }}

  .card-badge {{
    position: absolute;
    top: 10px;
    right: 10px;
    background: rgba(252, 249, 243, 0.94);
    color: var(--red);
    border: 1px dashed var(--red);
    font-size: 10.5px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 6px;
  }}

  .card-body {{
    padding: 12px 12px 14px 12px;
    display: flex;
    flex-direction: column;
    flex: 1;
    justify-content: space-between;
    gap: 8px;
  }}

  @media (min-width: 768px) {{
    .card-body {{ padding: 15px 16px 16px 16px; }}
  }}

  .card-title {{
    margin: 0;
    font-family: var(--serif);
    font-size: 14.5px;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.38;
  }}

  @media (min-width: 768px) {{
    .card-title {{ font-size: 16.5px; }}
  }}

  .card-sub {{
    margin: 4px 0 0 0;
    font-size: 11.5px;
    color: var(--ink-muted);
    line-height: 1.45;
  }}

  .card-foot {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding-top: 8px;
    border-top: 1px dashed var(--line);
    gap: 6px;
  }}

  .card-price {{
    font-family: var(--serif);
    font-size: 18px;
    font-weight: 700;
    color: var(--red);
  }}

  .card-cta {{
    font-size: 11.5px;
    color: var(--ink-muted);
    font-weight: 600;
  }}

  /* Empty State */
  .empty-state {{
    grid-column: 1 / -1;
    text-align: center;
    padding: 48px 16px;
    color: var(--ink-muted);
    background: var(--paper-card);
    border: 1px dashed var(--line);
    border-radius: 14px;
  }}

  /* Footer + 3-Step Order Guide + Crimson Halftone Dot Gradient */
  .site-footer {{
    border-top: 1px solid var(--line);
    padding-top: 34px;
    margin-top: 12px;
    position: relative;
    overflow: hidden;
  }}

  .footer-heading {{
    text-align: center;
    margin: 0 0 18px 0;
    font-family: var(--serif);
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: var(--ink);
  }}

  .steps-grid {{
    display: grid;
    grid-template-columns: 1fr;
    gap: 12px;
    margin-bottom: 28px;
  }}

  @media (min-width: 768px) {{
    .steps-grid {{
      grid-template-columns: repeat(3, 1fr);
      gap: 18px;
    }}
  }}

  .step-card {{
    background: var(--paper-card);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 16px 18px;
  }}

  .step-num {{
    display: inline-block;
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    color: var(--red);
    border: 1px dashed var(--red);
    border-radius: 6px;
    padding: 1px 7px;
    margin-bottom: 8px;
  }}

  .step-title {{
    font-family: var(--serif);
    font-size: 15px;
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 4px;
  }}

  .step-desc {{
    font-size: 12.5px;
    color: var(--ink-muted);
    line-height: 1.55;
  }}

  .footer-meta {{
    text-align: center;
    font-size: 12px;
    color: var(--ink-faint);
    padding-bottom: 22px;
    position: relative;
    z-index: 2;
  }}

  /* Crimson Halftone Dot Gradient Ending (Pure CSS) */
  .halftone-band {{
    height: 76px;
    width: 100%;
    background-image:
      radial-gradient(circle, rgba(201, 33, 27, 0.55) 2.2px, transparent 2.3px),
      radial-gradient(circle, rgba(201, 33, 27, 0.34) 1.6px, transparent 1.7px),
      radial-gradient(circle, rgba(201, 33, 27, 0.16) 1.1px, transparent 1.2px);
    background-size: 12px 12px, 12px 12px, 12px 12px;
    background-position: 0 0, 6px 6px, 0 0;
    -webkit-mask-image: linear-gradient(to bottom, transparent 0%, rgba(0, 0, 0, 0.45) 45%, rgba(0, 0, 0, 1) 100%);
    mask-image: linear-gradient(to bottom, transparent 0%, rgba(0, 0, 0, 0.45) 45%, rgba(0, 0, 0, 1) 100%);
  }}

  /* Detail Modal / Mobile Drawer */
  .modal-backdrop {{
    position: fixed;
    inset: 0;
    z-index: 100;
    background: rgba(30, 27, 24, 0.56);
    backdrop-filter: blur(4px);
    -webkit-backdrop-filter: blur(4px);
    display: none;
    align-items: flex-end;
    justify-content: center;
    padding: 0;
  }}

  .modal-backdrop.open {{ display: flex; }}

  @media (min-width: 768px) {{
    .modal-backdrop {{
      align-items: center;
      padding: 24px;
    }}
  }}

  .modal-panel {{
    width: 100%;
    max-width: 860px;
    max-height: 92vh;
    background: var(--paper-card);
    border-radius: 20px 20px 0 0;
    border: 1px solid var(--line);
    overflow: hidden;
    display: flex;
    flex-direction: column;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.25);
  }}

  @media (min-width: 768px) {{
    .modal-panel {{
      border-radius: 18px;
      max-height: 88vh;
    }}
  }}

  .modal-topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 13px 18px;
    border-bottom: 1px solid var(--line);
    background: var(--paper);
  }}

  .modal-sku-tag {{
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 700;
    color: var(--red);
    border: 1px dashed var(--red);
    padding: 2px 9px;
    border-radius: 6px;
  }}

  .modal-close {{
    appearance: none;
    border: 1px solid var(--line);
    background: var(--paper-card);
    color: var(--ink);
    width: 32px;
    height: 32px;
    border-radius: 999px;
    font-size: 18px;
    line-height: 1;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }}

  .modal-close:hover {{ border-color: var(--red); color: var(--red); }}

  .modal-scroll {{
    overflow-y: auto;
    padding: 18px;
    display: grid;
    grid-template-columns: 1fr;
    gap: 20px;
  }}

  @media (min-width: 768px) {{
    .modal-scroll {{
      grid-template-columns: 340px 1fr;
      padding: 24px;
      gap: 26px;
    }}
  }}

  .modal-media-col {{
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}

  .view-tabs {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 6px;
    padding: 4px;
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 10px;
  }}

  .view-tabs.hidden {{ display: none; }}

  .view-tab-btn {{
    appearance: none;
    border: none;
    background: transparent;
    color: var(--ink-muted);
    font-family: var(--sans);
    font-size: 12.5px;
    font-weight: 600;
    padding: 7px 10px;
    border-radius: 7px;
    cursor: pointer;
    transition: background-color 0.16s ease, color 0.16s ease;
  }}

  .view-tab-btn:hover {{ color: var(--ink); }}

  .view-tab-btn.active {{
    background: var(--red);
    color: #FFFFFF;
  }}

  .modal-img-wrap {{
    width: 100%;
    aspect-ratio: 3 / 4;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--line);
    background: var(--paper-soft);
  }}

  .modal-img-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }}

  .modal-title {{
    margin: 0 0 6px 0;
    font-family: var(--serif);
    font-size: 21px;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.35;
  }}

  .modal-price-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
    flex-wrap: wrap;
  }}

  .modal-price {{
    font-family: var(--serif);
    font-size: 24px;
    font-weight: 700;
    color: var(--red);
  }}

  .modal-mode-pill {{
    font-size: 12px;
    font-weight: 600;
    color: var(--ink-muted);
    background: var(--paper-soft);
    padding: 3px 10px;
    border-radius: 999px;
  }}

  .modal-desc {{
    margin: 0 0 16px 0;
    font-size: 13.5px;
    color: var(--ink-muted);
    line-height: 1.65;
  }}

  .sec-label {{
    font-size: 12.5px;
    font-weight: 700;
    color: var(--ink);
    letter-spacing: 0.06em;
    margin: 14px 0 8px 0;
    padding-left: 8px;
    border-left: 3px solid var(--red);
  }}

  .spec-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    margin-bottom: 10px;
  }}

  .spec-table th, .spec-table td {{
    border: 1px solid var(--line);
    padding: 7px 8px;
    text-align: left;
  }}

  .spec-table th {{
    background: var(--paper);
    color: var(--ink-muted);
    font-weight: 600;
  }}

  .deliver-list {{
    margin: 0;
    padding-left: 18px;
    font-size: 12.5px;
    color: var(--ink-muted);
    line-height: 1.65;
  }}

  .deliver-list li {{ margin-bottom: 4px; }}

  .modal-footer {{
    padding: 13px 18px;
    border-top: 1px solid var(--line);
    background: var(--paper);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}

  .modal-boundary-mini {{
    font-size: 11.5px;
    color: var(--ink-faint);
    display: none;
  }}

  @media (min-width: 768px) {{
    .modal-boundary-mini {{ display: block; }}
  }}

  .copy-btn {{
    appearance: none;
    border: none;
    background: var(--red);
    color: #FFFFFF;
    font-family: var(--sans);
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 12px 22px;
    border-radius: 10px;
    cursor: pointer;
    width: 100%;
    transition: opacity 0.16s ease, transform 0.12s ease;
  }}

  @media (min-width: 768px) {{
    .copy-btn {{ width: auto; min-width: 240px; }}
  }}

  .copy-btn:hover {{ opacity: 0.92; }}
  .copy-btn:active {{ transform: scale(0.985); }}

  /* Toast */
  .toast {{
    position: fixed;
    left: 50%;
    bottom: 26px;
    transform: translate(-50%, 16px);
    z-index: 200;
    background: rgba(30, 27, 24, 0.94);
    color: #F6F2E9;
    font-size: 13px;
    font-weight: 500;
    padding: 10px 18px;
    border-radius: 999px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.24);
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.2s ease, transform 0.2s ease;
    max-width: 90vw;
    text-align: center;
  }}

  .toast.show {{
    opacity: 1;
    transform: translate(-50%, 0);
  }}
</style>
</head>
<body>
  <header class="site-header">
    <div class="container">
      <div class="monogram-wrap" aria-label="{monogram}">
        <span class="monogram">{monogram}</span>
      </div>
      <h1 class="brand-title">{name_en}<span class="dot">·</span>{name_cn}</h1>
      <p class="brand-tagline">{tagline}</p>
      <div class="boundary-bar">
        <span><span class="boundary-dot"></span>{boundary_notice}</span>
      </div>
    </div>
  </header>

  <nav class="filter-sticky" aria-label="款式分类筛选">
    <div class="container filter-inner">
      <div id="filterPills" class="filter-pills"></div>
      <div id="countHint" class="count-hint"></div>
    </div>
  </nav>

  <main class="container">
    <section id="catalogGrid" class="catalog-grid" aria-live="polite"></section>
  </main>

  <footer class="site-footer">
    <div class="container">
      <h2 class="footer-heading">三步下单指引</h2>
      <div class="steps-grid">
        {"".join(steps_html)}
      </div>
      <div class="footer-meta">
        {name_en} · {name_cn} ｜ {boundary_notice} ｜ 目录更新：<span id="updatedDate"></span>
      </div>
    </div>
    <div class="halftone-band" aria-hidden="true"></div>
  </footer>

  <!-- Detail Modal / Mobile Bottom Sheet -->
  <div id="detailModal" class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="modalTitle">
    <div class="modal-panel">
      <div class="modal-topbar">
        <span id="modalSku" class="modal-sku-tag"></span>
        <button id="modalCloseBtn" type="button" class="modal-close" aria-label="关闭详情">&times;</button>
      </div>
      <div class="modal-scroll">
        <div class="modal-media-col">
          <div id="modalViewTabs" class="view-tabs hidden" role="tablist" aria-label="视图切换">
            <button id="tabSceneBtn" type="button" class="view-tab-btn active" role="tab" aria-selected="true">实景效果</button>
            <button id="tabSpecBtn" type="button" class="view-tab-btn" role="tab" aria-selected="false">拆件规格</button>
          </div>
          <div class="modal-img-wrap">
            <img id="modalCover" src="" alt="">
          </div>
        </div>
        <div>
          <h3 id="modalTitle" class="modal-title"></h3>
          <div class="modal-price-row">
            <span id="modalPrice" class="modal-price"></span>
            <span id="modalMode" class="modal-mode-pill"></span>
          </div>
          <p id="modalDesc" class="modal-desc"></p>

          <div class="sec-label">板件与印刷尺寸明细</div>
          <table class="spec-table">
            <thead>
              <tr>
                <th>板件</th>
                <th>净尺寸</th>
                <th>含出血画布</th>
                <th>裁切方式</th>
              </tr>
            </thead>
            <tbody id="modalSpecBody"></tbody>
          </table>

          <div class="sec-label">标准交付清单（方式 A · 印刷成品包）</div>
          <ul id="modalDeliverList" class="deliver-list"></ul>
        </div>
      </div>
      <div class="modal-footer">
        <div class="modal-boundary-mini">{boundary_notice}</div>
        <button id="copyOrderBtn" type="button" class="copy-btn">一键复制选款编号去私信</button>
      </div>
    </div>
  </div>

  <div id="toast" class="toast" role="status" aria-live="polite"></div>

  <script id="catalogData" type="application/json">{payload_json}</script>
  <script>
  (function () {{
    "use strict";
    var data = JSON.parse(document.getElementById("catalogData").textContent);
    var activeFilter = "全部";
    var currentProduct = null;
    var toastTimer = null;

    var pillsEl = document.getElementById("filterPills");
    var gridEl = document.getElementById("catalogGrid");
    var countEl = document.getElementById("countHint");
    var updatedEl = document.getElementById("updatedDate");

    var modalEl = document.getElementById("detailModal");
    var modalSkuEl = document.getElementById("modalSku");
    var modalViewTabsEl = document.getElementById("modalViewTabs");
    var tabSceneBtn = document.getElementById("tabSceneBtn");
    var tabSpecBtn = document.getElementById("tabSpecBtn");
    var modalCoverEl = document.getElementById("modalCover");
    var modalTitleEl = document.getElementById("modalTitle");
    var modalPriceEl = document.getElementById("modalPrice");
    var modalModeEl = document.getElementById("modalMode");
    var modalDescEl = document.getElementById("modalDesc");
    var modalSpecBodyEl = document.getElementById("modalSpecBody");
    var modalDeliverListEl = document.getElementById("modalDeliverList");
    var closeBtn = document.getElementById("modalCloseBtn");
    var copyBtn = document.getElementById("copyOrderBtn");
    var toastEl = document.getElementById("toast");

    updatedEl.textContent = data.updatedDate || "";

    function escapeHtml(str) {{
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }}

    function showToast(msg) {{
      toastEl.textContent = msg;
      toastEl.classList.add("show");
      if (toastTimer) clearTimeout(toastTimer);
      toastTimer = setTimeout(function () {{
        toastEl.classList.remove("show");
      }}, 2600);
    }}

    function copyTextWithFallback(text) {{
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function" && window.isSecureContext) {{
        return navigator.clipboard.writeText(text).catch(function () {{
          return fallbackCopy(text);
        }});
      }}
      return fallbackCopy(text);
    }}

    function fallbackCopy(text) {{
      return new Promise(function (resolve, reject) {{
        var ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.top = "-9999px";
        ta.style.left = "-9999px";
        document.body.appendChild(ta);
        ta.focus();
        ta.select();
        try {{
          var ok = document.execCommand("copy");
          document.body.removeChild(ta);
          if (ok) resolve();
          else reject(new Error("execCommand copy returned false"));
        }} catch (err) {{
          document.body.removeChild(ta);
          reject(err);
        }}
      }});
    }}

    function renderFilters() {{
      pillsEl.innerHTML = "";
      data.filters.forEach(function (label) {{
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "pill-btn" + (label === activeFilter ? " active" : "");
        btn.textContent = label;
        btn.addEventListener("click", function () {{
          activeFilter = label;
          renderFilters();
          renderGrid();
        }});
        pillsEl.appendChild(btn);
      }});
    }}

    function matchesFilter(prod) {{
      if (activeFilter === "全部") return true;
      if (prod.category === activeFilter) return true;
      return Array.isArray(prod.tags) && prod.tags.indexOf(activeFilter) !== -1;
    }}

    function renderGrid() {{
      var visible = data.products.filter(matchesFilter);
      countEl.textContent = "共 " + visible.length + " 款";
      gridEl.innerHTML = "";

      if (visible.length === 0) {{
        var empty = document.createElement("div");
        empty.className = "empty-state";
        empty.textContent = "该分类暂未上架款式，敬请期待。";
        gridEl.appendChild(empty);
        return;
      }}

      visible.forEach(function (prod) {{
        var card = document.createElement("article");
        card.className = "card";
        card.tabIndex = 0;
        card.setAttribute("role", "button");
        card.setAttribute("aria-label", prod.set_id + " " + prod.title);
        var cardCover = (prod.has_scene && prod.scene_src) ? prod.scene_src : prod.spec_src;
        card.innerHTML =
          '<div class="card-media">' +
            '<img src="' + escapeHtml(cardCover) + '" alt="' + escapeHtml(prod.title) + '" loading="lazy">' +
            '<span class="card-sku">' + escapeHtml(prod.set_id) + '</span>' +
            '<span class="card-badge">' + escapeHtml(prod.badge) + '</span>' +
          '</div>' +
          '<div class="card-body">' +
            '<div>' +
              '<h2 class="card-title">' + escapeHtml(prod.title) + '</h2>' +
              '<p class="card-sub">' + escapeHtml(prod.subtitle) + '</p>' +
            '</div>' +
            '<div class="card-foot">' +
              '<span class="card-price">' + escapeHtml(prod.price) + '</span>' +
              '<span class="card-cta">查看规格 &rarr;</span>' +
            '</div>' +
          '</div>';

        card.addEventListener("click", function () {{ openModal(prod); }});
        card.addEventListener("keydown", function (e) {{
          if (e.key === "Enter" || e.key === " ") {{
            e.preventDefault();
            openModal(prod);
          }}
        }});
        gridEl.appendChild(card);
      }});
    }}

    function setModalView(mode) {{
      if (!currentProduct) return;
      var showScene = (mode === "scene" && currentProduct.has_scene && currentProduct.scene_src);
      modalCoverEl.src = showScene ? currentProduct.scene_src : currentProduct.spec_src;
      modalCoverEl.alt = currentProduct.title + (showScene ? " 实景效果" : " 拆件规格");
      tabSceneBtn.classList.toggle("active", !!showScene);
      tabSceneBtn.setAttribute("aria-selected", showScene ? "true" : "false");
      tabSpecBtn.classList.toggle("active", !showScene);
      tabSpecBtn.setAttribute("aria-selected", showScene ? "false" : "true");
    }}

    function openModal(prod) {{
      currentProduct = prod;
      modalSkuEl.textContent = prod.set_id + " · " + prod.badge;
      if (prod.has_scene && prod.scene_src) {{
        modalViewTabsEl.classList.remove("hidden");
        setModalView("scene");
      }} else {{
        modalViewTabsEl.classList.add("hidden");
        setModalView("spec");
      }}
      modalTitleEl.textContent = prod.title;
      modalPriceEl.textContent = prod.price;
      modalModeEl.textContent = prod.custom_summary;
      modalDescEl.textContent = prod.description;

      modalSpecBodyEl.innerHTML = "";
      prod.pieces.forEach(function (pc) {{
        var tr = document.createElement("tr");
        tr.innerHTML =
          "<td>" + escapeHtml(pc.label) + "</td>" +
          "<td>" + escapeHtml(pc.trim_cm) + "</td>" +
          "<td>" + escapeHtml(pc.canvas_mm) + "</td>" +
          "<td>" + escapeHtml(pc.cut_type) + "</td>";
        modalSpecBodyEl.appendChild(tr);
      }});

      modalDeliverListEl.innerHTML = "";
      prod.deliverables.forEach(function (line) {{
        var li = document.createElement("li");
        li.textContent = line;
        modalDeliverListEl.appendChild(li);
      }});

      modalEl.classList.add("open");
      document.body.style.overflow = "hidden";
    }}

    function closeModal() {{
      modalEl.classList.remove("open");
      document.body.style.overflow = "";
    }}

    tabSceneBtn.addEventListener("click", function () {{ setModalView("scene"); }});
    tabSpecBtn.addEventListener("click", function () {{ setModalView("spec"); }});

    closeBtn.addEventListener("click", closeModal);
    modalEl.addEventListener("click", function (e) {{
      if (e.target === modalEl) closeModal();
    }});
    document.addEventListener("keydown", function (e) {{
      if (e.key === "Escape" && modalEl.classList.contains("open")) closeModal();
    }});

    copyBtn.addEventListener("click", function () {{
      if (!currentProduct) return;
      var msg = data.copyTemplate
        .replace("{{set_id}}", currentProduct.set_id)
        .replace("{{title}}", currentProduct.title)
        .replace("{{price}}", currentProduct.price);
      copyTextWithFallback(msg)
        .then(function () {{
          showToast("已复制选款话术【" + currentProduct.set_id + "】，快去私信发送吧");
        }})
        .catch(function () {{
          showToast("请手动复制编号：" + currentProduct.set_id);
        }});
    }});

    renderFilters();
    renderGrid();
  }})();
  </script>
</body>
</html>
"""


def verify_offline_output(menu_dir: Path, html_text: str, products: list[dict[str, Any]]) -> None:
    """Verify 0 external URLs and all embedded offline Base64 images decode cleanly within size limits."""
    ext_hits = re.findall(r"(?:https?:|//cdn|fonts\.googleapis|unpkg\.com|jsdelivr)", html_text, flags=re.IGNORECASE)
    if ext_hits:
        raise RuntimeError(f"OFFLINE CHECK FAILED: External link pattern detected in index.html: {ext_hits[:5]}")

    for prod in products:
        spec_uri = str(prod.get("spec_src") or "")
        if not spec_uri.startswith("data:image/jpeg;base64,"):
            raise RuntimeError(f"Expected offline base64 JPEG data URI for {prod['set_id']}.spec_src")
        raw_bytes = base64.b64decode(spec_uri.split(",", 1)[1])
        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
            if max(w, h) > MAX_IMAGE_EDGE_PX:
                raise RuntimeError(f"Embedded spec_src for {prod['set_id']} exceeds {MAX_IMAGE_EDGE_PX}px: {w}x{h}")
        if prod.get("has_scene"):
            s_uri = str(prod.get("scene_src") or "")
            if not s_uri.startswith("data:image/jpeg;base64,"):
                raise RuntimeError(f"Expected offline base64 JPEG data URI for {prod['set_id']}.scene_src")
            raw_bytes = base64.b64decode(s_uri.split(",", 1)[1])
            with Image.open(io.BytesIO(raw_bytes)) as im:
                w, h = im.size
                if max(w, h) > MAX_IMAGE_EDGE_PX:
                    raise RuntimeError(f"Embedded scene_src for {prod['set_id']} exceeds {MAX_IMAGE_EDGE_PX}px: {w}x{h}")


def build_menu(project_root: Path) -> None:
    config_dir = project_root / "config"
    catalog_path = config_dir / "menu_catalog.json"
    if not catalog_path.exists():
        raise FileNotFoundError(f"Menu catalog config missing: {catalog_path}")

    catalog_cfg = load_json(catalog_path)
    sku_configs = discover_sku_configs(project_root)
    if not sku_configs:
        raise RuntimeError(f"No config/ys*_defaults.json files found in {config_dir}")

    menu_dir = project_root / "menu_site"
    images_dir = menu_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    products, hidden_ids = build_product_records(project_root, catalog_cfg, sku_configs, images_dir)
    html_text = render_offline_html(catalog_cfg, products)

    index_path = menu_dir / "index.html"
    index_path.write_text(html_text, encoding="utf-8")

    verify_offline_output(menu_dir, html_text, products)

    html_kb = index_path.stat().st_size / 1024
    print("=" * 84)
    print(f"[DONE] Single-file offline catalog built: {index_path} ({html_kb:.1f} KB, 0 external links)")
    print(f"  Visible SKUs ({len(products)}):")
    for p in products:
        sm = p["spec_meta"]
        sc = p["scene_meta"]
        if sc:
            print(
                f"    - {p['set_id']} | {p['title']} | {p['price']} | "
                f"scene={sc['width']}x{sc['height']}px ({sc['size_kb']} KB) + "
                f"spec={sm['width']}x{sm['height']}px ({sm['size_kb']} KB) [Base64 embedded]"
            )
        else:
            print(
                f"    - {p['set_id']} | {p['title']} | {p['price']} | "
                f"spec-only={sm['width']}x{sm['height']}px ({sm['size_kb']} KB) [Base64 embedded]"
            )
    if hidden_ids:
        print(f"  Hidden SKUs ({len(hidden_ids)}): {', '.join(hidden_ids)}")
    print("=" * 84)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 100% offline static catalog menu_site/index.html.")
    parser.parse_args()
    project_root = get_project_root()
    build_menu(project_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
