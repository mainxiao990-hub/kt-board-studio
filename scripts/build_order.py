#!/usr/bin/env python3
"""
build_order.py - Step 1 of YS-01 Way-A local production pipeline.

Supports both:
  - Native-resolution lossless compositing for ingested real master artworks
    (sets/<SET>/02_master/ys01_*_artwork.png referenced by master SVGs)
  - Full SVG rendering via Inkscape CLI or Playwright + PyMuPDF for pure-vector Figma SVGs

Exports per board piece into sets/<SET>/03_orders/<ORDER>/output_print/:
  - Flattened no-alpha PNG (100 DPI, sRGB)
  - Flattened no-alpha JPG (quality=95, 100 DPI, sRGB or ICC CMYK)
  - Flattened no-alpha LZW TIFF (100 DPI, sRGB or ICC CMYK)
  - 1:1 Pure vector cutlines (.svg + .pdf, #FF00FF, 0.25pt; optional .dxf/.eps hooks)

Also generates the 3-minute human visual QA images under:
  sets/<SET>/03_orders/<ORDER>/qa_visual/
"""

from __future__ import annotations

import argparse
import base64
import copy
import datetime as dt
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from lxml import etree
from PIL import Image, ImageCms, ImageDraw, ImageOps, PngImagePlugin

from common import (
    IMAGE_EXTS,
    MM_PER_INCH,
    PT_PER_INCH,
    SVG_NS,
    XLINK_NS,
    get_dynamic_text_fields,
    get_order_paths,
    get_primary_piece_key,
    get_project_root,
    get_sku_mode,
    load_json,
    load_sku_defaults,
    mm_to_pt,
    mm_to_px,
    natural_sort_key,
    order_prefix,
    save_json,
)


def find_inkscape_exe() -> Path | None:
    found = shutil.which("inkscape")
    if found:
        return Path(found)
    for c in [
        Path(r"C:\Program Files\Inkscape\bin\inkscape.exe"),
        Path(r"C:\Program Files\Inkscape\inkscape.exe"),
    ]:
        if c.exists():
            return c
    return None


def resolve_renderer(requested: str) -> tuple[str, Path | None]:
    inkscape_exe = find_inkscape_exe()
    if requested == "inkscape":
        if not inkscape_exe:
            raise RuntimeError("Inkscape CLI requested but not found.")
        return "inkscape", inkscape_exe
    if requested == "playwright":
        return "playwright", None
    if inkscape_exe:
        return "inkscape", inkscape_exe
    return "playwright", None


def resolve_cmyk_icc(project_root: Path, requested_mode: str, icc_arg: str | None) -> tuple[str, Path | None, str]:
    """
    Never perform naive formula CMYK conversion without an explicit ICC profile.
    Returns (effective_mode ['srgb'|'cmyk'], icc_path_or_none, status_note).
    """
    if requested_mode.lower() != "cmyk":
        return "srgb", None, "sRGB (标准 sRGB 输出；如需 CMYK 请在 assets/icc/ 放入印刷 ICC 并传 --color-mode cmyk)"

    if icc_arg:
        p = Path(icc_arg)
        if not p.is_absolute():
            p = project_root / "assets" / "icc" / icc_arg
        if p.exists():
            return "cmyk", p, f"CMYK via ImageCms ICC ({p.name})"
        return "srgb", None, f"WARN: 指定 ICC 不存在({p})，已自动保持 sRGB（禁止无 ICC 粗暴转 CMYK）"

    icc_dir = project_root / "assets" / "icc"
    if icc_dir.exists():
        icc_files = sorted(
            [p for p in icc_dir.iterdir() if p.is_file() and p.suffix.lower() in {".icc", ".icm"}]
        )
        if icc_files:
            return "cmyk", icc_files[0], f"CMYK via ImageCms ICC ({icc_files[0].name})"

    return "srgb", None, "WARN: assets/icc/ 未放置 CMYK ICC 文件，已保持标准 sRGB（禁止无配置公式转 CMYK）"


def convert_rgb_with_icc(rgb_img: Image.Image, icc_path: Path | None) -> Image.Image:
    if icc_path is None:
        return rgb_img
    srgb_profile = ImageCms.createProfile("sRGB")
    cmyk_profile = ImageCms.getOpenProfile(str(icc_path))
    return ImageCms.profileToProfile(
        rgb_img,
        srgb_profile,
        cmyk_profile,
        renderingIntent=ImageCms.Intent.PERCEPTUAL,
        outputMode="CMYK",
    )


def collect_order_photos(
    photos_dir: Path,
    slots: list[dict[str, Any]],
    photo_mapping: dict[str, str] | None = None,
) -> list[tuple[dict[str, Any], Path]]:
    if not photos_dir.exists():
        raise FileNotFoundError(f"Input photos directory not found: {photos_dir}")

    available = sorted(
        [p for p in photos_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=natural_sort_key,
    )

    result: list[tuple[dict[str, Any], Path]] = []
    if photo_mapping:
        for slot in slots:
            sid = slot["id"]
            if sid not in photo_mapping:
                raise ValueError(f"photo_mapping in order.json is missing slot '{sid}'.")
            photo_path = photos_dir / photo_mapping[sid]
            if not photo_path.exists():
                raise FileNotFoundError(f"Mapped photo for '{sid}' not found: {photo_path}")
            result.append((slot, photo_path))
        return result

    if len(available) < len(slots):
        raise ValueError(
            f"Expected at least {len(slots)} photos in {photos_dir}, found {len(available)}."
        )

    for slot, photo_path in zip(slots, available[: len(slots)]):
        result.append((slot, photo_path))
    return result


_YUNET_DETECTOR_CACHE: dict[str, Any] = {}


def detect_primary_face_center_norm(img_rgb: Image.Image) -> tuple[float, float] | None:
    """
    Use local OpenCV YuNet ONNX (~227 KB) to find the largest face center (nx, ny in 0..1)
    with slight headroom bias for circular portrait framing. Returns None if model missing or no face found.
    """
    model_path = get_project_root() / "assets" / "models" / "face_detection_yunet_2023mar.onnx"
    if not model_path.exists():
        return None
    try:
        import cv2

        w, h = img_rgb.size
        # Downscale probe to max 640px for fast <10ms inference
        scale = min(1.0, 640.0 / max(w, h))
        pw, ph = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        bgr = cv2.cvtColor(np.asarray(img_rgb.resize((pw, ph), Image.Resampling.BILINEAR)), cv2.COLOR_RGB2BGR)
        det = _YUNET_DETECTOR_CACHE.get("det")
        if det is None:
            det = cv2.FaceDetectorYN.create(str(model_path), "", (pw, ph), 0.65, 0.3, 10)
            _YUNET_DETECTOR_CACHE["det"] = det
        else:
            det.setInputSize((pw, ph))
        _, faces = det.detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        # Pick largest confident face
        best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
        fx, fy, fw, fh = float(best[0]), float(best[1]), float(best[2]), float(best[3])
        # Slight upward bias (0.44 * fh) so hair & forehead get natural headroom inside circular slot
        cx_norm = (fx + fw * 0.50) / pw
        cy_norm = (fy + fh * 0.44) / ph
        return (max(0.0, min(1.0, cx_norm)), max(0.0, min(1.0, cy_norm)))
    except Exception:
        return None


def crop_slot_photo_image(
    photo_path: Path,
    target_px: int,
    adjustment: dict[str, Any] | None = None,
) -> Image.Image:
    """Apply EXIF orientation and smart face-aware center-square crop (with optional pan/zoom)."""
    adj = adjustment or {}
    zoom = max(1.0, float(adj.get("zoom", 1.0)))
    has_manual_offset = ("offset_x" in adj) or ("offset_y" in adj)
    offset_x = float(adj.get("offset_x", 0.0))
    offset_y = float(adj.get("offset_y", 0.0))

    with Image.open(photo_path) as raw:
        img = ImageOps.exif_transpose(raw)
        if img.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            rgba = img.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            img = bg
        else:
            img = img.convert("RGB")

        w, h = img.size
        base_side = min(w, h)
        crop_side = max(1, int(round(base_side / zoom)))

        max_dx = max(0.0, (w - crop_side) / 2.0)
        max_dy = max(0.0, (h - crop_side) / 2.0)

        # Smart face-centered auto-crop for non-square photos when user hasn't set manual offsets
        if (not has_manual_offset) and (max(w, h) / max(1, min(w, h)) > 1.08 or zoom > 1.0):
            face_norm = detect_primary_face_center_norm(img)
            if face_norm is not None:
                cx = face_norm[0] * w
                cy = face_norm[1] * h
            else:
                cx, cy = w / 2.0, h / 2.0
        else:
            cx = (w / 2.0) + max(-1.0, min(1.0, offset_x)) * max_dx
            cy = (h / 2.0) + max(-1.0, min(1.0, offset_y)) * max_dy

        left = int(round(max(0.0, min(w - crop_side, cx - crop_side / 2.0))))
        top = int(round(max(0.0, min(h - crop_side, cy - crop_side / 2.0))))
        cropped = img.crop((left, top, left + crop_side, top + crop_side))
        return cropped.resize((target_px, target_px), Image.Resampling.LANCZOS)


def pil_to_png_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_font_css(fonts_dir: Path, font_file_name: str, font_family: str) -> tuple[str, bool, str]:
    if not font_file_name:
        return "", False, "No commercial font file configured in ys01_defaults.json or order.json."

    font_path = fonts_dir / font_file_name
    if not font_path.exists():
        return "", False, f"Configured commercial font file not found: {font_path}"

    ext = font_path.suffix.lower()
    mime_map = {
        ".ttf": ("font/ttf", "truetype"),
        ".otf": ("font/otf", "opentype"),
        ".woff": ("font/woff", "woff"),
        ".woff2": ("font/woff2", "woff2"),
    }
    if ext not in mime_map:
        return "", False, f"Unsupported font extension: {ext}"

    mime, fmt = mime_map[ext]
    b64 = base64.b64encode(font_path.read_bytes()).decode("ascii")
    css = (
        f"@font-face {{\n"
        f"  font-family: '{font_family}';\n"
        f"  src: url('data:{mime};base64,{b64}') format('{fmt}');\n"
        f"  font-weight: 100 900;\n"
        f"  font-style: normal;\n"
        f"}}\n"
    )
    return css, True, f"Loaded commercial font: {font_path.name}"


def find_by_id(root: etree._Element, element_id: str) -> etree._Element | None:
    matches = root.xpath(f"//*[@id='{element_id}']")
    return matches[0] if matches else None


def set_svg_text(elem: etree._Element, text_value: str) -> None:
    for child in list(elem):
        elem.remove(child)
    elem.text = text_value


def strip_element_by_id(root: etree._Element, element_id: str) -> bool:
    elem = find_by_id(root, element_id)
    if elem is None:
        return False
    parent = elem.getparent()
    if parent is not None:
        parent.remove(elem)
        return True
    return False


def compute_nickname_font_size_mm(
    nickname: str,
    base_size_mm: float,
    box_mm: dict[str, float] | None,
    max_chars_default: int = 4,
) -> float:
    if not nickname:
        return base_size_mm
    # Estimate visual character units (CJK = 1.0, ASCII/latin = 0.62)
    eff_units = sum(1.0 if ord(ch) > 127 else 0.62 for ch in nickname)
    if box_mm:
        usable_w = float(box_mm["w"]) * 0.84
        usable_h = float(box_mm["h"]) * 0.68
        size_by_w = usable_w / max(1.0, eff_units * 1.08)
        return max(22.0, min(base_size_mm, usable_h, size_by_w))
    if eff_units > max_chars_default:
        return max(base_size_mm * 0.45, base_size_mm * (max_chars_default / eff_units))
    return base_size_mm


def build_pure_cutline_svg(master_root: etree._Element, piece_cfg: dict[str, Any]) -> bytes:
    """Extract ONLY the vector cutline_contour layer into a standalone 1:1 mm SVG (0.25pt #FF00FF)."""
    cutline_id = piece_cfg["cutline_layer_id"]
    cutline_group = find_by_id(master_root, cutline_id)
    if cutline_group is None:
        raise ValueError(f"Master SVG is missing required cutline layer id='{cutline_id}'.")

    w_mm = float(piece_cfg["canvas_width_mm"])
    h_mm = float(piece_cfg["canvas_height_mm"])

    svg_root = etree.Element(
        f"{{{SVG_NS}}}svg",
        nsmap={None: SVG_NS},
        width=f"{w_mm:g}mm",
        height=f"{h_mm:g}mm",
        viewBox=f"0 0 {w_mm:g} {h_mm:g}",
    )
    title = etree.SubElement(svg_root, f"{{{SVG_NS}}}title")
    title.text = f"Standalone Vector Cutline ({w_mm:g}x{h_mm:g}mm, 0.25pt #FF00FF, 1:1 with print canvas)"

    group_copy = copy.deepcopy(cutline_group)
    for bad in group_copy.xpath(".//*[local-name()='image' or local-name()='text']"):
        parent = bad.getparent()
        if parent is not None:
            parent.remove(bad)

    for shape in group_copy.xpath(
        ".//*[local-name()='path' or local-name()='polygon' or local-name()='polyline' "
        "or local-name()='rect' or local-name()='circle' or local-name()='ellipse']"
    ):
        shape.set("fill", "none")
        shape.set("stroke", "#FF00FF")
        shape.set("stroke-width", "0.25pt")

    svg_root.append(group_copy)
    return etree.tostring(svg_root, xml_declaration=True, encoding="utf-8", pretty_print=True)


def render_svg_to_pdf_bytes_playwright(
    page: Any,
    svg_text: str,
    w_mm: float,
    h_mm: float,
    extra_css: str = "",
    transparent_bg: bool = False,
) -> bytes:
    bg_css = "transparent" if transparent_bg else "#FFFFFF"
    html = (
        "<!doctype html>\n"
        "<html><head><meta charset='utf-8'>\n"
        "<style>\n"
        f"@page {{ size: {w_mm:g}mm {h_mm:g}mm; margin: 0; }}\n"
        f"html, body {{ margin: 0; padding: 0; width: {w_mm:g}mm; height: {h_mm:g}mm; overflow: hidden; background: {bg_css}; }}\n"
        f"svg {{ display: block; width: {w_mm:g}mm; height: {h_mm:g}mm; }}\n"
        f"{extra_css}\n"
        "</style></head><body>\n"
        f"{svg_text}\n"
        "</body></html>"
    )
    page.set_content(html, wait_until="load")
    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
    return page.pdf(
        width=f"{w_mm:g}mm",
        height=f"{h_mm:g}mm",
        margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
        print_background=not transparent_bg,
    )


def normalize_vector_pdf_exact_mm(raw_pdf_bytes: bytes, w_mm: float, h_mm: float, out_pdf: Path) -> None:
    src_doc = pymupdf.open(stream=raw_pdf_bytes, filetype="pdf")
    dst_doc = pymupdf.open()
    target_rect = pymupdf.Rect(0.0, 0.0, mm_to_pt(w_mm), mm_to_pt(h_mm))
    dst_page = dst_doc.new_page(width=target_rect.width, height=target_rect.height)
    dst_page.show_pdf_page(target_rect, src_doc, 0, keep_proportion=False)
    dst_doc.save(out_pdf, garbage=4, deflate=True)
    dst_doc.close()
    src_doc.close()


def rasterize_pdf_to_pil(
    raw_pdf_bytes: bytes,
    target_w_px: int,
    target_h_px: int,
    alpha: bool = False,
) -> Image.Image:
    doc = pymupdf.open(stream=raw_pdf_bytes, filetype="pdf")
    pg = doc[0]
    sx = target_w_px / pg.rect.width
    sy = target_h_px / pg.rect.height
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sx, sy), alpha=alpha)
    mode = "RGBA" if alpha else "RGB"
    img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
    doc.close()
    if img.size != (target_w_px, target_h_px):
        img = img.resize((target_w_px, target_h_px), Image.Resampling.LANCZOS)
    return img


def make_antialiased_circle_mask(diameter_px: int) -> Image.Image:
    """Create a 4x supersampled anti-aliased circular L-mode mask for smooth photo edges."""
    scale = 4
    hi = diameter_px * scale
    mask_hi = Image.new("L", (hi, hi), 0)
    ImageDraw.Draw(mask_hi).ellipse([0, 0, hi - 1, hi - 1], fill=255)
    return mask_hi.resize((diameter_px, diameter_px), Image.Resampling.LANCZOS)


def paste_slot_photo_on_canvas(
    canvas_rgba: Image.Image,
    slot: dict[str, Any],
    photo_path: Path,
    dpi: int,
    adjustment: dict[str, Any] | None,
    oversize_mm: float = 0.0,
) -> dict[str, Any]:
    """Crop, mask (circle or rect), and paste a single client photo onto canvas_rgba."""
    shape = str(slot.get("shape") or ("circle" if "r_mm" in slot else "rect")).lower()
    with Image.open(photo_path) as raw_probe:
        raw_t = ImageOps.exif_transpose(raw_probe)
        src_w, src_h = raw_t.size

    if shape == "standalone_cutout":
        # Standalone die-cut photo standee (e.g. YS-10 bobble-head cutouts)
        cw_px, ch_px = canvas_rgba.size
        pad_mm = float(slot.get("pad_mm", 22.0))
        pad_px = mm_to_px(pad_mm, dpi)
        avail_w = max(64, cw_px - 2 * pad_px)
        avail_h = max(64, ch_px - 2 * pad_px)
        with Image.open(photo_path) as raw:
            im = ImageOps.exif_transpose(raw)
            if im.mode in ("RGBA", "LA"):
                bg = Image.new("RGB", im.size, (255, 255, 255))
                rgba = im.convert("RGBA")
                bg.paste(rgba, mask=rgba.split()[-1])
                im_rgb = bg
            else:
                im_rgb = im.convert("RGB")
        arr = np.asarray(im_rgb)
        # Check if photo is already a clean white-background cutout (corners near white)
        c_pts = [arr[2, 2], arr[2, -3], arr[-3, 2], arr[-3, -3]]
        is_white_cutout = all(int(c.min()) >= 240 for c in c_pts)
        if is_white_cutout:
            # Fit cleanly preserving native aspect ratio on opaque white
            scale = min(avail_w / max(1, im_rgb.size[0]), avail_h / max(1, im_rgb.size[1]))
            nw = max(64, int(round(im_rgb.size[0] * scale)))
            nh = max(64, int(round(im_rgb.size[1] * scale)))
            fitted = im_rgb.resize((nw, nh), Image.Resampling.LANCZOS).convert("RGBA")
            canvas_rgba.alpha_composite(fitted, ((cw_px - nw) // 2, (ch_px - nh) // 2))
            req_px = min(nw, nh)
        else:
            # Regular full-frame client photo -> YuNet face-centered circle with cute coral border
            diam_px = min(avail_w, avail_h)
            border_px = max(8, int(round(diam_px * 0.025)))
            inner_d = diam_px - border_px * 2
            sq_photo = crop_slot_photo_image(photo_path=photo_path, target_px=inner_d, adjustment=adjustment)
            cmask = make_antialiased_circle_mask(inner_d)
            ring_mask = make_antialiased_circle_mask(diam_px)
            ring_rgba = Image.new("RGBA", (diam_px, diam_px), (228, 123, 106, 255))
            ring_rgba.putalpha(ring_mask)
            tile = sq_photo.convert("RGBA")
            tile.putalpha(cmask)
            ring_rgba.alpha_composite(tile, (border_px, border_px))
            canvas_rgba.alpha_composite(ring_rgba, ((cw_px - diam_px) // 2, (ch_px - diam_px) // 2))
            req_px = inner_d
    elif shape == "circle":
        r_place_mm = float(slot["r_mm"]) + oversize_mm
        diam_px = max(64, int(math.ceil(r_place_mm * 2.0 / MM_PER_INCH * dpi)))
        sq_photo = crop_slot_photo_image(photo_path=photo_path, target_px=diam_px, adjustment=adjustment)
        cmask = make_antialiased_circle_mask(diam_px)
        px_left = int(round((float(slot["cx_mm"]) - r_place_mm) / MM_PER_INCH * dpi))
        px_top = int(round((float(slot["cy_mm"]) - r_place_mm) / MM_PER_INCH * dpi))
        tile = sq_photo.convert("RGBA")
        tile.putalpha(cmask)
        canvas_rgba.alpha_composite(tile, (px_left, px_top))
        req_px = diam_px
    else:
        w_px = max(64, mm_to_px(float(slot["w_mm"]), dpi))
        h_px = max(64, mm_to_px(float(slot["h_mm"]), dpi))
        with Image.open(photo_path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            fitted = ImageOps.fit(im, (w_px, h_px), method=Image.Resampling.LANCZOS).convert("RGBA")
        px_left = mm_to_px(float(slot["x_mm"]), dpi)
        px_top = mm_to_px(float(slot["y_mm"]), dpi)
        canvas_rgba.alpha_composite(fitted, (px_left, px_top))
        req_px = min(w_px, h_px)

    return {
        "slot_id": slot["id"],
        "month": slot.get("month", slot.get("order")),
        "shape": shape,
        "source_file": photo_path.name,
        "source_px": [src_w, src_h],
        "source_short_side_px": min(src_w, src_h),
        "required_px": req_px,
        "embedded_px": req_px,
    }


def resolve_dynamic_text_value(
    order_cfg: dict[str, Any],
    dt_item: dict[str, Any],
) -> str:
    field = str(dt_item["field"])
    dyn_map = order_cfg.get("dynamic_fields") or {}
    raw_val = ""
    if field in order_cfg and str(order_cfg[field]).strip() != "":
        raw_val = str(order_cfg[field]).strip()
    elif field in dyn_map and str(dyn_map[field]).strip() != "":
        raw_val = str(dyn_map[field]).strip()
    elif field in ("name", "recipient") and str(order_cfg.get("baby_nickname") or "").strip() != "":
        raw_val = str(order_cfg["baby_nickname"]).strip()
    else:
        raw_val = str(dt_item.get("default_value") or "").strip()

    if not raw_val:
        return ""
    prefix = str(dt_item.get("prefix") or "")
    suffix = str(dt_item.get("suffix") or "")
    if prefix and suffix:
        if raw_val.startswith(prefix) and raw_val.endswith(suffix):
            return raw_val
        return f"{prefix}{raw_val}{suffix}"
    return f"{prefix}{raw_val}{suffix}"


def render_text_box_overlay_playwright(
    page: Any,
    box_w_px: int,
    box_h_px: int,
    nickname: str,
    font_size_px: float,
    font_family: str,
    font_css: str,
    text_color: str = "#2F6DA3",
    letter_spacing_ratio: float = 0.08,
    stroke_width_px: float = 0.0,
    style_preset: str = "",
    halo_color: str = "",
    halo_width_px: float = 0.0,
    rotate_deg: float = 0.0,
    font_style: str = "normal",
    font_weight: int = 700,
) -> tuple[Image.Image, dict[str, Any]]:
    """Render dynamic text transparently at exact target pixel dimensions with live DOM auto-fit guard."""
    safe_nick = (
        nickname.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    init_spacing = max(1.0, font_size_px * letter_spacing_ratio)
    if halo_color and halo_width_px > 0:
        stroke_css = f"-webkit-text-stroke:{halo_width_px:.1f}px {halo_color}; paint-order:stroke fill;"
    elif stroke_width_px > 0:
        stroke_css = f"-webkit-text-stroke:{stroke_width_px:.1f}px {text_color}; paint-order:stroke fill;"
    else:
        stroke_css = ""
    rot_css = f"transform: rotate({rotate_deg:.2f}deg);" if abs(rotate_deg) > 0.01 else ""
    if style_preset == "white_3d":
        inner_html = (
            f"<span style='color:#FFFDFB; display:inline-block; "
            "text-shadow: 0 12px 22px rgba(105,12,18,0.42), 0 6px 0 rgba(215,175,175,0.65), "
            "-3px -3px 0 rgba(255,255,255,0.85); "
            "-webkit-text-stroke: 6px #FFFDFB; paint-order:stroke fill;'>"
            f"{safe_nick}</span>"
        )
    elif style_preset == "pastel_3d":
        palette = ["#F07462", "#9BD3B8", "#F1D9A2", "#F3A3B5", "#8EC4E6"]
        spans = []
        for idx, ch in enumerate(nickname):
            ch_esc = ch.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            col = palette[idx % len(palette)]
            is_suffix = ch.isalpha() and any(c.isdigit() for c in nickname)
            sub_scale = "font-size:0.78em; vertical-align:0.04em;" if is_suffix else ""
            spans.append(
                f"<span style='color:{col}; {sub_scale} display:inline-block; "
                "text-shadow: 0 10px 18px rgba(125,75,60,0.22), 0 4px 0 rgba(165,105,90,0.18), "
                "-2px -2px 0 rgba(255,255,255,0.65); "
                "-webkit-text-stroke: 4px rgba(255,255,255,0.55); paint-order:stroke fill;'>"
                f"{ch_esc}</span>"
            )
        inner_html = "".join(spans)
    else:
        inner_html = safe_nick
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>\n"
        f"{font_css}\n"
        f"html, body {{ margin:0; padding:0; width:{box_w_px}px; height:{box_h_px}px; overflow:hidden; background:transparent; }}\n"
        ".wrap { width:100%; height:100%; display:flex; align-items:center; justify-content:center; }\n"
        f".nick {{ font-family:{font_family}; font-size:{font_size_px:.1f}px; font-weight:{font_weight}; font-style:{font_style}; "
        f"color:{text_color}; letter-spacing:{init_spacing:.1f}px; line-height:1.08; white-space:nowrap; {stroke_css} {rot_css} }}\n"
        "</style></head><body><div class='wrap'><div id='nick_el' class='nick'>"
        f"{inner_html}</div></div></body></html>"
    )
    page.set_viewport_size({"width": box_w_px, "height": box_h_px})
    page.set_content(html, wait_until="load")
    fit_info = page.evaluate(
        """async ({maxW, maxH, initFs, initSp}) => {
            if (document.fonts) { await document.fonts.ready; }
            const el = document.getElementById('nick_el');
            let fs = initFs;
            let sp = initSp;
            const targetW = maxW * 0.90;
            const targetH = maxH * 0.82;
            for (let i = 0; i < 16; i++) {
                const rect = el.getBoundingClientRect();
                if (rect.width <= targetW && rect.height <= targetH) {
                    return {
                        font_size_px: Number(fs.toFixed(1)),
                        letter_spacing_px: Number(sp.toFixed(1)),
                        rendered_w_px: Number(rect.width.toFixed(1)),
                        rendered_h_px: Number(rect.height.toFixed(1)),
                        box_w_px: maxW,
                        box_h_px: maxH,
                        overflow: rect.width > maxW || rect.height > maxH,
                        shrink_steps: i
                    };
                }
                const ratio = Math.min(targetW / Math.max(1, rect.width), targetH / Math.max(1, rect.height));
                fs = Math.max(16, fs * Math.min(0.95, ratio * 0.98));
                sp = Math.max(0.5, sp * Math.min(0.90, ratio * 0.92));
                el.style.fontSize = fs.toFixed(1) + 'px';
                el.style.letterSpacing = sp.toFixed(1) + 'px';
            }
            const rect = el.getBoundingClientRect();
            return {
                font_size_px: Number(fs.toFixed(1)),
                letter_spacing_px: Number(sp.toFixed(1)),
                rendered_w_px: Number(rect.width.toFixed(1)),
                rendered_h_px: Number(rect.height.toFixed(1)),
                box_w_px: maxW,
                box_h_px: maxH,
                overflow: rect.width > maxW || rect.height > maxH,
                shrink_steps: 16
            };
        }""",
        {"maxW": box_w_px, "maxH": box_h_px, "initFs": font_size_px, "initSp": init_spacing},
    )
    raw_png = page.screenshot(type="png", omit_background=True)
    with Image.open(io.BytesIO(raw_png)) as im:
        return im.convert("RGBA"), fit_info


def save_multi_format_print_files(
    rgb_img: Image.Image,
    dpi: int,
    out_png: Path,
    out_jpg: Path,
    out_tif: Path,
    icc_path: Path | None,
    deliverable_tag: str = "",
) -> dict[str, Any]:
    """Save flattened no-alpha PNG (sRGB), JPG (q=95), and LZW TIFF (sRGB or ICC CMYK)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    rgb_flat = rgb_img.convert("RGB")
    png_meta = PngImagePlugin.PngInfo()
    png_meta.add_text("Software", "KT-Board-Studio Way-A Print Pipeline")
    if deliverable_tag:
        png_meta.add_text("Comment", deliverable_tag)
    rgb_flat.save(out_png, format="PNG", dpi=(dpi, dpi), pnginfo=png_meta, optimize=True)

    press_img = convert_rgb_with_icc(rgb_flat, icc_path)
    press_img.save(
        out_jpg,
        format="JPEG",
        quality=95,
        subsampling=0,
        dpi=(dpi, dpi),
        optimize=True,
    )
    press_img.save(
        out_tif,
        format="TIFF",
        compression="tiff_lzw",
        dpi=(dpi, dpi),
    )
    return {
        "png_mb": round(out_png.stat().st_size / (1024 * 1024), 2),
        "jpg_mb": round(out_jpg.stat().st_size / (1024 * 1024), 2),
        "tif_mb": round(out_tif.stat().st_size / (1024 * 1024), 2),
        "press_mode": press_img.mode,
    }


def export_optional_dxf_eps(
    cutline_svg_path: Path,
    export_dxf: bool,
    export_eps: bool,
    inkscape_exe: Path | None,
) -> list[str]:
    """Optional DXF (if ezdxf installed) / EPS (if Inkscape installed) cutline hooks."""
    extras: list[str] = []
    if export_eps and inkscape_exe is not None:
        out_eps = cutline_svg_path.with_suffix(".eps")
        subprocess.run(
            [str(inkscape_exe), str(cutline_svg_path), "--export-type=eps", f"--export-filename={out_eps}"],
            check=True,
        )
        extras.append(out_eps.name)
    if export_dxf:
        try:
            import ezdxf  # type: ignore
            from render_scene import sample_svg_path_points

            tree = etree.parse(str(cutline_svg_path))
            root = tree.getroot()
            vb = (root.get("viewBox") or "").split()
            h_mm = float(vb[3]) if len(vb) == 4 else float((root.get("height") or "0").replace("mm", ""))
            doc = ezdxf.new("R2010")
            doc.units = ezdxf.units.MM
            msp = doc.modelspace()
            if "CUTLINE" not in doc.layers:
                doc.layers.add("CUTLINE", color=6)  # ACI 6 = Magenta
            for p_elem in root.xpath(".//*[local-name()='path']"):
                d_str = p_elem.get("d") or ""
                for poly in sample_svg_path_points(d_str, curve_steps=20):
                    if len(poly) >= 3:
                        pts_cad = [(float(pt[0]), float(h_mm - pt[1])) for pt in poly]
                        msp.add_lwpolyline(pts_cad, close=True, dxfattribs={"layer": "CUTLINE", "color": 6})
            out_dxf = cutline_svg_path.with_suffix(".dxf")
            doc.saveas(str(out_dxf))
            extras.append(out_dxf.name)
            print(f"[DONE] Exported 1:1 mm DXF cutline -> {out_dxf.name}")
        except ImportError:
            print("[INFO] --export-dxf skipped (ezdxf not installed in Python env).")
    return extras


def render_cutline_pdf_as_rgba_overlay(cutline_pdf: Path, target_w: int, target_h: int) -> Image.Image:
    """Draw the exact vector paths from cutline_pdf as a crisp, unbroken semi-transparent magenta overlay."""
    import cv2

    doc = pymupdf.open(cutline_pdf)
    pg = doc[0]
    sx = target_w / pg.rect.width
    sy = target_h / pg.rect.height

    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    for d in pg.get_drawings():
        for item in d.get("items", []):
            kind = item[0]
            if kind == "l":
                p1, p2 = item[1], item[2]
                cv2.line(
                    canvas,
                    (int(round(p1.x * sx)), int(round(p1.y * sy))),
                    (int(round(p2.x * sx)), int(round(p2.y * sy))),
                    255,
                    thickness=4,
                    lineType=cv2.LINE_AA,
                )
            elif kind == "c":
                p0, p1, p2, p3 = item[1], item[2], item[3], item[4]
                ts = np.linspace(0.0, 1.0, 12)
                mt = 1.0 - ts
                xs = (mt**3) * p0.x + 3 * (mt**2) * ts * p1.x + 3 * mt * (ts**2) * p2.x + (ts**3) * p3.x
                ys = (mt**3) * p0.y + 3 * (mt**2) * ts * p1.y + 3 * mt * (ts**2) * p2.y + (ts**3) * p3.y
                pts = np.stack([np.round(xs * sx), np.round(ys * sy)], axis=1).astype(np.int32)
                cv2.polylines(canvas, [pts], isClosed=False, color=255, thickness=4, lineType=cv2.LINE_AA)
            elif kind == "re":
                r = item[1]
                cv2.rectangle(
                    canvas,
                    (int(round(r.x0 * sx)), int(round(r.y0 * sy))),
                    (int(round(r.x1 * sx)), int(round(r.y1 * sy))),
                    255,
                    thickness=4,
                    lineType=cv2.LINE_AA,
                )
    doc.close()

    out = np.zeros((target_h, target_w, 4), dtype=np.uint8)
    out[..., 0] = 255
    out[..., 1] = 0
    out[..., 2] = 210
    out[..., 3] = np.clip(canvas.astype(np.float32) * 0.85, 0, 220).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def draw_piece_qa_annotations(
    comp: Image.Image,
    piece_cfg: dict[str, Any],
    prev_w: int,
    prev_h: int,
) -> None:
    """Draw photo slot circles + index badges and dynamic text boxes onto a QA preview image."""
    draw = ImageDraw.Draw(comp)
    scale_x = prev_w / float(piece_cfg["canvas_width_mm"])
    scale_y = prev_h / float(piece_cfg["canvas_height_mm"])

    for s in piece_cfg.get("photo_slots", []):
        idx_num = int(s.get("month") or s.get("order") or 1)
        tag = f"{idx_num:02d}"
        if "r_mm" in s:
            cx = s["cx_mm"] * scale_x
            cy = s["cy_mm"] * scale_y
            rx = s["r_mm"] * scale_x
            ry = s["r_mm"] * scale_y
            draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=(0, 180, 255, 235), width=3)
            draw.rounded_rectangle([cx - 18, cy - 12, cx + 18, cy + 12], radius=6, fill=(0, 120, 215, 220))
            draw.text((cx - 8, cy - 6), tag, fill=(255, 255, 255, 255))
        elif "x_mm" in s and "w_mm" in s:
            x0, y0 = s["x_mm"] * scale_x, s["y_mm"] * scale_y
            x1, y1 = (s["x_mm"] + s["w_mm"]) * scale_x, (s["y_mm"] + s["h_mm"]) * scale_y
            draw.rectangle([x0, y0, x1, y1], outline=(0, 180, 255, 235), width=3)

    nbox = piece_cfg.get("nickname_box_mm")
    if nbox:
        x0, y0 = nbox["x"] * scale_x, nbox["y"] * scale_y
        x1, y1 = (nbox["x"] + nbox["w"]) * scale_x, (nbox["y"] + nbox["h"]) * scale_y
        draw.rectangle([x0, y0, x1, y1], outline=(0, 175, 110, 240), width=4)
        draw.rectangle([x0, y0 - 22, x0 + 145, y0], fill=(0, 150, 95, 230))
        draw.text((x0 + 6, y0 - 17), "NICKNAME BOX (mm)", fill=(255, 255, 255, 255))

    for dt_item in piece_cfg.get("dynamic_texts") or []:
        b = dt_item["box_mm"]
        x0, y0 = b["x"] * scale_x, b["y"] * scale_y
        x1, y1 = (b["x"] + b["w"]) * scale_x, (b["y"] + b["h"]) * scale_y
        draw.rectangle([x0, y0, x1, y1], outline=(0, 175, 110, 240), width=4)
        lbl = f"TEXT:{dt_item['field'].upper()}"
        draw.rectangle([x0, max(0, y0 - 22), x0 + 96, y0], fill=(0, 150, 95, 230))
        draw.text((x0 + 6, max(2, y0 - 17)), lbl, fill=(255, 255, 255, 255))


def generate_qa_visuals(
    defaults: dict[str, Any],
    dpi: int,
    output_dir: Path,
    qa_visual_dir: Path,
    prefix: str,
) -> list[Path]:
    """Generate the 3-minute human inspection images in 03_orders/<ORDER>/qa_visual/."""
    qa_visual_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    primary_key = get_primary_piece_key(defaults)
    main_cfg = defaults["pieces"][primary_key]
    main_png = output_dir / f"{prefix}_{primary_key}_print.png"
    main_pdf = output_dir / f"{prefix}_{primary_key}_cutline.pdf"

    # 1) qa_overlay_main.png
    with Image.open(main_png) as full_main:
        full_w, full_h = full_main.size
        prev_w = 1600
        prev_h = int(round(full_h * (prev_w / full_w)))
        base = full_main.convert("RGBA").resize((prev_w, prev_h), Image.Resampling.LANCZOS)

        cut_ov = render_cutline_pdf_as_rgba_overlay(main_pdf, prev_w, prev_h)
        comp = Image.alpha_composite(base, cut_ov)
        draw_piece_qa_annotations(comp, main_cfg, prev_w, prev_h)

        out_main_ov = qa_visual_dir / "qa_overlay_main.png"
        comp.convert("RGB").save(out_main_ov, format="PNG", optimize=True)
        generated.append(out_main_ov)

        # 3) qa_crop_1to1_detail.png (TWO TRUE 1:1 NATIVE PIXEL 1200x1600 CROPS)
        crop_w, crop_h = min(1200, full_w), min(1600, full_h)
        nbox = main_cfg.get("nickname_box_mm")
        dyn_texts_main = main_cfg.get("dynamic_texts") or []

        if nbox:
            # Classic YS-01 cake layout
            ax0 = max(0, min(full_w - crop_w, int(full_w * 0.50 - crop_w * 0.50)))
            ay0 = max(0, min(full_h - crop_h, int(full_h * 0.29)))
            nick_cx_px = (float(nbox["x"]) + float(nbox["w"]) / 2.0) / MM_PER_INCH * dpi
            bx0 = max(0, min(full_w - crop_w, int(round(nick_cx_px - crop_w / 2.0))))
            by0 = max(0, full_h - crop_h)
            crop_a = full_main.crop((ax0, ay0, ax0 + crop_w, ay0 + crop_h)).convert("RGB")
            crop_b = full_main.crop((bx0, by0, bx0 + crop_w, by0 + crop_h)).convert("RGB")
            label_a = f"1:1 NATIVE PIXEL CROP A ({crop_w}x{crop_h} from {full_w}x{full_h} @ {dpi}DPI) - Title + Slot Seam"
            label_b = f"1:1 NATIVE PIXEL CROP B ({crop_w}x{crop_h} from {full_w}x{full_h} @ {dpi}DPI) - Nickname Box + Edge"
        elif dyn_texts_main:
            # Multi-piece dynamic text SKU (e.g. YS-03: Crop A on main_toast age+slot, Crop B on standee_jam_jar name+slot)
            ab = dyn_texts_main[0]["box_mm"]
            acx_px = (float(ab["x"]) + float(ab["w"]) / 2.0) / MM_PER_INCH * dpi
            acy_px = (float(ab["y"]) + float(ab["h"]) / 2.0) / MM_PER_INCH * dpi
            ax0 = max(0, min(full_w - crop_w, int(round(acx_px - crop_w * 0.50))))
            ay0 = max(0, min(full_h - crop_h, int(round(acy_px - crop_h * 0.45))))
            crop_a = full_main.crop((ax0, ay0, ax0 + crop_w, ay0 + crop_h)).convert("RGB")
            label_a = f"1:1 CROP A ({primary_key} {crop_w}x{crop_h} @ {dpi}DPI) - Cleaned Age + Photo Seam"

            # Find second piece with dynamic text (e.g. standee_jam_jar)
            sec_key = next(
                (k for k, cfg in defaults["pieces"].items() if k != primary_key and (cfg.get("dynamic_texts") or cfg.get("photo_slots"))),
                None,
            )
            if sec_key:
                sec_png = output_dir / f"{prefix}_{sec_key}_print.png"
                with Image.open(sec_png) as sec_im:
                    sw, sh = sec_im.size
                    sc_w, sc_h = min(crop_w, sw), min(crop_h, sh)
                    bx0 = max(0, (sw - sc_w) // 2)
                    by0 = max(0, int(sh * 0.24))
                    by0 = min(by0, max(0, sh - sc_h))
                    crop_b = sec_im.crop((bx0, by0, bx0 + sc_w, by0 + sc_h)).convert("RGB")
                    if crop_b.size != (crop_w, crop_h):
                        pad_b = Image.new("RGB", (crop_w, crop_h), (255, 255, 255))
                        pad_b.paste(crop_b, ((crop_w - sc_w) // 2, (crop_h - sc_h) // 2))
                        crop_b = pad_b
                label_b = f"1:1 CROP B ({sec_key} {sc_w}x{sc_h} @ {dpi}DPI) - Cleaned Name + Photo Seam"
            else:
                bx0 = 0
                by0 = max(0, full_h - crop_h)
                crop_b = full_main.crop((bx0, by0, bx0 + crop_w, by0 + crop_h)).convert("RGB")
                label_b = f"1:1 CROP B ({crop_w}x{crop_h} @ {dpi}DPI) - Bottom-Left Edge"
        else:
            # Check if a secondary piece carries dynamic_texts (e.g. YS-04 right_page [recipient])
            sec_dt_key = next(
                (k for k, cfg in defaults["pieces"].items() if k != primary_key and (cfg.get("dynamic_texts") or [])),
                None,
            )
            if sec_dt_key:
                ax0 = max(0, (full_w - crop_w) // 2)
                ay0 = max(0, int(full_h * 0.08))
                crop_a = full_main.crop((ax0, ay0, ax0 + crop_w, ay0 + crop_h)).convert("RGB")
                label_a = f"1:1 NATIVE CROP A ({primary_key} {crop_w}x{crop_h} @ {dpi}DPI) - Masthead & Cartoon Type"
                sec_cfg = defaults["pieces"][sec_dt_key]
                sb = (sec_cfg.get("dynamic_texts") or [])[0]["box_mm"]
                scx_px = (float(sb["x"]) + float(sb["w"]) / 2.0) / MM_PER_INCH * dpi
                scy_px = (float(sb["y"]) + float(sb["h"]) / 2.0) / MM_PER_INCH * dpi
                with Image.open(output_dir / f"{prefix}_{sec_dt_key}_print.png") as sec_im:
                    sw, sh = sec_im.size
                    bx0 = max(0, min(sw - crop_w, int(round(scx_px - crop_w * 0.50))))
                    by0 = max(0, min(sh - crop_h, int(round(scy_px - crop_h * 0.50))))
                    crop_b = sec_im.crop((bx0, by0, bx0 + crop_w, by0 + crop_h)).convert("RGB")
                label_b = f"1:1 NATIVE CROP B ({sec_dt_key} {crop_w}x{crop_h} @ {dpi}DPI) - Dynamic Recipient Text"
            else:
                # Fixed ready-to-print backdrop SKU (e.g. YS-02)
                ax0 = max(0, full_w - crop_w)
                ay0 = 0
                bx0 = 0
                by0 = max(0, full_h - crop_h)
                crop_a = full_main.crop((ax0, ay0, ax0 + crop_w, ay0 + crop_h)).convert("RGB")
                crop_b = full_main.crop((bx0, by0, bx0 + crop_w, by0 + crop_h)).convert("RGB")
                label_a = f"1:1 NATIVE PIXEL CROP A ({crop_w}x{crop_h} from {full_w}x{full_h} @ {dpi}DPI) - Top-Right Edge & Text"
                label_b = f"1:1 NATIVE PIXEL CROP B ({crop_w}x{crop_h} from {full_w}x{full_h} @ {dpi}DPI) - Bottom-Left Text & Bleed"

        gap = 36
        header_h = 72
        sheet = Image.new("RGB", (crop_w * 2 + gap * 3, crop_h + header_h + gap), (36, 44, 54))
        sheet.paste(crop_a, (gap, header_h))
        sheet.paste(crop_b, (gap * 2 + crop_w, header_h))
        sd = ImageDraw.Draw(sheet)
        sd.text((gap, 24), label_a, fill=(245, 248, 252))
        sd.text((gap * 2 + crop_w, 24), label_b, fill=(245, 248, 252))
        out_crop = qa_visual_dir / "qa_crop_1to1_detail.png"
        sheet.save(out_crop, format="PNG", optimize=True)
        generated.append(out_crop)

    # 2) Standees / side-pieces cutline overlay sheet
    side_keys = [k for k in defaults["pieces"].keys() if k != primary_key]
    if side_keys:
        is_spoon_fork = side_keys == ["left_spoon", "right_fork"]
        panels: list[tuple[str, Image.Image]] = []
        panel_w = 760 if len(side_keys) <= 2 else 640
        for pkey in side_keys:
            pcfg = defaults["pieces"][pkey]
            p_png = output_dir / f"{prefix}_{pkey}_print.png"
            p_pdf = output_dir / f"{prefix}_{pkey}_cutline.pdf"
            title = (
                "LEFT SPOON (+10mm cutline)"
                if pkey == "left_spoon"
                else ("RIGHT FORK (+10mm cutline)" if pkey == "right_fork" else f"{pkey.upper()} ({int(pcfg['trim_width_mm'])}x{int(pcfg['trim_height_mm'])}mm)")
            )
            with Image.open(p_png) as im:
                ph = int(round(im.size[1] * (panel_w / im.size[0])))
                bg = im.convert("RGBA").resize((panel_w, ph), Image.Resampling.LANCZOS)
                ov = render_cutline_pdf_as_rgba_overlay(p_pdf, panel_w, ph)
                merged = Image.alpha_composite(bg, ov)
                draw_piece_qa_annotations(merged, pcfg, panel_w, ph)
                panels.append((title, merged.convert("RGB")))

        pad = 36
        hdr = 56
        cols = 3 if len(panels) >= 5 else len(panels)
        rows_cnt = math.ceil(len(panels) / cols)
        cell_w = max(im.size[0] for _, im in panels)
        cell_h = max(im.size[1] for _, im in panels)
        total_w = cols * cell_w + pad * (cols + 1)
        total_h = rows_cnt * (cell_h + hdr) + pad * (rows_cnt + 1)
        sf_sheet = Image.new("RGB", (total_w, total_h), (235, 238, 242))
        sfd = ImageDraw.Draw(sf_sheet)
        for idx_p, (title, panel) in enumerate(panels):
            r_i, c_i = divmod(idx_p, cols)
            x_cur = pad + c_i * (cell_w + pad)
            y_top = pad + r_i * (cell_h + hdr + pad)
            sfd.text((x_cur, y_top), title, fill=(38, 52, 68))
            y_off = y_top + hdr - 16 + (cell_h - panel.size[1]) // 2
            x_off = x_cur + (cell_w - panel.size[0]) // 2
            sf_sheet.paste(panel, (x_off, y_off))
            sfd.rectangle([x_off, y_off, x_off + panel.size[0] - 1, y_off + panel.size[1] - 1], outline=(160, 175, 190), width=2)

        ov_name = "qa_overlay_spoon_fork.png" if is_spoon_fork else "qa_overlay_standees.png"
        out_sf_ov = qa_visual_dir / ov_name
        sf_sheet.save(out_sf_ov, format="PNG", optimize=True)
        generated.append(out_sf_ov)
    return generated


def process_order(
    project_root: Path,
    set_id: str,
    order_id: str,
    renderer_req: str,
    dpi_override: int | None,
    color_mode_req: str,
    icc_arg: str | None,
    export_dxf: bool,
    export_eps: bool,
) -> None:
    _, defaults = load_sku_defaults(project_root, set_id)

    op = get_order_paths(project_root, set_id, order_id)
    master_dir = op["master_dir"]
    order_dir = op["order_dir"]
    order_json_path = op["order_json"]
    photos_dir = op["photos_dir"]
    output_dir = op["output_dir"]
    qa_visual_dir = op["qa_visual_dir"]
    fonts_dir = project_root / "assets" / "fonts"

    if not order_json_path.exists():
        raise FileNotFoundError(f"Order config not found: {order_json_path}")

    order_cfg = load_json(order_json_path)
    dpi = int(dpi_override or order_cfg.get("dpi") or defaults["dpi"])
    sku_mode = get_sku_mode(defaults)
    has_dynamic_text = sku_mode in ("photo_custom", "text_only", "text_custom")
    if has_dynamic_text:
        nickname = str(order_cfg.get("baby_nickname") or defaults["typography"]["default_nickname"]).strip()
    else:
        nickname = str(order_cfg.get("baby_nickname") or "").strip()
    if "subtitle" in order_cfg:
        subtitle = str(order_cfg.get("subtitle") or "").strip()
    else:
        subtitle = str(defaults["typography"].get("default_subtitle") or "").strip()

    eff_color_mode, icc_path, color_note = resolve_cmyk_icc(project_root, color_mode_req, icc_arg)
    print(f"[INFO] Color mode: {eff_color_mode.upper()} | {color_note}")

    typo_cfg = defaults["typography"]
    font_file_name = str(order_cfg.get("font_file") or typo_cfg.get("nickname_font_file") or "").strip()
    font_family = str(typo_cfg.get("nickname_font_family") or "YS01CommercialFont")
    fallback_stack = str(typo_cfg.get("fallback_font_stack") or "sans-serif")

    if has_dynamic_text:
        font_css, commercial_font_ok, font_msg = build_font_css(fonts_dir, font_file_name, font_family)
        if commercial_font_ok:
            effective_font_family = f"'{font_family}', {fallback_stack}"
            print(f"[INFO] {font_msg}")
        else:
            effective_font_family = fallback_stack
            print(f"[WARN] {font_msg} Using fallback stack for local test only.")
    else:
        font_css = ""
        commercial_font_ok = True
        font_msg = "Fixed print set (no dynamic text rendering required)."
        effective_font_family = fallback_stack
        print(f"[INFO] {font_msg}")

    renderer_name, inkscape_exe = resolve_renderer(renderer_req)
    print(f"[INFO] Order={order_id} | Set={set_id} | DPI={dpi} | VectorRenderer={renderer_name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = order_prefix(set_id, order_id)
    for stale in output_dir.glob(f"{prefix}_*"):
        if stale.is_file() and any(
            stale.name.endswith(sfx)
            for sfx in ("_print.png", "_print.jpg", "_print.tif", "_cutline.svg", "_cutline.pdf", "_cutline.dxf", "_cutline.eps")
        ):
            stale.unlink()

    from playwright.sync_api import sync_playwright

    photo_audit: list[dict[str, Any]] = []
    outputs_manifest: dict[str, Any] = {}
    nickname_fit_audit: dict[str, Any] | None = None
    dynamic_text_audits: list[dict[str, Any]] = []

    # Collect global photo slot mapping across ALL pieces (supports multi-piece photo SKUs like YS-03!)
    all_slots: list[dict[str, Any]] = []
    for pcfg in defaults["pieces"].values():
        all_slots.extend(pcfg.get("photo_slots") or [])
    all_slots.sort(key=lambda s: (int(s.get("order") or s.get("month") or 999), str(s["id"])))
    global_slot_photo_map: dict[str, Path] = {}
    if all_slots:
        for slot, p_path in collect_order_photos(
            photos_dir=photos_dir,
            slots=all_slots,
            photo_mapping=order_cfg.get("photo_mapping"),
        ):
            global_slot_photo_map[slot["id"]] = p_path

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()

        for piece_key, piece_cfg in defaults["pieces"].items():
            template_path = master_dir / piece_cfg["template_file"]
            if not template_path.exists():
                raise FileNotFoundError(f"Master template missing: {template_path}")

            parser = etree.XMLParser(remove_blank_text=False)
            master_tree = etree.parse(str(template_path), parser)
            master_root = master_tree.getroot()

            w_mm = float(piece_cfg["canvas_width_mm"])
            h_mm = float(piece_cfg["canvas_height_mm"])
            target_w_px = mm_to_px(w_mm, dpi)
            target_h_px = mm_to_px(h_mm, dpi)

            # 1. Standalone 1:1 Pure Vector Cutline SVG + PDF
            cutline_svg_bytes = build_pure_cutline_svg(master_root, piece_cfg)
            cutline_svg_path = output_dir / f"{prefix}_{piece_key}_cutline.svg"
            cutline_pdf_path = output_dir / f"{prefix}_{piece_key}_cutline.pdf"
            cutline_svg_path.write_bytes(cutline_svg_bytes)

            if renderer_name == "inkscape" and inkscape_exe is not None:
                subprocess.run(
                    [
                        str(inkscape_exe),
                        str(cutline_svg_path),
                        "--export-type=pdf",
                        "--export-text-to-path",
                        f"--export-filename={cutline_pdf_path}",
                    ],
                    check=True,
                )
            else:
                raw_cut_pdf = render_svg_to_pdf_bytes_playwright(
                    page=page,
                    svg_text=cutline_svg_bytes.decode("utf-8"),
                    w_mm=w_mm,
                    h_mm=h_mm,
                    extra_css="",
                    transparent_bg=True,
                )
                normalize_vector_pdf_exact_mm(raw_cut_pdf, w_mm, h_mm, cutline_pdf_path)

            extra_cutlines = export_optional_dxf_eps(cutline_svg_path, export_dxf, export_eps, inkscape_exe)

            # 2. Composite high-res flattened print artwork
            art_node = find_by_id(master_root, "master_artwork_image")
            art_href = (art_node.get("href") or art_node.get(f"{{{XLINK_NS}}}href") or "") if art_node is not None else ""
            native_art_path = (master_dir / art_href) if (art_href and not art_href.startswith("data:")) else None

            if native_art_path is not None and native_art_path.exists():
                # Lossless native-pixel compositing path (zero PDF intermediate downsampling!)
                print(
                    f"[RENDER:native_lossless] {piece_key} -> {target_w_px}x{target_h_px} px @ {dpi} DPI"
                )
                canvas_rgba = Image.new("RGBA", (target_w_px, target_h_px), (255, 255, 255, 255))

                slots = piece_cfg.get("photo_slots") or []
                adjustments = order_cfg.get("photo_adjustments") or {}
                under_slots = [s for s in slots if not bool(s.get("overlay_on_top", False))]
                over_slots = [s for s in slots if bool(s.get("overlay_on_top", False))]

                # A. Place punched-hole photos BEHIND the master artwork layer (e.g. YS-01)
                for slot in under_slots:
                    photo_path = global_slot_photo_map[slot["id"]]
                    audit = paste_slot_photo_on_canvas(
                        canvas_rgba=canvas_rgba,
                        slot=slot,
                        photo_path=photo_path,
                        dpi=dpi,
                        adjustment=adjustments.get(slot["id"]),
                        oversize_mm=1.4,
                    )
                    photo_audit.append(audit)

                # B. Composite full-resolution real master artwork
                with Image.open(native_art_path) as art_im:
                    art_rgba = art_im.convert("RGBA")
                    if art_rgba.size != (target_w_px, target_h_px):
                        art_rgba = art_rgba.resize((target_w_px, target_h_px), Image.Resampling.LANCZOS)
                    canvas_rgba.alpha_composite(art_rgba, (0, 0))

                # C. Place frame-inlay circular/rect/standalone photos ON TOP of artwork
                for slot in over_slots:
                    photo_path = global_slot_photo_map[slot["id"]]
                    audit = paste_slot_photo_on_canvas(
                        canvas_rgba=canvas_rgba,
                        slot=slot,
                        photo_path=photo_path,
                        dpi=dpi,
                        adjustment=adjustments.get(slot["id"]),
                        oversize_mm=0.0,
                    )
                    photo_audit.append(audit)

                # C2. Optional subtle micro-dot positioning guides (e.g. YS-10 bobble-head mount centers)
                guide_dots = piece_cfg.get("guide_dots_mm") or []
                show_guides = bool(order_cfg.get("show_guide_dots", piece_cfg.get("show_guide_dots", True)))
                if guide_dots and show_guides:
                    g_draw = ImageDraw.Draw(canvas_rgba)
                    for gd in guide_dots:
                        gx = mm_to_px(float(gd["cx_mm"]), dpi)
                        gy = mm_to_px(float(gd["cy_mm"]), dpi)
                        r_dot = max(5, mm_to_px(2.4, dpi))
                        r_arm = max(14, mm_to_px(6.5, dpi))
                        g_col = (205, 194, 184, 185)
                        g_draw.line([(gx - r_arm, gy), (gx + r_arm, gy)], fill=g_col, width=3)
                        g_draw.line([(gx, gy - r_arm), (gx, gy + r_arm)], fill=g_col, width=3)
                        g_draw.ellipse([gx - r_dot, gy - r_dot, gx + r_dot, gy + r_dot], fill=g_col)

                # D1. Legacy single nickname_text box (e.g. YS-01)
                nick_id = piece_cfg.get("nickname_element_id")
                if has_dynamic_text and nick_id and nickname:
                    nbox = piece_cfg.get("nickname_box_mm")
                    base_fs_mm = float(typo_cfg.get("base_font_size_mm", 62.0))
                    max_chars = int(typo_cfg.get("max_chars_before_shrink", 4))
                    fs_mm = compute_nickname_font_size_mm(nickname, base_fs_mm, nbox, max_chars)
                    fs_px = fs_mm / MM_PER_INCH * dpi

                    if nbox:
                        bx_px = mm_to_px(float(nbox["x"]), dpi)
                        by_px = mm_to_px(float(nbox["y"]), dpi)
                        bw_px = max(120, mm_to_px(float(nbox["w"]), dpi))
                        bh_px = max(60, mm_to_px(float(nbox["h"]), dpi))
                    else:
                        bw_px = int(target_w_px * 0.40)
                        bh_px = int(target_h_px * 0.08)
                        bx_px = (target_w_px - bw_px) // 2
                        by_px = int(target_h_px * 0.88)

                    nick_overlay, nickname_fit_audit = render_text_box_overlay_playwright(
                        page=page,
                        box_w_px=bw_px,
                        box_h_px=bh_px,
                        nickname=nickname,
                        font_size_px=fs_px,
                        font_family=effective_font_family,
                        font_css=font_css,
                        text_color="#2F6DA3",
                    )
                    print(
                        f"[INFO] Nickname fit: '{nickname}' | font={nickname_fit_audit['font_size_px']}px | "
                        f"rendered={nickname_fit_audit['rendered_w_px']}x{nickname_fit_audit['rendered_h_px']}px "
                        f"in {bw_px}x{bh_px}px | overflow={nickname_fit_audit['overflow']}"
                    )
                    canvas_rgba.alpha_composite(nick_overlay, (bx_px, by_px))

                # D2. Multi-field dynamic_texts entries (e.g. YS-03 age/name, YS-04 [recipient])
                if has_dynamic_text:
                    for dt_item in piece_cfg.get("dynamic_texts") or []:
                        val = resolve_dynamic_text_value(order_cfg, dt_item)
                        if not val:
                            continue
                        b = dt_item["box_mm"]
                        bx_px = mm_to_px(float(b["x"]), dpi)
                        by_px = mm_to_px(float(b["y"]), dpi)
                        bw_px = max(80, mm_to_px(float(b["w"]), dpi))
                        bh_px = max(50, mm_to_px(float(b["h"]), dpi))
                        base_fs_mm = float(dt_item.get("base_font_size_mm", b["h"] * 0.65))
                        fs_mm = compute_nickname_font_size_mm(val, base_fs_mm, b, max_chars_default=4)
                        fs_px = fs_mm / MM_PER_INCH * dpi

                        # Optional per-field commercial font override + optional CJK companion font
                        dt_font_file = str(dt_item.get("font_file") or "").strip()
                        cjk_font_file = str(dt_item.get("cjk_font_file") or "").strip()
                        if dt_font_file and dt_font_file != font_file_name:
                            dt_fam = str(dt_item.get("font_family") or "YSFieldCommercialFont")
                            dt_css, dt_ok, _ = build_font_css(fonts_dir, dt_font_file, dt_fam)
                            use_css = dt_css if dt_ok else font_css
                            use_fam = f"'{dt_fam}', {fallback_stack}" if dt_ok else effective_font_family
                        else:
                            use_css = font_css
                            use_fam = effective_font_family
                        if cjk_font_file:
                            cjk_fam = str(dt_item.get("cjk_font_family") or "YSCJKFallbackFont")
                            cjk_css, cjk_ok, _ = build_font_css(fonts_dir, cjk_font_file, cjk_fam)
                            if cjk_ok:
                                use_css = use_css + "\n" + cjk_css
                                primary_fam = use_fam.split(",")[0].strip()
                                use_fam = f"{primary_fam}, '{cjk_fam}', {fallback_stack}"

                        txt_ov, fit_info = render_text_box_overlay_playwright(
                            page=page,
                            box_w_px=bw_px,
                            box_h_px=bh_px,
                            nickname=val,
                            font_size_px=fs_px,
                            font_family=use_fam,
                            font_css=use_css,
                            text_color=str(dt_item.get("color", "#B8322A")),
                            letter_spacing_ratio=float(dt_item.get("letter_spacing_ratio", 0.05)),
                            stroke_width_px=float(dt_item.get("stroke_width_px", 0.0)),
                            style_preset=str(dt_item.get("style_preset", "")),
                            halo_color=str(dt_item.get("halo_color", "")),
                            halo_width_px=float(dt_item.get("halo_width_px", 0.0)),
                            rotate_deg=float(dt_item.get("rotate_deg", 0.0)),
                            font_style=str(dt_item.get("font_style", "normal")),
                            font_weight=int(dt_item.get("font_weight", 700)),
                        )
                        print(
                            f"[INFO] Dynamic text ({piece_key}.{dt_item['field']}): '{val}' | "
                            f"font={fit_info['font_size_px']}px | rendered={fit_info['rendered_w_px']}x{fit_info['rendered_h_px']}px "
                            f"in {bw_px}x{bh_px}px | overflow={fit_info['overflow']}"
                        )
                        dynamic_text_audits.append({"piece": piece_key, "field": dt_item["field"], "value": val, **fit_info})
                        canvas_rgba.alpha_composite(txt_ov, (bx_px, by_px))

                final_rgb = canvas_rgba.convert("RGB")
                render_mode_used = "native_lossless_plus_playwright_text"
            else:
                # Pure-vector SVG fallback (e.g. Figma pure-vector re-export)
                print(
                    f"[RENDER:svg_full] {piece_key} -> {target_w_px}x{target_h_px} px @ {dpi} DPI"
                )
                print_root = copy.deepcopy(master_root)
                strip_element_by_id(print_root, piece_cfg["cutline_layer_id"])
                nick_id = piece_cfg.get("nickname_element_id")
                if nick_id:
                    nick_elem = find_by_id(print_root, nick_id)
                    if nick_elem is not None:
                        set_svg_text(nick_elem, nickname)
                        fs_mm = compute_nickname_font_size_mm(
                            nickname,
                            float(typo_cfg.get("base_font_size_mm", 62.0)),
                            piece_cfg.get("nickname_box_mm"),
                            int(typo_cfg.get("max_chars_before_shrink", 4)),
                        )
                        nick_elem.set("font-size", f"{fs_mm:.1f}")
                        nick_elem.set("font-family", effective_font_family)
                sub_id = piece_cfg.get("subtitle_element_id")
                if sub_id:
                    sub_elem = find_by_id(print_root, sub_id)
                    if sub_elem is not None:
                        set_svg_text(sub_elem, subtitle)

                slots = piece_cfg.get("photo_slots") or []
                if slots:
                    photo_pairs = collect_order_photos(photos_dir, slots, order_cfg.get("photo_mapping"))
                    adjustments = order_cfg.get("photo_adjustments") or {}
                    for slot, photo_path in photo_pairs:
                        img_elem = find_by_id(print_root, slot["image_id"])
                        if img_elem is None:
                            continue
                        diam_px = max(256, int(math.ceil(float(slot["r_mm"]) * 2.0 / MM_PER_INCH * dpi)) + 16)
                        sq = crop_slot_photo_image(photo_path, diam_px, adjustments.get(slot["id"]))
                        uri = pil_to_png_data_uri(sq)
                        img_elem.set("href", uri)
                        img_elem.set(f"{{{XLINK_NS}}}href", uri)
                        photo_audit.append(
                            {"slot_id": slot["id"], "month": slot["month"], "source_file": photo_path.name, "embedded_px": diam_px}
                        )

                print_svg_str = etree.tostring(print_root, xml_declaration=True, encoding="utf-8").decode("utf-8")
                raw_pdf = render_svg_to_pdf_bytes_playwright(page, print_svg_str, w_mm, h_mm, extra_css=font_css)
                final_rgb = rasterize_pdf_to_pil(raw_pdf, target_w_px, target_h_px, alpha=False)
                render_mode_used = "playwright_svg_pdf"

            out_png = output_dir / f"{prefix}_{piece_key}_print.png"
            out_jpg = output_dir / f"{prefix}_{piece_key}_print.jpg"
            out_tif = output_dir / f"{prefix}_{piece_key}_print.tif"
            fmt_stats = save_multi_format_print_files(
                final_rgb,
                dpi,
                out_png,
                out_jpg,
                out_tif,
                icc_path,
                deliverable_tag=f"Way-A Print Deliverable | Set={set_id} | Order={order_id} | Piece={piece_key}",
            )

            outputs_manifest[piece_key] = {
                "render_mode": render_mode_used,
                "print_png": out_png.name,
                "print_jpg": out_jpg.name,
                "print_tif": out_tif.name,
                "cutline_svg": cutline_svg_path.name,
                "cutline_pdf": cutline_pdf_path.name,
                "extra_cutlines": extra_cutlines,
                "canvas_mm": [w_mm, h_mm],
                "target_px": [target_w_px, target_h_px],
                "file_sizes_mb": {
                    "png": fmt_stats["png_mb"],
                    "jpg": fmt_stats["jpg_mb"],
                    "tif": fmt_stats["tif_mb"],
                },
                "press_color_mode": fmt_stats["press_mode"],
            }

        browser.close()

    # 3. Generate 3-minute visual inspection pack under 03_orders/<ORDER>/qa_visual/
    qa_imgs = generate_qa_visuals(defaults, dpi, output_dir, qa_visual_dir, prefix)
    print(f"[DONE] Generated 3-minute QA visual pack in: {qa_visual_dir}")
    for q in qa_imgs:
        print(f"       - {q.name}")

    # 4. Save local-only build manifest (OUTSIDE output_print/)
    manifest = {
        "order_id": order_id,
        "set_id": set_id,
        "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        "vector_renderer": renderer_name,
        "dpi": dpi,
        "color_mode_requested": color_mode_req,
        "color_mode_effective": eff_color_mode,
        "icc_profile_used": icc_path.name if icc_path else None,
        "color_mode_note": color_note,
        "baby_nickname": nickname,
        "nickname_fit": nickname_fit_audit,
        "dynamic_text_fits": dynamic_text_audits,
        "subtitle": subtitle,
        "commercial_font_verified": commercial_font_ok,
        "commercial_font_detail": font_msg,
        "photos_used": photo_audit,
        "qa_visual_files": [p.name for p in qa_imgs],
        "outputs": outputs_manifest,
    }
    manifest_path = order_dir / "build_manifest.json"
    save_json(manifest_path, manifest)
    print(f"[DONE] Multi-format print files (PNG/JPG/TIFF) & vector cutlines written to: {output_dir}")
    print(f"[DONE] Local build manifest saved to: {manifest_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build YS-01 multi-format print files, cutlines, and QA visuals.")
    parser.add_argument("--order", required=True, help="Order ID folder name under 03_orders/ (e.g. TEST_001)")
    parser.add_argument("--set", dest="set_id", default="YS-01", help="Product set ID (default: YS-01)")
    parser.add_argument("--renderer", choices=["auto", "inkscape", "playwright"], default="auto")
    parser.add_argument("--dpi", type=int, default=None, help="Optional DPI override")
    parser.add_argument("--color-mode", choices=["srgb", "cmyk"], default="srgb", help="Color mode (CMYK requires ICC in assets/icc/)")
    parser.add_argument("--icc-profile", default=None, help="Optional ICC file path or name in assets/icc/")
    parser.add_argument("--export-dxf", action="store_true", help="Optional DXF cutline hook (requires ezdxf)")
    parser.add_argument("--export-eps", action="store_true", help="Optional EPS cutline hook (requires Inkscape)")
    args = parser.parse_args()

    project_root = get_project_root()
    process_order(
        project_root=project_root,
        set_id=args.set_id,
        order_id=args.order,
        renderer_req=args.renderer,
        dpi_override=args.dpi,
        color_mode_req=args.color_mode,
        icc_arg=args.icc_profile,
        export_dxf=args.export_dxf,
        export_eps=args.export_eps,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
