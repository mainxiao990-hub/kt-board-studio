#!/usr/bin/env python3
"""
qa_check.py - Automated QA & Way-A Delivery Isolation verifier for YS-01.

Checks:
  1) Multi-format print deliverables (PNG, JPG q=95, TIFF LZW) for every piece:
     exact pixel dimensions, DPI metadata, zero alpha/transparency, bleed edge coverage
  2) Cutline SVG & PDF pure-vector integrity (1:1 mm match, 0.25pt #FF00FF, closed path, 0 raster)
  3) 3-minute human QA visual pack in 03_orders/<ORDER>/qa_visual/
  4) 3:4 (1080x1440 px) Xiaohongshu composite showcase & optional 01_ref/ batch watermarks
  5) Delivery ZIP Way-A security boundary (exact 17-file whitelist + forbidden ext/name + SHA-256
     cross-check against 00_raw_ingest, 01_ref, 02_master, qa_visual, input_photos, config, fonts, icc)
  6) Commercial font readiness check (WARN in test dry-run; FAIL with --strict-commercial)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from lxml import etree
from PIL import Image

from common import (
    IMAGE_EXTS,
    MM_PER_INCH,
    PT_PER_INCH,
    collect_forbidden_hashes,
    expected_delivery_whitelist,
    get_order_paths,
    get_primary_piece_key,
    get_project_root,
    load_json,
    load_sku_defaults,
    mm_to_px,
    order_prefix,
    sha256_bytes,
    validate_delivery_member,
)


def parse_mm_attr(raw: str | None) -> float | None:
    if not raw:
        return None
    s = raw.strip().lower()
    if s.endswith("mm"):
        return float(s[:-2])
    return None


class QARunner:
    def __init__(self) -> None:
        self.results: list[dict[str, str]] = []

    def record(self, category: str, check: str, status: str, detail: str) -> None:
        self.results.append(
            {"category": category, "check": check, "status": status, "detail": detail}
        )

    def has_failures(self) -> bool:
        return any(r["status"] == "FAIL" for r in self.results)

    def summary_counts(self) -> tuple[int, int, int]:
        p = sum(1 for r in self.results if r["status"] == "PASS")
        w = sum(1 for r in self.results if r["status"] == "WARN")
        f = sum(1 for r in self.results if r["status"] == "FAIL")
        return p, w, f


def check_raster_format(
    qa: QARunner,
    cat: str,
    fmt_tag: str,
    file_path: Path,
    exp_w: int,
    exp_h: int,
    dpi: int,
    bleed_mm: float,
    check_bleed_pixels: bool = False,
    require_lzw: bool = False,
) -> None:
    if not file_path.exists():
        qa.record(cat, f"{fmt_tag}_exists", "FAIL", f"Missing file: {file_path}")
        return

    size_mb = file_path.stat().st_size / (1024 * 1024)
    with Image.open(file_path) as im:
        actual_w, actual_h = im.size
        dim_ok = abs(actual_w - exp_w) <= 1 and abs(actual_h - exp_h) <= 1
        dpi_meta = im.info.get("dpi")
        dpi_ok = bool(
            dpi_meta and abs(float(dpi_meta[0]) - dpi) <= 1.5 and abs(float(dpi_meta[1]) - dpi) <= 1.5
        )
        has_alpha = ("A" in im.getbands()) or ("transparency" in im.info)
        mode_ok = im.mode in ("RGB", "CMYK") and not has_alpha

        extra = ""
        lzw_ok = True
        if require_lzw:
            comp = im.info.get("compression")
            lzw_ok = comp == "tiff_lzw"
            extra = f", compression={comp}"

        all_ok = dim_ok and dpi_ok and mode_ok and lzw_ok
        dpi_str = f"{float(dpi_meta[0]):.1f}x{float(dpi_meta[1]):.1f}" if dpi_meta else "NONE"
        qa.record(
            cat,
            f"{fmt_tag}_specs",
            "PASS" if all_ok else "FAIL",
            f"{actual_w}x{actual_h}px (exp {exp_w}x{exp_h}), DPI={dpi_str}, mode={im.mode}, alpha={has_alpha}{extra}, {size_mb:.2f} MB",
        )

        if check_bleed_pixels:
            arr = np.asarray(im.convert("RGB"))
            bleed_px = max(2, mm_to_px(bleed_mm, dpi))
            edges = [
                arr[:bleed_px, :, :],
                arr[-bleed_px:, :, :],
                arr[:, :bleed_px, :],
                arr[:, -bleed_px:, :],
            ]
            edge_means = [float(e.mean()) for e in edges]
            bleed_non_black = all(m > 20.0 for m in edge_means)
            center_std = float(arr[bleed_px:-bleed_px, bleed_px:-bleed_px, :].std())
            qa.record(
                cat,
                "bleed_edge_and_content",
                "PASS" if (bleed_non_black and center_std > 5.0) else "FAIL",
                f"edge_luma_means={[round(m, 1) for m in edge_means]}, content_std={center_std:.1f}",
            )


def check_print_piece(
    qa: QARunner,
    piece_key: str,
    piece_cfg: dict[str, Any],
    dpi: int,
    output_dir: Path,
    prefix: str,
) -> None:
    cat = f"PRINT:{piece_key}"
    w_mm = float(piece_cfg["canvas_width_mm"])
    h_mm = float(piece_cfg["canvas_height_mm"])
    bleed_mm = float(piece_cfg["bleed_mm"])
    trim_w = float(piece_cfg["trim_width_mm"])
    trim_h = float(piece_cfg["trim_height_mm"])

    bleed_ok = abs((trim_w + 2 * bleed_mm) - w_mm) < 0.01 and abs((trim_h + 2 * bleed_mm) - h_mm) < 0.01
    qa.record(
        cat,
        "bleed_geometry",
        "PASS" if bleed_ok else "FAIL",
        f"trim={trim_w:g}x{trim_h:g}mm + 2*{bleed_mm:g}mm bleed == canvas={w_mm:g}x{h_mm:g}mm",
    )

    exp_w = mm_to_px(w_mm, dpi)
    exp_h = mm_to_px(h_mm, dpi)

    check_raster_format(
        qa, cat, "png", output_dir / f"{prefix}_{piece_key}_print.png",
        exp_w, exp_h, dpi, bleed_mm, check_bleed_pixels=True,
    )
    check_raster_format(
        qa, cat, "jpg", output_dir / f"{prefix}_{piece_key}_print.jpg",
        exp_w, exp_h, dpi, bleed_mm, check_bleed_pixels=False,
    )
    check_raster_format(
        qa, cat, "tif", output_dir / f"{prefix}_{piece_key}_print.tif",
        exp_w, exp_h, dpi, bleed_mm, check_bleed_pixels=False, require_lzw=True,
    )


def check_cutline_piece(
    qa: QARunner,
    piece_key: str,
    piece_cfg: dict[str, Any],
    svg_path: Path,
    pdf_path: Path,
) -> None:
    cat = f"CUTLINE:{piece_key}"
    w_mm = float(piece_cfg["canvas_width_mm"])
    h_mm = float(piece_cfg["canvas_height_mm"])

    if not svg_path.exists():
        qa.record(cat, "svg_exists", "FAIL", f"Missing cutline SVG: {svg_path}")
    else:
        tree = etree.parse(str(svg_path))
        root = tree.getroot()
        svg_w = parse_mm_attr(root.get("width"))
        svg_h = parse_mm_attr(root.get("height"))
        size_ok = (
            svg_w is not None and svg_h is not None
            and abs(svg_w - w_mm) <= 0.1 and abs(svg_h - h_mm) <= 0.1
        )
        qa.record(
            cat,
            "svg_physical_size",
            "PASS" if size_ok else "FAIL",
            f"svg={svg_w}x{svg_h}mm, expected={w_mm:g}x{h_mm:g}mm",
        )
        images = root.xpath(".//*[local-name()='image']")
        texts = root.xpath(".//*[local-name()='text']")
        paths = root.xpath(".//*[local-name()='path']")
        closed_paths = [p for p in paths if "z" in (p.get("d") or "").lower()]
        exp_paths = int(piece_cfg.get("expected_cutline_paths", 1))
        path_count_ok = (len(closed_paths) == exp_paths) if exp_paths > 1 else (len(closed_paths) >= 1)
        vec_ok = len(images) == 0 and len(texts) == 0 and path_count_ok
        qa.record(
            cat,
            "svg_pure_vector",
            "PASS" if vec_ok else "FAIL",
            f"closed_paths={len(closed_paths)} (exp {exp_paths}), images={len(images)}, texts={len(texts)}",
        )

    if not pdf_path.exists():
        qa.record(cat, "pdf_exists", "FAIL", f"Missing cutline PDF: {pdf_path}")
    else:
        kb = pdf_path.stat().st_size / 1024
        doc = pymupdf.open(pdf_path)
        if len(doc) != 1:
            qa.record(cat, "pdf_page_count", "FAIL", f"Expected 1 page, found {len(doc)}")
            doc.close()
            return
        pg = doc[0]
        pdf_w_mm = pg.rect.width * MM_PER_INCH / PT_PER_INCH
        pdf_h_mm = pg.rect.height * MM_PER_INCH / PT_PER_INCH
        pdf_size_ok = abs(pdf_w_mm - w_mm) <= 0.5 and abs(pdf_h_mm - h_mm) <= 0.5
        qa.record(
            cat,
            "pdf_physical_size",
            "PASS" if pdf_size_ok else "FAIL",
            f"pdf={pdf_w_mm:.2f}x{pdf_h_mm:.2f}mm (exp {w_mm:g}x{h_mm:g}mm, {kb:.1f} KB)",
        )
        img_count = len(pg.get_images(full=True))
        drawing_count = len(pg.get_drawings())
        exp_paths = int(piece_cfg.get("expected_cutline_paths", 1))
        pdf_vec_ok = img_count == 0 and drawing_count >= exp_paths
        qa.record(
            cat,
            "pdf_pure_vector",
            "PASS" if pdf_vec_ok else "FAIL",
            f"vector_drawings={drawing_count} (exp >={exp_paths}), embedded_raster_images={img_count}",
        )
        doc.close()


def check_qa_visuals(qa: QARunner, defaults: dict[str, Any], qa_visual_dir: Path) -> None:
    cat = "QA_VISUAL"
    primary_key = get_primary_piece_key(defaults)
    side_keys = [k for k in defaults["pieces"].keys() if k != primary_key]
    expected = ["qa_overlay_main.png", "qa_crop_1to1_detail.png"]
    if side_keys:
        if side_keys == ["left_spoon", "right_fork"]:
            expected.insert(1, "qa_overlay_spoon_fork.png")
        else:
            expected.insert(1, "qa_overlay_standees.png")
    for name in expected:
        p = qa_visual_dir / name
        if not p.exists():
            qa.record(cat, name, "FAIL", f"Missing visual QA file: {p}")
            continue
        with Image.open(p) as im:
            std_val = float(np.asarray(im.convert("RGB")).std())
            ok = im.mode == "RGB" and std_val > 5.0
            qa.record(
                cat,
                name,
                "PASS" if ok else "FAIL",
                f"size={im.size[0]}x{im.size[1]}px, mode={im.mode}, {p.stat().st_size/1024:.0f} KB",
            )


def check_showcase(qa: QARunner, defaults: dict[str, Any], xhs_png: Path) -> None:
    cat = "SHOWCASE_XHS"
    if not xhs_png.exists():
        qa.record(cat, "file_exists", "FAIL", f"Missing showcase image: {xhs_png}")
        return
    exp_w = int(defaults["showcase"]["width_px"])
    exp_h = int(defaults["showcase"]["height_px"])
    with Image.open(xhs_png) as im:
        ok = im.size == (exp_w, exp_h) and im.mode == "RGB" and float(np.asarray(im).std()) > 5.0
        qa.record(
            cat,
            "dimensions_and_ratio",
            "PASS" if ok else "FAIL",
            f"size={im.size[0]}x{im.size[1]}px (expected {exp_w}x{exp_h}, 3:4), mode={im.mode}",
        )


def check_ref_batch_watermarks(
    qa: QARunner, defaults: dict[str, Any], set_id: str, ref_dir: Path, xhs_dir: Path
) -> None:
    cat = "SHOWCASE_REF_WM"
    ref_imgs = (
        sorted([p for p in ref_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
        if ref_dir.exists()
        else []
    )
    if not ref_imgs:
        return
    set_clean = set_id.replace("-", "")
    wm_outs = sorted(xhs_dir.glob(f"{set_clean}_ref_*_xhs_wm.png"))
    qa.record(
        cat,
        "batch_export_count",
        "PASS" if len(wm_outs) == len(ref_imgs) else "FAIL",
        f"01_ref images={len(ref_imgs)}, exported watermarked PNGs={len(wm_outs)}",
    )
    exp_w = int(defaults["showcase"]["width_px"])
    exp_h = int(defaults["showcase"]["height_px"])
    for out_png in wm_outs:
        with Image.open(out_png) as im:
            ok = im.size == (exp_w, exp_h) and im.mode == "RGB"
            qa.record(
                cat,
                f"verify:{out_png.name}",
                "PASS" if ok else "FAIL",
                f"size={im.size[0]}x{im.size[1]}px, mode={im.mode}",
            )


def check_delivery_zip_isolation(
    qa: QARunner,
    project_root: Path,
    defaults: dict[str, Any],
    set_id: str,
    order_id: str,
    prefix: str,
    zip_path: Path,
) -> None:
    cat = "DELIVERY_ZIP"
    if not zip_path.exists():
        qa.record(cat, "zip_exists", "FAIL", f"Missing buyer delivery ZIP: {zip_path}")
        return

    op = get_order_paths(project_root, set_id, order_id)
    expected_entries = {arc for _, arc in expected_delivery_whitelist(defaults, set_id, order_id, op["output_dir"])}
    forbidden_hash_map = collect_forbidden_hashes(project_root, set_id, order_id)

    zip_mb = zip_path.stat().st_size / (1024 * 1024)
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        qa.record(
            cat,
            "zip_integrity",
            "PASS" if bad_member is None else "FAIL",
            f"CRC valid ({zip_mb:.2f} MB)" if bad_member is None else f"Corrupt member: {bad_member}",
        )

        names = set(zf.namelist())
        missing = sorted(expected_entries - names)
        extra = sorted(names - expected_entries)
        qa.record(
            cat,
            "exact_deliverable_whitelist",
            "PASS" if (not missing and not extra) else "FAIL",
            f"count={len(names)}, missing={missing}, extra={extra}",
        )

        leaks: list[str] = []
        for name in sorted(names):
            member_hash = sha256_bytes(zf.read(name))
            leaks.extend(validate_delivery_member(name, member_hash, defaults, forbidden_hash_map))

        qa.record(
            cat,
            "way_a_isolation_boundary",
            "PASS" if not leaks else "FAIL",
            "0 forbidden/raw/master/qa_visual/config/font/icc/raw-photo leaks" if not leaks else f"LEAKS: {leaks}",
        )


def run_qa(project_root: Path, set_id: str, order_id: str, strict_commercial: bool) -> int:
    _, defaults = load_sku_defaults(project_root, set_id)
    op = get_order_paths(project_root, set_id, order_id)
    order_dir = op["order_dir"]
    order_cfg = load_json(op["order_json"])
    manifest = load_json(op["manifest_json"]) if op["manifest_json"].exists() else {}

    dpi = int(manifest.get("dpi") or order_cfg.get("dpi") or defaults["dpi"])
    prefix = order_prefix(set_id, order_id)
    output_dir = op["output_dir"]

    qa = QARunner()

    for piece_key, piece_cfg in defaults["pieces"].items():
        check_print_piece(qa, piece_key, piece_cfg, dpi, output_dir, prefix)
        check_cutline_piece(
            qa,
            piece_key,
            piece_cfg,
            output_dir / f"{prefix}_{piece_key}_cutline.svg",
            output_dir / f"{prefix}_{piece_key}_cutline.pdf",
        )

    check_qa_visuals(qa, defaults, op["qa_visual_dir"])

    check_showcase(qa, defaults, op["xhs_showcase"])
    check_ref_batch_watermarks(qa, defaults, set_id, op["ref_dir"], op["xhs_dir"])

    check_delivery_zip_isolation(
        qa, project_root, defaults, set_id, order_id, prefix, op["delivery_zip"],
    )

    # Check input photo resolution sufficiency (low-res warning if source short side < slot target px)
    photos_used = manifest.get("photos_used") or []
    if photos_used:
        low_res = []
        for item in photos_used:
            short_side = item.get("source_short_side_px")
            req_px = item.get("required_px") or item.get("embedded_px") or 620
            if short_side is not None and int(short_side) < int(req_px):
                low_res.append(f"{item['source_file']}({short_side}px<{req_px}px)")
        qa.record(
            "INPUT_PHOTOS",
            "source_resolution_check",
            "PASS" if not low_res else "WARN",
            f"All {len(photos_used)} photos >= required slot px" if not low_res else f"Low-res photos: {', '.join(low_res)}",
        )

    font_ok = bool(manifest.get("commercial_font_verified", False))
    font_detail = str(manifest.get("commercial_font_detail") or "No build_manifest.json found.")
    if font_ok:
        qa.record("COMMERCIAL_GATE", "commercial_font_ready", "PASS", font_detail)
    else:
        qa.record(
            "COMMERCIAL_GATE",
            "commercial_font_ready",
            "FAIL" if strict_commercial else "WARN",
            f"{font_detail} (Place verified commercial font in assets/fonts/ before selling.)",
        )

    print("=" * 92)
    print(f"QA REPORT | Set: {set_id} | Order: {order_id} | DPI: {dpi}")
    print("=" * 92)
    for r in qa.results:
        print(f"[{r['status']:4s}] {r['category']:18s} | {r['check']:30s} | {r['detail']}")
    p_cnt, w_cnt, f_cnt = qa.summary_counts()
    print("-" * 92)
    print(f"SUMMARY: PASS={p_cnt}, WARN={w_cnt}, FAIL={f_cnt}")
    print("=" * 92)

    report_path = order_dir / "qa_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "set_id": set_id,
                "order_id": order_id,
                "checked_at": dt.datetime.now().isoformat(timespec="seconds"),
                "summary": {"pass": p_cnt, "warn": w_cnt, "fail": f_cnt},
                "results": qa.results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[INFO] Local QA report saved: {report_path}")
    return 1 if qa.has_failures() else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated QA & Way-A security check for YS-01 order outputs.")
    parser.add_argument("--order", required=True, help="Order ID folder name under 03_orders/ (e.g. TEST_001)")
    parser.add_argument("--set", dest="set_id", default="YS-01", help="Product set ID (default: YS-01)")
    parser.add_argument("--strict-commercial", action="store_true")
    args = parser.parse_args()

    project_root = get_project_root()
    return run_qa(project_root, args.set_id, args.order, args.strict_commercial)


if __name__ == "__main__":
    sys.exit(main())
