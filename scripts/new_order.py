#!/usr/bin/env python3
"""
new_order.py - One-command daily order creation (& optional full production run).

Examples:
  Photo-custom SKU (YS-01):
    python scripts/new_order.py --set YS-01 --order ORD_20261222_01 --nickname "小糯米" --photos-dir "D:\\client_photos" --run

  Fixed ready-to-print SKU (YS-02):
    python scripts/new_order.py --set YS-02 --order ORD_20261222_02 --run
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from common import (
    IMAGE_EXTS,
    get_dynamic_text_fields,
    get_order_paths,
    get_project_root,
    get_sku_mode,
    get_total_photo_slots,
    load_json,
    load_sku_defaults,
    natural_sort_key,
    save_json,
    validate_identifier,
)


def ingest_client_photos(
    photos_src_dir: Path,
    photos_dst_dir: Path,
    required_count: int,
) -> list[dict[str, Any]]:
    """
    Scan photos_src_dir naturally, validate image count & readability, apply EXIF orientation,
    and save normalized RGB JPEGs as 01.jpg .. NN.jpg into photos_dst_dir.
    """
    if not photos_src_dir.exists() or not photos_src_dir.is_dir():
        raise FileNotFoundError(f"Client photos directory not found: {photos_src_dir}")

    candidates = sorted(
        [p for p in photos_src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=natural_sort_key,
    )
    if len(candidates) < required_count:
        raise ValueError(
            f"Insufficient photos in '{photos_src_dir}': found {len(candidates)}, "
            f"but SKU requires {required_count} photos."
        )
    if len(candidates) > required_count:
        raise ValueError(
            f"Ambiguous photo count in '{photos_src_dir}': found {len(candidates)} images, "
            f"expected exactly {required_count}. Keep only the {required_count} target photos to avoid mismatch."
        )

    photos_dst_dir.mkdir(parents=True, exist_ok=True)
    imported: list[dict[str, Any]] = []
    for idx, src in enumerate(candidates, start=1):
        dst_name = f"{idx:02d}.jpg"
        dst_path = photos_dst_dir / dst_name
        try:
            with Image.open(src) as raw:
                im = ImageOps.exif_transpose(raw)
                if im.mode in ("RGBA", "LA", "P"):
                    bg = Image.new("RGB", im.size, (255, 255, 255))
                    rgba = im.convert("RGBA")
                    bg.paste(rgba, mask=rgba.split()[-1])
                    im = bg
                else:
                    im = im.convert("RGB")
                w, h = im.size
                im.save(dst_path, format="JPEG", quality=95, subsampling=0, optimize=True)
        except Exception as exc:
            raise RuntimeError(f"Failed to decode client photo '{src.name}': {exc}") from exc

        imported.append({"slot": idx, "src": src.name, "dst": dst_name, "size": [w, h], "short_side": min(w, h)})
    return imported


def create_order(args: argparse.Namespace) -> int:
    project_root = get_project_root()
    set_id = validate_identifier(args.set_id, kind="set ID")
    order_id = validate_identifier(args.order_id, kind="order ID")

    _, defaults = load_sku_defaults(project_root, set_id)
    sku_mode = get_sku_mode(defaults)
    total_slots = get_total_photo_slots(defaults)
    op = get_order_paths(project_root, set_id, order_id)

    # Guard against accidental overwrite of an existing order
    if op["order_dir"].exists():
        if not args.force:
            print(
                f"[ERROR] Order directory already exists: {op['order_dir']}\n"
                "        Choose a new --order ID, or pass --force to overwrite.",
                file=sys.stderr,
            )
            return 2
        shutil.rmtree(op["order_dir"])

    # Validate mode-specific required inputs BEFORE creating directories
    dyn_fields = get_dynamic_text_fields(defaults)
    dyn_field_names = {f["field"] for f in dyn_fields}
    nickname = (args.nickname or "").strip()
    age_val = (args.age or "").strip()
    name_val = (args.name or "").strip() or nickname
    recipient_val = (args.recipient or "").strip() or nickname

    if dyn_fields:
        if "age" in dyn_field_names and not age_val:
            print(f"[ERROR] SKU '{set_id}' requires --age (e.g. --age \"5\").", file=sys.stderr)
            return 2
        if "name" in dyn_field_names and not name_val:
            print(f"[ERROR] SKU '{set_id}' requires --name or --nickname (e.g. --name \"Mia's\").", file=sys.stderr)
            return 2
        if "recipient" in dyn_field_names and not recipient_val:
            print(f"[ERROR] SKU '{set_id}' requires --recipient (e.g. --recipient \"陈小姐\").", file=sys.stderr)
            return 2
    elif sku_mode in ("photo_custom", "text_only", "text_custom") and not nickname:
        print(
            f"[ERROR] SKU '{set_id}' (mode={sku_mode}) requires --nickname (e.g. --nickname \"小糯米\").",
            file=sys.stderr,
        )
        return 2

    if sku_mode == "photo_custom" and total_slots > 0:
        if not args.photos_dir:
            print(
                f"[ERROR] SKU '{set_id}' (mode=photo_custom, {total_slots} slots) requires --photos-dir.",
                file=sys.stderr,
            )
            return 2
        photos_src = Path(args.photos_dir).expanduser()
        if not photos_src.exists() or not photos_src.is_dir():
            print(f"[ERROR] --photos-dir does not exist or is not a directory: {photos_src}", file=sys.stderr)
            return 2
    else:
        photos_src = None
        if sku_mode == "fixed_set":
            nickname = ""

    # Create order directories
    op["photos_dir"].mkdir(parents=True, exist_ok=True)
    op["output_dir"].mkdir(parents=True, exist_ok=True)

    # Copy & normalize client photos for photo_custom SKUs
    imported_photos: list[dict[str, Any]] = []
    if sku_mode == "photo_custom" and photos_src is not None:
        try:
            imported_photos = ingest_client_photos(photos_src, op["photos_dir"], total_slots)
        except Exception as exc:
            shutil.rmtree(op["order_dir"], ignore_errors=True)
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2

    # Read default brand watermark
    wm_cfg_path = project_root / "assets" / "watermark_logo" / "watermark_config.json"
    wm_text = "FORM & MOOD · 形绪视觉"
    if wm_cfg_path.exists():
        wm_cfg = load_json(wm_cfg_path)
        wm_text = str(wm_cfg.get("watermark_text") or wm_cfg.get("brand_name") or wm_text)

    order_cfg: dict[str, Any] = {
        "order_id": order_id,
        "set_id": set_id,
        "sku_mode": sku_mode,
        "baby_nickname": nickname or name_val or recipient_val,
        "subtitle": (args.subtitle or "").strip(),
        "brand_watermark": wm_text,
        "watermark_text": wm_text,
        "dpi": int(args.dpi or defaults["dpi"]),
        "notes": args.notes or f"Created via new_order.py ({sku_mode})",
        "photo_adjustments": {},
    }
    if age_val:
        order_cfg["age"] = age_val
    if name_val and "name" in dyn_field_names:
        order_cfg["name"] = name_val
    if recipient_val and "recipient" in dyn_field_names:
        order_cfg["recipient"] = recipient_val
    save_json(op["order_json"], order_cfg)

    print("=" * 80, flush=True)
    print(f"[DONE] Created order {set_id} / {order_id} (mode={sku_mode})", flush=True)
    print(f"  Order Dir  : {op['order_dir']}", flush=True)
    if recipient_val and "recipient" in dyn_field_names:
        print(f"  Recipient  : {recipient_val}", flush=True)
    elif nickname:
        print(f"  Nickname   : {nickname}", flush=True)
    if imported_photos:
        min_short = min(p["short_side"] for p in imported_photos)
        print(
            f"  Photos     : {len(imported_photos)} normalized -> 01.jpg..{len(imported_photos):02d}.jpg "
            f"(min short side={min_short}px)",
            flush=True,
        )
    print("=" * 80, flush=True)

    if args.run:
        cmd = [
            sys.executable,
            str(project_root / "scripts" / "run_order.py"),
            "--set",
            set_id,
            "--order",
            order_id,
            "--color-mode",
            args.color_mode,
        ]
        if args.dpi is not None:
            cmd.extend(["--dpi", str(args.dpi)])
        if args.icc_profile:
            cmd.extend(["--icc-profile", args.icc_profile])
        proc = subprocess.run(cmd, cwd=str(project_root))
        return proc.returncode

    print(f"[NEXT] Run production pipeline: python scripts/run_order.py --set {set_id} --order {order_id}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a new KT board order and optionally run full production.")
    parser.add_argument("--set", dest="set_id", default="YS-01", help="SKU/Set ID (e.g. YS-01, YS-02)")
    parser.add_argument("--order", dest="order_id", required=True, help="New unique Order ID (e.g. ORD_20261222_01)")
    parser.add_argument("--nickname", default="", help="Baby/custom nickname (compatible with YS-01 and name field)")
    parser.add_argument("--age", default="", help="Dynamic age field (e.g. YS-03: --age \"5\")")
    parser.add_argument("--name", default="", help="Dynamic name field (e.g. YS-03: --name \"Mia's\")")
    parser.add_argument("--recipient", default="", help="Dynamic recipient/honoree name (e.g. YS-04: --recipient \"陈小姐\")")
    parser.add_argument("--subtitle", default="", help="Optional subtitle override")
    parser.add_argument("--photos-dir", default="", help="Directory containing client photos (required for photo_custom)")
    parser.add_argument("--dpi", type=int, default=None, help="Optional DPI override")
    parser.add_argument("--color-mode", choices=["srgb", "cmyk"], default="srgb")
    parser.add_argument("--icc-profile", default=None)
    parser.add_argument("--notes", default="", help="Optional internal order notes")
    parser.add_argument("--run", action="store_true", help="Immediately run run_order.py (build -> pack -> strict QA)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing order directory if present")
    args = parser.parse_args()
    return create_order(args)


if __name__ == "__main__":
    sys.exit(main())
