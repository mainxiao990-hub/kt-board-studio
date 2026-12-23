#!/usr/bin/env python3
"""
common.py - Shared path resolution, config loading, SKU mode detection, and Way-A
delivery security helpers for KT Board Studio.

All file paths use pathlib.Path and all text/JSON I/O enforces UTF-8 encoding.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
MM_PER_INCH = 25.4
PT_PER_INCH = 72.0
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

VALID_SKU_MODES = ("photo_custom", "fixed_set", "text_only", "text_custom")


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def natural_sort_key(value: str | Path) -> list[Any]:
    name = value.name if isinstance(value, Path) else str(value)
    parts = re.split(r"(\d+)", name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def validate_identifier(raw: str, kind: str = "identifier") -> str:
    cleaned = raw.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,63}", cleaned):
        raise ValueError(
            f"Invalid {kind} '{raw}'. Use ASCII letters, digits, '-' or '_' only (e.g. YS-01, ORD_20261222_01)."
        )
    return cleaned


def sku_slug(set_id: str) -> str:
    return set_id.replace("-", "").lower()


def order_prefix(set_id: str, order_id: str) -> str:
    return f"{set_id.replace('-', '')}_{order_id}"


def mm_to_px(mm: float, dpi: int) -> int:
    return int(round(mm / MM_PER_INCH * dpi))


def mm_to_pt(mm: float) -> float:
    return mm / MM_PER_INCH * PT_PER_INCH


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_path_within(candidate: Path, base_dir: Path, label: str = "path") -> Path:
    resolved_base = base_dir.resolve()
    resolved_cand = candidate.resolve()
    try:
        resolved_cand.relative_to(resolved_base)
    except ValueError as exc:
        raise RuntimeError(f"SECURITY BLOCK: {label} escapes allowed directory '{resolved_base}': {candidate}") from exc
    return resolved_cand


def get_sku_config_path(project_root: Path, set_id: str) -> Path:
    return project_root / "config" / f"{sku_slug(set_id)}_defaults.json"


def get_set_paths(project_root: Path, set_id: str) -> dict[str, Path]:
    set_dir = project_root / "sets" / set_id
    return {
        "set_dir": set_dir,
        "raw_dir": set_dir / "00_raw_ingest",
        "ref_dir": set_dir / "01_ref",
        "master_dir": set_dir / "02_master",
        "orders_dir": set_dir / "03_orders",
        "xhs_dir": set_dir / "04_showcase_xhs",
        "zip_dir": set_dir / "05_delivery_zip",
    }


def get_order_paths(project_root: Path, set_id: str, order_id: str) -> dict[str, Path]:
    sp = get_set_paths(project_root, set_id)
    order_dir = sp["orders_dir"] / order_id
    prefix = order_prefix(set_id, order_id)
    return {
        **sp,
        "order_dir": order_dir,
        "order_json": order_dir / "order.json",
        "photos_dir": order_dir / "input_photos",
        "output_dir": order_dir / "output_print",
        "qa_visual_dir": order_dir / "qa_visual",
        "manifest_json": order_dir / "build_manifest.json",
        "qa_report_json": order_dir / "qa_report.json",
        "delivery_zip": sp["zip_dir"] / f"{prefix}_delivery.zip",
        "xhs_showcase": sp["xhs_dir"] / f"{prefix}_xhs_showcase.png",
    }


def load_sku_defaults(project_root: Path, set_id: str) -> tuple[Path, dict[str, Any]]:
    cfg_path = get_sku_config_path(project_root, set_id)
    if not cfg_path.exists():
        raise FileNotFoundError(f"SKU defaults config not found: {cfg_path}")
    data = load_json(cfg_path)
    for req in ("set_id", "dpi", "pieces", "delivery_security"):
        if req not in data:
            raise ValueError(f"SKU defaults config '{cfg_path}' is missing required key '{req}'.")
    return cfg_path, data


def discover_sku_configs(project_root: Path) -> dict[str, dict[str, Any]]:
    config_dir = project_root / "config"
    configs: dict[str, dict[str, Any]] = {}
    for p in sorted(config_dir.glob("ys*_defaults.json"), key=natural_sort_key):
        data = load_json(p)
        sid = str(data.get("set_id") or "").strip()
        if sid:
            configs[sid.upper()] = data
    return configs


def discover_sets(project_root: Path) -> list[str]:
    sets_dir = project_root / "sets"
    if not sets_dir.exists():
        return []
    found = [
        d.name
        for d in sets_dir.iterdir()
        if d.is_dir() and d.name.upper().startswith("YS-") and get_sku_config_path(project_root, d.name).exists()
    ]
    return sorted(found, key=natural_sort_key)


def get_total_photo_slots(defaults: dict[str, Any]) -> int:
    total = 0
    for pcfg in (defaults.get("pieces") or {}).values():
        total += len(pcfg.get("photo_slots") or [])
    return total


def get_primary_piece_key(defaults: dict[str, Any]) -> str:
    pieces = defaults.get("pieces") or {}
    if "main_board" in pieces:
        return "main_board"
    if "left_page" in pieces:
        return "left_page"
    for k in pieces.keys():
        if k.startswith("main"):
            return k
    return next(iter(pieces.keys()))


def get_dynamic_text_fields(defaults: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect all explicit dynamic_texts entries across all pieces (empty for legacy single-nickname SKUs)."""
    fields: list[dict[str, Any]] = []
    for pkey, pcfg in (defaults.get("pieces") or {}).items():
        for dt_item in pcfg.get("dynamic_texts") or []:
            fields.append({"piece_key": pkey, **dt_item})
    return fields


def get_sku_mode(defaults: dict[str, Any]) -> str:
    """
    Classify SKU production mode consistently across all scripts:
      - 'photo_custom': requires client photos (and optionally dynamic text)
      - 'text_only':    no photo slots, requires dynamic text (e.g. nickname)
      - 'fixed_set':    no photo slots, no dynamic text (ready-to-print set)
    """
    explicit = str(defaults.get("sku_mode") or "").strip().lower()
    if explicit in VALID_SKU_MODES:
        return explicit

    total_slots = get_total_photo_slots(defaults)
    has_photos = bool(defaults.get("has_photo_slots", total_slots > 0))
    has_text = bool(defaults.get("has_dynamic_text", True))

    if has_photos or total_slots > 0:
        return "photo_custom"
    if has_text:
        return "text_only"
    return "fixed_set"


def expected_delivery_whitelist(
    defaults: dict[str, Any],
    set_id: str,
    order_id: str,
    output_dir: Path,
) -> list[tuple[Path, str]]:
    """Return exact whitelisted (source_path, zip_arcname) pairs for Way-A buyer delivery."""
    prefix = order_prefix(set_id, order_id)
    whitelist: list[tuple[Path, str]] = []
    for piece_key in defaults["pieces"].keys():
        whitelist.append((output_dir / f"{prefix}_{piece_key}_print.png", f"01_print_files/{prefix}_{piece_key}_print.png"))
        whitelist.append((output_dir / f"{prefix}_{piece_key}_print.jpg", f"01_print_files/{prefix}_{piece_key}_print.jpg"))
        whitelist.append((output_dir / f"{prefix}_{piece_key}_print.tif", f"01_print_files/{prefix}_{piece_key}_print.tif"))
        whitelist.append((output_dir / f"{prefix}_{piece_key}_cutline.svg", f"02_cutlines/{prefix}_{piece_key}_cutline.svg"))
        whitelist.append((output_dir / f"{prefix}_{piece_key}_cutline.pdf", f"02_cutlines/{prefix}_{piece_key}_cutline.pdf"))
    whitelist.append((output_dir / f"{prefix}_print_guide.pdf", f"{prefix}_print_guide.pdf"))
    whitelist.append((output_dir / f"{prefix}_print_guide.txt", f"{prefix}_print_guide.txt"))
    return whitelist


def collect_forbidden_hashes(project_root: Path, set_id: str, order_id: str) -> dict[str, str]:
    """Hash all local-only sensitive assets to detect even renamed leaks into 05_delivery_zip/."""
    op = get_order_paths(project_root, set_id, order_id)
    forbidden_dirs = [
        op["raw_dir"],
        op["ref_dir"],
        op["master_dir"],
        op["photos_dir"],
        op["qa_visual_dir"],
        project_root / "config",
        project_root / "assets" / "fonts",
        project_root / "assets" / "icc",
    ]
    hash_map: dict[str, str] = {}
    for fdir in forbidden_dirs:
        if fdir.exists():
            for p in fdir.rglob("*"):
                if p.is_file():
                    hash_map[sha256_file(p)] = str(p.relative_to(project_root))
    return hash_map


def validate_delivery_member(
    arcname: str,
    member_hash: str,
    defaults: dict[str, Any],
    forbidden_hash_map: dict[str, str],
) -> list[str]:
    """Return list of Way-A security violations for a single ZIP member (empty list = safe)."""
    sec_cfg = defaults["delivery_security"]
    forbidden_exts = {e.lower() for e in sec_cfg.get("forbidden_extensions", [])}
    forbidden_frags = [s.lower() for s in sec_cfg.get("forbidden_name_fragments", [])]

    violations: list[str] = []
    arc_lower = arcname.lower()
    ext = Path(arcname).suffix.lower()
    if ext in forbidden_exts:
        violations.append(f"forbidden_ext:{arcname}")
    for frag in forbidden_frags:
        if frag in arc_lower:
            violations.append(f"forbidden_name({frag}):{arcname}")
    if member_hash in forbidden_hash_map:
        violations.append(f"hash_match({forbidden_hash_map[member_hash]}):{arcname}")
    return violations
