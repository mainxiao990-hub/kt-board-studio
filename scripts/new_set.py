#!/usr/bin/env python3
"""
new_set.py - Initialize a new isolated SKU/set skeleton following the YS-01 standard.

Creates:
  sets/<SET_ID>/
    ├── 00_raw_ingest/      (local-only raw PNG assets)
    ├── 01_ref/             (local-only 3:4 concept showcase images)
    ├── 02_master/          (local-only master artworks & SVG templates - NEVER delivered)
    ├── 03_orders/TEST_001/ (sample order skeleton: input_photos/, output_print/, order.json)
    ├── 04_showcase_xhs/    (watermarked 3:4 Xiaohongshu previews)
    └── 05_delivery_zip/    (Way-A buyer delivery ZIPs)
  config/<slug>_defaults.json
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

from common import (
    get_project_root,
    get_set_paths,
    get_sku_config_path,
    load_json,
    save_json,
    sku_slug,
    validate_identifier,
)


def create_new_set(project_root: Path, set_id: str, set_name: str, force: bool) -> None:
    set_id = validate_identifier(set_id, kind="set ID")
    slug = sku_slug(set_id)

    sp = get_set_paths(project_root, set_id)
    set_dir = sp["set_dir"]
    cfg_path = get_sku_config_path(project_root, set_id)
    base_cfg_path = get_sku_config_path(project_root, "YS-01")

    if not base_cfg_path.exists():
        raise FileNotFoundError(f"Base template config missing: {base_cfg_path}")

    if not force:
        if set_dir.exists():
            raise FileExistsError(f"Set directory already exists: {set_dir} (pass --force to overwrite files)")
        if cfg_path.exists():
            raise FileExistsError(f"Config already exists: {cfg_path} (pass --force to overwrite)")

    # 1. Create standard isolated directory structure (00_raw_ingest -> 05_delivery_zip)
    subdirs = [
        set_dir / "00_raw_ingest",
        set_dir / "01_ref",
        set_dir / "02_master",
        set_dir / "03_orders" / "TEST_001" / "input_photos",
        set_dir / "03_orders" / "TEST_001" / "output_print",
        set_dir / "04_showcase_xhs",
        set_dir / "05_delivery_zip",
    ]
    for d in subdirs:
        d.mkdir(parents=True, exist_ok=True)

    # 2. Generate config/<slug>_defaults.json based on YS-01 standard
    base_cfg = load_json(base_cfg_path)
    new_cfg = copy.deepcopy(base_cfg)
    new_cfg["set_id"] = set_id
    new_cfg["set_name"] = set_name or f"{set_id} 定制周岁宴落地背景板（主板 + 左勺贴片 + 右叉贴片）"

    piece_tpl_map = {
        "main_board": f"{slug}_main_template.svg",
        "left_spoon": f"{slug}_spoon_template.svg",
        "right_fork": f"{slug}_fork_template.svg",
    }
    for pkey, tpl_name in piece_tpl_map.items():
        if pkey in new_cfg["pieces"]:
            new_cfg["pieces"][pkey]["template_file"] = tpl_name
            if pkey == "main_board":
                # Cleared until ingest_asset.py --sku <SET_ID> detects real slots & nickname box
                new_cfg["pieces"][pkey]["photo_slots"] = []
                new_cfg["pieces"][pkey].pop("nickname_box_mm", None)
                new_cfg["pieces"][pkey].pop("artwork_placed_mm", None)
            else:
                new_cfg["pieces"][pkey].pop("artwork_placed_mm", None)
                new_cfg["pieces"][pkey].pop("cutline_outer_bbox_mm", None)

    save_json(cfg_path, new_cfg)

    # 3. Read current brand watermark for TEST_001 order.json skeleton
    wm_cfg_path = project_root / "assets" / "watermark_logo" / "watermark_config.json"
    wm_text = "FORM & MOOD · 形绪视觉"
    if wm_cfg_path.exists():
        wm_cfg = load_json(wm_cfg_path)
        wm_text = str(wm_cfg.get("watermark_text") or wm_cfg.get("brand_name") or wm_text)

    sample_order = {
        "order_id": "TEST_001",
        "set_id": set_id,
        "baby_nickname": "小糯米",
        "subtitle": "",
        "brand_watermark": wm_text,
        "watermark_text": wm_text,
        "dpi": int(new_cfg.get("dpi", 100)),
        "notes": f"{set_id} 初始化测试单（方式 A：仅交付印刷成品包，严禁外发母版与原料图）",
        "photo_adjustments": {},
    }
    save_json(set_dir / "03_orders" / "TEST_001" / "order.json", sample_order)

    # 4. Write concise local guide READMEs in 00_raw_ingest/, 01_ref/, and 02_master/
    (set_dir / "00_raw_ingest" / "README_RAW.md").write_text(
        f"# {set_id} 原料图入库目录（`00_raw_ingest/`）\n\n"
        "> 仅限本地留存，**严禁进入 `05_delivery_zip/`**。\n\n"
        "请将 3 张透明底真 PNG 原料图放入本目录：\n"
        f"- `{slug}_main_raw.png`（含 12 个亮绿 `#00FF00` 圆洞的主板图）\n"
        f"- `{slug}_spoon_raw.png`（左贴片/左勺图）\n"
        f"- `{slug}_fork_raw.png`（右贴片/右叉图）\n\n"
        f"放入后执行：`python scripts/ingest_asset.py --sku {set_id}`\n",
        encoding="utf-8",
    )

    (set_dir / "01_ref" / "README_REF.md").write_text(
        f"# {set_id} 参考图与 3:4 概念展示图目录（`01_ref/`）\n\n"
        "放入此目录的 3:4 概念图会在运行 `pack_and_watermark.py` 或 `run_order.py` 时自动批量加斜向水印导出到 `04_showcase_xhs/`。\n"
        "本目录内容**严禁**进入 `05_delivery_zip/`。\n",
        encoding="utf-8",
    )

    (set_dir / "02_master" / "README_FIGMA.md").write_text(
        f"# {set_id} 母版目录（`02_master/`）\n\n"
        "> **安全红线**：本目录所有 SVG、高分底图及 `.fig` 文件仅限本地留存，**严禁发给买家**。\n\n"
        f"1. 运行 `python scripts/ingest_asset.py --sku {set_id}` 自动生成真实母版底图、12 照片槽、昵称框与 1:1 矢量刀线。\n"
        f"2. 如需在 Figma 中微调，导出时务必勾选 `Include \"id\" attribute` 并取消勾选 `Outline text`。\n"
        f"3. 完成后运行 `python scripts/run_order.py --set {set_id} --order TEST_001` 执行全量严格门禁验收。\n",
        encoding="utf-8",
    )

    print("=" * 78)
    print(f"[DONE] Initialized new SKU skeleton: {set_id}")
    print(f"  Set Directory : {set_dir}")
    print(f"  Config File   : {cfg_path}")
    print("  Next Steps:")
    print(f"    1. Put 3 PNG raw assets into sets/{set_id}/00_raw_ingest/ ({slug}_main/spoon/fork_raw.png)")
    print(f"    2. Run: python scripts/ingest_asset.py --sku {set_id}")
    print(f"    3. Put 12 test photos into sets/{set_id}/03_orders/TEST_001/input_photos/")
    print(f"    4. Run: python scripts/run_order.py --set {set_id} --order TEST_001")
    print("=" * 78)


def main() -> int:
    parser = argparse.ArgumentParser(description="Scaffold a new isolated KT board SKU set (e.g. YS-02).")
    parser.add_argument("--set", dest="set_id", required=True, help="New SKU/Set ID (e.g. YS-02)")
    parser.add_argument("--name", dest="set_name", default="", help="Optional Chinese display name for the set")
    parser.add_argument("--force", action="store_true", help="Allow overwriting an existing set directory/config")
    args = parser.parse_args()

    project_root = get_project_root()
    create_new_set(project_root=project_root, set_id=args.set_id, set_name=args.set_name, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
