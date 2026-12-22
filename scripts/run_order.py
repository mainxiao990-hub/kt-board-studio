#!/usr/bin/env python3
"""
run_order.py - Unified single-command entry point for Way-A KT board orders.

Chains:
  1) build_order.py
  2) pack_and_watermark.py
  3) qa_check.py --strict-commercial (default ON)

Stops immediately on any non-zero exit code with a clear stage error report.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from common import get_order_paths, get_project_root


def run_stage(stage_no: int, total_stages: int, label: str, cmd: list[str], cwd: Path) -> float:
    print("=" * 84, flush=True)
    print(f"[STAGE {stage_no}/{total_stages}] {label}", flush=True)
    print(f"CMD: {' '.join(cmd)}", flush=True)
    print("=" * 84, flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        print("!" * 84, file=sys.stderr, flush=True)
        print(
            f"[ERROR] Pipeline aborted at Stage {stage_no}/{total_stages} ({label}) "
            f"with exit code {proc.returncode} after {elapsed:.2f}s.",
            file=sys.stderr,
            flush=True,
        )
        print("!" * 84, file=sys.stderr, flush=True)
        sys.exit(proc.returncode)
    print(f"[OK] Stage {stage_no}/{total_stages} ({label}) finished in {elapsed:.2f}s.\n", flush=True)
    return elapsed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run full Way-A order pipeline: build -> pack & watermark -> strict QA."
    )
    parser.add_argument("--set", dest="set_id", default="YS-01", help="SKU/Set ID (default: YS-01)")
    parser.add_argument("--order", required=True, help="Order ID folder name under 03_orders/ (e.g. TEST_001)")
    parser.add_argument("--dpi", type=int, default=None, help="Optional DPI override for build_order.py")
    parser.add_argument(
        "--renderer",
        choices=["auto", "inkscape", "playwright"],
        default="auto",
        help="Vector renderer backend (default: auto)",
    )
    parser.add_argument(
        "--color-mode",
        choices=["srgb", "cmyk"],
        default="srgb",
        help="Color space mode (CMYK requires ICC profile in assets/icc/)",
    )
    parser.add_argument("--icc-profile", default=None, help="Optional ICC profile file in assets/icc/")
    parser.add_argument(
        "--no-strict-commercial",
        action="store_true",
        help="Disable --strict-commercial gate (for local non-commercial dry-runs only)",
    )
    args = parser.parse_args()

    project_root = get_project_root()
    scripts_dir = project_root / "scripts"
    py = sys.executable

    op = get_order_paths(project_root, args.set_id, args.order)
    if not op["order_dir"].exists():
        print(f"[ERROR] Order directory not found: {op['order_dir']}", file=sys.stderr)
        return 2
    if not op["order_json"].exists():
        print(f"[ERROR] Missing order.json in: {op['order_dir']}", file=sys.stderr)
        return 2

    build_cmd = [
        py,
        str(scripts_dir / "build_order.py"),
        "--set",
        args.set_id,
        "--order",
        args.order,
        "--renderer",
        args.renderer,
        "--color-mode",
        args.color_mode,
    ]
    if args.dpi is not None:
        build_cmd.extend(["--dpi", str(args.dpi)])
    if args.icc_profile:
        build_cmd.extend(["--icc-profile", args.icc_profile])

    pack_cmd = [
        py,
        str(scripts_dir / "pack_and_watermark.py"),
        "--set",
        args.set_id,
        "--order",
        args.order,
    ]

    qa_cmd = [
        py,
        str(scripts_dir / "qa_check.py"),
        "--set",
        args.set_id,
        "--order",
        args.order,
    ]
    if not args.no_strict_commercial:
        qa_cmd.append("--strict-commercial")

    t_total = 0.0
    t_total += run_stage(1, 3, "Build print files, cutlines & QA visuals", build_cmd, project_root)
    t_total += run_stage(2, 3, "Generate print guide, XHS showcase & delivery ZIP", pack_cmd, project_root)
    t_total += run_stage(3, 3, "Automated QA & Way-A security gate", qa_cmd, project_root)

    print("=" * 84)
    print(f"[SUCCESS] Order {args.set_id} / {args.order} passed all 3 stages in {t_total:.2f}s.")
    print(f"  Buyer Delivery ZIP : {op['delivery_zip']}")
    print(f"  XHS Showcase PNG   : {op['xhs_showcase']}")
    print(f"  3-Min QA Visuals   : {op['qa_visual_dir']}")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
