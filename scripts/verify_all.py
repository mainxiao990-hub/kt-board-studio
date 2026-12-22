#!/usr/bin/env python3
"""
verify_all.py - One-command full regression verifier for all YS-* SKUs and offline menu.

1) Discovers all sets/YS-* SKUs with matching config/ys*_defaults.json
2) Runs `run_order.py --set <SKU> --order TEST_001` for every SKU
3) Verifies qa_report.json has WARN == 0 and FAIL == 0 for every SKU
4) Runs `build_menu.py` to rebuild & verify menu_site/index.html (0 external links)
5) Prints a unified summary table; returns non-zero immediately if ANY check fails or warns.
"""

from __future__ import annotations

import subprocess
import sys
import time
from typing import Any

from common import (
    discover_sets,
    get_order_paths,
    get_project_root,
    get_sku_mode,
    load_json,
    load_sku_defaults,
)


def main() -> int:
    project_root = get_project_root()
    scripts_dir = project_root / "scripts"
    py = sys.executable

    skus = discover_sets(project_root)
    if not skus:
        print("[ERROR] No sets/YS-* SKUs discovered!", file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []
    any_problem = False
    t_all = time.perf_counter()

    for sku in skus:
        _, defaults = load_sku_defaults(project_root, sku)
        mode = get_sku_mode(defaults)
        op = get_order_paths(project_root, sku, "TEST_001")

        print("#" * 88, flush=True)
        print(f"[VERIFY SKU] {sku} (mode={mode}) -> TEST_001", flush=True)
        print("#" * 88, flush=True)

        t0 = time.perf_counter()
        proc = subprocess.run(
            [py, str(scripts_dir / "run_order.py"), "--set", sku, "--order", "TEST_001"],
            cwd=str(project_root),
        )
        elapsed = time.perf_counter() - t0

        p_cnt, w_cnt, f_cnt = 0, 0, 1
        if op["qa_report_json"].exists():
            rep = load_json(op["qa_report_json"])
            summ = rep.get("summary") or {}
            p_cnt = int(summ.get("pass", 0))
            w_cnt = int(summ.get("warn", 0))
            f_cnt = int(summ.get("fail", 0))

        ok = proc.returncode == 0 and w_cnt == 0 and f_cnt == 0
        if not ok:
            any_problem = True
        rows.append(
            {
                "target": f"{sku} / TEST_001",
                "mode": mode,
                "pass": p_cnt,
                "warn": w_cnt,
                "fail": f_cnt,
                "elapsed": elapsed,
                "status": "PASS" if ok else "FAIL",
            }
        )

    # Rebuild & verify offline menu catalog
    print("#" * 88, flush=True)
    print("[VERIFY MENU] scripts/build_menu.py", flush=True)
    print("#" * 88, flush=True)
    t_m0 = time.perf_counter()
    m_proc = subprocess.run([py, str(scripts_dir / "build_menu.py")], cwd=str(project_root))
    m_elapsed = time.perf_counter() - t_m0
    menu_ok = m_proc.returncode == 0 and (project_root / "menu_site" / "index.html").exists()
    if not menu_ok:
        any_problem = True

    total_elapsed = time.perf_counter() - t_all

    print("\n" + "=" * 88, flush=True)
    print("FULL REGRESSION SUMMARY (verify_all.py)", flush=True)
    print("=" * 88, flush=True)
    print(f"{'TARGET':22s} | {'MODE':14s} | {'PASS':>5s} | {'WARN':>5s} | {'FAIL':>5s} | {'TIME':>7s} | STATUS", flush=True)
    print("-" * 88, flush=True)
    for r in rows:
        print(
            f"{r['target']:22s} | {r['mode']:14s} | {r['pass']:5d} | {r['warn']:5d} | {r['fail']:5d} | "
            f"{r['elapsed']:6.2f}s | {r['status']}",
            flush=True,
        )
    print(
        f"{'menu_site/index.html':22s} | {'offline_menu':14s} | {'-':>5s} | {'-':>5s} | {'-':>5s} | "
        f"{m_elapsed:6.2f}s | {'PASS' if menu_ok else 'FAIL'}",
        flush=True,
    )
    print("-" * 88, flush=True)
    overall = "ALL GREEN (PASS)" if not any_problem else "FAILED (NON-ZERO EXIT)"
    print(f"OVERALL: {overall} | Total time: {total_elapsed:.2f}s", flush=True)
    print("=" * 88, flush=True)
    return 0 if not any_problem else 1


if __name__ == "__main__":
    sys.exit(main())
