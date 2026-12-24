#!/usr/bin/env python3
"""
publish_menu.py - Sync the single-file offline electronic catalog (menu_site/index.html)
to a dedicated PUBLIC GitHub Pages repository (default: mainxiao990-hub/form-mood-menu).

Strict Way-A isolation guarantees:
  - Refuses to target the private source repository (kt-board-studio).
  - Stages ONLY two files into the public repository root:
      1. index.html   (copied verbatim from menu_site/index.html)
      2. .nojekyll    (0-byte file disabling Jekyll processing on GitHub Pages)
  - Removes any unexpected files in the staging clone before committing.
  - Verifies 0 external URLs and 0 private-asset path leaks inside index.html before push.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common import get_project_root

DEFAULT_PUBLIC_REPO = "mainxiao990-hub/form-mood-menu"
DEFAULT_BRANCH = "main"
FORBIDDEN_REPOS = {"kt-board-studio", "mainxiao990-hub/kt-board-studio"}
ALLOWED_PUBLIC_FILES = {"index.html", ".nojekyll"}
FORBIDDEN_HTML_FRAGMENTS = (
    "00_raw_ingest",
    "02_master",
    "05_delivery_zip",
    "order.json",
    "ys01_defaults.json",
    "ys02_defaults.json",
    "ys03_defaults.json",
    "ys04_defaults.json",
    "input_photos",
)
EXTERNAL_URL_RE = re.compile(r"""(?:src|href|url)\s*[=(]\s*['"]?\s*https?://""", re.IGNORECASE)


def run_cmd(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    if check and proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n{err_msg}")
    return proc


def validate_index_html(html_path: Path) -> tuple[bytes, float]:
    if not html_path.exists():
        raise FileNotFoundError(f"Menu file not found: {html_path}. Run scripts/build_menu.py first.")
    raw_bytes = html_path.read_bytes()
    if len(raw_bytes) < 1024:
        raise ValueError(f"index.html looks unexpectedly small ({len(raw_bytes)} bytes): {html_path}")
    text = raw_bytes.decode("utf-8")
    if EXTERNAL_URL_RE.search(text):
        raise ValueError("Refusing to publish: external http(s):// reference detected inside menu_site/index.html.")
    lowered = text.lower()
    for frag in FORBIDDEN_HTML_FRAGMENTS:
        if frag.lower() in lowered:
            raise ValueError(f"Refusing to publish: forbidden internal fragment '{frag}' found in index.html.")
    size_kb = len(raw_bytes) / 1024.0
    return raw_bytes, size_kb


def validate_repo_target(repo: str) -> tuple[str, str]:
    cleaned = repo.strip().rstrip("/")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    if cleaned.startswith("https://github.com/"):
        cleaned = cleaned[len("https://github.com/") :]
    parts = cleaned.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid GitHub repository slug '{repo}'. Expected 'owner/repo'.")
    owner, name = parts[0], parts[1]
    if name.lower() in FORBIDDEN_REPOS or cleaned.lower() in FORBIDDEN_REPOS:
        raise ValueError(
            f"SAFETY BLOCK: Refusing to publish public static menu to private source repo '{cleaned}'."
        )
    return owner, name


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Publish menu_site/index.html to the dedicated public GitHub Pages catalog repo."
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_PUBLIC_REPO,
        help=f"Target public GitHub repo in 'owner/repo' format (default: {DEFAULT_PUBLIC_REPO})",
    )
    parser.add_argument("--branch", default=DEFAULT_BRANCH, help=f"Target branch (default: {DEFAULT_BRANCH})")
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="Skip running scripts/build_menu.py before publishing (use existing menu_site/index.html)",
    )
    parser.add_argument("--message", default="", help="Custom commit message")
    parser.add_argument("--dry-run", action="store_true", help="Validate and stage locally without pushing")
    args = parser.parse_args()

    project_root = get_project_root()
    owner, repo_name = validate_repo_target(args.repo)
    repo_slug = f"{owner}/{repo_name}"
    repo_url = f"https://github.com/{repo_slug}.git"
    pages_url = f"https://{owner.lower()}.github.io/{repo_name}/"

    if not args.no_build:
        build_script = project_root / "scripts" / "build_menu.py"
        print(f"[STEP 1/3] Rebuilding offline catalog via {build_script.name} ...")
        proc = run_cmd([sys.executable, str(build_script)], cwd=project_root)
        if proc.stdout.strip():
            print(proc.stdout.strip())

    html_src = project_root / "menu_site" / "index.html"
    _, size_kb = validate_index_html(html_src)
    print(f"[STEP 2/3] Verified {html_src} ({size_kb:.1f} KB, 0 external links, 0 internal leaks)")

    if args.dry_run:
        print(f"[DRY-RUN] Ready to publish ONLY {sorted(ALLOWED_PUBLIC_FILES)} to {repo_url} ({args.branch})")
        print(f"[DRY-RUN] Public URL: {pages_url}")
        return 0

    print(f"[STEP 3/3] Syncing ONLY index.html + .nojekyll to {repo_slug} ({args.branch}) ...")
    with tempfile.TemporaryDirectory(prefix="kt_publish_menu_") as tmp_dir:
        stage_dir = Path(tmp_dir) / repo_name
        clone_proc = run_cmd(
            ["git", "clone", "--depth", "1", "--branch", args.branch, repo_url, str(stage_dir)],
            check=False,
        )
        if clone_proc.returncode != 0:
            # Handle freshly created empty repository (no commits on branch yet)
            stage_dir.mkdir(parents=True, exist_ok=True)
            run_cmd(["git", "init", "-b", args.branch], cwd=stage_dir)
            run_cmd(["git", "remote", "add", "origin", repo_url], cwd=stage_dir)

        # Copy git identity from local private repo if set
        for key in ("user.name", "user.email"):
            cfg = run_cmd(["git", "config", "--get", key], cwd=project_root, check=False)
            val = cfg.stdout.strip()
            if val:
                run_cmd(["git", "config", key, val], cwd=stage_dir)

        # Clean any stray files so ONLY index.html and .nojekyll can ever exist in public repo
        for entry in list(stage_dir.iterdir()):
            if entry.name == ".git":
                continue
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()

        shutil.copy2(html_src, stage_dir / "index.html")
        (stage_dir / ".nojekyll").write_bytes(b"")

        # Final whitelist verification before git add
        actual_files = {p.name for p in stage_dir.iterdir() if p.name != ".git"}
        if actual_files != ALLOWED_PUBLIC_FILES:
            raise RuntimeError(f"Staging whitelist mismatch: got {actual_files}, expected {ALLOWED_PUBLIC_FILES}")

        run_cmd(["git", "add", "-A"], cwd=stage_dir)
        status = run_cmd(["git", "status", "--porcelain"], cwd=stage_dir).stdout.strip()
        if not status:
            head_sha = run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=stage_dir).stdout.strip()
            print(f"[OK] Public repo {repo_slug} is already up to date (HEAD {head_sha}).")
            print(f"     Live URL: {pages_url}")
            return 0

        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        commit_msg = args.message.strip() or f"chore: publish electronic catalog ({ts})"
        run_cmd(["git", "commit", "-m", commit_msg], cwd=stage_dir)
        run_cmd(["git", "push", "-u", "origin", args.branch], cwd=stage_dir)
        new_sha = run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=stage_dir).stdout.strip()

    print("=" * 84)
    print(f"[SUCCESS] Published electronic catalog -> {repo_slug} @ {new_sha}")
    print(f"  Files pushed : index.html ({size_kb:.1f} KB), .nojekyll (0 B)")
    print(f"  Public URL   : {pages_url}")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
