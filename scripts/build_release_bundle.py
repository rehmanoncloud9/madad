"""Build release bundle script for Madad 2.0 (Phase 3 Release Checklist).

Prepares the distribution folder `dist/Madad_v2.0/` containing:
  - launch.vbs & run.bat
  - Pre-built madad_engine.exe
  - Python brain and gui packages
  - Bundled DEMO course & registry
  - Portable desktop launcher setup
"""

from __future__ import annotations

import os
import shutil
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST_DIR = os.path.join(REPO_ROOT, "dist", "Madad_v2.0")


def build_bundle() -> bool:
    print(f"[*] Packaging Madad 2.0 standalone release to {DIST_DIR}...")
    if os.path.exists(DIST_DIR):
        shutil.rmtree(DIST_DIR)
    os.makedirs(DIST_DIR, exist_ok=True)

    # 1. Verify Engine binary
    engine_bin = os.path.join(REPO_ROOT, "engine", "build", "madad_engine.exe")
    if not os.path.exists(engine_bin):
        print(f"[!] Error: Engine binary missing at {engine_bin}. Run engine/build.bat first.")
        return False

    os.makedirs(os.path.join(DIST_DIR, "engine", "build"), exist_ok=True)
    shutil.copy2(engine_bin, os.path.join(DIST_DIR, "engine", "build", "madad_engine.exe"))

    # 2. Copy Launchers & Manifests
    for f in ["run.bat", "launch.vbs", "README.md", "LICENSE"]:
        src = os.path.join(REPO_ROOT, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(DIST_DIR, f))

    # 3. Copy Code Modules
    for pkg in ["brain", "gui"]:
        src = os.path.join(REPO_ROOT, pkg)
        dst = os.path.join(DIST_DIR, pkg)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # 4. Copy Bundled Data & Sample Course
    os.makedirs(os.path.join(DIST_DIR, "data"), exist_ok=True)
    reg_src = os.path.join(REPO_ROOT, "data", "registry.json")
    if os.path.exists(reg_src):
        shutil.copy2(reg_src, os.path.join(DIST_DIR, "data", "registry.json"))

    demo_src = os.path.join(REPO_ROOT, "data", "courses", "DEMO")
    if os.path.exists(demo_src):
        shutil.copytree(demo_src, os.path.join(DIST_DIR, "data", "courses", "DEMO"))

    print(f"[+] Successfully staged release package to {DIST_DIR}")
    return True


if __name__ == "__main__":
    success = build_bundle()
    sys.exit(0 if success else 1)
