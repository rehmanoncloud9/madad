#!/usr/bin/env python3
"""
Madad 2.0 — Distribution Builder (Python edition)
Builds the shareable zip: dist/Madad_v2.0_portable.zip

1. Copies core files to dist/Madad_v2.0
2. Bundles the pre-built C++ engine binary
3. Bundles DEMO sample course and DEMO-only registry.json
4. Excludes __pycache__, logs, temporary files
5. Zips to dist/Madad_v2.0_portable.zip
"""

import os
import sys
import shutil
import json
import zipfile
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent.parent
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    out_dir = root / "dist" / "Madad_v2.0"
    zip_path = root / "dist" / "Madad_v2.0_portable.zip"

    print("\n" + "="*50)
    print("      Madad 2.0 Distribution Builder")
    print("="*50 + "\n")

    # Clean old build
    if out_dir.exists():
        print(f"[*] Cleaning old dist directory: {out_dir}")
        shutil.rmtree(out_dir, ignore_errors=True)
    if zip_path.exists():
        zip_path.unlink()

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Launcher and metadata files
    print("[1/7] Copying launcher & config files...")
    root_files = [
        "Madad.exe",
        "launch.vbs",
        "run.bat",
        "install.bat",
        "requirements.txt",
        "INSTALL.md",
        "DEPLOYMENT.md",
        "README.md",
        "LICENSE",
    ]
    for fname in root_files:
        src = root / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
            print(f"  + {fname}")
        else:
            print(f"  - (optional skipped) {fname}")

    # 2. Python Brain
    print("\n[2/7] Copying Python brain...")
    shutil.copytree(
        root / "brain",
        out_dir / "brain",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".pytest_cache")
    )
    print("  [OK] brain/ copied (clean, no pycache)")

    # 3. GUI
    print("\n[3/7] Copying GUI...")
    shutil.copytree(
        root / "gui",
        out_dir / "gui",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
    )
    print("  [OK] gui/ copied")

    # 4. Engine Binary
    print("\n[4/7] Bundling C++ engine binary...")
    engine_bin = root / "engine" / "build" / "madad_engine.exe"
    dest_engine_dir = out_dir / "engine" / "build"
    dest_engine_dir.mkdir(parents=True, exist_ok=True)
    if engine_bin.exists():
        shutil.copy2(engine_bin, dest_engine_dir / "madad_engine.exe")
        engine_size_kb = engine_bin.stat().st_size / 1024
        print(f"  [OK] madad_engine.exe bundled ({engine_size_kb:.1f} KB)")
    else:
        print("  [WARN] engine/build/madad_engine.exe not found.")
        print("         Recipients will need to build it with MinGW g++.")

    # 5. DEMO Course & Registry
    print("\n[5/7] Bundling DEMO course & sanitized registry...")
    demo_src = root / "data" / "courses" / "DEMO"
    demo_dest = out_dir / "data" / "courses" / "DEMO"
    if demo_src.exists():
        shutil.copytree(demo_src, demo_dest, dirs_exist_ok=True)
        print("  [OK] DEMO course bundled")
    else:
        demo_dest.mkdir(parents=True, exist_ok=True)
        print("  [WARN] data/courses/DEMO not found, created empty folder")

    # Registry with only DEMO (compliant with Madad CRC32 checksummed format)
    reg_file = root / "data" / "registry.json"
    dest_reg_file = out_dir / "data" / "registry.json"
    dest_reg_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        from brain.interface_files import read_registry, write_json_family
        demo_reg = {}
        if reg_file.exists():
            full_reg = read_registry(str(reg_file))
            if "DEMO" in full_reg:
                demo_reg["DEMO"] = full_reg["DEMO"]
        
        payload = json.dumps({"courses": demo_reg}, ensure_ascii=False, indent=2).encode("utf-8")
        write_json_family(str(dest_reg_file), payload, "registry")
        print(f"  [OK] Valid checksummed registry written ({len(demo_reg)} courses: {list(demo_reg.keys())})")
    except Exception as e:
        print(f"  [!] Note: registry error ({e}), writing fallback registry")
        demo_payload = json.dumps({"courses": {}}, ensure_ascii=False, indent=2).encode("utf-8")
        from brain.interface_files import write_json_family
        write_json_family(str(dest_reg_file), demo_payload, "registry")

    # 6. Figures & Reports (optional)
    print("\n[6/7] Copying figures/reports...")
    rep_figs = root / "reports" / "figures"
    if rep_figs.exists():
        dest_figs = out_dir / "reports" / "figures"
        shutil.copytree(rep_figs, dest_figs, dirs_exist_ok=True)
        print("  [OK] reports/figures/ bundled")

    # 7. Create ZIP
    print("\n[7/7] Compressing into portable ZIP archive...")
    file_count = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in out_dir.rglob("*"):
            if file_path.is_file():
                arcname = file_path.relative_to(out_dir.parent)
                zf.write(file_path, arcname)
                file_count += 1

    zip_size_mb = zip_path.stat().st_size / (1024 * 1024)

    print("\n" + "="*50)
    print("              BUILD SUCCESSFUL")
    print("="*50)
    print(f"Portable Folder : {out_dir}")
    print(f"Archive Output  : {zip_path}")
    print(f"Total Files     : {file_count}")
    print(f"Archive Size    : {zip_size_mb:.2f} MB")
    print("\nRecipients quick-start:")
    print("  1. Unzip Madad_v2.0_portable.zip")
    print("  2. Double-click install.bat (one-time setup)")
    print("  3. Double-click launch.vbs  (starts app & opens browser)")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
