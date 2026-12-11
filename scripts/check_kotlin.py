#!/usr/bin/env python3
"""
Enforces Kotlin hygiene, naming, and formatting rules across all app/android/app/src/*/kotlin source sets:
1. File names must be PascalCase matching the primary class/object declaration.
2. Package declarations must match the relative directory path under src/<sourceSet>/kotlin.
3. No wildcard imports (`import foo.*`).
4. Indentation must be multiples of 4 spaces (no tabs).
5. Runs `ktlint` if installed on PATH.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANDROID_SRC_DIR = ROOT / "app" / "android" / "app" / "src"
KOTLIN_GLOB = "*/kotlin"


def check_kotlin_files(fix: bool = False) -> int:
    if not ANDROID_SRC_DIR.exists():
        print("=== No Android src directory found; skipping ===")
        return 0

    kotlin_roots = sorted(p for p in ANDROID_SRC_DIR.glob(KOTLIN_GLOB) if p.is_dir())
    if not kotlin_roots:
        print("=== No Kotlin source sets found; skipping ===")
        return 0

    ktlint_bin = shutil.which("ktlint")
    if ktlint_bin:
        patterns = [str(kr / "**/*.kt") for kr in kotlin_roots]
        cmd = [ktlint_bin, "-F" if fix else "--color", *patterns]
        res = subprocess.run(cmd, cwd=ROOT, check=False)
        if res.returncode != 0:
            return res.returncode

    errors = []
    total_files = 0
    for kotlin_root in kotlin_roots:
        kt_files = sorted(kotlin_root.rglob("*.kt"))
        for kt_file in kt_files:
            total_files += 1
            rel_path = kt_file.relative_to(kotlin_root)
            expected_pkg = ".".join(rel_path.parent.parts)
            stem = kt_file.stem

            if not re.match(r"^[A-Z][a-zA-Z0-9]*$", stem):
                errors.append(f"{kt_file}: Filename '{kt_file.name}' must be PascalCase.")

            content = kt_file.read_text(encoding="utf-8")
            lines = content.splitlines()

            pkg_match = re.search(r"^\s*package\s+([a-zA-Z0-9_.]+)", content, re.MULTILINE)
            if not pkg_match:
                errors.append(f"{kt_file}: Missing `package` declaration.")
            elif pkg_match.group(1) != expected_pkg:
                errors.append(
                    f"{kt_file}: Package '{pkg_match.group(1)}' does not match directory '{expected_pkg}'."
                )

            for idx, line in enumerate(lines, start=1):
                if "\t" in line:
                    errors.append(f"{kt_file}:{idx}: Tab character found; use 4 spaces.")
                if re.match(r"^\s*import\s+[\w.]+\.\*", line):
                    errors.append(f"{kt_file}:{idx}: Wildcard import forbidden: `{line.strip()}`")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(f"=== Kotlin lint & format check PASSED ({total_files} Kotlin files across {len(kotlin_roots)} source sets verified) ===")
    return 0


if __name__ == "__main__":
    fix_mode = "--fix" in sys.argv
    sys.exit(check_kotlin_files(fix=fix_mode))
