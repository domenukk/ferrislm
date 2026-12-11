#!/usr/bin/env python3
"""Validate WORKGROUP_SIZE_KEY limits in Rust sources."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    print("=== Checking WORKGROUP_SIZE_KEY limits ===")

    failed = False
    def_re = re.compile(r"define\([^,]+,\s*([0-9]+)\)")

    for f in sorted((root / "crates").rglob("*.rs")):
        rel = str(f.relative_to(root))
        for line_num, line in enumerate(f.read_text(encoding="utf-8").splitlines(), start=1):
            if "define(WORKGROUP_SIZE_KEY" in line:
                m = def_re.search(line)
                if m:
                    val = int(m.group(1))
                    if val > 256:
                        print(f"ERROR: found workgroup size {val} > 256 in:")
                        print(f"{rel}:{line_num}:{line}")
                        failed = True

    if failed:
        print("=== Workgroup limits check FAILED ===")
        return 1

    print("=== Workgroup limits check PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
