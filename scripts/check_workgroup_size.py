#!/usr/bin/env python3
"""Validate that no WGSL compute kernel declares more than 256 invocations per workgroup."""

from __future__ import annotations

import re
import sys
from pathlib import Path

MAX_ALLOWED = 256
EXCLUDED_FIXTURE_PREFIXES = (
    "crates/gpu-compute/tests/conformance_fixtures/",  # intentional negative conformance fixtures (L188.L)
)


def check_workgroup_size(root: Path) -> int:
    print(f"=== Checking WGSL shader workgroup sizes (<= {MAX_ALLOWED} invocations) ===")

    failed = False
    checked = 0
    comment_re = re.compile(r"^\s*//")
    wg_re = re.compile(r"@workgroup_size\s*\(([^)]+)\)")

    # 1. Check all WGSL shader files across crates (excluding intentional negative conformance fixtures).
    for f in sorted((root / "crates").rglob("*.wgsl")):
        rel = f.relative_to(root).as_posix()
        if rel.startswith(EXCLUDED_FIXTURE_PREFIXES):
            continue
        for line_num, line in enumerate(f.read_text(encoding="utf-8").splitlines(), start=1):
            if comment_re.match(line):
                continue
            m = wg_re.search(line)
            if not m:
                continue
            checked += 1
            inner = re.sub(r"\s+", "", m.group(1))
            dims = inner.split(",")
            if all(d.isdigit() for d in dims):
                prod = 1
                for d in dims:
                    prod *= int(d)
                if prod > MAX_ALLOWED:
                    print(
                        f"ERROR: {rel}:{line_num} declares @workgroup_size({inner}) = {prod} invocations (maximum allowed is {MAX_ALLOWED})"
                    )
                    failed = True

    # 2. Check every host-side `*WORKGROUP_SIZE: u32 = N` constant. These are the values
    #    bound into the generated `shader::<stem>::Params::workgroup_size` fields, so a
    #    constant over the limit would otherwise only fail at pipeline creation on a GPU.
    const_re = re.compile(r"\b([A-Z][A-Z0-9_]*WORKGROUP_SIZE)\s*:\s*u32\s*=\s*([0-9]+)")
    for f in sorted((root / "crates").rglob("*.rs")):
        rel = f.relative_to(root).as_posix()
        for line_num, line in enumerate(f.read_text(encoding="utf-8").splitlines(), start=1):
            if comment_re.match(line):
                continue
            m = const_re.search(line)
            if not m:
                continue
            checked += 1
            name, val = m.group(1), int(m.group(2))
            if val > MAX_ALLOWED:
                print(f"ERROR: {rel}:{line_num} defines {name} = {val} > {MAX_ALLOWED}")
                failed = True

    if failed:
        print("=== Workgroup size check FAILED ===")
        return 1

    print(
        f"=== Workgroup size check PASSED ({checked} declarations verified <= {MAX_ALLOWED} invocations) ==="
    )
    return 0


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    return check_workgroup_size(root)


if __name__ == "__main__":
    sys.exit(main())
