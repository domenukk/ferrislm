#!/usr/bin/env python3
"""Enforce AGENTS.md §9 and engineering_standards.md §13.11: every shader is a file under an
allowed shaders/ root, no WGSL lives inside .rs files, and no crate include_str!s a .wgsl that
resolves outside its own directory (the single source of truth is crates/flm-ops/shaders/)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

# Directory prefixes (repo-relative, POSIX) that may contain `.wgsl` files.
ALLOWED_SHADER_ROOTS = (
    "crates/flm-ops/shaders/",  # production kernels — the single source of truth
    "crates/flm-audio/shaders/",  # opt-in SEANet & RVQ audio decode kernels
    "crates/gpu-compute/shaders/",  # backend example shaders
    "crates/gpu-compute/tests/shaders/",  # backend test shaders
    "crates/gpu-compute/tests/conformance_fixtures/",  # L188.L WGSL conformance test fixtures
    "crates/flm-markdown/shaders/",  # syntax-highlighter fixtures
    "crates/wgsl-tmpl/tests/",  # template-engine UI tests
)
CRATES_DIR_NAME = "crates"
WGSL_SUFFIX = ".wgsl"
RUST_SUFFIX = ".rs"
TEMPLATE_ENGINE_CRATE = "crates/wgsl-tmpl/"

INLINE_WGSL_MARKERS_RE = re.compile(
    r"@group\(|@binding\(|@compute|@workgroup_size|var<storage|var<uniform|var<workgroup"
)
DOC_FENCE_RE = re.compile(r"^\s*(///|//!)\s*```")
COMMENT_RE = re.compile(r"^\s*(//|/\*|\*)")
ERROR_ATTR_RE = re.compile(r"#\[error\(")
WGSL_INCLUDE_RE = re.compile(r'include_str!\(\s*"([^"]+\.wgsl)"\s*\)')


def crate_dir_of(rel_path: str) -> str:
    """`crates/<name>/...` -> `crates/<name>/`."""
    parts = rel_path.split("/")
    return "/".join(parts[:2]) + "/"


def find_inline_wgsl(root: Path, rs_files: list[Path]) -> list[str]:
    hits: list[str] = []
    for f in rs_files:
        rel = f.relative_to(root).as_posix()
        if rel.startswith(TEMPLATE_ENGINE_CRATE):
            continue
        in_fence = False
        for line_num, line in enumerate(f.read_text(encoding="utf-8").splitlines(), start=1):
            if DOC_FENCE_RE.match(line):
                in_fence = not in_fence
                continue
            is_comment = bool(COMMENT_RE.match(line))
            is_error_attr = bool(ERROR_ATTR_RE.search(line))
            if INLINE_WGSL_MARKERS_RE.search(line) and not is_error_attr and (not is_comment or in_fence):
                hits.append(f"{rel}:{line_num}:{line}")
    return hits


def find_misplaced_shaders(root: Path, wgsl_files: list[Path]) -> list[str]:
    misplaced: list[str] = []
    for f in wgsl_files:
        rel = f.relative_to(root).as_posix()
        if not rel.startswith(ALLOWED_SHADER_ROOTS):
            misplaced.append(rel)
    return misplaced


def find_cross_crate_includes(root: Path, rs_files: list[Path]) -> list[str]:
    """`include_str!` of a `.wgsl` must resolve inside the including crate's directory."""
    hits: list[str] = []
    for f in rs_files:
        rel = f.relative_to(root).as_posix()
        crate_dir = crate_dir_of(rel)
        for line_num, line in enumerate(f.read_text(encoding="utf-8").splitlines(), start=1):
            for match in WGSL_INCLUDE_RE.finditer(line):
                target = (f.parent / match.group(1)).resolve()
                try:
                    target_rel = target.relative_to(root).as_posix()
                except ValueError:
                    target_rel = target.as_posix()
                if not target_rel.startswith(crate_dir):
                    hits.append(f"{rel}:{line_num}: include_str!({match.group(1)!r}) -> {target_rel}")
    return hits


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    crates = root / CRATES_DIR_NAME
    print("=== Checking WGSL placement, inline WGSL, and cross-crate shader includes ===")

    rs_files = sorted(crates.rglob(f"*{RUST_SUFFIX}"))
    wgsl_files = sorted(crates.rglob(f"*{WGSL_SUFFIX}"))
    failed = False

    inline_hits = find_inline_wgsl(root, rs_files)
    if inline_hits:
        failed = True
        print("FAILED: WGSL found inside .rs files.")
        print("Move each shader to an allowed shaders/ directory and load it with include_str!:")
        for allowed_root in ALLOWED_SHADER_ROOTS:
            print(f"    {allowed_root}")
        for hit in inline_hits:
            print(f"    {hit}")

    misplaced = find_misplaced_shaders(root, wgsl_files)
    if misplaced:
        failed = True
        print("FAILED: .wgsl files outside the allowed shader roots (engineering_standards.md §13.11).")
        print("Production shaders live once, in crates/flm-ops/shaders/; delete the copy and use")
        print("flm_ops::kernels::<domain>::compile_<name>_kernel or flm_ops::shader::<name>::SOURCE.")
        for rel in misplaced:
            print(f"    {rel}")

    cross_crate = find_cross_crate_includes(root, rs_files)
    if cross_crate:
        failed = True
        print("FAILED: include_str! of a .wgsl that resolves outside the including crate.")
        print("Use flm_ops::shader::<name>::SOURCE (or the compile_* function) instead of a path.")
        for hit in cross_crate:
            print(f"    {hit}")

    if failed:
        print("=== WGSL placement check FAILED ===")
        return 1

    print(
        f"=== WGSL placement check PASSED: {len(wgsl_files)} shaders under allowed roots, "
        "no inline WGSL, no cross-crate shader includes ==="
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
