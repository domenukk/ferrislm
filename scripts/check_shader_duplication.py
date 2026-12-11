#!/usr/bin/env python3
"""Enforce AGENTS.md §0 Rule 19: shared WGSL is a //!include fragment, not a copy-paste."""

from __future__ import annotations

from collections import defaultdict
import re
import sys
from pathlib import Path

WINDOW_LINES = 6
BASELINE_BLOCKS = 0


def normalize_shader_lines(file_path: Path) -> list[str]:
    """Strip comments, template directives, and collapse whitespace."""
    buf: list[str] = []
    text = re.sub(r"/\*.*?\*/", "", file_path.read_text(encoding="utf-8"), flags=re.DOTALL)
    for raw_line in text.splitlines():
        line = re.sub(r"//.*$", "", raw_line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line or line.startswith("//!") or line.startswith("@generic"):
            continue
        buf.append(line)
    return buf


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    print(
        f"=== Checking WGSL duplication (window: {WINDOW_LINES} lines, baseline: {BASELINE_BLOCKS}) ==="
    )

    wgsl_files = sorted((root / "crates").rglob("*.wgsl"))
    block_to_files: dict[str, set[str]] = defaultdict(set)
    shader_count = 0

    for f in wgsl_files:
        rel = f.relative_to(root).as_posix()
        if "/shaders/include/" in rel:
            continue
        shader_count += 1
        norm_lines = normalize_shader_lines(f)
        n = len(norm_lines)
        for i in range(n - WINDOW_LINES + 1):
            blk = "".join(f"{norm_lines[i + j]} ~ " for j in range(WINDOW_LINES))
            block_to_files[blk].add(rel)

    duplicated_blocks = {blk: files for blk, files in block_to_files.items() if len(files) > 1}
    dup_count = len(duplicated_blocks)

    print(
        f"Scanned {shader_count} shader files; found {dup_count} duplicated {WINDOW_LINES}-line blocks."
    )

    if dup_count > BASELINE_BLOCKS:
        print("")
        print("File pairs sharing duplicated blocks:")
        pair_counts: dict[str, int] = defaultdict(int)
        for files in duplicated_blocks.values():
            key = "," + ",".join(sorted(files))
            pair_counts[key] += 1
        for key, count in sorted(pair_counts.items(), key=lambda x: (-x[1], x[0]))[:10]:
            print(f"{count}  {key}")
        print("")
        print(f"ERROR: WGSL duplication increased ({dup_count} > baseline {BASELINE_BLOCKS}).")
        print(
            "       Extract the shared logic into crates/flm-ops/shaders/include/ and '//!include' it."
        )
        print("       See AGENTS.md Golden Rule 19 and DESIGN.md section 6.4.")
        return 1

    if dup_count < BASELINE_BLOCKS:
        print("")
        print(
            f"Duplication decreased. Lower BASELINE_BLOCKS in this script to {dup_count} to lock in the win."
        )

    print("=== WGSL duplication check PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
