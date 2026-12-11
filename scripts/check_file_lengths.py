#!/usr/bin/env python3
"""Enforce AGENTS.md §0 Rule 14: no source file exceeds 1200 lines."""

from __future__ import annotations

import sys
from pathlib import Path

from _repo_files import repo_files

MAX_ALLOWED = 1200


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    print(f"=== Checking repo source and doc file lengths (<= {MAX_ALLOWED} lines) ===")

    candidate_dirs = [
        root / "crates",
        root / "tests",
        root / "app",
        root / "docs",
        root / "scripts",
        root / "benches",
        root / "tools",
        root / "landing",
        root / "examples",
    ]
    search_dirs = [d for d in candidate_dirs if d.is_dir()]
    suffixes = {".rs", ".dart", ".md", ".py", ".wgsl", ".ts", ".js", ".kt", ".swift"}

    excluded_prefixes = (
        "target/",
        ".git/",
        "node_modules/",
        ".dart_tool/",
        "build/",
        "models/",
        "docs/roadmap/",
    )

    seen: set[Path] = set()
    files: list[Path] = []
    for full_path in repo_files(root, suffixes=suffixes, base_dirs=search_dirs):
        rel = full_path.relative_to(root).as_posix()
        if rel.startswith(excluded_prefixes):
            continue
        if (
            "frb_generated" in rel
            or "freezed" in rel
            or rel.endswith(".g.dart")
            or "app/lib/src/rust/" in rel
        ):
            continue
        if full_path not in seen:
            seen.add(full_path)
            files.append(full_path)

    root_docs = [
        "DESIGN.md",
        "TODO.md",
        "AGENTS.md",
        "LOOP.md",
        "README.md",
        "README_zh.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "deps.md",
    ]
    for doc_name in root_docs:
        doc_path = root / doc_name
        if doc_path.is_file() and doc_path not in seen:
            seen.add(doc_path)
            files.append(doc_path)

    files.sort()
    failed = False
    checked = 0

    for f in files:
        rel = f.relative_to(root).as_posix()
        lines = f.read_bytes().count(b"\n")
        checked += 1
        if lines >= MAX_ALLOWED:
            print(
                f"ERROR: {rel} is {lines} lines long (maximum allowed is strictly below {MAX_ALLOWED})"
            )
            failed = True

    if failed:
        print(
            "=== File length check FAILED: Split files into smaller, modular files ==="
        )
        return 1

    print(
        f"=== File length check PASSED ({checked} files verified < {MAX_ALLOWED} lines) ==="
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
