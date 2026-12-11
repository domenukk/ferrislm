#!/usr/bin/env python3
"""Enforce AGENTS.md §5: no `allow` at any scope; `#[expect]` must be item-scoped and carry a reason."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def collect_rs_files(root: Path, include_tests: bool = True) -> list[Path]:
    """Return sorted list of .rs files in crates/ (and optionally tests/), excluding frb_generated."""
    files: list[Path] = []
    search_dirs = [root / "crates"]
    if include_tests and (root / "tests").is_dir():
        search_dirs.append(root / "tests")

    for d in search_dirs:
        if d.is_dir():
            for p in d.rglob("*.rs"):
                if "frb_generated" not in p.name:
                    files.append(p)
    return sorted(files)


def collect_multiline_attrs(file_path: Path, root: Path, starter_re: re.Pattern[str]) -> list[tuple[str, int, str]]:
    """Collect single or multi-line attribute blocks starting with starter_re."""
    rel = file_path.relative_to(root).as_posix()
    lines = file_path.read_text(encoding="utf-8").splitlines()
    results: list[tuple[str, int, str]] = []
    collecting = False
    buffer = ""
    start_line = 0

    for idx, line in enumerate(lines, start=1):
        if not collecting and starter_re.search(line):
            collecting = True
            buffer = ""
            start_line = idx
        if collecting:
            buffer += line
            if "]" in buffer or ")" in buffer:
                results.append((rel, start_line, buffer))
                collecting = False
    return results


def collect_expect_blocks(file_path: Path, root: Path) -> list[tuple[str, int, str]]:
    """Collect multi-line #[expect(...)] or #[cfg_attr(..., expect(...))] blocks with balanced brackets."""
    rel = file_path.relative_to(root).as_posix()
    lines = file_path.read_text(encoding="utf-8").splitlines()
    results: list[tuple[str, int, str]] = []
    collecting = False
    buffer = ""
    start_line = 0
    bracket_depth = 0

    for idx, line in enumerate(lines, start=1):
        if not collecting and ("#[expect(" in line or "#[cfg_attr(" in line):
            collecting = True
            buffer = ""
            start_line = idx
            bracket_depth = 0
        if collecting:
            buffer += line
            in_str = False
            escape = False
            bracket_depth = 0
            for ch in buffer:
                if escape:
                    escape = False
                    continue
                if ch == "\\" and in_str:
                    escape = True
                    continue
                if ch == '"':
                    in_str = not in_str
                elif not in_str:
                    if ch == "[":
                        bracket_depth += 1
                    elif ch == "]":
                        bracket_depth -= 1
            if bracket_depth <= 0 and "]" in buffer:
                if re.search(r"\bexpect\s*\(", buffer):
                    results.append((rel, start_line, buffer))
                collecting = False
    return results


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    print("=== Checking for lint suppressions (no allows, at any scope) ===")

    failed = False
    all_files = collect_rs_files(root, include_tests=True)
    crates_files = collect_rs_files(root, include_tests=False)

    # 1. #[allow(...)] and #![allow(...)] and cfg_attr(..., allow(...))
    allow_starter = re.compile(r"#!?\[|cfg_attr\(")
    allow_match = re.compile(r"#!?\[.*allow\(|cfg_attr\(.*allow\(")
    multiline_allows: list[str] = []
    for f in all_files:
        text = f.read_text(encoding="utf-8")
        if "allow(" not in text:
            continue
        for rel, start, buf in collect_multiline_attrs(f, root, allow_starter):
            if allow_match.search(buf):
                multiline_allows.append(f"{rel}:{start}: {buf}")

    if multiline_allows:
        print(
            'FAILED: `allow` attribute or `cfg_attr(..., allow(...))` (banned at every scope — configure in clippy.toml or use #[expect(..., reason = "...")])'
        )
        for hit in multiline_allows:
            print(f"    {hit}")
        failed = True

    # 2. #![expect(...)] at crate/module scope
    crate_expect_re = re.compile(r"^\s*#!\[\s*expect\(")
    crate_expect_hits: list[str] = []
    for f in all_files:
        rel = f.relative_to(root).as_posix()
        for idx, line in enumerate(f.read_text(encoding="utf-8").splitlines(), start=1):
            if crate_expect_re.search(line):
                crate_expect_hits.append(f"{rel}:{idx}:{line}")

    if crate_expect_hits:
        print("FAILED: crate/module-scope `#![expect(...)]` (only item-scope #[expect] is permitted)")
        for hit in crate_expect_hits:
            print(f"    {hit}")
        failed = True

    # 3 & 4. Forbidden #[expect(...)] lints & missing reason
    tml_hits: list[str] = []
    tma_hits: list[str] = []
    md_hits: list[str] = []
    unsafe_hits: list[str] = []
    missing_reason_hits: list[str] = []

    for f in all_files:
        text = f.read_text(encoding="utf-8")
        if "#[expect(" not in text and "cfg_attr(" not in text:
            continue
        for rel, start, buf in collect_expect_blocks(f, root):
            lint_part = re.sub(r"reason\s*=.*", "", buf)
            if re.search(r"(clippy::)?too_many_lines", lint_part):
                tml_hits.append(f"{rel}:{start}: {buf}")
            if re.search(r"(clippy::)?too_many_arguments", lint_part):
                tma_hits.append(f"{rel}:{start}: {buf}")
            if re.search(r"(clippy::|rustdoc::)?missing_docs", lint_part):
                md_hits.append(f"{rel}:{start}: {buf}")
            if re.search(r"(clippy::)?unsafe_code", lint_part):
                if not rel.startswith(("crates/flm-safetensors/", "crates/flm-cli/", "crates/flm-stream/")):
                    unsafe_hits.append(f"{rel}:{start}: {buf}")
            if "reason" not in buf:
                missing_reason_hits.append(f"{rel}:{start}: {buf}")

    if tml_hits:
        print(
            "FAILED: #[expect(too_many_lines)] or #[expect(clippy::too_many_lines)] (banned with zero exceptions per AGENTS.md §0 rule 12 and §5; split into small, cohesive helpers)"
        )
        for hit in tml_hits:
            print(f"    {hit}")
        failed = True

    if tma_hits:
        print(
            "FAILED: #[expect(too_many_arguments)] or #[expect(clippy::too_many_arguments)] (banned with zero exceptions per AGENTS.md §0 rule 12 and §5; introduce domain types, newtypes, or parameter structs)"
        )
        for hit in tma_hits:
            print(f"    {hit}")
        failed = True

    if md_hits:
        print(
            "FAILED: #[expect(missing_docs)] (banned with zero exceptions per AGENTS.md §0 and §5; write the doc comments)"
        )
        for hit in md_hits:
            print(f"    {hit}")
        failed = True

    if unsafe_hits:
        print(
            "FAILED: #[expect(unsafe_code)] outside permitted crates (banned per AGENTS.md §0 and §5; only flm-safetensors and flm-cli may use #[expect(unsafe_code)])"
        )
        for hit in unsafe_hits:
            print(f"    {hit}")
        failed = True

    if missing_reason_hits:
        print('FAILED: #[expect(...)] without a `reason = "..."`')
        for hit in missing_reason_hits:
            print(f"    {hit}")
        failed = True

    if failed:
        print("=== Lint-suppression check FAILED ===")
        return 1

    expect_count = 0
    for f in all_files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if "#[expect(" in line:
                expect_count += 1

    print(
        f"=== Lint-suppression check PASSED: 0 allows, {expect_count} justified #[expect] (target: 0) ==="
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
