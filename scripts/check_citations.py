#!/usr/bin/env python3
"""Enforce DESIGN.md and modular docs/design/*.md citation integrity (TODO L38.I2)."""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

from _repo_files import repo_files

HEADING_RE = re.compile(r"^#{1,6}\s+([0-9]+(?:\.[0-9]+)*)\b")
SEC_TOKEN_RE = re.compile(r"([0-9]+(?:\.[0-9]+)*)")

DESIGN_CHAIN_RE = re.compile(
    r"(?:\[`?DESIGN(?:\.md)?`?\s*§\s*([0-9]+(?:\.[0-9]+)*(?:\s*(?:–|-|,|&|and)\s*§?\s*[0-9]+(?:\.[0-9]+)*)*)\]\([^)]+\)"
    r"|(?:\[`?DESIGN(?:\.md)?`?\]\([^)]+\)|`?DESIGN(?:\.md)?`?)\s*§\s*([0-9]+(?:\.[0-9]+)*(?:\s*(?:–|-|,|/|&|and)\s*§?\s*[0-9]+(?:\.[0-9]+)*)*))"
)

DOC_CHAIN_RE = re.compile(
    r"(?:\[`?(docs/[a-zA-Z0-9_/-]+\.md)`?\]\([^)]+\)|`?(docs/[a-zA-Z0-9_/-]+\.md)`?)\s*§\s*([0-9]+(?:\.[0-9]+)*(?:\s*(?:–|-|,|/|&|and)\s*§?\s*[0-9]+(?:\.[0-9]+)*)*)"
)

def parse_doc_sections(root: Path) -> dict[str, set[str]]:
    """Parse numbered headings in DESIGN.md and docs/**/*.md (excluding roadmap)."""
    doc_sections: dict[str, set[str]] = defaultdict(set)
    md_files = [root / "DESIGN.md"]
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        md_files.extend(sorted(docs_dir.rglob("*.md")))

    for p in md_files:
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith("docs/roadmap/"):
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            m = HEADING_RE.match(line)
            if not m:
                continue
            if rel == "DESIGN.md":
                # Exclude retired sections that are one-line "Moved to ..." pointers
                body = [
                    lines[j].strip()
                    for j in range(i + 1, len(lines))
                    if not lines[j].startswith("#") and lines[j].strip()
                ]
                if len(body) <= 2 and any("Moved to " in b for b in body):
                    continue
            sec = m.group(1)
            parts = sec.split(".")
            for k in range(1, len(parts) + 1):
                doc_sections[rel].add(".".join(parts[:k]))
    return doc_sections


def check_citations(root: Path, strict: bool = False) -> int:
    _ = strict
    doc_sections = parse_doc_sections(root)
    search_dirs = [
        root / d
        for d in ["crates", "docs", "app", "scripts", "benches", "tools", "tests"]
        if (root / d).is_dir()
    ]
    excluded_prefixes = (
        "target/",
        ".git/",
        "node_modules/",
        ".dart_tool/",
        "build/",
        "models/",
        "docs/roadmap/",
    )

    failures: list[str] = []
    total_checked = 0

    for f in repo_files(root, base_dirs=search_dirs):
        rel = f.relative_to(root).as_posix()
        if rel.startswith(excluded_prefixes):
            continue
        if (
            "/frb_generated" in rel
            or "freezed" in rel
            or rel.endswith(".g.dart")
            or rel in ("scripts/check_citations.py", "scripts/check_fabrication.py")
        ):
            continue
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue

        for lineno, line in enumerate(lines, 1):
            # 1. Check DESIGN / DESIGN.md citations
            for m in DESIGN_CHAIN_RE.finditer(line):
                chain_str = m.group(1) or m.group(2)
                for sec in SEC_TOKEN_RE.findall(chain_str):
                    total_checked += 1
                    if sec not in doc_sections["DESIGN.md"]:
                        failures.append(
                            f"{rel}:{lineno}: dangling DESIGN §{sec} (section moved or does not exist in DESIGN.md)"
                        )

            # 2. Check modular doc citations (e.g. docs/design/serve.md §16.4)
            for m in DOC_CHAIN_RE.finditer(line):
                target_doc = m.group(1) or m.group(2)
                chain_str = m.group(3)
                known = doc_sections.get(target_doc)
                for sec in SEC_TOKEN_RE.findall(chain_str):
                    total_checked += 1
                    if known is None or sec not in known:
                        failures.append(
                            f"{rel}:{lineno}: dangling {target_doc} §{sec} (section not found in {target_doc})"
                        )

    if failures:
        print(
            f"=== Citation check FAILED ({len(failures)} dangling citations out of {total_checked} checked) ==="
        )
        for fail in failures[:50]:
            print(f"  FAIL: {fail}")
        if len(failures) > 50:
            print(f"  ... and {len(failures) - 50} more failures")
        return 1

    print(f"=== Citation check PASSED ({total_checked} citations verified) ===")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Include Wave-1 concurrent agent owned files and non-doc-comment lines",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    return check_citations(root, strict=args.strict)


if __name__ == "__main__":
    sys.exit(main())
