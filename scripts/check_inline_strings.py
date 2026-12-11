#!/usr/bin/env python3
"""Zero-allowlist auditor and scoped gate for inline stringly-typed literals.

Scans production Rust, Dart, Kotlin, Swift, and TypeScript sources for inline
string literals used in comparisons, switch/match arms, prefix/suffix/contains
checks, and map-key lookups outside constant/enum declarations and comments.

Usage:
  python3 scripts/check_inline_strings.py --summary
  python3 scripts/check_inline_strings.py --check <path> [<path> ...]
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
TOP_FILES_LIMIT = 20
TOP_CRATES_LIMIT = 25
MAX_SNIPPET_CHARS = 120
EXIT_OK = 0
EXIT_VIOLATIONS = 1

GENERATED_SUFFIXES: tuple[str, ...] = (
    "frb_generated.dart",
    ".g.dart",
    ".freezed.dart",
    ".d.ts",
)

RUST_SKIP_PREFIXES: tuple[str, ...] = (
    "//",
    "const ",
    "pub const ",
    "pub(crate) const ",
    "pub(super) const ",
    "static ",
    "pub static ",
    "pub(crate) static ",
    "#[",
)

DART_SKIP_PREFIXES: tuple[str, ...] = (
    "//",
    "static const ",
    "const ",
    "import ",
    "export ",
    "part ",
)

KOTLIN_SKIP_PREFIXES: tuple[str, ...] = (
    "//",
    "const val ",
    "private const val ",
    "internal const val ",
    "protected const val ",
    "import ",
    "package ",
)

SWIFT_SKIP_PREFIXES: tuple[str, ...] = (
    "//",
    "static let ",
    "private static let ",
    "internal static let ",
    "fileprivate static let ",
    "import ",
)

TS_SKIP_PREFIXES: tuple[str, ...] = (
    "//",
    "const ",
    "export const ",
    "readonly ",
    "static readonly ",
    "import ",
    "export type ",
    "type ",
)

RUST_CFG_TEST_LINE = "#[cfg(test)]"
RUST_SRC_SEGMENT = "/src/"
RUST_PREFIX = "crates/"
DART_PREFIX = "app/lib/"
DART_CONSTANTS_SEGMENT = "/constants/"
KOTLIN_PREFIX = "app/android/app/src/main/kotlin/"
SWIFT_PREFIX = "app/ios/Runner/"
TS_PREFIX = "app/web/"
ARG_SUMMARY = "--summary"
ARG_CHECK = "--check"
ARG_VERBOSE = "--verbose"
EXT_RS = ".rs"
EXT_DART = ".dart"
EXT_KT = ".kt"
EXT_SWIFT = ".swift"
EXT_TS = ".ts"

PATTERN_RUST = re.compile(
    r'(?:==|!=)\s*"[^"\n]{1,60}"'
    r'|\.(?:eq_ignore_ascii_case|starts_with|ends_with|contains|strip_prefix|strip_suffix|get)\(\s*"[^"\n]{1,60}"\s*\)'
    r'|^\s*"[a-zA-Z0-9_.:/-]{1,50}"\s*(?:\|\s*"[a-zA-Z0-9_.:/-]{1,50}"\s*)*=>'
)
PATTERN_DART = re.compile(
    r"(?:==|!=)\s*'[^'\n]{1,60}'"
    r"|\bcase\s+'[^'\n]{1,60}'"
    r"|\.(?:startsWith|endsWith|contains)\(\s*'[^'\n]{1,60}'\s*\)"
    r"|\['[a-zA-Z0-9_.:/-]{1,50}'\]"
)
PATTERN_KOTLIN = re.compile(
    r'(?:==|!=)\s*"[^"\n]{1,60}"'
    r'|^\s*"[a-zA-Z0-9_.:/-]{1,50}"\s*(?:,\s*"[^"\n]+")*\s*->'
    r'|\.(?:equals|startsWith|endsWith|contains|optString|getString|put)\(\s*"[^"\n]{1,60}"'
)
PATTERN_SWIFT = re.compile(
    r'(?:==|!=)\s*"[^"\n]{1,60}"'
    r'|\bcase\s+"[^"\n]{1,60}"'
    r'|\["[a-zA-Z0-9_.:/-]{1,50}"\]'
)
PATTERN_TS = re.compile(
    r"(?:===?|!==?)\s*['\"][^'\"\n]{1,60}['\"]"
    r"|\bcase\s+['\"][^'\"\n]{1,60}['\"]"
    r"|\.(?:startsWith|endsWith)\(\s*['\"][^'\"\n]{1,60}['\"]\s*\)"
)


class SourceLanguage(Enum):
    """Supported production source languages for inline-string auditing."""

    RUST = ("Rust", EXT_RS, PATTERN_RUST, RUST_SKIP_PREFIXES)
    DART = ("Dart", EXT_DART, PATTERN_DART, DART_SKIP_PREFIXES)
    KOTLIN = ("Kotlin", EXT_KT, PATTERN_KOTLIN, KOTLIN_SKIP_PREFIXES)
    SWIFT = ("Swift", EXT_SWIFT, PATTERN_SWIFT, SWIFT_SKIP_PREFIXES)
    TYPESCRIPT = ("TypeScript", EXT_TS, PATTERN_TS, TS_SKIP_PREFIXES)

    def __init__(
        self,
        label: str,
        extension: str,
        pattern: re.Pattern[str],
        skip_prefixes: tuple[str, ...],
    ) -> None:
        self.label = label
        self.extension = extension
        self.pattern = pattern
        self.skip_prefixes = skip_prefixes

    @classmethod
    def classify(cls, rel_posix: str) -> SourceLanguage | None:
        """Classifies a repository-relative POSIX path, skipping non-production/generated files."""
        if rel_posix.endswith(GENERATED_SUFFIXES):
            return None
        if rel_posix.startswith(RUST_PREFIX) and RUST_SRC_SEGMENT in rel_posix and rel_posix.endswith(EXT_RS):
            return cls.RUST
        if rel_posix.startswith(DART_PREFIX) and DART_CONSTANTS_SEGMENT not in rel_posix and rel_posix.endswith(EXT_DART):
            return cls.DART
        if rel_posix.startswith(KOTLIN_PREFIX) and rel_posix.endswith(EXT_KT):
            return cls.KOTLIN
        if rel_posix.startswith(SWIFT_PREFIX) and rel_posix.endswith(EXT_SWIFT):
            return cls.SWIFT
        if rel_posix.startswith(TS_PREFIX) and rel_posix.endswith(EXT_TS):
            return cls.TYPESCRIPT
        return None


@dataclass(frozen=True)
class InlineStringHit:
    """Single detected inline stringly-typed control-flow or key-lookup line."""

    path: str
    line_number: int
    language: SourceLanguage
    snippet: str


def scan_file(rel_posix: str, abs_path: Path, lang: SourceLanguage) -> list[InlineStringHit]:
    """Scans one source file for inline stringly-typed control-flow patterns."""
    text = abs_path.read_text(encoding="utf-8", errors="replace")
    hits: list[InlineStringHit] = []
    in_block_comment = False
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
            continue
        if stripped.startswith("/*"):
            if "*/" not in stripped[2:]:
                in_block_comment = True
            continue
        if lang is SourceLanguage.RUST and stripped == RUST_CFG_TEST_LINE:
            break
        if not stripped or stripped.startswith(lang.skip_prefixes):
            continue
        if lang.pattern.search(raw_line):
            hits.append(
                InlineStringHit(
                    path=rel_posix,
                    line_number=line_no,
                    language=lang,
                    snippet=stripped[:MAX_SNIPPET_CHARS],
                )
            )
    return hits


def list_repo_files() -> list[str]:
    """Returns tracked and non-ignored untracked repository-relative POSIX paths."""
    proc = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.splitlines()


def resolve_target_files(targets: list[str]) -> list[tuple[str, Path, SourceLanguage]]:
    """Resolves explicit CLI files/directories into classified production files."""
    resolved: list[tuple[str, Path, SourceLanguage]] = []
    seen: set[str] = set()
    repo_files = list_repo_files()
    norm_targets = [Path(t).as_posix().rstrip("/") for t in targets]
    for rel in repo_files:
        if any(rel == tgt or rel.startswith(f"{tgt}/") for tgt in norm_targets):
            lang = SourceLanguage.classify(rel)
            if lang is not None and rel not in seen:
                seen.add(rel)
                resolved.append((rel, REPO_ROOT / rel, lang))
    return resolved


def run_summary(verbose: bool) -> int:
    """Prints full-repository inline-string breakdown by language, crate, and hotspot file."""
    lang_hits: Counter[SourceLanguage] = Counter()
    lang_files: Counter[SourceLanguage] = Counter()
    lang_totals: Counter[SourceLanguage] = Counter()
    rust_crates: Counter[str] = Counter()
    per_file: list[tuple[int, str]] = []
    all_hits: list[InlineStringHit] = []

    for rel in list_repo_files():
        lang = SourceLanguage.classify(rel)
        if lang is None:
            continue
        abs_path = REPO_ROOT / rel
        if not abs_path.is_file():
            continue
        lang_totals[lang] += 1
        hits = scan_file(rel, abs_path, lang)
        if hits:
            lang_hits[lang] += len(hits)
            lang_files[lang] += 1
            per_file.append((len(hits), rel))
            if lang is SourceLanguage.RUST:
                parts = rel.split("/")
                if len(parts) > 1:
                    rust_crates[parts[1]] += len(hits)
            if verbose:
                all_hits.extend(hits)

    total_hits = sum(lang_hits.values())
    total_hit_files = sum(lang_files.values())
    total_files = sum(lang_totals.values())
    print(f"Total inline stringly-typed hits: {total_hits} across {total_hit_files}/{total_files} production files")
    for lang in SourceLanguage:
        print(f"  {lang.label:<11} {lang_hits[lang]:5d} hits in {lang_files[lang]:4d}/{lang_totals[lang]:4d} files")
    if rust_crates:
        print("Rust by crate:")
        for crate, count in rust_crates.most_common(TOP_CRATES_LIMIT):
            print(f"  {crate:<24} {count:5d}")
    print(f"Top {TOP_FILES_LIMIT} files:")
    for count, rel in sorted(per_file, reverse=True)[:TOP_FILES_LIMIT]:
        print(f"  {count:5d}  {rel}")
    if verbose:
        for hit in all_hits:
            print(f"{hit.path}:{hit.line_number}: {hit.snippet}")
    return EXIT_OK


def run_check(targets: list[str]) -> int:
    """Fails with exit code 1 if any file under `targets` contains an inline-string violation."""
    items = resolve_target_files(targets)
    if not items:
        print(f"ERROR: no classified production source files matched: {targets}", file=sys.stderr)
        return EXIT_VIOLATIONS
    violations: list[InlineStringHit] = []
    for rel, abs_path, lang in items:
        if abs_path.is_file():
            violations.extend(scan_file(rel, abs_path, lang))
    if violations:
        for hit in violations:
            print(f"{hit.path}:{hit.line_number}: [{hit.language.label}] {hit.snippet}")
        print(
            f"FAILED: {len(violations)} inline stringly-typed hit(s) across {len(items)} checked file(s).",
            file=sys.stderr,
        )
        return EXIT_VIOLATIONS
    print(f"=== Inline-string check PASSED (0 hits across {len(items)} file(s)) ===")
    return EXIT_OK


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Audit or strictly check inline stringly-typed literals.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(ARG_SUMMARY, action="store_true", help="Print full-repo summary by language and crate.")
    group.add_argument(ARG_CHECK, nargs="+", metavar="PATH", help="Require 0 violations under PATH(s).")
    parser.add_argument(ARG_VERBOSE, action="store_true", help="Print every hit line with --summary.")
    args = parser.parse_args()
    if args.summary:
        return run_summary(verbose=args.verbose)
    return run_check(args.check)


if __name__ == "__main__":
    raise SystemExit(main())
