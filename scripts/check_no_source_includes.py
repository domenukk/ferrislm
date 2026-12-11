#!/usr/bin/env python3
"""Enforce AGENTS.md §4 / §13: ban `include!(...)` of hand-written source files.

Only build-script outputs loaded via `OUT_DIR` are permitted. Rust comments and
string literals (e.g., codegen templates and probe crates in `wgsl-tmpl`) are
skipped so only real Rust `include!(...)` macro invocations are audited.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _skip_rust_string(src: str, pos: int) -> int:
    """Advance past a Rust normal/byte/C/raw string literal starting at `pos`."""
    n = len(src)
    i = pos
    if src.startswith("br", i) or src.startswith("cr", i):
        i += 2
        is_raw = True
    elif src[i] == "r" and i + 1 < n and src[i + 1] in ("#", '"'):
        i += 1
        is_raw = True
    elif src[i] in ("b", "c") and i + 1 < n and src[i + 1] == '"':
        i += 1
        is_raw = False
    elif src[i] == '"':
        is_raw = False
    else:
        return pos

    if is_raw:
        hashes = 0
        while i < n and src[i] == "#":
            hashes += 1
            i += 1
        if i >= n or src[i] != '"':
            return pos
        i += 1
        closing = '"' + ("#" * hashes)
        end = src.find(closing, i)
        return n if end == -1 else end + len(closing)

    # Normal / byte / C string literal starting at `"`
    i += 1
    while i < n:
        ch = src[i]
        if ch == "\\":
            i += 2
            continue
        if ch == '"':
            return i + 1
        i += 1
    return n


def _skip_comment(src: str, pos: int) -> int:
    """Advance past a Rust `//` or nested `/* ... */` comment starting at `pos`."""
    n = len(src)
    if src.startswith("//", pos):
        nl = src.find("\n", pos + 2)
        return n if nl == -1 else nl + 1
    if src.startswith("/*", pos):
        depth = 1
        i = pos + 2
        while i < n and depth > 0:
            if src.startswith("/*", i):
                depth += 1
                i += 2
            elif src.startswith("*/", i):
                depth -= 1
                i += 2
            else:
                i += 1
        return i
    return pos


def find_banned_includes(content: str) -> list[str]:
    """Return argument spans of real Rust `include!(...)` calls lacking `OUT_DIR`."""
    n = len(content)
    i = 0
    banned: list[str] = []

    while i < n:
        ch = content[i]
        if ch == "/" and i + 1 < n and content[i + 1] in ("/", "*"):
            i = _skip_comment(content, i)
            continue
        if ch == '"' or (
            ch in ("r", "b", "c")
            and (i == 0 or not _is_ident_char(content[i - 1]))
        ):
            nxt = _skip_rust_string(content, i)
            if nxt != i:
                i = nxt
                continue
        if ch == "'" and i + 1 < n:
            # Skip char literal (`'a'`, `'\''`, `'\u{...}'`), not lifetimes (`'a`).
            j = i + 1
            if content[j] == "\\":
                j += 2
                while j < n and content[j] not in ("'", "\n"):
                    j += 1
                if j < n and content[j] == "'":
                    i = j + 1
                    continue
            elif j + 1 < n and content[j + 1] == "'":
                i = j + 2
                continue

        if (
            content.startswith("include", i)
            and (i == 0 or not _is_ident_char(content[i - 1]))
            and (i + 7 >= n or not _is_ident_char(content[i + 7]))
        ):
            j = i + 7
            while j < n and content[j].isspace():
                j += 1
            if j < n and content[j] == "!":
                j += 1
                while j < n and content[j].isspace():
                    j += 1
                if j < n and content[j] in ("(", "[", "{"):
                    open_ch = content[j]
                    close_ch = { "(": ")", "[": "]", "{": "}" }[open_ch]
                    arg_start = j + 1
                    depth = 1
                    k = arg_start
                    while k < n and depth > 0:
                        if content[k] == "/" and k + 1 < n and content[k + 1] in ("/", "*"):
                            k = _skip_comment(content, k)
                            continue
                        if content[k] == '"' or (
                            content[k] in ("r", "b", "c")
                            and (k == 0 or not _is_ident_char(content[k - 1]))
                        ):
                            nxt = _skip_rust_string(content, k)
                            if nxt != k:
                                k = nxt
                                continue
                        if content[k] == open_ch:
                            depth += 1
                        elif content[k] == close_ch:
                            depth -= 1
                        k += 1
                    args = content[arg_start : k - 1].strip()
                    if "OUT_DIR" not in args:
                        banned.append(args)
                    i = k
                    continue

        i += 1

    return banned


def main() -> None:
    workspace_root = Path(__file__).resolve().parent.parent
    crates_dir = workspace_root / "crates"

    if not crates_dir.exists():
        print(f"Error: {crates_dir} not found.")
        sys.exit(1)

    # Skip the WGSL template/codegen engine crate (emits OUT_DIR-style include! strings).
    template_engine_prefix = "crates/wgsl-tmpl/"
    bad_files: list[tuple[Path, str]] = []
    for path in sorted(crates_dir.rglob("*.rs")):
        rel = path.relative_to(workspace_root).as_posix()
        if rel.startswith(template_engine_prefix):
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for args in find_banned_includes(content):
            bad_files.append((path, args))

    if bad_files:
        print("ERROR: Found banned `include!(...)` of source files:")
        for path, args in bad_files:
            rel_path = path.relative_to(workspace_root)
            print(f"  {rel_path}: include!({args})")
        print("Use OUT_DIR for generated code, or #[path = ...] mod for hand-written source.")
        sys.exit(1)

    print("No banned `include!` usages found.")


if __name__ == "__main__":
    main()
