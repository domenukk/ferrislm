#!/usr/bin/env python3
"""Hygiene linter — flags suppression patterns and structural issues.

Run via `just lint-hygiene` or directly: `python3 scripts/lint_hygiene.py`

Exit code 0 = clean, 1 = violations found.

Escape hatch: add `// NOLINT: <reason>` (Rust/TS) on the line ABOVE a flagged
pattern to suppress it.  The reason is mandatory.
Bare `// NOLINT` without a reason is itself flagged as a violation.
Stale NOLINTs (where the next line doesn't trigger any check) are also flagged.
"""

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.dont_write_bytecode = True

try:
    import tomllib
except ImportError:
    tomllib = None  # type: ignore[assignment]

# ── Configuration ────────────────────────────────────────────────────────────

MAX_FILE_LINES = 1200

# Editor / VCS backup artefacts. A `foo.rs.bak` next to `foo.rs` is a dead copy:
# nothing compiles or reads it, it drifts from the original, and it pollutes
# every `rg`-shaped audit. Working backups belong outside the repository.
BACKUP_ARTIFACT_SUFFIXES = (".bak", ".orig", ".rej", ".swp", ".swo", "~")
# Directory-name prefix of Cargo build output roots (`target`, `target_merge`, ...).
BUILD_OUTPUT_DIR_PREFIX = "target"

RUST_DIRS = ["crates/", "tests/"]
TS_DIRS: list[str] = ["tests/web_e2e/", "landing/", "app/web/"]
DART_DIRS = ["app/lib/", "app/test/", "app/integration_test/"]
RUST_EXTS = {".rs"}
TS_EXTS = {".ts", ".tsx", ".svelte"}
DART_EXTS = {".dart"}
ALL_DIRS = RUST_DIRS + TS_DIRS + DART_DIRS
ALL_EXTS = RUST_EXTS | TS_EXTS | DART_EXTS

# Suppression markers.
NOLINT_WITH_REASON = re.compile(r"//\s*NOLINT:\s*\S")
NOLINT_ANY = re.compile(r"//\s*NOLINT")
NOLINT_BARE = re.compile(r"//\s*NOLINT\s*$")
EMPTY_CATCH_RE = re.compile(r"\bcatch\b.*\{")
SINGLE_LINE_EMPTY_CATCH_RE = re.compile(r"\bcatch\s*\([^)]*\)\s*\{\s*\}")


# ── Check definitions ────────────────────────────────────────────────────────


@dataclass
class Check:
    """A single hygiene check definition."""

    name: str
    pattern: re.Pattern[str]
    dirs: list[str]
    exts: set[str]
    message: str
    exclude: re.Pattern[str] | None = None  # lines matching this are skipped
    exclude_path: re.Pattern[str] | None = None  # file paths matching this are skipped
    # When > 0, the `exclude` pattern is also tested against the joined text of
    # this many preceding lines plus the current line.  This handles patterns
    # that legitimately appear on a continuation line, e.g. an `is_ok()` inside
    # a multi-line `assert!(...)` that rustfmt has wrapped across lines.
    exclude_lookback: int = 0
    # When True, NOLINT comments are ignored — the check always fires.
    # Use for structural issues where suppression is never acceptable.
    no_nolint: bool = False
    # When True, lines inside `#[cfg(test)]` modules/items and `//` line comments
    # are skipped so only non-test production Rust code is checked.
    prod_rust_only: bool = False
    # Optional literal substring prefilter; when set, files containing none of
    # these substrings skip regex scanning altogether (avoids \b character-by-character scans).
    fast_substrings: tuple[str, ...] | None = None
    hits: list[str] = field(default_factory=list)
    suppressed: list[str] = field(default_factory=list)


CHECKS: list[Check] = [
    # ── Dart: error handling & web interop hygiene ────────────────────────
    Check(
        name="Dart: legacy dart:html / dart:js / dart:js_util import",
        pattern=re.compile(
            r"""(?:^\s*(?:import|export)\s+['"]dart:(?:html|js|js_util)['"]|\bif\s*\(\s*dart\.library\.html\b)"""
        ),
        dirs=DART_DIRS,
        exts=DART_EXTS,
        message=(
            "Use package:web/web.dart + dart:js_interop instead of legacy "
            "dart:html, dart:js, dart:js_util, or dart.library.html."
        ),
        no_nolint=True,
        fast_substrings=("dart:html", "dart:js", "dart.library.html"),
    ),
    Check(
        name="Dart: catch (_) wildcard",
        pattern=re.compile(r"\bcatch\s*\(\s*_\b"),
        dirs=DART_DIRS,
        exts=DART_EXTS,
        message="Never ignore errors with catch (_); bind the error and log or handle it.",
        fast_substrings=("catch",),
    ),
    Check(
        name="Dart: SynchronousFuture-unsafe .catchError(...)",
        pattern=re.compile(r"\.catchError\s*\("),
        dirs=["app/lib/"],
        exts=DART_EXTS,
        exclude=re.compile(r"^\s*//"),
        exclude_path=re.compile(r"/lib/src/rust/"),
        message=(
            "Avoid Future.catchError(...) in app/lib/ because SynchronousFuture.catchError hangs "
            "or throws in FakeAsync; use .then(..., onError: ...) or runFutureSafely instead."
        ),
        fast_substrings=(".catchError(",),
    ),
    # ── Rust: lint suppression ────────────────────────────────────────────
    Check(
        name="Rust: #[allow(...)]",
        pattern=re.compile(r"#\[allow\("),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Fix the underlying issue instead of suppressing the lint.",
        fast_substrings=("#[allow(",),
    ),
    Check(
        name="Rust: serde_json::to_value(schemars::schema_for!(...))",
        pattern=re.compile(r"serde_json::to_value\s*\(\s*schemars::schema_for!"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Use strongly-typed ToolSpec::from_schema::<T>(name, description) or llm_tool::RustTool instead of ad-hoc serde_json::to_value(schemars::schema_for!(...)) conversions.",
        no_nolint=True,
        fast_substrings=("schema_for!",),
    ),
    Check(
        name="Rust: json!() in production crate sources",
        pattern=re.compile(r"\b(?:serde_json::)?json!\s*[\(\[\{]"),
        dirs=["crates/"],
        exts=RUST_EXTS,
        exclude_path=re.compile(r"/(?:tests|benches|examples)/|(?:/|^)tests\.rs$|_tests?\.rs$"),
        message=(
            "Use strongly-typed #[derive(Serialize)] structs instead of ad-hoc "
            "serde_json::json!() / json!() in production crate sources."
        ),
        no_nolint=True,
        prod_rust_only=True,
        fast_substrings=("json!",),
    ),
    Check(
        name="Rust: .unwrap_or(Value::Null) (silent null fallback)",
        pattern=re.compile(r"\.unwrap_or\(\s*(?:serde_json::)?Value::Null\s*\)"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        exclude_path=re.compile(r"/tests?/|(?:/|^)tests\.rs$|_tests?\.rs$"),
        message=(
            "Propagate serialization errors or use strongly-typed #[derive(Serialize)] structs "
            "instead of silently swallowing Result/Option into Value::Null with .unwrap_or(Value::Null)."
        ),
        no_nolint=True,
        prod_rust_only=True,
        fast_substrings=("Value::Null",),
    ),
    # ── Rust: structural complexity (NEVER suppressible) ─────────────────
    Check(
        name="Rust: too_many_lines suppression",
        pattern=re.compile(r"\b(?:clippy::)?too_many_lines\b"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="NEVER suppress too_many_lines (not even with #[expect] or // NOLINT) — split the function into smaller helpers instead.",
        no_nolint=True,
        fast_substrings=("too_many_lines",),
    ),
    Check(
        name="Rust: too_many_arguments suppression",
        pattern=re.compile(r"\b(?:clippy::)?too_many_arguments\b"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="NEVER suppress too_many_arguments (not even with #[expect] or // NOLINT) — refactor to a parameter struct or builder instead.",
        no_nolint=True,
        fast_substrings=("too_many_arguments",),
    ),
    Check(
        name="Rust: type_complexity suppression",
        pattern=re.compile(r"\b(?:clippy::)?type_complexity\b"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="NEVER suppress type_complexity (not even with #[expect] or // NOLINT) — introduce a type alias instead.",
        no_nolint=True,
        fast_substrings=("type_complexity",),
    ),
    Check(
        name="Rust: cognitive_complexity suppression",
        pattern=re.compile(r"\b(?:clippy::)?cognitive_complexity\b"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="NEVER suppress cognitive_complexity (not even with #[expect] or // NOLINT) — extract sub-functions.",
        no_nolint=True,
        fast_substrings=("cognitive_complexity",),
    ),
    Check(
        name="Rust: #[expect(...)]",
        pattern=re.compile(r"#\[expect\("),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Fix the underlying issue instead of suppressing the lint.",
        fast_substrings=("#[expect(",),
    ),
    Check(
        name='Rust: #[path = "..."] module override',
        pattern=re.compile(r"#\s*\[\s*path\s*="),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message=(
            'Never use #[path = "..."] module overrides; use standard Rust '
            "<module>/mod.rs directory hierarchy instead."
        ),
        no_nolint=True,
        fast_substrings=("path",),
    ),
    Check(
        name="Rust: #[rustfmt::skip] (no_rustfmt_skip)",
        pattern=re.compile(r"#\s*!?\s*\[\s*rustfmt\s*::\s*skip\s*\]"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message=(
            "Never use #[rustfmt::skip]; format Rust code cleanly with cargo fmt "
            "and split long files instead of bypassing rustfmt."
        ),
        no_nolint=True,
        fast_substrings=("rustfmt",),
    ),
    # ── Rust: silently discarded values ───────────────────────────────────
    Check(
        name="Rust: let _ = (ignored Result/value)",
        pattern=re.compile(r"\blet _\s*="),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Handle the Result/value properly — don't silently discard it.",
        fast_substrings=("let _",),
    ),
    Check(
        name="Rust: if let Ok(...) (silent Err drop)",
        pattern=re.compile(r"\bif let Ok\("),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="The Err branch is silently ignored. Use match, map_err, or ? to handle errors.",
        fast_substrings=("if let Ok(",),
    ),
    Check(
        name="Rust: .unwrap_or_default() (hidden errors)",
        pattern=re.compile(r"\.unwrap_or_default\(\)"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Silently replaces errors/None with defaults. Log or propagate instead.",
        fast_substrings=(".unwrap_or_default()",),
    ),
    Check(
        name="Rust: .ok() (Result→Option, error discarded)",
        pattern=re.compile(r"\.ok\(\)"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Converts Result to Option, silently discarding the error.",
        # A custom `.ok()` accessor (e.g. `RenderReport::ok() -> bool`) used as a
        # predicate is not `Result::ok()` and discards no error. Skip
        # boolean/assertion contexts, matching the .is_ok()/.is_err() handling
        # below. Lookback covers rustfmt-wrapped `assert!(...)` where the
        # `report.ok()` call sits on a continuation line.  Note: `\|\|` is
        # deliberately NOT included — it matches Rust's empty-closure `||`
        # syntax and would wrongly exclude real `Result::ok()` discards inside
        # closures (e.g. `.or_else(|| foo().ok())`).
        exclude=re.compile(r"assert|if |&&"),
        exclude_lookback=5,
        fast_substrings=(".ok()",),
    ),
    Check(
        name="Rust: .is_ok() / .is_err() (value discarded)",
        pattern=re.compile(r"\.(is_ok|is_err)\(\)"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Checks the Result but discards the inner value. Use match or ? instead.",
        # Legitimate in assertions, conditions, and boolean expressions.
        # Lookback handles multi-line assert!(...) that rustfmt wraps.
        exclude=re.compile(r"assert|if |while |\|\||&&|return .*\.is_"),
        exclude_lookback=5,
        fast_substrings=(".is_ok()", ".is_err()"),
    ),
    Check(
        name="Rust: discarded closure arg |_|",
        pattern=re.compile(r"\|_\|"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Closure discards its argument. Name it and use it (log, propagate, etc.).",
        # Skip doc-comments and string literals that mention closures.
        exclude=re.compile(r"^\s*///|^\s*//[^/].*\|_\||" + r'".*\|_\|'),
        fast_substrings=("|_|",),
    ),
    Check(
        name="Rust: Err(_) (error value discarded in match)",
        pattern=re.compile(r"\bErr\(_\)"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Error value is discarded in pattern match. Capture and log/propagate it.",
        fast_substrings=("Err(_)",),
    ),
    Check(
        name="Rust: .unwrap_or(()) / .unwrap_or(0) (silent swallow)",
        pattern=re.compile(r"\.unwrap_or\(\s*(\(\)|\b0\b|false|true)\s*\)"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Silently swallows errors with a trivial default. Handle the error explicitly.",
        # Legitimate inside assert!, let bindings feeding conditions, etc.
        exclude=re.compile(r"assert|if |while |\|\||&&"),
        exclude_lookback=5,
        fast_substrings=(".unwrap_or(",),
    ),
    Check(
        name="Rust: .unwrap_or(T::MAX) (saturating conversion hides bugs)",
        pattern=re.compile(r"\.unwrap_or\(\s*[iu](?:8|16|32|64|128|size)::MAX\s*\)"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message=(
            "Saturating a fallible conversion to T::MAX silently substitutes a "
            "wrong value. Clamp the input where a real domain cap exists, or use "
            ".expect() to surface the impossible loudly."
        ),
        fast_substrings=(".unwrap_or(",),
    ),
    # ── TypeScript: lint suppression ──────────────────────────────────────
    Check(
        name="TypeScript: @ts-ignore / @ts-expect-error",
        pattern=re.compile(r"@ts-ignore|@ts-expect-error"),
        dirs=TS_DIRS,
        exts=TS_EXTS,
        message="Fix the type error instead of suppressing it.",
    ),
    Check(
        name="TypeScript: eslint-disable",
        pattern=re.compile(r"eslint-disable"),
        dirs=TS_DIRS,
        exts=TS_EXTS,
        message="Fix the lint error instead of disabling the rule.",
    ),
    Check(
        name="TypeScript: @ts-nocheck",
        pattern=re.compile(r"@ts-nocheck"),
        dirs=TS_DIRS,
        exts=TS_EXTS,
        message="Whole-file type suppression — fix the type errors instead.",
    ),
    # ── TypeScript: type safety ───────────────────────────────────────────
    Check(
        name="TypeScript: as any (type escape)",
        pattern=re.compile(r"\bas\s+any\b"),
        dirs=TS_DIRS,
        exts=TS_EXTS,
        message="'as any' defeats TypeScript's type system. Use a proper type or generic.",
        # Exclude comments that happen to say "as any".
        exclude=re.compile(r"^\s*//|^\s*\*"),
    ),
    # ── TypeScript: swallowed errors ──────────────────────────────────────
    Check(
        name="TypeScript: .catch(() => null/undefined) (swallowed error)",
        pattern=re.compile(r"\.catch\(\s*\(\)\s*=>\s*(null|undefined|\{\s*\})"),
        dirs=TS_DIRS,
        exts=TS_EXTS,
        message="Promise error is silently swallowed. Log or propagate the error.",
    ),
    Check(
        name="TypeScript: non-null assertion (!) (unsafe)",
        # Match foo!. or foo![ — the TS non-null assertion operator.
        pattern=re.compile(r"\w![\.\[]"),
        dirs=TS_DIRS,
        exts=TS_EXTS,
        message="Non-null assertion will crash at runtime if value is null. Use ?? or handle the null case.",
        # Exclude comments.
        exclude=re.compile(r"^\s*//|^\s*\*"),
        # Exclude test files.
        exclude_path=re.compile(r"\.test\.|\.spec\."),
    ),
    Check(
        name="TypeScript: console.log in production code",
        pattern=re.compile(r"\bconsole\.log\b"),
        dirs=TS_DIRS,
        exts=TS_EXTS,
        message="Use a proper logger or console.error/warn for intentional output.",
        # Exclude test files.
        exclude_path=re.compile(r"\.test\.|\.spec\."),
    ),
    # ── Rust: panic-at-runtime markers ────────────────────────────────────
    Check(
        name="Rust: todo!() / unimplemented!()",
        pattern=re.compile(r"\b(todo|unimplemented)!\("),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Will panic at runtime. Implement or return an error.",
        fast_substrings=("todo!(", "unimplemented!("),
    ),
    # ── Rust: Test pathologies (L13.31 / AGENTS §9) ──────────────────────
    Check(
        name="Rust tests: .ok()? skip-guard (swallowed test failure)",
        pattern=re.compile(r"\.ok\(\)\?"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Never use .ok()? in tests or production code as a skip guard. Propagate or expect/unwrap errors.",
        fast_substrings=(".ok()?",),
    ),
    Check(
        name="Rust tests: illegal skip guard (else { return; })",
        pattern=re.compile(r"\belse\s*\{\s*return\s*;\s*\}"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Skip-guards in tests are banned except for GPU unavailability. Never swallow errors with early return.",
        exclude=re.compile(r"try_context|Context::new|setup_env|setup_context|get_navigator_js"),
        exclude_path=re.compile(r"^(?!.*(?:/tests/|tests\.rs|_test\.rs)).*$"),
        exclude_lookback=3,
        fast_substrings=("return",),
    ),
    Check(
        name="Rust tests: inline trap re-implementation",
        pattern=re.compile(r"clamp\(\s*-\s*(?:1000|alpha|limit).*,\s*(?:1000|alpha|limit)\s*\)"),
        dirs=RUST_DIRS,
        exts=RUST_EXTS,
        message="Call the production entry point (e.g. Model::apply_t1_guard) instead of re-implementing clamp/NaN guards inline.",
        exclude_path=re.compile(r"model\.rs|recorder\.rs|elementwise\.rs|kernels/|shaders/|device/cpu/"),
        fast_substrings=("clamp(",),
    ),
]


# ── Helpers ──────────────────────────────────────────────────────────────────


WORKSPACE_ROOT: Path | None = None


def get_workspace_root() -> Path:
    if WORKSPACE_ROOT is not None:
        return WORKSPACE_ROOT
    env_root = os.environ.get("FLM_WORKSPACE_ROOT")
    if env_root:
        return Path(env_root).resolve()
    script_root = Path(__file__).resolve().parent.parent
    if (script_root / "crates").is_dir():
        cwd = Path.cwd()
        if (cwd / "crates").is_dir() and cwd != script_root:
            return cwd
        return script_root
    return Path.cwd()


SKIP_DIRS = {"target", ".git", ".jj", ".dart_tool", "build", "node_modules"}
SKIP_REL_DIRS = frozenset({Path("app/web/pkg")})
_SOURCE_FILES_CACHE: dict[tuple[Path, tuple[str, ...], frozenset[str]], list[Path]] = {}
_DIR_WALK_CACHE: dict[Path, list[Path]] = {}
_FILE_TEXT_CACHE: dict[Path, str] = {}


def read_cached_text(path: Path) -> str | None:
    """Read UTF-8 text of `path` once per run."""
    cached = _FILE_TEXT_CACHE.get(path)
    if cached is not None:
        return cached
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    _FILE_TEXT_CACHE[path] = text
    return text


def source_files(dirs: list[str], exts: set[str]) -> list[Path]:
    """Collect all source files under `dirs` matching `exts` (cached per workspace/dirs/exts)."""
    repo_root = get_workspace_root()
    cache_key = (repo_root, tuple(dirs), frozenset(exts))
    cached = _SOURCE_FILES_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    if not _SOURCE_FILES_CACHE:
        _DIR_WALK_CACHE.clear()
        _FILE_TEXT_CACHE.clear()

    files: list[Path] = []
    for d in dirs:
        root = repo_root / d if not Path(d).is_absolute() else Path(d)
        if not root.is_dir():
            continue
        dir_files = _DIR_WALK_CACHE.get(root)
        if dir_files is None:
            dir_files = []
            for dirpath, dirnames, filenames in os.walk(root):
                dir_path_obj = Path(dirpath)
                dirnames[:] = [
                    dn
                    for dn in dirnames
                    if not is_pruned_dir(dn)
                    and not _is_skipped_rel_dir(dir_path_obj / dn, repo_root)
                ]
                for filename in filenames:
                    if "frb_generated" in filename:
                        continue
                    dir_files.append(Path(dirpath, filename))
            _DIR_WALK_CACHE[root] = dir_files
        for candidate in dir_files:
            if candidate.suffix in exts:
                files.append(candidate)
    result = sorted(files)
    _SOURCE_FILES_CACHE[cache_key] = result
    return list(result)


def find_nolint_line(lines: list[str], lineno: int) -> int | None:
    """Find the 1-indexed line number of a NOLINT comment above `lineno`.

    Looks back up to 3 lines to handle multi-line expressions where a NOLINT
    comment sits above the first line of a chained call (e.g. `.unwrap_or(0)`
    is on line N, but the NOLINT is on line N-2 above the `let` binding).
    Stops at blank lines to avoid matching unrelated NOLINTs.
    Returns the 1-indexed line number of the NOLINT, or None.
    """
    for offset in range(1, 4):  # look at lines -1, -2, -3
        idx = lineno - 1 - offset  # lineno is 1-indexed, lines is 0-indexed
        if idx < 0:
            break
        candidate = lines[idx]
        if NOLINT_WITH_REASON.search(candidate):
            return idx + 1  # convert back to 1-indexed
        # Stop looking back at blank lines — they clearly separate statements.
        if not candidate.strip():
            break
    return None


def is_nolinted(lines: list[str], lineno: int) -> bool:
    """Check if any of the 3 lines above `lineno` has a valid NOLINT: reason."""
    return find_nolint_line(lines, lineno) is not None


def line_matches_any_check(line: str, checks: list[Check]) -> bool:
    """Return True if `line` would trigger any check pattern (ignoring excludes)."""
    for check in checks:
        if check.pattern.search(line):
            return True
    return False


RUST_CFG_TEST_RE = re.compile(
    r"#\s*\[\s*cfg\s*\(\s*(?:test\b|all\s*\([^)]*\btest\b)"
)


def _mask_rust_comments_and_strings(content: str) -> list[str]:
    """Replace Rust comments and string/char literals with spaces while preserving line structure."""
    out: list[str] = []
    n = len(content)
    i = 0
    while i < n:
        ch = content[i]
        nxt = content[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and content[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                c0 = content[i]
                c1 = content[i + 1] if i + 1 < n else ""
                if c0 == "/" and c1 == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif c0 == "*" and c1 == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if c0 == "\n" else " ")
                    i += 1
            continue
        if ch == "r" and nxt in ('"', "#"):
            hashes = 0
            j = i + 1
            while j < n and content[j] == "#":
                hashes += 1
                j += 1
            if j < n and content[j] == '"':
                out.append(" " * (j - i + 1))
                i = j + 1
                closing = '"' + ("#" * hashes)
                end_idx = content.find(closing, i)
                if end_idx == -1:
                    end_idx = n
                else:
                    end_idx += len(closing)
                while i < end_idx:
                    out.append("\n" if content[i] == "\n" else " ")
                    i += 1
                continue
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                c0 = content[i]
                if c0 == "\\" and i + 1 < n:
                    out.append("\n" if content[i + 1] == "\n" else "  ")
                    i += 2
                    continue
                out.append("\n" if c0 == "\n" else " ")
                i += 1
                if c0 == '"':
                    break
            continue
        if ch == "'":
            # Char literal `'x'` or `'\x7f'` vs lifetime `'a`.
            if i + 2 < n and content[i + 1] != "\\" and content[i + 2] == "'":
                out.append("   ")
                i += 3
                continue
            if i + 2 < n and content[i + 1] == "\\":
                end_q = content.find("'", i + 2)
                if end_q != -1 and end_q - i <= 12 and "\n" not in content[i:end_q]:
                    out.append(" " * (end_q - i + 1))
                    i = end_q + 1
                    continue
        out.append(ch)
        i += 1
    return "".join(out).splitlines()


def _strip_leading_rust_attrs(line: str) -> tuple[bool, str]:
    """Consume leading `#[...]` attributes on `line`, returning `(consumed_any, remainder)`."""
    s = line.lstrip()
    consumed = False
    while s.startswith("#"):
        bracket_start = s.find("[")
        if bracket_start == -1:
            return consumed, ""
        depth = 0
        pos = bracket_start
        while pos < len(s):
            if s[pos] == "[":
                depth += 1
            elif s[pos] == "]":
                depth -= 1
                if depth == 0:
                    pos += 1
                    break
            pos += 1
        consumed = True
        s = s[pos:].lstrip()
    return consumed, s


def _compute_rust_masked_and_cfg_test(content: str) -> tuple[list[str], list[bool]]:
    """Return `(masked_code_lines, cfg_test_mask)` for `content`."""
    code_lines = _mask_rust_comments_and_strings(content)
    total = len(code_lines)
    in_test = [False] * total
    idx = 0
    while idx < total:
        if not RUST_CFG_TEST_RE.search(code_lines[idx]):
            idx += 1
            continue
        start = idx
        cursor = idx
        remainder = ""
        while cursor < total:
            stripped = code_lines[cursor].strip()
            if not stripped:
                in_test[cursor] = True
                cursor += 1
                continue
            consumed, rem = _strip_leading_rust_attrs(stripped)
            if consumed:
                in_test[cursor] = True
                if rem:
                    remainder = rem
                    break
                cursor += 1
                continue
            remainder = stripped
            break
        depth = 0
        opened = False
        first_item_line = True
        while cursor < total:
            in_test[cursor] = True
            line_code = remainder if first_item_line else code_lines[cursor]
            first_item_line = False
            if not opened and ";" in line_code and "{" not in line_code:
                cursor += 1
                break
            for ch in line_code:
                if ch == "{":
                    depth += 1
                    opened = True
                elif ch == "}":
                    depth -= 1
            cursor += 1
            if opened and depth <= 0:
                break
        idx = max(cursor, start + 1)
    return code_lines, in_test


def compute_rust_cfg_test_mask(content: str) -> list[bool]:
    """Return a 0-indexed mask marking lines inside `#[cfg(test)]` modules/items."""
    _, in_test = _compute_rust_masked_and_cfg_test(content)
    return in_test


# ── Check runners ────────────────────────────────────────────────────────────


def run_pattern_checks() -> bool:
    """Run all pattern checks. Returns True if any failed.

    Tracks which NOLINT comments are consumed (suppress a real hit) so we can
    detect stale ones afterwards.
    """
    failed = False
    # Collect all NOLINT locations and whether they were consumed.
    # Key: (path, lineno of NOLINT line), value: consumed?
    nolint_locations: dict[tuple[Path, int], bool] = {}

    # First pass: read all candidate source files once and locate NOLINT lines.
    lines_by_path: dict[Path, list[str]] = {}
    rust_analysis_by_path: dict[Path, tuple[list[str], list[bool]]] = {}
    entries_by_scope: dict[tuple[tuple[str, ...], frozenset[str]], list[tuple[Path, str, str]]] = {}

    def get_lines(path: Path, content: str) -> list[str]:
        lines = lines_by_path.get(path)
        if lines is None:
            lines = content.splitlines()
            lines_by_path[path] = lines
        return lines

    def get_rust_analysis(path: Path, content: str) -> tuple[list[str], list[bool]]:
        analysis = rust_analysis_by_path.get(path)
        if analysis is None:
            analysis = _compute_rust_masked_and_cfg_test(content)
            rust_analysis_by_path[path] = analysis
        return analysis

    def check_applies_to_path(c: Check, path: Path, posix_path: str) -> bool:
        if path.suffix not in c.exts:
            return False
        if c.exclude_path is not None and c.exclude_path.search(posix_path):
            return False
        repo_root = get_workspace_root()
        for d in c.dirs:
            root = (repo_root / d if not Path(d).is_absolute() else Path(d)).as_posix().rstrip("/") + "/"
            if posix_path.startswith(root):
                return True
        return False

    def get_scope_entries(dirs: list[str], exts: set[str]) -> list[tuple[Path, str, str]]:
        key = (tuple(dirs), frozenset(exts))
        cached = entries_by_scope.get(key)
        if cached is not None:
            return cached
        entries: list[tuple[Path, str, str]] = []
        for path in source_files(dirs, exts):
            content = read_cached_text(path)
            if content is None:
                continue
            entries.append((path, path.as_posix(), content))
        entries_by_scope[key] = entries
        return entries

    all_dirs_exts: set[tuple[str, str]] = set()
    for check in CHECKS:
        for d in check.dirs:
            for ext in check.exts:
                all_dirs_exts.add((d, ext))
    all_dirs_sorted = sorted({d for d, _ in all_dirs_exts})
    all_exts_set = {e for _, e in all_dirs_exts}
    for path, _, content in get_scope_entries(all_dirs_sorted, all_exts_set):
        if "NOLINT" in content:
            lines = get_lines(path, content)
            for lineno, line in enumerate(lines, start=1):
                if NOLINT_WITH_REASON.search(line):
                    nolint_locations[(path, lineno)] = False  # not yet consumed

    # Second pass: run checks, marking consumed NOLINTs.
    no_nolint_checks = [c for c in CHECKS if c.no_nolint]
    for check in CHECKS:
        check.hits.clear()
        check.suppressed.clear()
        print(f"=== {check.name} ===")
        fast = check.fast_substrings
        fast_len = len(fast) if fast is not None else 0
        exclude_path = check.exclude_path
        pattern = check.pattern
        exclude = check.exclude
        exclude_lookback = check.exclude_lookback
        for path, posix_path, content in get_scope_entries(check.dirs, check.exts):
            if exclude_path is not None and exclude_path.search(posix_path):
                continue
            if fast is not None:
                if fast_len == 1:
                    if fast[0] not in content:
                        continue
                elif fast_len == 2:
                    if fast[0] not in content and fast[1] not in content:
                        continue
                elif not any(s in content for s in fast):
                    continue
            matches = list(pattern.finditer(content))
            if not matches:
                continue
            lines = get_lines(path, content)
            masked_lines: list[str] | None = None
            cfg_mask: list[bool] | None = None
            if check.prod_rust_only:
                masked_lines, cfg_mask = get_rust_analysis(path, content)
            last_pos = 0
            running_lineno = 1
            last_reported_lineno = 0
            for match in matches:
                pos = match.start()
                running_lineno += content.count("\n", last_pos, pos)
                last_pos = pos
                lineno = running_lineno
                if lineno == last_reported_lineno or lineno < 1 or lineno > len(lines):
                    continue
                last_reported_lineno = lineno
                if cfg_mask is not None and lineno - 1 < len(cfg_mask) and cfg_mask[lineno - 1]:
                    continue
                line = lines[lineno - 1]
                target_line = (
                    masked_lines[lineno - 1]
                    if masked_lines is not None and lineno - 1 < len(masked_lines)
                    else line
                )
                if not pattern.search(target_line):
                    continue
                if exclude is not None and exclude.search(line):
                    continue
                # Multi-line lookback: join preceding lines and re-test.
                if exclude is not None and exclude_lookback > 0:
                    start = max(0, lineno - 1 - exclude_lookback)
                    window = " ".join(lines[start:lineno])  # includes current
                    if exclude.search(window):
                        # Consume any nearby NOLINT so it isn't reported as stale.
                        nolint_at = find_nolint_line(lines, lineno)
                        if nolint_at is not None:
                            nolint_key = (path, nolint_at)
                            if nolint_key in nolint_locations:
                                nolint_locations[nolint_key] = True
                        continue
                if not check.no_nolint:
                    forward_window = " ".join(
                        lines[lineno - 1 : min(len(lines), lineno + 12)]
                    )
                    contains_banned_lint = any(
                        check_applies_to_path(c, path, posix_path)
                        and c.pattern.search(forward_window)
                        for c in no_nolint_checks
                        if c is not check
                    )
                    nolint_at = find_nolint_line(lines, lineno)
                    if nolint_at is not None and not contains_banned_lint:
                        # Mark the NOLINT as consumed.
                        nolint_key = (path, nolint_at)
                        if nolint_key in nolint_locations:
                            nolint_locations[nolint_key] = True
                        check.suppressed.append(
                            f"  {path}:{lineno}: {line.strip()}"
                        )
                        continue
                check.hits.append(f"  {path}:{lineno}: {line.strip()}")
        if check.hits:
            for hit in check.hits:
                print(hit)
            print(f"^^^ {check.message}")
            failed = True
        else:
            print("  ✓ clean")
        if check.suppressed:
            for sup in check.suppressed:
                print(f"  ℹ  (suppressed) {sup.strip()}")

    # Check for stale NOLINTs (not consumed by any check).
    print("=== Stale NOLINT comments ===")
    stale: list[str] = []
    for (path, lineno), consumed in sorted(nolint_locations.items()):
        if not consumed:
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                line_text = lines[lineno - 1].strip() if lineno <= len(lines) else "???"
            except OSError:
                line_text = "???"
            stale.append(f"  {path}:{lineno}: {line_text}")
    if stale:
        for s in stale:
            print(s)
        print("^^^ NOLINT comment doesn't suppress anything — remove it.")
        failed = True
    else:
        print("  ✓ clean")

    return failed


def run_bare_nolint_check() -> bool:
    """Flag NOLINT comments that don't include a reason."""
    print("=== Bare NOLINT (missing reason) ===")
    hits: list[str] = []
    for path in source_files(ALL_DIRS, ALL_EXTS):
        content = read_cached_text(path)
        if content is None or "NOLINT" not in content:
            continue
        for lineno, line in enumerate(content.splitlines(), start=1):
            if NOLINT_BARE.search(line):
                hits.append(f"  {path}:{lineno}: {line.strip()}")
    if hits:
        for hit in hits:
            print(hit)
        print("^^^ NOLINT must include a reason: // NOLINT: <why this is acceptable>")
        return True
    print("  ✓ clean")
    return False


def run_empty_catch_check() -> bool:
    """Flag empty catch blocks in TypeScript and Dart.

    Detects patterns like:
        catch (err) {
        }
    or single-line:
        catch (err) {}
    where the body contains nothing meaningful.
    """
    print("=== TypeScript/Dart: empty catch blocks ===")
    hits: list[str] = []
    for path in source_files(TS_DIRS + DART_DIRS, TS_EXTS | DART_EXTS):
        content = read_cached_text(path)
        if content is None or "catch" not in content:
            continue
        lines = content.splitlines()
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not EMPTY_CATCH_RE.search(stripped):
                continue
            if is_nolinted(lines, i + 1):
                continue
            if SINGLE_LINE_EMPTY_CATCH_RE.search(stripped):
                hits.append(f"  {path}:{i + 1}: {stripped}")
                continue
            # Scan forward for closing brace, check if body is empty.
            body_has_code = False
            found_close = False
            for j in range(i + 1, min(i + 10, len(lines))):
                body = lines[j].strip()
                if body == "}":
                    found_close = True
                    break
                if body and not body.startswith("//"):
                    body_has_code = True
                    break
            if found_close and not body_has_code:
                hits.append(f"  {path}:{i + 1}: {stripped}")
    if hits:
        for hit in hits:
            print(hit)
        print("^^^ Empty catch block — log or handle the error, don't swallow it.")
        return True
    print("  ✓ clean")
    return False



def run_long_file_check() -> bool:
    """Flag files meeting or exceeding MAX_FILE_LINES (strictly < MAX_FILE_LINES allowed)."""
    print(f"=== Long files (>={MAX_FILE_LINES} lines) ===")
    long_files: list[tuple[Path, int]] = []

    for path in source_files(ALL_DIRS, ALL_EXTS):
        rel = path.as_posix()
        if (
            ".generated." in path.name
            or "/frb_generated" in rel
            or ".freezed.dart" in rel
            or ".g.dart" in rel
        ):
            continue
        content = read_cached_text(path)
        if content is None:
            continue
        if not content:
            line_count = 0
        else:
            line_count = content.count("\n") + (0 if content.endswith("\n") else 1)
        if line_count >= MAX_FILE_LINES:
            long_files.append((path, line_count))

    if long_files:
        long_files.sort(key=lambda x: -x[1])
        for path, count in long_files:
            print(f"  ⚠  {path} ({count} lines)")
        print(
            "^^^ File meets or exceeds maximum line limit (1200 lines; files must be strictly < 1200 lines). "
            "Should be refactored to be modular and testable (with good testing) and a good folder structure."
        )
        return True

    print("  ✓ clean")
    return False


def is_pruned_dir(name: str) -> bool:
    """Directories the backup-artefact walk never descends into."""
    return name in SKIP_DIRS or name == ".venv" or name.startswith(BUILD_OUTPUT_DIR_PREFIX)


def _is_skipped_rel_dir(candidate: Path, repo_root: Path) -> bool:
    """Return True if `candidate` matches a generated workspace-relative directory in `SKIP_REL_DIRS`."""
    try:
        rel = candidate.resolve().relative_to(repo_root.resolve())
    except ValueError:
        return False
    return rel in SKIP_REL_DIRS


def run_backup_artifact_check() -> bool:
    """Flag editor / VCS backup artefacts (`*.bak`, `*.orig`, `*.rej`, ...) anywhere in the tree.

    Walks the whole repository (not just source directories) because these files
    have been committed under `.github/` and `crates/` alike. Build output,
    virtualenvs, and VCS metadata are pruned by name.
    """
    print(f"=== Backup artefacts ({', '.join('*' + s for s in BACKUP_ARTIFACT_SUFFIXES)}) ===")
    repo_root = get_workspace_root()
    hits: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if not is_pruned_dir(d))
        for filename in sorted(filenames):
            if filename.endswith(BACKUP_ARTIFACT_SUFFIXES):
                hits.append(f"  {Path(dirpath, filename).relative_to(repo_root)}")
    if hits:
        for hit in hits:
            print(hit)
        print(
            "^^^ Backup artefact sitting next to its source. Delete it — the original is in "
            "version control; keep working copies outside the repository."
        )
        return True
    print("  ✓ clean")
    return False


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    failed = run_pattern_checks()
    failed = run_bare_nolint_check() or failed
    failed = run_empty_catch_check() or failed
    failed = run_long_file_check() or failed
    failed = run_backup_artifact_check() or failed

    print()
    if failed:
        print("❌ Hygiene check failed — see above")
        return 1
    print("✅ All hygiene checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

