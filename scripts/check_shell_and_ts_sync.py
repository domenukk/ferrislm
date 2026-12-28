#!/usr/bin/env python3
"""Enforce L182.B repository shell, TypeScript, and Dart web-interop hygiene gates.

Checks:
1. Tracked `.sh` scripts and `.githooks/*` pass `shellcheck` with 0 warnings (fails if `shellcheck` is missing).
2. Tracked `.sh` scripts and `.githooks/*` maintain 0 control-flow complexity (no `if`/`for`/`while`/`case`/functions).
3. `justfile` contains 0 multi-line `#!/usr/bin/env bash` / `#!/bin/sh` shebang recipes and 0 shell `if ...; then` blocks.
4. `landing/app.ts` compiles cleanly via `tsc --strict` (+ Prettier) and matches `landing/app.js` and `app/web/landing/app.js` byte-for-byte.
5. Zero `dart:html`, `dart:js`, or `dart:js_util` imports/exports exist anywhere under `app/`.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

FORBIDDEN_SHELL_KEYWORDS: frozenset[str] = frozenset(
    {
        "if",
        "then",
        "elif",
        "else",
        "fi",
        "for",
        "while",
        "until",
        "case",
        "esac",
        "select",
    }
)

SHELL_FUNCTION_DEF_RE = re.compile(
    r"^\s*(?:function\s+[A-Za-z_][A-Za-z0-9_-]*|[A-Za-z_][A-Za-z0-9_-]*\s*\(\s*\))"
)
JUSTFILE_SHEBANG_RE = re.compile(r"^\s+#!\s*(?:/usr/bin/env\s+(?:bash|sh)|/bin/(?:bash|sh))\b")
JUSTFILE_SHELL_FLOW_RE = re.compile(
    r"^\s+@?(?:if\s+\[|if\s+\[\[|if\s+command\b|for\s+[A-Za-z_]|while\s+|case\s+)"
)
LEGACY_DART_WEB_IMPORT_RE = re.compile(
    r"""^\s*(?:import|export)\s+['"]dart:(?:html|js|js_util)['"]""",
    re.MULTILINE,
)

EXCLUDED_APP_DIRS: frozenset[str] = frozenset({".dart_tool", "build", ".git", "ephemeral", "Pods"})
EXCLUDED_SHELL_PREFIXES: tuple[str, ...] = (
    "app/ios/Flutter/",
    "app/macos/Flutter/",
    "target/",
    "node_modules/",
    ".git/",
)


def discover_shell_scripts(root: Path) -> list[Path]:
    """Return sorted tracked `.sh` files and `.githooks/*` scripts under `root`."""
    candidates: list[Path] = []
    if (root / ".git").exists():
        proc = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            for rel in proc.stdout.split("\0"):
                if not rel or rel.startswith(EXCLUDED_SHELL_PREFIXES):
                    continue
                if rel.endswith(".sh") or rel.startswith(".githooks/"):
                    full = root / rel
                    if not full.is_symlink() and full.is_file():
                        candidates.append(full)
            return sorted(set(candidates))

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = [
            d
            for d in dirnames
            if d not in {".git", "target", "node_modules", "build", ".dart_tool", ".venv"}
        ]
        for fname in filenames:
            full = cur / fname
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(root).as_posix()
            if rel.startswith(EXCLUDED_SHELL_PREFIXES):
                continue
            if rel.endswith(".sh") or rel.startswith(".githooks/"):
                candidates.append(full)
    return sorted(set(candidates))


def _strip_shell_quotes_and_comments(line: str) -> str:
    """Mask quoted literals and strip trailing `#` comments from one shell line."""
    out: list[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_single:
            if ch == "'":
                in_single = False
                out.append(" ")
            else:
                out.append(" ")
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
                continue
            if ch == '"':
                in_double = False
            out.append(" ")
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            out.append("  ")
            i += 2
            continue
        if ch == "'":
            in_single = True
            out.append(" ")
            i += 1
            continue
        if ch == '"':
            in_double = True
            out.append(" ")
            i += 1
            continue
        if ch == "#" and (i == 0 or line[i - 1].isspace()):
            break
        out.append(ch)
        i += 1
    return "".join(out)


def check_zero_complexity_shell_scripts(root: Path) -> list[str]:
    """Forbid control-flow keywords and shell functions in repository shell scripts."""
    errors: list[str] = []
    for script in discover_shell_scripts(root):
        rel = script.relative_to(root).as_posix()
        text = script.read_text(encoding="utf-8", errors="replace")
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            if lineno == 1 and raw_line.startswith("#!"):
                continue
            unquoted = _strip_shell_quotes_and_comments(raw_line)
            if not unquoted.strip():
                continue
            if SHELL_FUNCTION_DEF_RE.match(unquoted):
                errors.append(
                    f"{rel}:{lineno}: shell function definition is forbidden; move logic to Python"
                )
                continue
            tokens = re.split(r"[;\s|&()]+", unquoted.strip())
            for tok in tokens:
                if tok in FORBIDDEN_SHELL_KEYWORDS:
                    errors.append(
                        f"{rel}:{lineno}: forbidden shell control-flow keyword '{tok}'; "
                        "shell scripts must remain 0-complexity trampolines"
                    )
                    break
    return errors


def check_shellcheck(root: Path, shellcheck_bin: str | None = None) -> list[str]:
    """Run `shellcheck` across all tracked shell scripts, failing loudly if missing or non-zero."""
    scripts = discover_shell_scripts(root)
    if not scripts:
        return []
    resolved = shellcheck_bin if shellcheck_bin is not None else shutil.which("shellcheck")
    if not resolved:
        return [
            "shellcheck binary not found in PATH; install shellcheck to validate tracked shell scripts"
        ]
    proc = subprocess.run(
        [resolved, *(str(p) for p in scripts)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stdout + "\n" + proc.stderr).strip()
        return [f"shellcheck failed (exit {proc.returncode}):\n{detail}"]
    return []


def check_justfile_hygiene(root: Path) -> list[str]:
    """Reject multi-line bash shebang blocks and shell conditionals inside `justfile`."""
    justfile = root / "justfile"
    if not justfile.is_file():
        return ["justfile is missing at repository root"]
    errors: list[str] = []
    for lineno, line in enumerate(justfile.read_text(encoding="utf-8").splitlines(), start=1):
        if JUSTFILE_SHEBANG_RE.match(line):
            errors.append(
                f"justfile:{lineno}: multi-line shell shebang recipe is forbidden; "
                "delegate to scripts/dev_tasks.py instead"
            )
        elif JUSTFILE_SHELL_FLOW_RE.match(line):
            errors.append(
                f"justfile:{lineno}: inline shell control-flow in recipe is forbidden; "
                "delegate to scripts/dev_tasks.py instead"
            )
    return errors


def _resolve_node_tool(root: Path, tool_name: str, fallback_root: Path = REPO_ROOT) -> str | None:
    """Resolve `tsc` or `prettier` from `tests/web_e2e/node_modules/.bin` or PATH."""
    suffix = ".cmd" if os.name == "nt" else ""
    for base in (root, fallback_root):
        local_bin = base / "tests" / "web_e2e" / "node_modules" / ".bin" / f"{tool_name}{suffix}"
        if local_bin.is_file():
            return str(local_bin)
    return shutil.which(tool_name)


def _resolve_prettier_cmd(
    root: Path,
    fallback_root: Path = REPO_ROOT,
) -> list[str] | None:
    """Resolve a Prettier command without downloading from the network."""
    direct = _resolve_node_tool(root, "prettier", fallback_root=fallback_root)
    if direct is not None:
        return [direct]
    npx_bin = shutil.which("npx")
    if npx_bin is None:
        return None
    probe = subprocess.run(
        [npx_bin, "--no-install", "prettier", "--version"],
        cwd=root if root.is_dir() else fallback_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode == 0:
        return [npx_bin, "--no-install", "prettier"]
    return None


def check_landing_ts_sync(root: Path, tool_root: Path = REPO_ROOT) -> list[str]:
    """Verify `landing/app.ts` compiles cleanly and matches `landing/app.js` + `app/web/landing/app.js`."""
    ts_src = root / "landing" / "app.ts"
    js_primary = root / "landing" / "app.js"
    js_mirror = root / "app" / "web" / "landing" / "app.js"

    missing = [
        p.relative_to(root).as_posix()
        for p in (ts_src, js_primary, js_mirror)
        if not p.is_file()
    ]
    if missing:
        return [f"Missing required landing file(s): {', '.join(missing)}"]

    tsc_bin = _resolve_node_tool(root, "tsc", fallback_root=tool_root)
    if tsc_bin is None:
        return ["TypeScript compiler `tsc` not found in tests/web_e2e/node_modules/.bin or PATH"]

    prettier_cmd = _resolve_prettier_cmd(root, fallback_root=tool_root)
    prettier_cfg = root / ".prettierrc.json"
    if not prettier_cfg.is_file():
        prettier_cfg = tool_root / ".prettierrc.json"
    # `landing/app.js` is committed Prettier-formatted, so raw `tsc` output can never match it.
    if prettier_cmd is None:
        return [
            "`prettier` not found in tests/web_e2e/node_modules/.bin, PATH, or the npx cache; "
            "cannot compare landing/app.js with landing/app.ts"
        ]
    if not prettier_cfg.is_file():
        return [".prettierrc.json not found; cannot compare landing/app.js with landing/app.ts"]

    with tempfile.TemporaryDirectory(prefix="flm-landing-ts-") as tmp:
        out_dir = Path(tmp)
        tsc_proc = subprocess.run(
            [
                tsc_bin,
                "--target",
                "ES2022",
                "--lib",
                "ES2022,DOM",
                "--strict",
                "--outDir",
                str(out_dir),
                str(ts_src),
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if tsc_proc.returncode != 0:
            detail = (tsc_proc.stdout + "\n" + tsc_proc.stderr).strip()
            return [f"tsc failed compiling landing/app.ts (exit {tsc_proc.returncode}):\n{detail}"]

        compiled_js = out_dir / "app.js"
        if not compiled_js.is_file():
            return ["tsc completed without emitting app.js"]

        fmt_proc = subprocess.run(
            [
                *prettier_cmd,
                "--config",
                str(prettier_cfg),
                "--ignore-path",
                os.devnull,
                "--write",
                str(compiled_js),
            ],
            cwd=out_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if fmt_proc.returncode != 0:
            detail = (fmt_proc.stdout + "\n" + fmt_proc.stderr).strip()
            return [f"prettier failed formatting compiled app.js:\n{detail}"]
        if compiled_js.name not in fmt_proc.stdout:
            return [f"prettier skipped formatting {compiled_js} (stdout={fmt_proc.stdout!r})"]

        expected = compiled_js.read_text(encoding="utf-8")

    errors: list[str] = []
    actual_primary = js_primary.read_text(encoding="utf-8")
    if actual_primary != expected:
        errors.append(
            "landing/app.js is out of sync with landing/app.ts! "
            "Recompile via tsc + prettier and run `just sync-landing`."
        )
    actual_mirror = js_mirror.read_text(encoding="utf-8")
    if actual_mirror != expected:
        errors.append(
            "app/web/landing/app.js is out of sync with landing/app.ts! "
            "Run `just sync-landing`."
        )
    return errors


def check_no_legacy_dart_web_imports(root: Path) -> list[str]:
    """Reject `dart:html`, `dart:js`, and `dart:js_util` imports/exports anywhere under `app/`."""
    app_dir = root / "app"
    if not app_dir.is_dir():
        return []
    errors: list[str] = []
    for dirpath, dirnames, filenames in os.walk(app_dir, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDED_APP_DIRS]
        cur = Path(dirpath)
        for fname in sorted(filenames):
            if not fname.endswith(".dart"):
                continue
            dart_file = cur / fname
            if dart_file.is_symlink():
                continue
            content = dart_file.read_text(encoding="utf-8", errors="replace")
            if "dart:html" not in content and "dart:js" not in content:
                continue
            for match in LEGACY_DART_WEB_IMPORT_RE.finditer(content):
                lineno = content[: match.start()].count("\n") + 1
                rel = dart_file.relative_to(root).as_posix()
                errors.append(
                    f"{rel}:{lineno}: forbidden legacy web import `{match.group(0).strip()}`; "
                    "migrate to `package:web/web.dart` + `dart:js_interop`"
                )
    return errors


def run_all_checks(root: Path, shellcheck_bin: str | None = None) -> list[str]:
    """Run all 5 L182.B shell, justfile, TypeScript, and Dart web-interop checks."""
    errors: list[str] = []
    errors.extend(check_shellcheck(root, shellcheck_bin=shellcheck_bin))
    errors.extend(check_zero_complexity_shell_scripts(root))
    errors.extend(check_justfile_hygiene(root))
    errors.extend(check_landing_ts_sync(root))
    errors.extend(check_no_legacy_dart_web_imports(root))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: parent of scripts/).",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    errors = run_all_checks(root)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        "=== Shellcheck, 0-complexity shell scripts, justfile hygiene, "
        "landing TS->JS sync, and 0 dart:html imports PASSED ==="
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
