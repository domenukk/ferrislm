#!/usr/bin/env python3
"""Verify generated Dart/Web sources match their generators, landing/app.js stays synced, and app/ has zero dart:html imports."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _repo_files import WALK_EXCLUDED_DIRS, resolve_dart_binary
from check_shell_and_ts_sync import check_landing_ts_sync
from gen_known_hub_aliases import TARGET_DART as ALIASES_TARGET
from gen_known_hub_aliases import render_from_repo as render_aliases
from gen_slash_commands import BUILTIN_TOOLS_TARGET_DART
from gen_slash_commands import MODEL_TIERS_TARGET_DART
from gen_slash_commands import TARGET_DART as SLASH_COMMANDS_TARGET
from gen_slash_commands import render_builtin_tools_from_repo
from gen_slash_commands import render_from_repo as render_slash_commands
from gen_slash_commands import render_model_tiers_from_repo
from gen_worker_protocol import render_sources_from_repo

LANDING_MIRROR_FILES = (
    "app.js",
    "index.html",
    "styles.css",
    "404.html",
    "assets/screenshots/chat_workbench.png",
    "assets/screenshots/model_setup.png",
    "assets/screenshots/permissions.png",
    "assets/screenshots/settings.png",
)
LANDING_SRC_DIR_REL = Path("landing")
WEB_MIRROR_LANDING_DIR_REL = Path("app/web/landing")
SYNC_LANDING_CMD = "just sync-landing"
APP_DART_SCAN_SUBDIRS = ("app/lib", "app/test", "app/integration_test")
DART_HTML_IMPORT_RE = re.compile(
    r"(?:^\s*(?:import|export)\s+['\"]dart:html['\"]|\bif\s*\(\s*dart\.library\.html\b)",
    re.MULTILINE,
)


def _check(target: Path, expected: str, regen_cmd: str, root: Path) -> bool:
    rel = target.relative_to(root)
    print(f"=== Checking generated Dart {rel} ===")
    if not target.is_file():
        print(f"ERROR: Missing generated file {rel}")
        return False
    actual = target.read_text(encoding="utf-8")
    if actual != expected:
        print(f"ERROR: Drift detected in {rel}! Run `{regen_cmd}` to regenerate.")
        return False
    print(f"=== {rel.name} is up-to-date PASSED ===")
    return True


def _check_single_landing_file_sync(root: Path, filename: str) -> bool:
    src_rel = LANDING_SRC_DIR_REL / filename
    mirror_rel = WEB_MIRROR_LANDING_DIR_REL / filename
    src = root / src_rel
    mirror = root / mirror_rel
    print(f"=== Checking {src_rel} <-> {mirror_rel} sync ===")
    if not src.is_file():
        print(f"ERROR: Missing source {src_rel}")
        return False
    if not mirror.is_file():
        print(f"ERROR: Missing mirrored {mirror_rel}! Run `{SYNC_LANDING_CMD}`.")
        return False
    if src.read_bytes() != mirror.read_bytes():
        print(
            f"ERROR: Drift detected between {src_rel} and {mirror_rel}! Run `{SYNC_LANDING_CMD}`."
        )
        return False
    return True


def check_landing_app_js_sync(root: Path) -> bool:
    """Verify `landing/app.js` and `app/web/landing/app.js` exist and are byte-identical."""
    if not _check_single_landing_file_sync(root, "app.js"):
        return False
    print("=== landing/app.js mirror sync PASSED ===")
    return True


def check_landing_static_assets_sync(root: Path) -> bool:
    """Verify mirrored static files under `landing/` and `app/web/landing/` are byte-identical."""
    for filename in LANDING_MIRROR_FILES:
        if filename == "app.js":
            continue
        if not _check_single_landing_file_sync(root, filename):
            return False
    print("=== landing static assets mirror sync PASSED ===")
    return True


def check_no_dart_html_imports(root: Path) -> bool:
    """Verify zero `dart:html` / `dart.library.html` imports exist across `app/`."""
    print("=== Checking zero dart:html imports across app/ ===")
    hits: list[str] = []
    for rel_sub in APP_DART_SCAN_SUBDIRS:
        sub_root = root / rel_sub
        if not sub_root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(sub_root):
            dirnames[:] = sorted(dn for dn in dirnames if dn not in WALK_EXCLUDED_DIRS)
            for filename in sorted(filenames):
                if not filename.endswith(".dart"):
                    continue
                dart_path = Path(dirpath, filename)
                text = dart_path.read_text(encoding="utf-8", errors="replace")
                for match in DART_HTML_IMPORT_RE.finditer(text):
                    lineno = text.count("\n", 0, match.start()) + 1
                    rel = dart_path.relative_to(root).as_posix()
                    hits.append(f"  {rel}:{lineno}: {match.group(0).strip()}")
    if hits:
        print("ERROR: Legacy dart:html import(s) found in app/ (use package:web instead):")
        for hit in hits:
            print(hit)
        return False
    print("=== Zero dart:html imports PASSED ===")
    return True


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ok = check_landing_app_js_sync(root)
    ok = check_landing_static_assets_sync(root) and ok
    ok = check_no_dart_html_imports(root) and ok
    if resolve_dart_binary() is not None:
        for rel_path, expected in render_sources_from_repo(root).items():
            ok = _check(root / rel_path, expected, "python3 scripts/gen_worker_protocol.py", root) and ok
        ok = (
            _check(
                root / ALIASES_TARGET,
                render_aliases(root),
                "python3 scripts/gen_known_hub_aliases.py",
                root,
            )
            and ok
        )
        ok = (
            _check(
                root / SLASH_COMMANDS_TARGET,
                render_slash_commands(root),
                "python3 scripts/gen_slash_commands.py",
                root,
            )
            and ok
        )
        ok = (
            _check(
                root / BUILTIN_TOOLS_TARGET_DART,
                render_builtin_tools_from_repo(root),
                "python3 scripts/gen_slash_commands.py",
                root,
            )
            and ok
        )
        ok = (
            _check(
                root / MODEL_TIERS_TARGET_DART,
                render_model_tiers_from_repo(root),
                "python3 scripts/gen_slash_commands.py",
                root,
            )
            and ok
        )
    else:
        print("=== Skipping dart-format comparison for generated Dart files (dart CLI not in PATH) ===")

    print("=== Checking landing/app.ts -> landing/app.js & app/web/landing/app.js sync ===")
    ts_errors = check_landing_ts_sync(root)
    if ts_errors:
        for err in ts_errors:
            print(f"ERROR: {err}")
        ok = False
    else:
        print("=== landing/app.js & app/web/landing/app.js are up-to-date PASSED ===")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
