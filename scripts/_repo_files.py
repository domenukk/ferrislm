#!/usr/bin/env python3
"""Shared repository file enumeration for the hygiene checks in `scripts/`.

AGENTS.md §0 Rule 23 ("one implementation per idea"): every hygiene script that
needs "the set of files that belong to this repository" imports from here
instead of re-deriving its own `os.walk` + exclusion-set pair.

The authoritative enumeration is `git ls-files`, which yields tracked files plus
untracked-but-not-ignored files. Using git means the exclusion set is
`.gitignore` itself, so third-party trees such as `.venv/`, `node_modules/` and
`target/` are skipped without any script having to know their names.

Symbolic links (such as `AGENT.md -> AGENTS.md`, `crates/LICENSE -> ../LICENSE`,
and `fuzz/Cargo.lock -> ../Cargo.lock`) are excluded in both git and directory-walk
modes so canonical targets are enumerated once and external formatters such as
Prettier 3.x never fail on symbolic-link arguments.

`WALK_EXCLUDED_DIRS` exists only as the degraded fallback for a checkout without
git (a source tarball, a vendored copy); it is never consulted when git works.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

GIT_EXECUTABLE = "git"
GIT_LS_FILES_ARGS = (
    "ls-files",
    "-z",
    "--cached",
    "--others",
    "--exclude-standard",
)
NUL = "\0"
GIT_TIMEOUT_SECONDS = 60

#: Fallback-only. Mirrors the directories `.gitignore` already keeps out of
#: `git ls-files`; used when git is unavailable or not a work tree.
WALK_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "target",
        "target_test",
        ".dart_tool",
        "build",
        "ephemeral",
        "major_screens_audit",
        ".pytest_cache",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        "playwright-report",
        "test-results",
    }
)


class RepoFileEnumerationError(RuntimeError):
    """Raised when neither git nor the filesystem walk can enumerate files."""


def _is_regular_non_symlink_file(path: Path) -> bool:
    """Return whether `path` is an existing regular file and not a symbolic link."""
    return not path.is_symlink() and path.is_file()


def _git_tracked_and_untracked(root: Path) -> list[Path] | None:
    """Return regular non-symlink repository files according to git, or `None` if git is unusable.

    `None` (rather than an exception) signals "fall back to the walk"; a real
    git failure is reported to stderr so it is never silently swallowed.
    Symbolic links (e.g. `AGENT.md -> AGENTS.md`) are excluded so canonical
    targets are enumerated once and external formatters never fail on symlinks.
    """
    try:
        completed = subprocess.run(
            [GIT_EXECUTABLE, *GIT_LS_FILES_ARGS],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(
            f"WARN: git enumeration unavailable ({exc}); falling back to directory walk",
            file=sys.stderr,
        )
        return None

    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        print(f"WARN: `git ls-files` failed ({completed.returncode}): {stderr}", file=sys.stderr)
        print("WARN: falling back to directory walk", file=sys.stderr)
        return None

    paths: list[Path] = []
    seen: set[Path] = set()
    for entry in completed.stdout.split(NUL):
        if not entry:
            continue
        candidate = root / entry
        # `--cached` lists index entries, which may name files deleted from the
        # work tree, symbolic links, or duplicate unmerged stages (1, 2, 3);
        # skip symlinks, non-files, and duplicates.
        if _is_regular_non_symlink_file(candidate) and candidate not in seen:
            seen.add(candidate)
            paths.append(candidate)
    return paths


def _walk(root: Path) -> list[Path]:
    """Filesystem fallback used only when git cannot enumerate the repository.

    Does not follow directory symbolic links and skips file symbolic links so
    canonical targets are enumerated once.
    """
    paths: list[Path] = []
    seen: set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dir_root = Path(dirpath)
        dirnames[:] = [
            d
            for d in dirnames
            if d not in WALK_EXCLUDED_DIRS and not (dir_root / d).is_symlink()
        ]
        for fname in filenames:
            candidate = dir_root / fname
            if _is_regular_non_symlink_file(candidate) and candidate not in seen:
                seen.add(candidate)
                paths.append(candidate)
    return paths


def repo_files(
    root: Path,
    *,
    suffixes: Iterable[str] | None = None,
    base_dirs: Iterable[Path] | None = None,
) -> list[Path]:
    """Return the sorted regular (non-symlink) repository files under `root`.

    Symbolic links (such as `AGENT.md -> AGENTS.md`) and ignored trees are
    excluded so canonical targets are visited once and tools like Prettier
    never abort on symbolic-link paths.

    Args:
        root: Repository root; must be the directory git is queried from.
        suffixes: If given, keep only files whose `Path.suffix` is in this set.
        base_dirs: If given, keep only files located under one of these
            directories (absolute paths under `root`).

    Raises:
        RepoFileEnumerationError: if `root` is not an existing directory.
    """
    if not root.is_dir():
        raise RepoFileEnumerationError(f"repository root is not a directory: {root}")

    found = _git_tracked_and_untracked(root)
    if found is None:
        found = _walk(root)

    suffix_set = set(suffixes) if suffixes is not None else None
    base_list = [Path(d).resolve() for d in base_dirs] if base_dirs is not None else None

    selected: list[Path] = []
    for path in found:
        if suffix_set is not None and path.suffix not in suffix_set:
            continue
        if base_list is not None:
            resolved = path.resolve()
            if not any(resolved.is_relative_to(base) for base in base_list):
                continue
        selected.append(path)

    selected.sort()
    return selected


def _discover_flutter_sdk_bins() -> list[Path]:
    """Return candidate Flutter SDK `bin/` directories from env vars and user home,
    preferring initialized SDKs that contain `cache/flutter_tools.snapshot`.
    """
    raw_bins: list[Path] = []
    flutter_root = os.environ.get("FLUTTER_ROOT", "").strip()
    if flutter_root:
        raw_bins.append(Path(flutter_root) / "bin")
    home = Path.home()
    for pattern in ("*/flutter/bin", ".*/share/flutter/bin", ".*/flutter/bin"):
        for cand in sorted(home.glob(pattern)):
            if cand.is_dir():
                raw_bins.append(cand)
    raw_bins.append(home / "flutter" / "bin")
    raw_bins.append(home / ".local" / "bin")
    initialized = [b for b in raw_bins if (b / "cache" / "flutter_tools.snapshot").is_file()]
    uninitialized = [b for b in raw_bins if not (b / "cache" / "flutter_tools.snapshot").is_file()]
    return initialized + uninitialized


def resolve_flutter_binary(*, posix_shell: bool = False) -> str | None:
    """Locate the flutter executable on PATH or standard user SDK directories across OSes."""
    exe_names = (
        ("flutter", "flutter.bat")
        if (posix_shell or sys.platform != "win32")
        else ("flutter.bat", "flutter")
    )
    for name in exe_names:
        found = shutil.which(name)
        if found:
            return Path(found).as_posix() if posix_shell else found
    for sdk_dir in _discover_flutter_sdk_bins():
        for exe in exe_names:
            cand = sdk_dir / exe
            if cand.is_file():
                return cand.as_posix() if posix_shell else str(cand)
    return None


def resolve_dart_binary(*, posix_shell: bool = False) -> str | None:
    """Locate the dart executable on PATH or standard user SDK directories across OSes."""
    exe_names = (
        ("dart", "dart.exe", "dart.bat")
        if (posix_shell or sys.platform != "win32")
        else ("dart.exe", "dart.bat", "dart")
    )
    for name in exe_names:
        found = shutil.which(name)
        if found:
            return Path(found).as_posix() if posix_shell else found
    for sdk_dir in _discover_flutter_sdk_bins():
        for sub in (sdk_dir / "cache" / "dart-sdk" / "bin", sdk_dir):
            for exe in exe_names:
                cand = sub / exe
                if cand.is_file():
                    return cand.as_posix() if posix_shell else str(cand)
    return None


def resolve_adb_binary(*, posix_shell: bool = False) -> str | None:
    """Locate the Android `adb` executable on PATH or standard SDK directories across OSes."""
    exe_names = ("adb.exe", "adb") if sys.platform == "win32" else ("adb",)
    for name in exe_names:
        found = shutil.which(name)
        if found:
            return Path(found).as_posix() if posix_shell else found
    sdk_roots: list[Path] = []
    for env_key in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            sdk_roots.append(Path(val))
    local_appdata = os.environ.get("LOCALAPPDATA", "").strip()
    if local_appdata:
        sdk_roots.append(Path(local_appdata) / "Android" / "Sdk")
    home = Path.home()
    sdk_roots.extend(
        [
            home / "Library" / "Android" / "sdk",
            home / "Android" / "Sdk",
            home / "android-sdk",
        ]
    )
    for root in sdk_roots:
        for exe in exe_names:
            cand = root / "platform-tools" / exe
            if cand.is_file():
                return cand.as_posix() if posix_shell else str(cand)
    return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Resolve repository files or SDK tool binaries.")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--tool", choices=["flutter", "dart", "adb"])
    mode_group.add_argument(
        "--suffix",
        help="List existing repository files matching suffix (e.g. .toml, .json, .md).",
    )
    parser.add_argument("--posix", action="store_true")
    parser.add_argument(
        "--nul",
        action="store_true",
        help="Join relative POSIX paths with NUL bytes (including trailing NUL when non-empty).",
    )
    cli_args = parser.parse_args()
    if cli_args.tool is not None:
        resolved_tool = {
            "flutter": resolve_flutter_binary,
            "dart": resolve_dart_binary,
            "adb": resolve_adb_binary,
        }[cli_args.tool](posix_shell=cli_args.posix)
        if resolved_tool:
            print(resolved_tool)
            sys.exit(0)
        sys.exit(1)

    repo_root = Path(__file__).resolve().parent.parent
    norm_suffix = cli_args.suffix if cli_args.suffix.startswith(".") else f".{cli_args.suffix}"
    rel_paths = [
        p.relative_to(repo_root).as_posix()
        for p in repo_files(repo_root, suffixes={norm_suffix})
    ]
    if cli_args.nul:
        if rel_paths:
            sys.stdout.buffer.write((NUL.join(rel_paths) + NUL).encode("utf-8"))
            sys.stdout.buffer.flush()
    else:
        for rel_path in rel_paths:
            print(rel_path)
    sys.exit(0)

