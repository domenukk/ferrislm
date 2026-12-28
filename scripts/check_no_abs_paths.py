#!/usr/bin/env python3
"""Enforce AGENTS.md §4: ban absolute paths, secrets, and unsanitized host/device identifiers."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Final

from _repo_files import repo_files

# Construct literal path patterns via concatenation so this script stays self-clean.
_P_USERS: Final[str] = "/" + "Users/"
_P_WIN_USERS_BS: Final[str] = r"[A-Za-z]:\\" + r"Users\\(?!test\\|me\\|\.\.\.)"
_P_WIN_USERS_FS: Final[str] = r"[A-Za-z]:/" + r"Users/(?!test/|me/|\.\.\.)"
_P_HOME: Final[str] = "/" + "home/"
_P_DOLLAR_HOME: Final[str] = r"\$" + "HOME"
_P_FILE_URI: Final[str] = "file:" + "///"
_P_VAR_FOLDERS: Final[str] = "/" + "var/folders/"
_P_PRIV_TMP: Final[str] = "/" + "private/tmp/"
_P_ALI_POD: Final[str] = r"ali-pod\d"
_P_TMP_AGENT_SCRATCH: Final[str] = "/tmp/" + r"(?:agent|ai|llm)[_-]"
_P_DOT_GEMINI: Final[str] = r"(?:^|[\s\"'=/\\])\.gemini/"

FORBIDDEN_PATH_RE: Final[re.Pattern[str]] = re.compile(
    f"({_P_USERS}|{_P_WIN_USERS_BS}|{_P_WIN_USERS_FS}|{_P_HOME}|{_P_DOLLAR_HOME}"
    f"|{_P_FILE_URI}|{_P_VAR_FOLDERS}|{_P_PRIV_TMP}|{_P_ALI_POD})"
)
CODE_ONLY_PATH_RE: Final[re.Pattern[str]] = re.compile(f"({_P_TMP_AGENT_SCRATCH}|{_P_DOT_GEMINI})")

SECRET_RE: Final[re.Pattern[str]] = re.compile(
    r"(\bsk-[A-Za-z0-9_-]{20,}\b"
    r"|\bghp_[A-Za-z0-9]{20,}\b"
    r"|AKIA[0-9A-Z]{16}"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----\r?\n[A-Za-z0-9+/=]{32,})"
)

# Generic provenance and hardware-identifier leak detectors (zero hardcoded domains/vendors):
# 1. Non-IPv4 multi-label FQDN inside JSON `"host_machine": "<name>.<domain>"`.
JSON_FQDN_HOST_RE: Final[re.Pattern[str]] = re.compile(
    r'"host_machine"\s*:\s*"(?![0-9]+\.[0-9]+\.[0-9]+\.[0-9]+")[^"\s]*\.[^"\s]+"'
)
# 2. Custom `<digit><vendor-tag>` kernel ABI segment inside JSON `"os_kernel[_version]"`.
JSON_VENDOR_KERNEL_RE: Final[re.Pattern[str]] = re.compile(
    r'"os_kernel(?:_version)?"\s*:\s*"[^"]*\b\d+\.\d+(?:\.\d+)?-\d+[a-z][a-z0-9]*-[^"]*"'
)
# 3. Physical Apple device UDID (`0000xxxx-xxxxxxxxxxxxxxxx`) or 14-char factory USB serial.
DEVICE_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"(\b0000[0-9]{4}-[0-9A-F]{16}\b|\b[0-9]{4}[0-9A-Z]FD[A-Z0-9]{7}\b)"
)
# 4. Internal corporate multi-label FQDNs (`<host>[.<site>].corp.<org>.<tld>`), excluding RFC/test suffixes.
CORP_FQDN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:[a-z0-9-]+\.)+corp\.(?!example\b|internal\b|invalid\b|test\b|local\b)[a-z0-9-]+\.[a-z]{2,}\b",
    re.IGNORECASE,
)

# 5. npm lockfile tarballs resolved through anything but the public registry: a private mirror
#    leaks its hostname and makes `npm ci` fail for everyone outside that network.
NPM_LOCKFILE_NAME: Final[str] = "package-lock.json"
NPM_PUBLIC_REGISTRY: Final[str] = "https://registry.npmjs.org/"
NPM_RESOLVED_URL_RE: Final[re.Pattern[str]] = re.compile(r'"resolved"\s*:\s*"(\w[\w+.-]*://[^"]*)"')

SCANNED_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {
        ".rs",
        ".dart",
        ".sh",
        ".py",
        ".toml",
        ".yml",
        ".yaml",
        ".md",
        ".wgsl",
        ".ts",
        ".js",
        ".json",
    }
)
PATH_EXCLUDED_FILES: Final[frozenset[str]] = frozenset(
    {
        "TODO.md",
        "TODOs.md",
        "AGENTS.md",
        "LOOP.md",
        "scripts/check_no_abs_paths.sh",
        "scripts/check_no_abs_paths.py",
        "scripts/tests/test_check_no_abs_paths.py",
        "flutter_export_environment.sh",
    }
)
DEVICE_ID_EXCLUDED_FILES: Final[frozenset[str]] = frozenset(
    {
        "scripts/check_no_abs_paths.py",
        "scripts/tests/test_check_no_abs_paths.py",
    }
)
JUSTFILE_NAME: Final[str] = "justfile"


def scan_text_violations(
    rel_str: str,
    text: str,
    *,
    check_paths_and_secrets: bool = True,
) -> tuple[list[str], list[str], list[str]]:
    """Return `(path_hits, secret_hits, provenance_hits)` for a single UTF-8 file."""
    suffix = Path(rel_str).suffix
    is_doc = rel_str.startswith("docs/") or suffix == ".md"
    is_json = suffix == ".json"
    is_test_path = rel_str.startswith("tests/") or "/tests/" in rel_str
    may_have_device_id = "0000" in text or "FD" in text
    may_have_corp_fqdn = ".corp." in text.lower()
    may_have_json_prov = is_json and ("host_machine" in text or "os_kernel" in text)

    is_npm_lockfile = Path(rel_str).name == NPM_LOCKFILE_NAME

    path_hits: list[str] = []
    secret_hits: list[str] = []
    provenance_hits: list[str] = []

    for idx, line in enumerate(text.splitlines(), start=1):
        if check_paths_and_secrets:
            if FORBIDDEN_PATH_RE.search(line) or (not is_doc and CODE_ONLY_PATH_RE.search(line)):
                path_hits.append(f"{idx}:{line}")
            if not is_test_path and SECRET_RE.search(line):
                secret_hits.append(f"{idx}:{line}")
            if may_have_json_prov and (
                JSON_FQDN_HOST_RE.search(line) or JSON_VENDOR_KERNEL_RE.search(line)
            ):
                provenance_hits.append(f"{idx}:{line}")
        if (may_have_device_id and DEVICE_ID_RE.search(line)) or (
            may_have_corp_fqdn and CORP_FQDN_RE.search(line)
        ):
            provenance_hits.append(f"{idx}:{line}")
        if is_npm_lockfile and (resolved := NPM_RESOLVED_URL_RE.search(line)):
            if not resolved.group(1).startswith(NPM_PUBLIC_REGISTRY):
                provenance_hits.append(f"{idx}:{line}")

    return path_hits, secret_hits, provenance_hits


def check_repository(root: Path) -> int:
    """Scan all tracked text files under `root` and return process exit code (`0` or `1`)."""
    print("Checking for absolute paths and repository hygiene...")
    failed = False

    for p in repo_files(root):
        rel_str = p.relative_to(root).as_posix()
        if rel_str in DEVICE_ID_EXCLUDED_FILES:
            continue
        if p.suffix not in SCANNED_EXTENSIONS and p.name != JUSTFILE_NAME:
            continue
        is_dart_test = p.suffix == ".dart" and (
            rel_str.startswith("app/test/") or rel_str.startswith("app/integration_test/")
        )
        check_paths = (
            rel_str not in PATH_EXCLUDED_FILES
            and p.name not in PATH_EXCLUDED_FILES
            and not is_dart_test
        )
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        path_hits, secret_hits, provenance_hits = scan_text_violations(
            rel_str,
            text,
            check_paths_and_secrets=check_paths,
        )
        if path_hits:
            print(f"FAIL: Absolute path found in {rel_str}:")
            for hit in path_hits:
                print(hit)
            failed = True
        if secret_hits:
            print(f"FAIL: Possible secret found in {rel_str}:")
            for hit in secret_hits:
                print(hit)
            failed = True
        if provenance_hits:
            print(f"FAIL: Unsanitized host/kernel/device identifier found in {rel_str}:")
            for hit in provenance_hits:
                print(hit)
            failed = True

    readme_path = root / "README.md"
    if readme_path.is_file():
        readme_text = readme_path.read_text(encoding="utf-8", errors="replace")
        notice_match = re.search(r"\[NOTICE\]\(([^)]+)\)", readme_text)
        if notice_match is not None:
            notice_target = root / notice_match.group(1)
            if not notice_target.is_file():
                print(f"FAIL: README NOTICE link target missing: {notice_target}")
                failed = True

    if failed:
        print("ERROR: Absolute paths, secret, or provenance hygiene violations found.")
        return 1

    print("OK")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    return check_repository(Path(__file__).resolve().parent.parent)


if __name__ == "__main__":
    sys.exit(main())
