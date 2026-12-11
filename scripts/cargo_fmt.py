#!/usr/bin/env python3
"""Cross-platform `cargo fmt` runner that batches workspace packages so Windows
`CreateProcessW` (32,767-char command-line limit, `os error 206`) never overflows
when formatting all 800+ workspace targets.
"""

from __future__ import annotations

import concurrent.futures
import json
import shutil
import subprocess
import sys

# Keep each rustfmt command line well below the 32,767-char Win32 CreateProcessW ceiling.
MAX_BATCH_CMDLINE_CHARS = 18_000


def resolve_toolchain_args() -> list[str]:
    """Use `+nightly` when available and working, otherwise fall back to default `cargo fmt`."""
    if shutil.which("rustup") is not None:
        probe = subprocess.run(
            ["cargo", "+nightly", "fmt", "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if probe.returncode == 0:
            return ["+nightly"]
    return []


def load_workspace_package_batches() -> list[list[str]]:
    raw = subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version=1"],
        text=True,
    )
    meta = json.loads(raw)
    batches: list[list[str]] = []
    current_batch: list[str] = []
    current_chars = 0

    for pkg in meta.get("packages", []):
        name = pkg["name"]
        pkg_chars = sum(len(t.get("src_path", "")) + 4 for t in pkg.get("targets", []))
        if current_batch and current_chars + pkg_chars > MAX_BATCH_CMDLINE_CHARS:
            batches.append(current_batch)
            current_batch = [name]
            current_chars = pkg_chars
        else:
            current_batch.append(name)
            current_chars += pkg_chars

    if current_batch:
        batches.append(current_batch)
    return batches


def format_batch(
    idx: int,
    batch: list[str],
    toolchain: list[str],
    extra_args: list[str],
    total: int,
) -> subprocess.CompletedProcess[str]:
    cmd = ["cargo", *toolchain, "fmt"]
    for pkg in batch:
        cmd.extend(["-p", pkg])
    cmd.extend(extra_args)
    if "--check" not in extra_args:
        print(f"[{idx + 1}/{total}] Formatting {len(batch)} packages...", flush=True)
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def main() -> int:
    extra_args = sys.argv[1:]
    toolchain = resolve_toolchain_args()
    batches = load_workspace_package_batches()

    max_workers = min(4, len(batches)) if batches else 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(format_batch, i, batch, toolchain, extra_args, len(batches))
            for i, batch in enumerate(batches)
        ]
        for f in futures:
            res = f.result()
            if res.returncode != 0:
                if res.stdout:
                    sys.stdout.write(res.stdout)
                if res.stderr:
                    sys.stderr.write(res.stderr)
                return res.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
