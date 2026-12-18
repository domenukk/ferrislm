#!/usr/bin/env python3
"""Disk-bounded Cargo test runner for CI (prevents ENOSPC across large integration-test suites).

Compiles and runs Rust workspace tests crate-by-crate (and in fixed-size integration-test
batches when requested), capturing each `profile.test` artifact path emitted by Cargo's JSON
message stream and removing the linked test binaries immediately after each batch finishes.
Shared `.rlib` / `.rmeta` / proc-macro dependency artifacts remain untouched for `rust-cache`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True

DEFAULT_TEST_THREADS = 2
DEFAULT_BATCH_SIZE = 16
LAVAPIPE_ICD_CANDIDATES: tuple[str, ...] = (
    "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
    "/usr/share/vulkan/icd.d/lvp_icd.json",
    "/usr/share/vulkan/icd.d/lvp_icd.aarch64.json",
)
LAVAPIPE_ICD_GLOB = "/usr/share/vulkan/icd.d/lvp_icd*.json"
PRUNE_COMPANION_SUFFIXES: tuple[str, ...] = (".d", ".pdb")
PROTECTED_ARTIFACT_SUFFIXES: frozenset[str] = frozenset(
    {".rlib", ".rmeta", ".so", ".dylib", ".dll", ".a", ".lib"}
)
BYTES_PER_MIB = 1024 * 1024


@dataclass(frozen=True)
class PackageTargets:
    """Testable Cargo targets for a single workspace package."""

    name: str
    has_lib: bool
    bins: tuple[str, ...]
    tests: tuple[str, ...]

    def weight(self, mode: str) -> int:
        """Approximate link cost used to balance deterministic CI shards."""
        base = (1 if self.has_lib else 0) + len(self.bins)
        if mode == "lib-bins":
            return max(1, base)
        if mode == "tests":
            return max(1, len(self.tests))
        if mode == "doc":
            return 1 if self.has_lib else 0
        return max(1, base + len(self.tests))


@dataclass(frozen=True)
class TestBatch:
    """One `cargo test` invocation covering a bounded subset of a package's targets."""

    package: str
    cargo_args: tuple[str, ...]
    label: str


def parse_shard(raw: str) -> tuple[int, int]:
    """Parse a 1-indexed `K/N` shard selector."""
    parts = raw.split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --shard '{raw}': expected 1-indexed K/N (e.g. 1/3)")
    index = int(parts[0])
    total = int(parts[1])
    if total < 1 or index < 1 or index > total:
        raise ValueError(f"Invalid --shard '{raw}': require 1 <= K <= N and N >= 1")
    return index, total


def resolve_lavapipe_icd(env: dict[str, str], candidates: tuple[str, ...] = LAVAPIPE_ICD_CANDIDATES) -> str:
    """Resolve an existing Mesa Lavapipe Vulkan ICD JSON manifest path or fail loudly."""
    configured = env.get("VK_ICD_FILENAMES", "").strip()
    if configured and Path(configured).is_file():
        return configured
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    globbed = sorted(p for p in glob.glob(LAVAPIPE_ICD_GLOB) if Path(p).is_file())
    if globbed:
        return globbed[0]
    raise FileNotFoundError(
        "Mesa Lavapipe Vulkan ICD manifest not found under /usr/share/vulkan/icd.d/ "
        f"(checked {', '.join(candidates)}). Install `mesa-vulkan-drivers`."
    )


def parse_workspace_targets(metadata: dict[str, object]) -> dict[str, PackageTargets]:
    """Extract testable lib, bin, and integration-test targets from `cargo metadata --no-deps`."""
    raw_packages = metadata.get("packages")
    if not isinstance(raw_packages, list):
        raise ValueError("cargo metadata output missing 'packages' list")
    result: dict[str, PackageTargets] = {}
    for entry in raw_packages:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", ""))
        if not name:
            continue
        has_lib = False
        bins: list[str] = []
        tests: list[str] = []
        raw_targets = entry.get("targets", [])
        if not isinstance(raw_targets, list):
            continue
        for target in raw_targets:
            if not isinstance(target, dict):
                continue
            if not target.get("test", True):
                continue
            if target.get("required-features"):
                continue
            kinds = target.get("kind", [])
            if not isinstance(kinds, list):
                continue
            tname = str(target.get("name", ""))
            if any(k in ("lib", "rlib", "cdylib", "staticlib", "proc-macro") for k in kinds):
                has_lib = True
            elif "bin" in kinds and tname:
                bins.append(tname)
            elif "test" in kinds and tname:
                tests.append(tname)
        result[name] = PackageTargets(
            name=name,
            has_lib=has_lib,
            bins=tuple(sorted(bins)),
            tests=tuple(sorted(tests)),
        )
    return result


def select_shard(packages: list[PackageTargets], mode: str, shard_index: int, shard_total: int) -> list[PackageTargets]:
    """Assign packages deterministically across `shard_total` buckets using greedy LPT balancing."""
    if shard_total == 1:
        return list(packages)
    buckets: list[list[PackageTargets]] = [[] for _ in range(shard_total)]
    loads: list[int] = [0 for _ in range(shard_total)]
    ordered = sorted(packages, key=lambda p: (-p.weight(mode), p.name))
    for pkg in ordered:
        lightest = min(range(shard_total), key=lambda idx: (loads[idx], idx))
        buckets[lightest].append(pkg)
        loads[lightest] += pkg.weight(mode)
    return sorted(buckets[shard_index - 1], key=lambda p: p.name)


def build_batches(packages: list[PackageTargets], mode: str, batch_size: int) -> list[TestBatch]:
    """Plan disk-bounded `cargo test` batches for the selected packages and target mode."""
    if batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {batch_size}")
    batches: list[TestBatch] = []
    for pkg in packages:
        if mode == "doc":
            if pkg.has_lib:
                batches.append(TestBatch(pkg.name, ("-p", pkg.name, "--doc"), f"{pkg.name} [doc]"))
            continue
        if mode in ("lib-bins", "all"):
            unit_args: list[str] = ["-p", pkg.name]
            parts: list[str] = []
            if pkg.has_lib:
                unit_args.append("--lib")
                parts.append("lib")
            if pkg.bins:
                unit_args.append("--bins")
                parts.append(f"{len(pkg.bins)} bin(s)")
            if parts:
                batches.append(TestBatch(pkg.name, tuple(unit_args), f"{pkg.name} [{' + '.join(parts)}]"))
        if mode in ("tests", "all") and pkg.tests:
            total_chunks = (len(pkg.tests) + batch_size - 1) // batch_size
            for chunk_idx, start in enumerate(range(0, len(pkg.tests), batch_size), 1):
                chunk = pkg.tests[start : start + batch_size]
                test_args: list[str] = ["-p", pkg.name]
                for test_name in chunk:
                    test_args.extend(["--test", test_name])
                batches.append(
                    TestBatch(
                        pkg.name,
                        tuple(test_args),
                        f"{pkg.name} [tests {chunk_idx}/{total_chunks}: {len(chunk)} bin(s)]",
                    )
                )
    return batches


def extract_test_executables(json_lines: str) -> list[Path]:
    """Return unique compiled `profile.test` executable paths from Cargo JSON messages."""
    found: list[Path] = []
    seen: set[str] = set()
    for line in json_lines.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            msg = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if msg.get("reason") != "compiler-artifact":
            continue
        profile = msg.get("profile")
        if not isinstance(profile, dict) or not profile.get("test"):
            continue
        raw_exe = msg.get("executable")
        if not isinstance(raw_exe, str) or not raw_exe or raw_exe in seen:
            continue
        path = Path(raw_exe)
        if path.suffix.lower() in PROTECTED_ARTIFACT_SUFFIXES:
            continue
        seen.add(raw_exe)
        found.append(path)
    return found


def prune_test_executables(executables: list[Path]) -> tuple[int, int]:
    """Delete linked test executables and companion `.d`/`.pdb` files, returning `(count, bytes)`."""
    removed_files = 0
    reclaimed_bytes = 0
    for exe in executables:
        candidates = [exe]
        for suffix in PRUNE_COMPANION_SUFFIXES:
            candidates.append(exe.with_suffix(suffix))
        for candidate in candidates:
            if not candidate.is_file():
                continue
            try:
                size = candidate.stat().st_size
                candidate.unlink()
                removed_files += 1
                reclaimed_bytes += size
            except OSError as err:
                print(f"WARNING: failed to prune {candidate}: {err}", file=sys.stderr)
    return removed_files, reclaimed_bytes


def _load_workspace_metadata(repo_root: Path, locked: bool, env: dict[str, str]) -> dict[str, object]:
    cmd = ["cargo", "metadata", "--no-deps", "--format-version", "1"]
    if locked:
        cmd.append("--locked")
    proc = subprocess.run(cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"cargo metadata failed (rc={proc.returncode}):\n{proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    if not isinstance(data, dict):
        raise RuntimeError("cargo metadata did not return a JSON object")
    return data


def _wrap_linker(cmd: list[str], use_mold: bool) -> list[str]:
    if use_mold and sys.platform.startswith("linux") and shutil.which("mold"):
        return ["mold", "-run", *cmd]
    return cmd


def _run_batch(
    batch: TestBatch,
    repo_root: Path,
    env: dict[str, str],
    *,
    locked: bool,
    test_threads: int,
    extra_test_args: list[str],
    prune: bool,
    use_mold: bool,
) -> tuple[int, int]:
    base_cmd = ["cargo", "test"]
    if locked:
        base_cmd.append("--locked")
    base_cmd.extend(batch.cargo_args)

    is_doc = "--doc" in batch.cargo_args
    executables: list[Path] = []
    if prune and not is_doc:
        compile_cmd = _wrap_linker(
            [*base_cmd, "--no-run", "--message-format=json-render-diagnostics"],
            use_mold,
        )
        print(f"==> [compile] {batch.label}", flush=True)
        compile_proc = subprocess.run(
            compile_cmd,
            cwd=repo_root,
            env=env,
            stdout=subprocess.PIPE,
            text=True,
            check=False,
        )
        executables = extract_test_executables(compile_proc.stdout)
        if compile_proc.returncode != 0:
            prune_test_executables(executables)
            raise RuntimeError(f"Compile failed for {batch.label} (rc={compile_proc.returncode})")

    run_cmd = [*base_cmd, "--", f"--test-threads={test_threads}", *extra_test_args]
    if is_doc:
        run_cmd = _wrap_linker(run_cmd, use_mold)
    print(f"==> [test]    {batch.label}", flush=True)
    try:
        run_proc = subprocess.run(run_cmd, cwd=repo_root, env=env, check=False)
        if run_proc.returncode != 0:
            raise RuntimeError(f"Tests failed for {batch.label} (rc={run_proc.returncode})")
    finally:
        if prune and executables:
            removed, reclaimed = prune_test_executables(executables)
            if removed > 0:
                print(
                    f"    pruned {removed} test artifact(s), reclaimed {reclaimed / BYTES_PER_MIB:.1f} MiB",
                    flush=True,
                )
        else:
            removed, reclaimed = 0, 0
    return removed, reclaimed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Cargo tests crate-by-crate / in bounded batches and prune linked test executables."
    )
    parser.add_argument("--workspace", action="store_true", help="Select all workspace packages.")
    parser.add_argument(
        "--packages",
        "-p",
        nargs="+",
        action="extend",
        default=[],
        help="Explicit package name(s) to test.",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        action="extend",
        default=[],
        help="Package name(s) to exclude.",
    )
    parser.add_argument(
        "--targets",
        choices=("lib-bins", "tests", "all", "doc"),
        default="lib-bins",
        help="Target subset to compile and execute (default: lib-bins).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Max integration-test binaries linked per batch (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--test-threads",
        type=int,
        default=DEFAULT_TEST_THREADS,
        help=f"Value passed to libtest --test-threads (default: {DEFAULT_TEST_THREADS}).",
    )
    parser.add_argument("--locked", action="store_true", help="Pass --locked to Cargo.")
    parser.add_argument(
        "--no-prune",
        action="store_true",
        help="Keep linked test executables after each batch.",
    )
    parser.add_argument(
        "--use-mold",
        action="store_true",
        help="Wrap link invocations with `mold -run` on Linux when installed (preserves RUSTFLAGS).",
    )
    parser.add_argument(
        "--auto-lavapipe-icd",
        action="store_true",
        help="Locate and export VK_ICD_FILENAMES for Mesa Lavapipe before running tests.",
    )
    parser.add_argument(
        "--shard",
        default="1/1",
        help="Deterministic 1-indexed shard selector K/N (default: 1/1).",
    )
    parser.add_argument(
        "--extra-test-arg",
        action="append",
        default=[],
        help="Additional argument passed to the test harness after `--` (repeatable).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned batches without invoking `cargo test`.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.workspace and not args.packages:
        print("ERROR: specify --workspace or at least one --packages entry.", file=sys.stderr)
        return 2
    if args.test_threads < 1:
        print(f"ERROR: --test-threads must be >= 1, got {args.test_threads}", file=sys.stderr)
        return 2
    try:
        shard_idx, shard_total = parse_shard(args.shard)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2

    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env.setdefault("CARGO_PROFILE_DEV_DEBUG", "0")
    env.setdefault("CARGO_PROFILE_TEST_DEBUG", "0")
    env.setdefault("CARGO_INCREMENTAL", "0")
    # Unoptimized `clap` derive parsing in `flm-cli --bin flm` exceeds libtest's 2 MiB default
    # worker-thread stack; match the 8 MiB main-thread stack configured in `.cargo/config.toml`.
    env.setdefault("RUST_MIN_STACK", "8388608")

    if args.auto_lavapipe_icd:
        try:
            icd_path = resolve_lavapipe_icd(env)
        except FileNotFoundError as err:
            print(f"ERROR: {err}", file=sys.stderr)
            return 1
        env["VK_ICD_FILENAMES"] = icd_path
        print(f"Using Mesa Lavapipe Vulkan ICD: {icd_path}", flush=True)

    try:
        metadata = _load_workspace_metadata(repo_root, args.locked, env)
        all_targets = parse_workspace_targets(metadata)
    except (RuntimeError, ValueError, json.JSONDecodeError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    excluded = set(args.exclude)
    if args.workspace:
        selected_names = sorted(name for name in all_targets if name not in excluded)
    else:
        missing = [name for name in args.packages if name not in all_targets]
        if missing:
            print(f"ERROR: unknown workspace package(s): {', '.join(missing)}", file=sys.stderr)
            return 2
        seen: set[str] = set()
        selected_names = []
        for name in args.packages:
            if name not in excluded and name not in seen:
                seen.add(name)
                selected_names.append(name)

    selected = [all_targets[name] for name in selected_names]
    sharded = select_shard(selected, args.targets, shard_idx, shard_total)
    try:
        batches = build_batches(sharded, args.targets, args.batch_size)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2

    print(
        f"Planned {len(batches)} batch(es) across {len(sharded)} package(s) "
        f"(mode={args.targets}, shard={shard_idx}/{shard_total}, prune={not args.no_prune})",
        flush=True,
    )
    if args.dry_run:
        for batch in batches:
            print(f"  cargo test {' '.join(batch.cargo_args)} -- --test-threads={args.test_threads}")
        return 0

    total_removed = 0
    total_reclaimed = 0
    for batch in batches:
        try:
            removed, reclaimed = _run_batch(
                batch,
                repo_root,
                env,
                locked=args.locked,
                test_threads=args.test_threads,
                extra_test_args=args.extra_test_arg,
                prune=not args.no_prune,
                use_mold=args.use_mold,
            )
            total_removed += removed
            total_reclaimed += reclaimed
        except RuntimeError as err:
            print(f"ERROR: {err}", file=sys.stderr)
            return 1

    if total_removed > 0:
        print(
            f"=== ALL {len(batches)} BATCH(ES) PASSED "
            f"(pruned {total_removed} artifact(s), reclaimed {total_reclaimed / BYTES_PER_MIB:.1f} MiB) ===",
            flush=True,
        )
    else:
        print(f"=== ALL {len(batches)} BATCH(ES) PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
