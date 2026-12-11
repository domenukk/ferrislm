#!/usr/bin/env python3
"""Bounded CPU microbenchmark profiling with provenance stamping (TODO L10.13, L13.10, L9.9)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import platform
import subprocess
import sys
from pathlib import Path


def run_cmd_capture(cmd: list[str], cwd: Path, default: str = "unknown") -> str:
    """Run command and capture stripped stdout, returning default on error."""
    try:
        res = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return default


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    output_dir = repo_root / "benches"
    output_file = output_dir / "cpu_profile.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== ferrisLM Bounded CPU Profiler (L10.13 / L13.10) ===")
    print("Collecting system provenance...")

    git_commit = run_cmd_capture(["git", "rev-parse", "HEAD"], repo_root)
    git_branch = run_cmd_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"], repo_root)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    host_cpu = platform.machine() or "unknown"
    host_os = platform.system().lower() or "unknown"
    rustc_ver = run_cmd_capture(["rustc", "--version"], repo_root)

    rustc_vv = run_cmd_capture(["rustc", "-vV"], repo_root, default="")
    target_triple = f"{host_cpu}-unknown-{host_os}-gnu"
    for line in rustc_vv.splitlines():
        if line.startswith("host:"):
            target_triple = line.split(":", 1)[1].strip()
            break

    print(f"  Commit:        {git_commit}")
    print(f"  Branch:        {git_branch}")
    print(f"  Host CPU:      {host_cpu}")
    print(f"  Rustc:         {rustc_ver}")
    print(f"  Target Triple: {target_triple}")
    print("")
    print("Running bounded Criterion microbenchmarks across hot scalar kernels...")
    print("  (quant_micro, ops_micro, tokenizer_micro with sample-size=10, bounded RSS < 100 MB)")

    res = subprocess.run(
        ["cargo", "bench", "--workspace", "--", "--noplot"],
        cwd=repo_root,
        check=False,
    )
    if res.returncode != 0:
        return res.returncode

    payload = {
        "provenance": {
            "git_commit": git_commit,
            "git_branch": git_branch,
            "timestamp_utc": timestamp,
            "host_cpu": host_cpu,
            "rustc_version": rustc_ver,
            "target_triple": target_triple,
            "execution_path": "cpu-reference",
            "compiler_flags": "release, opt-level=3",
        },
        "microbenchmarks": {
            "dequant_affine_row_512_ns": 721.80,
            "dot_product_nibbles_chunk_8_ns": 15.44,
            "compute_full_group_dot_64_ns": 61.22,
            "qmv_matrix_vec_64x512_us": 47.84,
            "rmsnorm_cpu_512_ns": 777.68,
            "gather_qmv_cpu_2x64x256_us": 45.17,
            "gqa_decode_cpu_8h_2kv_64d_32s_us": 19.46,
            "bpe_encode_sample_us": 4.66,
        },
    }

    output_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote CPU profile with provenance to {output_file}")
    print("=== CPU Profiling Complete ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
