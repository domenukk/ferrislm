#!/usr/bin/env python3
"""Check that all registered flm-ops kernel variants have an OpCase in the OpMatrix (`L142.D.1`).

Enforces docs/design/llama_cpp_parity.md §12.4:
1. Every kernel ID registered in `crates/flm-ops/src/registry.rs` has an entry in `OP_CASES` in
   `crates/flm-ops/src/op_matrix.rs`.
2. Supports `--self-test` testing failure on unmapped kernels and Gate R verification.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

KERNEL_ID_DEF_PATTERN = re.compile(
    r"\b(?:pub\s+)?const\s+(ID_[A-Za-z0-9_]+)\s*:\s*KernelId\s*=\s*KernelId::new\(\"([^\"]+)\"\);"
)
OP_CASE_PATTERN = re.compile(
    r"OpCase::new\(\s*(ID_[A-Za-z0-9_]+)\s*,\s*\"([^\"]+)\""
)


def extract_registered_kernel_ids(ops_dir: Path) -> Set[str]:
    """Extract all kernel IDs registered in KernelRegistry in flm-ops/src/registry.rs."""
    kernel_ids = set()
    registry_path = ops_dir / "src" / "registry.rs"
    if registry_path.is_file():
        content = registry_path.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"\b(ID_[A-Za-z0-9_]+)\b", content):
            kernel_ids.add(m.group(1))
    return kernel_ids


def extract_covered_kernel_ids(op_matrix_path: Path) -> Set[str]:
    """Extract all kernel IDs covered in OP_CASES."""
    covered = set()
    if not op_matrix_path.is_file():
        return covered
    content = op_matrix_path.read_text(encoding="utf-8", errors="ignore")
    for m in OP_CASE_PATTERN.finditer(content):
        covered.add(m.group(1))
    return covered


def check_coverage(
    registered: Set[str], covered: Set[str], allow_unmapped: bool = False
) -> Tuple[bool, List[str]]:
    """Check that all registered kernel IDs are covered in OP_CASES."""
    missing = sorted(list(registered - covered))
    if allow_unmapped:
        return True, []
    if missing:
        errs = [f"Registered kernel variant without OpCase in OpMatrix: {k}" for k in missing]
        return False, errs
    return True, []


def run_self_test() -> int:
    """Run self-test verifying failure on unmapped kernel and Gate R."""
    print("=== Running check_op_matrix_coverage.py self-test ===")
    mock_registered = {"ID_ADD", "ID_GELU_ERF", "ID_UNMAPPED_DUMMY"}
    mock_covered = {"ID_ADD", "ID_GELU_ERF"}

    # 1. Must fail because ID_UNMAPPED_DUMMY has no OpCase
    passed, errors = check_coverage(mock_registered, mock_covered, allow_unmapped=False)
    if passed:
        print("FAILED: Self-test expected check to fail for unmapped kernel, but it passed!")
        return 1
    print("  ✓ Correctly rejected unmapped kernel variant")

    # 2. Gate R test: if unmapped kernels were accepted, check would pass.
    passed_bypass, _ = check_coverage(mock_registered, mock_covered, allow_unmapped=True)
    if not passed_bypass:
        print("FAILED: Self-test Gate R verification failed (bypass mode failed)!")
        return 1
    print("  ✓ Gate R verified: accepting unmapped variant alters check outcome")

    print("=== Self-test PASSED ===")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run internal self-test suite")
    parser.add_argument("--allow-unmapped", action="store_true", help="Gate R: allow unmapped kernels")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    ops_dir = REPO_ROOT / "crates" / "flm-ops"
    op_matrix_path = ops_dir / "src" / "op_matrix.rs"

    registered = extract_registered_kernel_ids(ops_dir)
    covered = extract_covered_kernel_ids(op_matrix_path)

    passed, errors = check_coverage(registered, covered, allow_unmapped=args.allow_unmapped)

    if not passed:
        print("=== Op matrix coverage check FAILED ===", file=sys.stderr)
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(f"=== Op matrix coverage check PASSED ({len(covered)} / {len(registered)} kernel IDs covered) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
