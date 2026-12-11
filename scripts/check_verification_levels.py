#!/usr/bin/env python3
"""Check verification levels for integration tests and TODO closure evidence.

Enforces docs/design/llama_cpp_parity_ecosystem.md §9:
1. Every integration test file in `tests/*.rs` and `crates/*/tests/*.rs` carries a
   `// verification-level: V<n>` header (levels V0-V8).
2. Every item in `L140`–`L145` marked `[x]` in `TODO.md` has at least one associated
   V5 (Entry-point e2e) or V6 (Protocol replay) test.
3. Supports `--self-test` to verify that an `[x]` item with only V0 tests fails,
   and Gate R (accepting V0 fails the self-test).
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

VALID_V_LEVELS = {f"V{i}" for i in range(9)}
VALID_LEVEL_PATTERN = re.compile(r"^\s*//\s*verification-level:\s*(V[0-8])\b", re.IGNORECASE)

# Pattern to extract TODO items like `- [x] **L143.A.1**: ...`
TODO_ITEM_PATTERN = re.compile(
    r"^\s*-\s*\[([ xX/])\]\s*\*\*(L14[0-5]\.[A-Z]\.\d+)\*\*:\s*(.*)$"
)

# Extract test references from item description: e.g. `test_...` or `--test <test_name>`
TEST_REF_PATTERN = re.compile(
    r"\b(?:--test\s+)?(test_[a-zA-Z0-9_]+)\b"
)


def find_integration_test_files(repo_root: Path) -> List[Path]:
    """Find all top-level integration test files in tests/*.rs and crates/*/tests/*.rs."""
    test_files: List[Path] = []
    patterns = [
        str(repo_root / "tests" / "*.rs"),
        str(repo_root / "crates" / "*" / "tests" / "*.rs"),
    ]
    for pattern in patterns:
        for p_str in glob.glob(pattern):
            p = Path(p_str)
            if p.is_file() and p.name != "mod.rs":
                test_files.append(p)
    return sorted(test_files)


def extract_verification_level(file_path: Path) -> Optional[str]:
    """Extract `V<n>` from the first 20 lines of a test file."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for _ in range(25):
                line = f.readline()
                if not line:
                    break
                m = VALID_LEVEL_PATTERN.search(line)
                if m:
                    return m.group(1).upper()
    except Exception:
        return None
    return None


def parse_todo_items(todo_path: Path) -> List[Tuple[str, str, str, str]]:
    """Parse TODO items returning (status, item_id, description, full_text)."""
    items = []
    if not todo_path.is_file():
        return items
    with open(todo_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = TODO_ITEM_PATTERN.match(line)
            if m:
                status, item_id, desc = m.group(1), m.group(2), m.group(3)
                items.append((status, item_id, desc, line))
    return items


def build_test_map(repo_root: Path) -> Dict[str, Tuple[Path, Optional[str]]]:
    """Map test stem / name to (path, v_level)."""
    test_map = {}
    for p in find_integration_test_files(repo_root):
        v_level = extract_verification_level(p)
        test_stem = p.stem
        test_map[test_stem] = (p, v_level)
    return test_map


def check_verification_levels(
    repo_root: Path,
    todo_path: Optional[Path] = None,
    allow_v0_as_sufficient: bool = False,
) -> Tuple[bool, List[str]]:
    """Run verification checks on the repo or custom paths."""
    errors = []
    test_map = build_test_map(repo_root)

    # 1. Check all integration test files have a valid verification-level header
    unannotated = []
    for test_stem, (p, v_level) in test_map.items():
        if not v_level or v_level not in VALID_V_LEVELS:
            rel = p.relative_to(repo_root)
            unannotated.append(f"{rel}: missing valid '// verification-level: V<0-8>' header")

    if unannotated:
        errors.append(f"Found {len(unannotated)} integration test file(s) without verification-level header:\n  " +
                      "\n  ".join(unannotated[:10]))

    # 2. Check TODO items L140-L145 marked [x] have at least one V5 or V6 test
    actual_todo_path = todo_path if todo_path else repo_root / "TODO.md"
    todo_items = parse_todo_items(actual_todo_path)

    for status, item_id, desc, _ in todo_items:
        if status.lower() != "x":
            continue
        # Find referenced tests
        test_refs = set(TEST_REF_PATTERN.findall(desc))
        
        # Also check if any test filename contains the item_id lowercased (e.g. test_l143_...)
        item_prefix = item_id.lower().replace(".", "_")
        for test_stem in test_map:
            if item_prefix in test_stem.lower():
                test_refs.add(test_stem)

        levels_found: Set[str] = set()
        for ref in test_refs:
            if ref in test_map and test_map[ref][1]:
                levels_found.add(test_map[ref][1])

        # Verification rule: must have at least one V5 or V6 test (or V2 for L142 kernel parity track per §9)
        qualifying = {"V5", "V6"}
        if item_id.startswith("L142."):
            qualifying.add("V2")
        if allow_v0_as_sufficient:
            qualifying.add("V0")

        has_qualifying = any(lvl in qualifying for lvl in levels_found)
        if not has_qualifying:
            errors.append(
                f"TODO item {item_id} marked [x] lacks required V5/V6 test closure evidence. "
                f"Found tests: {sorted(test_refs)}, levels: {sorted(levels_found)}"
            )

    return (len(errors) == 0, errors)


def run_self_test() -> int:
    """Run self-test testing expected failure on V0-only item, and Gate R."""
    print("=== Running check_verification_levels.py self-test ===")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        # Create a mock crate structure with tests
        test_dir = tmp_path / "crates" / "flm-test" / "tests"
        test_dir.mkdir(parents=True)
        v0_test = test_dir / "test_l143_v0_fixture.rs"
        v0_test.write_text("// verification-level: V0\n#[test]\nfn test_dummy() {}\n")

        # Create mock TODO.md with [x] on an item with only V0 test
        mock_todo = tmp_path / "TODO.md"
        mock_todo.write_text(
            "- [x] **L143.A.1**: Implemented something. `cargo test --test test_l143_v0_fixture` passed.\n"
        )

        # 1. Standard check must FAIL (V0 is not V5/V6)
        passed, errors = check_verification_levels(tmp_path, mock_todo, allow_v0_as_sufficient=False)
        if passed:
            print("FAILED: Self-test expected check to fail for V0-only [x] item, but it passed!")
            return 1
        print("  ✓ Correctly rejected [x] item with only V0 test")

        # 2. Gate R test: if V0 were accepted as sufficient, the check would pass.
        # The self-test verifies that accepting V0 triggers the failure of the strict self-test rule.
        passed_v0, _ = check_verification_levels(tmp_path, mock_todo, allow_v0_as_sufficient=True)
        if not passed_v0:
            print("FAILED: Self-test Gate R verification failed (V0 bypass mode did not accept V0)!")
            return 1
        print("  ✓ Gate R verified: accepting V0 alters outcome from fail to pass")

    print("=== Self-test PASSED ===")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run internal self-test suite")
    parser.add_argument("--todo", type=Path, default=None, help="Path to custom TODO.md file")
    parser.add_argument("--gate-r-accept-v0", action="store_true", help="Gate R: accept V0 as sufficient")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    passed, errors = check_verification_levels(
        REPO_ROOT,
        todo_path=args.todo,
        allow_v0_as_sufficient=args.gate_r_accept_v0,
    )

    if not passed:
        print("=== Verification level check FAILED ===", file=sys.stderr)
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print("=== Verification level check PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
