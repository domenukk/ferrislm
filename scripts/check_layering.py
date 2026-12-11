#!/usr/bin/env python3
"""Enforce the layering rules that keep the browser build reachable.

Three independent rules live here:

1. The no-GPU rule: GPU-free crates must not enable gpu-compute's `vulkan` feature.
2. No wasm32 dependency tree may contain `ash`, `rustix`, `errno` or `memmap2`, and the OPFS
   mock registry must stay unreachable from wasm32 release code.
3. The `vulkan::` source rule (`docs/design/browser_e2e.md` §3.3): only `crates/gpu-compute/`
   may name a `vulkan::` path; every other crate on the browser build path reaches the GPU
   through `ComputeDevice`.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from _repo_files import repo_files

GPU_FREE_CRATES = [
    "flm-common",
    "flm-safetensors",
    "flm-quant",
    "flm-tokenizer",
    "wgsl-tmpl",
    "gpu-compute-derive",
    "graph-device",
    "flm-agent",
    "flm-agy-bridge",
    "flm-config",
    "flm-get",
    "flm-web",
    "flm-cpu-kernels",
    "flm-audio",
]

# Top-level bridge crates that link flm-runtime (Vulkan/Lavapipe) on native targets
# but MUST remain independent of Vulkan (ash) when targeting Web (wasm32-unknown-unknown).
WASM_GPU_FREE_CRATES = [
    "flm-chat",
    "flm-ffi",
    "flm-serve",
    "flm-testkit",
]

EDGES = "normal,build"


def check_crate(root: Path, crate: str, target: str | None = None) -> bool:
    label = f"{crate} ({target})" if target else crate
    sys.stdout.write(f"Checking {label}... ")
    sys.stdout.flush()
    cmd = [
        "cargo",
        "tree",
        "-p",
        crate,
        "--edges",
        EDGES,
        "-e",
        "features",
        "--prefix",
        "none",
    ]
    if target:
        cmd.extend(["--target", target])
    res = subprocess.run(
        cmd,
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    has_vk = any(
        line.startswith('gpu-compute feature "vulkan"')
        for line in res.stdout.splitlines()
    )
    if has_vk:
        print("FAILED!")
        print(f'Error: {label} transitively enables gpu-compute feature "vulkan":')
        inv_cmd = [
            "cargo",
            "tree",
            "-p",
            crate,
            "--edges",
            EDGES,
            "-e",
            "features",
            "-i",
            "gpu-compute",
        ]
        if target:
            inv_cmd.extend(["--target", target])
        subprocess.run(
            inv_cmd,
            cwd=root,
            capture_output=False,
            text=True,
            check=False,
        )
        return False
    print("OK")
    return True




JUSTFILE_NAME = "justfile"
CHECK_WASM_RECIPE_PREFIX = "check-wasm:"
CRATE_FLAG = "-p"
GPU_BACKEND_CRATE = "gpu-compute"
CRATES_DIR = "crates"
SOURCE_DIR = "src"
RUST_SUFFIX = ".rs"
VULKAN_PATH_RE = re.compile(r"\bvulkan::")
NOLINT_WITH_REASON_RE = re.compile(r"//\s*NOLINT:\s*\S")


NATIVE_ONLY_GATE = '#[cfg(not(target_arch = "wasm32"))]'
NATIVE_OR_TEST_GATE = '#[cfg(any(test, not(target_arch = "wasm32")))]'
OFF_WASM_RELEASE_GATES = (NATIVE_ONLY_GATE, NATIVE_OR_TEST_GATE)
TEST_ONLY_GATES = ('#[cfg(test)]', '#[cfg(all(test, not(target_arch = "wasm32")))]')
ALLOWED_VULKAN_CFG_GATES = OFF_WASM_RELEASE_GATES + TEST_ONLY_GATES + (
    '#[cfg(feature = "vulkan")]',
    '#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]',
    '#[cfg(all(not(target_arch = "wasm32"), feature = "vulkan"))]',
)
STRING_LITERAL_RE = re.compile(r'"(?:[^"\\]|\\.)*"')
LINE_COMMENT_RE = re.compile(r"//.*$")
CHAR_BRACE_RE = re.compile(r"'[{}]'")


def _code_only(line: str) -> str:
    """Drop comments, string literals and brace char literals so brace counting is sound."""
    without_comment = LINE_COMMENT_RE.sub("", line)
    without_char = CHAR_BRACE_RE.sub("''", without_comment)
    return STRING_LITERAL_RE.sub('""', without_char)


def _item_region(lines: list[str], start: int) -> tuple[set[int], int]:
    """Line indices of the item starting at `start` (a cfg attribute or a `mod x {` line)."""
    region: set[int] = {start}
    depth = 0
    opened = False
    cursor = start
    while cursor < len(lines):
        code = _code_only(lines[cursor])
        region.add(cursor)
        depth += code.count("{") - code.count("}")
        if "{" in code:
            opened = True
        if opened and depth <= 0:
            break
        if not opened and cursor > start and code.rstrip().endswith((";", ",")):
            break
        cursor += 1
    return region, cursor


def _gated_lines(lines: list[str], gates: tuple[str, ...]) -> set[int]:
    """Line indices covered by items carrying one of `gates` as their cfg attribute."""
    covered: set[int] = set()
    index = 0
    while index < len(lines):
        if lines[index].strip() in gates:
            region, last = _item_region(lines, index)
            covered |= region
            index = last + 1
            continue
        index += 1
    return covered


def wasm_target_crates(root: Path) -> list[str]:
    """Crate names the `check-wasm` recipe cross-compiles, in recipe order.

    That recipe is the single source of truth for "must build for the browser", so the source
    rule below cannot drift from the build gate it protects.

    Raises:
        SystemExit: if the recipe is absent or names no crates.
    """
    justfile = root / JUSTFILE_NAME
    lines = justfile.read_text(encoding="utf-8").splitlines()
    body: list[str] = []
    in_recipe = False
    for line in lines:
        if line.startswith(CHECK_WASM_RECIPE_PREFIX):
            in_recipe = True
            continue
        if in_recipe:
            if line and not line[0].isspace():
                break
            body.append(line)
    if not in_recipe:
        raise SystemExit(
            f"{justfile}: no `{CHECK_WASM_RECIPE_PREFIX}` recipe; "
            "the wasm32 source rule has no scope to enforce"
        )
    tokens = " ".join(body).split()
    crates = [
        name for flag, name in zip(tokens, tokens[1:], strict=False) if flag == CRATE_FLAG
    ]
    if not crates:
        raise SystemExit(
            f"{justfile}: `{CHECK_WASM_RECIPE_PREFIX}` recipe names no `{CRATE_FLAG}` crates"
        )
    return crates


def check_no_vulkan_paths_in_wasm_crates(root: Path) -> bool:
    """Assert no `vulkan::` path appears in the library sources of a wasm32 target crate.

    `docs/design/browser_e2e.md` §3.3. `crates/gpu-compute/` owns the Vulkan backend and is
    exempt; every other crate the `check-wasm` recipe compiles must reach the GPU through
    `ComputeDevice`. Scope is `src/` only: test, bench and example targets are native-only and
    legitimately construct a `vulkan::Context` to exercise that backend.

    A single line may be excused with `// NOLINT: <reason>` on that line or the one above it.
    """
    crates = [c for c in wasm_target_crates(root) if c != GPU_BACKEND_CRATE]
    sys.stdout.write(f"Checking {len(crates)} wasm32 crate sources for `vulkan::` paths... ")
    sys.stdout.flush()
    violations: list[str] = []
    for crate in crates:
        source_root = root / CRATES_DIR / crate / SOURCE_DIR
        if not source_root.is_dir():
            raise SystemExit(
                f"{source_root}: wasm32 target crate has no `{SOURCE_DIR}` directory"
            )
        for path in repo_files(root, suffixes={RUST_SUFFIX}, base_dirs=[source_root]):
            lines = path.read_text(encoding="utf-8").splitlines()
            gated = _gated_lines(lines, ALLOWED_VULKAN_CFG_GATES)
            for index, line in enumerate(lines):
                code = _code_only(line)
                if not VULKAN_PATH_RE.search(code):
                    continue
                if index in gated or NOLINT_WITH_REASON_RE.search(line):
                    continue
                previous = lines[index - 1] if index > 0 else ""
                if NOLINT_WITH_REASON_RE.search(previous):
                    continue
                violations.append(f"{path.relative_to(root)}:{index + 1}: {line.strip()}")
    if violations:
        print("FAILED!")
        print("Error: `vulkan::` path outside crates/gpu-compute/ in a wasm32 target crate:")
        for violation in violations:
            print(f"  {violation}")
        return False
    print("OK")
    return True


FORBIDDEN_WASM_DEPS = ("ash", "rustix", "errno", "memmap2")


def check_wasm_dependency_tree(root: Path) -> bool:
    crates = wasm_target_crates(root)
    sys.stdout.write(f"Checking wasm32-unknown-unknown tree for {len(crates)} crates (wgpu)... ")
    sys.stdout.flush()
    cmd = [
        "cargo",
        "tree",
        "--target",
        "wasm32-unknown-unknown",
    ]
    for crate in crates:
        cmd.extend(["-p", crate])
    cmd.extend([
        "--no-default-features",
        "--features",
        "wgpu",
        "--edges",
        EDGES,
        "--prefix",
        "none",
    ])
    res = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        print("FAILED!")
        print(res.stderr)
        return False
    found: set[str] = set()
    for line in res.stdout.splitlines():
        pkg = line.strip().split(" ", 1)[0]
        if pkg in FORBIDDEN_WASM_DEPS:
            found.add(pkg)
    if found:
        print("FAILED!")
        print(f"Error: wasm32 dependency tree contains forbidden OS/Vulkan crates: {sorted(found)}")
        return False
    print("OK")
    return True


check_wasm_engine_and_web_tree = check_wasm_dependency_tree


MOCK_REGISTRY_IDENT_RE = re.compile(
    r"\b(MOCK_FILES|MockFileRegistry|register_mock_file|clear_mock_files)\b"
)
MOCK_REGISTRY_MODULE_DECL = "pub mod mock_registry {"
MOCK_REGISTRY_REEXPORT_PREFIX = "pub use mock_registry::"
MOCK_REGISTRY_STATIC_DECL = "static MOCK_FILES"
FLM_WEB_SRC = ("crates", "flm-web", "src")


def _mock_registry_module(lines: list[str]) -> tuple[set[int], str | None]:
    """Region and preceding cfg gate of the `mock_registry` module, if declared."""
    for index, line in enumerate(lines):
        if line.strip() != MOCK_REGISTRY_MODULE_DECL:
            continue
        probe = index - 1
        while probe >= 0 and lines[probe].strip().startswith("//"):
            probe -= 1
        gate = lines[probe].strip() if probe >= 0 else None
        region, _last = _item_region(lines, index)
        return region, gate
    return set(), None


def check_wasm_mock_files_isolation(root: Path) -> bool:
    """Assert the OPFS mock registry is unreachable from wasm32 code (`L67.5.3`)."""
    sys.stdout.write("Checking flm-web OPFS mock registry isolation from wasm32... ")
    sys.stdout.flush()
    src_dir = root.joinpath(*FLM_WEB_SRC)
    failures: list[str] = []

    handle_mod_path = src_dir / "opfs_handle" / "mod.rs"
    handle_flat_path = src_dir / "opfs_handle.rs"
    handle_path = handle_mod_path if handle_mod_path.is_file() else handle_flat_path
    if not handle_path.is_file():
        print("FAILED!")
        print(f"Error: neither {handle_mod_path} nor {handle_flat_path} exists")
        return False
    handle_rel = handle_path.relative_to(root)
    handle_lines = handle_path.read_text(encoding="utf-8").splitlines()
    registry_region, registry_gate = _mock_registry_module(handle_lines)
    if not registry_region:
        failures.append(
            f"{handle_rel}: no `{MOCK_REGISTRY_MODULE_DECL}` module; the mock registry must live "
            "in one cfg-gated module"
        )
    elif registry_gate not in OFF_WASM_RELEASE_GATES:
        failures.append(
            f"{handle_rel}: `mock_registry` is gated by {registry_gate!r}, expected one of "
            f"{OFF_WASM_RELEASE_GATES}"
        )

    for path in sorted(src_dir.rglob("*.rs")):
        lines = path.read_text(encoding="utf-8").splitlines()
        rel = path.relative_to(root)
        for index, line in enumerate(lines):
            if MOCK_REGISTRY_STATIC_DECL in line and (
                path != handle_path or index not in registry_region
            ):
                failures.append(
                    f"{rel}:{index + 1}: `{MOCK_REGISTRY_STATIC_DECL}` declared outside the "
                    f"gated `mock_registry` module in {handle_rel}"
                )
        allowed = _gated_lines(lines, (NATIVE_ONLY_GATE,)) | _gated_lines(lines, TEST_ONLY_GATES)
        if path == handle_path:
            allowed |= registry_region
            reexport_allowed = _gated_lines(lines, OFF_WASM_RELEASE_GATES)
            allowed |= {
                index
                for index in reexport_allowed
                if lines[index].strip().startswith(MOCK_REGISTRY_REEXPORT_PREFIX)
            }
        for index, line in enumerate(lines):
            if not MOCK_REGISTRY_IDENT_RE.search(_code_only(line)):
                continue
            if index in allowed:
                continue
            failures.append(
                f"{rel}:{index + 1}: OPFS mock registry is reachable on wasm32 "
                f"(not inside a {NATIVE_ONLY_GATE} region): {line.strip()}"
            )

    if failures:
        print("FAILED!")
        for failure in failures:
            print(f"Error: {failure}")
        return False
    print("OK")
    return True

def main() -> int:
    root = Path(__file__).resolve().parent.parent
    print("=== Checking workspace layering (no-GPU rule) ===")
    failed = False

    for crate in GPU_FREE_CRATES:
        if not check_crate(root, crate):
            failed = True

    for crate in WASM_GPU_FREE_CRATES:
        if not check_crate(root, crate, target="wasm32-unknown-unknown"):
            failed = True

    if not check_wasm_dependency_tree(root):
        failed = True
    if not check_wasm_mock_files_isolation(root):
        failed = True
    if not check_no_vulkan_paths_in_wasm_crates(root):
        failed = True

    if failed:
        print("=== Layering check FAILED ===")
        return 1

    print("=== Layering check PASSED: all GPU-free crates are free of gpu-compute/vulkan ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
