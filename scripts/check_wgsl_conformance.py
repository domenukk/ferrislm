#!/usr/bin/env python3
"""Cross-validator W3C WGSL, SPIR-V, and MSL spec-conformance audit (L188.L).

Validates every `test-matrix:` specialization point across `gpu-compute` and `flm-ops` shaders:
1. Template syntax, contracts, exhaustiveness, and mandatory `test-matrix:` coverage (`lint_shaders`).
2. Strict `naga` WebGPU capability isolation (`Capabilities` stripped of `IMMEDIATES`,
   `ValidationFlags::all()`), W3C WGSL §14.4.4 16-byte uniform layout rules, W3C WGSL §14.7
   uniformity analysis (barriers and subgroup ops in uniform control flow), workgroup size <= 256,
   storage descriptor count <= 8 (or <= 16 for explicitly allowlisted extended-tier kernels),
   `@group`/`@binding` uniqueness, `var<workgroup>` barrier coverage, and SPIR-V emission
   (`wgsl_conformance`).
3. Khronos `spirv-val --target-env vulkan1.3`, Google Dawn `tint --validate`, and Apple
   `xcrun metal -std=metal3.1 -Wall -Werror` whenever those toolchains are installed on PATH.
   Expanded MSL is checked for unused module-scope symbols on every host.
4. SPIRV-Cross SPIR-V -> MSL conversion of every emitted module through
   `MoltenVKShaderConverter` (the exact path the Vulkan backend takes on macOS/iOS) whenever it
   is installed on PATH.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

SHADER_DIRS = (
    "crates/gpu-compute/shaders",
    "crates/gpu-compute/tests/shaders",
    "crates/flm-ops/shaders",
    "crates/flm-audio/shaders",
)

EXTENDED_BINDING_ALLOWLIST = (
    "kda_decode_fused",
    "kda_prologue_fused",
    "kda_recurrent_rmsnorm_gated",
)

EXPECTED_INVALID_FIXTURES = ("invalid_syntax",)

MOLTENVK_CONVERTER = "MoltenVKShaderConverter"
# The converter exits 0 and writes an empty MSL file on failure; this marker is the only signal.
MOLTENVK_ERROR_MARKER = "[mvk-error]"

SUMMARY_RE = re.compile(
    r"wgsl_conformance:\s+"
    r"kernels=(\d+)\s+points=(\d+)\s+webgpu_naga_strict=(\d+)\s+"
    r"spirv_emitted=(\d+)\s+spirv_layout_audited=(\d+)\s+spirv_linkage_skipped=(\d+)\s+"
    r"spirv_val=(\d+)\s+tint=(\d+)\s+"
    r"uniformity_audited=(\d+)\s+failures=(\d+)"
)

MSL_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
MSL_IDENTIFIER_RE = re.compile(r"\b[A-Za-z_]\w*\b")
# Module-scope definitions `-Wall` expects something to read: literal constants, static functions.
MSL_MODULE_SYMBOL_RE = re.compile(
    r"^(?:constant\s+\w+\s+(\w+)\s*=|static\s+(?:inline\s+)?[\w<>, ]+?\s+(\w+)\s*\()",
    re.MULTILINE,
)


def unused_msl_symbols(source: str) -> list[str]:
    """Return module-scope constants and static functions of `source` that nothing else mentions.

    `xcrun metal -Wall -Werror` rejects these, but only on macOS; this finds them on every host.
    """
    code = MSL_COMMENT_RE.sub(" ", source)
    mentions = Counter(MSL_IDENTIFIER_RE.findall(code))
    symbols = (m.group(1) or m.group(2) for m in MSL_MODULE_SYMBOL_RE.finditer(code))
    return [name for name in symbols if mentions[name] == 1]


def _run_cmd(
    cmd: list[str], cwd: Path, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _discover_external_tool(binary: str) -> Path | None:
    """Locate `binary` on PATH or inside installed Android NDK `shader-tools`."""
    direct = shutil.which(binary)
    if direct is not None:
        return Path(direct)
    if sys.platform == "darwin":
        host_tags = ("darwin-arm64", "darwin-x86_64")
        bin_name = binary
    elif sys.platform == "win32":
        host_tags = ("windows-x86_64",)
        bin_name = f"{binary}.exe"
    else:
        host_tags = ("linux-x86_64",)
        bin_name = binary

    ndk_dirs: list[Path] = []
    for env_key in ("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT"):
        val = os.environ.get(env_key)
        if val:
            ndk_dirs.append(Path(val))
    sdk_roots: list[Path] = []
    for env_key in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        val = os.environ.get(env_key)
        if val:
            sdk_roots.append(Path(val))
    home = Path.home()
    sdk_roots.extend((home / "Android" / "Sdk", home / "Library" / "Android" / "sdk"))
    for sdk_root in sdk_roots:
        ndk_parent = sdk_root / "ndk"
        if ndk_parent.is_dir():
            versions = sorted((p for p in ndk_parent.iterdir() if p.is_dir()), reverse=True)
            ndk_dirs.extend(versions)

    for ndk_dir in ndk_dirs:
        for tag in host_tags:
            cand = ndk_dir / "shader-tools" / tag / bin_name
            if cand.is_file():
                return cand
    return None


def _metal_compiler_runs(root: Path, sdk: str) -> bool:
    """Returns whether `xcrun -sdk <sdk> metal` can execute (not merely be located).

    Xcode 26+ ships a `metal` launcher stub even when the separately downloaded Metal Toolchain
    component is missing, so `xcrun --find metal` succeeds while every compile fails.
    """
    return _run_cmd(["xcrun", "-sdk", sdk, "metal", "--version"], root).returncode == 0


def _cargo_run_prefix(jobs: int, release: bool) -> list[str]:
    prefix = ["cargo", "run", "-q", "-j", str(jobs)]
    if release:
        prefix.append("--release")
    return prefix


def _metal_sdks(root: Path) -> list[str]:
    """Return the Apple SDKs whose `metal` compiler runs on this host (empty off macOS)."""
    if sys.platform != "darwin" or shutil.which("xcrun") is None:
        return []
    if not _metal_compiler_runs(root, "macosx"):
        return []
    return ["macosx", *(["iphoneos"] if _metal_compiler_runs(root, "iphoneos") else [])]


def _validate_metal_templates(
    root: Path, shader_dirs: list[str], cargo_prefix: list[str]
) -> tuple[int, int, int]:
    """Lint expanded `.tmpl.metal` templates, and compile them where `xcrun metal` is available.

    Returns `(linted, compiled, failures)`.
    """
    if not any(any((root / rel).rglob("*.tmpl.metal")) for rel in shader_dirs):
        return (0, 0, 0)

    linted = 0
    compiled = 0
    failures = 0
    with tempfile.TemporaryDirectory(prefix="wgsl_conf_metal_") as tmp:
        dump_dir = Path(tmp) / "expanded"
        cmd = [
            *cargo_prefix,
            "-p",
            "wgsl-tmpl",
            "--example",
            "lint_shaders",
            "--",
            "--dump-expanded",
            str(dump_dir),
            *shader_dirs,
        ]
        res = _run_cmd(cmd, root)
        if res.returncode != 0:
            sys.stderr.write(res.stderr)
            return (0, 0, 1)

        sdks = _metal_sdks(root)
        for metal_file in sorted(dump_dir.glob("*.metal")):
            unused = unused_msl_symbols(metal_file.read_text(encoding="utf-8"))
            if unused:
                sys.stderr.write(
                    f"FAIL {metal_file.name} [unused MSL symbols]: {', '.join(unused)}\n"
                )
                failures += 1
            else:
                linted += 1
            for sdk in sdks:
                air_out = Path(tmp) / f"{metal_file.stem}_{sdk}.air"
                m_cmd = [
                    "xcrun",
                    "-sdk",
                    sdk,
                    "metal",
                    "-std=metal3.1",
                    "-Wall",
                    "-Werror",
                    "-c",
                    str(metal_file),
                    "-o",
                    str(air_out),
                ]
                m_res = _run_cmd(m_cmd, root)
                if m_res.returncode == 0:
                    compiled += 1
                else:
                    sys.stderr.write(
                        f"FAIL {metal_file.name} [xcrun -sdk {sdk} metal]: {m_res.stderr}\n"
                    )
                    failures += 1

    if linted + failures == 0:
        sys.stderr.write("FAIL [metal templates]: expansion produced no .metal files\n")
        failures = 1
    return (linted, compiled, failures)


def _validate_moltenvk_msl(root: Path, spirv_dir: Path) -> tuple[int, int]:
    """Converts every dumped SPIR-V module to MSL with `MoltenVKShaderConverter` (SPIRV-Cross)."""
    converter = shutil.which(MOLTENVK_CONVERTER)
    if converter is None:
        return (0, 0)

    converted = 0
    failures = 0
    for spv_file in sorted(spirv_dir.glob("*.spv")):
        msl_out = spv_file.with_suffix(".metal")
        res = _run_cmd([converter, "-q", "-si", str(spv_file), "-mo", str(msl_out)], root)
        errors = [
            line.strip()
            for line in (res.stdout + res.stderr).splitlines()
            if MOLTENVK_ERROR_MARKER in line
        ]
        if res.returncode == 0 and not errors and msl_out.is_file() and msl_out.stat().st_size > 0:
            converted += 1
        else:
            detail = "; ".join(errors) if errors else f"exit code {res.returncode}, no MSL emitted"
            sys.stderr.write(f"FAIL {spv_file.stem} [{MOLTENVK_CONVERTER}]: {detail}\n")
            failures += 1

    return (converted, failures)


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-validator W3C WGSL / SPIR-V / MSL audit.")
    parser.add_argument(
        "--require-spirv-val",
        action="store_true",
        help="Fail if Khronos `spirv-val` is not installed on PATH.",
    )
    parser.add_argument(
        "--require-tint",
        action="store_true",
        help="Fail if Google Dawn `tint` is not installed on PATH.",
    )
    parser.add_argument(
        "--require-moltenvk",
        action="store_true",
        help=f"Fail if `{MOLTENVK_CONVERTER}` is not installed on PATH.",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Build the validator examples with the Cargo release profile.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=2,
        help="Bounded Cargo build job count (default: 2).",
    )
    parser.add_argument(
        "dirs",
        nargs="*",
        help="Optional override list of shader directories relative to repository root.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    shader_dirs = list(args.dirs) if args.dirs else list(SHADER_DIRS)
    spirv_val_path = _discover_external_tool("spirv-val")
    tint_path = _discover_external_tool("tint")
    has_spirv_val = spirv_val_path is not None
    has_tint = tint_path is not None
    has_moltenvk = shutil.which(MOLTENVK_CONVERTER) is not None

    if args.require_spirv_val and not has_spirv_val:
        sys.stderr.write(
            "ERROR: --require-spirv-val set, but `spirv-val` is not on PATH or Android NDK\n"
        )
        return 1
    if args.require_tint and not has_tint:
        sys.stderr.write("ERROR: --require-tint set, but `tint` is not on PATH\n")
        return 1
    if args.require_moltenvk and not has_moltenvk:
        sys.stderr.write(
            f"ERROR: --require-moltenvk set, but `{MOLTENVK_CONVERTER}` is not on PATH\n"
        )
        return 1

    tool_env = os.environ.copy()
    extra_bins: list[str] = []
    for tool_path in (spirv_val_path, tint_path):
        if tool_path is not None:
            parent_str = str(tool_path.parent)
            if parent_str not in extra_bins:
                extra_bins.append(parent_str)
    if extra_bins:
        existing_path = tool_env.get("PATH", "")
        tool_env["PATH"] = os.pathsep.join([*extra_bins, existing_path]) if existing_path else os.pathsep.join(extra_bins)

    print("=== Phase 1: wgsl-tmpl lint_shaders ===")
    lint_cmd = [
        *_cargo_run_prefix(args.jobs, args.release),
        "-p",
        "wgsl-tmpl",
        "--example",
        "lint_shaders",
        "--",
        *shader_dirs,
    ]
    lint_res = _run_cmd(lint_cmd, root)
    if lint_res.stdout:
        sys.stdout.write(lint_res.stdout)
    if lint_res.stderr:
        sys.stderr.write(lint_res.stderr)
    if lint_res.returncode != 0:
        return lint_res.returncode

    print("=== Phase 2: strict naga WebGPU + uniformity + §14.4.4 layout + SPIR-V ===")
    conf_cmd = [
        *_cargo_run_prefix(args.jobs, args.release),
        "-p",
        "gpu-compute",
        "--example",
        "wgsl_conformance",
        "--",
    ]
    for stem in EXTENDED_BINDING_ALLOWLIST:
        conf_cmd.extend(["--extended-binding", stem])
    for stem in EXPECTED_INVALID_FIXTURES:
        conf_cmd.extend(["--expect-invalid", stem])

    with tempfile.TemporaryDirectory(prefix="wgsl_conf_spirv_") as spirv_tmp:
        spirv_dir = Path(spirv_tmp)
        if has_moltenvk:
            conf_cmd.extend(["--dump-spirv", str(spirv_dir)])
        conf_cmd.extend(shader_dirs)

        conf_res = _run_cmd(conf_cmd, root, env=tool_env)
        if conf_res.stdout:
            sys.stdout.write(conf_res.stdout)
        if conf_res.stderr:
            sys.stderr.write(conf_res.stderr)

        mvk_ok, mvk_fail = _validate_moltenvk_msl(root, spirv_dir)

    msl_linted, metal_ok, metal_fail = _validate_metal_templates(
        root, shader_dirs, _cargo_run_prefix(args.jobs, args.release)
    )
    match = SUMMARY_RE.search(conf_res.stdout)
    invariant_fail = 0
    if match:
        (
            kernels,
            points,
            webgpu_ok,
            spirv_ok,
            spirv_layout_ok,
            spirv_linkage_skipped,
            spv_val_ok,
            tint_ok,
            unif_ok,
            fails,
        ) = (int(match.group(i)) for i in range(1, 11))
        expected_spv_val = spirv_ok - spirv_linkage_skipped
        if spirv_layout_ok != spirv_ok:
            sys.stderr.write(
                f"FAIL [VUID-StandaloneSpirv-None-10684]: spirv_layout_audited={spirv_layout_ok} "
                f"!= spirv_emitted={spirv_ok}\n"
            )
            invariant_fail += 1
        if has_spirv_val and spv_val_ok != expected_spv_val:
            sys.stderr.write(
                f"FAIL [spirv-val coverage]: spirv_val={spv_val_ok} != "
                f"executable_spirv={expected_spv_val} "
                f"(emitted={spirv_ok}, linkage_skipped={spirv_linkage_skipped})\n"
            )
            invariant_fail += 1
        print(
            f"Summary: kernels={kernels}, points={points}, "
            f"strict_webgpu_naga={webgpu_ok}, spirv_emitted={spirv_ok}, "
            f"spirv_layout_audited={spirv_layout_ok}, "
            f"spirv_linkage_skipped={spirv_linkage_skipped}, "
            f"spirv_val={spv_val_ok} ({'active' if has_spirv_val else 'not-installed'}), "
            f"tint={tint_ok} ({'active' if has_tint else 'not-installed'}), "
            f"uniformity_audited={unif_ok}, msl_linted={msl_linted}, macos_metal={metal_ok}, "
            f"moltenvk_msl={mvk_ok} ({'active' if has_moltenvk else 'not-installed'}), "
            f"failures={fails + metal_fail + mvk_fail + invariant_fail}"
        )
    elif conf_res.returncode == 0:
        sys.stderr.write("ERROR: wgsl_conformance exited 0 without summary line\n")
        invariant_fail += 1

    if conf_res.returncode != 0 or metal_fail != 0 or mvk_fail != 0 or invariant_fail != 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
