#!/usr/bin/env python3
"""Build the flm-web WASM Dedicated Worker bundle (app/web/pkg/) via wasm-pack (L66.5)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

WASM_OPT_RELEASE_PASSES: tuple[str, ...] = (
    "--strip-debug",
    "--strip-producers",
    "--dce",
    "--vacuum",
    "--merge-blocks",
    "--remove-unused-names",
    "--remove-unused-module-elements",
    "--code-folding",
    "--duplicate-function-elimination",
    "--all-features",
    "--disable-gc",
)
DEFAULT_BINARYEN_CORES = "4"
WASM_META_FILENAME = "flm_web_meta.json"
WASM_RELEASE_OPT_LEVEL = "s"
WASM_RELEASE_PANIC_STRATEGY = "abort"
WASM_RELEASE_CODEGEN_UNITS = "4"


def write_wasm_metadata(wasm_file: Path, out_dir: Path) -> Path:
    """Write `flm_web_meta.json` containing the SHA-256 digest and size of `wasm_file`."""
    digest = hashlib.sha256()
    total_bytes = 0
    with wasm_file.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
            total_bytes += len(chunk)
    meta_path = out_dir / WASM_META_FILENAME
    payload = {
        "wasm_sha256": digest.hexdigest(),
        "wasm_bytes": total_bytes,
    }
    meta_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    return meta_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and optimize the flm-web WASM Dedicated Worker bundle (app/web/pkg/)."
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Build an unoptimized development WASM worker bundle (skips wasm-opt)",
    )
    parser.add_argument(
        "--no-opt",
        action="store_true",
        help="Skip post-build wasm-opt pass even in release mode",
    )
    return parser.parse_args(argv)


def resolve_wasm_opt_binary() -> Path | None:
    """Locate `wasm-opt` on PATH or inside `wasm-pack`'s Binaryen tool cache."""
    direct = shutil.which("wasm-opt")
    if direct:
        return Path(direct)

    cache_roots: list[Path] = []
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        cache_roots.append(Path(xdg_cache) / ".wasm-pack")
    cache_roots.append(Path.home() / ".cache" / ".wasm-pack")
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        cache_roots.append(Path(local_app_data) / ".wasm-pack")
    cache_roots.append(Path.home() / "Library" / "Caches" / ".wasm-pack")

    exe_names = ("wasm-opt.exe", "wasm-opt") if os.name == "nt" else ("wasm-opt",)
    for root in cache_roots:
        if not root.is_dir():
            continue
        for exe_name in exe_names:
            matches = sorted(
                (p for p in root.rglob(exe_name) if p.is_file() and os.access(p, os.X_OK)),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if matches:
                return matches[0]
    return None


def optimize_wasm_binary(wasm_file: Path, env: dict[str, str]) -> int:
    """Run Binaryen `wasm-opt` with `--all-features` (Wasm SIMD + bulk-memory + reference-types)."""
    wasm_opt = resolve_wasm_opt_binary()
    if wasm_opt is None:
        print(
            "ERROR: wasm-opt (Binaryen) not found in PATH or wasm-pack cache; "
            "install binaryen or pass --no-opt / --dev explicitly.",
            file=sys.stderr,
        )
        return 1

    tmp_out = wasm_file.with_suffix(".opt.wasm")
    opt_env = dict(env)
    opt_env.setdefault("BINARYEN_CORES", DEFAULT_BINARYEN_CORES)
    opt_cmd = [
        str(wasm_opt),
        *WASM_OPT_RELEASE_PASSES,
        str(wasm_file),
        "-o",
        str(tmp_out),
    ]
    before_bytes = wasm_file.stat().st_size
    print(f"Running: {' '.join(opt_cmd)}", flush=True)
    res = subprocess.run(opt_cmd, env=opt_env, check=False)
    if res.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        print(
            f"ERROR: wasm-opt failed with exit code {res.returncode}",
            file=sys.stderr,
        )
        return res.returncode

    if not tmp_out.is_file() or tmp_out.stat().st_size == 0:
        tmp_out.unlink(missing_ok=True)
        print("ERROR: wasm-opt produced missing or empty output", file=sys.stderr)
        return 1

    tmp_out.replace(wasm_file)
    after_bytes = wasm_file.stat().st_size
    print(
        f"==> wasm-opt optimized {wasm_file.name}: {before_bytes} B -> {after_bytes} B",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    crate_dir = repo_root / "crates" / "flm-web"
    out_dir = repo_root / "app" / "web" / "pkg"
    relative_out_dir = "../../app/web/pkg"

    # Dedicated wasm target dir: browser builds never contend for the host `target/` lock.
    wasm_target_dir = Path(
        os.environ.get("FLM_WASM_TARGET_DIR", repo_root / "target" / "wasm-build")
    )
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(wasm_target_dir)

    profile_flag = "--dev" if args.dev else "--release"
    skip_opt = args.dev or args.no_opt
    if not args.dev:
        # Preserve `.wasm` `target_features` custom section for `wasm-bindgen` (`[profile.release]`
        # sets `strip = "symbols"` for native binaries; `wasm-opt` strips debug/producers below).
        env.setdefault("CARGO_PROFILE_RELEASE_STRIP", "none")
        # Optimize wasm32 worker binary for download/compile size without affecting native builds.
        env.setdefault("CARGO_PROFILE_RELEASE_OPT_LEVEL", WASM_RELEASE_OPT_LEVEL)
        env.setdefault("CARGO_PROFILE_RELEASE_PANIC", WASM_RELEASE_PANIC_STRATEGY)
        env.setdefault("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", WASM_RELEASE_CODEGEN_UNITS)

    if shutil.which("wasm-pack"):
        # Pass `--no-opt` to `wasm-pack` itself because `wasm-pack 0.13.x` invokes cached
        # Binaryen `wasm-opt` without `--enable-simd` / `--all-features`; release builds run
        # `optimize_wasm_binary()` directly below with `--all-features` enabled.
        cmd = [
            "wasm-pack",
            "build",
            profile_flag,
            "--no-opt",
            "--target",
            "web",
            str(crate_dir),
            "--out-dir",
            relative_out_dir,
            "--",
            "--no-default-features",
            "--features",
            "wgpu,media",
        ]
        print(f"Running: {' '.join(cmd)}", flush=True)
        result = subprocess.run(cmd, cwd=repo_root, env=env, check=False)
        if result.returncode != 0:
            print(
                f"ERROR: wasm-pack build failed with exit code {result.returncode}",
                file=sys.stderr,
            )
            return result.returncode
    elif shutil.which("wasm-bindgen"):
        cargo_cmd = [
            "cargo",
            "build",
            "-j",
            "4",
            "--lib",
            "-p",
            "flm-web",
            "--target",
            "wasm32-unknown-unknown",
            "--no-default-features",
            "--features",
            "wgpu,media",
        ]
        if not args.dev:
            cargo_cmd.append("--release")
        print(f"Running: {' '.join(cargo_cmd)}", flush=True)
        res1 = subprocess.run(cargo_cmd, cwd=repo_root, env=env, check=False)
        if res1.returncode != 0:
            print(f"ERROR: cargo build failed with exit code {res1.returncode}", file=sys.stderr)
            return res1.returncode

        wasm_profile_dir = "debug" if args.dev else "release"
        wasm_path = wasm_target_dir / "wasm32-unknown-unknown" / wasm_profile_dir / "flm_web.wasm"
        bindgen_cmd = [
            "wasm-bindgen",
            str(wasm_path),
            "--out-dir",
            str(out_dir),
            "--out-name",
            "flm_web",
            "--target",
            "web",
        ]
        print(f"Running: {' '.join(bindgen_cmd)}", flush=True)
        res2 = subprocess.run(bindgen_cmd, cwd=repo_root, check=False)
        if res2.returncode != 0:
            print(f"ERROR: wasm-bindgen failed with exit code {res2.returncode}", file=sys.stderr)
            return res2.returncode
    else:
        print("ERROR: Neither wasm-pack nor wasm-bindgen found in PATH", file=sys.stderr)
        return 1

    expected_wasm = out_dir / "flm_web_bg.wasm"
    expected_js = out_dir / "flm_web.js"

    for artifact in (expected_wasm, expected_js):
        if not artifact.is_file() or artifact.stat().st_size == 0:
            print(
                f"ERROR: Expected WASM worker artifact missing or empty: {artifact}",
                file=sys.stderr,
            )
            return 1

    if not skip_opt:
        opt_rc = optimize_wasm_binary(expected_wasm, env)
        if opt_rc != 0:
            return opt_rc

    meta_file = write_wasm_metadata(expected_wasm, out_dir)

    build_web_pkg = repo_root / "app" / "build" / "web" / "pkg"
    if (repo_root / "app" / "build" / "web").is_dir():
        build_web_pkg.mkdir(parents=True, exist_ok=True)
        for artifact in (expected_wasm, expected_js, meta_file):
            shutil.copy2(artifact, build_web_pkg / artifact.name)
        build_web_root = repo_root / "app" / "build" / "web"
        for worker_src in sorted((repo_root / "app" / "web").glob("flm_worker*.js")):
            if worker_src.is_file():
                shutil.copy2(worker_src, build_web_root / worker_src.name)

    print(
        f"OK: Generated {expected_js.relative_to(repo_root)} "
        f"({expected_js.stat().st_size} B) and "
        f"{expected_wasm.relative_to(repo_root)} ({expected_wasm.stat().st_size} B)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
