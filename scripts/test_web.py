#!/usr/bin/env python3
"""Headless Chrome WebAssembly test runner with real OPFS and ranged HTTP server (L21.30, L21.31)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

# Whole-binary timeout in seconds for `wasm-bindgen-test-runner`.
# `test_wasm_reset_between_turns` downloads `Qwen3.5-0.8B` (625 MB), runs two `Initialize`
# cycles, and executes 12 greedy WebGPU turns (~450 tokens total); on software `llvmpipe`
# CPU hosts (~3.5–4.0 s/token with full Dawn validation), that binary takes ~1,800–2,100 s.
DEFAULT_WASM_BINDGEN_TEST_TIMEOUT_SECS = "3600"
CI_WASM_BINDGEN_TEST_TIMEOUT_SECS = "600"
DEFAULT_WEB_LLVMPIPE_THREADS = "8"
BYTES_PER_MIB = 1024 * 1024

# Deterministic browser WASM integration targets safe on clean CI runners with no large
# local model weights under `models/`. Excludes the two 625 MB `test-org/flm-tiny-english`
# real-checkpoint tests (`test_wasm_reset_between_turns` and
# `wasm_test_real_english_model_download_and_inference_in_browser`) while still running
# every OPFS, ranged HTTP, WebGPU tiny-model, scheduler, and tool-bridge browser suite.
CI_DETERMINISTIC_WASM_TARGETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("test_l181c_chat_store_and_rpc", ()),
    ("test_l181c_opfs_multiplexer", ()),
    ("test_l185c_pread_bundle_cache_wasm", ()),
    ("test_l191b_multiformat_opfs_loader", ()),
    ("test_opfs_crash_safety", ()),
    ("test_residency_repair_yield", ()),
    ("test_wasm_scheduled_python_subagents_and_trajectories", ()),
    ("test_yield_budget_abort", ()),
    ("test_wasm_browser", ()),
    (
        "test_wasm_engine_init",
        (
            "wasm_test_initialize_builds_engine_from_opfs",
            "wasm_test_end_to_end_hf_to_tokens",
            "wasm_test_terminal_python_tools_and_multimodal_in_browser",
        ),
    ),
)


def prune_wasm_test_artifacts(target_dir: Path, target_name: str) -> tuple[int, int]:
    """Remove linked `.wasm`/`.d` test binaries for `target_name`, preserving cached deps."""
    removed = 0
    reclaimed = 0
    wasm_root = target_dir / "wasm32-unknown-unknown"
    for profile in ("debug", "release"):
        search_dirs = (
            wasm_root / profile / "deps",
            wasm_root / profile / "build" / "flm-web",
        )
        for base in search_dirs:
            if not base.is_dir():
                continue
            for pattern in (f"{target_name}-*.wasm", f"{target_name}-*.d", f"{target_name}.wasm"):
                for artifact in base.rglob(pattern):
                    if not artifact.is_file():
                        continue
                    try:
                        size = artifact.stat().st_size
                        artifact.unlink()
                        removed += 1
                        reclaimed += size
                    except OSError as err:
                        print(f"WARNING: failed to prune {artifact}: {err}", file=sys.stderr)
    return removed, reclaimed


def build_base_cmd(use_wasm_pack: bool, *, release: bool) -> list[str]:
    """Construct the base browser WASM test invocation command."""
    if use_wasm_pack:
        cmd = ["wasm-pack", "test", "--headless", "--chrome", "crates/flm-web"]
    else:
        cmd = ["cargo", "test", "--target", "wasm32-unknown-unknown", "-p", "flm-web"]
    if release:
        cmd.append("--release")
    return cmd


def _run_single_wasm_cmd(
    cmd: list[str],
    root: Path,
    runner_env: dict[str, str],
) -> tuple[int, int, int]:
    print(f"==> Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=root,
        env=runner_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    output_lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        output_lines.append(line)
    wasm_exit = proc.wait()
    full_log = "".join(output_lines)
    passed = sum(
        int(m.group(1))
        for m in re.finditer(r"test result: ok\.\s+([0-9]+)\s+passed", full_log)
    )
    failed = sum(
        int(m.group(1)) for m in re.finditer(r"([0-9]+)\s+failed", full_log)
    )
    return wasm_exit, passed, failed


def _find_available_port(preferred: int) -> int:
    import socket

    for candidate in (preferred, 18765, 18766, 18767):
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            try:
                sock.bind(("::", candidate))
                return candidate
            except OSError:
                continue
    return preferred


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    raw_port = os.environ.get("FLM_TEST_PORT", "8765")
    port = str(_find_available_port(int(raw_port)))
    server_url = f"http://127.0.0.1:{port}"

    print("=== ferrisLM Browser WebAssembly Test Suite (L21.30, L21.31) ===")

    use_wasm_pack = shutil.which("wasm-pack") is not None
    test_runner = shutil.which("wasm-bindgen-test-runner")
    chromedriver = os.environ.get("CHROMEDRIVER") or shutil.which("chromedriver")
    local_chromedriver = Path.home() / ".local" / "bin" / "chromedriver"
    if chromedriver is None and local_chromedriver.is_file():
        chromedriver = str(local_chromedriver)
    if not use_wasm_pack and (test_runner is None or chromedriver is None):
        print(
            "ERROR: browser WebAssembly tests need either wasm-pack, or wasm-bindgen-test-runner "
            "(cargo install wasm-bindgen-cli) plus chromedriver matching the installed Chrome",
            file=sys.stderr,
        )
        return 1

    # Wait for previous server instance to release port if shutting down
    for _ in range(10):
        try:
            with urllib.request.urlopen(f"{server_url}/health", timeout=0.2) as _:
                time.sleep(0.3)
        except Exception:
            break

    ci_mode = False
    prune_after_each = False
    release_mode = False
    auto_lavapipe = False
    explicit_tests: list[str] = []
    filter_arg: str | None = None
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--ci":
            ci_mode = True
            prune_after_each = True
            i += 1
        elif arg == "--prune":
            prune_after_each = True
            i += 1
        elif arg == "--auto-lavapipe-icd":
            auto_lavapipe = True
            i += 1
        elif arg == "--test" and i + 1 < len(sys.argv):
            explicit_tests.append(sys.argv[i + 1])
            i += 2
        elif (arg == "--test-filter" or arg == "--filter") and i + 1 < len(sys.argv):
            filt = sys.argv[i + 1]
            if filt.startswith("test_") and (root / "crates/flm-web/tests" / f"{filt}.rs").exists():
                explicit_tests.append(filt)
            else:
                filter_arg = filt
            i += 2
        elif arg.startswith("--test-filter="):
            filt = arg.split("=", 1)[1]
            if filt.startswith("test_") and (root / "crates/flm-web/tests" / f"{filt}.rs").exists():
                explicit_tests.append(filt)
            else:
                filter_arg = filt
            i += 1
        elif arg == "--release":
            release_mode = True
            i += 1
        elif arg == "--headless" or arg.startswith("--chrome-arg"):
            i += 1
        elif arg == "--":
            filter_arg = " ".join(sys.argv[i + 1:])
            break
        else:
            if arg.startswith("test_") and (root / "crates/flm-web/tests" / f"{arg}.rs").exists():
                explicit_tests.append(arg)
            else:
                filter_arg = arg
            i += 1

    print(f"Starting ranged HTTP test server on port {port}...")
    temp_dir = Path(tempfile.gettempdir()) / "flm_web_test"
    temp_dir.mkdir(parents=True, exist_ok=True)
    server_env = dict(os.environ)
    if ci_mode:
        server_env["FLM_FORCE_TINY_FIXTURES"] = "1"
    server_log = open(temp_dir / "server.log", "w")
    server_proc = subprocess.Popen(
        [sys.executable, str(root / "scripts/ranged_test_server.py"), "--port", port],
        cwd=root,
        env=server_env,
        stdout=server_log,
        stderr=server_log,
    )

    try:
        healthy = False
        for _ in range(20):
            if server_proc.poll() is not None:
                print("ERROR: Ranged test server exited prematurely", file=sys.stderr)
                break
            try:
                with urllib.request.urlopen(f"{server_url}/health", timeout=1.0) as resp:
                    body = resp.read().decode("utf-8", errors="ignore")
                    if '"status": "ok"' in body:
                        healthy = True
                        print(f"Ranged test server is ready at {server_url}")
                        break
            except Exception:
                pass
            time.sleep(0.25)

        if not healthy:
            print("ERROR: Ranged test server failed to start within 5s", file=sys.stderr)
            return 1

        runner_env = dict(os.environ)
        # The runner timeout covers a whole test binary (`test_wasm_engine_init` and the 12-turn
        # `test_wasm_reset_between_turns` both run real `Qwen3.5-0.8B` WebGPU inference in Chrome).
        runner_env.setdefault(
            "WASM_BINDGEN_TEST_TIMEOUT",
            CI_WASM_BINDGEN_TEST_TIMEOUT_SECS if ci_mode else DEFAULT_WASM_BINDGEN_TEST_TIMEOUT_SECS,
        )
        runner_env.setdefault("LP_NUM_THREADS", DEFAULT_WEB_LLVMPIPE_THREADS)
        if ci_mode:
            runner_env.setdefault("CARGO_PROFILE_DEV_DEBUG", "0")
            runner_env.setdefault("CARGO_PROFILE_TEST_DEBUG", "0")
            runner_env.setdefault("CARGO_INCREMENTAL", "0")
        if auto_lavapipe:
            from run_ci_cargo_tests import resolve_lavapipe_icd

            icd_path = resolve_lavapipe_icd(runner_env)
            runner_env["VK_ICD_FILENAMES"] = icd_path
            print(f"Using Mesa Lavapipe Vulkan ICD: {icd_path}", flush=True)
        if release_mode:
            # Preserve `.wasm` `target_features` custom section for `wasm-bindgen` (`[profile.release]`
            # sets `strip = "symbols"` for native binaries).
            runner_env.setdefault("CARGO_PROFILE_RELEASE_STRIP", "none")
        # Dedicated wasm target dir: browser test builds never contend for the host `target/` lock.
        # Resolve to an absolute path so `wasm-pack test crates/flm-web` never creates `crates/flm-web/target`.
        raw_wasm_target = runner_env.get("CARGO_TARGET_DIR", "target/wasm-build")
        resolved_target_dir = (root / raw_wasm_target).resolve()
        runner_env["CARGO_TARGET_DIR"] = str(resolved_target_dir)
        if not use_wasm_pack and test_runner is not None and chromedriver is not None:
            runner_env["CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER"] = test_runner
            runner_env["CHROMEDRIVER"] = chromedriver
        runner_env["FLM_TEST_BASE_URL"] = server_url
        pw_chrome = Path.home() / ".cache/ms-playwright/chromium-1243/chrome-linux64/chrome"
        if pw_chrome.is_file():
            shim_dir = temp_dir / "chrome_shim"
            shim_dir.mkdir(parents=True, exist_ok=True)
            shim_bin = shim_dir / "google-chrome"
            if not shim_bin.exists():
                shim_bin.symlink_to(pw_chrome)
            runner_env["PATH"] = f"{shim_dir}{os.pathsep}{runner_env.get('PATH', '')}"

        base_cmd = build_base_cmd(use_wasm_pack, release=release_mode)
        # Each plan is `(target_to_prune_or_none, list_of_commands)`.
        run_plans: list[tuple[str | None, list[list[str]]]] = []
        if ci_mode and not explicit_tests:
            for target_name, filters in CI_DETERMINISTIC_WASM_TARGETS:
                if filters:
                    cmds = [[*base_cmd, "--test", target_name, "--", f] for f in filters]
                else:
                    cmds = [[*base_cmd, "--test", target_name]]
                run_plans.append((target_name, cmds))
        elif explicit_tests and prune_after_each:
            for target_name in explicit_tests:
                cmd = [*base_cmd, "--test", target_name]
                if filter_arg:
                    cmd.extend(["--", filter_arg])
                run_plans.append((target_name, [cmd]))
        else:
            cmd = list(base_cmd)
            for target_name in explicit_tests:
                cmd.extend(["--test", target_name])
            if filter_arg:
                cmd.extend(["--", filter_arg])
            run_plans.append((None, [cmd]))

        passed_count = 0
        failed_count = 0
        for target_to_prune, cmds in run_plans:
            try:
                for cmd in cmds:
                    wasm_exit, passed, failed = _run_single_wasm_cmd(cmd, root, runner_env)
                    passed_count += passed
                    failed_count += failed
                    if wasm_exit != 0:
                        print(
                            f"ERROR: browser wasm test run ({cmd[0]}) exited with status {wasm_exit}",
                            file=sys.stderr,
                        )
                        return wasm_exit
            finally:
                if prune_after_each and target_to_prune is not None:
                    removed, reclaimed = prune_wasm_test_artifacts(
                        resolved_target_dir, target_to_prune
                    )
                    if removed > 0:
                        print(
                            f"    pruned {removed} wasm artifact(s) for {target_to_prune} "
                            f"({reclaimed / BYTES_PER_MIB:.1f} MiB)",
                            flush=True,
                        )

        print("=== Test Results Summary ===")
        print(f"Total passed tests: {passed_count}")
        print(f"Total failed tests: {failed_count}")

        if failed_count > 0:
            print(f"ERROR: {failed_count} test(s) failed in headless Chrome", file=sys.stderr)
            return 1

        if passed_count <= 0:
            print(
                f"ERROR: L21.30 violation — zero wasm tests executed in headless Chrome (passed={passed_count})",
                file=sys.stderr,
            )
            return 1

        print(f"=== ALL {passed_count} BROWSER WASM TESTS PASSED SUCCESSFULLY ===")
        return 0

    finally:
        print(f"Stopping ranged test server (PID: {server_proc.pid})...")
        server_proc.terminate()
        try:
            server_proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            server_proc.kill()
        server_log.close()


if __name__ == "__main__":
    sys.exit(main())
