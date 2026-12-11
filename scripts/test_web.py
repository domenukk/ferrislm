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
DEFAULT_WEB_LLVMPIPE_THREADS = "8"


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

    print(f"Starting ranged HTTP test server on port {port}...")
    temp_dir = Path(tempfile.gettempdir()) / "flm_web_test"
    temp_dir.mkdir(parents=True, exist_ok=True)
    server_log = open(temp_dir / "server.log", "w")
    server_proc = subprocess.Popen(
        [sys.executable, str(root / "scripts/ranged_test_server.py"), "--port", port],
        cwd=root,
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

        if use_wasm_pack:
            cmd = ["wasm-pack", "test", "--headless", "--chrome", "crates/flm-web"]
        else:
            cmd = ["cargo", "test", "--target", "wasm32-unknown-unknown", "-p", "flm-web"]
        i = 1
        filter_arg = None
        while i < len(sys.argv):
            arg = sys.argv[i]
            if arg == "--test" and i + 1 < len(sys.argv):
                cmd.extend(["--test", sys.argv[i + 1]])
                i += 2
            elif (arg == "--test-filter" or arg == "--filter") and i + 1 < len(sys.argv):
                filt = sys.argv[i + 1]
                if filt.startswith("test_") and (root / "crates/flm-web/tests" / f"{filt}.rs").exists():
                    cmd.extend(["--test", filt])
                else:
                    filter_arg = filt
                i += 2
            elif arg.startswith("--test-filter="):
                filt = arg.split("=", 1)[1]
                if filt.startswith("test_") and (root / "crates/flm-web/tests" / f"{filt}.rs").exists():
                    cmd.extend(["--test", filt])
                else:
                    filter_arg = filt
                i += 1
            elif arg == "--release":
                cmd.append("--release")
                i += 1
            elif arg == "--headless" or arg.startswith("--chrome-arg"):
                i += 1
            elif arg == "--":
                filter_arg = " ".join(sys.argv[i + 1:])
                break
            else:
                if arg.startswith("test_") and (root / "crates/flm-web/tests" / f"{arg}.rs").exists():
                    cmd.extend(["--test", arg])
                else:
                    filter_arg = arg
                i += 1
        if filter_arg:
            cmd.extend(["--", filter_arg])
        runner_env = dict(os.environ)
        # The runner timeout covers a whole test binary (`test_wasm_engine_init` and the 12-turn
        # `test_wasm_reset_between_turns` both run real `Qwen3.5-0.8B` WebGPU inference in Chrome).
        runner_env.setdefault(
            "WASM_BINDGEN_TEST_TIMEOUT",
            DEFAULT_WASM_BINDGEN_TEST_TIMEOUT_SECS,
        )
        runner_env.setdefault("LP_NUM_THREADS", DEFAULT_WEB_LLVMPIPE_THREADS)
        if "--release" in cmd:
            # Preserve `.wasm` `target_features` custom section for `wasm-bindgen` (`[profile.release]`
            # sets `strip = "symbols"` for native binaries).
            runner_env.setdefault("CARGO_PROFILE_RELEASE_STRIP", "none")
        # Dedicated wasm target dir: browser test builds never contend for the host `target/` lock.
        # Resolve to an absolute path so `wasm-pack test crates/flm-web` never creates `crates/flm-web/target`.
        raw_wasm_target = runner_env.get("CARGO_TARGET_DIR", "target/wasm-build")
        runner_env["CARGO_TARGET_DIR"] = str((root / raw_wasm_target).resolve())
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
        if wasm_exit != 0:
            print(f"ERROR: browser wasm test run ({cmd[0]}) exited with status {wasm_exit}", file=sys.stderr)
            return wasm_exit

        full_log = "".join(output_lines)
        passed_count = sum(
            int(m.group(1))
            for m in re.finditer(r"test result: ok\.\s+([0-9]+)\s+passed", full_log)
        )
        failed_count = sum(
            int(m.group(1)) for m in re.finditer(r"([0-9]+)\s+failed", full_log)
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
