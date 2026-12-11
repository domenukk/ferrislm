#!/usr/bin/env python3
"""Cross-platform developer & CI task runner backing `justfile` recipes (`L182.B`).

Replaces multi-line `#!/usr/bin/env bash` recipes and complex shell conditionals/pipelines
in `justfile` with typed, testable Python subcommands (`shell=False` everywhere).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _repo_files import (  # noqa: E402
    repo_files,
    resolve_adb_binary,
    resolve_dart_binary,
    resolve_flutter_binary,
)
import build_web_worker  # noqa: E402
import pack_web  # noqa: E402

BUNDLE_ID = "com.ferrislm.app"
ANDROID_MAIN_ACTIVITY = f"{BUNDLE_ID}/.MainActivity"
BATCH_SIZE = 200
SIMCTL_UUID_RE = re.compile(r"\(([A-F0-9-]{36})\)")
DEVICECTL_ID_RE = re.compile(
    r"\b([0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}|[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}|[0-9A-Fa-f]{40})\b"
)
REMOTE_RUNNER_RE = re.compile(
    r"(/private/var/containers/Bundle/Application/[^\s]+/Runner\.app)/Runner"
)
IOS_E2E_STEM_RE = re.compile(r"^(l\d+)_")
IOS_E2E_PROBLEM_RE = re.compile(r">>> \[L\d+\] PROBLEM ")
IOS_E2E_EXIT_DEFINE = "--dart-define=FLM_EXIT_AFTER_TESTS=true"
IOS_E2E_OUT_REL = "app/build/ios_e2e"
IOS_E2E_APP_REL = "app/build/ios/iphoneos/Runner.app"
IOS_E2E_RESULTS_DIRS: tuple[str, ...] = ("Library/Application Support/ferrislm", "Documents")

CLEAN_REL_PATHS: tuple[str, ...] = (
    "target", "app/build", "app/.dart_tool/build", "app/.dart_tool/flutter_build",
    "app/.dart_tool/hooks_runner", "app/.dart_tool/build_resolvers", "app/.dart_tool/dartpad",
    ".dart_tool", "app/.flutter-plugins", "app/.flutter-plugins-dependencies", "app/.pub-cache",
    "app/.pub", "app/coverage", "app/ios/Flutter/ephemeral", "app/ios/Flutter/Generated.xcconfig",
    "app/ios/Flutter/flutter_export_environment.sh", "app/ios/Flutter/app.flx",
    "app/ios/Flutter/app.zip", "app/ios/Flutter/flutter_assets", "app/ios/Flutter/App.framework",
    "app/ios/Flutter/Flutter.framework", "app/ios/Flutter/Flutter.podspec",
    "app/ios/Flutter/.last_build_id", "app/ios/Pods", "app/ios/.symlinks", "app/ios/DerivedData",
    "app/macos/Flutter/ephemeral", "app/macos/Flutter/Generated.xcconfig",
    "app/macos/Flutter/flutter_export_environment.sh", "app/macos/Pods", "app/macos/DerivedData",
    "app/macos/.symlinks", "app/windows/flutter/ephemeral", "app/linux/flutter/ephemeral",
    "app/web/pkg", "dist", "test-results", "playwright-report", "fuzz/artifacts",
)


def _strip_separator(extra: list[str]) -> list[str]:
    return extra[1:] if extra and extra[0] == "--" else list(extra)


def _has_device_flag(extra: list[str]) -> bool:
    return any(
        arg in ("-d", "--device") or arg.startswith(("-d=", "--device="))
        for arg in extra
    )


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, env=env, check=check, text=True)


def _capture(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)


def _ensure_target_ffi(root: Path, target: str) -> None:
    script = str(root / "scripts" / "build_native_ffi.py")
    _run(
        [sys.executable, script, "--profile", "release", "--package", "flm-ffi", "--target", target, "--ensure"],
        cwd=root,
    )


def _require_flutter(env: dict[str, str]) -> tuple[str, dict[str, str]]:
    flutter = resolve_flutter_binary()
    if flutter is None:
        raise FileNotFoundError("Flutter SDK binary ('flutter') not found in PATH or user home.")
    updated = dict(env)
    flutter_dir = str(Path(flutter).resolve().parent)
    cur_path = updated.get("PATH", "")
    if flutter_dir not in cur_path.split(os.pathsep):
        updated["PATH"] = f"{cur_path}{os.pathsep}{flutter_dir}" if cur_path else flutter_dir
    return flutter, updated


def _require_dart() -> str:
    dart = resolve_dart_binary()
    if dart is None:
        raise FileNotFoundError("Dart SDK binary ('dart') not found in PATH or Flutter SDK.")
    return dart


def _resolve_java_env(root: Path) -> dict[str, str]:
    env = dict(os.environ)
    proc = _capture([sys.executable, str(root / "scripts" / "build_native_ffi.py"), "--print-java-home"], cwd=root)
    jh = proc.stdout.strip() if proc.returncode == 0 else ""
    if jh:
        env["JAVA_HOME"] = jh
    return env


def _ensure_pub_get(root: Path) -> None:
    app_dir = root / "app"
    if not (app_dir / ".dart_tool" / "package_config.json").is_file():
        flutter, env = _require_flutter(dict(os.environ))
        _run([flutter, "pub", "get"], cwd=app_dir, env=env)


def _resolve_node_cli(root: Path, tool: str, npm_pkg: str) -> list[str] | None:
    suffix = ".cmd" if os.name == "nt" else ""
    local = root / "tests" / "web_e2e" / "node_modules" / ".bin" / f"{tool}{suffix}"
    if local.is_file():
        return [str(local)]
    direct = shutil.which(tool)
    if direct:
        return [direct]
    npx = shutil.which("npx")
    if npx and _capture([npx, "--no-install", npm_pkg, "--version"], cwd=root).returncode == 0:
        return [npx, "--no-install", npm_pkg]
    return None


def _run_batched(base_cmd: list[str], files: list[Path], *, cwd: Path) -> int:
    for start in range(0, len(files), BATCH_SIZE):
        chunk = [str(p.relative_to(cwd)) for p in files[start : start + BATCH_SIZE]]
        proc = _run([*base_cmd, *chunk], cwd=cwd, check=False)
        if proc.returncode != 0:
            return proc.returncode
    return 0


def _first_adb_device(adb: str | None) -> str | None:
    if not adb:
        return None
    proc = _capture([adb, "devices"])
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            return parts[0]
    return None


def _is_lib_newer_than(lib_dir: Path, artifact: Path) -> bool:
    if not artifact.exists():
        return True
    target_mtime = artifact.stat().st_mtime
    if not lib_dir.is_dir():
        return False
    return any(p.is_file() and p.stat().st_mtime > target_mtime for p in lib_dir.rglob("*"))


def _detect_host_desktop_target(platform_name: str = sys.platform) -> str:
    if platform_name.startswith("win") or platform_name in ("msys", "cygwin"):
        return "windows"
    return "macos" if platform_name == "darwin" else "linux"


def _first_physical_ios_devicectl_id() -> str | None:
    if shutil.which("xcrun") is None:
        return None
    proc = _capture(["xcrun", "devicectl", "list", "devices"])
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        lower = line.lower()
        if "physical" in lower and ("connected" in lower or "available" in lower):
            match = DEVICECTL_ID_RE.search(line)
            if match:
                return match.group(1)
            cols = line.split()
            if len(cols) >= 3:
                return cols[2]
    return None


def _first_booted_ios_simulator_id() -> str | None:
    if shutil.which("xcrun") is None:
        return None
    proc = _capture(["xcrun", "simctl", "list", "devices"])
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if "booted" in line.lower():
            m = SIMCTL_UUID_RE.search(line)
            if m:
                return m.group(1)
    return None


def _first_flutter_physical_ios_id(flutter: str, env: dict[str, str]) -> str | None:
    proc = subprocess.run([flutter, "devices"], env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        lower = line.lower()
        if "•" in line and ("mobile" in lower or "ios" in lower):
            if "simulator" not in lower and "android" not in lower:
                parts = line.split("•")
                if len(parts) >= 2:
                    return parts[1].strip()
    return None


def cmd_clean_gradle(root: Path) -> int:
    gradlew = root / "app" / "android" / ("gradlew.bat" if os.name == "nt" else "gradlew")
    if gradlew.is_file() and os.access(gradlew, os.X_OK):
        _capture([str(gradlew), "--stop"], cwd=gradlew.parent)
    elif shutil.which("gradle"):
        _capture(["gradle", "--stop"], cwd=root)

    gradle_home = Path(os.environ.get("GRADLE_USER_HOME", Path.home() / ".gradle")).expanduser()
    default_gradle = Path.home() / ".gradle"
    android_root = root / "app" / "android"
    for path in (
        gradle_home / "caches",
        default_gradle / "caches",
        gradle_home / ".tmp",
        default_gradle / ".tmp",
        android_root / ".gradle",
        android_root / ".kotlin",
        android_root / "build",
        android_root / "app" / "build",
        android_root / "app" / "src" / "main" / "jniLibs",
        android_root / "app" / "debug",
        android_root / "app" / "profile",
        android_root / "app" / "release",
    ):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
    app_dir = root / "app"
    if app_dir.is_dir():
        for dirpath, dirnames, _ in os.walk(app_dir):
            if ".gradle" in dirnames:
                shutil.rmtree(Path(dirpath) / ".gradle", ignore_errors=True)
                dirnames.remove(".gradle")
    return 0


def cmd_clean(root: Path) -> int:
    _run(["cargo", "clean"], cwd=root)
    for rel in CLEAN_REL_PATHS:
        target = root / rel
        if target.is_symlink() or target.is_file():
            target.unlink(missing_ok=True)
        elif target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
    for extra_target in root.glob("target_*"):
        if extra_target.is_dir():
            shutil.rmtree(extra_target, ignore_errors=True)
    app_dir = root / "app"
    if app_dir.is_dir():
        for dirpath, dirnames, filenames in os.walk(app_dir):
            cur = Path(dirpath)
            for dname in ("xcuserdata", ".build"):
                if dname in dirnames:
                    shutil.rmtree(cur / dname, ignore_errors=True)
                    dirnames.remove(dname)
            if ".swift_pm.lock" in filenames:
                (cur / ".swift_pm.lock").unlink(missing_ok=True)
    print("=== Cleaned Rust, Dart, Android, iOS, macOS, Windows, Linux, and Web build artifacts ===")
    return 0


def cmd_fmt_justfile(root: Path, check_only: bool) -> int:
    just_bin = shutil.which("just")
    if not just_bin:
        return 0
    args = [just_bin, "--unstable", "--fmt", *(["--check"] if check_only else []), "-f", "justfile"]
    return _run(args, cwd=root, check=False).returncode


def cmd_toml(root: Path, mode: str) -> int:
    taplo = shutil.which("taplo")
    if not taplo:
        print(f"taplo not found; skipping TOML {mode}")
        return 0
    files = repo_files(root, suffixes={".toml"})
    base = [taplo, "fmt"] if mode == "fmt" else ([taplo, "fmt", "--check"] if mode == "check" else [taplo, "lint", "--no-schema"])
    return _run_batched(base, files, cwd=root)


def cmd_prettier(root: Path, suffix: str, label: str, check_only: bool) -> int:
    cli = _resolve_node_cli(root, "prettier", "prettier")
    if cli is None:
        print(f"prettier not installed locally; skipping {label} formatting")
        return 0
    files = repo_files(root, suffixes={suffix})
    return _run_batched([*cli, "--check" if check_only else "--write", "--ignore-path", ".prettierignore", "--cache"], files, cwd=root)


def cmd_lint_json(root: Path) -> int:
    for json_file in repo_files(root, suffixes={".json"}):
        with json_file.open(encoding="utf-8") as handle:
            json.load(handle)
    print("All JSON files valid")
    return 0


def cmd_lint_md(root: Path) -> int:
    cli = _resolve_node_cli(root, "markdownlint", "markdownlint-cli")
    if cli is None:
        print("markdownlint not installed locally; skipping Markdown lint")
        return 0
    return _run_batched([*cli, "--ignore-path", ".prettierignore"], repo_files(root, suffixes={".md"}), cwd=root)


def cmd_build_web_app(root: Path, extra: list[str]) -> int:
    rc = build_web_worker.main([])
    if rc != 0:
        return rc
    flutter, env = _require_flutter(dict(os.environ))
    return _run([flutter, "build", "web", *extra], cwd=root / "app", env=env, check=False).returncode


def cmd_pack_web(root: Path, extra: list[str]) -> int:
    _, env = _require_flutter(dict(os.environ))
    return _run([sys.executable, str(root / "scripts" / "pack_web.py"), *extra], cwd=root, env=env, check=False).returncode


def cmd_app_run(root: Path, extra: list[str]) -> int:
    flutter, env = _require_flutter(dict(os.environ))
    env["FLM_SKIP_XCODE_RUST_BUILD"] = "1"
    dev_flag = [] if _has_device_flag(extra) else ["-d", _detect_host_desktop_target()]
    return _run([flutter, "run", *dev_flag, *extra], cwd=root / "app", env=env, check=False).returncode


def cmd_build_desktop(root: Path, extra: list[str]) -> int:
    flutter, env = _require_flutter(dict(os.environ))
    target = _detect_host_desktop_target()
    if target == "macos":
        env["FLM_SKIP_XCODE_RUST_BUILD"] = "1"
    return _run([flutter, "build", target, "--release", *extra], cwd=root / "app", env=env, check=False).returncode


def cmd_app_lint(root: Path) -> int:
    _ensure_pub_get(root)
    dart = _require_dart()
    app_dir = root / "app"
    rc = _run([dart, "analyze"], cwd=app_dir, check=False).returncode
    if rc != 0:
        return rc
    return _run([dart, "format", "--output=none", "--set-exit-if-changed", "lib", "test", "integration_test"], cwd=app_dir, check=False).returncode


def cmd_flutter_lint(root: Path) -> int:
    _ensure_pub_get(root)
    flutter, env = _require_flutter(dict(os.environ))
    return _run([flutter, "analyze"], cwd=root / "app", env=env, check=False).returncode


def cmd_flutter_fmt(root: Path, check_only: bool) -> int:
    _ensure_pub_get(root)
    dart = _require_dart()
    flags = ["--output=none", "--set-exit-if-changed"] if check_only else []
    return _run([dart, "format", *flags, "lib", "test", "integration_test"], cwd=root / "app", check=False).returncode


def cmd_android_build_pkg(root: Path, kind: str, extra: list[str]) -> int:
    flutter, env = _require_flutter(_resolve_java_env(root))
    env["FLM_SKIP_GRADLE_RUST_BUILD"] = "1"
    sub = ["apk", "--debug"] if kind == "apk-debug" else (["appbundle", "--release"] if kind == "aab-release" else ["apk", "--release"])
    cmd = [flutter, "build", *sub, "--target-platform", "android-arm64", "--android-skip-build-dependency-validation", *extra]
    return _run(cmd, cwd=root / "app", env=env, check=False).returncode


def cmd_android_run(root: Path, extra: list[str]) -> int:
    flutter, env = _require_flutter(_resolve_java_env(root))
    env["FLM_SKIP_GRADLE_RUST_BUILD"] = "1"
    dev_id = _first_adb_device(resolve_adb_binary())
    dev_flag = [] if _has_device_flag(extra) else ["-d", dev_id if dev_id else "android"]
    return _run([flutter, "run", *dev_flag, "--android-skip-build-dependency-validation", *extra], cwd=root / "app", env=env, check=False).returncode


def cmd_android_install(root: Path, extra: list[str]) -> int:
    adb = resolve_adb_binary() or "adb"
    rel_apk = root / "app/build/app/outputs/flutter-apk/app-release.apk"
    dbg_apk = root / "app/build/app/outputs/flutter-apk/app-debug.apk"
    apk = rel_apk if rel_apk.is_file() else (dbg_apk if dbg_apk.is_file() else None)
    if apk is None or _is_lib_newer_than(root / "app" / "lib", apk):
        print("==> Building fresh release APK...")
        _ensure_target_ffi(root, "aarch64-linux-android")
        rc = cmd_android_build_pkg(root, "apk-release", [])
        if rc != 0:
            return rc
        apk = rel_apk
    dev_id = _first_adb_device(adb)
    adb_flag = ["-s", dev_id] if dev_id else []
    rc = _run([adb, *adb_flag, "install", "-r", *extra, str(apk)], cwd=root, check=False).returncode
    if rc == 0:
        print(f"==> Successfully installed {apk.relative_to(root)} onto device")
    return rc


def cmd_android_launch(root: Path) -> int:
    adb = resolve_adb_binary() or "adb"
    dev_id = _first_adb_device(adb)
    adb_flag = ["-s", dev_id] if dev_id else []
    return _run([adb, *adb_flag, "shell", "am", "start", "-n", ANDROID_MAIN_ACTIVITY], cwd=root, check=False).returncode


def cmd_android_logs(root: Path, extra: list[str]) -> int:
    adb = resolve_adb_binary() or "adb"
    dev_id = _first_adb_device(adb)
    adb_flag = ["-s", dev_id] if dev_id else []
    tags = ["flutter:V", "RustStdout:V", "RustStderr:V", "FerrisLM:V", "ActivityManager:I"]
    return _run([adb, *adb_flag, "logcat", "-v", "time", "-s", *tags, *extra], cwd=root, check=False).returncode


def _ensure_ios_ffi_and_build(root: Path, simulator: bool, extra: list[str] | None = None) -> int:
    _ensure_target_ffi(root, "aarch64-apple-ios-sim" if simulator else "aarch64-apple-ios")
    flutter, env = _require_flutter(dict(os.environ))
    env["FLM_SKIP_XCODE_RUST_BUILD"] = "1"
    build_flags = ["--simulator", "--no-codesign"] if simulator else ["--release"]
    return _run([flutter, "build", "ios", *build_flags, *(extra or [])], cwd=root / "app", env=env, check=False).returncode


def cmd_ios_install(root: Path, extra: list[str]) -> int:
    phys_id = _first_physical_ios_devicectl_id()
    if phys_id:
        app_primary = root / "app/build/ios/iphoneos/Runner.app"
        app_alt = root / "app/build/ios/Release-iphoneos/Runner.app"
        app_bundle = app_alt if (not (app_primary / "Info.plist").is_file() and (app_alt / "Info.plist").is_file()) else app_primary
        if _is_lib_newer_than(root / "app" / "lib", app_bundle / "Info.plist"):
            rc = _ensure_ios_ffi_and_build(root, simulator=False)
            if rc != 0:
                return rc
            app_bundle = app_primary if (app_primary / "Info.plist").is_file() else app_alt
        proc = _run(["xcrun", "devicectl", "device", "install", "app", "--device", phys_id, *extra, str(app_bundle)], cwd=root, check=False)
        if proc.returncode != 0:
            shutil.rmtree(app_primary, ignore_errors=True)
            shutil.rmtree(app_alt, ignore_errors=True)
            rc = _ensure_ios_ffi_and_build(root, simulator=False)
            if rc != 0:
                return rc
            return _run(["xcrun", "devicectl", "device", "install", "app", "--device", phys_id, *extra, str(app_primary)], cwd=root, check=False).returncode
        return 0
    booted_sim = _first_booted_ios_simulator_id()
    if booted_sim:
        sim_app = root / "app/build/ios/iphonesimulator/Runner.app"
        if _is_lib_newer_than(root / "app" / "lib", sim_app / "Info.plist"):
            rc = _ensure_ios_ffi_and_build(root, simulator=True)
            if rc != 0:
                return rc
        return _run(["xcrun", "simctl", "install", booted_sim, str(sim_app)], cwd=root, check=False).returncode
    print("Error: No connected physical iPhone or booted iOS simulator found.", file=sys.stderr)
    return 1


def cmd_ios_launch(root: Path) -> int:
    phys_id = _first_physical_ios_devicectl_id()
    if phys_id:
        first = _capture(["xcrun", "devicectl", "device", "process", "launch", "--device", phys_id, "--terminate-existing", BUNDLE_ID], cwd=root)
        if first.returncode == 0:
            return 0
        procs = _capture(["xcrun", "devicectl", "device", "info", "processes", "--device", phys_id], cwd=root)
        m = REMOTE_RUNNER_RE.search(procs.stdout)
        launch_args = ["--activate", m.group(1)] if m else ["--terminate-existing", BUNDLE_ID]
        return _run(["xcrun", "devicectl", "device", "process", "launch", "--device", phys_id, *launch_args], cwd=root, check=False).returncode
    booted_sim = _first_booted_ios_simulator_id()
    if booted_sim:
        return _run(["xcrun", "simctl", "launch", "--terminate-running-process", booted_sim, BUNDLE_ID], cwd=root, check=False).returncode
    print("Error: No connected physical iPhone or booted iOS simulator found.", file=sys.stderr)
    return 1


def cmd_ios_logs(root: Path, extra: list[str]) -> int:
    if sys.platform != "darwin":
        print("ios-logs requires macOS.", file=sys.stderr)
        return 1
    return _run(["/usr/bin/log", "stream", "--predicate", 'process == "Runner" or sender == "Runner"', "--level", "debug", *extra], cwd=root, check=False).returncode


def cmd_ios_screenshot(root: Path, destination: str) -> int:
    phys_id = _first_physical_ios_devicectl_id()
    if phys_id:
        return _run(["xcrun", "devicectl", "device", "capture", "screenshot", "--device", phys_id, "--destination", destination], cwd=root, check=False).returncode
    booted_sim = _first_booted_ios_simulator_id()
    if booted_sim:
        return _run(["xcrun", "simctl", "io", booted_sim, "screenshot", destination], cwd=root, check=False).returncode
    print("Error: No connected physical iPhone or booted iOS simulator found.", file=sys.stderr)
    return 1


def ios_e2e_prefix(test_target: str) -> str | None:
    """`integration_test/l173_agentic_workstreams_e2e_test.dart` -> `l173`."""
    match = IOS_E2E_STEM_RE.match(Path(test_target).name)
    return match.group(1) if match else None


def summarize_ios_e2e_log(log_path: Path, prefix: str) -> int:
    """Return 0 only if the on-device results log finished its suite without a `PROBLEM` line."""
    if not log_path.is_file():
        print(f"Error: on-device results log was not retrieved ({log_path})", file=sys.stderr)
        return 1
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    problems = [line for line in lines if IOS_E2E_PROBLEM_RE.search(line)]
    complete = any(f"{prefix.upper()}_SUITE_COMPLETE" in line for line in lines)
    for line in problems:
        print(line, file=sys.stderr)
    print(f"==> {log_path}: {len(lines)} lines, {len(problems)} problem(s), suite_complete={complete}")
    return 0 if complete and not problems else 1


def _ios_e2e_build_run_collect(
    root: Path, flutter: str, env: dict[str, str], phys_id: str, test_target: str, prefix: str, extra: list[str]
) -> int:
    devicectl = ["xcrun", "devicectl", "device"]
    out_dir = root / IOS_E2E_OUT_REL / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    results_name = f"{prefix}_results.log"
    local_log = out_dir / results_name
    local_log.unlink(missing_ok=True)
    build_cmd = [flutter, "build", "ios", "--release", "-t", test_target, IOS_E2E_EXIT_DEFINE, *extra]
    rc = _run(build_cmd, cwd=root / "app", env=env, check=False).returncode
    if rc != 0:
        return rc
    rc = _run([*devicectl, "install", "app", "--device", phys_id, str(root / IOS_E2E_APP_REL)], cwd=root, check=False).returncode
    if rc != 0:
        return rc
    print(f"==> Running {test_target} on {phys_id} (console -> {out_dir / 'console.log'})", flush=True)
    with (out_dir / "console.log").open("w", encoding="utf-8") as console:
        launch = [*devicectl, "process", "launch", "--device", phys_id, "--terminate-existing", "--console", BUNDLE_ID]
        subprocess.run(launch, cwd=root, stdout=console, stderr=subprocess.STDOUT, text=True, check=False)
    for remote_dir in IOS_E2E_RESULTS_DIRS:
        copy = [
            *devicectl, "copy", "from", "--device", phys_id, "--domain-type", "appDataContainer",
            "--domain-identifier", BUNDLE_ID, "--source", f"{remote_dir}/{results_name}", "--destination", str(local_log),
        ]
        if _capture(copy, cwd=root).returncode == 0 and local_log.is_file():
            break
    return summarize_ios_e2e_log(local_log, prefix)


def cmd_ios_test_e2e(root: Path, test_target: str, extra: list[str]) -> int:
    """Run an on-device integration test, then always reinstall the production app.

    The test entrypoint is built under the production bundle id so it reads the models already
    downloaded on the phone; that replaces the installed app, so production is rebuilt afterwards.
    """
    if sys.platform != "darwin":
        print("ios-test-e2e requires macOS.", file=sys.stderr)
        return 1
    prefix = ios_e2e_prefix(test_target)
    if prefix is None:
        print(f"Error: cannot derive `<lNNN>_results.log` from test target '{test_target}'", file=sys.stderr)
        return 1
    phys_id = _first_physical_ios_devicectl_id()
    if not phys_id:
        print("Error: ios-test-e2e needs a connected physical iPhone or iPad.", file=sys.stderr)
        return 1
    _ensure_target_ffi(root, "aarch64-apple-ios")
    flutter, env = _require_flutter(dict(os.environ))
    env["FLM_SKIP_XCODE_RUST_BUILD"] = "1"
    try:
        rc = _ios_e2e_build_run_collect(root, flutter, env, phys_id, test_target, prefix, extra)
    finally:
        print("==> Restoring the production Runner.app on the device...", flush=True)
        restore_rc = _run([flutter, "build", "ios", "--release"], cwd=root / "app", env=env, check=False).returncode
        if restore_rc == 0:
            install = ["xcrun", "devicectl", "device", "install", "app", "--device", phys_id, str(root / IOS_E2E_APP_REL)]
            restore_rc = _run(install, cwd=root, check=False).returncode
        if restore_rc != 0:
            print("Error: could not restore the production app; run `just ios-install`.", file=sys.stderr)
    return rc if rc != 0 else restore_rc


def cmd_ios_run(root: Path, extra: list[str], force_sim: bool = False) -> int:
    flutter, env = _require_flutter(dict(os.environ))
    env["FLM_SKIP_XCODE_RUST_BUILD"] = "1"
    joined = " ".join(extra)
    dev_flag: list[str] = []
    codesign_flag: list[str] = []
    arch = "aarch64-apple-ios-sim" if force_sim else "aarch64-apple-ios"
    if force_sim:
        dev_flag = [] if _has_device_flag(extra) else ["-d", "apple_ios_simulator"]
    elif any(tok in joined for tok in ("--simulator", "apple_ios_simulator", "iPhone", "iPad", "simulator")):
        arch = "aarch64-apple-ios-sim"
        codesign_flag = ["--no-codesign"]
    elif not _has_device_flag(extra):
        phys = _first_flutter_physical_ios_id(flutter, env)
        dev_flag = ["-d", phys] if phys else ["-d", "apple_ios_simulator"]
        arch = "aarch64-apple-ios" if phys else "aarch64-apple-ios-sim"
        codesign_flag = [] if phys else ["--no-codesign"]
    if not force_sim:
        _ensure_target_ffi(root, arch)
    return _run([flutter, "run", *dev_flag, *codesign_flag, *extra], cwd=root / "app", env=env, check=False).returncode


def cmd_phone_devices(root: Path) -> int:
    print("=== Android Devices (ADB) ===")
    adb = resolve_adb_binary()
    if adb:
        _run([adb, "devices", "-l"], cwd=root, check=False)
    else:
        print("adb not found")
    if sys.platform == "darwin" and shutil.which("xcrun"):
        print("\n=== iOS Devices (devicectl) ===")
        _run(["xcrun", "devicectl", "list", "devices"], cwd=root, check=False)
    print("\n=== Flutter Mobile Devices ===")
    flutter, env = _require_flutter(dict(os.environ))
    proc = subprocess.run([flutter, "devices"], cwd=root, env=env, capture_output=True, text=True, check=False)
    matched = [ln for ln in proc.stdout.splitlines() if "•" in ln and any(k in ln.lower() for k in ("mobile", "android", "ios"))]
    print("\n".join(matched) if matched else "No mobile devices detected by flutter")
    return 0


def cmd_phone_dispatch(root: Path, action: str, extra: list[str], destination: str = "screenshot.png") -> int:
    adb = resolve_adb_binary()
    adb_dev = _first_adb_device(adb)
    if action == "build":
        if adb_dev or sys.platform != "darwin":
            _ensure_target_ffi(root, "aarch64-linux-android")
            return cmd_android_build_pkg(root, "apk-release", extra)
        flutter, env = _require_flutter(dict(os.environ))
        return _ensure_ios_ffi_and_build(root, simulator=_first_flutter_physical_ios_id(flutter, env) is None, extra=extra)
    if adb_dev and adb:
        if action == "run":
            _ensure_target_ffi(root, "aarch64-linux-android")
            return cmd_android_run(root, extra)
        if action == "install":
            return cmd_android_install(root, extra)
        if action == "launch":
            return cmd_android_launch(root)
        if action == "logs":
            return cmd_android_logs(root, extra)
        if action == "screenshot":
            proc = subprocess.run([adb, "-s", adb_dev, "exec-out", "screencap", "-p"], capture_output=True, check=False)
            if proc.returncode == 0:
                Path(destination).write_bytes(proc.stdout)
            return proc.returncode
        if action == "reinstall":
            _run([adb, "-s", adb_dev, "uninstall", BUNDLE_ID], cwd=root, check=False)
            return cmd_android_install(root, extra)
    if sys.platform == "darwin":
        if action == "run":
            return cmd_ios_run(root, extra, force_sim=False)
        if action == "install":
            return cmd_ios_install(root, extra)
        if action == "launch":
            return cmd_ios_launch(root)
        if action == "logs":
            return cmd_ios_logs(root, extra)
        if action == "screenshot":
            return cmd_ios_screenshot(root, destination)
        if action == "reinstall":
            phys_id = _first_physical_ios_devicectl_id()
            if phys_id:
                _run(["xcrun", "devicectl", "device", "uninstall", "app", "--device", phys_id, BUNDLE_ID], cwd=root, check=False)
            return cmd_ios_install(root, extra)
    if action == "reinstall":
        print("phone-reinstall currently supports Android devices via ADB and iOS devices via devicectl.")
        return 0
    print("Error: No attached phone detected.", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root directory.")
    sub = parser.add_subparsers(dest="task", required=True)
    for name in ("fmt-justfile", "fmt-toml", "fmt-json", "fmt-md", "flutter-fmt"):
        sub.add_parser(name).add_argument("--check", action="store_true")
    for name in (
        "clean-gradle", "clean", "sync-landing", "lint-toml", "lint-json", "lint-md",
        "build-web-app", "pack-web", "app-run", "build-desktop", "app-lint", "flutter-lint",
        "android-run", "android-install", "android-launch", "android-logs",
        "ios-install", "ios-launch", "ios-logs", "ios-run", "ios-sim-run",
        "phone-devices", "phone-build", "phone-run", "phone-install",
        "phone-launch", "phone-logs", "phone-reinstall",
    ):
        sub.add_parser(name)
    sub.add_parser("android-build-pkg").add_argument("kind", choices=("apk-release", "apk-debug", "aab-release"))
    sub.add_parser("ios-test-e2e").add_argument("test_target")
    for name in ("ios-screenshot", "phone-screenshot"):
        sub.add_parser(name).add_argument("destination", nargs="?", default="screenshot.png")
    return parser


def main(argv: list[str] | None = None) -> int:
    args, raw_extra = build_parser().parse_known_args(argv)
    extra = _strip_separator(raw_extra)
    root = args.root.resolve()
    task: str = args.task
    if task == "clean-gradle":
        return cmd_clean_gradle(root)
    if task == "clean":
        return cmd_clean(root)
    if task == "sync-landing":
        pack_web.sync_landing_into_app_web(root)
        return 0
    if task == "fmt-justfile":
        return cmd_fmt_justfile(root, args.check)
    if task == "fmt-toml":
        return cmd_toml(root, "check" if args.check else "fmt")
    if task == "lint-toml":
        return cmd_toml(root, "lint")
    if task == "fmt-json":
        return cmd_prettier(root, ".json", "JSON", args.check)
    if task == "lint-json":
        return cmd_lint_json(root)
    if task == "fmt-md":
        return cmd_prettier(root, ".md", "Markdown", args.check)
    if task == "lint-md":
        return cmd_lint_md(root)
    if task == "build-web-app":
        return cmd_build_web_app(root, extra)
    if task == "pack-web":
        return cmd_pack_web(root, extra)
    if task == "app-run":
        return cmd_app_run(root, extra)
    if task == "build-desktop":
        return cmd_build_desktop(root, extra)
    if task == "app-lint":
        return cmd_app_lint(root)
    if task == "flutter-lint":
        return cmd_flutter_lint(root)
    if task == "flutter-fmt":
        return cmd_flutter_fmt(root, args.check)
    if task == "android-build-pkg":
        return cmd_android_build_pkg(root, args.kind, extra)
    if task == "android-run":
        return cmd_android_run(root, extra)
    if task == "android-install":
        return cmd_android_install(root, extra)
    if task == "android-launch":
        return cmd_android_launch(root)
    if task == "android-logs":
        return cmd_android_logs(root, extra)
    if task == "ios-install":
        return cmd_ios_install(root, extra)
    if task == "ios-launch":
        return cmd_ios_launch(root)
    if task == "ios-logs":
        return cmd_ios_logs(root, extra)
    if task == "ios-screenshot":
        return cmd_ios_screenshot(root, args.destination)
    if task == "ios-run":
        return cmd_ios_run(root, extra, force_sim=False)
    if task == "ios-sim-run":
        return cmd_ios_run(root, extra, force_sim=True)
    if task == "ios-test-e2e":
        return cmd_ios_test_e2e(root, args.test_target, extra)
    if task == "phone-devices":
        return cmd_phone_devices(root)
    if task.startswith("phone-"):
        return cmd_phone_dispatch(root, task.removeprefix("phone-"), extra, destination=getattr(args, "destination", "screenshot.png"))
    return 1


if __name__ == "__main__":
    sys.exit(main())
