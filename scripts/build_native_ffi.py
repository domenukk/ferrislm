#!/usr/bin/env python3
"""Cross-platform native libflm_ffi build and packaging script (L84.G.2).

Supports building and packaging `flm-ffi` (or `flm-cli`) across:
- Host native desktop (`--platform host`, default when called from CMake)
- Linux desktop (`--platform linux` -> `app/build/native/libflm_ffi.so`)
- macOS desktop (`--platform macos` -> `app/build/native/libflm_ffi.dylib`)
- Windows desktop (`--platform windows` / `--target x86_64-pc-windows-gnu` -> `app/build/native/flm_ffi.dll`)
- Android (`--platform android` / `--target aarch64-linux-android` -> `app/android/app/src/main/jniLibs/<abi>/libflm_ffi.so`)
- iOS / iOS Simulator (`--platform ios` / `--target aarch64-apple-ios` -> `target/<target>/release/libflm_ffi.a`)
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ANDROID_PAGE_SIZE_RUSTFLAG = "-C link-arg=-Wl,-z,max-page-size=16384"
# Bounds for automatic `CARGO_BUILD_JOBS` when the caller does not set it explicitly.
MIN_DEFAULT_CARGO_BUILD_JOBS = 4
MAX_DEFAULT_CARGO_BUILD_JOBS = 16
# Source suffixes whose modification invalidates a staged native library under `--ensure`.
STALENESS_SUFFIXES = {".rs", ".wgsl", ".toml", ".md"}
# Directories scanned (recursively) for staleness, relative to the repository root.
STALENESS_ROOTS = ("crates", "src")
# Top-level files scanned for staleness, relative to the repository root.
STALENESS_FILES = ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml")
BYTES_PER_MIB = 1024 * 1024
APPLE_STATICLIB_SIZE_AUDIT_WARN_MIB = 512
APPLE_STATICLIB_SIZE_AUDIT_WARN_BYTES = APPLE_STATICLIB_SIZE_AUDIT_WARN_MIB * BYTES_PER_MIB
APPLE_STRIP_DEBUG_FLAG = "-S"
SKIP_STATICLIB_STRIP_ENV = "FLM_SKIP_STATICLIB_STRIP"
DEFAULT_IPHONEOS_DEPLOYMENT_TARGET = "17.0"


def default_target_dir(repo_root: Path, target: str | None) -> Path:
    """Return a per-target-family cargo target directory.

    Cross builds get their own directory so an Android, iOS, or Windows build never holds the
    `target/` build-directory lock that host `cargo check` / `cargo test` need, and vice versa.
    Host builds share `target/` with `just build` / `just test`.
    """
    if target is None:
        return repo_root / "target"
    if "android" in target:
        return repo_root / "target" / "android-build"
    if "ios" in target:
        return repo_root / "target" / "ios-build"
    if "windows" in target and "windows" not in platform.system().lower():
        return repo_root / "target" / "windows-build"
    return repo_root / "target"


def newest_source_mtime(repo_root: Path) -> float:
    """Return the newest mtime across Rust, WGSL, and Cargo manifests that feed native builds."""
    newest = 0.0
    for name in STALENESS_FILES:
        path = repo_root / name
        if path.is_file():
            newest = max(newest, path.stat().st_mtime)
    for root_name in STALENESS_ROOTS:
        root = repo_root / root_name
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in {"target", "node_modules", ".git"}]
            for filename in filenames:
                if Path(filename).suffix in STALENESS_SUFFIXES:
                    newest = max(newest, os.stat(os.path.join(dirpath, filename)).st_mtime)
    return newest



def resolve_java_home() -> str:
    """Resolve a JDK 21 or 17 directory across macOS, Linux, and Windows."""
    env_jh = os.environ.get("JAVA_HOME", "").strip()
    if env_jh and Path(env_jh).is_dir():
        return env_jh

    java_home_bin = Path("/usr/libexec/java_home")
    if java_home_bin.is_file() and os.access(java_home_bin, os.X_OK):
        for ver in ("21", "17"):
            res = subprocess.run(
                [str(java_home_bin), "-v", ver],
                capture_output=True,
                text=True,
                check=False,
            )
            cand = res.stdout.strip()
            if res.returncode == 0 and cand and Path(cand).is_dir():
                return cand
        res = subprocess.run(
            [str(java_home_bin)],
            capture_output=True,
            text=True,
            check=False,
        )
        cand = res.stdout.strip()
        if res.returncode == 0 and cand and Path(cand).is_dir():
            return cand

    search_roots = [
        Path("/usr/lib/jvm"),
        Path("/opt/java"),
        Path.home() / ".sdkman" / "candidates" / "java",
    ]
    patterns = ("java-21*", "jdk-21*", "temurin-21*", "java-17*", "jdk-17*", "openjdk*")
    for root in search_roots:
        if not root.is_dir():
            continue
        for pat in patterns:
            for cand in sorted(root.glob(pat), reverse=True):
                if cand.is_dir() and (cand / "bin" / "java").exists():
                    return str(cand)
    return ""


def _version_sort_key(path: Path) -> tuple[int, ...]:
    parts = re.split(r"[.\-_]", path.name)
    return tuple(int(p) if p.isdigit() else 0 for p in parts)


def read_local_properties_sdk_dir(repo_root: Path) -> Path | None:
    """Read `sdk.dir` from `app/android/local.properties` if present."""
    local_props = repo_root / "app" / "android" / "local.properties"
    if not local_props.is_file():
        return None
    for raw_line in local_props.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if line.startswith("sdk.dir="):
            val = line.split("=", 1)[1].strip().replace("\\:", ":").replace("\\\\", "\\")
            if val and Path(val).is_dir():
                return Path(val)
    return None


def resolve_android_ndk(repo_root: Path) -> Path:
    """Discover Android NDK root directory from env vars, local.properties, or standard SDK paths."""
    for env_key in ("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val and (Path(val) / "toolchains" / "llvm" / "prebuilt").is_dir():
            return Path(val)

    sdk_candidates: list[Path] = []
    local_sdk = read_local_properties_sdk_dir(repo_root)
    if local_sdk is not None:
        sdk_candidates.append(local_sdk)

    for env_key in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            sdk_candidates.append(Path(val))

    home = Path.home()
    sdk_candidates.extend(
        [
            home / "android-sdk",
            home / "Android" / "Sdk",
            home / "Library" / "Android" / "sdk",
            Path("/opt/android-sdk"),
            Path("/usr/local/lib/android/sdk"),
        ]
    )
    local_appdata = os.environ.get("LOCALAPPDATA", "").strip()
    if local_appdata:
        sdk_candidates.append(Path(local_appdata) / "Android" / "Sdk")

    for sdk_dir in sdk_candidates:
        ndk_parent = sdk_dir / "ndk"
        if not ndk_parent.is_dir():
            continue
        valid_ndks = [
            cand
            for cand in ndk_parent.iterdir()
            if cand.is_dir() and (cand / "toolchains" / "llvm" / "prebuilt").is_dir()
        ]
        if valid_ndks:
            valid_ndks.sort(key=_version_sort_key, reverse=True)
            return valid_ndks[0]

    raise RuntimeError(
        "Android NDK not found. Set ANDROID_NDK_HOME, ANDROID_HOME, or sdk.dir in app/android/local.properties."
    )


def configure_android_env(repo_root: Path, target: str, env: dict[str, str]) -> None:
    """Populate Cargo/CC/AR environment variables and 16 KiB page-size RUSTFLAGS for Android."""
    ndk_root = resolve_android_ndk(repo_root)
    prebuilt_dir = ndk_root / "toolchains" / "llvm" / "prebuilt"
    host_dirs = sorted(d for d in prebuilt_dir.iterdir() if d.is_dir())
    if not host_dirs:
        raise RuntimeError(f"No LLVM prebuilt host directory found in {prebuilt_dir}")
    ndk_bin = host_dirs[0] / "bin"

    if target == "aarch64-linux-android":
        prefix = "aarch64-linux-android"
        cargo_var = "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"
        cc_suffix = "aarch64_linux_android"
    elif target == "x86_64-linux-android":
        prefix = "x86_64-linux-android"
        cargo_var = "CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER"
        cc_suffix = "x86_64_linux_android"
    else:
        raise RuntimeError(f"Unsupported Android target: {target}")

    preferred = ndk_bin / f"{prefix}29-clang"
    if preferred.is_file():
        clang_bin = preferred
    else:
        cands = [
            p
            for p in ndk_bin.glob(f"{prefix}*-clang*")
            if "++" not in p.name and p.is_file()
        ]
        if not cands:
            raise RuntimeError(f"Clang toolchain for {target} not found in {ndk_bin}")
        cands.sort(key=_version_sort_key)
        clang_bin = cands[-1]

    clang_str = str(clang_bin)
    clangxx_str = (
        clang_str[:-4] + "++.cmd" if clang_str.endswith(".cmd") else clang_str + "++"
    )
    ar_name = "llvm-ar.exe" if clang_str.endswith(".cmd") else "llvm-ar"
    ar_str = str(ndk_bin / ar_name)

    env["ANDROID_NDK_HOME"] = str(ndk_root)
    env[cargo_var] = clang_str
    env[f"CC_{cc_suffix}"] = clang_str
    env[f"CXX_{cc_suffix}"] = clangxx_str
    env[f"AR_{cc_suffix}"] = ar_str

    existing_rustflags = env.get("RUSTFLAGS", "").strip()
    if ANDROID_PAGE_SIZE_RUSTFLAG not in existing_rustflags:
        env["RUSTFLAGS"] = f"{existing_rustflags} {ANDROID_PAGE_SIZE_RUSTFLAG}".strip()


MOLTENVK_RELEASE_TAG = "v1.4.2"
MOLTENVK_RELEASE_TAR_URL = (
    f"https://github.com/KhronosGroup/MoltenVK/releases/download/{MOLTENVK_RELEASE_TAG}/MoltenVK-macos.tar"
)
MOLTENVK_RELEASE_TAR_SHA256 = (
    "f95765a6229cb7b915990a2890ce12ebe36a730b021545d3d52ae69ce4c4024e"
)

APPLE_CLANG_TRIPLES: dict[str, str] = {
    "aarch64-apple-darwin": "arm64-apple-macos11.0",
    "x86_64-apple-darwin": "x86_64-apple-macos11.0",
    "aarch64-apple-ios": "arm64-apple-ios14.0",
    "aarch64-apple-ios-sim": "arm64-apple-ios14.0-simulator",
    "x86_64-apple-ios": "x86_64-apple-ios14.0-simulator",
}

APPLE_TBD_TARGETS = (
    "[ arm64-macos, x86_64-macos, arm64-ios, arm64-ios-simulator, x86_64-ios-simulator ]"
)

APPLE_TBD_DYLIBS: tuple[tuple[str, str], ...] = (
    ("libSystem.tbd", "/usr/lib/libSystem.B.dylib"),
    ("libSystem.B.tbd", "/usr/lib/libSystem.B.dylib"),
    ("libc.tbd", "/usr/lib/libSystem.B.dylib"),
    ("libm.tbd", "/usr/lib/libSystem.B.dylib"),
    ("libobjc.tbd", "/usr/lib/libobjc.A.dylib"),
    ("libobjc.A.tbd", "/usr/lib/libobjc.A.dylib"),
    ("libiconv.tbd", "/usr/lib/libiconv.2.dylib"),
    ("libresolv.tbd", "/usr/lib/libresolv.9.dylib"),
    ("libc++.tbd", "/usr/lib/libc++.1.dylib"),
    ("libc++abi.tbd", "/usr/lib/libc++abi.dylib"),
)

APPLE_TBD_FRAMEWORKS: tuple[str, ...] = (
    "CoreFoundation",
    "Foundation",
    "IOKit",
    "Security",
    "SystemConfiguration",
)

APPLE_CROSS_HEADERS: dict[str, str] = {
    "TargetConditionals.h": """#ifndef __TARGETCONDITIONALS__
#define __TARGETCONDITIONALS__
#define TARGET_OS_MAC 1
#if defined(__aarch64__) || defined(__arm64__)
#define TARGET_CPU_ARM64 1
#define TARGET_CPU_X86_64 0
#else
#define TARGET_CPU_ARM64 0
#define TARGET_CPU_X86_64 1
#endif
#if defined(__ENVIRONMENT_IPHONE_OS_VERSION_MIN_REQUIRED__)
#define TARGET_OS_IPHONE 1
#define TARGET_OS_IOS 1
#define TARGET_OS_OSX 0
#else
#define TARGET_OS_IPHONE 0
#define TARGET_OS_IOS 0
#define TARGET_OS_OSX 1
#endif
#endif
""",
    "string.h": """#ifndef _APPLE_CROSS_STRING_H
#define _APPLE_CROSS_STRING_H
#include <stddef.h>
void *memcpy(void *dst, const void *src, size_t n);
void *memmove(void *dst, const void *src, size_t n);
void *memset(void *s, int c, size_t n);
int memcmp(const void *s1, const void *s2, size_t n);
void *memchr(const void *s, int c, size_t n);
size_t strlen(const char *s);
int strcmp(const char *s1, const char *s2);
int strncmp(const char *s1, const char *s2, size_t n);
#endif
""",
    "stdlib.h": """#ifndef _APPLE_CROSS_STDLIB_H
#define _APPLE_CROSS_STDLIB_H
#include <stddef.h>
void *malloc(size_t size);
void *calloc(size_t count, size_t size);
void *realloc(void *ptr, size_t size);
void free(void *ptr);
void abort(void);
#endif
""",
    "assert.h": """#ifndef _APPLE_CROSS_ASSERT_H
#define _APPLE_CROSS_ASSERT_H
#define assert(e) ((void)0)
#endif
""",
    "errno.h": """#ifndef _APPLE_CROSS_ERRNO_H
#define _APPLE_CROSS_ERRNO_H
extern int *__error(void);
#define errno (*__error())
#endif
""",
    "inttypes.h": """#ifndef _APPLE_CROSS_INTTYPES_H
#define _APPLE_CROSS_INTTYPES_H
#include <stdint.h>
#endif
""",
    "stdio.h": """#ifndef _APPLE_CROSS_STDIO_H
#define _APPLE_CROSS_STDIO_H
#include <stddef.h>
#include <stdarg.h>
typedef struct __sFILE FILE;
extern FILE *__stderrp;
extern FILE *__stdoutp;
#define stderr __stderrp
#define stdout __stdoutp
int fprintf(FILE *stream, const char *format, ...);
int printf(const char *format, ...);
int snprintf(char *str, size_t size, const char *format, ...);
int vsnprintf(char *str, size_t size, const char *format, va_list ap);
#endif
""",
    "os/log.h": """#ifndef _APPLE_CROSS_OS_LOG_H
#define _APPLE_CROSS_OS_LOG_H
#include <stdint.h>
typedef void *os_log_t;
typedef uint8_t os_log_type_t;
extern struct os_log_s _os_log_default;
#define OS_LOG_DEFAULT ((os_log_t)&_os_log_default)
#define os_log_with_type(log, type, fmt, ...) ((void)(log), (void)(type), (void)(fmt))
#define os_log_debug(log, fmt, ...) ((void)(log), (void)(fmt))
#define os_log_info(log, fmt, ...) ((void)(log), (void)(fmt))
#define os_log(log, fmt, ...) ((void)(log), (void)(fmt))
#define os_log_error(log, fmt, ...) ((void)(log), (void)(fmt))
#define os_log_fault(log, fmt, ...) ((void)(log), (void)(fmt))
#endif
""",
}


def _render_tapi_tbd(install_name: str) -> str:
    return (
        "--- !tapi-tbd\n"
        "tbd-version:     4\n"
        f"targets:         {APPLE_TBD_TARGETS}\n"
        f"install-name:    '{install_name}'\n"
        "exports:\n"
        f"  - targets:     {APPLE_TBD_TARGETS}\n"
        "    symbols:     [ ___chkstk_darwin, _dyld_stub_binder ]\n"
        "...\n"
    )


def _write_apple_cross_sdk(sdk_dir: Path) -> tuple[Path, Path, Path]:
    inc_dir = sdk_dir / "usr" / "include"
    lib_dir = sdk_dir / "usr" / "lib"
    frameworks_dir = sdk_dir / "System" / "Library" / "Frameworks"
    inc_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)
    frameworks_dir.mkdir(parents=True, exist_ok=True)

    for rel_path, body in APPLE_CROSS_HEADERS.items():
        header_path = inc_dir / rel_path
        header_path.parent.mkdir(parents=True, exist_ok=True)
        header_path.write_text(body, encoding="utf-8")

    for tbd_filename, install_name in APPLE_TBD_DYLIBS:
        (lib_dir / tbd_filename).write_text(_render_tapi_tbd(install_name), encoding="utf-8")

    for fw_name in APPLE_TBD_FRAMEWORKS:
        fw_dir = frameworks_dir / f"{fw_name}.framework"
        fw_dir.mkdir(parents=True, exist_ok=True)
        install_name = f"/System/Library/Frameworks/{fw_name}.framework/{fw_name}"
        (fw_dir / f"{fw_name}.tbd").write_text(_render_tapi_tbd(install_name), encoding="utf-8")

    return inc_dir, lib_dir, frameworks_dir


def configure_apple_cross_env(target_dir: Path, target: str, env: dict[str, str]) -> None:
    """Configure clang, lld Mach-O stub SDK, and llvm-ar when cross-compiling to Apple targets from non-macOS."""
    if shutil.which("xcrun") is not None:
        return
    sdk_dir = target_dir / "apple-cross-sdk"
    inc_dir, lib_dir, frameworks_dir = _write_apple_cross_sdk(sdk_dir)

    clang_triple = APPLE_CLANG_TRIPLES.get(target, target)
    cc_suffix = target.replace("-", "_")
    env.setdefault("SDKROOT", str(sdk_dir))
    env.setdefault("IPHONEOS_DEPLOYMENT_TARGET", DEFAULT_IPHONEOS_DEPLOYMENT_TARGET)
    env.setdefault("MACOSX_DEPLOYMENT_TARGET", "11.0")

    clang_bin = shutil.which("clang")
    ar_bin = shutil.which("llvm-ar")
    lld_bin = shutil.which("ld64.lld") or shutil.which("ld.lld")

    if clang_bin is not None:
        env.setdefault(f"CC_{cc_suffix}", clang_bin)
        env.setdefault(
            f"CFLAGS_{cc_suffix}",
            f"-target {clang_triple} -isysroot {sdk_dir} -I{inc_dir}",
        )
    if ar_bin is not None:
        env.setdefault(f"AR_{cc_suffix}", ar_bin)

    if clang_bin is not None and lld_bin is not None:
        linker_script = sdk_dir / f"apple-ld-{target}.sh"
        linker_script.write_text(
            "#!/bin/sh\n"
            f'exec "{clang_bin}" -target {clang_triple} -fuse-ld=lld '
            f'-isysroot "{sdk_dir}" -L"{lib_dir}" -F"{frameworks_dir}" '
            '-Wl,-undefined,dynamic_lookup "$@"\n',
            encoding="utf-8",
        )
        linker_script.chmod(0o755)
        env.setdefault(f"CARGO_TARGET_{cc_suffix.upper()}_LINKER", str(linker_script))


def ensure_moltenvk(
    repo_root: Path,
    dest_dirs: list[Path],
    force_fetch: bool = False,
    require: bool = False,
) -> Path | None:
    """Locate or auto-download universal macOS `libMoltenVK.dylib` and stage it for bundling."""
    import hashlib
    import tarfile
    import tempfile
    import urllib.request

    cache_path = Path.home() / ".cache" / "flm" / "moltenvk" / "libMoltenVK.dylib"
    native_stage = repo_root / "app" / "build" / "native" / "libMoltenVK.dylib"

    candidates: list[Path] = []
    custom_env = os.environ.get("FLM_MOLTENVK_PATH", "").strip()
    if custom_env:
        custom_path = Path(custom_env)
        if not custom_path.is_file() or custom_path.stat().st_size == 0:
            print(
                f"ERROR: FLM_MOLTENVK_PATH points to missing or empty file: {custom_path}",
                file=sys.stderr,
            )
            return None
        candidates.append(custom_path)
    vulkan_sdk = os.environ.get("VULKAN_SDK", "").strip()
    if vulkan_sdk:
        candidates.append(Path(vulkan_sdk) / "lib" / "libMoltenVK.dylib")
        candidates.append(Path(vulkan_sdk) / "macOS" / "lib" / "libMoltenVK.dylib")
    candidates.extend(
        [
            native_stage,
            cache_path,
            Path("/opt/homebrew/lib/libMoltenVK.dylib"),
            Path("/usr/local/lib/libMoltenVK.dylib"),
            Path("/opt/local/lib/libMoltenVK.dylib"),
        ]
    )

    found: Path | None = None
    if not force_fetch:
        for cand in candidates:
            if cand.is_file() and cand.stat().st_size > 0:
                found = cand
                break

    if found is None:
        custom_url = os.environ.get("FLM_MOLTENVK_URL", "").strip()
        url = custom_url or MOLTENVK_RELEASE_TAR_URL
        custom_sha256 = os.environ.get("FLM_MOLTENVK_SHA256", "").strip().lower()
        strict = require or bool(custom_url) or bool(custom_sha256)
        print(f"==> Downloading universal macOS libMoltenVK.dylib from {url}...", flush=True)
        try:
            if not url.startswith("https://"):
                raise RuntimeError(f"Refusing non-HTTPS MoltenVK download URL: {url}")
            if custom_url and custom_url != MOLTENVK_RELEASE_TAR_URL and not custom_sha256:
                raise RuntimeError(
                    "FLM_MOLTENVK_SHA256 must be set when overriding FLM_MOLTENVK_URL"
                )
            expected_sha256 = custom_sha256 or MOLTENVK_RELEASE_TAR_SHA256
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as tmp_dir:
                tar_path = Path(tmp_dir) / "MoltenVK-macos.tar"
                urllib.request.urlretrieve(url, tar_path)
                actual_sha256 = hashlib.sha256(tar_path.read_bytes()).hexdigest()
                if actual_sha256 != expected_sha256:
                    raise RuntimeError(
                        f"MoltenVK archive SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
                    )
                with tarfile.open(tar_path, "r:*") as tf:
                    dylib_member = next(
                        (
                            m
                            for m in tf.getmembers()
                            if m.name.endswith("macOS/libMoltenVK.dylib")
                            or m.name.endswith("/libMoltenVK.dylib")
                        ),
                        None,
                    )
                    if dylib_member is None:
                        raise RuntimeError("libMoltenVK.dylib not found inside archive")
                    extracted = tf.extractfile(dylib_member)
                    if extracted is None:
                        raise RuntimeError("Failed to extract libMoltenVK.dylib stream")
                    cache_path.write_bytes(extracted.read())
            found = cache_path
            print(
                f"==> Cached verified libMoltenVK.dylib at {cache_path} ({cache_path.stat().st_size} bytes, sha256={expected_sha256})",
                flush=True,
            )
        except Exception as err:  # noqa: BLE001
            if strict:
                print(
                    f"ERROR: Failed to fetch or verify libMoltenVK.dylib: {err}",
                    file=sys.stderr,
                )
                return None
            print(
                f"==> Note: Could not auto-download libMoltenVK.dylib ({err}); "
                "macOS will use built-in native Metal via wgpu automatically.",
                flush=True,
            )
            return None

    stage_targets = [native_stage.parent, *dest_dirs]
    seen: set[Path] = set()
    for d_dir in stage_targets:
        resolved_dir = d_dir.resolve()
        if resolved_dir in seen:
            continue
        seen.add(resolved_dir)
        d_dir.mkdir(parents=True, exist_ok=True)
        dest_file = d_dir / "libMoltenVK.dylib"
        if found.resolve() != dest_file.resolve():
            if dest_file.is_file():
                try:
                    dest_file.unlink()
                except OSError as err:
                    print(f"WARNING: could not remove stale {dest_file}: {err}", file=sys.stderr)
            shutil.copy2(found, dest_file)
        rel = dest_file.relative_to(repo_root) if dest_file.is_relative_to(repo_root) else dest_file
        print(f"Staged MoltenVK -> {rel} ({dest_file.stat().st_size} bytes)", flush=True)
    return found


def resolve_platform_target(platform_arg: str | None, target_arg: str | None) -> str | None:
    """Map `--platform` shorthand to a canonical Rust target triple when needed."""
    if target_arg:
        return target_arg
    if not platform_arg or platform_arg == "host":
        return None
    host_sys = platform.system().lower()
    if platform_arg == "android":
        return "aarch64-linux-android"
    if platform_arg == "ios":
        return "aarch64-apple-ios"
    if platform_arg == "ios-sim":
        return "aarch64-apple-ios-sim"
    if platform_arg == "windows":
        if "windows" in host_sys:
            return None
        return "x86_64-pc-windows-gnu"
    if platform_arg == "linux":
        if "linux" in host_sys:
            return None
        return "x86_64-unknown-linux-gnu"
    if platform_arg == "macos":
        if "darwin" in host_sys:
            return None
        return "aarch64-apple-darwin"
    raise ValueError(f"Unknown platform: {platform_arg}")


def expected_library_filenames(target: str | None) -> list[str]:
    """Return candidate library filenames produced for the given target (or host)."""
    if target:
        if "android" in target or "linux" in target:
            return ["libflm_ffi.so"]
        if "windows" in target:
            return ["flm_ffi.dll", "libflm_ffi.dll"]
        if "ios" in target:
            return ["libflm_ffi.a"]
        if "darwin" in target:
            return ["libflm_ffi.dylib", "libflm_ffi.a"]
    system = platform.system().lower()
    if "darwin" in system:
        return ["libflm_ffi.dylib"]
    if "windows" in system:
        return ["flm_ffi.dll", "libflm_ffi.dll"]
    return ["libflm_ffi.so"]


def android_abi_dir(target: str) -> str:
    if target == "aarch64-linux-android":
        return "arm64-v8a"
    if target == "x86_64-linux-android":
        return "x86_64"
    return "arm64-v8a"


def canonical_destinations(
    repo_root: Path,
    target: str | None,
    profile_dir_name: str,
    out_dir_arg: str | None,
) -> list[Path]:
    """Return destination directories where built `flm-ffi` artifacts should be staged."""
    if out_dir_arg:
        return [Path(out_dir_arg).resolve()]
    dests: list[Path] = []
    if target and "android" in target:
        abi = android_abi_dir(target)
        dests.append(repo_root / "app" / "android" / "app" / "src" / "main" / "jniLibs" / abi)
        dests.append(repo_root / "target" / target / profile_dir_name)
    elif target and ("ios" in target or ("darwin" in target and "darwin" not in platform.system().lower())):
        dests.append(repo_root / "target" / target / profile_dir_name)
        dests.append(repo_root / "app" / "build" / "native")
    else:
        dests.append(repo_root / "app" / "build" / "native")
        dests.append(repo_root / "target" / profile_dir_name)
        if target:
            dests.append(repo_root / "target" / target / profile_dir_name)
    return dests


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and bundle native libflm_ffi across desktop and mobile targets"
    )
    parser.add_argument(
        "--profile",
        choices=["debug", "release"],
        default="debug",
        help="Cargo build profile (default: debug)",
    )
    parser.add_argument(
        "--platform",
        choices=["host", "linux", "macos", "windows", "android", "ios", "ios-sim"],
        default=None,
        help="Target platform shorthand",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Explicit Rust target triple (e.g. aarch64-linux-android, x86_64-pc-windows-gnu)",
    )
    parser.add_argument(
        "--package",
        type=str,
        default="flm-ffi",
        help="Cargo package to build (default: flm-ffi)",
    )
    parser.add_argument(
        "--features",
        type=str,
        default=None,
        help="Optional Cargo features to enable",
    )
    parser.add_argument(
        "--ensure",
        action="store_true",
        help="Skip compilation if the output library already exists and FLM_FORCE_RUST_BUILD!=1",
    )
    parser.add_argument(
        "--no-universal",
        action="store_true",
        help="Build a single-architecture binary rather than a universal macOS binary",
    )
    parser.add_argument(
        "--print-java-home",
        action="store_true",
        help="Print resolved JDK 21/17 JAVA_HOME and exit",
    )
    parser.add_argument(
        "--fetch-moltenvk",
        action="store_true",
        help="Locate or auto-download universal macOS libMoltenVK.dylib into app/build/native/ and exit",
    )
    parser.add_argument(
        "--require-moltenvk",
        action="store_true",
        help="Fail with a non-zero exit code if macOS libMoltenVK.dylib cannot be located or verified",
    )
    parser.add_argument(
        "--target-dir",
        type=str,
        default=None,
        help="Explicit cargo target directory override",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output destination directory override",
    )
    parser.add_argument(
        "--no-strip-staticlib",
        action="store_true",
        help=(
            "Skip running Apple `strip -S` debug-symbol stripping on staged release `.a` "
            "staticlib archives (can also be set via FLM_SKIP_STATICLIB_STRIP=1)"
        ),
    )
    return parser.parse_args(argv)


def _format_mib(num_bytes: int) -> str:
    return f"{num_bytes / BYTES_PER_MIB:.1f} MiB"


def _resolve_apple_strip_cmd() -> list[str] | None:
    """Resolve the safest Mach-O debug-strip command on macOS.

    Prefer `llvm-strip -S` over Apple `cctools` `strip -S` because Apple `strip -S`
    strips ThinLTO `.llvm.<hash>` disambiguator suffixes on `private external` symbols
    inside `.a` archives, causing duplicate-symbol link errors under `-force_load` when
    `codegen-units > 1`.
    """
    llvm_strip_bin = shutil.which("llvm-strip")
    if llvm_strip_bin:
        return [llvm_strip_bin, APPLE_STRIP_DEBUG_FLAG]
    xcrun_bin = shutil.which("xcrun")
    if xcrun_bin:
        probe = subprocess.run(
            [xcrun_bin, "--find", "llvm-strip"],
            capture_output=True,
            text=True,
            check=False,
        )
        found = probe.stdout.strip()
        if probe.returncode == 0 and found:
            return [found, APPLE_STRIP_DEBUG_FLAG]
        return [xcrun_bin, "strip", APPLE_STRIP_DEBUG_FLAG]
    strip_bin = shutil.which("strip")
    if strip_bin:
        return [strip_bin, APPLE_STRIP_DEBUG_FLAG]
    return None


def _is_llvm_strip_cmd(strip_cmd: list[str]) -> bool:
    return bool(strip_cmd) and Path(strip_cmd[0]).name.startswith("llvm-strip")


def _count_archive_duplicate_defined_symbols(archive_path: Path) -> int:
    """Return the count of duplicate defined external symbols in a static archive."""
    nm_bin = shutil.which("nm")
    xcrun_bin = shutil.which("xcrun")
    if xcrun_bin:
        nm_cmd = [xcrun_bin, "nm", "-g", "-U", "--defined-only", str(archive_path)]
    elif nm_bin:
        nm_cmd = [nm_bin, "-g", "-U", "--defined-only", str(archive_path)]
    else:
        return 0
    res = subprocess.run(nm_cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return 0
    seen: set[str] = set()
    dups: set[str] = set()
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[-2] in {"T", "D", "R", "S"}:
            sym = parts[-1]
            if sym in seen:
                dups.add(sym)
            else:
                seen.add(sym)
    return len(dups)


def strip_apple_staticlib_debug_symbols(
    archive_path: Path,
    *,
    enabled: bool = True,
    host_system: str | None = None,
) -> tuple[int, int, bool]:
    """Strip DWARF debug symbols (`-S`) from a staged Apple release `.a` archive.

    Rust `[profile.release]` (`lto = "thin"`, `strip = "symbols"`) strips final linked
    executables/dylibs but leaves object-level DWARF sections (e.g. from prebuilt stdlib)
    inside staticlib `.a` archives. Prefers `llvm-strip -S` (which preserves ThinLTO
    `.llvm.<hash>` suffixes across codegen units); when falling back to Apple `strip -S`,
    verifies no duplicate defined external symbols were introduced before replacing the
    staged archive.

    Returns `(before_bytes, after_bytes, stripped)`.
    """
    if not archive_path.is_file() or archive_path.suffix != ".a":
        return (0, 0, False)

    before_bytes = archive_path.stat().st_size
    if not enabled or os.environ.get(SKIP_STATICLIB_STRIP_ENV) == "1":
        print(
            f"==> Staticlib size audit ({archive_path.name}): {_format_mib(before_bytes)} "
            f"({before_bytes} bytes; strip -S disabled)",
            flush=True,
        )
        return (before_bytes, before_bytes, False)

    sys_name = (host_system if host_system is not None else platform.system()).lower()
    if "darwin" not in sys_name:
        print(
            f"==> Staticlib size audit ({archive_path.name}): {_format_mib(before_bytes)} "
            f"({before_bytes} bytes; non-Darwin host, skipping Apple strip -S)",
            flush=True,
        )
        return (before_bytes, before_bytes, False)

    strip_cmd = _resolve_apple_strip_cmd()
    if strip_cmd is None:
        print(
            f"WARNING: Apple `strip` not found in PATH; leaving {archive_path.name} unstripped "
            f"({_format_mib(before_bytes)})",
            file=sys.stderr,
        )
        return (before_bytes, before_bytes, False)

    tmp_path = archive_path.with_name(f".{archive_path.name}.strip.tmp")
    stripped = False
    after_bytes = before_bytes
    try:
        shutil.copyfile(archive_path, tmp_path)
        res = subprocess.run(
            [*strip_cmd, str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            err_msg = (res.stderr or res.stdout).strip()
            print(
                f"WARNING: `{' '.join(strip_cmd)}` failed (rc={res.returncode}) on "
                f"{archive_path.name}; keeping unstripped archive ({err_msg})",
                file=sys.stderr,
            )
        elif not _is_llvm_strip_cmd(strip_cmd) and (
            dup_count := _count_archive_duplicate_defined_symbols(tmp_path)
        ) > 0:
            print(
                f"WARNING: `{' '.join(strip_cmd)}` introduced {dup_count} duplicate defined "
                f"symbols in {archive_path.name} (Apple strip drops ThinLTO `.llvm.<hash>` "
                "suffixes under multi-CGU builds); keeping unstripped archive intact "
                "(install LLVM `llvm-strip` to strip DWARF safely).",
                file=sys.stderr,
            )
        else:
            after_bytes = tmp_path.stat().st_size
            os.replace(tmp_path, archive_path)
            stripped = True
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError as err:
                print(f"WARNING: could not remove temporary strip file {tmp_path}: {err}", file=sys.stderr)

    saved_bytes = max(0, before_bytes - after_bytes)
    pct = (saved_bytes * 100.0 / before_bytes) if before_bytes > 0 else 0.0
    print(
        f"==> Staticlib debug-strip ({archive_path.name}): "
        f"{_format_mib(before_bytes)} -> {_format_mib(after_bytes)} "
        f"(saved {_format_mib(saved_bytes)}, {pct:.1f}%)",
        flush=True,
    )
    if after_bytes >= APPLE_STATICLIB_SIZE_AUDIT_WARN_BYTES:
        print(
            f"==> Staticlib size note ({archive_path.name}): archive remains >= "
            f"{APPLE_STATICLIB_SIZE_AUDIT_WARN_MIB} MiB due to ThinLTO bitcode + monomorphized "
            "object sections (`lto = \"thin\"`); final linked `Runner.app` "
            "dead-strips unused archive members.",
            flush=True,
        )
    return (before_bytes, after_bytes, stripped)


def _stage_built_artifacts(
    repo_root: Path,
    target: str | None,
    profile_dir_name: str,
    target_dir: Path,
    env_target_dir: str | None,
    lib_names: list[str],
    dest_dirs: list[Path],
    *,
    strip_staticlib: bool = True,
) -> int:
    subpath = Path(target) / profile_dir_name if target else Path(profile_dir_name)
    search_dirs: list[Path] = [
        target_dir / subpath,
        repo_root / "target" / subpath,
    ]
    if env_target_dir:
        search_dirs.insert(0, Path(env_target_dir) / subpath)

    is_apple_release = (
        profile_dir_name == "release"
        and target is not None
        and ("ios" in target or "darwin" in target)
    )
    copied: list[Path] = []
    for name in lib_names:
        matching = [
            s_dir / name
            for s_dir in search_dirs
            if (s_dir / name).is_file() and (s_dir / name).stat().st_size > 0
        ]
        if not matching:
            continue
        found = max(matching, key=lambda c: c.stat().st_mtime)
        staged_source: Path = found
        for idx, dest_dir in enumerate(dest_dirs):
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / name
            if staged_source.resolve() != dest.resolve():
                if dest.is_file():
                    try:
                        dest.unlink()
                    except OSError as err:
                        print(f"WARNING: could not remove stale {dest}: {err}", file=sys.stderr)
                # `copy` (not `copy2`) stamps the staged file with the current time so the
                # `--ensure` staleness check is satisfied after an up-to-date (no-relink) build.
                shutil.copy(staged_source, dest)
            if idx == 0 and is_apple_release and dest.suffix == ".a":
                strip_apple_staticlib_debug_symbols(dest, enabled=strip_staticlib)
                staged_source = dest
            copied.append(dest)
            rel_dest = dest.relative_to(repo_root) if dest.is_relative_to(repo_root) else dest
            print(f"Copied {staged_source} -> {rel_dest} ({dest.stat().st_size} bytes)", flush=True)

    if not copied:
        print(
            f"ERROR: Could not find any of {lib_names} across search dirs:\n"
            + "\n".join(f"  - {d}" for d in search_dirs),
            file=sys.stderr,
        )
        return 1

    primary_rel = (
        dest_dirs[0].relative_to(repo_root)
        if dest_dirs[0].is_relative_to(repo_root)
        else dest_dirs[0]
    )
    print(f"==> Successfully packaged native FFI library to {primary_rel}", flush=True)
    return 0


def _build_cargo_command(
    args: argparse.Namespace,
    target: str | None,
    jobs: str,
    is_apple_cross_from_non_mac: bool,
) -> list[str]:
    if args.package == "flm-ffi":
        is_ios_target = target is not None and "ios" in target
        # Emit staticlib for iOS or non-macOS Apple cross-builds; otherwise cdylib only
        # so desktop and Android skip generating the unused ~1.2 GB static archive / rlib.
        crate_type = "staticlib" if (is_apple_cross_from_non_mac or is_ios_target) else "cdylib"
        cmd: list[str] = [
            "cargo",
            "rustc",
            "-p",
            args.package,
            "-j",
            jobs,
            "--lib",
        ]
        if target is not None:
            cmd.extend(["--target", target])
        if args.profile == "release":
            cmd.append("--release")
        if args.features:
            cmd.extend(["--features", args.features])
        cmd.extend(["--crate-type", crate_type])
        return cmd

    cmd = ["cargo", "build", "-p", args.package, "-j", jobs]
    if args.profile == "release":
        cmd.append("--release")
    if target:
        cmd.extend(["--target", target])
    if args.features:
        cmd.extend(["--features", args.features])
    return cmd


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.print_java_home:
        jh = resolve_java_home()
        if jh:
            print(jh)
        return 0

    repo_root = Path(__file__).resolve().parent.parent
    target = resolve_platform_target(args.platform, args.target)
    profile_dir_name = "release" if args.profile == "release" else "debug"
    lib_names = expected_library_filenames(target)
    dest_dirs = canonical_destinations(repo_root, target, profile_dir_name, args.out_dir)

    require_moltenvk = args.require_moltenvk or os.environ.get("FLM_REQUIRE_MOLTENVK") == "1"

    if args.fetch_moltenvk:
        res = ensure_moltenvk(
            repo_root,
            dest_dirs,
            force_fetch=os.environ.get("FLM_FORCE_MOLTENVK_FETCH") == "1",
            require=True,
        )
        return 0 if res is not None else 1

    host_is_darwin = "darwin" in platform.system().lower()
    is_macos_target = (
        args.platform == "macos"
        or (target is not None and "darwin" in target)
        or (target is None and host_is_darwin)
    )
    if is_macos_target and os.environ.get("FLM_SKIP_MOLTENVK_FETCH") != "1":
        mvk_res = ensure_moltenvk(repo_root, dest_dirs, require=require_moltenvk)
        if require_moltenvk and mvk_res is None:
            return 1

    if args.ensure and args.package == "flm-ffi" and os.environ.get("FLM_FORCE_RUST_BUILD") != "1":
        primary_dir = dest_dirs[0]
        existing = [
            primary_dir / name
            for name in lib_names
            if (primary_dir / name).is_file() and (primary_dir / name).stat().st_size > 0
        ]
        if existing:
            cand = existing[0]
            rel_cand = cand.relative_to(repo_root) if cand.is_relative_to(repo_root) else cand
            if cand.stat().st_mtime >= newest_source_mtime(repo_root):
                print(
                    f"==> Using up-to-date {rel_cand} (set FLM_FORCE_RUST_BUILD=1 to force rebuild)",
                    flush=True,
                )
                return 0
            print(f"==> {rel_cand} is older than Rust/WGSL sources; rebuilding", flush=True)

    env_target_dir = os.environ.get("CARGO_TARGET_DIR")
    if args.target_dir:
        target_dir = Path(args.target_dir).resolve()
    elif env_target_dir and env_target_dir.strip():
        target_dir = Path(env_target_dir.strip()).resolve()
    else:
        target_dir = default_target_dir(repo_root, target)

    env = dict(os.environ)
    if target_dir != (repo_root / "target").resolve():
        env["CARGO_TARGET_DIR"] = str(target_dir)

    if target and "android" in target:
        try:
            configure_android_env(repo_root, target, env)
        except RuntimeError as err:
            print(f"ERROR: {err}", file=sys.stderr)
            return 1

    if target is not None and "ios" in target:
        env.setdefault("IPHONEOS_DEPLOYMENT_TARGET", DEFAULT_IPHONEOS_DEPLOYMENT_TARGET)

    is_apple_cross_from_non_mac = (
        target is not None and ("ios" in target or "darwin" in target) and not host_is_darwin
    )
    if is_apple_cross_from_non_mac and target is not None:
        configure_apple_cross_env(target_dir, target, env)

    detected_cpus = os.cpu_count() or MIN_DEFAULT_CARGO_BUILD_JOBS
    default_jobs = str(
        min(max(detected_cpus, MIN_DEFAULT_CARGO_BUILD_JOBS), MAX_DEFAULT_CARGO_BUILD_JOBS)
    )
    jobs = env.get("CARGO_BUILD_JOBS", default_jobs)
    cmd = _build_cargo_command(args, target, jobs, is_apple_cross_from_non_mac)
    target_label = target or f"host ({platform.system().lower()})"
    print(f"==> Building {args.package} ({args.profile}, target={target_label})...", flush=True)
    print(f"Command: {' '.join(cmd)} (CARGO_TARGET_DIR={target_dir})", flush=True)

    result = subprocess.run(cmd, cwd=repo_root, env=env, check=False)
    if result.returncode != 0:
        print(f"ERROR: cargo build failed with exit code {result.returncode}", file=sys.stderr)
        return result.returncode

    if args.package != "flm-ffi":
        return 0

    return _stage_built_artifacts(
        repo_root=repo_root,
        target=target,
        profile_dir_name=profile_dir_name,
        target_dir=target_dir,
        env_target_dir=env_target_dir,
        lib_names=lib_names,
        dest_dirs=dest_dirs,
        strip_staticlib=not args.no_strip_staticlib,
    )


if __name__ == "__main__":
    sys.exit(main())
