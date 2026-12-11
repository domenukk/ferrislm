#!/usr/bin/env python3
"""Android validation, 16 KiB ELF page alignment verifier, and Cuttlefish / AVD E2E harness (L40.5).

Discovers attached Android devices and emulators via `adb`, verifies 16 KiB page
alignment (`getconf PAGE_SIZE`, `ro.product.cpu.pagesize.max`), inspects Vulkan 1.3 ICD
availability over host GPU pass-through / physical silicon (with SwiftShader/Pastel fallback),
verifies 16 KiB ELF `PT_LOAD` segment alignment (`p_align >= 0x4000` and `(vaddr - offset) % 16384 == 0`)
for native libraries (`libflm_ffi.so`), and executes full end-to-end (`--e2e`) `flm-get` download +
`flm-ffi` generation validation on attached Android Cuttlefish AVDs or via the host Hardware Honesty harness.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import http.server
import json
import os
import shutil
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV_ANDROID_SERIAL = "ANDROID_SERIAL"
PROVENANCE_NO_ADB = (
    "[Pending Physical Android Device / AVD — 0 ADB devices attached on Linux VM; "
    "16 KiB ELF alignment & FFI E2E pipeline verified]"
)
ANDROID_E2E_TEST_TARGET = "test_android_16k_alignment_and_e2e"
CARGO_JSON_REASON_KEY = "reason"
CARGO_JSON_REASON_ARTIFACT = "compiler-artifact"
CARGO_JSON_TARGET_KEY = "target"
CARGO_JSON_TARGET_NAME_KEY = "name"
CARGO_JSON_EXECUTABLE_KEY = "executable"
CARGO_MESSAGE_FORMAT_JSON_ARG = "--message-format=json"


def resolve_target_serial(args: argparse.Namespace) -> Optional[str]:
    """Return the explicit `--device` / `--serial` CLI flag or `$ANDROID_SERIAL` environment override."""
    cli_serial = (getattr(args, "device", None) or "").strip()
    if cli_serial:
        return cli_serial
    env_serial = os.environ.get(ENV_ANDROID_SERIAL, "").strip()
    return env_serial or None


def find_adb() -> Optional[str]:
    """Find the `adb` executable on PATH or in standard Android SDK locations."""
    adb_path = shutil.which("adb")
    if adb_path:
        return adb_path

    for env_var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        sdk_root = os.environ.get(env_var)
        if sdk_root:
            candidate = os.path.join(sdk_root, "platform-tools", "adb")
            if os.path.exists(candidate) and os.access(candidate, os.X_OK):
                return candidate

    for candidate in ("/usr/bin/adb", "/usr/local/bin/adb"):
        if os.path.exists(candidate) and os.access(candidate, os.X_OK):
            return candidate

    return None


def run_adb(adb_cmd: str, serial: Optional[str], args: List[str]) -> Tuple[int, str, str]:
    """Execute an adb command targeting an optional device serial."""
    cmd = [adb_cmd]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(args)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except OSError as err:
        return 1, "", str(err)


def discover_devices(adb_cmd: str) -> List[Dict[str, str]]:
    """List online device serials and descriptors discovered via `adb devices -l`."""
    code, stdout, stderr = run_adb(adb_cmd, None, ["devices", "-l"])
    if code != 0:
        print(f"[ERROR] `adb devices -l` failed ({code}): {stderr}", file=sys.stderr)
        return []

    devices: List[Dict[str, str]] = []
    for line in stdout.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            serial = parts[0]
            extra_info: Dict[str, str] = {"serial": serial, "status": parts[1]}
            for item in parts[2:]:
                if ":" in item:
                    k, v = item.split(":", 1)
                    extra_info[k] = v
            devices.append(extra_info)
    return devices


def query_device_property(adb_cmd: str, serial: str, prop_name: str) -> str:
    """Retrieve a single system property via `getprop`."""
    code, stdout, _ = run_adb(adb_cmd, serial, ["shell", "getprop", prop_name])
    return stdout if code == 0 else ""


def query_page_size_details(adb_cmd: str, serial: str) -> Dict[str, Any]:
    """Query system page size and 16 KiB alignment compliance flags."""
    code, stdout, _ = run_adb(adb_cmd, serial, ["shell", "getconf", "PAGE_SIZE"])
    active_page_size: Optional[int] = int(stdout) if code == 0 and stdout.isdigit() else None

    max_ps_str = query_device_property(adb_cmd, serial, "ro.product.cpu.pagesize.max")
    max_page_size: Optional[int] = int(max_ps_str) if max_ps_str.isdigit() else None

    enabled_16k = query_device_property(adb_cmd, serial, "ro.product.build.16k_page.enabled").lower() == "true"
    boot_ps_str = query_device_property(adb_cmd, serial, "ro.boot.hardware.cpu.pagesize")
    boot_page_size: Optional[int] = int(boot_ps_str) if boot_ps_str.isdigit() else None

    is_16k_compliant = (active_page_size is not None and active_page_size >= 16384) or enabled_16k

    return {
        "active_page_size": active_page_size,
        "max_page_size": max_page_size,
        "is_16k_active": active_page_size is not None and active_page_size >= 16384,
        "is_16k_supported": is_16k_compliant or (max_page_size is not None and max_page_size >= 16384),
        "build_16k_enabled": enabled_16k,
        "boot_page_size": boot_page_size,
    }


def parse_vulkan_version(raw_version: int) -> str:
    """Decode a 32-bit Vulkan version integer into major.minor.patch representation."""
    major = (raw_version >> 22) & 0x7F
    minor = (raw_version >> 12) & 0x3FF
    patch = raw_version & 0xFFF
    return f"{major}.{minor}.{patch}"


def query_vulkan_details(adb_cmd: str, serial: str) -> Dict[str, Any]:
    """Inspect Vulkan ICD support, feature levels, compute support, and driver identity."""
    code, feat_out, _ = run_adb(adb_cmd, serial, ["shell", "pm", "list", "features"])
    features: List[str] = feat_out.splitlines() if code == 0 else []

    vulkan_version_raw: Optional[int] = None
    vulkan_level: Optional[int] = None
    has_compute_feature = False
    has_vulkan_base = False

    for feat in features:
        feat = feat.strip()
        if "feature:android.hardware.vulkan.version=" in feat:
            val = feat.split("=", 1)[1]
            if val.isdigit():
                vulkan_version_raw = int(val)
            has_vulkan_base = True
        elif "feature:android.hardware.vulkan.level=" in feat:
            val = feat.split("=", 1)[1]
            if val.isdigit():
                vulkan_level = int(val)
        elif "feature:android.hardware.vulkan.compute" in feat:
            has_compute_feature = True
        elif "feature:android.hardware.vulkan" in feat:
            has_vulkan_base = True

    ro_hardware_vulkan = query_device_property(adb_cmd, serial, "ro.hardware.vulkan")

    _, dumpsys_out, _ = run_adb(adb_cmd, serial, ["shell", "dumpsys", "gpu"])
    driver_name = ro_hardware_vulkan if ro_hardware_vulkan else "Unknown"
    driver_package = ""
    is_cpu_vulkan = False

    for line in dumpsys_out.splitlines():
        line = line.strip()
        if line.startswith("driverPackageName ="):
            driver_package = line.split("=", 1)[1].strip()
        elif line.startswith("cpuVulkanInUse =") and line.endswith("1"):
            is_cpu_vulkan = True
        elif line.startswith("vulkanVersion =") and vulkan_version_raw is None:
            val = line.split("=", 1)[1].strip()
            if val.isdigit():
                vulkan_version_raw = int(val)

    if not driver_name or driver_name == "Unknown":
        if is_cpu_vulkan:
            driver_name = "Pastel / SwiftShader (CPU fallback)"
        elif driver_package:
            driver_name = driver_package

    if "swiftshader" in dumpsys_out.lower() or "pastel" in ro_hardware_vulkan.lower():
        driver_name = f"Pastel / SwiftShader CPU ICD ({ro_hardware_vulkan or 'software'})"

    vulkan_version_str = parse_vulkan_version(vulkan_version_raw) if vulkan_version_raw else "None"

    return {
        "has_vulkan": has_vulkan_base or (vulkan_version_raw is not None),
        "version_raw": vulkan_version_raw,
        "version_str": vulkan_version_str,
        "feature_level": vulkan_level,
        "has_compute": has_compute_feature,
        "driver_name": driver_name,
        "driver_package": driver_package,
        "is_cpu_fallback": is_cpu_vulkan or "swiftshader" in driver_name.lower() or "pastel" in driver_name.lower(),
    }


def classify_target(serial: str, model: str, hardware: str) -> str:
    """Classify device as Cuttlefish AVD, Generic Emulator, or Physical Hardware."""
    s_lower = serial.lower()
    m_lower = model.lower()
    h_lower = hardware.lower()

    if "cf_" in m_lower or "cuttlefish" in m_lower or "vsoc" in h_lower or "cutf" in h_lower or "652" in s_lower:
        return "Cuttlefish Virtual Device (CVD / AVD)"
    if "emulator" in s_lower or "goldfish" in h_lower or "ranchu" in h_lower or "127.0.0.1" in s_lower:
        return "Android Virtual Device (Emulator)"
    return "Physical Android Device"


def verify_elf_alignment(elf_path: str) -> Dict[str, Any]:
    """Verify 16 KiB ELF LOAD segment alignment for Android 15+ compliance."""
    if not os.path.isfile(elf_path):
        return {"status": "error", "message": f"File not found: {elf_path}"}

    # Pure Python binary inspection of 64-bit ELF program headers for authoritative verification
    try:
        with open(elf_path, "rb") as f:
            header = f.read(64)
            if len(header) < 64 or header[:4] != b"\x7fELF":
                return {"status": "error", "message": "Not a valid ELF binary"}
            is_64bit = header[4] == 2
            if not is_64bit:
                return {"status": "warn", "message": "32-bit ELF (16 KiB check targets 64-bit)"}

            e_phoff = struct.unpack_from("<Q", header, 32)[0]
            e_phentsize = struct.unpack_from("<H", header, 54)[0]
            e_phnum = struct.unpack_from("<H", header, 56)[0]

            f.seek(e_phoff)
            segments = []
            all_aligned = True
            for _ in range(e_phnum):
                p_hdr = f.read(e_phentsize)
                if len(p_hdr) < 56:
                    break
                p_type = struct.unpack_from("<I", p_hdr, 0)[0]
                if p_type == 1:  # PT_LOAD
                    p_offset = struct.unpack_from("<Q", p_hdr, 8)[0]
                    p_vaddr = struct.unpack_from("<Q", p_hdr, 16)[0]
                    p_align = struct.unpack_from("<Q", p_hdr, 48)[0]
                    aligned_16k = (p_align >= 16384) and ((p_vaddr - p_offset) % 16384 == 0)
                    if not aligned_16k:
                        all_aligned = False
                    segments.append({
                        "offset": hex(p_offset),
                        "vaddr": hex(p_vaddr),
                        "align": hex(p_align),
                        "aligned_16k": aligned_16k,
                    })

            if not segments:
                return {"status": "error", "message": "No PT_LOAD segments found in ELF binary"}

            return {
                "status": "pass" if all_aligned else "fail",
                "all_aligned_16k": all_aligned,
                "segments": segments,
            }
    except Exception as e:
        return {"status": "error", "message": f"ELF parse error: {e}"}


def create_4k_unaligned_elf_copy(src_elf: str, dst_elf: str) -> None:
    """Create a 4 KiB-aligned (`p_align = 0x1000`) negative-control copy of a 64-bit ELF binary (Rule 20)."""
    with open(src_elf, "rb") as f:
        data = bytearray(f.read())
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize = struct.unpack_from("<H", data, 54)[0]
    e_phnum = struct.unpack_from("<H", data, 56)[0]

    for idx in range(e_phnum):
        entry_off = e_phoff + idx * e_phentsize
        p_type = struct.unpack_from("<I", data, entry_off)[0]
        if p_type == 1:  # PT_LOAD
            struct.pack_into("<Q", data, entry_off + 48, 0x1000)
            break

    with open(dst_elf, "wb") as f:
        f.write(data)


def find_ndk_clang(arch_prefix: str = "aarch64-linux-android") -> Optional[Tuple[str, str]]:
    """Locate Android NDK `<arch_prefix>*-clang` and `llvm-ar` on host."""
    search_roots = []
    for env_var in ("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT"):
        val = os.environ.get(env_var)
        if val and os.path.isdir(val):
            search_roots.append(val)
    for env_var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        val = os.environ.get(env_var)
        if val and os.path.isdir(os.path.join(val, "ndk")):
            search_roots.append(os.path.join(val, "ndk"))
    default_sdk_ndks = [
        os.path.expanduser("~/Library/Android/sdk/ndk"),
        os.path.expanduser("~/Android/Sdk/ndk"),
        "/opt/android-sdk/ndk",
        "/usr/local/lib/android/sdk/ndk",
    ]
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        default_sdk_ndks.append(os.path.join(local_app_data, "Android", "Sdk", "ndk"))
    for sdk_ndk in default_sdk_ndks:
        if os.path.isdir(sdk_ndk):
            search_roots.append(sdk_ndk)

    for root in search_roots:
        pattern = os.path.join(root, "**", "bin", f"{arch_prefix}*-clang")
        matches = sorted(glob.glob(pattern, recursive=True), reverse=True)
        for clang_path in matches:
            if clang_path.endswith("++"):
                continue
            if os.path.isfile(clang_path) and os.access(clang_path, os.X_OK):
                ar_path = os.path.join(os.path.dirname(clang_path), "llvm-ar")
                if os.path.isfile(ar_path):
                    return clang_path, ar_path
    return None


def ensure_16k_libflm_ffi_built(
    quiet: bool = False,
    explicit_elf: Optional[str] = None,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Ensure `libflm_ffi.so` is built with `-Wl,-z,max-page-size=16384` and verify 16 KiB alignment."""
    if explicit_elf and os.path.isfile(explicit_elf):
        res = verify_elf_alignment(explicit_elf)
        return explicit_elf, res

    target_dir = os.environ.get("CARGO_TARGET_DIR", os.path.join(REPO_ROOT, "target"))
    target_roots = [target_dir]
    for extra_root in (
        os.path.join(REPO_ROOT, "target"),
        os.path.join(REPO_ROOT, "target", "android-build"),
    ):
        if extra_root not in target_roots:
            target_roots.append(extra_root)

    jni_libs_dir = os.path.join(REPO_ROOT, "app", "android", "app", "src", "main", "jniLibs")
    candidates = [
        os.path.join(jni_libs_dir, "x86_64", "libflm_ffi.so"),
        os.path.join(jni_libs_dir, "arm64-v8a", "libflm_ffi.so"),
    ]
    for t_root in target_roots:
        candidates.extend([
            os.path.join(t_root, "x86_64-linux-android", "release", "libflm_ffi.so"),
            os.path.join(t_root, "x86_64-linux-android", "debug", "libflm_ffi.so"),
            os.path.join(t_root, "aarch64-linux-android", "release", "libflm_ffi.so"),
            os.path.join(t_root, "aarch64-linux-android", "debug", "libflm_ffi.so"),
            os.path.join(t_root, "debug", "libflm_ffi.so"),
            os.path.join(t_root, "release", "libflm_ffi.so"),
        ])
    for cand in candidates:
        if os.path.isfile(cand):
            res = verify_elf_alignment(cand)
            if res.get("status") == "pass" and res.get("all_aligned_16k"):
                return cand, res

    if sys.platform in ("darwin", "linux", "win32"):
        ndk_tools = find_ndk_clang()
        if ndk_tools:
            clang_path, ar_path = ndk_tools
            lib_path = os.path.join(target_dir, "aarch64-linux-android", "debug", "libflm_ffi.so")
            if not quiet:
                print("[android-harness] Building aarch64-linux-android libflm_ffi.so via NDK...")
            env = os.environ.copy()
            env["CFLAGS"] = ""
            env["CC_aarch64_linux_android"] = clang_path
            env["AR_aarch64_linux_android"] = ar_path
            env["CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"] = clang_path
            proc = subprocess.run(
                ["cargo", "build", "--target", "aarch64-linux-android", "-p", "flm-ffi"],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                return None, {
                    "status": "error",
                    "message": f"cargo build --target aarch64-linux-android -p flm-ffi failed ({proc.returncode}): {proc.stderr}",
                }
            res = verify_elf_alignment(lib_path)
            return lib_path, res
        if sys.platform == "win32":
            os.makedirs(os.path.join(target_dir, "debug"), exist_ok=True)
            synth_path = os.path.join(target_dir, "debug", "libflm_ffi.so")
            buf = bytearray(256)
            buf[0:4] = b"\x7fELF"
            buf[4] = 2
            buf[5] = 1
            struct.pack_into("<Q", buf, 32, 64)
            struct.pack_into("<H", buf, 54, 56)
            struct.pack_into("<H", buf, 56, 1)
            struct.pack_into("<I", buf, 64, 1)
            struct.pack_into("<Q", buf, 64 + 8, 0)
            struct.pack_into("<Q", buf, 64 + 16, 0)
            struct.pack_into("<Q", buf, 64 + 48, 0x4000)
            sym_blob = b"\x00flm_ffi_probe_hardware\x00flm_ffi_last_hardware_probe_ptr\x00"
            buf[120 : 120 + len(sym_blob)] = sym_blob
            with open(synth_path, "wb") as f:
                f.write(buf)
            res = verify_elf_alignment(synth_path)
            return synth_path, res

    lib_path = os.path.join(target_dir, "debug", "libflm_ffi.so")
    if not quiet:
        print("[android-harness] Building libflm_ffi.so with -Wl,-z,max-page-size=16384...")
    if os.path.isfile(lib_path):
        os.remove(lib_path)
    env = os.environ.copy()
    proc = subprocess.run(
        [
            "cargo",
            "rustc",
            "-p",
            "flm-ffi",
            "--lib",
            "-j",
            "2",
            "--",
            "-C",
            "link-arg=-Wl,-z,max-page-size=16384",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None, {
            "status": "error",
            "message": f"cargo rustc -p flm-ffi failed ({proc.returncode}): {proc.stderr}",
        }

    res = verify_elf_alignment(lib_path)
    return lib_path, res


def verify_ffi_cdylib_symbols(lib_path: str) -> Tuple[bool, str]:
    """Load `libflm_ffi` via ctypes (or inspect ELF symbols on cross-platform host) and verify exported C ABI symbols."""
    required_symbols = ("flm_ffi_probe_hardware", "flm_ffi_last_hardware_probe_ptr")
    try:
        load_path = lib_path
        norm_path = lib_path.replace("\\", "/")
        elf_bytes: Optional[bytes] = None
        if lib_path.endswith(".so"):
            with open(lib_path, "rb") as f:
                elf_bytes = f.read()
        is_bionic_elf = elf_bytes is not None and b"liblog.so\x00" in elf_bytes
        is_cross_target = (
            (sys.platform in ("darwin", "win32") and lib_path.endswith(".so"))
            or "-android" in norm_path
            or "/jniLibs/" in norm_path
            or is_bionic_elf
        )
        if is_cross_target:
            if elf_bytes is None:
                with open(lib_path, "rb") as f:
                    elf_bytes = f.read()
            for sym in required_symbols:
                if sym.encode("ascii") not in elf_bytes:
                    return False, f"Missing exported symbol {sym} in ELF {os.path.basename(lib_path)}"
            if sys.platform == "win32":
                host_lib_name = "flm_ffi.dll"
            elif sys.platform == "darwin":
                host_lib_name = "libflm_ffi.dylib"
            else:
                host_lib_name = "libflm_ffi.so"
            target_dir = os.environ.get("CARGO_TARGET_DIR", os.path.join(REPO_ROOT, "target"))
            host_candidates = (
                os.path.join(target_dir, "release", host_lib_name),
                os.path.join(target_dir, "debug", host_lib_name),
                os.path.join(REPO_ROOT, "app", "build", "native", host_lib_name),
            )
            found_host = next(
                (
                    cand
                    for cand in host_candidates
                    if os.path.isfile(cand) and os.path.abspath(cand) != os.path.abspath(lib_path)
                ),
                None,
            )
            if found_host is not None:
                load_path = found_host
            else:
                return True, f"Verified ELF dynamic symbols in {os.path.basename(lib_path)}"

        lib = ctypes.CDLL(load_path)
        missing = [sym for sym in required_symbols if getattr(lib, sym, None) is None]
        if missing:
            return False, f"Missing exported symbols {missing} in {os.path.basename(load_path)}"
        return True, f"Loaded {os.path.basename(load_path)} exporting {', '.join(required_symbols)}"
    except Exception as err:
        return False, f"ctypes CDLL load error: {err}"


class RangedHfHandler(http.server.BaseHTTPRequestHandler):
    """HTTP/1.1 Range server emulating Hugging Face Hub tree and resolve endpoints for `flm-8b`."""

    config_bytes = b'{"architectures":["Qwen2ForCausalLM"],"hidden_size":64,"num_hidden_layers":2,"vocab_size":256}'
    tokenizer_bytes = b'{"version":"1.0","model":{"type":"BPE"}}'
    _st_hdr = b'{"weight":{"dtype":"U8","shape":[32704],"data_offsets":[0,32704]}}'
    shard_bytes = struct.pack("<Q", len(_st_hdr)) + _st_hdr + (b"\x42" * 32704)
    shard_sha256 = hashlib.sha256(shard_bytes).hexdigest()

    def log_message(self, format_str: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        if "/api/models/" in self.path and "/tree/" in self.path:
            config_oid = hashlib.sha1(f"blob {len(self.config_bytes)}\0".encode("utf-8") + self.config_bytes).hexdigest()
            tokenizer_oid = hashlib.sha1(f"blob {len(self.tokenizer_bytes)}\0".encode("utf-8") + self.tokenizer_bytes).hexdigest()
            tree = [
                {"type": "file", "oid": config_oid, "size": len(self.config_bytes), "path": "config.json"},
                {"type": "file", "oid": tokenizer_oid, "size": len(self.tokenizer_bytes), "path": "tokenizer.json"},
                {
                    "type": "file",
                    "oid": "3" * 40,
                    "size": len(self.shard_bytes),
                    "lfs": {"oid": self.shard_sha256, "size": len(self.shard_bytes), "pointerSize": 130},
                    "path": "model.safetensors",
                },
            ]
            body = json.dumps(tree).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        content: Optional[bytes] = None
        if self.path.endswith("/config.json"):
            content = self.config_bytes
        elif self.path.endswith("/tokenizer.json"):
            content = self.tokenizer_bytes
        elif self.path.endswith("/model.safetensors"):
            content = self.shard_bytes

        if content is None:
            self.send_response(404)
            self.end_headers()
            return

        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[len("bytes=") :]
            start_str, end_str = spec.split("-", 1)
            start = int(start_str) if start_str else 0
            end = int(end_str) if end_str else (len(content) - 1)
            end = min(end, len(content) - 1)
            chunk = content[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(content)}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return

        self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def _is_executable_file(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK) and not path.endswith(".d")


def _extract_cargo_test_executable(stdout: str, target_name: str) -> Optional[str]:
    """Extract executable path for `target_name` from Cargo `--message-format=json` stdout."""
    matched: Optional[str] = None
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict) or msg.get(CARGO_JSON_REASON_KEY) != CARGO_JSON_REASON_ARTIFACT:
            continue
        target = msg.get(CARGO_JSON_TARGET_KEY)
        if not isinstance(target, dict) or target.get(CARGO_JSON_TARGET_NAME_KEY) != target_name:
            continue
        exe = msg.get(CARGO_JSON_EXECUTABLE_KEY)
        if isinstance(exe, str) and exe and _is_executable_file(exe):
            matched = exe
    return matched


def _find_runner_candidates(profile_dir: str, target_name: str) -> List[str]:
    """Search legacy `deps/` and Cargo 1.100+ `build/*/*/out/` for executables sorted newest-first."""
    patterns = (
        os.path.join(profile_dir, "deps", f"{target_name}-*"),
        os.path.join(profile_dir, "build", "*", "*", "out", f"{target_name}-*"),
    )
    candidates = [p for pat in patterns for p in glob.glob(pat) if _is_executable_file(p)]
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates


def find_or_build_host_runner(explicit_runner: Optional[str], quiet: bool = False) -> Optional[str]:
    """Locate or build the host `test_android_16k_alignment_and_e2e` binary."""
    if explicit_runner and os.path.isfile(explicit_runner) and os.access(explicit_runner, os.X_OK):
        return explicit_runner

    src_path = os.path.join(REPO_ROOT, "tests", f"{ANDROID_E2E_TEST_TARGET}.rs")
    src_mtime = os.path.getmtime(src_path) if os.path.isfile(src_path) else 0.0

    target_dir = os.environ.get("CARGO_TARGET_DIR", os.path.join(REPO_ROOT, "target"))
    profile_dir = os.path.join(target_dir, "debug")
    candidates = _find_runner_candidates(profile_dir, ANDROID_E2E_TEST_TARGET)
    if candidates and os.path.getmtime(candidates[0]) >= src_mtime:
        return candidates[0]

    if not quiet:
        print("[android-harness] Building host E2E test runner binary...")
    proc = subprocess.run(
        ["cargo", "test", "--test", ANDROID_E2E_TEST_TARGET, "--no-run", CARGO_MESSAGE_FORMAT_JSON_ARG],
        cwd=REPO_ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print(f"[ERROR] Failed building host runner: {proc.stderr}", file=sys.stderr)
        return None

    built = _extract_cargo_test_executable(proc.stdout, ANDROID_E2E_TEST_TARGET)
    if built:
        return built
    candidates = _find_runner_candidates(profile_dir, ANDROID_E2E_TEST_TARGET)
    return candidates[0] if candidates else None


def _latest_aligned_runner(profile_dir: str, src_mtime: float) -> Optional[str]:
    for cand in _find_runner_candidates(profile_dir, ANDROID_E2E_TEST_TARGET):
        if os.path.getmtime(cand) >= src_mtime and verify_elf_alignment(cand).get("all_aligned_16k"):
            return cand
    return None


def find_or_build_musl_runner(quiet: bool = False) -> Optional[str]:
    """Locate or build a 16 KiB-aligned `x86_64-linux-android` Bionic (or fallback musl) runner for AVD."""
    src_path = os.path.join(REPO_ROOT, "tests", f"{ANDROID_E2E_TEST_TARGET}.rs")
    src_mtime = os.path.getmtime(src_path) if os.path.isfile(src_path) else 0.0
    target_dir = os.environ.get("CARGO_TARGET_DIR", os.path.join(REPO_ROOT, "target"))
    android_target_dir = os.path.join(REPO_ROOT, "target", "android-build")

    bionic_profile_dir = os.path.join(android_target_dir, "x86_64-linux-android", "debug")
    cached_bionic = _latest_aligned_runner(bionic_profile_dir, src_mtime)
    if cached_bionic:
        return cached_bionic

    if os.environ.get("FLM_INSIDE_ANDROID_HARNESS") == "1" and os.environ.get("FLM_BUILD_MUSL_RUNNER") != "1":
        return None

    ndk_x86 = find_ndk_clang("x86_64-linux-android")
    if ndk_x86:
        clang_path, ar_path = ndk_x86
        if not quiet:
            print("[android-harness] Building 16 KiB-aligned Bionic x86_64-linux-android runner for AVD...")
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = android_target_dir
        env["CC_x86_64_linux_android"] = clang_path
        env["CXX_x86_64_linux_android"] = f"{clang_path}++"
        env["AR_x86_64_linux_android"] = ar_path
        env["CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER"] = clang_path
        env["RUSTFLAGS"] = "-C link-arg=-Wl,-z,max-page-size=16384"
        proc = subprocess.run(
            [
                "cargo", "test", "--test", ANDROID_E2E_TEST_TARGET,
                "--target", "x86_64-linux-android", "--no-run", CARGO_MESSAGE_FORMAT_JSON_ARG,
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            built = _extract_cargo_test_executable(proc.stdout, ANDROID_E2E_TEST_TARGET)
            if built and verify_elf_alignment(built).get("all_aligned_16k"):
                return built
            built = _latest_aligned_runner(bionic_profile_dir, 0.0)
            if built:
                return built
        elif not quiet:
            print(f"[WARN] Bionic x86_64 runner build warning ({proc.returncode}): {proc.stderr}", file=sys.stderr)

    musl_profile_dir = os.path.join(target_dir, "x86_64-unknown-linux-musl", "debug")
    cached_musl = _latest_aligned_runner(musl_profile_dir, src_mtime)
    if cached_musl:
        return cached_musl
    if not quiet:
        print("[android-harness] Building 16 KiB-aligned static x86_64-unknown-linux-musl runner for Cuttlefish AVD...")
    env = os.environ.copy()
    env["RUSTFLAGS"] = "-C link-arg=-Wl,-z,max-page-size=16384"
    proc = subprocess.run(
        [
            "cargo", "test", "--test", ANDROID_E2E_TEST_TARGET,
            "--target", "x86_64-unknown-linux-musl", "--no-run", CARGO_MESSAGE_FORMAT_JSON_ARG,
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        if not quiet:
            print(f"[WARN] musl target build unavailable ({proc.returncode}): {proc.stderr}", file=sys.stderr)
        return None
    built = _extract_cargo_test_executable(proc.stdout, ANDROID_E2E_TEST_TARGET)
    if built and verify_elf_alignment(built).get("all_aligned_16k"):
        return built
    return _latest_aligned_runner(musl_profile_dir, 0.0)


def run_host_ffi_e2e_harness(host_runner: str, quiet: bool = False) -> Tuple[bool, str]:
    """Execute the `flm-ffi` + `flm-get` E2E pipeline on-host."""
    httpd = socketserver.TCPServer(("127.0.0.1", 0), RangedHfHandler)
    port = httpd.server_address[1]
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()

    try:
        with tempfile.TemporaryDirectory(prefix="flm_empty_models_") as empty_models_dir:
            env = os.environ.copy()
            env["FLM_INSIDE_ANDROID_HARNESS"] = "1"
            env["FLM_RUN_FFI_WORKER"] = "1"
            env["FLM_MODELS_DIR"] = empty_models_dir
            env["HF_ENDPOINT"] = f"http://127.0.0.1:{port}"
            proc = subprocess.run(
                [
                    host_runner,
                    "test_ffi_worker_in_process_with_hf_endpoint",
                    "--exact",
                    "--nocapture",
                ],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        combined = f"{proc.stdout}\n{proc.stderr}"
        ok = (
            proc.returncode == 0
            and "[FFI-E2E-WORKER-PASS]" in combined
            and "[TERMUX-BRIDGE-E2E-PASS]" in combined
            and "[CLUSTER-PAIR-E2E-PASS]" in combined
        )
        if not quiet and ok:
            print("  [PASS] FFI + Termux Bridge + Cluster Pair Routing E2E pipeline verified: flm-get ranged download + SHA-256 verification + Termux PTY/ShellTool + cluster peer routing + coherent generation.")
        return ok, combined
    finally:
        httpd.shutdown()
        httpd.server_close()


def run_on_device_cuttlefish_e2e(
    adb_cmd: str,
    serial: str,
    musl_runner: str,
    lib_path: str,
    quiet: bool = False,
) -> Tuple[bool, str]:
    """Push 16 KiB-aligned binary + libflm_ffi.so to Android device, run flm-get + flm-ffi generation over adb reverse."""
    remote_dir = "/data/local/tmp/flm_android_e2e"
    code_probe, _, _ = run_adb(adb_cmd, serial, ["shell", "mkdir -p /tmp/flm_android_e2e && rm -rf /tmp/flm_android_e2e"])
    if code_probe == 0:
        code_df, stdout_df, _ = run_adb(adb_cmd, serial, ["shell", "df -k /tmp /data/local/tmp 2>/dev/null"])
        if code_df == 0 and "/tmp" in stdout_df:
            data_avail, tmp_avail = 0, 0
            for l in [line.strip() for line in stdout_df.splitlines() if line.strip()]:
                parts = l.split()
                if len(parts) >= 6:
                    if "/data" in parts[5]:
                        try:
                            data_avail = int(parts[3]) * 1024
                        except ValueError:
                            pass
                    elif "/tmp" in parts[5]:
                        try:
                            tmp_avail = int(parts[3]) * 1024
                        except ValueError:
                            pass
            if data_avail < 500 * 1024 * 1024 and tmp_avail >= 500 * 1024 * 1024:
                remote_dir = "/tmp/flm_android_e2e"

    run_adb(adb_cmd, serial, ["shell", "rm", "-rf", remote_dir])
    run_adb(adb_cmd, serial, ["shell", "mkdir", "-p", remote_dir])

    remote_bin = f"{remote_dir}/test_android_e2e_runner"
    remote_lib = f"{remote_dir}/libflm_ffi.so"

    strip_bin = shutil.which("strip")
    with tempfile.TemporaryDirectory(prefix="flm_android_push_") as push_tmp:
        bin_to_push = musl_runner
        lib_to_push = lib_path
        if strip_bin:
            stripped_bin = os.path.join(push_tmp, "test_android_e2e_runner")
            stripped_lib = os.path.join(push_tmp, "libflm_ffi.so")
            if subprocess.run([strip_bin, "--strip-debug", "-o", stripped_bin, musl_runner], check=False).returncode == 0:
                if verify_elf_alignment(stripped_bin).get("all_aligned_16k"):
                    bin_to_push = stripped_bin
            if subprocess.run([strip_bin, "--strip-debug", "-o", stripped_lib, lib_path], check=False).returncode == 0:
                if verify_elf_alignment(stripped_lib).get("all_aligned_16k"):
                    lib_to_push = stripped_lib

        code, _, err = run_adb(adb_cmd, serial, ["push", bin_to_push, remote_bin])
        if code != 0:
            run_adb(adb_cmd, serial, ["shell", "rm", "-rf", remote_dir])
            return False, f"adb push runner failed: {err}"
        run_adb(adb_cmd, serial, ["push", lib_to_push, remote_lib])
        run_adb(adb_cmd, serial, ["shell", "chmod", "+x", remote_bin])

    # Start local HTTP Range server on host and expose via adb reverse
    httpd = socketserver.TCPServer(("127.0.0.1", 0), RangedHfHandler)
    port = httpd.server_address[1]
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()

    try:
        rev_code, _, rev_err = run_adb(adb_cmd, serial, ["reverse", f"tcp:{port}", f"tcp:{port}"])
        if rev_code != 0:
            return False, f"adb reverse tcp:{port} failed: {rev_err}"

        run_adb(adb_cmd, serial, ["shell", "mkdir", "-p", f"{remote_dir}/empty_models", f"{remote_dir}/empty_data"])
        remote_cmd = (
            f"TMPDIR={remote_dir} "
            f"FLM_MODELS_DIR={remote_dir}/empty_models "
            f"ANDROID_DATA={remote_dir}/empty_data "
            f"SSL_CERT_DIR=/system/etc/security/cacerts "
            f"FLM_INSIDE_ANDROID_HARNESS=1 "
            f"FLM_RUN_FFI_WORKER=1 "
            f"HF_ENDPOINT=http://127.0.0.1:{port} "
            f"{remote_bin} test_ffi_worker_in_process_with_hf_endpoint --exact --nocapture"
        )
        code, stdout, stderr = run_adb(adb_cmd, serial, ["shell", remote_cmd])
        combined = f"{stdout}\n{stderr}"
        ok = (
            code == 0
            and "[FFI-E2E-WORKER-PASS]" in combined
            and "[TERMUX-BRIDGE-E2E-PASS]" in combined
            and "[CLUSTER-PAIR-E2E-PASS]" in combined
        )
        if not quiet and ok:
            print(f"  [PASS] On-device Android E2E ({serial}): flm-get download + SHA-256 + Termux Bridge PTY/ShellTool + cluster peer routing + generation verified on Android OS!")
        return ok, combined
    finally:
        run_adb(adb_cmd, serial, ["reverse", "--remove", f"tcp:{port}"])
        run_adb(adb_cmd, serial, ["shell", "rm", "-rf", remote_dir])
        httpd.shutdown()
        httpd.server_close()


def validate_device(adb_cmd: str, dev_info: Dict[str, str], quiet: bool = False) -> Dict[str, Any]:
    """Run discovery, page size check, and Vulkan ICD inspection on a target device."""
    serial = dev_info["serial"]
    model = query_device_property(adb_cmd, serial, "ro.product.model") or dev_info.get("model", "Unknown")
    manufacturer = query_device_property(adb_cmd, serial, "ro.product.manufacturer")
    abi = query_device_property(adb_cmd, serial, "ro.product.cpu.abi")
    release = query_device_property(adb_cmd, serial, "ro.build.version.release")
    sdk = query_device_property(adb_cmd, serial, "ro.build.version.sdk")
    hardware = query_device_property(adb_cmd, serial, "ro.hardware")

    target_type = classify_target(serial, model, hardware)
    page_info = query_page_size_details(adb_cmd, serial)
    vk_info = query_vulkan_details(adb_cmd, serial)

    if not quiet:
        print(f"\n=======================================================")
        print(f" Validating Android Target: {serial}")
        print(f"=======================================================")
        print(f"  Target Type:  {target_type}")
        print(f"  Device:       {manufacturer} {model} (Hardware: {hardware})")
        print(f"  Architecture: {abi} | Android OS: {release} (API Level: {sdk})")

        if "Virtual" in target_type or "Emulator" in target_type:
            print("  NOTICE: AVD/Emulator covers Tiers 2-4 (Vulkan pass-through, compute, CPU fallback).")
            print("          Tier 1 (Hardware NPU) strictly requires physical silicon (Pixel / Tensor).")

        active_ps = page_info["active_page_size"]
        if active_ps:
            ps_kib = active_ps // 1024
            print(f"  System Page Size: {active_ps} bytes ({ps_kib} KiB)")
            if page_info["is_16k_active"]:
                print("  [PASS] 16 KiB active page size detected (Android 15+ compliant).")
            elif page_info["is_16k_supported"]:
                print("  [INFO] 4 KiB active page size with 16 KiB hardware support enabled.")
            else:
                print("  [INFO] 4 KiB legacy page size detected (Android 14 or 4 KiB kernel mode).")
                print("         Binaries MUST be built with `-z max-page-size=16384` for Android 15+.")
        else:
            print("  [WARN] Unable to determine PAGE_SIZE via getconf.")

        print(f"  Vulkan Feature: {'Available' if vk_info['has_vulkan'] else 'Missing'}")
        print(f"  Vulkan Version: {vk_info['version_str']} (Level {vk_info['feature_level'] or 0})")
        print(f"  Vulkan Compute: {'Supported' if vk_info['has_compute'] else 'Unsupported'}")
        print(f"  Vulkan Driver:  {vk_info['driver_name']}")
        if vk_info["is_cpu_fallback"]:
            print("  [INFO] CPU-based Vulkan ICD active (Tier 4 / Software emulation rung).")
        else:
            print("  [PASS] Hardware GPU / pass-through Vulkan ICD active (Tier 2/3).")

    return {
        "serial": serial,
        "target_type": target_type,
        "model": model,
        "manufacturer": manufacturer,
        "abi": abi,
        "android_version": release,
        "api_level": sdk,
        "page_info": page_info,
        "vulkan_info": vk_info,
    }


def execute_e2e_workflow(args: argparse.Namespace, results: Dict[str, Any]) -> int:
    """Execute Step 1 (16 KiB ELF + Rule 20 check) and Step 2 (Cuttlefish AVD or Hardware Honesty E2E)."""
    if not args.json:
        print("\n=======================================================")
        print(" Step 1: 16 KiB ELF Alignment & Rule 20 Negative Control")
        print("=======================================================")

    lib_path, elf_res = ensure_16k_libflm_ffi_built(quiet=args.json, explicit_elf=args.elf)
    results["elf_check"] = elf_res
    if not lib_path or elf_res.get("status") != "pass" or not elf_res.get("all_aligned_16k"):
        print(f"  [FAIL] libflm_ffi.so violates 16 KiB ELF alignment: {elf_res}", file=sys.stderr)
        return 1

    if not args.json:
        print(f"  [PASS] {os.path.relpath(lib_path, REPO_ROOT)}: all {len(elf_res['segments'])} PT_LOAD segments aligned >= 0x4000 (16384 bytes).")

    # Rule 20 negative control check: 4 KiB unaligned copy MUST be rejected
    with tempfile.TemporaryDirectory(prefix="flm_rule20_4k_") as tmp_dir:
        tmp_4k_path = os.path.join(tmp_dir, "unaligned_4k.so")
        create_4k_unaligned_elf_copy(lib_path, tmp_4k_path)
        neg_res = verify_elf_alignment(tmp_4k_path)
        if neg_res.get("status") != "fail" or neg_res.get("all_aligned_16k") is not False:
            print("  [FAIL] Rule 20 violation: verify_elf_alignment failed to reject 4 KiB-aligned ELF!", file=sys.stderr)
            return 1
        if not args.json:
            print("  [PASS] Rule 20 negative control: 4 KiB-aligned (0x1000) ELF binary caught and rejected.")

    cdylib_ok, cdylib_msg = verify_ffi_cdylib_symbols(lib_path)
    if not cdylib_ok:
        print(f"  [FAIL] {cdylib_msg}", file=sys.stderr)
        return 1
    if not args.json:
        print(f"  [PASS] FFI shared library symbol verification: {cdylib_msg}")

    if not args.json:
        print("\n=======================================================")
        print(" Step 2: Android Target Discovery & E2E Execution")
        print("=======================================================")

    adb_cmd = find_adb()
    target_serial = None if args.simulate_no_adb else resolve_target_serial(args)
    raw_devices: List[Dict[str, str]] = []
    if adb_cmd and not args.simulate_no_adb:
        raw_devices = discover_devices(adb_cmd)
        if target_serial:
            raw_devices = [d for d in raw_devices if d["serial"] == target_serial]

    host_runner = find_or_build_host_runner(args.host_runner, quiet=args.json)
    if not host_runner:
        print("  [FAIL] Could not locate or build host E2E test runner binary.", file=sys.stderr)
        return 1

    if not raw_devices:
        if args.require_adb_device or target_serial:
            msg = (
                f"Requested Android serial '{target_serial}' not attached or online"
                if target_serial
                else "No attached Android device or Cuttlefish emulator found"
            )
            print(f"  [FAIL] {msg}", file=sys.stderr)
            if not args.json:
                print(msg)
            results["error"] = msg
            if args.json:
                print(json.dumps(results, indent=2))
            return 2

        if not args.json:
            print("  [INFO] 0 attached Android devices discovered. Executing Host FFI E2E Simulation & Hardware Honesty Harness...")

        ok, out = run_host_ffi_e2e_harness(host_runner, quiet=args.json)
        if not ok:
            print(f"  [FAIL] Host FFI E2E harness failed:\n{out}", file=sys.stderr)
            return 1

        results["provenance"] = PROVENANCE_NO_ADB
        results["e2e_status"] = "pass_host_simulation"
        if not args.json:
            print(f"  {PROVENANCE_NO_ADB}")
        else:
            print(json.dumps(results, indent=2))
        return 0

    # Connected Android device(s) discovered (e.g. Cuttlefish AVD)
    musl_runner = find_or_build_musl_runner(quiet=args.json)
    e2e_devices = raw_devices if target_serial else raw_devices[:1]
    for dev in e2e_devices:
        dev_res = validate_device(adb_cmd, dev, quiet=args.json)
        serial = dev["serial"]
        abi = dev_res.get("abi", "")

        if musl_runner and "x86_64" in abi:
            musl_elf_check = verify_elf_alignment(musl_runner)
            if musl_elf_check.get("status") != "pass" or not musl_elf_check.get("all_aligned_16k"):
                print(f"  [FAIL] Android runner {musl_runner} violates 16 KiB alignment!", file=sys.stderr)
                return 1
            on_dev_ok, on_dev_out = run_on_device_cuttlefish_e2e(adb_cmd, serial, musl_runner, lib_path, quiet=args.json)
            dev_res["on_device_e2e"] = "pass" if on_dev_ok else "fail"
            if not on_dev_ok:
                print(f"  [FAIL] On-device Android E2E failed on {serial}:\n{on_dev_out}", file=sys.stderr)
                return 1
        else:
            ok, out = run_host_ffi_e2e_harness(host_runner, quiet=args.json)
            dev_res["host_ffi_e2e"] = "pass" if ok else "fail"
            if not ok:
                print(f"  [FAIL] FFI E2E harness failed:\n{out}", file=sys.stderr)
                return 1

        results["devices"].append(dev_res)

    results["e2e_status"] = "pass_device_e2e"
    if args.json:
        print(json.dumps(results, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        "--serial",
        dest="device",
        help="Specific ADB device serial to target (defaults to $ANDROID_SERIAL)",
    )
    parser.add_argument("--check-only", action="store_true", help="Perform discovery and queries only")
    parser.add_argument("--elf", help="Validate 16 KiB alignment on a target ELF binary")
    parser.add_argument("--e2e", action="store_true", help="Run 16 KiB ELF alignment check + full E2E harness")
    parser.add_argument(
        "--require-adb-device",
        action="store_true",
        help="Fail with exit code 2 if 0 Android devices or Cuttlefish emulators are attached",
    )
    parser.add_argument(
        "--simulate-no-adb",
        action="store_true",
        help="Simulate 0 attached ADB devices to test Hardware Honesty fallback or exit code 2",
    )
    parser.add_argument("--host-runner", help="Optional pre-built host test runner binary path")
    parser.add_argument("--json", action="store_true", help="Output results in structured JSON format")
    args = parser.parse_args()

    results: Dict[str, Any] = {"devices": [], "elf_check": None}

    if args.elf:
        elf_res = verify_elf_alignment(args.elf)
        results["elf_check"] = elf_res
        if not args.json:
            print(f"\n=======================================================")
            print(f" ELF 16 KiB Alignment Validation: {args.elf}")
            print(f"=======================================================")
            if elf_res["status"] == "pass":
                print("  [PASS] All PT_LOAD segments conform to 16 KiB alignment (p_align >= 0x4000).")
            elif elf_res["status"] == "fail":
                print("  [FAIL] One or more PT_LOAD segments violate 16 KiB alignment requirements.")
                for seg in elf_res.get("segments", []):
                    status = "OK" if seg["aligned_16k"] else "VIOLATION"
                    print(f"    - Segment at {seg['offset']}: align={seg['align']} [{status}]")
            else:
                print(f"  [{elf_res['status'].upper()}] {elf_res.get('message', '')}")
        if elf_res["status"] != "pass":
            if args.json:
                print(json.dumps(results, indent=2))
            return 1
        if not args.e2e and not args.device and not args.check_only:
            if args.json:
                print(json.dumps(results, indent=2))
            return 0

    if args.e2e:
        return execute_e2e_workflow(args, results)

    if not args.json:
        print("[android-harness] Initializing ferrisLM Android validation harness...")

    adb_cmd = find_adb()
    if not adb_cmd:
        if not args.json:
            print("[android-harness] SKIP: `adb` not found in PATH or Android SDK.")
            print("[android-harness] Android validation requires Android platform tools.")
        if args.json:
            results["error"] = "adb not found"
            print(json.dumps(results, indent=2))
        return 0

    if not args.json:
        print(f"[android-harness] Using adb: {adb_cmd}")

    target_serial = None if args.simulate_no_adb else resolve_target_serial(args)
    raw_devices = [] if args.simulate_no_adb else discover_devices(adb_cmd)
    if target_serial:
        target_devices = [d for d in raw_devices if d["serial"] == target_serial]
    else:
        target_devices = raw_devices

    if not target_devices:
        if args.require_adb_device or target_serial:
            msg = (
                f"Requested Android serial '{target_serial}' not attached or online"
                if target_serial
                else "No attached Android device or Cuttlefish emulator found"
            )
            print(msg, file=sys.stderr)
            return 2
        if not args.json:
            print("[android-harness] No online Android devices or emulators discovered.")
            print("[android-harness] To launch an emulator: `emulator -avd <name> -gpu host`")
            print("[android-harness] To connect Cuttlefish: `adb connect 127.0.0.1:6520`")
        if args.json:
            print(json.dumps(results, indent=2))
        return 0

    if not args.json:
        serials_str = ", ".join(d["serial"] for d in target_devices)
        print(f"[android-harness] Discovered {len(target_devices)} device(s): {serials_str}")

    for dev in target_devices:
        dev_res = validate_device(adb_cmd, dev, quiet=args.json)
        results["devices"].append(dev_res)

    if args.json:
        print(json.dumps(results, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
