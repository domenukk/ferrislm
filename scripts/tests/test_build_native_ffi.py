#!/usr/bin/env python3
"""Unit and Gate-R tests for `scripts/build_native_ffi.py` (`L177.C.2`)."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent

ANDROID_AARCH64_TARGET = "aarch64-linux-android"
ANDROID_X86_64_TARGET = "x86_64-linux-android"
CUSTOM_RUSTFLAG = "-C debuginfo=1"
MACHO_MAGIC_64_LE = b"\xcf\xfa\xed\xfe"
SUBPROCESS_TIMEOUT_SECONDS = 30

APPLE_EXPECTED_TRIPLES = (
    ("aarch64-apple-darwin", "arm64-apple-macos11.0"),
    ("x86_64-apple-darwin", "x86_64-apple-macos11.0"),
    ("aarch64-apple-ios", "arm64-apple-ios14.0"),
    ("aarch64-apple-ios-sim", "arm64-apple-ios14.0-simulator"),
    ("x86_64-apple-ios", "x86_64-apple-ios14.0-simulator"),
)

EXPECTED_TBD_FILES = (
    "libSystem.tbd",
    "libSystem.B.tbd",
    "libc.tbd",
    "libm.tbd",
    "libobjc.A.tbd",
    "libiconv.tbd",
)


def _load_build_native_ffi() -> ModuleType:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import build_native_ffi

    return build_native_ffi


bnf = _load_build_native_ffi()


def _create_fake_ndk(root: Path) -> Path:
    ndk_root = root / "fake-ndk"
    bin_dir = ndk_root / "toolchains" / "llvm" / "prebuilt" / "linux-x86_64" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for tool_name in (
        "aarch64-linux-android29-clang",
        "aarch64-linux-android29-clang++",
        "x86_64-linux-android29-clang",
        "x86_64-linux-android29-clang++",
        "llvm-ar",
    ):
        tool_path = bin_dir / tool_name
        tool_path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        tool_path.chmod(0o755)
    return ndk_root


class TestBuildNativeFfiAndroidFlags(unittest.TestCase):
    def test_configure_android_env_sets_page_size_when_rustflags_unset_or_empty(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_path = Path(raw_tmp)
            ndk_root = _create_fake_ndk(tmp_path)
            with mock.patch.dict(os.environ, {"ANDROID_NDK_HOME": str(ndk_root)}, clear=False):
                env_unset: dict[str, str] = {}
                bnf.configure_android_env(tmp_path, ANDROID_AARCH64_TARGET, env_unset)
                self.assertEqual(env_unset.get("RUSTFLAGS"), bnf.ANDROID_PAGE_SIZE_RUSTFLAG)

                env_empty: dict[str, str] = {"RUSTFLAGS": "   "}
                bnf.configure_android_env(tmp_path, ANDROID_X86_64_TARGET, env_empty)
                self.assertEqual(env_empty.get("RUSTFLAGS"), bnf.ANDROID_PAGE_SIZE_RUSTFLAG)

                env_existing: dict[str, str] = {"RUSTFLAGS": CUSTOM_RUSTFLAG}
                bnf.configure_android_env(tmp_path, ANDROID_AARCH64_TARGET, env_existing)
                self.assertEqual(
                    env_existing.get("RUSTFLAGS"),
                    f"{CUSTOM_RUSTFLAG} {bnf.ANDROID_PAGE_SIZE_RUSTFLAG}",
                )

                # Idempotence when already present
                bnf.configure_android_env(tmp_path, ANDROID_AARCH64_TARGET, env_existing)
                self.assertEqual(
                    env_existing["RUSTFLAGS"].count(bnf.ANDROID_PAGE_SIZE_RUSTFLAG),
                    1,
                )


class TestBuildNativeFfiAppleCrossEnv(unittest.TestCase):
    def test_configure_apple_cross_env_generates_tbd_stubs_and_linker_wrapper(self) -> None:
        def fake_which(cmd: str) -> str | None:
            mapping = {
                "xcrun": None,
                "clang": "/usr/bin/clang",
                "ld64.lld": "/usr/bin/ld64.lld",
                "llvm-ar": "/usr/bin/llvm-ar",
            }
            return mapping.get(cmd)

        with tempfile.TemporaryDirectory() as raw_tmp:
            target_dir = Path(raw_tmp)
            with mock.patch("build_native_ffi.shutil.which", side_effect=fake_which):
                for rust_target, clang_triple in APPLE_EXPECTED_TRIPLES:
                    env: dict[str, str] = {}
                    bnf.configure_apple_cross_env(target_dir, rust_target, env)

                    sdk_dir = target_dir / "apple-cross-sdk"
                    lib_dir = sdk_dir / "usr" / "lib"
                    self.assertTrue(lib_dir.is_dir())
                    for tbd_name in EXPECTED_TBD_FILES:
                        tbd_path = lib_dir / tbd_name
                        self.assertTrue(tbd_path.is_file(), f"Missing {tbd_name}")
                        self.assertIn("!tapi-tbd", tbd_path.read_text(encoding="utf-8"))

                    cc_suffix = rust_target.replace("-", "_")
                    linker_key = f"CARGO_TARGET_{cc_suffix.upper()}_LINKER"
                    cflags_key = f"CFLAGS_{cc_suffix}"
                    linker_script = sdk_dir / f"apple-ld-{rust_target}.sh"

                    self.assertTrue(linker_script.is_file())
                    if os.name != "nt":
                        mode = stat.S_IMODE(linker_script.stat().st_mode)
                        self.assertEqual(mode, 0o755)
                    self.assertEqual(env.get(linker_key), str(linker_script))
                    self.assertIn(cflags_key, env)
                    self.assertIn(clang_triple, env[cflags_key])

                    script_body = linker_script.read_text(encoding="utf-8")
                    self.assertIn(f"-target {clang_triple}", script_body)
                    self.assertIn("-fuse-ld=lld", script_body)
                    self.assertIn("-Wl,-undefined,dynamic_lookup", script_body)

    def test_apple_cross_linker_links_macho_dylib_with_host_clang_and_lld(self) -> None:
        if shutil.which("xcrun") is not None:
            return
        if shutil.which("clang") is None or (
            shutil.which("ld64.lld") is None and shutil.which("ld.lld") is None
        ):
            return
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_dir = Path(raw_tmp)
            c_src = tmp_dir / "sample.c"
            c_src.write_text(
                "#include <stdlib.h>\nint flm_probe_symbol(int x) { return x + 7; }\n",
                encoding="utf-8",
            )
            for rust_target, extra_args in (
                ("aarch64-apple-darwin", ["-arch", "arm64", "-mmacosx-version-min=11.0.0"]),
                ("aarch64-apple-ios", ["-target", "arm64-apple-ios14.0.0"]),
            ):
                env: dict[str, str] = {}
                bnf.configure_apple_cross_env(tmp_dir, rust_target, env)
                cc_suffix = rust_target.replace("-", "_")
                linker = env[f"CARGO_TARGET_{cc_suffix.upper()}_LINKER"]
                obj_path = tmp_dir / f"sample_{cc_suffix}.o"
                dylib_path = tmp_dir / f"libsample_{cc_suffix}.dylib"

                compile_cmd = [
                    "clang",
                    *env[f"CFLAGS_{cc_suffix}"].split(),
                    "-c",
                    str(c_src),
                    "-o",
                    str(obj_path),
                ]
                comp = subprocess.run(
                    compile_cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=SUBPROCESS_TIMEOUT_SECONDS,
                )
                self.assertEqual(comp.returncode, 0, comp.stderr)

                link_cmd = [
                    linker,
                    str(obj_path),
                    "-lSystem",
                    "-lc",
                    "-lm",
                    *extra_args,
                    "-dynamiclib",
                    "-o",
                    str(dylib_path),
                ]
                linked = subprocess.run(
                    link_cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=SUBPROCESS_TIMEOUT_SECONDS,
                )
                self.assertEqual(linked.returncode, 0, linked.stderr)
                self.assertEqual(dylib_path.read_bytes()[:4], MACHO_MAGIC_64_LE)

    def test_parse_args_and_android_abi_dir(self) -> None:
        parsed = bnf.parse_args(
            [
                "--profile",
                "debug",
                "--package",
                "flm-ffi",
                "--target",
                "aarch64-apple-darwin",
                "--no-universal",
                "--require-moltenvk",
            ]
        )
        self.assertEqual(parsed.profile, "debug")
        self.assertEqual(parsed.package, "flm-ffi")
        self.assertEqual(parsed.target, "aarch64-apple-darwin")
        self.assertTrue(parsed.no_universal)
        self.assertTrue(parsed.require_moltenvk)
        self.assertEqual(bnf.android_abi_dir(ANDROID_AARCH64_TARGET), "arm64-v8a")
        self.assertEqual(bnf.android_abi_dir(ANDROID_X86_64_TARGET), "x86_64")

    def test_build_cargo_command_selects_cdylib_for_desktop_and_staticlib_for_ios(self) -> None:
        desktop_args = bnf.parse_args(["--profile", "release", "--package", "flm-ffi"])
        desktop_cmd = bnf._build_cargo_command(desktop_args, None, "8", False)
        self.assertEqual(desktop_cmd[:2], ["cargo", "rustc"])
        self.assertEqual(desktop_cmd[desktop_cmd.index("--crate-type") + 1], "cdylib")

        android_cmd = bnf._build_cargo_command(desktop_args, ANDROID_AARCH64_TARGET, "8", False)
        self.assertEqual(android_cmd[:2], ["cargo", "rustc"])
        self.assertEqual(android_cmd[android_cmd.index("--crate-type") + 1], "cdylib")

        mac_native_cmd = bnf._build_cargo_command(desktop_args, "aarch64-apple-darwin", "8", False)
        self.assertEqual(mac_native_cmd[mac_native_cmd.index("--crate-type") + 1], "cdylib")

        mac_cross_cmd = bnf._build_cargo_command(desktop_args, "aarch64-apple-darwin", "8", True)
        self.assertEqual(mac_cross_cmd[mac_cross_cmd.index("--crate-type") + 1], "staticlib")

        ios_cmd = bnf._build_cargo_command(desktop_args, "aarch64-apple-ios", "8", False)
        self.assertEqual(ios_cmd[:2], ["cargo", "rustc"])
        self.assertEqual(ios_cmd[ios_cmd.index("--crate-type") + 1], "staticlib")

        ios_sim_cmd = bnf._build_cargo_command(desktop_args, "aarch64-apple-ios-sim", "8", False)
        self.assertEqual(ios_sim_cmd[ios_sim_cmd.index("--crate-type") + 1], "staticlib")

        cli_args = bnf.parse_args(["--profile", "release", "--package", "flm-cli"])
        cli_cmd = bnf._build_cargo_command(cli_args, None, "8", False)
        self.assertEqual(cli_cmd[:2], ["cargo", "build"])


class TestBuildNativeFfiMoltenVkIntegrity(unittest.TestCase):
    def _build_moltenvk_tar(self, tar_path: Path, payload: bytes) -> str:
        import hashlib
        import io
        import tarfile

        with tarfile.open(tar_path, "w") as tf:
            info = tarfile.TarInfo(name="MoltenVK/MoltenVK/dylib/macOS/libMoltenVK.dylib")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
        return hashlib.sha256(tar_path.read_bytes()).hexdigest()

    def test_ensure_moltenvk_verifies_sha256_and_stages_dylib(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_dir = Path(raw_tmp)
            fake_home = tmp_dir / "home"
            fake_repo = tmp_dir / "repo"
            stage_dir = tmp_dir / "stage"
            src_tar = tmp_dir / "source-moltenvk.tar"
            dylib_bytes = MACHO_MAGIC_64_LE + b"\x07\x00\x00\x01" + b"\x00" * 56
            expected_sha = self._build_moltenvk_tar(src_tar, dylib_bytes)

            def fake_urlretrieve(_url: str, dest: Path) -> tuple[Path, None]:
                shutil.copyfile(src_tar, dest)
                return dest, None

            with (
                mock.patch("build_native_ffi.Path.home", return_value=fake_home),
                mock.patch("urllib.request.urlretrieve", side_effect=fake_urlretrieve),
                mock.patch.dict(
                    os.environ,
                    {
                        "FLM_MOLTENVK_URL": "https://downloads.khronos.org/test/MoltenVK-macos.tar",
                        "FLM_MOLTENVK_SHA256": expected_sha,
                    },
                    clear=False,
                ),
            ):
                res = bnf.ensure_moltenvk(fake_repo, [stage_dir], force_fetch=True, require=True)

            self.assertIsNotNone(res)
            staged = stage_dir / "libMoltenVK.dylib"
            self.assertTrue(staged.is_file())
            self.assertEqual(staged.read_bytes(), dylib_bytes)

    def test_ensure_moltenvk_rejects_sha256_mismatch_and_non_https(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_dir = Path(raw_tmp)
            fake_home = tmp_dir / "home"
            fake_repo = tmp_dir / "repo"
            src_tar = tmp_dir / "tampered-moltenvk.tar"
            self._build_moltenvk_tar(src_tar, b"tampered")

            def fake_urlretrieve(_url: str, dest: Path) -> tuple[Path, None]:
                shutil.copyfile(src_tar, dest)
                return dest, None

            with (
                mock.patch("build_native_ffi.Path.home", return_value=fake_home),
                mock.patch("urllib.request.urlretrieve", side_effect=fake_urlretrieve),
                mock.patch.dict(
                    os.environ,
                    {
                        "FLM_MOLTENVK_URL": "https://downloads.khronos.org/test/MoltenVK-macos.tar",
                        "FLM_MOLTENVK_SHA256": "f" * 64,
                    },
                    clear=False,
                ),
            ):
                res = bnf.ensure_moltenvk(fake_repo, [], force_fetch=True, require=True)
                self.assertIsNone(res)

            with (
                mock.patch("build_native_ffi.Path.home", return_value=fake_home),
                mock.patch.dict(
                    os.environ,
                    {
                        "FLM_MOLTENVK_URL": "http://downloads.khronos.org/insecure.tar",
                        "FLM_MOLTENVK_SHA256": "f" * 64,
                        "FLM_FORCE_MOLTENVK_FETCH": "1",
                    },
                    clear=False,
                ),
            ):
                rc = bnf.main(["--fetch-moltenvk", "--out-dir", str(tmp_dir / "out")])
                self.assertEqual(rc, 1)


class TestBuildNativeFfiAppleStaticlibStrip(unittest.TestCase):
    def test_parse_args_no_strip_staticlib_flag(self) -> None:
        default_parsed = bnf.parse_args([])
        self.assertFalse(default_parsed.no_strip_staticlib)
        opted_out = bnf.parse_args(["--no-strip-staticlib"])
        self.assertTrue(opted_out.no_strip_staticlib)

    def test_strip_apple_staticlib_runs_strip_s_atomically_on_darwin(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_dir = Path(raw_tmp)
            archive = tmp_dir / "libflm_ffi.a"
            original = b"!<arch>\n" + (b"\xaa" * 2048)
            trimmed = b"!<arch>\n" + (b"\xbb" * 512)
            archive.write_bytes(original)

            recorded_cmds: list[list[str]] = []

            def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                recorded_cmds.append(cmd)
                if cmd[:3] == ["/usr/bin/xcrun", "--find", "llvm-strip"]:
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not found")
                if cmd[:2] == ["/usr/bin/xcrun", "nm"]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="0000000000000000 T _sym_a\n0000000000000010 T _sym_b\n", stderr="")
                target_file = Path(cmd[-1])
                self.assertNotEqual(target_file.resolve(), archive.resolve())
                target_file.write_bytes(trimmed)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                mock.patch("build_native_ffi.shutil.which", side_effect=lambda c: "/usr/bin/xcrun" if c == "xcrun" else None),
                mock.patch("build_native_ffi.subprocess.run", side_effect=fake_run),
                mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop(bnf.SKIP_STATICLIB_STRIP_ENV, None)
                before, after, stripped = bnf.strip_apple_staticlib_debug_symbols(
                    archive,
                    enabled=True,
                    host_system="Darwin",
                )

            self.assertTrue(stripped)
            self.assertEqual(before, len(original))
            self.assertEqual(after, len(trimmed))
            self.assertEqual(archive.read_bytes(), trimmed)
            self.assertEqual(recorded_cmds[1][:3], ["/usr/bin/xcrun", "strip", "-S"])
            self.assertFalse((tmp_dir / ".libflm_ffi.a.strip.tmp").exists())

    def test_strip_apple_staticlib_prefers_llvm_strip_and_rejects_apple_strip_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_dir = Path(raw_tmp)
            archive = tmp_dir / "libflm_ffi.a"
            original = b"!<arch>\n" + (b"\xaa" * 2048)
            trimmed = b"!<arch>\n" + (b"\xbb" * 1024)
            archive.write_bytes(original)

            # 1) When `llvm-strip` is present, prefer it and skip duplicate nm scan.
            llvm_cmds: list[list[str]] = []

            def fake_llvm(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                llvm_cmds.append(cmd)
                Path(cmd[-1]).write_bytes(trimmed)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                mock.patch(
                    "build_native_ffi.shutil.which",
                    side_effect=lambda c: "/mock/bin/llvm-strip" if c == "llvm-strip" else None,
                ),
                mock.patch("build_native_ffi.subprocess.run", side_effect=fake_llvm),
            ):
                before, after, stripped = bnf.strip_apple_staticlib_debug_symbols(
                    archive,
                    enabled=True,
                    host_system="Darwin",
                )

            self.assertTrue(stripped)
            self.assertEqual((before, after), (len(original), len(trimmed)))
            self.assertEqual(len(llvm_cmds), 1)
            self.assertEqual(llvm_cmds[0][:2], ["/mock/bin/llvm-strip", "-S"])

            # 2) When Apple `strip -S` creates duplicate ThinLTO symbols, preserve original archive.
            archive.write_bytes(original)

            def fake_dup_apple(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                if cmd[:3] == ["/usr/bin/xcrun", "--find", "llvm-strip"]:
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
                if cmd[:3] == ["/usr/bin/xcrun", "strip", "-S"]:
                    Path(cmd[-1]).write_bytes(trimmed)
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if cmd[:2] == ["/usr/bin/xcrun", "nm"]:
                    dup_nm = (
                        "0000000000000000 T __RINv_dup\n"
                        "0000000000000000 T __RINv_dup\n"
                    )
                    return subprocess.CompletedProcess(cmd, 0, stdout=dup_nm, stderr="")
                raise AssertionError(f"unexpected cmd: {cmd}")

            with (
                mock.patch(
                    "build_native_ffi.shutil.which",
                    side_effect=lambda c: "/usr/bin/xcrun" if c == "xcrun" else None,
                ),
                mock.patch("build_native_ffi.subprocess.run", side_effect=fake_dup_apple),
            ):
                before_dup, after_dup, stripped_dup = bnf.strip_apple_staticlib_debug_symbols(
                    archive,
                    enabled=True,
                    host_system="Darwin",
                )

            self.assertFalse(stripped_dup)
            self.assertEqual((before_dup, after_dup), (len(original), len(original)))
            self.assertEqual(archive.read_bytes(), original)
            self.assertFalse((tmp_dir / ".libflm_ffi.a.strip.tmp").exists())

    def test_strip_apple_staticlib_preserves_archive_on_failure_and_honors_skip(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_dir = Path(raw_tmp)
            archive = tmp_dir / "libflm_ffi.a"
            original = b"!<arch>\n" + (b"\xcc" * 1024)
            archive.write_bytes(original)

            def failing_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                Path(cmd[-1]).write_bytes(b"corrupt")
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="strip failed")

            with (
                mock.patch("build_native_ffi.shutil.which", return_value="/usr/bin/strip"),
                mock.patch("build_native_ffi.subprocess.run", side_effect=failing_run),
            ):
                before, after, stripped = bnf.strip_apple_staticlib_debug_symbols(
                    archive,
                    enabled=True,
                    host_system="Darwin",
                )

            self.assertFalse(stripped)
            self.assertEqual(before, len(original))
            self.assertEqual(after, len(original))
            self.assertEqual(archive.read_bytes(), original)
            self.assertFalse((tmp_dir / ".libflm_ffi.a.strip.tmp").exists())

            # Disabled via flag, env var, or non-Darwin host must never invoke strip.
            with mock.patch("build_native_ffi.subprocess.run") as mock_run:
                self.assertEqual(
                    bnf.strip_apple_staticlib_debug_symbols(archive, enabled=False, host_system="Darwin"),
                    (len(original), len(original), False),
                )
                self.assertEqual(
                    bnf.strip_apple_staticlib_debug_symbols(archive, enabled=True, host_system="Linux"),
                    (len(original), len(original), False),
                )
                with mock.patch.dict(os.environ, {bnf.SKIP_STATICLIB_STRIP_ENV: "1"}, clear=False):
                    self.assertEqual(
                        bnf.strip_apple_staticlib_debug_symbols(archive, enabled=True, host_system="Darwin"),
                        (len(original), len(original), False),
                    )
                mock_run.assert_not_called()

    def test_stage_built_artifacts_strips_ios_release_once_and_skips_debug(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_dir = Path(raw_tmp)
            repo_root = tmp_dir / "repo"
            target_dir = tmp_dir / "ios-build"
            built_release = target_dir / "aarch64-apple-ios" / "release" / "libflm_ffi.a"
            built_release.parent.mkdir(parents=True, exist_ok=True)
            built_release.write_bytes(b"!<arch>\n" + b"X" * 4096)

            dest_a = repo_root / "target" / "aarch64-apple-ios" / "release"
            dest_b = repo_root / "app" / "build" / "native"

            def fake_strip(path: Path, *, enabled: bool = True, host_system: str | None = None) -> tuple[int, int, bool]:
                self.assertTrue(enabled)
                before = path.stat().st_size
                path.write_bytes(b"!<arch>\n" + b"Y" * 1024)
                return (before, path.stat().st_size, True)

            with mock.patch("build_native_ffi.strip_apple_staticlib_debug_symbols", side_effect=fake_strip) as mock_strip:
                rc = bnf._stage_built_artifacts(
                    repo_root=repo_root,
                    target="aarch64-apple-ios",
                    profile_dir_name="release",
                    target_dir=target_dir,
                    env_target_dir=None,
                    lib_names=["libflm_ffi.a"],
                    dest_dirs=[dest_a, dest_b],
                    strip_staticlib=True,
                )

            self.assertEqual(rc, 0)
            self.assertEqual(mock_strip.call_count, 1)
            self.assertEqual((dest_a / "libflm_ffi.a").read_bytes(), b"!<arch>\n" + b"Y" * 1024)
            self.assertEqual((dest_b / "libflm_ffi.a").read_bytes(), b"!<arch>\n" + b"Y" * 1024)

            # Debug profile must not strip symbols.
            built_debug = target_dir / "aarch64-apple-ios" / "debug" / "libflm_ffi.a"
            built_debug.parent.mkdir(parents=True, exist_ok=True)
            built_debug.write_bytes(b"!<arch>\n" + b"Z" * 2048)
            debug_dest = repo_root / "target" / "aarch64-apple-ios" / "debug"
            with mock.patch("build_native_ffi.strip_apple_staticlib_debug_symbols") as mock_debug_strip:
                rc_dbg = bnf._stage_built_artifacts(
                    repo_root=repo_root,
                    target="aarch64-apple-ios",
                    profile_dir_name="debug",
                    target_dir=target_dir,
                    env_target_dir=None,
                    lib_names=["libflm_ffi.a"],
                    dest_dirs=[debug_dest],
                    strip_staticlib=True,
                )
            self.assertEqual(rc_dbg, 0)
            mock_debug_strip.assert_not_called()


if __name__ == "__main__":
    unittest.main()
