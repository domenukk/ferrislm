#!/usr/bin/env python3
"""Unit tests for Cargo 1.100+ and legacy test executable discovery in `scripts/validate_android_harness.py`."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent

TEST_TARGET_NAME = "test_android_16k_alignment_and_e2e"
OTHER_TARGET_NAME = "flm_ffi"
CRATE_DIR_NAME = "flm-ffi"
LEGACY_HASH = "a1b2c3d4e5f60718"
CARGO_1100_HASH_OLD = "7c6b5a4938271605"
CARGO_1100_HASH_NEW = "9f8e7d6c5b4a3210"
OLDER_MTIME = 1_700_000_100.0
MIDDLE_MTIME = 1_700_000_200.0
NEWER_MTIME = 1_700_000_300.0
EXECUTABLE_MODE = 0o755
NON_EXECUTABLE_MODE = 0o644


def _load_validate_android_harness() -> ModuleType:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import validate_android_harness

    return validate_android_harness


vah = _load_validate_android_harness()


def _create_file(path: Path, mode: int, mtime: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"#!/bin/sh\nexit 0\n")
    path.chmod(mode)
    os.utime(path, (mtime, mtime))
    return path


class TestCargoRunnerDiscovery(unittest.TestCase):
    def test_find_runner_candidates_discovers_cargo_1100_and_legacy_newest_first(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            profile_dir = Path(raw_tmp) / "debug"
            legacy_bin = _create_file(
                profile_dir / "deps" / f"{TEST_TARGET_NAME}-{LEGACY_HASH}",
                EXECUTABLE_MODE,
                MIDDLE_MTIME,
            )
            _create_file(
                profile_dir / "deps" / f"{TEST_TARGET_NAME}-{LEGACY_HASH}.d",
                EXECUTABLE_MODE,
                NEWER_MTIME + 50.0,
            )
            _create_file(
                profile_dir / "deps" / f"{TEST_TARGET_NAME}-nonexec",
                NON_EXECUTABLE_MODE,
                NEWER_MTIME + 60.0,
            )
            cargo_1100_old = _create_file(
                profile_dir
                / "build"
                / CRATE_DIR_NAME
                / CARGO_1100_HASH_OLD
                / "out"
                / f"{TEST_TARGET_NAME}-{CARGO_1100_HASH_OLD}",
                EXECUTABLE_MODE,
                OLDER_MTIME,
            )
            cargo_1100_new = _create_file(
                profile_dir
                / "build"
                / CRATE_DIR_NAME
                / CARGO_1100_HASH_NEW
                / "out"
                / f"{TEST_TARGET_NAME}-{CARGO_1100_HASH_NEW}",
                EXECUTABLE_MODE,
                NEWER_MTIME,
            )
            _create_file(
                profile_dir
                / "build"
                / CRATE_DIR_NAME
                / CARGO_1100_HASH_NEW
                / "out"
                / f"{TEST_TARGET_NAME}-{CARGO_1100_HASH_NEW}.d",
                EXECUTABLE_MODE,
                NEWER_MTIME + 70.0,
            )
            _create_file(
                profile_dir
                / "build"
                / CRATE_DIR_NAME
                / CARGO_1100_HASH_NEW
                / "out"
                / f"{TEST_TARGET_NAME}-nonexec",
                NON_EXECUTABLE_MODE,
                NEWER_MTIME + 80.0,
            )

            found = vah._find_runner_candidates(str(profile_dir), TEST_TARGET_NAME)
            self.assertEqual(
                found,
                [str(cargo_1100_new), str(legacy_bin), str(cargo_1100_old)],
            )

    def test_extract_cargo_test_executable_parses_matching_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_dir = Path(raw_tmp)
            exe_path = _create_file(
                tmp_dir
                / "target"
                / "debug"
                / "build"
                / CRATE_DIR_NAME
                / CARGO_1100_HASH_NEW
                / "out"
                / f"{TEST_TARGET_NAME}-{CARGO_1100_HASH_NEW}",
                EXECUTABLE_MODE,
                NEWER_MTIME,
            )
            other_exe = _create_file(
                tmp_dir / "other-bin",
                EXECUTABLE_MODE,
                NEWER_MTIME,
            )
            stdout_lines = [
                "not json at all",
                "{invalid-json",
                json.dumps({"reason": "build-finished", "success": True}),
                json.dumps(
                    {
                        "reason": "compiler-artifact",
                        "target": {"name": OTHER_TARGET_NAME},
                        "executable": str(other_exe),
                    }
                ),
                json.dumps(
                    {
                        "reason": "compiler-artifact",
                        "target": {"name": TEST_TARGET_NAME},
                        "executable": None,
                    }
                ),
                json.dumps(
                    {
                        "reason": "compiler-artifact",
                        "target": {"name": TEST_TARGET_NAME},
                        "executable": str(exe_path),
                    }
                ),
            ]
            extracted = vah._extract_cargo_test_executable(
                "\n".join(stdout_lines),
                TEST_TARGET_NAME,
            )
            self.assertEqual(extracted, str(exe_path))

    def test_extract_cargo_test_executable_rejects_invalid_and_non_executable(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_dir = Path(raw_tmp)
            non_exec = _create_file(
                tmp_dir / f"{TEST_TARGET_NAME}-{LEGACY_HASH}",
                NON_EXECUTABLE_MODE,
                NEWER_MTIME,
            )
            dep_file = _create_file(
                tmp_dir / f"{TEST_TARGET_NAME}-{LEGACY_HASH}.d",
                EXECUTABLE_MODE,
                NEWER_MTIME,
            )
            missing_path = tmp_dir / "does-not-exist"
            cases = [
                "",
                "plain stdout line\n{broken",
                json.dumps(
                    {
                        "reason": "compiler-message",
                        "target": {"name": TEST_TARGET_NAME},
                        "executable": str(non_exec),
                    }
                ),
                json.dumps(
                    {
                        "reason": "compiler-artifact",
                        "target": {"name": OTHER_TARGET_NAME},
                        "executable": str(non_exec),
                    }
                ),
                json.dumps(
                    {
                        "reason": "compiler-artifact",
                        "target": {"name": TEST_TARGET_NAME},
                        "executable": str(non_exec),
                    }
                ),
                json.dumps(
                    {
                        "reason": "compiler-artifact",
                        "target": {"name": TEST_TARGET_NAME},
                        "executable": str(dep_file),
                    }
                ),
                json.dumps(
                    {
                        "reason": "compiler-artifact",
                        "target": {"name": TEST_TARGET_NAME},
                        "executable": str(missing_path),
                    }
                ),
                json.dumps(
                    {
                        "reason": "compiler-artifact",
                        "target": {"name": TEST_TARGET_NAME},
                        "executable": "",
                    }
                ),
            ]
            for payload in cases:
                self.assertIsNone(
                    vah._extract_cargo_test_executable(payload, TEST_TARGET_NAME),
                    f"expected None for payload: {payload}",
                )

    def test_find_or_build_host_runner_hits_cargo_1100_cache_without_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            target_dir = Path(raw_tmp) / "target"
            future_mtime = os.path.getmtime(SCRIPTS_DIR.parent / "tests" / f"{TEST_TARGET_NAME}.rs") + 60.0
            cached_bin = _create_file(
                target_dir
                / "debug"
                / "build"
                / CRATE_DIR_NAME
                / CARGO_1100_HASH_NEW
                / "out"
                / f"{TEST_TARGET_NAME}-{CARGO_1100_HASH_NEW}",
                EXECUTABLE_MODE,
                future_mtime,
            )
            with mock.patch.dict(os.environ, {"CARGO_TARGET_DIR": str(target_dir)}, clear=False):
                with mock.patch("validate_android_harness.subprocess.run") as run_mock:
                    resolved = vah.find_or_build_host_runner(None, quiet=True)
                    self.assertEqual(resolved, str(cached_bin))
                    run_mock.assert_not_called()

    def test_find_or_build_host_runner_uses_json_output_when_rebuilding(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            target_dir = Path(raw_tmp) / "target"
            built_bin = _create_file(
                target_dir
                / "debug"
                / "build"
                / CRATE_DIR_NAME
                / CARGO_1100_HASH_NEW
                / "out"
                / f"{TEST_TARGET_NAME}-{CARGO_1100_HASH_NEW}",
                EXECUTABLE_MODE,
                NEWER_MTIME,
            )
            json_line = json.dumps(
                {
                    "reason": "compiler-artifact",
                    "target": {"name": TEST_TARGET_NAME},
                    "executable": str(built_bin),
                }
            )
            fake_proc = mock.Mock(returncode=0, stdout=json_line + "\n", stderr="")
            empty_target_dir = Path(raw_tmp) / "empty_target"
            with mock.patch.dict(os.environ, {"CARGO_TARGET_DIR": str(empty_target_dir)}, clear=False):
                with mock.patch("validate_android_harness.subprocess.run", return_value=fake_proc) as run_mock:
                    resolved = vah.find_or_build_host_runner(None, quiet=True)
                    self.assertEqual(resolved, str(built_bin))
                    run_mock.assert_called_once()
                    cmd = run_mock.call_args.args[0]
                    self.assertIn("--message-format=json", cmd)


if __name__ == "__main__":
    unittest.main()
