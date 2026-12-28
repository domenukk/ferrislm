#!/usr/bin/env python3
"""Unit tests for `scripts/build_web_worker.py` release wasm-opt and `--dev` handling."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent

SAMPLE_WASM_BYTES = b"\x00asm\x01\x00\x00\x00\x01\x04\x01\x60\x00\x00"
OPTIMIZED_WASM_BYTES = b"\x00asm\x01\x00\x00\x00"


def _load_build_web_worker() -> ModuleType:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import build_web_worker

    return build_web_worker


bww = _load_build_web_worker()


class TestBuildWebWorkerOptimization(unittest.TestCase):
    def test_parse_args_defaults_to_release_optimized(self) -> None:
        default_args = bww.parse_args([])
        self.assertFalse(default_args.dev)
        self.assertFalse(default_args.no_opt)

        dev_args = bww.parse_args(["--dev"])
        self.assertTrue(dev_args.dev)

    def test_release_build_runs_wasm_opt_with_all_features(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            repo_root = Path(raw_tmp) / "repo"
            pkg_dir = repo_root / "app" / "web" / "pkg"
            pkg_dir.mkdir(parents=True)
            fake_script = repo_root / "scripts" / "build_web_worker.py"
            fake_script.parent.mkdir(parents=True)
            fake_wasm_opt = Path(raw_tmp) / "wasm-opt"
            fake_wasm_opt.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_wasm_opt.chmod(0o755)

            recorded_cmds: list[list[str]] = []
            recorded_envs: list[dict[str, str]] = []

            def fake_run(
                cmd: list[str], **kwargs: object
            ) -> subprocess.CompletedProcess[bytes]:
                recorded_cmds.append(list(cmd))
                raw_env = kwargs.get("env")
                if isinstance(raw_env, dict):
                    recorded_envs.append({str(k): str(v) for k, v in raw_env.items()})
                if cmd[0] == "wasm-pack":
                    (pkg_dir / "flm_web_bg.wasm").write_bytes(SAMPLE_WASM_BYTES)
                    (pkg_dir / "flm_web.js").write_text("export default init;\n", encoding="utf-8")
                elif Path(cmd[0]) == fake_wasm_opt:
                    out_idx = cmd.index("-o") + 1
                    Path(cmd[out_idx]).write_bytes(OPTIMIZED_WASM_BYTES)
                return subprocess.CompletedProcess(cmd, 0)

            with (
                mock.patch.object(bww, "__file__", str(fake_script)),
                mock.patch("build_web_worker.shutil.which", side_effect=lambda name: "/usr/bin/wasm-pack" if name == "wasm-pack" else None),
                mock.patch("build_web_worker.resolve_wasm_opt_binary", return_value=fake_wasm_opt),
                mock.patch("build_web_worker.subprocess.run", side_effect=fake_run),
                redirect_stdout(io.StringIO()),
            ):
                rc = bww.main([])

            self.assertEqual(rc, 0)
            self.assertEqual(len(recorded_cmds), 2)
            self.assertIn("--release", recorded_cmds[0])
            self.assertEqual(Path(recorded_cmds[1][0]), fake_wasm_opt)
            self.assertIn("--all-features", recorded_cmds[1])
            self.assertEqual((pkg_dir / "flm_web_bg.wasm").read_bytes(), OPTIMIZED_WASM_BYTES)
            self.assertEqual(recorded_envs[0].get("CARGO_PROFILE_RELEASE_OPT_LEVEL"), "s")
            self.assertEqual(recorded_envs[0].get("CARGO_PROFILE_RELEASE_PANIC"), "abort")
            self.assertEqual(recorded_envs[0].get("CARGO_PROFILE_RELEASE_CODEGEN_UNITS"), "4")
            import hashlib
            import json
            meta = json.loads((pkg_dir / "flm_web_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["wasm_sha256"], hashlib.sha256(OPTIMIZED_WASM_BYTES).hexdigest())
            self.assertEqual(meta["wasm_bytes"], len(OPTIMIZED_WASM_BYTES))

    def test_dev_flag_skips_wasm_opt_and_passes_dev_to_wasm_pack(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            repo_root = Path(raw_tmp) / "repo"
            pkg_dir = repo_root / "app" / "web" / "pkg"
            pkg_dir.mkdir(parents=True)
            fake_script = repo_root / "scripts" / "build_web_worker.py"
            fake_script.parent.mkdir(parents=True)

            recorded_cmds: list[list[str]] = []

            def fake_run(
                cmd: list[str], **_kwargs: object
            ) -> subprocess.CompletedProcess[bytes]:
                recorded_cmds.append(list(cmd))
                (pkg_dir / "flm_web_bg.wasm").write_bytes(SAMPLE_WASM_BYTES)
                (pkg_dir / "flm_web.js").write_text("export default init;\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0)

            with (
                mock.patch.object(bww, "__file__", str(fake_script)),
                mock.patch("build_web_worker.shutil.which", side_effect=lambda name: "/usr/bin/wasm-pack" if name == "wasm-pack" else None),
                mock.patch("build_web_worker.subprocess.run", side_effect=fake_run),
                redirect_stdout(io.StringIO()),
            ):
                rc = bww.main(["--dev"])

            self.assertEqual(rc, 0)
            self.assertEqual(len(recorded_cmds), 1)
            self.assertIn("--dev", recorded_cmds[0])

    def test_wasm_opt_failure_propagates_non_zero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            repo_root = Path(raw_tmp) / "repo"
            pkg_dir = repo_root / "app" / "web" / "pkg"
            pkg_dir.mkdir(parents=True)
            fake_script = repo_root / "scripts" / "build_web_worker.py"
            fake_script.parent.mkdir(parents=True)
            fake_wasm_opt = Path(raw_tmp) / "wasm-opt"
            fake_wasm_opt.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            fake_wasm_opt.chmod(0o755)

            def fake_run(
                cmd: list[str], **_kwargs: object
            ) -> subprocess.CompletedProcess[bytes]:
                if cmd[0] == "wasm-pack":
                    (pkg_dir / "flm_web_bg.wasm").write_bytes(SAMPLE_WASM_BYTES)
                    (pkg_dir / "flm_web.js").write_text("export default init;\n", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0)
                return subprocess.CompletedProcess(cmd, 2)

            with (
                mock.patch.object(bww, "__file__", str(fake_script)),
                mock.patch("build_web_worker.shutil.which", side_effect=lambda name: "/usr/bin/wasm-pack" if name == "wasm-pack" else None),
                mock.patch("build_web_worker.resolve_wasm_opt_binary", return_value=fake_wasm_opt),
                mock.patch("build_web_worker.subprocess.run", side_effect=fake_run),
                mock.patch.dict(os.environ, {}, clear=False),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = bww.main([])

            self.assertEqual(rc, 2)

    def test_missing_wasm_opt_fails_loudly_in_release_mode(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            repo_root = Path(raw_tmp) / "repo"
            pkg_dir = repo_root / "app" / "web" / "pkg"
            pkg_dir.mkdir(parents=True)
            fake_script = repo_root / "scripts" / "build_web_worker.py"
            fake_script.parent.mkdir(parents=True)

            def fake_run(
                cmd: list[str], **_kwargs: object
            ) -> subprocess.CompletedProcess[bytes]:
                (pkg_dir / "flm_web_bg.wasm").write_bytes(SAMPLE_WASM_BYTES)
                (pkg_dir / "flm_web.js").write_text("export default init;\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0)

            stderr_buf = io.StringIO()
            with (
                mock.patch.object(bww, "__file__", str(fake_script)),
                mock.patch(
                    "build_web_worker.shutil.which",
                    side_effect=lambda name: "/usr/bin/wasm-pack" if name == "wasm-pack" else None,
                ),
                mock.patch("build_web_worker.resolve_wasm_opt_binary", return_value=None),
                mock.patch("build_web_worker.subprocess.run", side_effect=fake_run),
                redirect_stdout(io.StringIO()),
                redirect_stderr(stderr_buf),
            ):
                rc = bww.main([])

            self.assertEqual(rc, 1)
            self.assertIn("ERROR:", stderr_buf.getvalue())

    def test_missing_wasm_opt_succeeds_only_with_no_opt_or_dev(self) -> None:
        for explicit_flag in ("--no-opt", "--dev"):
            with self.subTest(flag=explicit_flag), tempfile.TemporaryDirectory() as raw_tmp:
                repo_root = Path(raw_tmp) / "repo"
                pkg_dir = repo_root / "app" / "web" / "pkg"
                pkg_dir.mkdir(parents=True)
                fake_script = repo_root / "scripts" / "build_web_worker.py"
                fake_script.parent.mkdir(parents=True)

                def fake_run(
                    cmd: list[str], _pkg_dir: Path = pkg_dir, **_kwargs: object
                ) -> subprocess.CompletedProcess[bytes]:
                    (_pkg_dir / "flm_web_bg.wasm").write_bytes(SAMPLE_WASM_BYTES)
                    (_pkg_dir / "flm_web.js").write_text(
                        "export default init;\n", encoding="utf-8"
                    )
                    return subprocess.CompletedProcess(cmd, 0)

                with (
                    mock.patch.object(bww, "__file__", str(fake_script)),
                    mock.patch(
                        "build_web_worker.shutil.which",
                        side_effect=lambda name: (
                            "/usr/bin/wasm-pack" if name == "wasm-pack" else None
                        ),
                    ),
                    mock.patch("build_web_worker.resolve_wasm_opt_binary", return_value=None),
                    mock.patch("build_web_worker.subprocess.run", side_effect=fake_run),
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(io.StringIO()),
                ):
                    rc = bww.main([explicit_flag])

                self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
