#!/usr/bin/env python3
"""Automated Gate-R multi-tab Dedicated Web Worker test suite (`app/web/flm_worker.ts`)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent.parent
HARNESS_TS = TESTS_DIR / "flm_web_worker_multitab.test.ts"
WORKER_TS = REPO_ROOT / "app" / "web" / "flm_worker.ts"
WORKER_JS = REPO_ROOT / "app" / "web" / "flm_worker.js"
PRETTIER_CFG = REPO_ROOT / ".prettierrc.json"
TEMP_DIR_PREFIX = "flm-worker-ts-"
GITIGNORE_MATCHING_TEMP_PREFIX = "tmp_"
WEB_E2E_NODE_BIN = REPO_ROOT / "tests" / "web_e2e" / "node_modules" / ".bin"
NODE_TYPES_CANDIDATES: tuple[Path, ...] = (
    REPO_ROOT / "tests" / "web_e2e" / "node_modules" / "@types",
    REPO_ROOT / "node_modules" / "@types",
    Path("/") / "usr" / "share" / "nodejs" / "@types",
    Path("/") / "usr" / "lib" / "node_modules" / "@types",
)


def _resolve_node_types_root() -> Path | None:
    for candidate in NODE_TYPES_CANDIDATES:
        if (candidate / "node").is_dir():
            return candidate
    return None


def _resolve_tsc_bin() -> str | None:
    local_tsc = WEB_E2E_NODE_BIN / "tsc"
    if local_tsc.is_file() and os.access(local_tsc, os.X_OK):
        return str(local_tsc)
    return shutil.which("tsc")


def _resolve_prettier_cmd() -> list[str] | None:
    local_prettier = WEB_E2E_NODE_BIN / "prettier"
    if local_prettier.is_file() and os.access(local_prettier, os.X_OK):
        return [str(local_prettier)]
    which_prettier = shutil.which("prettier")
    if which_prettier is not None:
        return [which_prettier]
    npx_bin = shutil.which("npx")
    if npx_bin is not None:
        return [npx_bin, "--no-install", "prettier"]
    return None


def _format_emitted_js_with_prettier(
    prettier_cmd: list[str],
    emitted_files: list[Path],
    work_dir: Path,
) -> subprocess.CompletedProcess[str]:
    """Run Prettier on temp-dir JS files without inheriting repo `.gitignore` (`tmp_*`)."""
    return subprocess.run(
        [
            *prettier_cmd,
            "--write",
            "--config",
            str(PRETTIER_CFG),
            "--ignore-path",
            os.devnull,
            *(str(emitted) for emitted in emitted_files),
        ],
        cwd=work_dir,
        capture_output=True,
        text=True,
        check=False,
    )


class TestFlmWebWorkerMultitab(unittest.TestCase):
    def test_worker_ts_strict_typecheck_and_js_sync(self) -> None:
        tsc_bin = _resolve_tsc_bin()
        prettier_cmd = _resolve_prettier_cmd()
        self.assertIsNotNone(tsc_bin, "tsc compiler is required in tests/web_e2e/node_modules/.bin or PATH")
        self.assertIsNotNone(
            prettier_cmd,
            "prettier is required in tests/web_e2e/node_modules/.bin, PATH, or npx",
        )
        assert tsc_bin is not None
        assert prettier_cmd is not None
        self.assertTrue(WORKER_JS.is_file(), "Compiled app/web/flm_worker.js must exist")

        with tempfile.TemporaryDirectory(prefix=TEMP_DIR_PREFIX) as raw_tmp:
            tmp_dir = Path(raw_tmp)
            res = subprocess.run(
                [
                    tsc_bin,
                    "--strict",
                    "--target",
                    "ES2022",
                    "--module",
                    "ES2022",
                    "--moduleResolution",
                    "bundler",
                    "--lib",
                    "ESNext,WebWorker",
                    "--outDir",
                    str(tmp_dir),
                    str(WORKER_TS),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"tsc --strict failed on flm_worker.ts:\n{res.stdout}\n{res.stderr}",
            )
            app_web_dir = REPO_ROOT / "app" / "web"
            worker_ts_files = sorted(app_web_dir.glob("flm_worker*.ts"))
            self.assertGreaterEqual(
                len(worker_ts_files),
                2,
                "Expected modular flm_worker*.ts TypeScript sources in app/web/",
            )
            emitted_files = [tmp_dir / f"{ts_file.stem}.js" for ts_file in worker_ts_files]
            for emitted in emitted_files:
                self.assertTrue(emitted.is_file(), f"Missing emitted JS module: {emitted.name}")
            fmt_res = _format_emitted_js_with_prettier(prettier_cmd, emitted_files, tmp_dir)
            self.assertEqual(
                fmt_res.returncode,
                0,
                f"prettier failed formatting emitted flm_worker*.js:\n{fmt_res.stdout}\n{fmt_res.stderr}",
            )
            for emitted in emitted_files:
                self.assertIn(
                    emitted.name,
                    fmt_res.stdout,
                    f"prettier skipped formatting {emitted} (stdout={fmt_res.stdout!r})",
                )
            for ts_file, emitted in zip(worker_ts_files, emitted_files, strict=True):
                checked_in_js = app_web_dir / emitted.name
                self.assertTrue(
                    checked_in_js.is_file(),
                    f"Compiled app/web/{emitted.name} must exist for {ts_file.name}",
                )
                self.assertEqual(
                    emitted.read_text(encoding="utf-8"),
                    checked_in_js.read_text(encoding="utf-8"),
                    f"app/web/{emitted.name} is out of sync with app/web/{ts_file.name}",
                )

    def test_prettier_formats_tmp_underscore_dir_despite_gitignore(self) -> None:
        prettier_cmd = _resolve_prettier_cmd()
        self.assertIsNotNone(prettier_cmd, "prettier is required")
        assert prettier_cmd is not None
        unformatted = (
            "import init, { BrowserWorkerRuntime, flm_chat_store_dispatch_json, "
            "flm_worker_control_dispatch_json, extra_long_identifier_for_wrapping } "
            "from './pkg/flm_web.js';\n"
        )
        with tempfile.TemporaryDirectory(prefix=GITIGNORE_MATCHING_TEMP_PREFIX) as raw_tmp:
            tmp_dir = Path(raw_tmp)
            target = tmp_dir / "flm_worker.js"
            target.write_text(unformatted, encoding="utf-8")
            # Run from REPO_ROOT so REPO_ROOT/.gitignore (`tmp_*`) is in scope and would
            # silently skip `target` unless `--ignore-path os.devnull` is passed.
            fmt_res = _format_emitted_js_with_prettier(prettier_cmd, [target], REPO_ROOT)
            self.assertEqual(fmt_res.returncode, 0, fmt_res.stderr)
            self.assertIn(target.name, fmt_res.stdout)
            formatted = target.read_text(encoding="utf-8")
            self.assertNotEqual(formatted, unformatted)
            self.assertIn('from "./pkg/flm_web.js";', formatted)

    def test_multitab_leader_election_failover_and_request_isolation(self) -> None:
        tsc_bin = _resolve_tsc_bin()
        node_bin = shutil.which("node")
        self.assertIsNotNone(tsc_bin, "tsc compiler is required in tests/web_e2e/node_modules/.bin or PATH")
        self.assertIsNotNone(node_bin, "node runtime is required in PATH")
        assert tsc_bin is not None
        assert node_bin is not None

        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_dir = Path(raw_tmp)
            tsc_cmd = [
                tsc_bin,
                "--strict",
                "--target",
                "ES2022",
                "--module",
                "CommonJS",
                "--moduleResolution",
                "bundler",
                "--esModuleInterop",
                "--skipLibCheck",
                "--lib",
                "ESNext,WebWorker",
                "--outDir",
                str(tmp_dir),
            ]
            node_types_root = _resolve_node_types_root()
            if node_types_root is not None:
                tsc_cmd.extend(["--typeRoots", str(node_types_root), "--types", "node"])
            tsc_cmd.append(str(HARNESS_TS))

            compile_res = subprocess.run(
                tsc_cmd,
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"tsc --strict failed compiling harness:\n{compile_res.stdout}\n{compile_res.stderr}",
            )

            compiled_js = tmp_dir / "flm_web_worker_multitab.test.js"
            env = dict(os.environ)
            env["FLM_REPO_ROOT"] = str(REPO_ROOT)
            env["FLM_TSC_BIN"] = tsc_bin
            res = subprocess.run(
                [node_bin, str(compiled_js)],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"Multi-tab worker harness failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
            self.assertIn("PASS: Blocker 2:", res.stdout)
            self.assertIn("PASS: Blocker 3:", res.stdout)
            self.assertIn("PASS: Blocker 4a:", res.stdout)
            self.assertIn("PASS: Blocker 4b:", res.stdout)
            self.assertIn("PASS: Blocker 3+4c:", res.stdout)
            self.assertIn("PASS: Fix 2:", res.stdout)
            self.assertIn("PASS: Fix 3:", res.stdout)
            self.assertIn("PASS: Fix 4:", res.stdout)


if __name__ == "__main__":
    unittest.main()
