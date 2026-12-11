#!/usr/bin/env python3
"""Unit tests for `scripts/dev_tasks.py`, `scripts/check_shell_and_ts_sync.py`, and `L182.B` `lint_hygiene` checks."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_shell_and_ts_sync  # noqa: E402
import dev_tasks  # noqa: E402
import lint_hygiene  # noqa: E402


def _make_clean_synthetic_repo(root: Path) -> None:
    (root / ".githooks").mkdir(parents=True)
    hook = root / ".githooks" / "pre-commit"
    hook.write_text(
        '#!/usr/bin/env bash\n# 0-complexity trampoline\nset -euo pipefail\nexec python3 "$@"\n',
        encoding="utf-8",
    )
    (root / "justfile").write_text(
        'python := "python3"\n\nlint:\n    {{ python }} scripts/check_shell_and_ts_sync.py\n',
        encoding="utf-8",
    )
    (root / "landing").mkdir(parents=True)
    (root / "app" / "web" / "landing").mkdir(parents=True)
    (root / "app" / "lib" / "services").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "landing" / "app.ts", root / "landing" / "app.ts")
    shutil.copy2(REPO_ROOT / "landing" / "app.js", root / "landing" / "app.js")
    shutil.copy2(REPO_ROOT / "app" / "web" / "landing" / "app.js", root / "app" / "web" / "landing" / "app.js")
    shutil.copy2(REPO_ROOT / ".prettierrc.json", root / ".prettierrc.json")
    (root / "app" / "lib" / "services" / "clean_web.dart").write_text(
        "import 'dart:js_interop';\nimport 'package:web/web.dart' as web;\n",
        encoding="utf-8",
    )


class TestCheckShellAndTsSync(unittest.TestCase):
    def test_live_repository_passes_all_checks(self) -> None:
        errors = check_shell_and_ts_sync.run_all_checks(REPO_ROOT)
        self.assertEqual(errors, [], f"Live repository failed check_shell_and_ts_sync: {errors}")

    def test_synthetic_clean_repo_passes_all_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_synthetic_repo(root)
            errors = check_shell_and_ts_sync.run_all_checks(root)
            self.assertEqual(errors, [])

    def test_rejects_shell_if_for_and_function_complexity(self) -> None:
        for snippet, expected_marker in (
            ("#!/usr/bin/env bash\nif [ -f foo ]; then\n  echo hi\nfi\n", "if"),
            ("#!/usr/bin/env bash\nfor x in a b; do echo \"$x\"; done\n", "for"),
            ("#!/usr/bin/env bash\nhelper_fn() {\n  echo hi\n}\n", "function"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _make_clean_synthetic_repo(root)
                bad_sh = root / "scripts_bad.sh"
                bad_sh.write_text(snippet, encoding="utf-8")
                errs = check_shell_and_ts_sync.check_zero_complexity_shell_scripts(root)
                self.assertTrue(
                    any(expected_marker in e for e in errs),
                    f"Expected '{expected_marker}' rejection for snippet {snippet!r}, got {errs}",
                )

    def test_shell_comments_and_quoted_strings_do_not_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_synthetic_repo(root)
            trampoline = root / "trampoline.sh"
            trampoline.write_text(
                '#!/usr/bin/env bash\n'
                '# Comment mentioning if then else for while case\n'
                'exec python3 -c "print(\'if for while case\')" "$@"\n',
                encoding="utf-8",
            )
            self.assertEqual(check_shell_and_ts_sync.check_zero_complexity_shell_scripts(root), [])
            self.assertEqual(check_shell_and_ts_sync.check_shellcheck(root), [])

    def test_shellcheck_missing_or_violation_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_synthetic_repo(root)
            missing_errs = check_shell_and_ts_sync.check_shellcheck(root, shellcheck_bin="")
            self.assertEqual(len(missing_errs), 1)
            self.assertIn("shellcheck binary not found", missing_errs[0])

            # Unquoted $UNQUOTED_VAR triggers SC2086 in shellcheck.
            (root / ".githooks" / "pre-commit").write_text(
                "#!/usr/bin/env bash\necho $UNQUOTED_VAR\n",
                encoding="utf-8",
            )
            sc_errs = check_shell_and_ts_sync.check_shellcheck(root)
            self.assertEqual(len(sc_errs), 1)
            self.assertIn("SC2086", sc_errs[0])

    def test_justfile_rejects_bash_shebang_and_inline_if(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_synthetic_repo(root)
            (root / "justfile").write_text(
                "bad-recipe:\n    #!/usr/bin/env bash\n    echo hi\n\n"
                "bad-cond:\n    @if [ -f foo ]; then echo hi; fi\n",
                encoding="utf-8",
            )
            errs = check_shell_and_ts_sync.check_justfile_hygiene(root)
            self.assertEqual(len(errs), 2, errs)

    def test_landing_ts_sync_detects_primary_and_mirror_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_clean_synthetic_repo(root)
            (root / "landing" / "app.js").write_text("// drifted\n", encoding="utf-8")
            errs_primary = check_shell_and_ts_sync.check_landing_ts_sync(root)
            self.assertTrue(any("landing/app.js is out of sync" in e for e in errs_primary))

            shutil.copy2(REPO_ROOT / "landing" / "app.js", root / "landing" / "app.js")
            (root / "app" / "web" / "landing" / "app.js").write_text("// mirror drifted\n", encoding="utf-8")
            errs_mirror = check_shell_and_ts_sync.check_landing_ts_sync(root)
            self.assertTrue(any("app/web/landing/app.js is out of sync" in e for e in errs_mirror))

    def test_resolve_prettier_cmd_falls_back_to_npx_no_install(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ok_probe = subprocess.CompletedProcess(
                ["/usr/bin/npx", "--no-install", "prettier", "--version"],
                0,
                "3.6.2\n",
                "",
            )
            with (
                mock.patch.object(check_shell_and_ts_sync, "_resolve_node_tool", return_value=None),
                mock.patch.object(
                    check_shell_and_ts_sync.shutil, "which", return_value="/usr/bin/npx"
                ),
                mock.patch.object(
                    check_shell_and_ts_sync.subprocess, "run", return_value=ok_probe
                ) as run_mock,
            ):
                cmd = check_shell_and_ts_sync._resolve_prettier_cmd(root, fallback_root=root)
            self.assertEqual(cmd, ["/usr/bin/npx", "--no-install", "prettier"])
            self.assertEqual(
                run_mock.call_args.args[0],
                ["/usr/bin/npx", "--no-install", "prettier", "--version"],
            )

    def test_rejects_legacy_dart_html_js_and_js_util_imports(self) -> None:
        for bad_import in (
            "import 'dart:html' as html;\n",
            'import "dart:js";\n',
            "export 'dart:js_util';\n",
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _make_clean_synthetic_repo(root)
                (root / "app" / "lib" / "services" / "legacy.dart").write_text(
                    bad_import,
                    encoding="utf-8",
                )
                errs = check_shell_and_ts_sync.check_no_legacy_dart_web_imports(root)
                self.assertEqual(len(errs), 1, errs)
                self.assertIn("legacy.dart:1", errs[0])


class TestLintHygieneL182BExtensions(unittest.TestCase):
    def test_app_web_ts_scanned_and_pkg_generated_skipped_and_dart_html_flagged(self) -> None:
        self.assertIn("app/web/", lint_hygiene.TS_DIRS)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app" / "web" / "pkg").mkdir(parents=True)
            (root / "app" / "lib").mkdir(parents=True)
            # Generated wasm-bindgen file inside app/web/pkg must be ignored.
            (root / "app" / "web" / "pkg" / "flm_web.d.ts").write_text(
                "/* eslint-disable */\nexport const x: any = 1 as any;\n",
                encoding="utf-8",
            )
            # Hand-authored TS under app/web/ with `as any` MUST be caught!
            (root / "app" / "web" / "worker_bad.ts").write_text(
                "export const bad = ({} as any);\n",
                encoding="utf-8",
            )
            # Legacy dart:html under app/lib/ MUST be caught even with NOLINT!
            (root / "app" / "lib" / "legacy_web.dart").write_text(
                "// NOLINT: cannot suppress legacy dart:html\nimport 'dart:html' as html;\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["FLM_WORKSPACE_ROOT"] = str(root)
            proc = subprocess.run(
                [sys.executable, "-B", str(SCRIPTS_DIR / "lint_hygiene.py")],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("worker_bad.ts", proc.stdout)
            self.assertIn("legacy_web.dart", proc.stdout)
            self.assertNotIn("flm_web.d.ts", proc.stdout)


class TestDevTasksCli(unittest.TestCase):
    def test_ios_e2e_prefix_and_results_log_verdict(self) -> None:
        self.assertEqual(
            dev_tasks.ios_e2e_prefix("integration_test/l173_agentic_workstreams_e2e_test.dart"), "l173"
        )
        self.assertIsNone(dev_tasks.ios_e2e_prefix("integration_test/desktop_e2e_test.dart"))
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "l173_results.log"
            self.assertEqual(dev_tasks.summarize_ios_e2e_log(log, "l173"), 1)
            log.write_text(">>> [L173] browse[m] elapsed=1ms\n>>> [L173] L173_SUITE_COMPLETE\n", encoding="utf-8")
            self.assertEqual(dev_tasks.summarize_ios_e2e_log(log, "l173"), 0)
            log.write_text(">>> [L173] browse[m] elapsed=1ms\n", encoding="utf-8")
            self.assertEqual(dev_tasks.summarize_ios_e2e_log(log, "l173"), 1)
            log.write_text(
                ">>> [L173] PROBLEM browse: no click\n>>> [L173] L173_SUITE_COMPLETE\n", encoding="utf-8"
            )
            self.assertEqual(dev_tasks.summarize_ios_e2e_log(log, "l173"), 1)

    def test_host_desktop_target_detection_across_oses(self) -> None:
        self.assertEqual(dev_tasks._detect_host_desktop_target("linux"), "linux")
        self.assertEqual(dev_tasks._detect_host_desktop_target("darwin"), "macos")
        self.assertEqual(dev_tasks._detect_host_desktop_target("win32"), "windows")
        self.assertEqual(dev_tasks._detect_host_desktop_target("msys"), "windows")

    def test_sync_landing_rewrites_relative_index_href_and_skips_ts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "landing" / "assets").mkdir(parents=True)
            (root / "landing" / "app.ts").write_text("const x: number = 1;\n", encoding="utf-8")
            (root / "landing" / "app.js").write_text("const x = 1;\n", encoding="utf-8")
            (root / "landing" / "styles.css").write_text("body {}\n", encoding="utf-8")
            (root / "landing" / "assets" / "logo.svg").write_text("<svg/>\n", encoding="utf-8")
            (root / "landing" / "index.html").write_text(
                '<a href="../app/web/index.html">Launch</a>\n',
                encoding="utf-8",
            )
            rc = dev_tasks.main(["--root", str(root), "sync-landing"])
            self.assertEqual(rc, 0)
            self.assertFalse((root / "app" / "web" / "landing" / "app.ts").exists())
            self.assertTrue((root / "app" / "web" / "landing" / "app.js").is_file())
            self.assertEqual(
                (root / "app" / "web" / "landing" / "index.html").read_text(encoding="utf-8"),
                '<a href="../index.html">Launch</a>\n',
            )

    def test_app_run_and_build_desktop_command_resolution(self) -> None:
        recorded: list[tuple[list[str], dict[str, str] | None]] = []

        def fake_run(
            cmd: list[str],
            *,
            cwd: Path | None = None,
            env: dict[str, str] | None = None,
            check: bool = True,
        ) -> subprocess.CompletedProcess[str]:
            _ = (cwd, check)
            recorded.append((cmd, env))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(dev_tasks, "resolve_flutter_binary", return_value="/opt/flutter/bin/flutter"),
            mock.patch.object(dev_tasks, "_detect_host_desktop_target", return_value="macos"),
            mock.patch.object(dev_tasks, "_run", side_effect=fake_run),
        ):
            root = Path(tmp)
            (root / "app").mkdir()
            self.assertEqual(dev_tasks.main(["--root", str(root), "app-run", "--", "--profile"]), 0)
            self.assertEqual(
                recorded[-1][0],
                ["/opt/flutter/bin/flutter", "run", "-d", "macos", "--profile"],
            )
            assert recorded[-1][1] is not None
            self.assertEqual(recorded[-1][1].get("FLM_SKIP_XCODE_RUST_BUILD"), "1")

            # Explicit -d flag must not duplicate device argument.
            self.assertEqual(
                dev_tasks.main(["--root", str(root), "app-run", "--", "-d", "linux"]),
                0,
            )
            self.assertEqual(recorded[-1][0], ["/opt/flutter/bin/flutter", "run", "-d", "linux"])

            self.assertEqual(dev_tasks.main(["--root", str(root), "build-desktop"]), 0)
            self.assertEqual(
                recorded[-1][0],
                ["/opt/flutter/bin/flutter", "build", "macos", "--release"],
            )

    def test_android_and_ios_device_dispatch_commands(self) -> None:
        recorded: list[list[str]] = []

        def fake_run(
            cmd: list[str],
            *,
            cwd: Path | None = None,
            env: dict[str, str] | None = None,
            check: bool = True,
        ) -> subprocess.CompletedProcess[str]:
            _ = (cwd, env, check)
            recorded.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        def fake_capture(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
            _ = cwd
            if cmd[:2] == ["/sdk/adb", "devices"]:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    "List of devices attached\nTEST_ANDROID_01\tdevice\n",
                    "",
                )
            if cmd[:3] == ["xcrun", "devicectl", "list"]:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if cmd[:3] == ["xcrun", "simctl", "list"]:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    "    iPhone 16 Pro (12345678-1234-1234-1234-123456789ABC) (Booted)\n",
                    "",
                )
            return subprocess.CompletedProcess(cmd, 0, "/opt/jdk-21", "")

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(dev_tasks, "resolve_adb_binary", return_value="/sdk/adb"),
            mock.patch.object(dev_tasks, "resolve_flutter_binary", return_value="/opt/flutter/bin/flutter"),
            mock.patch.object(dev_tasks.shutil, "which", return_value="/usr/bin/xcrun"),
            mock.patch.object(dev_tasks, "_run", side_effect=fake_run),
            mock.patch.object(dev_tasks, "_capture", side_effect=fake_capture),
        ):
            root = Path(tmp)
            (root / "app" / "lib").mkdir(parents=True)
            self.assertEqual(
                dev_tasks.main(["--root", str(root), "android-build-pkg", "aab-release"]),
                0,
            )
            self.assertIn("appbundle", recorded[-1])

            self.assertEqual(dev_tasks.main(["--root", str(root), "android-launch"]), 0)
            self.assertEqual(
                recorded[-1],
                [
                    "/sdk/adb",
                    "-s",
                    "TEST_ANDROID_01",
                    "shell",
                    "am",
                    "start",
                    "-n",
                    "com.ferrislm.app/.MainActivity",
                ],
            )

            self.assertEqual(
                dev_tasks.main(["--root", str(root), "ios-screenshot", "sim_shot.png"]),
                0,
            )
            self.assertEqual(
                recorded[-1],
                [
                    "xcrun",
                    "simctl",
                    "io",
                    "12345678-1234-1234-1234-123456789ABC",
                    "screenshot",
                    "sim_shot.png",
                ],
            )


class TestCheckWorkgroupSize(unittest.TestCase):
    def test_ignores_negative_conformance_fixtures_and_rejects_oversized_shaders(self) -> None:
        import importlib

        check_workgroup_size = importlib.import_module("check_workgroup_size")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            neg_dir = root / "crates" / "gpu-compute" / "tests" / "conformance_fixtures"
            neg_dir.mkdir(parents=True)
            (neg_dir / "bad_workgroup_size.wgsl").write_text(
                "@compute @workgroup_size(512)\nfn main() {}\n",
                encoding="utf-8",
            )
            prod_dir = root / "crates" / "flm-ops" / "shaders"
            prod_dir.mkdir(parents=True)
            (prod_dir / "good.wgsl").write_text(
                "@compute @workgroup_size(64, 4, 1)\nfn main() {}\n",
                encoding="utf-8",
            )
            self.assertEqual(check_workgroup_size.check_workgroup_size(root), 0)

            (prod_dir / "oversized.wgsl").write_text(
                "@compute @workgroup_size(512)\nfn main() {}\n",
                encoding="utf-8",
            )
            self.assertEqual(check_workgroup_size.check_workgroup_size(root), 1)


if __name__ == "__main__":
    unittest.main()
