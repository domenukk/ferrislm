#!/usr/bin/env python3
"""Unit tests (Gate R: Red-Before-Green) for scripts/lint_hygiene.py."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
LINT_HYGIENE_SCRIPT = SCRIPTS_DIR / "lint_hygiene.py"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import lint_hygiene  # noqa: E402


def _run_lint_hygiene(workspace_root: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["FLM_WORKSPACE_ROOT"] = str(workspace_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-B", str(LINT_HYGIENE_SCRIPT)],
        cwd=str(workspace_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestLintHygieneGateR(unittest.TestCase):
    """Adversarial Gate R tests on synthetic FLM_WORKSPACE_ROOT workspaces."""

    def test_green_clean_workspace_and_1199_line_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "crates" / "demo" / "src"
            tests_dir = root / "tests"
            src_dir.mkdir(parents=True)
            tests_dir.mkdir(parents=True)

            # Exactly 1199 lines (< 1200) must pass.
            lines = ["pub fn answer() -> u32 { 42 }"] + ["// padding"] * 1198
            (src_dir / "lib.rs").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (tests_dir / "smoke.rs").write_text(
                "#[test]\nfn ok() { assert_eq!(2 + 2, 4); }\n",
                encoding="utf-8",
            )

            proc = _run_lint_hygiene(root)
            self.assertEqual(
                proc.returncode,
                0,
                f"Expected clean workspace to pass, got rc={proc.returncode}:\n{proc.stdout}\n{proc.stderr}",
            )

    def test_red_path_module_override_rejected_and_unsuppressible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "crates" / "demo" / "src"
            src_dir.mkdir(parents=True)
            (src_dir / "foo.rs").write_text("pub fn helper() {}\n", encoding="utf-8")
            (src_dir / "lib.rs").write_text(
                '// NOLINT: attempted suppression must be ignored\n#[path = "foo.rs"]\nmod foo;\n',
                encoding="utf-8",
            )

            proc = _run_lint_hygiene(root)
            self.assertEqual(
                proc.returncode,
                1,
                f"Expected #[path = \"foo.rs\"] to fail even with NOLINT, got rc={proc.returncode}:\n{proc.stdout}",
            )
            self.assertIn("path", proc.stdout)

    def test_red_path_module_override_with_whitespace_in_tests_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests_dir = root / "tests"
            tests_dir.mkdir(parents=True)
            (tests_dir / "suite.rs").write_text(
                '# [ path = "common/mod.rs" ]\nmod common;\n',
                encoding="utf-8",
            )

            proc = _run_lint_hygiene(root)
            self.assertEqual(proc.returncode, 1, proc.stdout)

    def test_red_rustfmt_skip_rejected_and_unsuppressible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "crates" / "demo" / "src"
            src_dir.mkdir(parents=True)
            (src_dir / "lib.rs").write_text(
                "// NOLINT: attempted bypass must fail\n"
                "#[rustfmt::skip]\n"
                "pub fn dense_fn() -> u32 { 1 }\n",
                encoding="utf-8",
            )

            proc = _run_lint_hygiene(root)
            self.assertEqual(
                proc.returncode,
                1,
                f"Expected #[rustfmt::skip] to fail even with NOLINT, got rc={proc.returncode}:\n{proc.stdout}",
            )
            self.assertIn("rustfmt::skip", proc.stdout)

            (src_dir / "lib.rs").write_text(
                "# ! [ rustfmt :: skip ]\n"
                "pub fn inner_attr_skip() -> u32 { 2 }\n",
                encoding="utf-8",
            )
            proc_inner = _run_lint_hygiene(root)
            self.assertEqual(proc_inner.returncode, 1, proc_inner.stdout)
            self.assertIn("rustfmt::skip", proc_inner.stdout)

    def test_red_1200_line_file_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "crates" / "demo" / "src"
            src_dir.mkdir(parents=True)
            lines = ["pub fn boundary() -> u32 { 1 }"] + ["// line"] * 1199
            self.assertEqual(len(lines), 1200)
            (src_dir / "lib.rs").write_text("\n".join(lines) + "\n", encoding="utf-8")

            proc = _run_lint_hygiene(root)
            self.assertEqual(
                proc.returncode,
                1,
                f"Expected 1200-line file to fail (>= 1200), got rc={proc.returncode}:\n{proc.stdout}",
            )
            self.assertIn("1200 lines", proc.stdout)

    def test_red_allow_dead_code_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "crates" / "demo" / "src"
            src_dir.mkdir(parents=True)
            (src_dir / "lib.rs").write_text(
                "#[allow(dead_code)]\nfn unused_helper() {}\n",
                encoding="utf-8",
            )

            proc = _run_lint_hygiene(root)
            self.assertEqual(proc.returncode, 1, proc.stdout)
            self.assertIn("#[allow(...)]", proc.stdout)

    def test_red_let_underscore_discard_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "crates" / "demo" / "src"
            src_dir.mkdir(parents=True)
            (src_dir / "lib.rs").write_text(
                "fn bar() -> Result<u32, &'static str> { Ok(1) }\n"
                "pub fn caller() {\n"
                "    let _ = bar();\n"
                "}\n",
                encoding="utf-8",
            )

            proc = _run_lint_hygiene(root)
            self.assertEqual(proc.returncode, 1, proc.stdout)
            self.assertIn("let _ =", proc.stdout)

    def test_source_files_cached_per_workspace_dirs_exts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src_dir = root / "crates" / "demo" / "src"
            src_dir.mkdir(parents=True)
            rs_file = src_dir / "lib.rs"
            rs_file.write_text("pub fn ok() {}\n", encoding="utf-8")

            old_ws = lint_hygiene.WORKSPACE_ROOT
            try:
                lint_hygiene.WORKSPACE_ROOT = root
                if hasattr(lint_hygiene, "_SOURCE_FILES_CACHE"):
                    lint_hygiene._SOURCE_FILES_CACHE.clear()

                first = lint_hygiene.source_files(["crates/", "tests/"], {".rs"})
                self.assertEqual(first, [rs_file])

                with mock.patch("os.walk", side_effect=AssertionError("os.walk called despite cache")), mock.patch.object(
                    Path, "rglob", side_effect=AssertionError("rglob called despite cache")
                ):
                    second = lint_hygiene.source_files(["crates/", "tests/"], {".rs"})
                self.assertEqual(second, [rs_file])
            finally:
                lint_hygiene.WORKSPACE_ROOT = old_ws

    def test_red_flm_agent_tools_and_terminal_json_macro_rejected_and_unsuppressible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_dir = root / "crates" / "flm-agent" / "src" / "tools"
            term_dir = root / "crates" / "flm-agent" / "src" / "terminal" / "sandboxed_session"
            tools_dir.mkdir(parents=True)
            term_dir.mkdir(parents=True)

            (tools_dir / "sample_tool.rs").write_text(
                "#[cfg(test)] use std::collections::BTreeMap;\n\n"
                "// NOLINT: attempted bypass must fail\n"
                'pub fn call_tool() { let v = serde_json::json!({"ok": true}); std::hint::black_box(v); }\n',
                encoding="utf-8",
            )
            proc_tools = _run_lint_hygiene(root)
            self.assertEqual(proc_tools.returncode, 1, proc_tools.stdout)
            self.assertIn("sample_tool.rs", proc_tools.stdout)
            self.assertIn("json!", proc_tools.stdout)

            (tools_dir / "sample_tool.rs").unlink()
            (term_dir / "tools.rs").write_text(
                "// NOLINT: bracket macro form must also fail\n"
                "pub fn term_resp() {\n    let v = json![1, 2];\n    std::hint::black_box(v);\n}\n",
                encoding="utf-8",
            )
            proc_term = _run_lint_hygiene(root)
            self.assertEqual(proc_term.returncode, 1, proc_term.stdout)
            self.assertIn("terminal/sandboxed_session/tools.rs", proc_term.stdout)

    def test_green_flm_agent_tools_and_terminal_allows_cfg_test_and_tests_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_dir = root / "crates" / "flm-agent" / "src" / "tools" / "schedule"
            term_dir = root / "crates" / "flm-agent" / "src" / "terminal" / "sandboxed_session"
            tools_dir.mkdir(parents=True)
            term_dir.mkdir(parents=True)

            (tools_dir / "tool.rs").write_text(
                "pub fn typed_resp() -> u32 { 1 }\n\n"
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    #[test]\n"
                "    fn unit_test_allows_json() {\n"
                '        let v = serde_json::json!({"ok": true});\n'
                "        assert!(v.is_object());\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            (tools_dir / "tests.rs").write_text(
                "#[test]\nfn sched_test() { let v = json!({}); assert!(v.is_object()); }\n",
                encoding="utf-8",
            )
            (term_dir / "tests.rs").write_text(
                "#[test]\nfn term_test() { let v = json![1, 2]; assert!(v.is_array()); }\n",
                encoding="utf-8",
            )

            proc = _run_lint_hygiene(root)
            self.assertEqual(
                proc.returncode,
                0,
                f"Expected test-only json! to pass, got rc={proc.returncode}:\n{proc.stdout}\n{proc.stderr}",
            )

    def test_red_unwrap_or_value_null_rejected_in_prod_rust(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_dir = root / "crates" / "flm-agent" / "src" / "tools" / "fs"
            tools_dir.mkdir(parents=True)

            (tools_dir / "multiedit.rs").write_text(
                "// NOLINT: attempted bypass must fail\n"
                "pub fn bad_receipt() -> serde_json::Value {\n"
                "    serde_json::to_value(&1u32).unwrap_or(serde_json::Value::Null)\n"
                "}\n",
                encoding="utf-8",
            )
            proc = _run_lint_hygiene(root)
            self.assertEqual(proc.returncode, 1, proc.stdout)
            self.assertIn("multiedit.rs", proc.stdout)
            self.assertIn("Value::Null", proc.stdout)

    def test_red_all_crates_prod_json_macro_rejected_and_unsuppressible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            serve_dir = root / "crates" / "flm-serve" / "src" / "http"
            cli_dir = root / "crates" / "flm-cli" / "src" / "commands"
            cfg_dir = root / "crates" / "flm-config" / "src"
            serve_dir.mkdir(parents=True)
            cli_dir.mkdir(parents=True)
            cfg_dir.mkdir(parents=True)

            (serve_dir / "routes.rs").write_text(
                'pub fn health_payload() { let v = serde_json::json!({"status": "ok"}); std::hint::black_box(v); }\n',
                encoding="utf-8",
            )
            proc_serve = _run_lint_hygiene(root)
            self.assertEqual(proc_serve.returncode, 1, proc_serve.stdout)
            self.assertIn("crates/flm-serve/src/http/routes.rs:1:", proc_serve.stdout)

            (serve_dir / "routes.rs").write_text(
                "// NOLINT: attempted bypass in flm-serve must fail\n"
                'pub fn health_payload() { let v = serde_json::json!({"status": "ok"}); std::hint::black_box(v); }\n',
                encoding="utf-8",
            )
            proc_serve_nolint = _run_lint_hygiene(root)
            self.assertEqual(proc_serve_nolint.returncode, 1, proc_serve_nolint.stdout)
            self.assertIn("crates/flm-serve/src/http/routes.rs:2:", proc_serve_nolint.stdout)

            (serve_dir / "routes.rs").unlink()
            (cli_dir / "status.rs").write_text(
                "// NOLINT: attempted bypass in flm-cli must fail\n"
                "pub fn cli_list() { let v = json![1, 2, 3]; std::hint::black_box(v); }\n",
                encoding="utf-8",
            )
            proc_cli = _run_lint_hygiene(root)
            self.assertEqual(proc_cli.returncode, 1, proc_cli.stdout)
            self.assertIn("crates/flm-cli/src/commands/status.rs:2:", proc_cli.stdout)

            (cli_dir / "status.rs").unlink()
            (cfg_dir / "loader.rs").write_text(
                "#[cfg(test)]\n"
                "mod earlier_tests {\n"
                '    #[test] fn allowed() { let v = serde_json::json!({"k": 1}); assert!(v.is_object()); }\n'
                "}\n\n"
                'pub fn prod_after_test_mod() { let v = serde_json::json!({"leak": true}); std::hint::black_box(v); }\n',
                encoding="utf-8",
            )
            proc_after = _run_lint_hygiene(root)
            self.assertEqual(proc_after.returncode, 1, proc_after.stdout)
            self.assertIn("crates/flm-config/src/loader.rs:6:", proc_after.stdout)

    def test_green_all_crates_json_macro_exempts_cfg_test_and_test_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            serve_src = root / "crates" / "flm-serve" / "src"
            cli_tests = root / "crates" / "flm-cli" / "tests"
            cli_benches = root / "crates" / "flm-cli" / "benches"
            cli_examples = root / "crates" / "flm-cli" / "examples"
            for d in (serve_src, cli_tests, cli_benches, cli_examples):
                d.mkdir(parents=True)

            (serve_src / "lib.rs").write_text(
                'pub fn doc_string_literal() -> &\'static str { "do not call serde_json::json!({}) here" }\n\n'
                "#[cfg(test)]\n"
                "mod tests {\n"
                '    #[test] fn unit_ok() { let v = serde_json::json!({"ok": true}); assert!(v.is_object()); }\n'
                "}\n",
                encoding="utf-8",
            )
            (serve_src / "tests.rs").write_text(
                "#[test] fn mod_tests_ok() { let v = json!({}); assert!(v.is_object()); }\n",
                encoding="utf-8",
            )
            (serve_src / "router_tests.rs").write_text(
                "#[test] fn plural_suffix_ok() { let v = json!({}); assert!(v.is_object()); }\n",
                encoding="utf-8",
            )
            (serve_src / "router_test.rs").write_text(
                "#[test] fn singular_suffix_ok() { let v = json!({}); assert!(v.is_object()); }\n",
                encoding="utf-8",
            )
            (cli_tests / "integration.rs").write_text(
                "#[test] fn integ_ok() { let v = json!([1]); assert!(v.is_array()); }\n",
                encoding="utf-8",
            )
            (cli_benches / "bench_json.rs").write_text(
                'pub fn bench_fixture() { let v = serde_json::json!({"b": 1}); std::hint::black_box(v); }\n',
                encoding="utf-8",
            )
            (cli_examples / "demo.rs").write_text(
                'fn main() { let v = serde_json::json!({"demo": 1}); println!("{v}"); }\n',
                encoding="utf-8",
            )

            proc = _run_lint_hygiene(root)
            self.assertEqual(
                proc.returncode,
                0,
                f"Expected exempted test/bench/example paths and string literals to pass, got rc={proc.returncode}:\n{proc.stdout}\n{proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
