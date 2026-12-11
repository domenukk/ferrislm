#!/usr/bin/env python3
"""Gate-R tests for `scripts/lint_hygiene.py`, `scripts/check_generated.py`, and supply-chain / license invariants (`L182.B`, `L184.D/F`)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tomllib

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_generated
import lint_hygiene
import release_crates

LINT_HYGIENE_SCRIPT = SCRIPTS_DIR / "lint_hygiene.py"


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


def test_app_web_is_registered_in_ts_dirs_and_enforces_ts_hygiene(tmp_path: Path) -> None:
    assert "app/web/" in lint_hygiene.TS_DIRS

    web_dir = tmp_path / "app" / "web"
    pkg_dir = web_dir / "pkg"
    pkg_dir.mkdir(parents=True)

    # wasm-pack generated `app/web/pkg/*.d.ts` must be ignored when present locally.
    (pkg_dir / "flm_web.d.ts").write_text("/* eslint-disable */\nexport function init(): void;\n", encoding="utf-8")
    (web_dir / "worker.ts").write_text("export const PROTOCOL_VERSION = 1;\n", encoding="utf-8")
    clean = _run_lint_hygiene(tmp_path)
    assert clean.returncode == 0, f"{clean.stdout}\n{clean.stderr}"

    # An `as any` escape or `console.log` inside `app/web/*.ts` must fail loudly (Gate R).
    (web_dir / "worker.ts").write_text(
        "export function unsafeCast(x: unknown): number { console.log(x); return x as any; }\n",
        encoding="utf-8",
    )
    dirty = _run_lint_hygiene(tmp_path)
    assert dirty.returncode == 1, dirty.stdout
    assert "as any" in dirty.stdout
    assert "console.log" in dirty.stdout


def test_dart_html_import_rejected_across_lint_hygiene_and_check_generated(tmp_path: Path) -> None:
    lib_dir = tmp_path / "app" / "lib" / "src"
    lib_dir.mkdir(parents=True)
    bad_dart = lib_dir / "legacy_web.dart"
    bad_dart.write_text("import 'dart:html' as html;\nvoid noop() {}\n", encoding="utf-8")

    assert check_generated.check_no_dart_html_imports(tmp_path) is False
    proc = _run_lint_hygiene(tmp_path)
    assert proc.returncode == 1, proc.stdout
    assert "dart:html" in proc.stdout

    bad_dart.write_text("import 'package:web/web.dart' as web;\nvoid noop() {}\n", encoding="utf-8")
    assert check_generated.check_no_dart_html_imports(tmp_path) is True
    assert check_generated.check_no_dart_html_imports(REPO_ROOT) is True


def test_landing_app_js_sync_gate_detects_drift_and_passes_repo(tmp_path: Path) -> None:
    src = tmp_path / "landing" / "app.js"
    mirror = tmp_path / "app" / "web" / "landing" / "app.js"
    src.parent.mkdir(parents=True)
    mirror.parent.mkdir(parents=True)

    src.write_text("const v = 1;\n", encoding="utf-8")
    assert check_generated.check_landing_app_js_sync(tmp_path) is False

    mirror.write_text("const v = 2;\n", encoding="utf-8")
    assert check_generated.check_landing_app_js_sync(tmp_path) is False

    mirror.write_text("const v = 1;\n", encoding="utf-8")
    assert check_generated.check_landing_app_js_sync(tmp_path) is True
    assert check_generated.check_landing_app_js_sync(REPO_ROOT) is True


def test_deny_and_cargo_audit_advisory_configs_stay_synchronized() -> None:
    deny_cfg = tomllib.loads((REPO_ROOT / "deny.toml").read_text(encoding="utf-8"))
    audit_cfg = tomllib.loads((REPO_ROOT / ".cargo" / "audit.toml").read_text(encoding="utf-8"))

    deny_entries = deny_cfg["advisories"]["ignore"]
    deny_ids: list[str] = []
    for entry in deny_entries:
        assert isinstance(entry, dict)
        adv_id = entry.get("id")
        reason = entry.get("reason")
        assert isinstance(adv_id, str) and adv_id.startswith("RUSTSEC-")
        assert isinstance(reason, str) and len(reason.strip()) >= 20
        deny_ids.append(adv_id)

    audit_ids = audit_cfg["advisories"]["ignore"]
    assert isinstance(audit_ids, list)
    assert all(isinstance(item, str) for item in audit_ids)
    assert sorted(deny_ids) == sorted(audit_ids)


def test_all_31_publishable_crates_bundle_mit_and_apache_licenses() -> None:
    root_mit = (REPO_ROOT / "LICENSE-MIT").read_bytes()
    root_apache = (REPO_ROOT / "LICENSE-APACHE").read_bytes()
    _version, _waves, manifest_dirs = release_crates.load_workspace_graph(REPO_ROOT)
    assert len(manifest_dirs) == 31
    assert "flm-fuzz" not in manifest_dirs
    assert "autarkie-derive" not in manifest_dirs

    for crate_name, cdir in sorted(manifest_dirs.items()):
        mit_path = cdir / "LICENSE-MIT"
        apache_path = cdir / "LICENSE-APACHE"
        assert mit_path.is_file(), f"{crate_name} missing LICENSE-MIT"
        assert apache_path.is_file(), f"{crate_name} missing LICENSE-APACHE"
        assert mit_path.read_bytes() == root_mit, f"{crate_name} LICENSE-MIT drifted from root"
        assert apache_path.read_bytes() == root_apache, f"{crate_name} LICENSE-APACHE drifted from root"
