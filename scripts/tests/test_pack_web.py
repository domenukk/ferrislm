#!/usr/bin/env python3
"""Unit and Gate-R tests for `scripts/pack_web.py` (`L177.C.2`)."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent

ARCHIVE_FILENAME = "ferrislm-web-bundle.zip"
SAMPLE_LANDING_HTML = (
    '<!DOCTYPE html><html><body><a href="../app/web/index.html">Launch</a></body></html>'
)
SAMPLE_APP_HTML = '<!DOCTYPE html><html><head><base href="/"></head><body>App</body></html>'


def _load_pack_web() -> ModuleType:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import pack_web

    return pack_web


pw = _load_pack_web()


def _populate_fake_repo(repo_root: Path) -> None:
    landing_dir = repo_root / "landing"
    landing_dir.mkdir(parents=True, exist_ok=True)
    (landing_dir / "index.html").write_text(SAMPLE_LANDING_HTML, encoding="utf-8")
    (landing_dir / "app.ts").write_text("// landing ts source\n", encoding="utf-8")
    (landing_dir / "app.js").write_text("// landing js\n", encoding="utf-8")
    (landing_dir / "styles.css").write_text("body { margin: 0; }\n", encoding="utf-8")

    web_build_dir = repo_root / "app" / "build" / "web"
    pkg_dir = web_build_dir / "pkg"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (web_build_dir / "index.html").write_text(SAMPLE_APP_HTML, encoding="utf-8")
    (web_build_dir / "flm_worker.js").write_text("// compiled worker js\n", encoding="utf-8")
    (web_build_dir / "flm_worker.ts").write_text("// worker ts source\n", encoding="utf-8")
    (pkg_dir / "flm_web.js").write_text("// wasm glue js\n", encoding="utf-8")
    (pkg_dir / "flm_web.d.ts").write_text("export class BrowserWorkerRuntime {}\n", encoding="utf-8")
    (pkg_dir / "flm_web_bg.wasm.d.ts").write_text("export const memory: WebAssembly.Memory;\n", encoding="utf-8")
    (pkg_dir / "flm_web_bg.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")


class TestPackWebExternalOutDir(unittest.TestCase):
    def test_display_path_handles_inside_and_external_paths(self) -> None:
        with tempfile.TemporaryDirectory() as raw_repo, tempfile.TemporaryDirectory() as raw_ext:
            repo_root = Path(raw_repo).resolve()
            inside = repo_root / "dist" / "web"
            external = Path(raw_ext).resolve() / "flm_web_site"

            self.assertEqual(pw._display_path(inside, repo_root), Path("dist/web"))
            self.assertEqual(pw._display_path(external, repo_root), external)

    def test_assemble_dist_bundle_supports_external_out_dir_with_zip(self) -> None:
        with tempfile.TemporaryDirectory() as raw_repo, tempfile.TemporaryDirectory() as raw_ext:
            repo_root = Path(raw_repo).resolve()
            _populate_fake_repo(repo_root)
            out_dir = Path(raw_ext).resolve() / "bundle_out" / "web"

            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                assembled = pw.assemble_dist_bundle(
                    repo_root=repo_root,
                    out_dir=out_dir,
                    base_href=None,
                    create_zip=True,
                )

            self.assertEqual(assembled, out_dir)
            self.assertTrue((out_dir / "index.html").is_file())
            self.assertIn("./app/index.html", (out_dir / "index.html").read_text(encoding="utf-8"))
            self.assertTrue((out_dir / "app" / "index.html").is_file())
            app_html = (out_dir / "app" / "index.html").read_text(encoding="utf-8")
            self.assertIn(pw.DYNAMIC_BASE_HREF_SNIPPET, app_html)
            self.assertIn("document.createElement('base')", app_html)
            self.assertIn("document.head.prepend(base)", app_html)
            self.assertNotIn("document.write", app_html)
            self.assertTrue((out_dir / ".nojekyll").is_file())
            archive_path = out_dir.parent / ARCHIVE_FILENAME
            self.assertTrue(archive_path.is_file())
            self.assertGreater(archive_path.stat().st_size, 0)

    def test_main_skip_build_with_external_out_dir_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as raw_repo, tempfile.TemporaryDirectory() as raw_ext:
            repo_root = Path(raw_repo).resolve()
            _populate_fake_repo(repo_root)
            fake_script = repo_root / "scripts" / "pack_web.py"
            fake_script.parent.mkdir(parents=True, exist_ok=True)
            external_out = Path(raw_ext).resolve() / "flm_pack_unit_out"

            stdout_buf = io.StringIO()
            with (
                mock.patch.object(pw, "__file__", str(fake_script)),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "pack_web.py",
                        "--skip-build",
                        "--no-zip",
                        "--out-dir",
                        str(external_out),
                    ],
                ),
                redirect_stdout(stdout_buf),
            ):
                rc = pw.main()

            self.assertEqual(rc, 0)
            self.assertTrue((external_out / "index.html").is_file())
            self.assertTrue((external_out / "app" / "pkg" / "flm_web_bg.wasm").is_file())
            self.assertIn(str(external_out), stdout_buf.getvalue())

    def test_sync_and_assemble_ignore_typescript_sources(self) -> None:
        with tempfile.TemporaryDirectory() as raw_repo, tempfile.TemporaryDirectory() as raw_ext:
            repo_root = Path(raw_repo).resolve()
            _populate_fake_repo(repo_root)
            out_dir = Path(raw_ext).resolve() / "dist_web"

            pw.sync_landing_into_app_web(repo_root)
            app_landing = repo_root / "app" / "web" / "landing"
            self.assertTrue((app_landing / "app.js").is_file())
            self.assertFalse(
                (app_landing / "app.ts").exists(),
                "sync_landing_into_app_web must not copy TypeScript source files into app/web/landing/",
            )

            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                pw.assemble_dist_bundle(
                    repo_root=repo_root,
                    out_dir=out_dir,
                    base_href=None,
                    create_zip=False,
                )
            self.assertTrue((out_dir / "app.js").is_file())
            self.assertFalse(
                (out_dir / "app.ts").exists(),
                "assemble_dist_bundle must not ship TypeScript source files in dist/web/",
            )
            self.assertTrue((out_dir / "app" / "flm_worker.js").is_file())
            self.assertTrue((out_dir / "app" / "pkg" / "flm_web.js").is_file())
            self.assertFalse(
                (out_dir / "app" / "flm_worker.ts").exists(),
                "assemble_dist_bundle must not ship .ts files in dist/web/app/",
            )
            self.assertFalse(
                (out_dir / "app" / "pkg" / "flm_web.d.ts").exists(),
                "assemble_dist_bundle must not ship .d.ts files in dist/web/app/pkg/",
            )
            self.assertFalse(
                (out_dir / "app" / "pkg" / "flm_web_bg.wasm.d.ts").exists(),
                "assemble_dist_bundle must not ship wasm .d.ts files in dist/web/app/pkg/",
            )
            self.assertFalse(
                hasattr(pw, "DYNAMIC_BASE_BASE_HREF"),
                "Redundant typo alias DYNAMIC_BASE_BASE_HREF must be removed from pack_web.py",
            )

    def test_explicit_ferrislm_pages_base_href_preserves_static_base_tag(self) -> None:
        with tempfile.TemporaryDirectory() as raw_repo, tempfile.TemporaryDirectory() as raw_ext:
            repo_root = Path(raw_repo).resolve()
            _populate_fake_repo(repo_root)
            (repo_root / "app" / "build" / "web" / "index.html").write_text(
                '<!DOCTYPE html><html><head><base href="/ferrislm/app/"></head><body>App</body></html>',
                encoding="utf-8",
            )
            out_dir = Path(raw_ext).resolve() / "_site"

            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                pw.assemble_dist_bundle(
                    repo_root=repo_root,
                    out_dir=out_dir,
                    base_href="/ferrislm/app/",
                    create_zip=False,
                )

            app_html = (out_dir / "app" / "index.html").read_text(encoding="utf-8")
            self.assertIn('<base href="/ferrislm/app/">', app_html)
            self.assertNotIn(pw.DYNAMIC_BASE_HREF_SNIPPET, app_html)
            self.assertTrue((out_dir / ".nojekyll").is_file())

    def test_web_worker_build_enables_flm_web_media_codecs(self) -> None:
        import tomllib

        repo_root = Path(__file__).resolve().parents[2]
        web_manifest = tomllib.loads((repo_root / "crates" / "flm-web" / "Cargo.toml").read_text(encoding="utf-8"))
        features = web_manifest["features"]
        self.assertIn("media", features["default"])
        for expected in ("flm-engine/media", "flm-model/media", "flm-ops/media", "flm-tokenizer/media"):
            self.assertIn(expected, features["media"])

        worker_script = (repo_root / "scripts" / "build_web_worker.py").read_text(encoding="utf-8")
        self.assertGreaterEqual(
            worker_script.count('"wgpu,media"'),
            2,
            "build_web_worker.py must enable wgpu,media in both wasm-pack and cargo build paths",
        )

    def test_web_index_waits_for_worker_wasm_module_and_aborts_on_error(self) -> None:
        import re

        index_html = (REPO_ROOT / "app" / "web" / "index.html").read_text(encoding="utf-8")
        wait_match = re.search(r"var\s+WORKER_MODULE_SHARE_WAIT_MS\s*=\s*(\d+)\s*;", index_html)
        self.assertIsNotNone(wait_match, "WORKER_MODULE_SHARE_WAIT_MS missing from app/web/index.html")
        assert wait_match is not None
        self.assertGreaterEqual(
            int(wait_match.group(1)),
            30_000,
            "WORKER_MODULE_SHARE_WAIT_MS must exceed cold-CDN WASM download time to avoid duplicate fetches",
        )
        dismiss_match = re.search(r"var\s+LOADER_FALLBACK_DISMISS_MS\s*=\s*(\d+)\s*;", index_html)
        self.assertIsNotNone(dismiss_match, "LOADER_FALLBACK_DISMISS_MS missing from app/web/index.html")
        assert dismiss_match is not None
        self.assertGreaterEqual(
            int(dismiss_match.group(1)),
            15_000,
            "LOADER_FALLBACK_DISMISS_MS must keep the boot loader visible while main.dart.js loads on cold CDN",
        )
        self.assertIn("notifyWorkerModuleFailed", index_html)
        self.assertIn("payload && payload.error", index_html)
        self.assertIn("workerFailed", index_html)

        worker_ts = (REPO_ROOT / "app" / "web" / "flm_worker.ts").read_text(encoding="utf-8")
        self.assertIn("failPendingModulePorts", worker_ts)


if __name__ == "__main__":
    unittest.main()
