#!/usr/bin/env python3
"""Hermetic unit tests for release version parity, CI/Release workflows, and OSS hygiene."""

from __future__ import annotations

from pathlib import Path
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXPECTED_RELEASE_VERSION = "0.2.3"
EXPECTED_RUST_CHANNEL = "1.100.0"
FORBIDDEN_INTERNAL_BUILD_PREFIX = "bl" + "aze-"
FORBIDDEN_LEGACY_REPO_SLUG = "edge" + "0-rs"

WORKFLOW_REL_PATHS: tuple[str, ...] = (
    ".github/workflows/ci.yml",
    ".github/workflows/pages.yml",
    ".github/workflows/release.yml",
)

EXPECTED_WASM32_CRATES: tuple[str, ...] = (
    "gpu-compute",
    "flm-common",
    "flm-quant",
    "flm-safetensors",
    "flm-tokenizer",
    "flm-ops",
    "flm-stream",
    "flm-model",
    "flm-engine",
    "flm-train",
    "flm-get",
    "flm-agent",
    "flm-chat",
    "flm-web",
)

CI_FAST_REQUIRED_SNIPPETS: tuple[str, ...] = (
    "uses: dtolnay/rust-toolchain@nightly",
    "scripts/cargo_fmt.py -- --check",
    "scripts/check_shell_and_ts_sync.py",
    "scripts/tests/test_validate_android_harness.py",
    "scripts/tests/test_l182b_scripts_and_gates.py",
    "scripts/tests/test_release_workflows_and_artifacts.py",
)

RELEASE_VERIFY_REQUIRED_SNIPPETS: tuple[str, ...] = (
    "scripts/release_crates.py --plan",
    "scripts/release_crates.py --check-unpacked",
    "scripts/check_shell_and_ts_sync.py",
    "scripts/check_generated.py",
    "scripts/check_dependencies.py",
    "scripts/check_entrypoint_wiring.py",
    "scripts/check_no_inline_wgsl.py",
    "scripts/check_no_inline_prompts.py",
    "scripts/check_no_manual_tool_schemas.py",
    "scripts/check_no_source_includes.py",
    "scripts/check_shader_duplication.py",
    "scripts/check_verification_levels.py",
    "scripts/tests/test_release_crates.py",
    "scripts/tests/test_validate_android_harness.py",
    "scripts/tests/test_release_workflows_and_artifacts.py",
)

PUBSPEC_VERSION_RE = re.compile(
    r"""(?m)^version:\s*(?:"([^"+\s#]+)(?:\+\d+)?"|'([^'+\s#]+)(?:\+\d+)?'|([^"'\s+#]+)(?:\+\d+)?)\s*(?:#.*)?$"""
)
TOOLCHAIN_PIN_RE = re.compile(r"""(?m)^\s*toolchain:\s*["']?([^"'\s#]+)["']?\s*(?:#.*)?$""")
JOB_HEADER_RE = re.compile(r"^  ([A-Za-z0-9_-]+):\s*$")
APK_ENTRY_REL = "lib/arm64-v8a/libflm_ffi.so"
PAGE_SIZE_16K = 16_384


def extract_workflow_jobs(workflow_text: str) -> dict[str, str]:
    """Split a GitHub Actions workflow YAML file into `{job_id: job_block_text}`."""
    jobs: dict[str, list[str]] = {}
    in_jobs = False
    current_job: str | None = None
    for line in workflow_text.splitlines():
        if re.match(r"^jobs:\s*$", line):
            in_jobs = True
            current_job = None
            continue
        if not in_jobs:
            continue
        if line and not line[0].isspace() and not line.startswith("#"):
            break
        m = JOB_HEADER_RE.match(line)
        if m:
            current_job = m.group(1)
            jobs[current_job] = [line]
        elif current_job is not None:
            jobs[current_job].append(line)
    return {name: "\n".join(lines) for name, lines in jobs.items()}


def validate_version_parity(cargo_toml_text: str, pubspec_text: str) -> str:
    """Verify Cargo.toml and app/pubspec.yaml release versions match."""
    ws_data = tomllib.loads(cargo_toml_text)
    cargo_ver = ws_data["workspace"]["package"]["version"]

    pub_m = PUBSPEC_VERSION_RE.search(pubspec_text)
    if pub_m is None:
        raise ValueError("Missing version entry in app/pubspec.yaml")
    pubspec_ver = pub_m.group(1) or pub_m.group(2) or pub_m.group(3)

    if cargo_ver != pubspec_ver:
        raise ValueError(
            f"Version mismatch: Cargo.toml={cargo_ver}, pubspec.yaml={pubspec_ver}"
        )
    return str(cargo_ver)


def validate_toolchain_pins(toolchain_toml_text: str, workflows: dict[str, str]) -> str:
    """Verify rust-toolchain.toml channel matches every stable `toolchain:` pin in workflows."""
    channel = str(tomllib.loads(toolchain_toml_text)["toolchain"]["channel"])
    for wf_name, wf_text in workflows.items():
        pins = [p for p in TOOLCHAIN_PIN_RE.findall(wf_text) if p != "nightly"]
        if not pins:
            raise ValueError(f"{wf_name}: expected at least one stable `toolchain:` pin")
        for pin in pins:
            if pin != channel:
                raise ValueError(
                    f"{wf_name}: toolchain pin '{pin}' != rust-toolchain.toml '{channel}'"
                )
    return channel


def validate_ci_and_release_workflows(ci_text: str, release_text: str) -> None:
    """Verify CI `fast` and Release `verify-release` / `build-app-android` invariants."""
    ci_jobs = extract_workflow_jobs(ci_text)
    fast_block = ci_jobs.get("fast", "")
    if not fast_block:
        raise ValueError("ci.yml missing `fast` job")
    for snippet in CI_FAST_REQUIRED_SNIPPETS:
        if snippet not in fast_block:
            raise ValueError(f"ci.yml `fast` job missing required snippet: {snippet}")
    if re.search(r"(?m)^\s*run:\s*cargo\s+fmt\s+--check\s*$", fast_block):
        raise ValueError("ci.yml `fast` job still invokes bare `cargo fmt --check`")
    nightly_pos = fast_block.index("uses: dtolnay/rust-toolchain@nightly")
    stable_pos = fast_block.index("uses: dtolnay/rust-toolchain@stable")
    if nightly_pos >= stable_pos:
        raise ValueError(
            "ci.yml `fast` job must install nightly rustfmt before stable default toolchain"
        )
    wasm_clippy_m = re.search(
        r"cargo clippy --target wasm32-unknown-unknown([^\n]+)",
        fast_block,
    )
    if wasm_clippy_m is None:
        raise ValueError("ci.yml `fast` job missing wasm32 cargo clippy invocation")
    wasm_packages = tuple(re.findall(r"-p\s+([A-Za-z0-9_-]+)", wasm_clippy_m.group(1)))
    if wasm_packages != EXPECTED_WASM32_CRATES:
        raise ValueError(
            f"ci.yml wasm32 clippy crates {wasm_packages} != expected {EXPECTED_WASM32_CRATES}"
        )

    rel_jobs = extract_workflow_jobs(release_text)
    verify_block = rel_jobs.get("verify-release", "")
    if not verify_block:
        raise ValueError("release.yml missing `verify-release` job")
    for snippet in RELEASE_VERIFY_REQUIRED_SNIPPETS:
        if snippet not in verify_block:
            raise ValueError(
                f"release.yml `verify-release` job missing required snippet: {snippet}"
            )

    android_block = rel_jobs.get("build-app-android", "")
    if not android_block:
        raise ValueError("release.yml missing `build-app-android` job")
    if "app/build/app/outputs/apk/release/app-release-unsigned.apk" not in android_block:
        raise ValueError(
            "release.yml `build-app-android` must resolve `apk/release/app-release-unsigned.apk`"
        )
    if "ZIP_STORED" not in android_block or "16384" not in android_block:
        raise ValueError(
            "release.yml `build-app-android` must verify uncompressed 16 KiB ZIP alignment"
        )


def _write_16k_aligned_apk(apk_path: Path, payload: bytes) -> None:
    """Create a synthetic APK with `lib/arm64-v8a/libflm_ffi.so` stored at a 16 KiB offset."""
    apk_path.parent.mkdir(parents=True, exist_ok=True)
    fname_bytes = APK_ENTRY_REL.encode("utf-8")
    base_end = 30 + len(fname_bytes)
    pad_len = (PAGE_SIZE_16K - (base_end % PAGE_SIZE_16K)) % PAGE_SIZE_16K
    zi = zipfile.ZipInfo(APK_ENTRY_REL)
    zi.compress_type = zipfile.ZIP_STORED
    if pad_len >= 4:
        zi.extra = struct.pack("<HH", 0xD935, pad_len - 4) + (b"\x00" * (pad_len - 4))
    elif pad_len > 0:
        raise AssertionError(f"Unexpected pad_len={pad_len}")
    with zipfile.ZipFile(apk_path, "w") as zf:
        zf.writestr(zi, payload, compress_type=zipfile.ZIP_STORED)


class TestReleaseWorkflowsAndArtifacts(unittest.TestCase):
    def test_live_version_parity_across_cargo_and_pubspec(self) -> None:
        cargo_text = (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
        pubspec_text = (REPO_ROOT / "app" / "pubspec.yaml").read_text(encoding="utf-8")
        ver = validate_version_parity(cargo_text, pubspec_text)
        self.assertEqual(ver, EXPECTED_RELEASE_VERSION)
        self.assertFalse((REPO_ROOT / "CHANGELOG.md").exists())

    def test_version_parity_rejects_mismatched_manifests(self) -> None:
        cargo_ok = '[workspace.package]\nversion = "0.2.0"\n'
        pub_ok = "name: ferrislm_app\nversion: 0.2.0\n"
        self.assertEqual(validate_version_parity(cargo_ok, pub_ok), "0.2.0")
        with self.assertRaisesRegex(ValueError, "Version mismatch"):
            validate_version_parity(cargo_ok, "version: 0.1.9\n")
        with self.assertRaisesRegex(ValueError, "Missing version entry"):
            validate_version_parity(cargo_ok, "name: ferrislm_app\n")

    def test_live_rust_toolchain_channel_matches_all_workflow_pins(self) -> None:
        tc_text = (REPO_ROOT / "rust-toolchain.toml").read_text(encoding="utf-8")
        workflows = {
            rel: (REPO_ROOT / rel).read_text(encoding="utf-8") for rel in WORKFLOW_REL_PATHS
        }
        channel = validate_toolchain_pins(tc_text, workflows)
        self.assertEqual(channel, EXPECTED_RUST_CHANNEL)

    def test_toolchain_validator_rejects_drifted_workflow_pin(self) -> None:
        tc_text = '[toolchain]\nchannel = "1.100.0"\n'
        with self.assertRaisesRegex(ValueError, "toolchain pin '1.99.0'"):
            validate_toolchain_pins(tc_text, {"ci.yml": "with:\n  toolchain: 1.99.0\n"})

    def test_live_ci_and_release_workflows_enforce_all_gates(self) -> None:
        ci_text = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        release_text = (REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        validate_ci_and_release_workflows(ci_text, release_text)

    def test_workflow_validator_rejects_missing_gates_or_naive_apk_copy(self) -> None:
        ci_text = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        release_text = (REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "cargo_fmt.py"):
            validate_ci_and_release_workflows(
                ci_text.replace("python3 scripts/cargo_fmt.py -- --check", "cargo fmt --check"),
                release_text,
            )
        with self.assertRaisesRegex(ValueError, "app-release-unsigned.apk"):
            validate_ci_and_release_workflows(
                ci_text,
                release_text.replace("app-release-unsigned.apk", "nonexistent.apk"),
            )

    def test_android_release_packaging_resolves_unsigned_and_signed_apks(self) -> None:
        bash_bin = shutil.which("bash")
        self.assertIsNotNone(bash_bin)
        assert bash_bin is not None
        release_text = (REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        android_block = extract_workflow_jobs(release_text)["build-app-android"]
        marker = "mkdir -p dist/release"
        idx = android_block.index(marker)
        raw_lines = android_block[idx:].splitlines()
        dedented: list[str] = []
        for line in raw_lines:
            if line.startswith("      - "):
                break
            dedented.append(line[10:] if line.startswith("          ") else line)
        packaging_script = "set -euo pipefail\n" + "\n".join(dedented) + "\n"

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            # Case 1: Unsigned build emits ONLY `apk/release/app-release-unsigned.apk` + `.aab`.
            _write_16k_aligned_apk(
                ws / "app/build/app/outputs/apk/release/app-release-unsigned.apk",
                b"\x7fELF-unsigned-arm64",
            )
            aab = ws / "app/build/app/outputs/bundle/release/app-release.aab"
            aab.parent.mkdir(parents=True, exist_ok=True)
            aab.write_bytes(b"AAB-UNSIGNED")
            shim_dir = ws / "_bin"
            if sys.platform == "win32":
                path_entries = [
                    str(Path(bash_bin).parent),
                    str(Path(sys.executable).parent),
                ]
                shim_dir.mkdir(parents=True, exist_ok=True)
                py_posix = Path(sys.executable).resolve().as_posix()
                py_shim = shim_dir / "python3"
                py_shim.write_text(f'#!/bin/sh\nexec "{py_posix}" "$@"\n', encoding="utf-8")
                path_entries.insert(0, str(shim_dir))
            else:
                path_entries = ["/usr/bin", "/bin", str(Path(sys.executable).parent)]
            sha256sum_bin = shutil.which("sha256sum")
            if sha256sum_bin is not None:
                sha_dir = str(Path(sha256sum_bin).parent)
                if sha_dir not in path_entries:
                    path_entries.insert(0, sha_dir)
            elif shutil.which("shasum") is not None:
                shim_dir.mkdir(parents=True, exist_ok=True)
                shim = shim_dir / "sha256sum"
                shim.write_text("#!/bin/sh\nexec shasum -a 256 \"$@\"\n", encoding="utf-8")
                shim.chmod(0o755)
                if str(shim_dir) not in path_entries:
                    path_entries.insert(0, str(shim_dir))
            env_unsigned = {
                "PATH": os.pathsep.join(path_entries),
                "RELEASE_TAG": "v0.2.0",
                "SIGNED_SUFFIX": "-unsigned",
            }
            if sys.platform == "win32":
                for win_key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP"):
                    win_val = os.environ.get(win_key)
                    if win_val:
                        env_unsigned[win_key] = win_val
            subprocess.run([bash_bin, "-c", packaging_script], cwd=ws, env=env_unsigned, check=True)
            self.assertTrue(
                (ws / "dist/release/ferrislm-app-v0.2.0-android-arm64-unsigned.apk").is_file()
            )
            self.assertTrue(
                (ws / "dist/release/ferrislm-app-v0.2.0-android-arm64-unsigned.aab.sha256").is_file()
            )

            # Case 2: Signed build must refuse when only `-unsigned.apk` exists, then pass with `app-release.apk`.
            env_signed = {**env_unsigned, "SIGNED_SUFFIX": ""}
            failed = subprocess.run(
                [bash_bin, "-c", packaging_script],
                cwd=ws,
                env=env_signed,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(failed.returncode, 0)
            _write_16k_aligned_apk(
                ws / "app/build/app/outputs/flutter-apk/app-release.apk",
                b"\x7fELF-signed-arm64",
            )
            subprocess.run([bash_bin, "-c", packaging_script], cwd=ws, env=env_signed, check=True)
            self.assertTrue(
                (ws / "dist/release/ferrislm-app-v0.2.0-android-arm64.apk").is_file()
            )

    def test_applets_rg_contains_zero_internal_build_dir_literals(self) -> None:
        applets_rg = (REPO_ROOT / "crates/flm-box/src/applets_rg.rs").read_text(encoding="utf-8")
        self.assertNotIn(FORBIDDEN_INTERNAL_BUILD_PREFIX, applets_rg)
        for bazel_dir in ("bazel-out", "bazel-bin", "bazel-testlogs"):
            self.assertIn(f'"{bazel_dir}"', applets_rg)

    def test_pages_workflow_and_repository_urls_target_ferrislm(self) -> None:
        pages_text = (REPO_ROOT / ".github/workflows/pages.yml").read_text(encoding="utf-8")
        self.assertIn("uses: actions/configure-pages@v6", pages_text)
        self.assertIn("uses: actions/upload-pages-artifact@v5", pages_text)
        self.assertIn("uses: actions/deploy-pages@v5", pages_text)
        self.assertIn("uses: taiki-e/install-action@wasm-pack", pages_text)
        self.assertIn("--base-href", pages_text)
        self.assertIn("steps.pages.outputs.base_path", pages_text)
        self.assertIn("scripts/pack_web.py", pages_text)

        cargo_data = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
        self.assertEqual(
            cargo_data["workspace"]["package"]["repository"],
            "https://github.com/domenukk/ferrislm",
        )
        landing_html = (REPO_ROOT / "landing/index.html").read_text(encoding="utf-8")
        self.assertIn("https://github.com/domenukk/ferrislm", landing_html)
        self.assertNotIn("ferrisLM-AI/ferrisLM", landing_html)
        self.assertNotIn(FORBIDDEN_LEGACY_REPO_SLUG, landing_html.lower())

    def test_workflows_use_supported_runners_node24_actions_and_disk_guards(self) -> None:
        forbidden_tokens = (
            "macos-14",
            "actions/checkout@v4",
            "actions/setup-python@v5",
            "actions/setup-java@v4",
            "actions/upload-artifact@v4",
            "actions/download-artifact@v4",
            "actions/configure-pages@v5",
            "actions/upload-pages-artifact@v3",
            "actions/deploy-pages@v4",
            "softprops/action-gh-release@v2",
            "rustwasm.github.io/wasm-pack/installer",
        )
        for rel in WORKFLOW_REL_PATHS:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for token in forbidden_tokens:
                self.assertNotIn(token, text, f"{rel} still references retired/legacy token '{token}'")
            for env_key in ("CARGO_PROFILE_DEV_DEBUG", "CARGO_PROFILE_TEST_DEBUG", "CARGO_INCREMENTAL"):
                self.assertIn(env_key, text, f"{rel} must disable debuginfo/incremental via {env_key}")

        ci_jobs = extract_workflow_jobs((REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
        rel_jobs = extract_workflow_jobs((REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8"))

        for job_id in ("test-macos", "test-model", "app-desktop-e2e", "build-ios-app"):
            self.assertIn("runs-on: macos-latest", ci_jobs[job_id])
        self.assertIn("os: macos-latest", rel_jobs["build-cli"])
        self.assertIn("runs-on: macos-latest", rel_jobs["build-app-macos"])

        # FRB check needs nightly (cargo-expand + rustfmt), cargo-expand binary, and flutter pub get.
        frb_block = ci_jobs["frb-codegen-check"]
        self.assertLess(
            frb_block.index("uses: dtolnay/rust-toolchain@nightly"),
            frb_block.index("uses: dtolnay/rust-toolchain@stable"),
        )
        self.assertIn("cargo-expand", frb_block)
        self.assertIn("flutter pub get", frb_block)

        # Flutter tests require native libflm_ffi.so (uploaded by build-linux-desktop).
        self.assertIn("name: linux-libflm-ffi", ci_jobs["build-linux-desktop"])
        flutter_block = ci_jobs["flutter-analyze-test"]
        self.assertIn("needs: [build-linux-desktop]", flutter_block)
        self.assertIn("LIBFLM_FFI_PATH:", flutter_block)
        self.assertIn("integration_test/web_e2e_test.dart", flutter_block)

        # web-e2e must preserve Chrome when freeing disk space and install Lavapipe Vulkan + --ci mode.
        web_block = ci_jobs["web-e2e"]
        self.assertIn("large-packages: false", web_block)
        self.assertIn("mesa-vulkan-drivers", web_block)
        self.assertIn("scripts/test_web.py --ci", web_block)
        self.assertNotIn("integration_test/web_e2e_test.dart", web_block)

        # Android jobs must keep Android SDK/NDK and run Gradle 9.5 on Java 21.
        for label, block in (
            ("ci.build-android-app", ci_jobs["build-android-app"]),
            ("release.build-app-android", rel_jobs["build-app-android"]),
        ):
            self.assertIn("android: false", block, f"{label} must preserve Android SDK/NDK")
            self.assertIn('java-version: "21"', block, f"{label} must use Java 21")

        # Windows job uses bash line-continuation when invoking run_ci_cargo_tests.py.
        self.assertIn("shell: bash", ci_jobs["check-windows"])

        # gen_tiny_hf_fixture.py writes nothing to disk unless given an explicit output_dir.
        ci_text = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"(?m)scripts/gen_tiny_hf_fixture\.py\s*$", ci_text),
            "ci.yml must pass `models/flm-tiny` to scripts/gen_tiny_hf_fixture.py so files are written to disk",
        )
        for job_id in ("test-no-gpu", "test-lavapipe", "test-macos", "check-windows", "web-e2e"):
            self.assertIn("scripts/gen_tiny_hf_fixture.py models/flm-tiny", ci_jobs[job_id])
        self.assertIn('RUST_MIN_STACK: "8388608"', ci_text)
        # argparse requires `=` when passing a value starting with `--`.
        self.assertIn("--extra-test-arg=--ignored", ci_jobs["test-model"])

    def test_no_rust_include_macro_references_untracked_files(self) -> None:
        tracked = set(
            subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
        )
        macro_re = re.compile(r"include_(?:str|bytes)!\s*\((.*?)\)", re.DOTALL)
        str_re = re.compile(r'"([^"]*)"')
        untracked_hits: list[str] = []
        for rs_path in sorted((REPO_ROOT / "crates").rglob("*.rs")):
            text = rs_path.read_text(encoding="utf-8")
            for match in macro_re.finditer(text):
                body = match.group(1).strip()
                if "OUT_DIR" in body or "{" in body or '\\"' in body:
                    continue
                if "CARGO_MANIFEST_DIR" in body:
                    crate_dir = rs_path.parent
                    while crate_dir != REPO_ROOT / "crates" and not (crate_dir / "Cargo.toml").is_file():
                        crate_dir = crate_dir.parent
                    parts = [s for s in str_re.findall(body) if s != "CARGO_MANIFEST_DIR"]
                    resolved = (crate_dir / "".join(parts).lstrip("/")).resolve()
                elif body.startswith('"') and body.endswith('"') and body.count('"') == 2:
                    resolved = (rs_path.parent / body[1:-1]).resolve()
                else:
                    continue
                try:
                    repo_rel = resolved.relative_to(REPO_ROOT.resolve()).as_posix()
                except ValueError:
                    untracked_hits.append(f"{rs_path.relative_to(REPO_ROOT)} -> outside repo ({body})")
                    continue
                if repo_rel not in tracked:
                    untracked_hits.append(f"{rs_path.relative_to(REPO_ROOT)} -> untracked {repo_rel}")
        self.assertEqual(untracked_hits, [], f"Untracked include_str!/include_bytes! targets: {untracked_hits}")

    def test_ci_cargo_test_runner_and_web_ci_helpers(self) -> None:
        scripts_dir = str(REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import run_ci_cargo_tests as runner
        import test_web

        self.assertEqual(runner.parse_shard("2/3"), (2, 3))
        with self.assertRaises(ValueError):
            runner.parse_shard("4/3")

        meta = {
            "packages": [
                {
                    "name": "demo-a",
                    "targets": [
                        {"name": "demo_a", "kind": ["lib"], "test": True},
                        {"name": "t1", "kind": ["test"], "test": True},
                        {"name": "t2", "kind": ["test"], "test": True},
                        {"name": "t3", "kind": ["test"], "test": True},
                        {"name": "feat_only", "kind": ["test"], "test": True, "required-features": ["gpu"]},
                    ],
                },
                {
                    "name": "demo-b",
                    "targets": [{"name": "demo_b", "kind": ["bin"], "test": True}],
                },
            ]
        }
        parsed = runner.parse_workspace_targets(meta)
        self.assertEqual(parsed["demo-a"].tests, ("t1", "t2", "t3"))
        self.assertEqual(parsed["demo-b"].bins, ("demo_b",))
        batches = runner.build_batches([parsed["demo-a"], parsed["demo-b"]], "all", batch_size=2)
        self.assertEqual(len(batches), 4)
        self.assertEqual(batches[0].cargo_args, ("-p", "demo-a", "--lib"))
        self.assertEqual(batches[1].cargo_args, ("-p", "demo-a", "--test", "t1", "--test", "t2"))
        self.assertEqual(batches[2].cargo_args, ("-p", "demo-a", "--test", "t3"))
        self.assertEqual(batches[3].cargo_args, ("-p", "demo-b", "--bins"))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            exe = td / "demo_test-abc123"
            dep = td / "demo_test-abc123.d"
            rlib = td / "libdemo.rlib"
            exe.write_bytes(b"ELF-BIN")
            dep.write_text("dep", encoding="utf-8")
            rlib.write_bytes(b"RLIB-KEEP")
            stream = "\n".join(
                [
                    f'{{"reason":"compiler-artifact","profile":{{"test":true}},"executable":"{exe.as_posix()}"}}',
                    f'{{"reason":"compiler-artifact","profile":{{"test":false}},"executable":"{rlib.as_posix()}"}}',
                    f'{{"reason":"compiler-artifact","profile":{{"test":true}},"executable":"{rlib.as_posix()}"}}',
                ]
            )
            extracted = runner.extract_test_executables(stream)
            self.assertEqual(extracted, [exe])
            removed, reclaimed = runner.prune_test_executables(extracted)
            self.assertEqual(removed, 2)
            self.assertGreater(reclaimed, 0)
            self.assertFalse(exe.exists())
            self.assertFalse(dep.exists())
            self.assertTrue(rlib.is_file())

            fake_icd = td / "lvp_icd.json"
            fake_icd.write_text("{}", encoding="utf-8")
            self.assertEqual(runner.resolve_lavapipe_icd({}, candidates=(str(fake_icd),)), str(fake_icd))

            wasm_deps = td / "wasm32-unknown-unknown" / "debug" / "deps"
            wasm_deps.mkdir(parents=True)
            w_bin = wasm_deps / "test_wasm_browser-deadbeef.wasm"
            w_keep = wasm_deps / "libflm_web-deadbeef.rlib"
            w_bin.write_bytes(b"\x00asm")
            w_keep.write_bytes(b"keep")
            w_rm, _ = test_web.prune_wasm_test_artifacts(td, "test_wasm_browser")
            self.assertEqual(w_rm, 1)
            self.assertFalse(w_bin.exists())
            self.assertTrue(w_keep.is_file())

        ci_target_names = [name for name, _ in test_web.CI_DETERMINISTIC_WASM_TARGETS]
        self.assertNotIn("test_wasm_reset_between_turns", ci_target_names)
        for name in ci_target_names:
            self.assertTrue(
                (REPO_ROOT / "crates" / "flm-web" / "tests" / f"{name}.rs").is_file(),
                f"CI wasm test target missing: {name}",
            )

    def test_android_gradle_narrows_abi_filters_to_requested_target_platform(self) -> None:
        gradle_text = (REPO_ROOT / "app/android/app/build.gradle").read_text(encoding="utf-8")
        self.assertIn("abiFilters.clear()", gradle_text)
        self.assertIn("abiFilters.addAll(resolvedAbiFilters)", gradle_text)
        self.assertNotIn("abiFilters 'arm64-v8a', 'x86_64'", gradle_text)
        self.assertIn('project.hasProperty("target-platform")', gradle_text)
        self.assertIn("Unsupported Android target-platform=", gradle_text)

    def test_ci_fast_guards_wasm_media_and_feature_isolated_builds(self) -> None:
        ci_text = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        fast_block = extract_workflow_jobs(ci_text)["fast"]
        self.assertIn("-p flm-web --no-default-features --features wgpu,media", fast_block)
        for pkg in ("flm-chat", "flm-tokenizer", "flm-ops", "flm-model", "flm-engine"):
            self.assertIn(f"cargo clippy -p {pkg} --no-default-features --lib -- -D warnings", fast_block)


if __name__ == "__main__":
    unittest.main()
