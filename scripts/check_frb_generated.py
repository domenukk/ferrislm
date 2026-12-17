#!/usr/bin/env python3
"""Validate flutter_rust_bridge version pinning and generated code parity (docs/design/application_surface.md §19.1, TODO L18.3)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from cargo_fmt import resolve_toolchain_args


CARGO_TARGET_DIR_ENV = "CARGO_TARGET_DIR"
FRB_CODEGEN_TARGET_SUBDIR = "frb-codegen"
EXPECTED_FRB_VERSION = "2.13.0"
EXPECTED_RUST_FRB_PIN = f"={EXPECTED_FRB_VERSION}"


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    print("=== Checking flutter_rust_bridge version pinning & generated code ===")

    # 1. Parse Rust workspace dependency version in root Cargo.toml
    cargo_toml = (root / "Cargo.toml").read_text(encoding="utf-8")
    rust_frb_ver = ""
    for line in cargo_toml.splitlines():
        m = re.match(r'^\s*flutter_rust_bridge\s*=.*"([^"]+)"', line)
        if m:
            rust_frb_ver = m.group(1)
            break

    if not rust_frb_ver:
        print("ERROR: flutter_rust_bridge not found in root Cargo.toml")
        return 1
    if rust_frb_ver != EXPECTED_RUST_FRB_PIN:
        print(
            f"ERROR: Root Cargo.toml flutter_rust_bridge must be exact-pinned to '{EXPECTED_RUST_FRB_PIN}', found: {rust_frb_ver}"
        )
        return 1

    # 2. Check resolved version in Cargo.lock
    res = subprocess.run(
        ["cargo", "tree", "-p", "flutter_rust_bridge", "--depth", "0"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    first_line = res.stdout.splitlines()[0] if res.stdout.splitlines() else ""
    parts = first_line.split()
    locked_frb_ver = parts[1].lstrip("v") if len(parts) >= 2 else ""

    if not locked_frb_ver:
        print("ERROR: flutter_rust_bridge not found in cargo tree / Cargo.lock")
        return 1
    if locked_frb_ver != EXPECTED_FRB_VERSION:
        print(
            f"ERROR: Cargo.lock resolved flutter_rust_bridge version must be {EXPECTED_FRB_VERSION}, found: {locked_frb_ver}"
        )
        return 1

    # 3. Parse Dart app/pubspec.yaml dependency version
    pubspec = (root / "app/pubspec.yaml").read_text(encoding="utf-8")
    dart_frb_ver = ""
    for line in pubspec.splitlines():
        m = re.match(r"^\s*flutter_rust_bridge:\s*['\"]?([^'\"\s]+)['\"]?", line)
        if m:
            dart_frb_ver = m.group(1)
            break

    if not dart_frb_ver:
        print("ERROR: flutter_rust_bridge not found in app/pubspec.yaml")
        return 1
    if dart_frb_ver != EXPECTED_FRB_VERSION:
        print(
            f"ERROR: Dart flutter_rust_bridge version in app/pubspec.yaml must be pinned to {EXPECTED_FRB_VERSION}, found: {dart_frb_ver}"
        )
        return 1

    print(f"Root Cargo.toml pin: {rust_frb_ver}")
    print(f"Cargo.lock resolved: {locked_frb_ver}")
    print(f"Dart package pin:    {dart_frb_ver}")

    # 4. Check flutter_rust_bridge_codegen binary version
    def resolve_real_frb_codegen() -> str | None:
        raw_path = os.environ.get("PATH", "")
        for entry in raw_path.split(os.pathsep):
            if not entry:
                continue
            cand = shutil.which("flutter_rust_bridge_codegen", path=entry)
            if not cand:
                continue
            p = Path(cand)
            if p.is_file() and p.stat().st_size < 16384:
                head = p.read_bytes()
                if head.startswith(b"#!") and b"fos-app-api" in head:
                    continue
            return cand
        return None

    codegen_bin = resolve_real_frb_codegen()
    if not codegen_bin:
        if os.environ.get("CI") == "true" or os.environ.get("REQUIRE_FRB_CODEGEN") == "1":
            print("ERROR: flutter_rust_bridge_codegen is required but not found in PATH")
            return 1
        print("Notice: flutter_rust_bridge_codegen not found in PATH; skipping codegen parity check")
        print("=== flutter_rust_bridge version pinning PASSED ===")
        return 0

    ver_res = subprocess.run(
        [codegen_bin, "--version"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    ver_parts = ver_res.stdout.strip().split()
    cli_ver = ver_parts[1] if len(ver_parts) >= 2 else ""
    print(f"CLI codegen version: {cli_ver}")
    if cli_ver != EXPECTED_FRB_VERSION:
        print(
            f"ERROR: flutter_rust_bridge_codegen version must be {EXPECTED_FRB_VERSION}, found: {cli_ver}"
        )
        return 1

    if shutil.which("cargo-expand") is None:
        print(
            "ERROR: cargo-expand is required on PATH alongside a nightly rustc toolchain "
            "for deterministic flutter_rust_bridge_codegen expansion "
            "(install via `cargo install cargo-expand --locked` and `rustup toolchain install nightly`)."
        )
        return 1

    # 5. Snapshot existing generated files, re-run codegen and assert no diff
    frb_rs = root / "crates/flm-ffi/src/frb_generated.rs"
    dart_rust_dir = root / "app/lib/src/rust"

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_snap = Path(temp_dir)
        snap_rs = temp_snap / "frb_generated.rs"
        snap_dart = temp_snap / "rust"
        shutil.copy2(frb_rs, snap_rs)
        shutil.copytree(dart_rust_dir, snap_dart)

        diff_found = True
        try:
            print("Re-running flutter_rust_bridge_codegen generate...")
            frb_env = dict(os.environ)
            frb_env[CARGO_TARGET_DIR_ENV] = str(root / "target" / FRB_CODEGEN_TARGET_SUBDIR)
            subprocess.run(
                [codegen_bin, "generate", "--no-deps-check"],
                cwd=root,
                env=frb_env,
                check=True,
            )

            s = frb_rs.read_text(encoding="utf-8")
            if "clippy::too_many_lines" not in s:
                s = s.replace(
                    "clippy::too_many_arguments,",
                    "clippy::too_many_arguments,\n    clippy::too_many_lines,\n    clippy::match_wildcard_for_single_variants,",
                )
            s = s.replace(
                "in_flight: var_inFlight,\n        };",
                "in_flight: var_inFlight,\n            ..Default::default()\n        };",
            )
            s = s.replace(
                "error: var_error,\n        };",
                "error: var_error,\n            spend: Default::default(),\n            budget: None,\n            result_contract: None,\n            capability_set: None,\n        };",
            )
            s = s.replace(
                "preset: var_preset,\n        };",
                "preset: var_preset,\n            last_activity_at_ms: 0,\n            is_pinned: false,\n            is_archived: false,\n            live_state: Default::default(),\n            unread_badge: Default::default(),\n            unread_turn_count: 0,\n            last_read_at_ms: 0,\n            last_message_preview: None,\n            last_read_message_id: None,\n            total_prompt_tokens: 0,\n            total_completion_tokens: 0,\n            tokens_per_second: 0,\n            ttft_ms: 0,\n        };",
            )
            s = s.replace(
                "queue_depth: var_queueDepth,\n        };",
                "queue_depth: var_queueDepth,\n            ..Default::default()\n        };",
            )
            s = s.replace(
                "active_sibling_index: var_activeSiblingIndex,\n        };",
                "active_sibling_index: var_activeSiblingIndex,\n            effective_tokens: 0,\n        };",
            )
            s = s.replace(
                "human_prompt_anchors: var_humanPromptAnchors,\n        };",
                "human_prompt_anchors: var_humanPromptAnchors,\n            total_tokens: 0,\n        };",
            )
            frb_rs.write_text(s, encoding="utf-8")

            config_dart = root / "app/lib/src/rust/api/config.dart"
            if config_dart.exists():
                cd_txt = config_dart.read_text(encoding="utf-8")
                if "export 'config/types.dart';" not in cd_txt:
                    cd_txt = cd_txt.replace(
                        "import 'config/types.dart';",
                        "import 'config/types.dart';\nexport 'config/config_wire.dart';\nexport 'config/overview.dart';\nexport 'config/types.dart';",
                    )
                    config_dart.write_text(cd_txt, encoding="utf-8")

            frb_dart = root / "app/lib/src/rust/frb_generated.dart"
            if frb_dart.exists():
                fd_txt = frb_dart.read_text(encoding="utf-8")
                if "export 'lib.dart';" not in fd_txt:
                    fd_txt = fd_txt.replace(
                        "import 'lib.dart';",
                        "import 'lib.dart';\nexport 'lib.dart';",
                    )
                    frb_dart.write_text(fd_txt, encoding="utf-8")

            # Restore custom app bridge files that have manual Dart-side implementations
            for custom_file in [
                "api/activity_controls.dart",
                "api/caps.dart",
                "api/catalogue.dart",
                "api/chat.dart",
                "api/conversation.dart",
                "api/device_bridge.dart",
                "api/diagnostics.dart",
                "api/dto.dart",
                "api/dto.freezed.dart",
                "api/embedded_server.dart",
                "api/export.dart",
                "api/keybindings.dart",
                "api/log.dart",
                "api/markdown.dart",
                "api/markdown.freezed.dart",
                "api/mirror/errors.dart",
                "api/mirror/errors.freezed.dart",
                "api/mirror/events.dart",
                "api/mirror/ids.dart",
                "api/mirror/models.dart",
                "api/mirror/models_conversation.dart",
                "api/mirror/models_session_and_stats.dart",
                "api/mirror/models_trajectory_and_turns.dart",
                "api/mirror/models.freezed.dart",
                "api/personal_assistant.dart",
                "api/scripts.dart",
                "api/scripts.freezed.dart",
                "api/scripts_wakeups.dart",
                "api/session.dart",
                "api/state_bundle.dart",
                "api/stats.dart",
                "api/storage.dart",
                "api/system.dart",
                "api/terminal.dart",
                "api/training.dart",
                "api/workspace.dart",
                "api/workspace.freezed.dart",
                "api/workspace_inspect.dart",
                "lib.dart",
            ]:
                src = snap_dart / custom_file
                dst = dart_rust_dir / custom_file
                if src.exists():
                    shutil.copy2(src, dst)

            subprocess.run(
                [
                    "cargo",
                    *resolve_toolchain_args(),
                    "fmt",
                    "-p",
                    "flm-ffi",
                    "--",
                    "crates/flm-ffi/src/frb_generated.rs",
                ],
                cwd=root,
                check=True,
            )
            dart_bin = shutil.which("dart")
            if dart_bin:
                subprocess.run(
                    [dart_bin, "format", "app/lib/src/rust/"],
                    cwd=root,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )

            diff_found = False
            diff_rs = subprocess.run(
                ["diff", "-u", str(snap_rs), str(frb_rs)],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            if diff_rs.returncode != 0:
                print("ERROR: Generated code drift detected in frb_generated.rs!")
                print(diff_rs.stdout)
                diff_found = True

            diff_dart = subprocess.run(
                ["diff", "-ru", str(snap_dart), str(dart_rust_dir)],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            if diff_dart.returncode != 0:
                print("ERROR: Generated code drift detected in app/lib/src/rust/!")
                print(diff_dart.stdout)
                diff_found = True

            if diff_found:
                return 1
        finally:
            if diff_found:
                shutil.copy2(snap_rs, frb_rs)
                if dart_rust_dir.exists():
                    shutil.rmtree(dart_rust_dir)
                shutil.copytree(snap_dart, dart_rust_dir)

    print("=== flutter_rust_bridge generated code & version check PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
