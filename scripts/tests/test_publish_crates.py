#!/usr/bin/env python3
"""Unit tests for `scripts/publish_crates.py` and the `just publish` recipe."""

from __future__ import annotations

from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import publish_crates as pc  # noqa: E402
import release_crates as rc  # noqa: E402

DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])

EXPECTED_VERSION = "0.2.2"
GIB = pc.GIB_BYTES
PLENTY_DISK = DiskUsage(total=100 * GIB, used=50 * GIB, free=50 * GIB)
LOW_DISK = DiskUsage(total=100 * GIB, used=98 * GIB, free=2 * GIB)
RECOVERED_DISK = DiskUsage(total=100 * GIB, used=90 * GIB, free=10 * GIB)
TEST_WAVES: list[list[str]] = [["leaf-a", "leaf-b"], ["mid-c"], ["top-d"]]
FIXED_NOW = datetime(2026, 12, 1, 23, 20, 0, tzinfo=timezone.utc)
SAMPLE_429_OUTPUT = (
    "error: failed to publish flm-config v0.2.0 to registry at https://crates.io\n"
    "Caused by:\n"
    "  the remote server responded with an error (status 429 Too Many Requests): "
    "You have published too many new crates in a short period of time. "
    "Please try again after Tue, 01 Dec 2026 23:24:43 GMT and see https://crates.io/docs/rate-limits\n"
)


def _make_manifest_dirs(repo: Path) -> dict[str, Path]:
    dirs: dict[str, Path] = {}
    for wave in TEST_WAVES:
        for name in wave:
            cdir = repo / "crates" / name
            cdir.mkdir(parents=True, exist_ok=True)
            dirs[name] = cdir
    return dirs


class TestPublishCrates(unittest.TestCase):
    def test_parse_rate_limit_retry_after_handles_rfc2822_fallback_and_non_429(self) -> None:
        wait = pc.parse_rate_limit_retry_after(SAMPLE_429_OUTPUT, now=FIXED_NOW)
        self.assertEqual(wait, 283.0 + pc.RATE_LIMIT_SAFETY_MARGIN_SECONDS)

        past_wait = pc.parse_rate_limit_retry_after(
            SAMPLE_429_OUTPUT,
            now=datetime(2026, 12, 1, 23, 30, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(past_wait, pc.RATE_LIMIT_SAFETY_MARGIN_SECONDS)

        fallback = pc.parse_rate_limit_retry_after(
            "status 429 Too Many Requests without date",
            now=FIXED_NOW,
        )
        self.assertEqual(fallback, pc.DEFAULT_RATE_LIMIT_FALLBACK_SECONDS)

        self.assertIsNone(pc.parse_rate_limit_retry_after("error[E0308]: mismatched types", now=FIXED_NOW))

    def test_select_steps_filters_waves_ranges_and_crates(self) -> None:
        all_steps = pc.select_steps(TEST_WAVES)
        self.assertEqual(
            [(s.wave_idx, s.crate_name) for s in all_steps],
            [(0, "leaf-a"), (0, "leaf-b"), (1, "mid-c"), (2, "top-d")],
        )

        wave0 = pc.select_steps(TEST_WAVES, wave=0)
        self.assertEqual([(s.wave_idx, s.crate_name) for s in wave0], [(0, "leaf-a"), (0, "leaf-b")])

        ranged = pc.select_steps(TEST_WAVES, from_wave=1, to_wave=2)
        self.assertEqual([(s.wave_idx, s.crate_name) for s in ranged], [(1, "mid-c"), (2, "top-d")])

        # Explicitly listed crates preserve topological wave order even if supplied reversed.
        picked = pc.select_steps(TEST_WAVES, crates=("top-d", "leaf-b"))
        self.assertEqual([(s.wave_idx, s.crate_name) for s in picked], [(0, "leaf-b"), (2, "top-d")])

    def test_select_steps_rejects_invalid_and_conflicting_filters(self) -> None:
        with self.assertRaisesRegex(ValueError, "--wave cannot be combined"):
            pc.select_steps(TEST_WAVES, wave=0, from_wave=1)
        with self.assertRaisesRegex(ValueError, "--crate cannot be combined"):
            pc.select_steps(TEST_WAVES, from_wave=0, crates=("leaf-a",))
        with self.assertRaisesRegex(ValueError, "--wave 5 out of range"):
            pc.select_steps(TEST_WAVES, wave=5)
        with self.assertRaisesRegex(ValueError, "cannot exceed --to-wave"):
            pc.select_steps(TEST_WAVES, from_wave=2, to_wave=1)
        with self.assertRaisesRegex(ValueError, "Unknown or unpublishable crate"):
            pc.select_steps(TEST_WAVES, crates=("nonexistent-crate",))

    def test_publish_step_by_step_cleans_staging_after_every_crate_and_waits_for_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            manifest_dirs = _make_manifest_dirs(tmp_path)
            staging_dir = tmp_path / "target" / "publish-staging"
            published_on_index: set[str] = {"leaf-a"}
            index_polls: dict[str, int] = {}
            recorded_cmds: list[tuple[list[str], dict[str, str]]] = []
            slept: list[float] = []
            now = [0.0]

            def fake_is_published(name: str, version: str) -> bool:
                self.assertEqual(version, EXPECTED_VERSION)
                if name in published_on_index:
                    return True
                count = index_polls.get(name, 0) + 1
                index_polls[name] = count
                # Poll 1: pre-publish check (False). Poll 2: first post-publish check (False -> sleep).
                # Poll 3: second post-publish check (True -> confirmed visible).
                if count >= 3:
                    published_on_index.add(name)
                    return True
                return False

            def fake_run(
                cmd: list[str],
                *,
                cwd: str,
                env: dict[str, str],
            ) -> subprocess.CompletedProcess[str]:
                self.assertEqual(cwd, str(tmp_path))
                self.assertEqual(env[pc.CARGO_TARGET_DIR_ENV], str(staging_dir))
                self.assertEqual(env[pc.CARGO_INCREMENTAL_ENV], "0")
                self.assertEqual(env[pc.CARGO_PROFILE_DEV_DEBUG_ENV], "0")
                self.assertEqual(env[pc.CARGO_BUILD_JOBS_ENV], "2")
                # Prior crate's staging directory must have been cleaned before this crate runs.
                self.assertFalse(staging_dir.exists())
                (staging_dir / "debug").mkdir(parents=True)
                (staging_dir / "package").mkdir(parents=True)
                (staging_dir / "debug" / "artifact.bin").write_bytes(b"payload")
                recorded_cmds.append((list(cmd), dict(env)))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            def fake_sleep(seconds: float) -> None:
                slept.append(seconds)
                now[0] += seconds

            with (
                mock.patch.object(
                    pc,
                    "load_workspace_graph",
                    return_value=(EXPECTED_VERSION, TEST_WAVES, manifest_dirs),
                ),
                mock.patch.object(pc, "audit_manifests", return_value=None),
            ):
                summary = pc.publish_step_by_step(
                    tmp_path,
                    pc.PublishOptions(
                        dry_run=False,
                        clean_mode=pc.CleanMode.CRATE,
                        jobs=2,
                        index_timeout_seconds=30.0,
                        index_poll_interval_seconds=2.0,
                    ),
                    run_cmd_fn=fake_run,
                    is_published_fn=fake_is_published,
                    disk_usage_fn=lambda _p: PLENTY_DISK,
                    sleep_fn=fake_sleep,
                    monotonic_fn=lambda: now[0],
                )

            self.assertFalse(staging_dir.exists())
            self.assertEqual(summary.version, EXPECTED_VERSION)
            self.assertEqual(summary.skipped, ("leaf-a",))
            self.assertEqual(summary.published, ("leaf-b", "mid-c", "top-d"))
            self.assertEqual([cmd[3] for cmd, _ in recorded_cmds], ["leaf-b", "mid-c", "top-d"])
            for cmd, _ in recorded_cmds:
                self.assertNotIn("--dry-run", cmd)
                self.assertNotIn("--allow-dirty", cmd)
                self.assertNotIn("--config", cmd)
            # Index visibility poll ran between Wave 0->1 and Wave 1->2.
            self.assertGreaterEqual(len(slept), 1)

    def test_publish_retries_429_after_cleaning_staging_and_fails_fast_on_non_429(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            manifest_dirs = _make_manifest_dirs(tmp_path)
            staging_dir = tmp_path / "target" / "publish-staging"
            attempts = [0]
            slept: list[tuple[float, bool]] = []

            def fake_run_429_then_ok(
                cmd: list[str],
                *,
                cwd: str,
                env: dict[str, str],
            ) -> subprocess.CompletedProcess[str]:
                _ = (cwd, env)
                attempts[0] += 1
                (staging_dir / "debug").mkdir(parents=True, exist_ok=True)
                (staging_dir / "debug" / "tmp.o").write_bytes(b"obj")
                if attempts[0] == 1:
                    return subprocess.CompletedProcess(cmd, 101, stdout=SAMPLE_429_OUTPUT, stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="Published\n", stderr="")

            def fake_sleep(seconds: float) -> None:
                # Staging must already be wiped before sleeping out the rate-limit window.
                slept.append((seconds, staging_dir.exists()))

            with (
                mock.patch.object(
                    pc,
                    "load_workspace_graph",
                    return_value=(EXPECTED_VERSION, TEST_WAVES, manifest_dirs),
                ),
                mock.patch.object(pc, "audit_manifests", return_value=None),
            ):
                summary = pc.publish_step_by_step(
                    tmp_path,
                    pc.PublishOptions(crates=("leaf-a",), skip_index_check=True),
                    run_cmd_fn=fake_run_429_then_ok,
                    disk_usage_fn=lambda _p: PLENTY_DISK,
                    sleep_fn=fake_sleep,
                    utc_now_fn=lambda: FIXED_NOW,
                )

            self.assertEqual(attempts[0], 2)
            self.assertEqual(summary.published, ("leaf-a",))
            self.assertEqual(slept, [(283.0 + pc.RATE_LIMIT_SAFETY_MARGIN_SECONDS, False)])

            # Non-429 errors must NOT retry or sleep.
            non_429_calls = [0]
            non_429_sleeps: list[float] = []

            def fake_run_compile_error(
                cmd: list[str],
                *,
                cwd: str,
                env: dict[str, str],
            ) -> subprocess.CompletedProcess[str]:
                _ = (cwd, env)
                non_429_calls[0] += 1
                return subprocess.CompletedProcess(cmd, 101, stdout="error: could not compile", stderr="")

            with (
                mock.patch.object(
                    pc,
                    "load_workspace_graph",
                    return_value=(EXPECTED_VERSION, TEST_WAVES, manifest_dirs),
                ),
                mock.patch.object(pc, "audit_manifests", return_value=None),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                pc.publish_step_by_step(
                    tmp_path,
                    pc.PublishOptions(crates=("leaf-a",), skip_index_check=True),
                    run_cmd_fn=fake_run_compile_error,
                    disk_usage_fn=lambda _p: PLENTY_DISK,
                    sleep_fn=non_429_sleeps.append,
                    utc_now_fn=lambda: FIXED_NOW,
                )

            self.assertEqual(non_429_calls[0], 1)
            self.assertEqual(non_429_sleeps, [])

    def test_publish_wave_clean_mode_keeps_debug_within_wave_and_wipes_at_wave_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            manifest_dirs = _make_manifest_dirs(tmp_path)
            staging_dir = tmp_path / "target" / "publish-staging"
            debug_marker = staging_dir / "debug" / "shared.rlib"
            pkg_marker = staging_dir / "package" / "unpacked.txt"
            observed_state: list[tuple[str, bool, bool]] = []

            def fake_run(
                cmd: list[str],
                *,
                cwd: str,
                env: dict[str, str],
            ) -> subprocess.CompletedProcess[str]:
                _ = (cwd, env)
                crate_name = cmd[3]
                observed_state.append((crate_name, debug_marker.exists(), pkg_marker.exists()))
                debug_marker.parent.mkdir(parents=True, exist_ok=True)
                debug_marker.write_bytes(b"rlib")
                pkg_marker.parent.mkdir(parents=True, exist_ok=True)
                pkg_marker.write_text("pkg", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                mock.patch.object(
                    pc,
                    "load_workspace_graph",
                    return_value=(EXPECTED_VERSION, TEST_WAVES, manifest_dirs),
                ),
                mock.patch.object(pc, "audit_manifests", return_value=None),
            ):
                pc.publish_step_by_step(
                    tmp_path,
                    pc.PublishOptions(
                        dry_run=False,
                        clean_mode=pc.CleanMode.WAVE,
                        skip_index_check=True,
                    ),
                    run_cmd_fn=fake_run,
                    disk_usage_fn=lambda _p: PLENTY_DISK,
                )

            self.assertEqual(
                observed_state,
                [
                    ("leaf-a", False, False),
                    # Second crate in Wave 0 reuses debug cache, but crate 1's package/ dir was deleted.
                    ("leaf-b", True, False),
                    # Wave 1 starts with a clean staging directory after Wave 0 wipe.
                    ("mid-c", False, False),
                    # Wave 2 starts clean after Wave 1 wipe.
                    ("top-d", False, False),
                ],
            )
            self.assertFalse(staging_dir.exists())

    def test_publish_dry_run_patches_prior_waves_and_restores_cargo_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            manifest_dirs = _make_manifest_dirs(tmp_path)
            lock_path = tmp_path / "Cargo.lock"
            orig_lock = "# pristine lockfile\n"
            lock_path.write_text(orig_lock, encoding="utf-8")
            recorded: list[tuple[list[str], str | None]] = []

            def fake_run(
                cmd: list[str],
                *,
                cwd: str,
                env: dict[str, str],
            ) -> subprocess.CompletedProcess[str]:
                _ = (cwd, env)
                patch_contents = None
                if "--config" in cmd:
                    patch_path = Path(cmd[cmd.index("--config") + 1])
                    patch_contents = patch_path.read_text(encoding="utf-8")
                    lock_path.write_text(orig_lock + "# dirty\n", encoding="utf-8")
                recorded.append((list(cmd), patch_contents))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                mock.patch.object(
                    pc,
                    "load_workspace_graph",
                    return_value=(EXPECTED_VERSION, TEST_WAVES, manifest_dirs),
                ),
                mock.patch.object(pc, "audit_manifests", return_value=None),
            ):
                summary = pc.publish_step_by_step(
                    tmp_path,
                    pc.PublishOptions(dry_run=True, wave=1),
                    run_cmd_fn=fake_run,
                    is_published_fn=lambda _name, _ver: False,
                    disk_usage_fn=lambda _p: PLENTY_DISK,
                )

            self.assertEqual(summary.published, ("mid-c",))
            self.assertEqual(lock_path.read_text(encoding="utf-8"), orig_lock)
            self.assertEqual(len(recorded), 1)
            cmd, patch_txt = recorded[0]
            self.assertIn("--dry-run", cmd)
            self.assertIn("--allow-dirty", cmd)
            self.assertIn("--no-verify", cmd)
            self.assertIsNotNone(patch_txt)
            assert patch_txt is not None
            self.assertIn(
                f'leaf-a = {{ path = "{manifest_dirs["leaf-a"].resolve().as_posix()}" }}',
                patch_txt,
            )
            self.assertIn(
                f'leaf-b = {{ path = "{manifest_dirs["leaf-b"].resolve().as_posix()}" }}',
                patch_txt,
            )

    def test_low_disk_space_cleans_staging_first_and_fails_early_when_still_insufficient(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            staging_dir = tmp_path / "target" / "publish-staging"
            staging_dir.mkdir(parents=True)
            (staging_dir / "huge.bin").write_bytes(b"data")

            # Case 1: cleaning staging reclaims enough disk space -> succeeds.
            readings = iter([LOW_DISK, RECOVERED_DISK])
            free_after = pc._ensure_free_disk_space(
                tmp_path,
                staging_dir,
                4.0,
                disk_usage_fn=lambda _p: next(readings),
            )
            self.assertEqual(free_after, RECOVERED_DISK.free)
            self.assertFalse(staging_dir.exists())

            # Case 2: disk remains below threshold even with no staging dir -> raises actionable error.
            with self.assertRaisesRegex(RuntimeError, "Insufficient free disk space"):
                pc._ensure_free_disk_space(
                    tmp_path,
                    staging_dir,
                    4.0,
                    disk_usage_fn=lambda _p: LOW_DISK,
                )

    def test_publish_step_by_step_respects_per_crate_patch_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            manifest_dirs = _make_manifest_dirs(tmp_path)
            (tmp_path / "Cargo.toml").write_text(
                '[workspace]\nmembers = ["crates/leaf-a", "crates/leaf-b", "crates/mid-c", "crates/top-d"]\n'
                '[workspace.package]\nversion = "0.2.0"\n',
                encoding="utf-8",
            )
            for name, ver in (
                ("leaf-a", "0.2.0"),
                ("leaf-b", "0.2.0"),
                ("mid-c", "0.2.1"),
                ("top-d", "0.2.0"),
            ):
                (manifest_dirs[name] / "Cargo.toml").write_text(
                    f'[package]\nname = "{name}"\nversion = "{ver}"\n',
                    encoding="utf-8",
                )

            published_index: set[tuple[str, str]] = {
                ("leaf-a", "0.2.0"),
                ("mid-c", "0.2.0"),
                ("top-d", "0.2.0"),
            }
            queried: list[tuple[str, str]] = []
            ran: list[str] = []

            def fake_is_published(name: str, version: str) -> bool:
                queried.append((name, version))
                return (name, version) in published_index

            def fake_run(
                cmd: list[str],
                *,
                cwd: str,
                env: dict[str, str],
            ) -> subprocess.CompletedProcess[str]:
                _ = (cwd, env)
                crate_name = cmd[3]
                ran.append(crate_name)
                ver = "0.2.1" if crate_name == "mid-c" else "0.2.0"
                published_index.add((crate_name, ver))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                mock.patch.object(
                    pc,
                    "load_workspace_graph",
                    return_value=(EXPECTED_VERSION, TEST_WAVES, manifest_dirs),
                ),
                mock.patch.object(pc, "audit_manifests", return_value=None),
            ):
                summary = pc.publish_step_by_step(
                    tmp_path,
                    pc.PublishOptions(dry_run=False, index_poll_interval_seconds=1.0),
                    run_cmd_fn=fake_run,
                    is_published_fn=fake_is_published,
                    disk_usage_fn=lambda _p: PLENTY_DISK,
                    sleep_fn=lambda _s: None,
                    monotonic_fn=lambda: 0.0,
                )

            self.assertEqual(summary.published, ("leaf-b", "mid-c"))
            self.assertEqual(summary.skipped, ("leaf-a", "top-d"))
            self.assertEqual(ran, ["leaf-b", "mid-c"])
            self.assertIn(("mid-c", "0.2.1"), queried)

    def test_real_workspace_list_matches_release_crates_waves(self) -> None:
        expected_version, expected_waves, _ = rc.load_workspace_graph(REPO_ROOT)
        expected_total = sum(len(w) for w in expected_waves)

        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "publish_crates.py"), "--list"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn(f"v{expected_version}", proc.stdout)
        step_lines = [line for line in proc.stdout.splitlines() if line.strip().startswith("[")]
        self.assertEqual(len(step_lines), expected_total)

    def test_justfile_exposes_publish_recipe_delegating_to_publish_crates(self) -> None:
        justfile_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
        self.assertIn('publish *args="":', justfile_text)
        self.assertIn("scripts/publish_crates.py", justfile_text)

    def test_cli_help_lists_clean_modes(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "publish_crates.py"), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("{crate,wave,none}", proc.stdout)
        self.assertIn("--from-wave", proc.stdout)
        self.assertIn("--min-free-gb", proc.stdout)
        self.assertIn("--no-retry-rate-limits", proc.stdout)


if __name__ == "__main__":
    unittest.main()
