#!/usr/bin/env python3
"""Publish ferrisLM workspace crates to crates.io step by step in topological wave order.

Designed for disk-constrained hosts: isolates verification builds inside a dedicated staging
target directory with incremental compilation and debuginfo disabled, cleans build artifacts
between crates or waves, skips versions already present on crates.io so runs are resumable,
waits out crates.io HTTP 429 rate-limit windows automatically, and waits for sparse-index
visibility before advancing to dependent waves.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from enum import Enum
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Final

sys.dont_write_bytecode = True

SCRIPTS_DIR: Final[pathlib.Path] = pathlib.Path(__file__).resolve().parent
REPO_ROOT: Final[pathlib.Path] = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from release_crates import (  # noqa: E402
    CARGO_BUILD_JOBS_ENV,
    CARGO_EXECUTABLE,
    CARGO_LOCK_FILENAME,
    DEFAULT_CARGO_BUILD_JOBS,
    audit_manifests,
    cargo_packaging_root,
    is_version_on_crates_io,
    load_workspace_graph,
    resolve_crate_versions,
)

GIB_BYTES: Final[int] = 1024 * 1024 * 1024
CARGO_TARGET_DIR_ENV: Final[str] = "CARGO_TARGET_DIR"
CARGO_INCREMENTAL_ENV: Final[str] = "CARGO_INCREMENTAL"
CARGO_PROFILE_DEV_DEBUG_ENV: Final[str] = "CARGO_PROFILE_DEV_DEBUG"
CARGO_INCREMENTAL_DISABLED: Final[str] = "0"
CARGO_DEV_DEBUG_DISABLED: Final[str] = "0"
TARGET_DIR_NAME: Final[str] = "target"
PACKAGE_DIR_NAME: Final[str] = "package"
PUBLISH_STAGING_DIR_NAME: Final[str] = "publish-staging"
DEFAULT_MIN_FREE_GIB: Final[float] = 4.0
DEFAULT_INDEX_TIMEOUT_SECONDS: Final[float] = 180.0
DEFAULT_INDEX_POLL_INTERVAL_SECONDS: Final[float] = 5.0
DEFAULT_PAUSE_SECONDS: Final[float] = 0.0
RATE_LIMIT_STATUS_MARKER: Final[str] = "429 Too Many Requests"
RATE_LIMIT_RETRY_AFTER_RE: Final[re.Pattern[str]] = re.compile(
    r"Please try again after ([A-Za-z]{3},\s+\d{1,2}\s+[A-Za-z]{3}\s+\d{4}\s+\d{2}:\d{2}:\d{2}\s+GMT)"
)
RATE_LIMIT_SAFETY_MARGIN_SECONDS: Final[float] = 5.0
DEFAULT_RATE_LIMIT_FALLBACK_SECONDS: Final[float] = 65.0
DEFAULT_MAX_RATE_LIMIT_RETRIES: Final[int] = 10
DRY_RUN_PATCH_PREFIX: Final[str] = "flm_publish_step_patch_"
EXIT_OK: Final[int] = 0
EXIT_ERROR: Final[int] = 1


class CleanMode(str, Enum):
    """When to wipe the dedicated publish staging target directory."""

    CRATE = "crate"
    WAVE = "wave"
    NONE = "none"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class PublishOptions:
    """Configuration controlling step-by-step workspace crate publishing."""

    dry_run: bool = False
    clean_mode: CleanMode = CleanMode.CRATE
    jobs: int = int(DEFAULT_CARGO_BUILD_JOBS)
    min_free_gib: float = DEFAULT_MIN_FREE_GIB
    no_verify: bool = False
    allow_dirty: bool = False
    pause_seconds: float = DEFAULT_PAUSE_SECONDS
    index_timeout_seconds: float = DEFAULT_INDEX_TIMEOUT_SECONDS
    index_poll_interval_seconds: float = DEFAULT_INDEX_POLL_INTERVAL_SECONDS
    retry_rate_limits: bool = True
    max_rate_limit_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES
    registry: str | None = None
    skip_index_check: bool = False
    wave: int | None = None
    from_wave: int | None = None
    to_wave: int | None = None
    crates: tuple[str, ...] = ()
    list_only: bool = False


@dataclass(frozen=True)
class PublishStep:
    """One selected crate publish step with its topological wave index."""

    wave_idx: int
    crate_name: str


@dataclass(frozen=True)
class PublishSummary:
    """Structured counters returned by `publish_step_by_step`."""

    version: str
    selected_count: int
    published: tuple[str, ...]
    skipped: tuple[str, ...]


def format_gib(num_bytes: int) -> str:
    """Format a byte count in GiB with two decimal places."""
    return f"{num_bytes / GIB_BYTES:.2f} GiB"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_rate_limit_retry_after(
    output: str,
    *,
    now: datetime | None = None,
) -> float | None:
    """Return seconds to sleep if Cargo output indicates a crates.io HTTP 429 rate limit."""
    match = RATE_LIMIT_RETRY_AFTER_RE.search(output)
    if match is None and RATE_LIMIT_STATUS_MARKER not in output:
        return None
    if match is None:
        return DEFAULT_RATE_LIMIT_FALLBACK_SECONDS

    retry_dt = parsedate_to_datetime(match.group(1))
    if retry_dt.tzinfo is None:
        retry_dt = retry_dt.replace(tzinfo=timezone.utc)
    current = _utc_now() if now is None else now
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    delta_seconds = (retry_dt - current).total_seconds()
    return max(0.0, delta_seconds) + RATE_LIMIT_SAFETY_MARGIN_SECONDS


def select_steps(
    waves: Sequence[Sequence[str]],
    *,
    wave: int | None = None,
    from_wave: int | None = None,
    to_wave: int | None = None,
    crates: Sequence[str] = (),
) -> list[PublishStep]:
    """Resolve CLI wave/crate filters into an ordered list of `PublishStep`s."""
    wave_count = len(waves)
    if wave_count == 0:
        raise ValueError("Workspace has no publishable crates")

    if wave is not None and (from_wave is not None or to_wave is not None or crates):
        raise ValueError("--wave cannot be combined with --from-wave, --to-wave, or --crate")
    if crates and (from_wave is not None or to_wave is not None):
        raise ValueError("--crate cannot be combined with --from-wave or --to-wave")

    if wave is not None:
        if wave < 0 or wave >= wave_count:
            raise ValueError(f"--wave {wave} out of range (0..{wave_count - 1})")
        return [PublishStep(wave_idx=wave, crate_name=name) for name in waves[wave]]

    if crates:
        crate_to_wave: dict[str, int] = {}
        for idx, wave_crates in enumerate(waves):
            for name in wave_crates:
                crate_to_wave[name] = idx
        unknown = [name for name in crates if name not in crate_to_wave]
        if unknown:
            raise ValueError(
                f"Unknown or unpublishable crate(s): {', '.join(unknown)}. "
                f"Valid crates: {', '.join(sorted(crate_to_wave))}"
            )
        requested = set(crates)
        return [
            PublishStep(wave_idx=idx, crate_name=name)
            for idx, wave_crates in enumerate(waves)
            for name in wave_crates
            if name in requested
        ]

    start = 0 if from_wave is None else from_wave
    end = (wave_count - 1) if to_wave is None else to_wave
    if start < 0 or start >= wave_count:
        raise ValueError(f"--from-wave {start} out of range (0..{wave_count - 1})")
    if end < 0 or end >= wave_count:
        raise ValueError(f"--to-wave {end} out of range (0..{wave_count - 1})")
    if start > end:
        raise ValueError(f"--from-wave {start} cannot exceed --to-wave {end}")

    return [
        PublishStep(wave_idx=idx, crate_name=name)
        for idx in range(start, end + 1)
        for name in waves[idx]
    ]


def _remove_dir_if_exists(path: pathlib.Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def _cleanup_after_crate(staging_target_dir: pathlib.Path, clean_mode: CleanMode) -> None:
    if clean_mode is CleanMode.CRATE:
        _remove_dir_if_exists(staging_target_dir)
    elif clean_mode is CleanMode.WAVE:
        _remove_dir_if_exists(staging_target_dir / PACKAGE_DIR_NAME)


def _ensure_free_disk_space(
    repo: pathlib.Path,
    staging_target_dir: pathlib.Path,
    min_free_gib: float,
    *,
    disk_usage_fn: Callable[[pathlib.Path], shutil._ntuple_diskusage] = shutil.disk_usage,
) -> int:
    """Return available bytes after ensuring free space meets `min_free_gib`."""
    free_bytes = disk_usage_fn(repo).free
    if min_free_gib <= 0.0:
        return free_bytes

    min_bytes = int(min_free_gib * GIB_BYTES)
    if free_bytes < min_bytes and staging_target_dir.exists():
        print(
            f"  [disk] free space {format_gib(free_bytes)} < {min_free_gib:.2f} GiB; "
            f"cleaning {staging_target_dir}...",
            flush=True,
        )
        _remove_dir_if_exists(staging_target_dir)
        free_bytes = disk_usage_fn(repo).free

    if free_bytes < min_bytes:
        raise RuntimeError(
            f"Insufficient free disk space before publish: {format_gib(free_bytes)} available, "
            f"need at least {min_free_gib:.2f} GiB. "
            "Run `just clean` to reclaim space, or re-run with `--no-verify` or a lower `--min-free-gb`."
        )
    return free_bytes


def _wait_for_crates_io_visibility(
    crate_names: Sequence[str],
    version: str,
    *,
    next_wave_idx: int,
    timeout_seconds: float,
    poll_interval_seconds: float,
    is_published_fn: Callable[[str, str], bool],
    sleep_fn: Callable[[float], None],
    monotonic_fn: Callable[[], float],
    crate_versions: Mapping[str, str] | None = None,
) -> None:
    """Poll crates.io sparse index until all published crates in a wave are resolvable."""
    pending = list(crate_names)
    if not pending:
        return
    deadline = monotonic_fn() + max(timeout_seconds, 0.0)
    print(
        f"  [index] waiting for wave crate(s) to appear on crates.io before wave {next_wave_idx}: "
        f"{', '.join(pending)}",
        flush=True,
    )
    while pending:
        still_pending = [
            name
            for name in pending
            if not is_published_fn(
                name,
                crate_versions.get(name, version) if crate_versions is not None else version,
            )
        ]
        if not still_pending:
            print(f"  [index] confirmed visible on crates.io: {', '.join(crate_names)}", flush=True)
            return
        remaining = deadline - monotonic_fn()
        if remaining <= 0.0:
            missing_desc = ", ".join(
                f"{name} v{crate_versions.get(name, version) if crate_versions is not None else version}"
                for name in still_pending
            )
            raise RuntimeError(
                f"Timed out after {timeout_seconds:.0f}s waiting for crates.io index visibility of "
                f"{missing_desc}. "
                f"Resume once indexed with: just publish --from-wave {next_wave_idx}"
            )
        sleep_fn(min(poll_interval_seconds, remaining))
        pending = still_pending


def _build_publish_env(
    base_env: Mapping[str, str],
    staging_target_dir: pathlib.Path,
    jobs: int,
) -> dict[str, str]:
    env = dict(base_env)
    env[CARGO_TARGET_DIR_ENV] = str(staging_target_dir)
    env[CARGO_BUILD_JOBS_ENV] = str(jobs)
    env[CARGO_INCREMENTAL_ENV] = CARGO_INCREMENTAL_DISABLED
    env[CARGO_PROFILE_DEV_DEBUG_ENV] = CARGO_DEV_DEBUG_DISABLED
    return env


def _write_prior_wave_patch_file(
    stage_dir: pathlib.Path,
    wave_idx: int,
    waves: Sequence[Sequence[str]],
    manifest_dirs: Mapping[str, pathlib.Path],
) -> pathlib.Path | None:
    if wave_idx <= 0:
        return None
    patch_lines: list[str] = []
    for prior_wave in waves[:wave_idx]:
        for name in prior_wave:
            crate_dir = manifest_dirs.get(name)
            if crate_dir is not None:
                patch_lines.append(f'{name} = {{ path = "{crate_dir.resolve().as_posix()}" }}')
    if not patch_lines:
        return None
    patch_file = stage_dir / f"wave_{wave_idx}_patch.toml"
    patch_file.write_text("[patch.crates-io]\n" + "\n".join(patch_lines) + "\n", encoding="utf-8")
    return patch_file


def _build_cargo_publish_cmd(
    crate_name: str,
    options: PublishOptions,
    *,
    patch_file: pathlib.Path | None,
) -> list[str]:
    cmd = [CARGO_EXECUTABLE, "publish", "-p", crate_name, "-j", str(options.jobs)]
    if options.registry is not None:
        cmd.extend(["--registry", options.registry])
    if options.dry_run:
        cmd.append("--dry-run")
    if options.allow_dirty or options.dry_run:
        cmd.append("--allow-dirty")
    if patch_file is not None:
        cmd.extend(["--config", str(patch_file)])
    if options.no_verify or (options.dry_run and patch_file is not None):
        cmd.append("--no-verify")
    return cmd


def _run_cargo_publish(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
) -> subprocess.CompletedProcess[str]:
    """Run `cargo publish`, streaming combined output live while capturing it for 429 analysis."""
    collected: list[str] = []
    with subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as proc:
        if proc.stdout is not None:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                collected.append(line)
        returncode = proc.wait()
    return subprocess.CompletedProcess(cmd, returncode, stdout="".join(collected), stderr="")


def _publish_single_crate_with_retries(
    repo: pathlib.Path,
    staging_target_dir: pathlib.Path,
    pkg_cwd: pathlib.Path,
    pkg_env: dict[str, str],
    *,
    crate_name: str,
    version: str,
    wave_idx: int,
    prefix: str,
    options: PublishOptions,
    patch_file: pathlib.Path | None,
    check_crates_io: bool,
    run_cmd_fn: Callable[..., subprocess.CompletedProcess[str]],
    is_published_fn: Callable[[str, str], bool],
    disk_usage_fn: Callable[[pathlib.Path], shutil._ntuple_diskusage],
    sleep_fn: Callable[[float], None],
    utc_now_fn: Callable[[], datetime],
) -> bool:
    """Publish one crate with bounded HTTP 429 backoff. Returns True if newly published."""
    max_attempts = (
        options.max_rate_limit_retries + 1
        if (options.retry_rate_limits and not options.dry_run)
        else 1
    )
    cmd = _build_cargo_publish_cmd(crate_name, options, patch_file=patch_file)

    for attempt in range(max_attempts):
        if attempt > 0 and check_crates_io and is_published_fn(crate_name, version):
            print(f"  {prefix}: became visible on crates.io — skipping retry", flush=True)
            return False

        free_before = _ensure_free_disk_space(
            repo,
            staging_target_dir,
            options.min_free_gib,
            disk_usage_fn=disk_usage_fn,
        )
        attempt_suffix = f" (retry {attempt}/{options.max_rate_limit_retries})" if attempt > 0 else ""
        print(
            f"  {prefix}: starting{attempt_suffix} (free disk: {format_gib(free_before)})",
            flush=True,
        )

        try:
            result = run_cmd_fn(cmd, cwd=str(pkg_cwd), env=pkg_env)
        finally:
            _cleanup_after_crate(staging_target_dir, options.clean_mode)

        if result.returncode == 0:
            return True

        combined_output = f"{result.stdout or ''}\n{result.stderr or ''}"
        retry_wait = (
            parse_rate_limit_retry_after(combined_output, now=utc_now_fn())
            if (options.retry_rate_limits and not options.dry_run)
            else None
        )
        if retry_wait is not None and attempt + 1 < max_attempts:
            print(
                f"  [rate-limit] {prefix} hit crates.io 429; sleeping {retry_wait:.1f}s "
                f"before retry {attempt + 1}/{options.max_rate_limit_retries}...",
                flush=True,
            )
            sleep_fn(retry_wait)
            continue

        print(
            f"ERROR: {prefix} failed (exit code {result.returncode}).\n"
            f"Resume from this wave with: just publish --from-wave {wave_idx}",
            file=sys.stderr,
            flush=True,
        )
        raise subprocess.CalledProcessError(
            result.returncode,
            cmd,
            output=result.stdout,
            stderr=result.stderr,
        )

    raise RuntimeError(f"{prefix}: exhausted retry loop unexpectedly")


def publish_step_by_step(
    repo: pathlib.Path,
    options: PublishOptions,
    *,
    run_cmd_fn: Callable[..., subprocess.CompletedProcess[str]] = _run_cargo_publish,
    is_published_fn: Callable[[str, str], bool] = is_version_on_crates_io,
    disk_usage_fn: Callable[[pathlib.Path], shutil._ntuple_diskusage] = shutil.disk_usage,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    utc_now_fn: Callable[[], datetime] = _utc_now,
) -> PublishSummary:
    """Audit workspace manifests and publish selected crates step by step."""
    if options.jobs < 1:
        raise ValueError(f"--jobs must be >= 1, got {options.jobs}")
    if options.pause_seconds < 0.0:
        raise ValueError(f"--pause-seconds must be >= 0, got {options.pause_seconds}")
    if options.index_timeout_seconds < 0.0:
        raise ValueError(
            f"--index-timeout-seconds must be >= 0, got {options.index_timeout_seconds}"
        )
    if options.index_poll_interval_seconds <= 0.0:
        raise ValueError(
            f"--index-poll-interval-seconds must be > 0, got {options.index_poll_interval_seconds}"
        )
    if options.max_rate_limit_retries < 0:
        raise ValueError(
            f"--max-rate-limit-retries must be >= 0, got {options.max_rate_limit_retries}"
        )

    version, waves, manifest_dirs = load_workspace_graph(repo)
    audit_manifests(repo, version, manifest_dirs)
    crate_versions = resolve_crate_versions(repo, version, manifest_dirs)
    steps = select_steps(
        waves,
        wave=options.wave,
        from_wave=options.from_wave,
        to_wave=options.to_wave,
        crates=options.crates,
    )

    mode_label = "DRY-RUN" if options.dry_run else "LIVE PUBLISH"
    print(
        f"=== [{mode_label}] v{version}: {len(steps)} crate(s) across "
        f"{len({step.wave_idx for step in steps})} wave(s) "
        f"(clean={options.clean_mode.value}, jobs={options.jobs}) ===",
        flush=True,
    )
    if options.list_only:
        for idx, step in enumerate(steps, start=1):
            crate_ver = crate_versions.get(step.crate_name, version)
            ver_suffix = f" (v{crate_ver})" if crate_ver != version else ""
            print(
                f"  [{idx:02d}/{len(steps):02d}] Wave {step.wave_idx:02d}: {step.crate_name}{ver_suffix}",
                flush=True,
            )
        return PublishSummary(
            version=version,
            selected_count=len(steps),
            published=(),
            skipped=(),
        )

    lock_path = repo / CARGO_LOCK_FILENAME
    orig_lock_bytes = lock_path.read_bytes() if (options.dry_run and lock_path.is_file()) else None
    check_crates_io = options.registry is None and not options.skip_index_check
    published: list[str] = []
    skipped: list[str] = []

    steps_by_wave: list[tuple[int, list[PublishStep]]] = []
    for step in steps:
        if not steps_by_wave or steps_by_wave[-1][0] != step.wave_idx:
            steps_by_wave.append((step.wave_idx, [step]))
        else:
            steps_by_wave[-1][1].append(step)

    step_cursor = 0
    total_steps = len(steps)

    with (
        cargo_packaging_root(repo) as (pkg_cwd, base_env),
        tempfile.TemporaryDirectory(prefix=DRY_RUN_PATCH_PREFIX) as patch_stage_str,
    ):
        patch_stage_dir = pathlib.Path(patch_stage_str)
        if pkg_cwd != repo and CARGO_TARGET_DIR_ENV in base_env:
            staging_target_dir = pathlib.Path(base_env[CARGO_TARGET_DIR_ENV])
        else:
            staging_target_dir = repo / TARGET_DIR_NAME / PUBLISH_STAGING_DIR_NAME
        pkg_env = _build_publish_env(base_env, staging_target_dir, options.jobs)

        try:
            for group_pos, (wave_idx, wave_steps) in enumerate(steps_by_wave):
                print(
                    f"\n--- Wave {wave_idx}/{len(waves) - 1}: "
                    f"{', '.join(s.crate_name for s in wave_steps)} ---",
                    flush=True,
                )
                patch_file = (
                    _write_prior_wave_patch_file(patch_stage_dir, wave_idx, waves, manifest_dirs)
                    if options.dry_run
                    else None
                )
                newly_published_in_wave: list[str] = []

                for step in wave_steps:
                    step_cursor += 1
                    crate_name = step.crate_name
                    crate_ver = crate_versions.get(crate_name, version)
                    prefix = f"[{step_cursor}/{total_steps}] Wave {wave_idx} {crate_name} v{crate_ver}"

                    if check_crates_io and is_published_fn(crate_name, crate_ver):
                        print(f"  {prefix}: already published on crates.io — skipping", flush=True)
                        skipped.append(crate_name)
                        continue

                    did_publish = _publish_single_crate_with_retries(
                        repo,
                        staging_target_dir,
                        pkg_cwd,
                        pkg_env,
                        crate_name=crate_name,
                        version=crate_ver,
                        wave_idx=wave_idx,
                        prefix=prefix,
                        options=options,
                        patch_file=patch_file,
                        check_crates_io=check_crates_io,
                        run_cmd_fn=run_cmd_fn,
                        is_published_fn=is_published_fn,
                        disk_usage_fn=disk_usage_fn,
                        sleep_fn=sleep_fn,
                        utc_now_fn=utc_now_fn,
                    )
                    if not did_publish:
                        skipped.append(crate_name)
                        continue

                    published.append(crate_name)
                    newly_published_in_wave.append(crate_name)
                    free_after = disk_usage_fn(repo).free
                    print(f"  {prefix}: done (free disk: {format_gib(free_after)})", flush=True)

                    if (
                        not options.dry_run
                        and options.pause_seconds > 0.0
                        and step_cursor < total_steps
                    ):
                        print(
                            f"  [pause] sleeping {options.pause_seconds:.1f}s before next crate...",
                            flush=True,
                        )
                        sleep_fn(options.pause_seconds)

                if options.clean_mode is CleanMode.WAVE:
                    _remove_dir_if_exists(staging_target_dir)

                has_next_wave = group_pos + 1 < len(steps_by_wave)
                if (
                    not options.dry_run
                    and check_crates_io
                    and has_next_wave
                    and newly_published_in_wave
                ):
                    next_wave_idx = steps_by_wave[group_pos + 1][0]
                    _wait_for_crates_io_visibility(
                        newly_published_in_wave,
                        version,
                        next_wave_idx=next_wave_idx,
                        timeout_seconds=options.index_timeout_seconds,
                        poll_interval_seconds=options.index_poll_interval_seconds,
                        is_published_fn=is_published_fn,
                        sleep_fn=sleep_fn,
                        monotonic_fn=monotonic_fn,
                        crate_versions=crate_versions,
                    )
        finally:
            if options.clean_mode is not CleanMode.NONE:
                _remove_dir_if_exists(staging_target_dir)
            if orig_lock_bytes is not None and lock_path.is_file():
                if lock_path.read_bytes() != orig_lock_bytes:
                    lock_path.write_bytes(orig_lock_bytes)

    print(
        f"\n=== [{mode_label}] complete for v{version}: "
        f"{len(published)} published, {len(skipped)} skipped ===",
        flush=True,
    )
    return PublishSummary(
        version=version,
        selected_count=total_steps,
        published=tuple(published),
        skipped=tuple(skipped),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for `scripts/publish_crates.py`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run `cargo publish --dry-run` step by step without uploading.",
    )
    parser.add_argument(
        "--list",
        dest="list_only",
        action="store_true",
        help="Print the ordered step-by-step publish list and exit without invoking cargo publish.",
    )
    parser.add_argument(
        "--wave",
        type=int,
        default=None,
        help="Publish only a single topological wave index (0-based).",
    )
    parser.add_argument(
        "--from-wave",
        type=int,
        default=None,
        help="Start publishing at this topological wave index (0-based).",
    )
    parser.add_argument(
        "--to-wave",
        type=int,
        default=None,
        help="Stop publishing after this topological wave index (0-based, inclusive).",
    )
    parser.add_argument(
        "--crate",
        dest="crates",
        action="append",
        default=[],
        help="Publish only the specified crate(s) in topological order (repeatable).",
    )
    parser.add_argument(
        "--clean",
        dest="clean_mode",
        type=CleanMode,
        choices=tuple(CleanMode),
        default=CleanMode.CRATE,
        help=(
            "When to wipe target/publish-staging: 'crate' after every crate (default, lowest disk), "
            "'wave' after each wave (deletes target/publish-staging/package after each crate), "
            "or 'none' to preserve staging artifacts."
        ),
    )
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=int(DEFAULT_CARGO_BUILD_JOBS),
        help=f"Bounded Cargo build jobs (default: {DEFAULT_CARGO_BUILD_JOBS}).",
    )
    parser.add_argument(
        "--min-free-gb",
        dest="min_free_gib",
        type=float,
        default=DEFAULT_MIN_FREE_GIB,
        help=(
            f"Minimum free disk space in GiB required before each crate "
            f"(default: {DEFAULT_MIN_FREE_GIB:.1f}; 0 disables check)."
        ),
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Pass --no-verify to cargo publish (minimal disk usage when already verified via `just release-check`).",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Pass --allow-dirty to cargo publish.",
    )
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=DEFAULT_PAUSE_SECONDS,
        help="Optional pause in seconds between live publishes (useful for crates.io rate limits).",
    )
    parser.add_argument(
        "--index-timeout-seconds",
        type=float,
        default=DEFAULT_INDEX_TIMEOUT_SECONDS,
        help=(
            f"Max seconds to wait for crates.io sparse-index visibility between waves "
            f"(default: {DEFAULT_INDEX_TIMEOUT_SECONDS:.0f})."
        ),
    )
    parser.add_argument(
        "--no-retry-rate-limits",
        dest="retry_rate_limits",
        action="store_false",
        default=True,
        help="Fail immediately on crates.io HTTP 429 rate limits instead of sleeping and retrying.",
    )
    parser.add_argument(
        "--max-rate-limit-retries",
        type=int,
        default=DEFAULT_MAX_RATE_LIMIT_RETRIES,
        help=(
            f"Maximum HTTP 429 rate-limit retries per crate "
            f"(default: {DEFAULT_MAX_RATE_LIMIT_RETRIES})."
        ),
    )
    parser.add_argument(
        "--registry",
        type=str,
        default=None,
        help="Optional alternative Cargo registry name (passed through via --registry).",
    )
    parser.add_argument(
        "--skip-index-check",
        action="store_true",
        help="Skip querying index.crates.io before/after publishing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    options = PublishOptions(
        dry_run=args.dry_run,
        clean_mode=args.clean_mode,
        jobs=args.jobs,
        min_free_gib=args.min_free_gib,
        no_verify=args.no_verify,
        allow_dirty=args.allow_dirty,
        pause_seconds=args.pause_seconds,
        index_timeout_seconds=args.index_timeout_seconds,
        retry_rate_limits=args.retry_rate_limits,
        max_rate_limit_retries=args.max_rate_limit_retries,
        registry=args.registry,
        skip_index_check=args.skip_index_check,
        wave=args.wave,
        from_wave=args.from_wave,
        to_wave=args.to_wave,
        crates=tuple(args.crates),
        list_only=args.list_only,
    )
    try:
        publish_step_by_step(REPO_ROOT, options)
    except (RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
