#!/usr/bin/env python3
"""Execute the full-surface L40 acceptance matrix sequentially and fail loudly on any failure (TODO L40.1)."""

from __future__ import annotations

import argparse
import dataclasses
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class CommandStep:
    """Single command invocation within an acceptance suite leg."""

    args: list[str]
    cwd_rel: str = "."


@dataclasses.dataclass(frozen=True)
class AcceptanceSuite:
    """Definition of one leg in the Track L40 Full-Surface Acceptance matrix."""

    suite_id: str
    name: str
    steps: list[CommandStep]
    quick_steps: list[CommandStep]


@dataclasses.dataclass
class SuiteResult:
    """Measured execution result for one acceptance suite leg."""

    suite_id: str
    name: str
    passed: bool
    duration_sec: float
    command_summary: str
    failure_output: str = ""


from _repo_files import resolve_flutter_binary


def build_matrix(flutter_bin: str | None) -> list[AcceptanceSuite]:
    """Construct the 9 legs of the Track L40 acceptance matrix."""
    ui_steps = [CommandStep(["python3", "scripts/check_ui_coverage.py"])]
    if flutter_bin is not None:
        ui_steps.append(CommandStep([flutter_bin, "test"], cwd_rel="app"))

    return [
        AcceptanceSuite(
            suite_id="L40.2",
            name="CLI Subcommands (run/verify/bench/inspect/get/chat/agent/serve)",
            steps=[
                CommandStep(
                    [
                        "cargo",
                        "test",
                        "-p",
                        "flm-cli",
                        "--test",
                        "test_cli_subcommands_acceptance",
                        "--",
                        "--test-threads=1",
                    ]
                )
            ],
            quick_steps=[
                CommandStep(
                    [
                        "cargo",
                        "test",
                        "-p",
                        "flm-cli",
                        "--test",
                        "test_cli_subcommands_acceptance",
                        "--",
                        "--test-threads=1",
                    ]
                )
            ],
        ),
        AcceptanceSuite(
            suite_id="L40.3",
            name="Class-S Performance Suite & Provenance (MPR)",
            steps=[
                CommandStep(
                    [
                        "cargo",
                        "test",
                        "--test",
                        "test_class_s_benchmark_acceptance",
                        "--",
                        "--test-threads=1",
                    ]
                )
            ],
            quick_steps=[
                CommandStep(
                    [
                        "cargo",
                        "test",
                        "--test",
                        "test_class_s_benchmark_acceptance",
                        "--",
                        "--test-threads=1",
                    ]
                )
            ],
        ),
        AcceptanceSuite(
            suite_id="L40.4",
            name="Flutter UI & Scenario Coverage",
            steps=ui_steps,
            quick_steps=[CommandStep(["python3", "scripts/check_ui_coverage.py"])],
        ),
        AcceptanceSuite(
            suite_id="L40.5",
            name="Android 16 KiB Alignment & E2E Harness",
            steps=[CommandStep(["python3", "scripts/validate_android_harness.py", "--e2e"])],
            quick_steps=[
                CommandStep(
                    [
                        "python3",
                        "scripts/validate_android_harness.py",
                        "--e2e",
                        "--simulate-no-adb",
                    ]
                )
            ],
        ),
        AcceptanceSuite(
            suite_id="L40.6",
            name="Browser Wasm32 Headless Chrome",
            steps=[CommandStep(["python3", "scripts/test_web.py"])],
            quick_steps=[CommandStep(["python3", "scripts/test_web.py"])],
        ),
        AcceptanceSuite(
            suite_id="L40.7",
            name="Model Downloading Range & Corrupt Digest Rejection",
            steps=[
                CommandStep(
                    [
                        "cargo",
                        "test",
                        "-p",
                        "flm-get",
                        "--test",
                        "test_download_acceptance",
                        "--",
                        "--test-threads=1",
                    ]
                )
            ],
            quick_steps=[
                CommandStep(
                    [
                        "cargo",
                        "test",
                        "-p",
                        "flm-get",
                        "--test",
                        "test_download_acceptance",
                        "--",
                        "--test-threads=1",
                    ]
                )
            ],
        ),
        AcceptanceSuite(
            suite_id="L40.8",
            name="Remote Models (OpenAI/Ollama/llama.cpp Round Trips)",
            steps=[
                CommandStep(
                    [
                        "cargo",
                        "test",
                        "-p",
                        "flm-serve",
                        "--test",
                        "test_remote_acceptance",
                        "--",
                        "--test-threads=1",
                    ]
                )
            ],
            quick_steps=[
                CommandStep(
                    [
                        "cargo",
                        "test",
                        "-p",
                        "flm-serve",
                        "--test",
                        "test_remote_acceptance",
                        "--",
                        "--test-threads=1",
                    ]
                )
            ],
        ),
        AcceptanceSuite(
            suite_id="L40.9",
            name="Agentic Security, Broker, Sandbox Escape & Anonymous Mode",
            steps=[
                CommandStep(
                    [
                        "cargo",
                        "test",
                        "-p",
                        "flm-agent",
                        "--test",
                        "test_agentic_acceptance",
                        "--",
                        "--test-threads=1",
                    ]
                )
            ],
            quick_steps=[
                CommandStep(
                    [
                        "cargo",
                        "test",
                        "-p",
                        "flm-agent",
                        "--test",
                        "test_agentic_acceptance",
                        "--",
                        "--test-threads=1",
                    ]
                )
            ],
        ),
        AcceptanceSuite(
            suite_id="L40.10",
            name="Offline Fail-Loud Behaviour",
            steps=[
                CommandStep(
                    [
                        "cargo",
                        "test",
                        "-p",
                        "flm-get",
                        "--test",
                        "test_offline_acceptance",
                        "--",
                        "--test-threads=1",
                    ]
                )
            ],
            quick_steps=[
                CommandStep(
                    [
                        "cargo",
                        "test",
                        "-p",
                        "flm-get",
                        "--test",
                        "test_offline_acceptance",
                        "--",
                        "--test-threads=1",
                    ]
                )
            ],
        ),
    ]


def format_steps(steps: list[CommandStep]) -> str:
    """Format a list of command steps into a human-readable string."""
    parts: list[str] = []
    for step in steps:
        display_args = [
            "flutter"
            if (i == 0 and (arg.endswith("/flutter") or arg.endswith("\\flutter.bat") or arg.endswith("\\flutter")))
            else arg
            for i, arg in enumerate(step.args)
        ]
        cmd_str = " ".join(display_args)
        if step.cwd_rel != ".":
            parts.append(f"(cd {step.cwd_rel} && {cmd_str})")
        else:
            parts.append(cmd_str)
    return " && ".join(parts)


def print_list_table(suites: list[AcceptanceSuite], quick: bool) -> None:
    """Print the configured acceptance suites and their commands."""
    mode_label = "QUICK MODE" if quick else "FULL MATRIX"
    print(f"=== Track L40 Full-Surface Acceptance Matrix ({mode_label}) ===")
    print(f"{'ID':<8} | {'Surface Name':<56} | {'Command'}")
    print("-" * 120)
    for suite in suites:
        active_steps = suite.quick_steps if quick else suite.steps
        print(f"{suite.suite_id:<8} | {suite.name:<56} | {format_steps(active_steps)}")
    print("-" * 120)


def run_suite(repo_root: Path, suite: AcceptanceSuite, quick: bool) -> SuiteResult:
    """Execute all steps for a single acceptance suite sequentially."""
    active_steps = suite.quick_steps if quick else suite.steps
    summary_cmd = format_steps(active_steps)
    print(f"\n>>> [{suite.suite_id}] Starting: {suite.name}")
    print(f"    Command: {summary_cmd}")

    start_time = time.monotonic()
    for step in active_steps:
        step_cwd = (repo_root / step.cwd_rel).resolve()
        exec_args = [
            sys.executable if (i == 0 and arg in ("python3", "python")) else arg
            for i, arg in enumerate(step.args)
        ]
        proc = subprocess.run(
            exec_args,
            cwd=step_cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            elapsed = time.monotonic() - start_time
            combined_out = (
                f"Command failed with exit code {proc.returncode}: {' '.join(step.args)}\n"
                f"--- STDOUT ---\n{proc.stdout}\n"
                f"--- STDERR ---\n{proc.stderr}"
            )
            print(f"!!! [{suite.suite_id}] FAILED ({elapsed:.2f}s)")
            print(combined_out)
            return SuiteResult(
                suite_id=suite.suite_id,
                name=suite.name,
                passed=False,
                duration_sec=elapsed,
                command_summary=summary_cmd,
                failure_output=combined_out,
            )

    elapsed = time.monotonic() - start_time
    print(f"✓ [{suite.suite_id}] PASSED ({elapsed:.2f}s)")
    return SuiteResult(
        suite_id=suite.suite_id,
        name=suite.name,
        passed=True,
        duration_sec=elapsed,
        command_summary=summary_cmd,
    )


def print_summary_table(results: list[SuiteResult]) -> None:
    """Print the final structured summary table for all executed acceptance suites."""
    print("\n" + "=" * 116)
    print("TRACK L40 FULL-SURFACE ACCEPTANCE SUMMARY")
    print("=" * 116)
    print(f"{'Suite':<8} | {'Status':<8} | {'Time (s)':<10} | {'Surface Description'}")
    print("-" * 116)
    total_time = 0.0
    passed_count = 0
    for res in results:
        status_str = "PASS" if res.passed else "FAIL"
        total_time += res.duration_sec
        if res.passed:
            passed_count += 1
        print(
            f"{res.suite_id:<8} | {status_str:<8} | {res.duration_sec:<10.2f} | {res.name}"
        )
    print("-" * 116)
    print(
        f"Total: {passed_count}/{len(results)} suites passed in {total_time:.2f}s."
    )
    print("=" * 116)


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Track L40 full-surface acceptance matrix (TODO L40.1)."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all L40 acceptance suites and commands without executing them.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick acceptance checks (skips heavy flutter test bundle while exercising all 9 legs).",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default=None,
        help="Comma-separated list of suite IDs to run (e.g. 'L40.3,L40.7').",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for Track L40 acceptance matrix runner."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv if argv is not None else sys.argv[1:])
    repo_root = Path(__file__).resolve().parent.parent
    flutter_bin = resolve_flutter_binary()
    suites = build_matrix(flutter_bin)

    if args.suite:
        requested = {s.strip().upper() for s in args.suite.split(",") if s.strip()}
        suites = [s for s in suites if s.suite_id.upper() in requested]
        if not suites:
            print(f"Error: no matching suites found for --suite={args.suite}", file=sys.stderr)
            return 1

    if args.list:
        print_list_table(suites, quick=args.quick)
        return 0

    results: list[SuiteResult] = []
    for suite in suites:
        res = run_suite(repo_root, suite, quick=args.quick)
        results.append(res)

    print_summary_table(results)

    if all(r.passed for r in results):
        print("\n=== ALL TRACK L40 ACCEPTANCE SUITES PASSED ===")
        return 0

    failed_ids = ", ".join(r.suite_id for r in results if not r.passed)
    print(
        f"\n!!! ACCEPTANCE MATRIX FAILED: failing suites: [{failed_ids}] !!!",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
