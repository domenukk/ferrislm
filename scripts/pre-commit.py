#!/usr/bin/env python3
import os
import sys
import subprocess

def run_cmd(cmd, cwd=None):
    result = subprocess.run(cmd, shell=True, cwd=cwd)
    if result.returncode != 0:
        return False
    return True

def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root_dir)

    print("=== Running ferrisLM pre-commit checks ===")

    # 1. Check formatting
    if not run_cmd("python3 scripts/cargo_fmt.py --check"):
        print("ERROR: Formatting check failed. Run 'python3 scripts/cargo_fmt.py' to fix.")
        sys.exit(1)

    # 2. Determine changed crates and files
    # We can try to get cached first, if empty get HEAD
    res = subprocess.run("git diff --cached --name-only", shell=True, capture_output=True, text=True)
    changed_files = res.stdout.strip()
    if not changed_files:
        res = subprocess.run("git diff --name-only HEAD", shell=True, capture_output=True, text=True)
        changed_files = res.stdout.strip()

    # Check Flutter app if app/ files were modified
    app_files = [f for f in changed_files.splitlines() if f.startswith("app/")]
    if app_files:
        print("Checking Flutter app (analysis & formatting)...")
        if not run_cmd("flutter analyze", cwd="app"):
            print("ERROR: Flutter analyze failed.")
            sys.exit(1)
        app_dart_files = [
            f[len("app/"):]
            for f in app_files
            if f.endswith(".dart") and os.path.exists(f)
        ]
        fmt_targets = " ".join(app_dart_files) if app_dart_files else "lib"
        if not run_cmd(f"dart format --output=none --set-exit-if-changed {fmt_targets}", cwd="app"):
            print("ERROR: Dart formatting check failed. Run 'just flutter-fmt' to fix.")
            sys.exit(1)

    clippy_args = []
    # If config or top-level project files changed, run on all
    workspace_triggers = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml"]
    run_all = any(f in workspace_triggers or f.startswith(".config/") or f.startswith(".github/") for f in changed_files.splitlines())

    if run_all:
        clippy_args = ["--workspace", "--all-targets", "--all-features"]
    else:
        crates = set()
        for f in changed_files.splitlines():
            if f.startswith("crates/"):
                parts = f.split("/")
                if len(parts) > 1:
                    crates.add(parts[1])
        if crates:
            for c in sorted(crates):
                clippy_args.extend(["-p", c])
            clippy_args.extend(["--all-targets", "--all-features"])
        else:
            clippy_args = ["--workspace", "--all-targets", "--all-features"]

    # Run clippy on changed crates
    cmd_str = "cargo clippy " + " ".join(clippy_args) + " -- -D warnings"
    print("Running clippy with:", " ".join(clippy_args))
    if not run_cmd(cmd_str):
        print("ERROR: Clippy check failed.")
        sys.exit(1)

    # 3. Check layering (no-GPU rule)
    if not run_cmd("python3 scripts/check_layering.py"):
        print("ERROR: Layering check failed.")
        sys.exit(1)

    # 4. Check WGSL templates and descriptor counts
    wgsl_lint = (
        "cargo run -q -p wgsl-tmpl --example lint_shaders -- "
        "crates/flm-ops/shaders crates/gpu-compute/shaders "
        "crates/gpu-compute/tests/shaders"
    )
    if not run_cmd(wgsl_lint) or not run_cmd("python3 scripts/check_descriptor_count.py"):
        print("ERROR: WGSL shader checks failed.")
        sys.exit(1)

    # 5. Check documentation and generated Dart sources integrity
    if not run_cmd("python3 scripts/check_docs.py") or not run_cmd("python3 scripts/check_generated.py"):
        print("ERROR: Documentation or generated sources check failed.")
        sys.exit(1)

    print("=== All pre-commit checks passed ===")
    sys.exit(0)

if __name__ == "__main__":
    main()
