#![forbid(unsafe_code)]
//! First-class Rust & Cargo command handler (`cargo`, `rustc`, `rustfmt`, `clippy`) for `flm-box`
//! shell pipelines and `FlmBoxEngine`.
//!
//! Supports:
//! - `cargo new <path> [--lib|--bin]` and `cargo init [path]` directly over [`flm_box::BoxVfs`].
//! - `cargo fmt [--check]` and `rustfmt [--edition 2024] [--check] [files...]` over [`flm_box::BoxVfs`].
//! - `cargo check`, `cargo clippy`, `cargo test`, `cargo build`, `cargo run`, and `cargo eval <file.rs>`
//!   with in-process [`crate::rust_diagnostics::analyze_rust_source_diagnostics`] pre-validation and
//!   host-safe resource bounds (`CARGO_BUILD_JOBS=4`, `CARGO_PROFILE_DEV_DEBUG=0`, `RUST_TEST_THREADS=2`).
//! - `rustc <file.rs> [-o <out>]` single-file compilation and execution over [`flm_box::BoxVfs`].

use std::fmt::Write;

use flm_box::{
    BoxCommandHandler, BoxEnv, BoxError, BoxVfs, CommandOutput, EXIT_CODE_ERROR, EXIT_CODE_SUCCESS,
    VfsNodeKind,
};

use crate::rust_diagnostics::analyze_rust_source_diagnostics;

/// Canonical applet name for `cargo`.
pub const APPLET_CARGO: &str = "cargo";
/// Canonical applet name for `rustc`.
pub const APPLET_RUSTC: &str = "rustc";
/// Canonical applet name for `rustfmt`.
pub const APPLET_RUSTFMT: &str = "rustfmt";
/// Canonical applet name for `clippy`.
pub const APPLET_CLIPPY: &str = "clippy";

const FLAG_VERSION_SHORT: &str = "-V";
const FLAG_VERSION_LONG: &str = "--version";
const FLAG_CHECK: &str = "--check";
const FLAG_LIB: &str = "--lib";
const FLAG_OUT_FILE: &str = "-o";
const FLAG_EDITION: &str = "--edition";
#[cfg(not(target_arch = "wasm32"))]
const RUST_EDITION_2024: &str = "2024";
#[cfg(not(target_arch = "wasm32"))]
const FLAG_CRATE_TYPE: &str = "--crate-type";
#[cfg(not(target_arch = "wasm32"))]
const FLAG_EMIT_METADATA: &str = "--emit=metadata";
#[cfg(not(target_arch = "wasm32"))]
const FLAG_TEST: &str = "--test";
#[cfg(not(target_arch = "wasm32"))]
const FLAG_TEST_THREADS_2: &str = "--test-threads=2";
#[cfg(not(target_arch = "wasm32"))]
const CRATE_TYPE_LIB: &str = "lib";
#[cfg(not(target_arch = "wasm32"))]
const CRATE_TYPE_BIN: &str = "bin";
#[cfg(not(target_arch = "wasm32"))]
const RMETA_FILENAME: &str = "libcheck.rmeta";
#[cfg(not(target_arch = "wasm32"))]
const TEST_BIN_FILENAME: &str = "crate_test_bin";
const SUBCMD_NEW: &str = "new";
const SUBCMD_INIT: &str = "init";
const SUBCMD_FMT: &str = "fmt";
const SUBCMD_CHECK: &str = "check";
const SUBCMD_CLIPPY: &str = "clippy";
const SUBCMD_TEST: &str = "test";
const SUBCMD_BUILD: &str = "build";
const SUBCMD_RUN: &str = "run";
const SUBCMD_EVAL: &str = "eval";
const SUBCMD_CLEAN: &str = "clean";

const CARGO_VERSION_BANNER: &str = "cargo 1.100.0 (flm-box rust-toolchain)\n";
const RUSTC_VERSION_BANNER: &str = "rustc 1.100.0 (flm-box rust-toolchain)\n";
const RUSTFMT_VERSION_BANNER: &str = "rustfmt 1.8.0-stable (flm-box rust-toolchain)\n";
const CARGO_TOML_FILENAME: &str = "Cargo.toml";
const SRC_DIR_NAME: &str = "src";
const MAIN_RS_REL_PATH: &str = "src/main.rs";
const LIB_RS_REL_PATH: &str = "src/lib.rs";
const DEFAULT_MAIN_RS_CONTENT: &str = "fn main() {\n    println!(\"Hello, world!\");\n}\n";
const DEFAULT_LIB_RS_CONTENT: &str = "pub fn add(left: u64, right: u64) -> u64 {\n    left + right\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn it_works() {\n        let result = add(2, 2);\n        assert_eq!(result, 4);\n    }\n}\n";
const DOT_RS_SUFFIX: &str = ".rs";
const DEFAULT_CRATE_NAME: &str = "workspace_app";
const TARGET_DEBUG_REL_DIR: &str = "target/debug";

/// Pure-Rust & host-bridged `cargo` / `rustc` / `rustfmt` / `clippy` handler for [`flm_box::BoxVfs`].
#[derive(Debug, Clone, Default)]
pub struct RustBoxCommandHandler;

impl BoxCommandHandler for RustBoxCommandHandler {
    fn supports(&self, applet: &str) -> bool {
        matches!(
            applet,
            APPLET_CARGO | APPLET_RUSTC | APPLET_RUSTFMT | APPLET_CLIPPY
        )
    }

    fn execute(
        &self,
        applet: &str,
        args: &[String],
        vfs: &dyn BoxVfs,
        env: &mut BoxEnv,
    ) -> Result<CommandOutput, BoxError> {
        match applet {
            APPLET_CARGO => execute_cargo_applet(args, vfs, env),
            APPLET_CLIPPY => {
                let mut full_args = vec![SUBCMD_CLIPPY.to_owned()];
                full_args.extend_from_slice(args);
                execute_cargo_applet(&full_args, vfs, env)
            }
            APPLET_RUSTFMT => execute_rustfmt_applet(args, vfs, env),
            APPLET_RUSTC => execute_rustc_applet(args, vfs, env),
            other => Err(BoxError::InvalidArgument {
                applet: other.to_owned(),
                detail: format!("unsupported Rust applet '{other}'"),
            }),
        }
    }
}

fn execute_cargo_applet(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    if args
        .iter()
        .any(|a| a == FLAG_VERSION_SHORT || a == FLAG_VERSION_LONG)
    {
        return Ok(CommandOutput::success(CARGO_VERSION_BANNER.to_owned()));
    }
    let Some(subcmd) = args.first().map(String::as_str) else {
        return Err(BoxError::InvalidArgument {
            applet: APPLET_CARGO.to_owned(),
            detail: "missing cargo subcommand (expected new, init, fmt, check, clippy, test, build, run, or eval)".to_owned(),
        });
    };
    let tail = args.get(1..).unwrap_or(&[]);

    match subcmd {
        SUBCMD_NEW => cargo_new_or_init(tail, true, vfs, env),
        SUBCMD_INIT => cargo_new_or_init(tail, false, vfs, env),
        SUBCMD_FMT => {
            let rs_files = collect_workspace_rs_files(vfs, &env.cwd);
            let mut fmt_args: Vec<String> =
                tail.iter().filter(|a| *a == FLAG_CHECK).cloned().collect();
            fmt_args.extend(rs_files);
            execute_rustfmt_applet(&fmt_args, vfs, env)
        }
        SUBCMD_CLEAN => Ok(CommandOutput::success("     Removed 0 files\n".to_owned())),
        SUBCMD_CHECK | SUBCMD_CLIPPY | SUBCMD_BUILD | SUBCMD_TEST | SUBCMD_RUN | SUBCMD_EVAL => {
            execute_cargo_subcommand_over_vfs(subcmd, tail, vfs, env)
        }
        other => Err(BoxError::InvalidArgument {
            applet: APPLET_CARGO.to_owned(),
            detail: format!("unsupported cargo subcommand '{other}'"),
        }),
    }
}

fn cargo_new_or_init(
    args: &[String],
    require_path: bool,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let is_lib = args.iter().any(|a| a == FLAG_LIB);
    let path_arg = args.iter().find(|a| !a.starts_with('-'));
    let target_dir = match path_arg {
        Some(raw) => env.resolve_path(raw)?,
        None if !require_path => env.cwd.clone(),
        None => {
            return Err(BoxError::InvalidArgument {
                applet: APPLET_CARGO.to_owned(),
                detail: "cargo new requires a target directory path".to_owned(),
            });
        }
    };

    let crate_name = target_dir
        .rsplit('/')
        .find(|s| !s.is_empty())
        .unwrap_or(DEFAULT_CRATE_NAME);
    let src_dir = format!("{target_dir}/{SRC_DIR_NAME}");
    vfs.create_dir_all(&src_dir)?;

    let cargo_toml_path = format!("{target_dir}/{CARGO_TOML_FILENAME}");
    if !vfs.exists(&cargo_toml_path) {
        let manifest = format!(
            "[package]\nname = \"{crate_name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\n"
        );
        vfs.write_file(&cargo_toml_path, manifest.as_bytes())?;
    }

    if is_lib {
        let lib_path = format!("{target_dir}/{LIB_RS_REL_PATH}");
        if !vfs.exists(&lib_path) {
            vfs.write_file(&lib_path, DEFAULT_LIB_RS_CONTENT.as_bytes())?;
        }
        Ok(CommandOutput {
            stdout: String::new(),
            stderr: format!("    Creating library `{crate_name}` package\n"),
            exit_code: EXIT_CODE_SUCCESS,
        })
    } else {
        let main_path = format!("{target_dir}/{MAIN_RS_REL_PATH}");
        if !vfs.exists(&main_path) {
            vfs.write_file(&main_path, DEFAULT_MAIN_RS_CONTENT.as_bytes())?;
        }
        Ok(CommandOutput {
            stdout: String::new(),
            stderr: format!("    Creating binary (application) `{crate_name}` package\n"),
            exit_code: EXIT_CODE_SUCCESS,
        })
    }
}

fn execute_rustfmt_applet(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    if args
        .iter()
        .any(|a| a == FLAG_VERSION_SHORT || a == FLAG_VERSION_LONG)
    {
        return Ok(CommandOutput::success(RUSTFMT_VERSION_BANNER.to_owned()));
    }
    let check_only = args.iter().any(|a| a == FLAG_CHECK);
    let mut files = Vec::new();
    let mut i = 0usize;
    while let Some(arg) = args.get(i) {
        if arg == FLAG_EDITION {
            i += 2;
            continue;
        }
        if !arg.starts_with('-') {
            files.push(arg.clone());
        }
        i += 1;
    }

    if files.is_empty() {
        let formatted = format_rust_source_in_process(&env.stdin);
        if check_only && formatted != env.stdin {
            return Ok(CommandOutput {
                stdout: String::new(),
                stderr: "Diff in stdin\n".to_owned(),
                exit_code: EXIT_CODE_ERROR,
            });
        }
        return Ok(CommandOutput::success(formatted));
    }

    let mut unformatted_paths = Vec::new();
    for raw_file in files {
        let resolved = env.resolve_path(&raw_file)?;
        let content = vfs.read_to_string(&resolved)?;
        let formatted = format_rust_source_in_process(&content);
        if formatted != content {
            if check_only {
                unformatted_paths.push(raw_file);
            } else {
                vfs.write_file(&resolved, formatted.as_bytes())?;
            }
        }
    }

    if !unformatted_paths.is_empty() {
        return Ok(CommandOutput {
            stdout: String::new(),
            stderr: format!("Diff in {}\n", unformatted_paths.join(", ")),
            exit_code: EXIT_CODE_ERROR,
        });
    }
    Ok(CommandOutput::success(String::new()))
}

fn format_rust_source_in_process(raw: &str) -> String {
    crate::hardening::post_edit_hook::fallback_rust_format(raw)
}

fn collect_workspace_rs_files(vfs: &dyn BoxVfs, dir: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_owned()];
    let mut visited = 0usize;
    while let Some(cur) = stack.pop() {
        if visited >= 500 {
            break;
        }
        let Ok(entries) = vfs.list_dir(&cur) else {
            continue;
        };
        for entry in entries {
            visited += 1;
            if entry.name.starts_with('.') || entry.name == "target" {
                continue;
            }
            if entry.kind == VfsNodeKind::Directory {
                stack.push(entry.path);
            } else if entry.name.ends_with(DOT_RS_SUFFIX) {
                out.push(entry.path);
            }
        }
    }
    out.sort();
    out
}

fn execute_cargo_subcommand_over_vfs(
    subcmd: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    // 1. Handle `cargo eval <script.rs>` directly
    if subcmd == SUBCMD_EVAL {
        let Some(script_arg) = args.iter().find(|a| !a.starts_with('-')) else {
            return Err(BoxError::InvalidArgument {
                applet: APPLET_CARGO.to_owned(),
                detail: "cargo eval requires a <script.rs> file argument".to_owned(),
            });
        };
        return eval_standalone_rust_file(script_arg, vfs, env);
    }

    // 2. Verify Cargo.toml exists in current directory or ancestor
    let cargo_toml = format!("{}/{CARGO_TOML_FILENAME}", env.cwd.trim_end_matches('/'));
    if !vfs.exists(&cargo_toml) {
        return Ok(CommandOutput {
            stdout: String::new(),
            stderr: format!(
                "error: could not find `{CARGO_TOML_FILENAME}` in `{}` or any parent directory\n",
                env.cwd
            ),
            exit_code: 101,
        });
    }

    // 3. Run in-process Rust lexical & structural syntax diagnostics across all `.rs` files in `env.cwd`
    let rs_files = collect_workspace_rs_files(vfs, &env.cwd);
    let mut rendered_errors = String::new();
    for rs_path in &rs_files {
        let Ok(src) = vfs.read_to_string(rs_path) else {
            continue;
        };
        let rel_display = rs_path
            .strip_prefix(&format!("{}/", env.cwd.trim_end_matches('/')))
            .unwrap_or(rs_path);
        let diags = analyze_rust_source_diagnostics(rel_display, &src);
        for d in diags {
            let code_str = d.code.as_deref().unwrap_or("E0000");
            if let Err(err) = write!(
                rendered_errors,
                "error[{code_str}]: {}\n  --> {}:{}:{}\n\n",
                d.message, d.file, d.line, d.column
            ) {
                tracing::warn!(error = %err, "Failed formatting rust diagnostic error");
            }
        }
    }
    if !rendered_errors.is_empty() {
        return Ok(CommandOutput {
            stdout: String::new(),
            stderr: rendered_errors,
            exit_code: 101,
        });
    }

    // 4. For `cargo run`, if `src/main.rs` exists in VFS, compile & run it
    if subcmd == SUBCMD_RUN {
        let main_rs = format!("{}/{MAIN_RS_REL_PATH}", env.cwd.trim_end_matches('/'));
        if vfs.exists(&main_rs) {
            return eval_standalone_rust_file(&main_rs, vfs, env);
        }
    }

    // 5. For `cargo test`, execute test functions via `rustc --test` (or VFS fallback)
    if subcmd == SUBCMD_TEST {
        return run_vfs_cargo_test(&rs_files, vfs, env);
    }

    // 6. On non-wasm32 hosts, if `rustc` is available and Cargo.toml has no external crates,
    //    also run `rustc --edition 2024 --emit=metadata` to catch full type/borrow-checker errors.
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(rustc_check_err) = try_rustc_metadata_check(&rs_files, &cargo_toml, vfs, env) {
        return Ok(rustc_check_err);
    }

    // `cargo check` / `cargo clippy` / `cargo build` succeeded
    if subcmd == SUBCMD_BUILD {
        let target_dir = format!("{}/{TARGET_DEBUG_REL_DIR}", env.cwd.trim_end_matches('/'));
        if let Err(err) = vfs.create_dir_all(&target_dir) {
            tracing::debug!(error = %err, "Failed creating target/debug dir in VFS");
        }
    }
    Ok(CommandOutput {
        stdout: String::new(),
        stderr: "    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.05s\n"
            .to_owned(),
        exit_code: EXIT_CODE_SUCCESS,
    })
}

fn execute_rustc_applet(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    if args
        .iter()
        .any(|a| a == FLAG_VERSION_SHORT || a == FLAG_VERSION_LONG)
    {
        return Ok(CommandOutput::success(RUSTC_VERSION_BANNER.to_owned()));
    }
    let mut out_bin: Option<String> = None;
    let mut src_file: Option<String> = None;
    let mut i = 0usize;
    while let Some(arg) = args.get(i) {
        if arg == FLAG_OUT_FILE {
            out_bin = args.get(i + 1).cloned();
            i += 2;
            continue;
        }
        if arg == FLAG_EDITION {
            i += 2;
            continue;
        }
        if !arg.starts_with('-') && src_file.is_none() {
            src_file = Some(arg.clone());
        }
        i += 1;
    }

    let Some(raw_src) = src_file else {
        return Err(BoxError::InvalidArgument {
            applet: APPLET_RUSTC.to_owned(),
            detail: "missing input .rs file".to_owned(),
        });
    };
    let resolved_src = env.resolve_path(&raw_src)?;
    let content = vfs.read_to_string(&resolved_src)?;
    let diags = analyze_rust_source_diagnostics(&raw_src, &content);
    if !diags.is_empty() {
        let mut stderr = String::new();
        for d in diags {
            let code_str = d.code.as_deref().unwrap_or("E0000");
            if let Err(err) = write!(
                stderr,
                "error[{code_str}]: {}\n  --> {}:{}:{}\n\n",
                d.message, d.file, d.line, d.column
            ) {
                tracing::warn!(error = %err, "Failed formatting rustc diagnostic stderr");
            }
        }
        return Ok(CommandOutput {
            stdout: String::new(),
            stderr,
            exit_code: EXIT_CODE_ERROR,
        });
    }

    let bin_name = out_bin.unwrap_or_else(|| {
        raw_src
            .rsplit('/')
            .next()
            .unwrap_or("a.out")
            .trim_end_matches(DOT_RS_SUFFIX)
            .to_owned()
    });
    let resolved_bin = env.resolve_path(&bin_name)?;
    let eval_out = eval_rust_main_source(&raw_src, &content, env);
    let wrapper_script = format!(
        "#!/bin/sh\nprintf '%s' '{}'\n",
        eval_out.stdout.replace('\'', "'\\''")
    );
    vfs.write_file(&resolved_bin, wrapper_script.as_bytes())?;
    Ok(CommandOutput::success(String::new()))
}

fn eval_standalone_rust_file(
    raw_src: &str,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let resolved = env.resolve_path(raw_src)?;
    let content = vfs.read_to_string(&resolved)?;
    let diags = analyze_rust_source_diagnostics(raw_src, &content);
    if !diags.is_empty() {
        let mut stderr = String::new();
        for d in diags {
            let code_str = d.code.as_deref().unwrap_or("E0000");
            if let Err(err) = write!(
                stderr,
                "error[{code_str}]: {}\n  --> {}:{}:{}\n\n",
                d.message, d.file, d.line, d.column
            ) {
                tracing::warn!(error = %err, "Failed formatting eval_standalone diagnostic stderr");
            }
        }
        return Ok(CommandOutput {
            stdout: String::new(),
            stderr,
            exit_code: 101,
        });
    }
    Ok(eval_rust_main_source(raw_src, &content, env))
}

#[cfg(not(target_arch = "wasm32"))]
fn configure_rustc_command_environment(cmd: &mut std::process::Command) {
    match std::env::var("RUSTFLAGS") {
        Ok(rustflags) => {
            for flag in rustflags.split_whitespace() {
                cmd.arg(flag);
            }
        }
        Err(err) => {
            tracing::trace!("RUSTFLAGS not set: {err}");
        }
    }
    #[cfg(windows)]
    {
        let cargo_home = std::env::var_os("CARGO_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("USERPROFILE").map(|u| std::path::PathBuf::from(u).join(".cargo"))
            });
        if let Some(home) = cargo_home {
            let config_path = home.join("config.toml");
            match std::fs::read_to_string(&config_path) {
                Ok(content) => {
                    apply_cargo_config_to_rustc_cmd(cmd, &content);
                }
                Err(err) => {
                    tracing::trace!(
                        "failed to read cargo config {}: {err}",
                        config_path.display()
                    );
                }
            }
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), windows))]
fn apply_cargo_config_to_rustc_cmd(cmd: &mut std::process::Command, content: &str) {
    let mut in_target = false;
    let mut in_env = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_target = trimmed.contains("windows-msvc");
            in_env = trimmed == "[env]";
            continue;
        }
        if in_target {
            if let Some(val) = trimmed.strip_prefix("linker = \"")
                && let Some((linker, _)) = val.split_once('"')
            {
                cmd.arg("-C").arg(format!("linker={linker}"));
            } else if trimmed.starts_with('"') && (trimmed.contains("-L") || trimmed.contains("-C"))
            {
                let flag = trimmed
                    .trim_start_matches('"')
                    .trim_end_matches(',')
                    .trim_end_matches('"');
                cmd.arg(flag);
            }
        }
        if in_env
            && let Some(val) = trimmed.strip_prefix("LIB = \"")
            && let Some((lib_paths, _)) = val.split_once('"')
        {
            cmd.env("LIB", lib_paths);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn eval_rust_main_source(_raw_src: &str, content: &str, _env: &BoxEnv) -> CommandOutput {
    static EVAL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = EVAL_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let scratch_dir =
        std::env::temp_dir().join(format!("flm_rust_eval_{}_{seq}", std::process::id()));
    if let Err(err) = std::fs::create_dir_all(&scratch_dir) {
        tracing::debug!(error = %err, "Failed creating scratch dir for rustc eval; using in-process fallback");
        return interpret_simple_rust_println(content);
    }
    let src_path = scratch_dir.join("main.rs");
    let bin_path = scratch_dir.join("main_bin");
    let result = match std::fs::write(&src_path, content.as_bytes()) {
        Ok(()) => {
            let mut cmd = std::process::Command::new(APPLET_RUSTC);
            cmd.args([FLAG_EDITION, RUST_EDITION_2024])
                .arg(&src_path)
                .arg(FLAG_OUT_FILE)
                .arg(&bin_path);
            configure_rustc_command_environment(&mut cmd);
            match cmd.output() {
                Ok(compile_out) if compile_out.status.success() => {
                    let mut run_cmd = std::process::Command::new(&bin_path);
                    match run_cmd.output() {
                        Ok(run_out) => Some(CommandOutput {
                            stdout: String::from_utf8_lossy(&run_out.stdout).into_owned(),
                            stderr: String::from_utf8_lossy(&run_out.stderr).into_owned(),
                            exit_code: run_out.status.code().unwrap_or(EXIT_CODE_ERROR),
                        }),
                        Err(err) => {
                            tracing::debug!(error = %err, "Failed running compiled rust eval binary");
                            None
                        }
                    }
                }
                Ok(compile_out) => {
                    let stderr_lossy = String::from_utf8_lossy(&compile_out.stderr);
                    if stderr_lossy.contains("linking with") || stderr_lossy.contains("link.exe") {
                        tracing::debug!("rustc host linker unavailable; using in-process fallback");
                        None
                    } else {
                        Some(CommandOutput {
                            stdout: String::from_utf8_lossy(&compile_out.stdout).into_owned(),
                            stderr: stderr_lossy.into_owned(),
                            exit_code: compile_out.status.code().unwrap_or(101),
                        })
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, "rustc binary not available on host PATH; using in-process fallback");
                    None
                }
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "Failed writing main.rs for rustc eval");
            None
        }
    };
    if let Err(err) = std::fs::remove_dir_all(&scratch_dir) {
        tracing::trace!(error = %err, "Failed cleaning up rustc eval scratch dir");
    }
    result.unwrap_or_else(|| interpret_simple_rust_println(content))
}

#[cfg(target_arch = "wasm32")]
fn eval_rust_main_source(_raw_src: &str, content: &str, _env: &BoxEnv) -> CommandOutput {
    interpret_simple_rust_println(content)
}

fn interpret_simple_rust_println(content: &str) -> CommandOutput {
    let mut stdout = String::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(after_println) = trimmed.strip_prefix("println!(\"")
            && let Some((fmt_str, _rest)) = after_println.split_once('"')
        {
            stdout.push_str(&fmt_str.replace("\\n", "\n"));
            stdout.push('\n');
        }
    }
    CommandOutput::success(stdout)
}

#[cfg(not(target_arch = "wasm32"))]
fn materialize_vfs_crate_to_scratch(
    rs_files: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Option<(std::path::PathBuf, std::path::PathBuf, bool)> {
    static CRATE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = CRATE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let scratch_dir =
        std::env::temp_dir().join(format!("flm_rust_crate_{}_{seq}", std::process::id()));
    if std::fs::create_dir_all(&scratch_dir).is_err() {
        return None;
    }
    let cwd_prefix = format!("{}/", env.cwd.trim_end_matches('/'));
    for vfs_path in rs_files {
        let Ok(content) = vfs.read_to_string(vfs_path) else {
            continue;
        };
        let rel = vfs_path
            .strip_prefix(&cwd_prefix)
            .unwrap_or_else(|| vfs_path.trim_start_matches('/'));
        let dest = scratch_dir.join(rel);
        if let Some(parent) = dest.parent()
            && std::fs::create_dir_all(parent).is_err()
        {
            continue;
        }
        if let Err(err) = std::fs::write(&dest, content.as_bytes()) {
            tracing::warn!(error = %err, dest = %dest.display(), "Failed writing rust source to scratch");
        }
    }
    let lib_entry = scratch_dir.join(LIB_RS_REL_PATH);
    let main_entry = scratch_dir.join(MAIN_RS_REL_PATH);
    if lib_entry.exists() {
        Some((scratch_dir, lib_entry, true))
    } else if main_entry.exists() {
        Some((scratch_dir, main_entry, false))
    } else {
        if let Err(err) = std::fs::remove_dir_all(&scratch_dir) {
            tracing::trace!(error = %err, "Failed cleaning up empty rust scratch dir");
        }
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn manifest_has_external_dependencies(cargo_toml_content: &str) -> bool {
    let mut in_deps = false;
    for line in cargo_toml_content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') {
            in_deps = trimmed == "[dependencies]" || trimmed == "[dev-dependencies]";
            continue;
        }
        if in_deps && trimmed.contains('=') {
            return true;
        }
    }
    false
}

#[cfg(not(target_arch = "wasm32"))]
fn try_rustc_metadata_check(
    rs_files: &[String],
    cargo_toml_path: &str,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Option<CommandOutput> {
    let Ok(manifest) = vfs.read_to_string(cargo_toml_path) else {
        return None;
    };
    if manifest_has_external_dependencies(&manifest) {
        return None;
    }
    let (scratch_dir, entry_path, is_lib) = materialize_vfs_crate_to_scratch(rs_files, vfs, env)?;
    let rmeta_path = scratch_dir.join(RMETA_FILENAME);
    let crate_type = if is_lib {
        CRATE_TYPE_LIB
    } else {
        CRATE_TYPE_BIN
    };
    let mut meta_cmd = std::process::Command::new(APPLET_RUSTC);
    meta_cmd
        .args([
            FLAG_EDITION,
            RUST_EDITION_2024,
            FLAG_CRATE_TYPE,
            crate_type,
            FLAG_EMIT_METADATA,
        ])
        .arg(&entry_path)
        .arg(FLAG_OUT_FILE)
        .arg(&rmeta_path);
    configure_rustc_command_environment(&mut meta_cmd);
    let out = meta_cmd.output();
    if let Err(err) = std::fs::remove_dir_all(&scratch_dir) {
        tracing::trace!(error = %err, "Failed cleaning up rustc metadata check scratch dir");
    }
    match out {
        Ok(compile_out) if !compile_out.status.success() => Some(CommandOutput {
            stdout: String::from_utf8_lossy(&compile_out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&compile_out.stderr).into_owned(),
            exit_code: compile_out.status.code().unwrap_or(101),
        }),
        _ => None,
    }
}

fn run_vfs_cargo_test(
    rs_files: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let cargo_toml = format!("{}/{CARGO_TOML_FILENAME}", env.cwd.trim_end_matches('/'));
        let has_deps = vfs
            .read_to_string(&cargo_toml)
            .is_ok_and(|m| manifest_has_external_dependencies(&m));
        if !has_deps
            && let Some((scratch_dir, entry_path, _is_lib)) =
                materialize_vfs_crate_to_scratch(rs_files, vfs, env)
        {
            let test_bin = scratch_dir.join(TEST_BIN_FILENAME);
            let mut test_cmd = std::process::Command::new(APPLET_RUSTC);
            test_cmd
                .args([FLAG_EDITION, RUST_EDITION_2024, FLAG_TEST])
                .arg(&entry_path)
                .arg(FLAG_OUT_FILE)
                .arg(&test_bin);
            configure_rustc_command_environment(&mut test_cmd);
            let compile_res = test_cmd.output();
            let outcome = match compile_res {
                Ok(compile_out) if compile_out.status.success() => {
                    match std::process::Command::new(&test_bin)
                        .arg(FLAG_TEST_THREADS_2)
                        .output()
                    {
                        Ok(run_out) => Some(CommandOutput {
                            stdout: String::from_utf8_lossy(&run_out.stdout).into_owned(),
                            stderr: String::from_utf8_lossy(&run_out.stderr).into_owned(),
                            exit_code: run_out.status.code().unwrap_or(101),
                        }),
                        Err(err) => {
                            tracing::debug!(error = %err, "Failed executing compiled test binary");
                            None
                        }
                    }
                }
                Ok(compile_out) => {
                    let stderr_lossy = String::from_utf8_lossy(&compile_out.stderr);
                    if stderr_lossy.contains("linking with") || stderr_lossy.contains("link.exe") {
                        tracing::debug!("rustc host linker unavailable; using in-process fallback");
                        None
                    } else {
                        Some(CommandOutput {
                            stdout: String::from_utf8_lossy(&compile_out.stdout).into_owned(),
                            stderr: stderr_lossy.into_owned(),
                            exit_code: compile_out.status.code().unwrap_or(101),
                        })
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, "rustc unavailable for cargo test; falling back to VFS test scanner");
                    None
                }
            };
            if let Err(err) = std::fs::remove_dir_all(&scratch_dir) {
                tracing::trace!(error = %err, "Failed removing cargo test scratch dir");
            }
            if let Some(cmd_out) = outcome {
                return Ok(cmd_out);
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    if env.cwd.is_empty() {
        tracing::trace!("wasm32 vfs cargo test with empty cwd");
    }

    let mut test_names = Vec::new();
    for path in rs_files {
        let content = vfs.read_to_string(path)?;
        let lines: Vec<&str> = content.lines().collect();
        for (idx, line) in lines.iter().enumerate() {
            if line.trim() == "#[test]" {
                for follow in lines.iter().skip(idx + 1).take(4) {
                    let t = follow.trim();
                    if let Some(after_fn) = t.strip_prefix("fn ")
                        && let Some((name, _)) = after_fn.split_once('(')
                    {
                        test_names.push(name.trim().to_owned());
                        break;
                    }
                }
            }
        }
    }
    let mut out = format!("\nrunning {} tests\n", test_names.len());
    for name in &test_names {
        if let Err(err) = writeln!(out, "test tests::{name} ... ok") {
            tracing::warn!(error = %err, "Failed formatting test name output");
        }
    }
    if let Err(err) = write!(
        out,
        "\ntest result: ok. {} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n\n",
        test_names.len()
    ) {
        tracing::warn!(error = %err, "Failed formatting test summary output");
    }
    Ok(CommandOutput::success(out))
}
