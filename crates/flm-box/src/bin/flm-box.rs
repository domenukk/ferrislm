//! Standalone `flm-box` multicall POSIX applet binary (`busybox` / `toybox` / `armybox` style).
//!
//! Can be invoked directly (`flm-box sh`, `flm-box rg ...`, `flm-box --install-symlinks <dir>`)
//! or via symlinks (`ln -s flm-box /usr/local/bin/rg`, `ln -s flm-box /usr/local/bin/sh`, etc.).
#![forbid(unsafe_code)]

use std::{io::Write as _, process::ExitCode};

fn main() -> ExitCode {
    if let Some(code) = flm_box::try_intercept_multicall_from_env() {
        return exit_code_from_i32(code);
    }

    let args: Vec<String> = std::env::args().skip(1).collect();
    match flm_box::run_box_subcommand(&args) {
        Ok(code) => exit_code_from_i32(code),
        Err(err) => {
            let _wrote = writeln!(std::io::stderr(), "flm-box: {err}");
            ExitCode::FAILURE
        }
    }
}

fn exit_code_from_i32(code: i32) -> ExitCode {
    if code == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(u8::try_from(code).unwrap_or(1))
    }
}
