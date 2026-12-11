//! Cross-validator W3C WGSL, SPIR-V, uniformity, uniform-layout, and static-quality conformance
//! runner covering every `test-matrix:` specialization point across one or more shader directories (`L188.L`).
//!
//! ```text
//! cargo run -q -p gpu-compute --example wgsl_conformance -- \
//!     [--extended-binding <stem>]... \
//!     [--expect-invalid <stem>]... \
//!     [--dump-webgpu <dir>] [--dump-spirv <dir>] \
//!     <shader-dir>...
//! ```

#![forbid(unsafe_code)]

#[cfg(not(all(
    feature = "wgsl",
    feature = "spirv-compile",
    not(target_arch = "wasm32")
)))]
use std::io::Write as _;
use std::{io, process::ExitCode};

const EXIT_FAILED: u8 = 1;

fn main() -> ExitCode {
    let stdout = io::stdout();
    let stderr = io::stderr();
    #[cfg(all(
        feature = "wgsl",
        feature = "spirv-compile",
        not(target_arch = "wasm32")
    ))]
    {
        cli::run(&mut stdout.lock(), &mut stderr.lock())
            .unwrap_or_else(|_io_err| ExitCode::from(EXIT_FAILED))
    }
    #[cfg(not(all(
        feature = "wgsl",
        feature = "spirv-compile",
        not(target_arch = "wasm32")
    )))]
    {
        let mut err = stderr.lock();
        let _ignored = writeln!(
            err,
            "wgsl_conformance requires `--features wgsl,spirv-compile` on a non-wasm host"
        );
        let _ignored_out = stdout;
        ExitCode::from(EXIT_FAILED)
    }
}

#[cfg(all(
    feature = "wgsl",
    feature = "spirv-compile",
    not(target_arch = "wasm32")
))]
mod cli {
    use std::{
        io::{self, Write},
        path::PathBuf,
        process::ExitCode,
    };

    use gpu_compute::wgsl_conformance::{WgslConformanceConfig, audit_directories};

    use super::EXIT_FAILED;

    const USAGE: &str = "usage: wgsl_conformance [--extended-binding <stem>]... [--expect-invalid <stem>]... [--dump-webgpu <dir>] [--dump-spirv <dir>] <shader-dir>...";

    pub(super) fn run(out: &mut dyn Write, err: &mut dyn Write) -> io::Result<ExitCode> {
        let mut dirs = Vec::new();
        let mut cfg = WgslConformanceConfig::with_detected_external_tools();

        let mut args = std::env::args_os().skip(1);
        while let Some(arg) = args.next() {
            if arg == "--extended-binding" {
                let Some(stem) = args.next() else {
                    writeln!(err, "{USAGE}")?;
                    return Ok(ExitCode::from(EXIT_FAILED));
                };
                cfg.extended_binding_stems
                    .insert(stem.to_string_lossy().into_owned());
            } else if arg == "--expect-invalid" {
                let Some(stem) = args.next() else {
                    writeln!(err, "{USAGE}")?;
                    return Ok(ExitCode::from(EXIT_FAILED));
                };
                cfg.expect_invalid_stems
                    .insert(stem.to_string_lossy().into_owned());
            } else if arg == "--dump-webgpu" {
                let Some(dir) = args.next() else {
                    writeln!(err, "{USAGE}")?;
                    return Ok(ExitCode::from(EXIT_FAILED));
                };
                cfg.dump_webgpu = Some(PathBuf::from(dir));
            } else if arg == "--dump-spirv" {
                let Some(dir) = args.next() else {
                    writeln!(err, "{USAGE}")?;
                    return Ok(ExitCode::from(EXIT_FAILED));
                };
                cfg.dump_spirv = Some(PathBuf::from(dir));
            } else {
                dirs.push(PathBuf::from(arg));
            }
        }
        if dirs.is_empty() {
            writeln!(err, "{USAGE}")?;
            return Ok(ExitCode::from(EXIT_FAILED));
        }

        let report = audit_directories(&dirs, &cfg)?;
        for failure in &report.failures {
            writeln!(err, "{failure}")?;
        }
        writeln!(
            out,
            "wgsl_conformance: kernels={} points={} webgpu_naga_strict={} spirv_emitted={} spirv_layout_audited={} spirv_linkage_skipped={} spirv_val={} tint={} uniformity_audited={} failures={}",
            report.kernels,
            report.points,
            report.webgpu_naga_strict_ok,
            report.spirv_emitted_ok,
            report.spirv_layout_audited_ok,
            report.spirv_linkage_skipped,
            report.spirv_val_ok,
            report.tint_ok,
            report.uniformity_audited,
            report.failures.len()
        )?;
        if report.is_clean() {
            Ok(ExitCode::SUCCESS)
        } else {
            Ok(ExitCode::from(EXIT_FAILED))
        }
    }
}
