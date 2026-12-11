//! `flm bench ops`: Op matrix execution in test and performance modes (`L142.D.1`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use clap::Args;
use flm_common::{Error, Result};
use flm_ops::{
    KernelRegistry,
    op_matrix::{filter_op_cases, test_op_case},
};
use gpu_compute::device::ComputeDevice;

/// CLI arguments for `flm bench ops` (`L142.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct BenchOpsArgs {
    /// Execution mode: "test" asserts parity against CPU reference, "perf" measures throughput.
    #[arg(long, default_value = "test")]
    pub mode: String,

    /// Filter op cases by kernel ID or variant substring.
    #[arg(long)]
    pub filter: Option<String>,

    /// Number of measurement iterations for perf mode.
    #[arg(long, default_value_t = 10)]
    pub reps: usize,
}

/// Run `flm bench ops` command.
///
/// # Errors
/// Returns [`flm_common::Error`] if execution or verification fails.
pub fn run_bench_ops(args: &BenchOpsArgs, device: &Arc<dyn ComputeDevice>) -> Result<()> {
    if args.reps == 0 {
        return Err(Error::InvalidArgument(
            "--reps must be >= 1 for `flm bench ops`".to_owned(),
        ));
    }
    let registry = KernelRegistry::new(Arc::clone(device))?;
    let cases = filter_op_cases(args.filter.as_deref());
    if cases.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "No op cases matched filter {:?}",
            args.filter
        )));
    }

    match args.mode.to_lowercase().as_str() {
        "test" => {
            crate::out_println!(
                "=== Running OpMatrix Parity Tests ({} cases) ===",
                cases.len()
            );
            for case in cases {
                test_op_case(case, &registry, device.as_ref())?;
                crate::out_println!(
                    "  ✓ {:<32} [{}] PASS",
                    case.kernel_id.as_str(),
                    case.variant
                );
            }
            crate::out_println!("=== All OpMatrix parity tests PASSED ===");
            Ok(())
        }
        "perf" => {
            crate::out_println!(
                "=== Running OpMatrix Performance Benchmarks ({} cases, {} reps) ===",
                cases.len(),
                args.reps
            );
            let reps_f64 = f64::from(match u32::try_from(args.reps).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            });
            for case in cases {
                let start = std::time::Instant::now();
                for _ in 0..args.reps {
                    test_op_case(case, &registry, device.as_ref())?;
                }
                let elapsed_us = start.elapsed().as_secs_f64() * 1_000_000.0;
                let mean_us = elapsed_us / reps_f64;
                crate::out_println!(
                    "  * {:<32} [{}] {:.2} us/op ({:.2} us total)",
                    case.kernel_id.as_str(),
                    case.variant,
                    mean_us,
                    elapsed_us
                );
            }
            Ok(())
        }
        other => Err(Error::InvalidArgument(format!(
            "Invalid bench ops mode '{other}'; expected 'test' or 'perf'"
        ))),
    }
}
