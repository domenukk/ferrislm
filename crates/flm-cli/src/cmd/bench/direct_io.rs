//! Direct I/O vs mmap streaming benchmark command handler (`L71.A.3`, `TODO.md:232`).

use std::path::Path;

use flm_common::Result;
use flm_stream::eval::{DEFAULT_DIRECT_IO_BENCH_ITERATIONS, run_direct_io_vs_mmap_benchmark};

/// Execute the empirical Direct I/O vs `mmap` benchmark and emit JSON telemetry.
///
/// # Errors
/// Returns [`flm_common::Error`] if benchmark execution or serialization fails.
pub fn run_direct_io_bench_cli(
    model_dir: Option<&Path>,
    output_markdown: Option<&Path>,
    json: bool,
) -> Result<()> {
    let report = run_direct_io_vs_mmap_benchmark(model_dir, DEFAULT_DIRECT_IO_BENCH_ITERATIONS)
        .map_err(|err| flm_common::Error::Compute(format!("Direct I/O benchmark failed: {err}")))?;

    if let Some(md_path) = output_markdown {
        if let Some(parent) = md_path.parent()
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            tracing::warn!(error = %err, path = %parent.display(), "Failed creating markdown output directory");
        }
        std::fs::write(md_path, report.to_markdown()).map_err(flm_common::Error::Io)?;
    }

    if json {
        crate::out_json!(&report);
    } else {
        crate::out_println!("{}", report.to_markdown());
    }
    Ok(())
}
