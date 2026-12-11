// verification-level: V8
//! Acceptance test for `flm bench --direct-io` (`L71.A.3`, `TODO.md:232`).
//!
//! Verifies empirical Direct I/O vs `mmap` benchmark execution, bandwidth positivity,
//! and Tier-2 page cache immunity (`rss_file_delta_bytes <= 65536`).
#![cfg(test)]

use std::fs;

use flm_cli::cmd::run_direct_io_bench_cli;
use flm_stream::eval::{DirectIoVsMmapReport, run_direct_io_vs_mmap_benchmark};
use tempfile::tempdir;

const TEST_ITERATIONS: usize = 2;
const MAX_RSS_DELTA_BYTES: i64 = 65_536;

#[test]
fn test_bench_direct_io_vs_mmap_telemetry() {
    let dir = tempdir().expect("create tempdir");
    let md_path = dir.path().join("direct_io_benchmark.md");

    // 1. Test direct library function
    let report: DirectIoVsMmapReport =
        run_direct_io_vs_mmap_benchmark(Some(dir.path()), TEST_ITERATIONS)
            .expect("run_direct_io_vs_mmap_benchmark must succeed on aligned fixture");

    assert!(
        report.direct_io_bandwidth_mbs > 0.0,
        "Direct I/O bandwidth must be strictly positive: {}",
        report.direct_io_bandwidth_mbs
    );
    assert!(
        report.mmap_bandwidth_mbs > 0.0,
        "mmap bandwidth must be strictly positive: {}",
        report.mmap_bandwidth_mbs
    );
    assert!(
        report.direct_io_expert_latency_ms > 0.0,
        "Direct I/O latency must be strictly positive: {}",
        report.direct_io_expert_latency_ms
    );
    assert!(
        report.mmap_expert_latency_ms > 0.0,
        "mmap latency must be strictly positive: {}",
        report.mmap_expert_latency_ms
    );
    assert!(
        report.rss_file_delta_bytes <= MAX_RSS_DELTA_BYTES,
        "Direct I/O must bypass OS page cache: delta {} exceeds maximum allowed {}",
        report.rss_file_delta_bytes,
        MAX_RSS_DELTA_BYTES
    );
    assert!(
        report.direct_io_mode == "Direct" || report.direct_io_mode == "FallbackPread",
        "Unexpected direct_io_mode: {}",
        report.direct_io_mode
    );

    // 2. Test JSON roundtrip
    let serialized = serde_json::to_string_pretty(&report).expect("serialize report to JSON");
    let deserialized: DirectIoVsMmapReport =
        serde_json::from_str(&serialized).expect("deserialize report from JSON");
    assert_eq!(report.direct_io_mode, deserialized.direct_io_mode);
    assert_eq!(report.direct_io_ru_majflt, deserialized.direct_io_ru_majflt);
    assert_eq!(report.mmap_ru_majflt, deserialized.mmap_ru_majflt);

    // 3. Test CLI handler with markdown generation
    let cli_res = run_direct_io_bench_cli(Some(dir.path()), Some(&md_path), true);
    assert!(
        cli_res.is_ok(),
        "run_direct_io_bench_cli must succeed: {cli_res:?}"
    );
    assert!(md_path.is_file(), "Markdown output file must exist");
    let md_content = fs::read_to_string(&md_path).expect("read markdown output");
    assert!(
        md_content.contains("Direct I/O vs mmap"),
        "Markdown report must contain header"
    );
    assert!(
        md_content.contains("Throughput"),
        "Markdown report must contain throughput section"
    );
}
