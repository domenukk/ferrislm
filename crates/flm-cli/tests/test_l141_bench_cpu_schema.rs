// verification-level: V5
//! Test suite for `flm bench cpu` JSON schema, tier execution, and Gate R (`L141.C.3`).
//!
//! (`docs/design/llama_cpp_parity.md` §11.3–§11.4, `docs/roadmap/TODO_benchmarks.md` §H B.40–B.41).
#![cfg(test)]

use flm_cli::cmd::bench::{
    COL_CPU_BENCH_TIER, CpuBenchCliArgs, CpuKernelTierValue, format_cpu_bench_json,
    parse_cpu_bench_cli_args, parse_cpu_bench_threads, parse_cpu_bench_tiers, run_cpu_bench,
    validate_cpu_bench_json_schema,
};
use flm_quant::flm_cpu_kernels::CpuKernelTier;

#[test]
fn test_l141_cpu_bench_cli_parsing_and_tier_validation() {
    // 0. Direct tier and thread list parsers
    let direct_tiers = parse_cpu_bench_tiers("scalar").expect("parse scalar tier");
    assert_eq!(
        direct_tiers,
        vec![CpuKernelTierValue(CpuKernelTier::Scalar)]
    );
    let direct_threads = parse_cpu_bench_threads("1,2").expect("parse threads");
    assert_eq!(direct_threads, vec![1, 2]);

    // 1. Valid arguments with explicit scalar tier and thread list
    let args = [
        "flm",
        "bench",
        "cpu",
        "--tier",
        "scalar",
        "--threads",
        "1,2",
        "--reps",
        "1",
    ];
    let parsed = parse_cpu_bench_cli_args(args, None)
        .expect("valid cli parsing")
        .expect("selected bench cpu");
    assert_eq!(
        parsed.tiers,
        vec![CpuKernelTierValue(CpuKernelTier::Scalar)]
    );
    assert_eq!(parsed.threads, vec![1, 2]);
    assert_eq!(parsed.reps, 1);
    assert!(parsed.repack);

    // 2. Unknown tier fails loudly with an Error::Config
    let bad_tier_args = ["flm", "bench", "cpu", "--tier", "non_existent_tier_xyz"];
    let err = parse_cpu_bench_cli_args(bad_tier_args, None).unwrap_err();
    let err_str = err.to_string();
    assert!(
        err_str.contains("non_existent_tier_xyz") || err_str.contains("unknown"),
        "error should identify bad tier: {err_str}"
    );

    // 3. Thread parsing with 0 fails loudly
    let bad_threads_args = ["flm", "bench", "cpu", "--threads", "0"];
    let err = parse_cpu_bench_cli_args(bad_threads_args, None).unwrap_err();
    assert!(
        err.to_string().contains(">= 1"),
        "error should require threads >= 1: {err}"
    );
}

#[test]
fn test_l141_cpu_bench_schema_and_execution_scalar() {
    let scalar_val = CpuKernelTierValue(CpuKernelTier::Scalar);
    let args = CpuBenchCliArgs {
        tiers: vec![scalar_val],
        threads: vec![1, 2],
        repack: true,
        in_features: 256,
        out_features: 64,
        batch_size: 2,
        layers: 2,
        reps: 1,
    };

    let report = run_cpu_bench(&args).expect("run_cpu_bench scalar should succeed");
    assert_eq!(report.tier, "scalar");
    assert_eq!(report.rows.len(), 2);

    let rendered = format_cpu_bench_json(&report).expect("json formatting succeeds");
    let validated = validate_cpu_bench_json_schema(&rendered).expect("schema validation succeeds");

    assert_eq!(validated.tier, "scalar");
    assert_eq!(validated.rows.len(), 2);
    for row in &validated.rows {
        assert_eq!(row.tier, "scalar");
        assert!(row.threads == 1 || row.threads == 2);
        assert!(row.gemv_throughput_gflops > 0.0);
        assert!(row.gemm_throughput_gflops > 0.0);
        assert!(row.effective_bandwidth_gbps > 0.0);
        assert!(row.barrier_time_per_layer_us >= 0.0);
        assert!(row.barrier_time_per_layer_ns >= 0.0);
    }
}

#[test]
fn test_l141_cpu_bench_gate_r_omitted_tier_fails_schema() {
    let scalar_val = CpuKernelTierValue(CpuKernelTier::Scalar);
    let args = CpuBenchCliArgs {
        tiers: vec![scalar_val],
        threads: vec![1],
        repack: true,
        in_features: 256,
        out_features: 64,
        batch_size: 2,
        layers: 2,
        reps: 1,
    };

    let report = run_cpu_bench(&args).expect("run_cpu_bench succeeds");
    let rendered = format_cpu_bench_json(&report).expect("json formatting succeeds");

    // Baseline: unmodified rendered JSON passes schema validation
    assert!(validate_cpu_bench_json_schema(&rendered).is_ok());

    // Gate R perturbation: remove top-level "tier" field from JSON
    let mut val: serde_json::Value =
        serde_json::from_str(&rendered).expect("valid json deserialization");
    let obj = val.as_object_mut().expect("json object");
    obj.remove(COL_CPU_BENCH_TIER);
    let perturbed = serde_json::to_string_pretty(&val).expect("re-serialized json");

    let err = validate_cpu_bench_json_schema(&perturbed).unwrap_err();
    let err_msg = err.to_string();
    assert!(
        err_msg.contains(COL_CPU_BENCH_TIER) && err_msg.contains("missing required field"),
        "Gate R: removing tier field must cause validate_cpu_bench_json_schema to fail, got: {err_msg}"
    );

    // Gate R perturbation: remove "tier" field from a row
    let mut val_row: serde_json::Value =
        serde_json::from_str(&rendered).expect("valid json deserialization");
    if let Some(first_row) = val_row
        .get_mut("rows")
        .and_then(|r| r.as_array_mut())
        .and_then(|rows| rows.get_mut(0))
        .and_then(|r| r.as_object_mut())
    {
        first_row.remove(COL_CPU_BENCH_TIER);
    }
    let perturbed_row = serde_json::to_string_pretty(&val_row).expect("re-serialized json");
    let err_row = validate_cpu_bench_json_schema(&perturbed_row).unwrap_err();
    assert!(
        err_row.to_string().contains(COL_CPU_BENCH_TIER),
        "Gate R: removing row tier field must cause schema validation error: {err_row}"
    );
}
