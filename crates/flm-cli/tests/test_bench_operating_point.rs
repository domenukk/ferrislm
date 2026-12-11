// verification-level: V8
//! Integration tests for `L79.C.3`: `OperatingPoint` attribution on every benchmark record
//! from the resolved `ExecutionPlan` and post-load `ResidencyManager::num_slots`, plus
//! single-source `DEFAULT_BENCH_SLOTS` consolidation in `flm-config`.
#![cfg(test)]

use flm_cli::{
    backend::BackendKind,
    cmd::bench::{BenchOptions, DEFAULT_BENCH_SLOTS, run_bench_with_options},
};
use flm_common::ExecutionClass;

fn setup_tiny_bench_dir(prefix: &str) -> tempfile::TempDir {
    let temp_dir = tempfile::Builder::new()
        .prefix(&format!("flm_test_op_{prefix}"))
        .tempdir()
        .expect("create tempdir");
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: 157_153,
        num_layers: 2,
        intermediate_size: 256,
        ..Default::default()
    };
    spec.create_in_dir(temp_dir.path())
        .expect("create tiny model");
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size)
        .expect("write tiny tokenizer");
    temp_dir
}

#[test]
fn test_default_bench_slots_consolidated_in_flm_config() {
    use flm_config::DEFAULT_BENCH_SLOTS as CONFIG_DEFAULT_BENCH_SLOTS;
    assert_eq!(DEFAULT_BENCH_SLOTS, CONFIG_DEFAULT_BENCH_SLOTS);
    assert_eq!(CONFIG_DEFAULT_BENCH_SLOTS, 64);
}

#[test]
fn test_every_emitted_benchmark_record_carries_populated_operating_point_and_class_r_vs_s() {
    let tmp = setup_tiny_bench_dir("class_r_vs_s");
    let dir = tmp.path();

    // TinyBailingSpec has num_layers = 2 (1 dense + 1 MoE with 128 routed experts, top_k = 8 -> total_routed_experts = 128, min_slots = 16).
    // 1. Bounded slot pool: request slots = Some(2) (below the 16-slot feasibility floor).
    //    The plan and ResidencyManager clamp the pool to 16 slots at load, proving that
    //    `operating_point.slot_pool_size` reports the pool actually resolved at load (16),
    //    NOT the requested CLI flag (2), and reports ExecutionClass::StreamedMoe ("S").
    let opts_streamed = BenchOptions {
        model_dir: dir,
        arch: None,
        tokens: 5,
        warmup_tokens: 0,
        profile_tokens: 1,
        drop_page_cache: false,
        prompt: Some("hi"),
        json_output: true,
        baseline_path: None,
        output_markdown: None,
        generate_baseline: None,
        community_json: None,
        backend: BackendKind::Cpu,
        no_prerouter: true,
        slots: Some(2),
        cold_cache: false,
        stream_mode: None,
        prefill_ondemand: false,
    };
    let report_s = run_bench_with_options(&opts_streamed).expect("run streamed bench");
    assert!(
        report_s.operating_point.is_populated(),
        "emitted BenchmarkReport.operating_point must be populated: {:?}",
        report_s.operating_point
    );
    assert!(
        report_s.mpr.operating_point.is_populated(),
        "emitted MPR.operating_point must be populated"
    );
    assert_eq!(report_s.operating_point, report_s.mpr.operating_point);
    assert_eq!(
        report_s.operating_point.execution_class,
        ExecutionClass::StreamedMoe,
        "pool smaller than total_routed_experts (16 < 128) must resolve to ExecutionClass::StreamedMoe (S)"
    );
    assert_eq!(report_s.operating_point.execution_class.code(), "S");
    assert_ne!(
        report_s.operating_point.slot_pool_size, 2,
        "slot_pool_size must reflect the resolved pool at load (16), never the raw requested flag (2)"
    );
    assert_eq!(report_s.operating_point.slot_pool_size, 16);
    assert_eq!(report_s.slot_pool_size, 16);
    assert!(report_s.operating_point.tier_basis_bytes > 0);
    assert!(report_s.operating_point.kv_budget_tokens > 0);
    assert_eq!(report_s.operating_point.measured_h.n, 5);

    // 2. Resident slot pool (slots = 128 >= 128 total routed experts, never evicts):
    //    Per §9.12.1, ExecutionClass::R is ExecutionClass::S with a pool that never evicts.
    let opts_resident = BenchOptions {
        model_dir: dir,
        arch: None,
        tokens: 5,
        warmup_tokens: 0,
        profile_tokens: 1,
        drop_page_cache: false,
        prompt: Some("hi"),
        json_output: true,
        baseline_path: None,
        output_markdown: None,
        generate_baseline: None,
        community_json: None,
        backend: BackendKind::Cpu,
        no_prerouter: true,
        slots: Some(128),
        cold_cache: false,
        stream_mode: None,
        prefill_ondemand: false,
    };
    let report_r = run_bench_with_options(&opts_resident).expect("run resident bench");
    assert!(report_r.operating_point.is_populated());
    assert_eq!(
        report_r.operating_point.execution_class,
        ExecutionClass::ResidentMoe,
        "resident pool (slots >= total_routed_experts) must be reported as ExecutionClass::ResidentMoe (R)"
    );
    assert_eq!(report_r.operating_point.execution_class.code(), "R");
    assert_eq!(report_r.execution_class, ExecutionClass::ResidentMoe);
    assert_eq!(report_r.operating_point.slot_pool_size, 128);
    assert_eq!(report_r.operating_point.prefetch_depth, None);
    assert!((report_r.operating_point.measured_h.cumulative_h - 1.0).abs() < 1e-9);
}
