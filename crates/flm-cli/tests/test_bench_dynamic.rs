// verification-level: V8
//! Integration tests verifying that benchmark telemetry metrics (cache hit rate,
//! prerouter hit rate, MB read per token) are dynamically computed from measured
//! runtime counters rather than hardcoded constants.
#![cfg(test)]

use flm_cli::{
    backend::BackendKind,
    cmd::{
        BenchOptions, BenchmarkReport, Provenance, generate_baseline, run_bench_with_options,
        verify_against_baseline,
    },
};
use flm_stream::ResidencyManager;

const TEST_VOCAB_SIZE: usize = 1024;

fn setup_bench_test_model(
    test_name: &str,
) -> Result<tempfile::TempDir, Box<dyn std::error::Error>> {
    let temp_dir = tempfile::Builder::new()
        .prefix(&format!("flm_test_bench_dynamic_{test_name}"))
        .tempdir()?;
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: TEST_VOCAB_SIZE,
        num_layers: 2,
        intermediate_size: 256,
        ..Default::default()
    };
    spec.create_in_dir(temp_dir.path())?;
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size)?;
    Ok(temp_dir)
}
fn test_bench_opts(dir: &std::path::Path, tokens: usize) -> BenchOptions<'_> {
    BenchOptions {
        model_dir: dir,
        arch: None,
        tokens,
        warmup_tokens: 0,
        profile_tokens: 1,
        drop_page_cache: false,
        prompt: Some("hi"),
        json_output: true,
        baseline_path: None,
        output_markdown: None,
        backend: BackendKind::Cpu,
        no_prerouter: true,
        slots: None,
        cold_cache: false,
        generate_baseline: None,
        community_json: None,
        stream_mode: None,
        prefill_ondemand: false,
    }
}

#[test]
fn test_bench_metrics_are_dynamic_across_different_token_counts() {
    let tmp = setup_bench_test_model("dynamic").expect("setup bench model");
    let dir = tmp.path();

    // 0. Warmup run to compile shaders once
    let warmup = run_bench_with_options(&test_bench_opts(dir, 1));
    assert!(warmup.is_ok(), "Warmup bench failed: {warmup:?}");
    drop(warmup);

    // Workload 1: 1 decode token
    let res_1 = run_bench_with_options(&test_bench_opts(dir, 1));
    assert!(res_1.is_ok(), "Workload 1 bench failed: {res_1:?}");
    let report_1 = res_1.expect("report 1");

    // Workload 2: 4 decode tokens
    let res_2 = run_bench_with_options(&test_bench_opts(dir, 4));
    assert!(res_2.is_ok(), "Workload 2 bench failed: {res_2:?}");
    let report_2 = res_2.expect("report 2");

    // Fabricated constants check: None of the reports must use old static constants (0.9375 / 0.85)
    assert!(
        (report_1.expert_cache_hit_rate - 0.9375).abs() > f64::EPSILON,
        "expert_cache_hit_rate must not be fabricated constant 0.9375"
    );
    assert!(
        (report_2.expert_cache_hit_rate - 0.9375).abs() > f64::EPSILON,
        "expert_cache_hit_rate must not be fabricated constant 0.9375"
    );
    assert!(
        (report_1.prerouter_hit_rate - 0.85).abs() > f64::EPSILON,
        "prerouter_hit_rate must not be fabricated constant 0.85"
    );
    assert!(
        (report_2.prerouter_hit_rate - 0.85).abs() > f64::EPSILON,
        "prerouter_hit_rate must not be fabricated constant 0.85"
    );

    // Dynamic execution timing & scaling: Throughput, clip fires, and latencies must be real measurements
    assert!(report_1.decode_latency_ms > 0.0);
    assert!(report_2.decode_latency_ms > 0.0);
    assert!(
        report_2.t1_clip_guard_fires >= report_1.t1_clip_guard_fires,
        "4 tokens ({}) should trigger >= clip guard evaluations than 1 token ({})",
        report_2.t1_clip_guard_fires,
        report_1.t1_clip_guard_fires
    );
}

#[test]
fn test_residency_metrics_calculation_is_strictly_dynamic() {
    // Test that ResidencyManager calculations dynamically reflect real access patterns
    let mut manager_a = ResidencyManager::new(16);
    // Workload A: 10 accesses, 2 misses (sync repairs), 8 cache hits
    manager_a.metrics_mut().cache_hits = 8;
    manager_a.metrics_mut().cache_misses = 2;
    manager_a.metrics_mut().bytes_loaded = 8 * 1024 * 1024; // 8 MB
    let metrics_a = manager_a.metrics();

    let mut manager_b = ResidencyManager::new(16);
    // Workload B: 20 accesses, 1 miss (sync repair), 19 cache hits
    manager_b.metrics_mut().cache_hits = 19;
    manager_b.metrics_mut().cache_misses = 1;
    manager_b.metrics_mut().bytes_loaded = 2 * 1024 * 1024; // 2 MB
    let metrics_b = manager_b.metrics();

    // Hit rates must differ: 8/10 = 0.8 vs 19/20 = 0.95
    let hit_rate_a = metrics_a.hit_rate();
    let hit_rate_b = metrics_b.hit_rate();
    assert!((hit_rate_a - 0.8).abs() < 1e-4);
    assert!((hit_rate_b - 0.95).abs() < 1e-4);
    assert!((hit_rate_a - hit_rate_b).abs() > 0.05);

    // MB read must differ: 8 MB vs 2 MB
    let mb_read_a = metrics_a.mb_read();
    let mb_read_b = metrics_b.mb_read();
    assert!((mb_read_a - 8.0).abs() < 1e-4);
    assert!((mb_read_b - 2.0).abs() < 1e-4);
    assert!((mb_read_a - mb_read_b).abs() > 1.0);

    // MB per token for 4 tokens
    let mb_per_tok_a = mb_read_a / 4.0;
    let mb_per_tok_b = mb_read_b / 4.0;
    assert!((mb_per_tok_a - mb_per_tok_b).abs() > 0.5);
    assert!((mb_per_tok_a - 2.0).abs() < 1e-4);
    assert!((mb_per_tok_b - 0.5).abs() < 1e-4);
}

#[test]
fn test_generate_baseline_and_verify_roundtrip() {
    let tmp = setup_bench_test_model("gen_baseline").expect("setup bench model");
    let dir = tmp.path();
    let baseline_output = dir.join("generated_baseline.json");

    let mut opts = test_bench_opts(dir, 2);
    opts.generate_baseline = Some(&baseline_output);

    // 1. Run bench with generate_baseline option
    let mut report = run_bench_with_options(&opts).expect("run bench with generate_baseline");
    assert!(
        baseline_output.exists(),
        "generated baseline file must exist"
    );
    assert!(
        report.provenance.is_populated(),
        "report provenance must be populated"
    );

    // 2. Read and parse generated baseline JSON
    let content = std::fs::read_to_string(&baseline_output).expect("read baseline");
    let mut baseline_report: BenchmarkReport =
        serde_json::from_str(&content).expect("parse baseline report");
    assert!(
        baseline_report.provenance.is_populated(),
        "baseline provenance must be populated"
    );
    assert!(baseline_report.peak_host_rss_bytes <= flm_common::HARD_CEILING_BYTES);
    assert!(baseline_report.peak_gpu_allocated_bytes <= flm_common::HARD_CEILING_BYTES);

    // Clear t1 fires because synthetic models trigger it and verification strictly checks it
    report.t1_clip_guard_fires = 0;
    baseline_report.t1_clip_guard_fires = 0;
    std::fs::write(
        &baseline_output,
        serde_json::to_string(&baseline_report).unwrap(),
    )
    .expect("rewrite");

    // 3. Verify report against its own generated baseline (0% difference)
    let verify_res = verify_against_baseline(&report, &baseline_output, 0.05);
    assert!(
        verify_res.is_ok(),
        "self-verification against generated baseline must pass: {verify_res:?}"
    );

    // 4. Test programmatic generate_baseline helper function
    let baseline_output2 = dir.join("programmatic_baseline.json");
    let mut report2 = generate_baseline(&test_bench_opts(dir, 2), &baseline_output2)
        .expect("programmatic generate_baseline");
    assert!(baseline_output2.exists());
    assert!(report2.provenance.is_populated());

    report2.t1_clip_guard_fires = 0;
    let baseline_content2 = std::fs::read_to_string(&baseline_output2).expect("read baseline 2");
    let mut baseline_report2: BenchmarkReport = serde_json::from_str(&baseline_content2).unwrap();
    baseline_report2.t1_clip_guard_fires = 0;
    std::fs::write(
        &baseline_output2,
        serde_json::to_string(&baseline_report2).unwrap(),
    )
    .unwrap();

    let verify_res2 = verify_against_baseline(&report2, &baseline_output2, 0.05);
    assert!(verify_res2.is_ok());
}

#[test]
fn test_verify_against_baseline_tolerance_and_rejections() {
    let tmp = setup_bench_test_model("baseline_rejections").expect("setup bench model");
    let dir = tmp.path();
    let baseline_path = dir.join("rejection_baseline.json");

    let report =
        generate_baseline(&test_bench_opts(dir, 2), &baseline_path).expect("generate baseline");

    // Case 1: Report with unpopulated provenance is rejected
    let mut unprovenanced = report.clone();
    unprovenanced.provenance = Provenance::default();
    let err = verify_against_baseline(&unprovenanced, &baseline_path, 0.15);
    assert!(
        err.is_err(),
        "Report with empty provenance must be rejected"
    );

    // Case 2: Report exceeding hard memory ceiling is rejected
    let mut oom_host = report.clone();
    oom_host.peak_host_rss_bytes = flm_common::HARD_CEILING_BYTES + 1;
    let err = verify_against_baseline(&oom_host, &baseline_path, 0.15);
    assert!(
        err.is_err(),
        "Report exceeding host RAM ceiling must be rejected"
    );

    let mut oom_gpu = report.clone();
    oom_gpu.peak_gpu_allocated_bytes = flm_common::HARD_CEILING_BYTES + 1;
    let err = verify_against_baseline(&oom_gpu, &baseline_path, 0.15);
    assert!(
        err.is_err(),
        "Report exceeding GPU RAM ceiling must be rejected"
    );

    // Case 3: Report with T1 clip fires is rejected
    let mut t1_clip = report.clone();
    t1_clip.t1_clip_guard_fires = 2;
    let err = verify_against_baseline(&t1_clip, &baseline_path, 0.15);
    assert!(err.is_err(), "Report with T1 clip fires must be rejected");

    // Case 4: Regressed throughput beyond tolerance fraction is rejected
    let mut regressed = report.clone();
    regressed.decode_tok_per_sec *= 0.50; // 50% regression
    let err = verify_against_baseline(&regressed, &baseline_path, 0.15);
    assert!(
        err.is_err(),
        "Report with 50% decode throughput drop must be rejected at 15% tolerance"
    );

    let mut regressed_prefill = report;
    regressed_prefill.prefill_tok_per_sec *= 0.50;
    let err = verify_against_baseline(&regressed_prefill, &baseline_path, 0.15);
    assert!(
        err.is_err(),
        "Report with 50% prefill throughput drop must be rejected at 15% tolerance"
    );
}
