// verification-level: V5
//! Track `L168.A.4` Integration & Gate R Tests for Real Checkpoint Benchmarks & `train-head` in `flm-cli`:
//! - `flm bench moe-prefetch` (`moe_prefetch.rs`)
//! - `flm bench tiers` / `flm bench stream-moe` / `flm bench scheduler` (`four_tier_suite.rs`, `four_tier_stream_scheduler.rs`)
//! - `flm bench browser` (`browser.rs`)
//! - `flm train-head` (`quantize_eval.rs`)
#![cfg(test)]
#![forbid(unsafe_code)]

use std::path::PathBuf;

use flm_cli::{
    backend::BackendKind,
    cmd::{
        BenchSchedulerArgs, BenchStreamMoeArgs, BenchTiersArgs, BrowserBenchOptions,
        MoePrefetchBenchOptions, TrainHeadCliArgs,
        bench::moe_prefetch::write_moe_prefetch_checkpoint_fixture, run_bench_scheduler,
        run_bench_stream_moe, run_bench_tiers, run_browser_benchmark, run_moe_prefetch_benchmark,
        run_train_head_cmd,
    },
};

#[test]
fn test_l168_a4_cli_benchmarks_and_train_head_require_real_checkpoints_gate_r() {
    // 1. flm bench moe-prefetch rejects missing model_dir and gate-only fixtures when allow_synthetic=false
    let missing_moe_err = run_moe_prefetch_benchmark(&MoePrefetchBenchOptions {
        model_dir: PathBuf::from("models/missing-l168-a4-moe-dir"),
        cold_cache: true,
        slot_budgets: vec![32],
        decode_steps: 2,
        json: false,
        allow_synthetic: false,
    })
    .expect_err("Gate R: run_moe_prefetch_benchmark must reject missing model_dir");
    assert_ne!(missing_moe_err.to_string(), "");

    let tmp_moe = tempfile::tempdir().expect("create moe tempdir");
    write_moe_prefetch_checkpoint_fixture(tmp_moe.path()).expect("write moe fixture");
    let moe_report = run_moe_prefetch_benchmark(&MoePrefetchBenchOptions {
        model_dir: tmp_moe.path().to_path_buf(),
        cold_cache: true,
        slot_budgets: vec![32, 64],
        decode_steps: 4,
        json: false,
        allow_synthetic: true,
    })
    .expect(
        "run_moe_prefetch_benchmark on synthetic fixture must succeed when allow_synthetic=true",
    );
    assert_eq!(moe_report.rows.len(), 2);
    assert!(moe_report.mean_top8_recall_pct > 50.0);
    assert!(moe_report.rows.first().expect("row 0").disabled_tpot_ms > 0.0);

    // 2. flm bench tiers / stream-moe / scheduler reject missing checkpoint dirs when allow_synthetic is false
    let tiers_err = run_bench_tiers(
        &BenchTiersArgs {
            models: "models/missing-l168-a4-tier-0.8b".to_owned(),
            out_json: None,
            pp: 4,
            tg: 2,
            allow_synthetic: false,
        },
        BackendKind::Cpu,
        false,
    )
    .expect_err(
        "Gate R: run_bench_tiers with allow_synthetic=false must fail when checkpoint is absent",
    );
    assert_ne!(tiers_err.to_string(), "");

    let stream_err = run_bench_stream_moe(
        &BenchStreamMoeArgs {
            model: "models/missing-l168-a4-edge0-35b".to_owned(),
            slot_budgets_mb: "512".to_owned(),
            out_json: None,
            allow_synthetic: false,
        },
        BackendKind::Cpu,
        false,
    )
    .expect_err(
        "Gate R: run_bench_stream_moe with allow_synthetic=false must fail when checkpoint is absent",
    );
    assert_ne!(stream_err.to_string(), "");

    let sched_err = run_bench_scheduler(
        &BenchSchedulerArgs {
            roster: "models/missing-l168-a4-tier-0.8b,models/missing-l168-a4-tier-4b".to_owned(),
            out_json: None,
            allow_synthetic: false,
        },
        BackendKind::Cpu,
        false,
    )
    .expect_err(
        "Gate R: run_bench_scheduler with allow_synthetic=false must fail when checkpoint is absent",
    );
    assert_ne!(sched_err.to_string(), "");

    // 3. flm bench browser rejects missing checkpoint workload path and measures live I/O telemetry
    let browser_err = run_browser_benchmark(&BrowserBenchOptions {
        workload: Some("models/missing-l168-a4-browser.safetensors".to_owned()),
        allow_synthetic: false,
        ..BrowserBenchOptions::default()
    })
    .expect_err("Gate R: run_browser_benchmark must reject missing workload checkpoint path");
    assert_ne!(browser_err.to_string(), "");

    let browser_rep = run_browser_benchmark(&BrowserBenchOptions {
        workload: Some(
            tmp_moe
                .path()
                .join("model.safetensors")
                .display()
                .to_string(),
        ),
        slot_budget: 8,
        live_probe: true,
        allow_synthetic: true,
        ..BrowserBenchOptions::default()
    })
    .expect("run_browser_benchmark on synthetic fixture must succeed when allow_synthetic=true");
    assert!(browser_rep.r_mb_per_sec > 0.0);
    assert!(browser_rep.r_upload_latency_ms > 0.0);
    assert!(browser_rep.e2e_roundtrip_ms > 0.0);

    // 4. flm train-head rejects missing traces when allow_synthetic is false
    let tmp_head = tempfile::tempdir().expect("create head tempdir");
    let missing_traces = tmp_head.path().join("missing_traces.bin");
    let head_out = tmp_head.path().join("prerouter.safetensors");
    let head_err = run_train_head_cmd(&TrainHeadCliArgs {
        mode: "prerouter".to_owned(),
        block_size: 4,
        traces: missing_traces.clone(),
        out: head_out.clone(),
        hidden_size: 16,
        hidden_dim: 8,
        num_experts: 8,
        top_k: 2,
        epochs: 2,
        lr: 0.05,
        seed: 42,
        allow_synthetic: false,
    })
    .expect_err("Gate R: run_train_head_cmd must reject missing traces when allow_synthetic=false");
    assert_ne!(head_err.to_string(), "");

    let receipt = run_train_head_cmd(&TrainHeadCliArgs {
        mode: "prerouter".to_owned(),
        block_size: 4,
        traces: missing_traces,
        out: head_out,
        hidden_size: 16,
        hidden_dim: 8,
        num_experts: 8,
        top_k: 2,
        epochs: 2,
        lr: 0.05,
        seed: 42,
        allow_synthetic: true,
    })
    .expect("run_train_head_cmd with allow_synthetic=true must succeed");
    assert!(receipt.trained_head_recall >= receipt.random_head_recall);
}
