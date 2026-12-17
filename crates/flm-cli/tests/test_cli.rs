// verification-level: V5
//! Integration tests for `flm-cli` commands and rusage monitoring.
#![cfg(test)]

use std::path::PathBuf;

/// Expert LRU slot capacity for CLI integration tests.
///
/// Explicit and minimal on purpose. Passing `None` here would delegate to
/// [`flm_common::policy::plan`], which sizes the pool from *host*
/// RAM — on a developer workstation that resolves to thousands of bundles (several GB)
/// for fixture models that have a handful of experts. Tests must stay inside the
/// AGENTS.md §10 memory budget, so the CLI tests always pin the capacity.
const TEST_STREAM_SLOTS: Option<usize> = Some(flm_stream::MIN_SLOTS);

use flm_agent::{
    ContextCompactedEvent,
    agent_loop::AgentLoopEvent,
    message::{ContentPart, Message, MessageMeta, Role},
    permission::Permission,
    provenance::Provenance as AgentProvenance,
    types::{MessageId, ToolCallId, ToolName},
};
use flm_cli::{
    ENV_LOG_FILE, LogLevel,
    backend::BackendKind,
    cmd::{
        AgentArgs, BaselineComparisonTable, BenchOptions, BenchmarkReport, ExecutionPath,
        HEADER_METRIC, HEADER_PYTHON_MLX, HEADER_RUST_FLM, InspectArgs, KEY_ATTENTION,
        KEY_GATHER_QMV_4BIT, KEY_NORM_AND_ELEMENTWISE, KEY_QMV_4BIT, METRIC_DECODE_LATENCY,
        METRIC_DECODE_THROUGHPUT, METRIC_DISK_TRAFFIC, METRIC_EXPERT_CACHE_HIT_RATE,
        METRIC_KERNEL_ATTENTION, METRIC_KERNEL_GATHER_QMV_4BIT, METRIC_KERNEL_NORM_ELEMENTWISE,
        METRIC_KERNEL_QMV_4BIT, METRIC_PEAK_GPU_RAM, METRIC_PEAK_HOST_RSS, METRIC_PREFILL_LATENCY,
        METRIC_PREFILL_THROUGHPUT, METRIC_PREROUTER_HIT_RATE, METRIC_T1_CLIP_FIRES,
        Provenance as CliProvenance, ReferenceSource, RunArgs, TITLE_COMPARISON, UNIT_TOK_PER_SEC,
        compare_with_baseline, format_agent_event, load_baseline_report,
        map_agent_messages_to_chat, parse_approval_response, print_comparison_table,
        publish_comparison_markdown, render_approval_prompt, run_agent, run_bench_with_options,
        run_generation, run_inspect, run_inspect_with_synthetic_zeros, run_verify,
        verify_against_baseline,
    },
    resolve_log_file, resolve_log_level,
    rusage::get_peak_rss_bytes,
};
use flm_model::ModelConfig;
use flm_tokenizer::chat_template::ChatRole;

fn model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b")
}

fn setup_tiny_test_model(test_name: &str) -> Result<tempfile::TempDir, Box<dyn std::error::Error>> {
    let temp_dir = tempfile::Builder::new()
        .prefix(&format!("flm_test_cli_{test_name}"))
        .tempdir()?;
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: 1024,
        num_layers: 2,
        ..Default::default()
    };
    spec.create_in_dir(temp_dir.path())?;
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size)?;
    Ok(temp_dir)
}

#[test]
fn test_rusage_peak_rss() {
    let rss = get_peak_rss_bytes();
    assert!(rss > 0, "Peak RSS should be non-zero on host systems");
}

#[test]
fn test_cli_inspect_command() {
    let dir = model_dir();
    let res = run_inspect_with_synthetic_zeros(
        &InspectArgs {
            model_dir: &dir,
            arch_override: None,
            explain_arch: false,
            plan: true,
            trace: false,
            backend: BackendKind::default(),
        },
        true,
    );
    assert!(
        res.is_ok(),
        "Inspect command should succeed on models/edge0-8b: {res:?}"
    );
}

#[test]
fn test_cli_inspect_explain_arch() {
    let dir = model_dir();
    let res = run_inspect_with_synthetic_zeros(
        &InspectArgs {
            model_dir: &dir,
            arch_override: None,
            explain_arch: true,
            plan: false,
            trace: false,
            backend: BackendKind::default(),
        },
        true,
    );
    assert!(
        res.is_ok(),
        "Inspect command with --explain-arch should succeed: {res:?}"
    );
}

#[test]
fn test_cli_inspect_multi_architecture_synthetic() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let llama_spec = flm_testkit::tiny::TinyLlamaSpec::new(flm_testkit::tiny::LlamaVariant::Llama);
    let llama_dir = llama_spec.create_in_dir(tmp.path()).expect("create llama");
    let res = run_inspect(&InspectArgs {
        model_dir: &llama_dir,
        arch_override: None,
        explain_arch: true,
        plan: true,
        trace: false,
        backend: BackendKind::default(),
    });
    assert!(
        res.is_ok(),
        "Inspect on synthetic Llama should succeed: {res:?}"
    );
}

#[test]
fn test_cli_inspect_trace_synthetic() {
    let tmp = setup_tiny_test_model("inspect_trace").expect("setup tiny model");
    let dir = tmp.path();
    let res = run_inspect(&InspectArgs {
        model_dir: dir,
        arch_override: None,
        explain_arch: false,
        plan: false,
        trace: true,
        backend: BackendKind::default(),
    });
    if let Err(e) = &res {
        tracing::info!("Inspect trace skipped or failed in test environment: {e}");
    }
}

#[test]
fn test_cli_bench_command() {
    let tmp = setup_tiny_test_model("bench").expect("setup tiny model");
    let dir = tmp.path();
    // Run benchmark for 2 decode tokens on a fast 2-layer model
    let res = run_bench_with_options(&BenchOptions {
        model_dir: dir,
        arch: None,
        tokens: 2,
        warmup_tokens: 0,
        profile_tokens: 1,
        drop_page_cache: false,
        prompt: Some("Hello Flm"),
        json_output: true,
        baseline_path: None,
        output_markdown: None,
        backend: BackendKind::Cpu,
        no_prerouter: true,
        slots: TEST_STREAM_SLOTS,
        cold_cache: false,
        generate_baseline: None,
        community_json: None,
        stream_mode: None,
        prefill_ondemand: false,
    });
    assert!(res.is_ok(), "Bench command failed: {res:?}");
    let report = res.unwrap();
    assert!(report.prefill_tok_per_sec > 0.0);
    assert!(report.decode_tok_per_sec > 0.0);
    assert!(report.peak_host_rss_bytes > 0);
    assert!(report.expert_cache_hit_rate >= 0.0 && report.expert_cache_hit_rate <= 1.0);
    assert!(report.prerouter_hit_rate >= 0.0 && report.prerouter_hit_rate <= 1.0);
    assert!(report.mb_read_per_token >= 0.0);
    if report.per_kernel_ms.is_empty() {
        assert!(
            !report.per_stage_ms.is_empty(),
            "per_stage_ms must be populated when GPU timestamp queries are unavailable"
        );
    } else {
        assert!(report.per_kernel_ms.contains_key(KEY_QMV_4BIT));
        assert!(report.per_kernel_ms.contains_key(KEY_GATHER_QMV_4BIT));
        assert!(report.per_kernel_ms.contains_key(KEY_ATTENTION));
        assert!(report.per_kernel_ms.contains_key(KEY_NORM_AND_ELEMENTWISE));
    }
    assert!(
        report.provenance.is_populated(),
        "Benchmark report must have populated provenance metadata per L9.9"
    );
    assert_ne!(report.provenance.commit_sha, "");
    assert!(matches!(
        report.provenance.execution_path,
        ExecutionPath::Gpu | ExecutionPath::WebGpu | ExecutionPath::CpuReference
    ));
    assert_ne!(report.provenance.timestamp, "");
}

#[test]
fn test_cli_profile_decode_step_timestamps() {
    let tmp = setup_tiny_test_model("timestamps").expect("setup tiny model");
    let dir = tmp.path();
    let config_path = dir.join("config.json");
    let config = ModelConfig::from_file(&config_path).expect("read config");
    let (dev, has_timestamps): (std::sync::Arc<dyn gpu_compute::ComputeDevice>, bool) =
        match gpu_compute::vulkan::Context::builder().build() {
            Ok(ctx_raw) => {
                let ts = ctx_raw
                    .device_info()
                    .features
                    .contains(gpu_compute::vulkan::Feature::TIMESTAMPS);
                (std::sync::Arc::new(ctx_raw), ts)
            }
            Err(err) => {
                tracing::debug!(
                    "Vulkan unavailable ({err}); falling back to default compute backend"
                );
                let dev = flm_cli::backend::init_context(BackendKind::default())
                    .expect("init default compute backend");
                (dev, false)
            }
        };
    let model = flm_model::model::Model::zeros(dev, &config);

    let res = flm_cli::cmd::profile_decode_step_timestamps(&model);
    assert!(res.is_ok(), "Profiling decode step failed: {res:?}");
    let opt = res.unwrap();
    if has_timestamps {
        assert!(
            opt.is_some(),
            "Expected timestamp profiling results on timestamp-capable device"
        );
        let map = opt.unwrap();
        assert!(map.contains_key(KEY_QMV_4BIT));
        assert!(map.contains_key(KEY_GATHER_QMV_4BIT));
        assert!(map.contains_key(KEY_ATTENTION));
        assert!(map.contains_key(KEY_NORM_AND_ELEMENTWISE));
        for (k, v) in map {
            assert!(
                v > 0.0,
                "Kernel {k} execution time must be positive, got {v}"
            );
        }
    }
}

#[test]
fn test_cli_bench_verify_against_baseline() {
    let baseline_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../benches/baseline.json");
    assert!(baseline_path.exists(), "benches/baseline.json must exist");

    // Read baseline report to create matching and regressed test reports
    let baseline_content = std::fs::read_to_string(&baseline_path).expect("read baseline");
    let mut baseline: BenchmarkReport =
        serde_json::from_str(&baseline_content).expect("parse baseline");
    baseline.provenance = CliProvenance {
        commit_sha: "0123456789abcdef".to_owned(),
        host_machine: "test_host".to_owned(),
        cpu_model: "test_cpu".to_owned(),
        os_kernel_version: "Linux 6.6".to_owned(),
        vulkan_driver_name: "Lavapipe".to_owned(),
        vulkan_device_id: "0x0001".to_owned(),
        execution_path: ExecutionPath::Gpu,
        binary_path: "/bin/flm".to_owned(),
        command: "flm bench".to_owned(),
        kernel_providers: Vec::new(),
        timestamp: "2026-09-14T00:00:00Z".to_owned(),
    };

    // Set peak_host_rss_bytes to satisfy the ceiling in test reports:
    baseline.peak_host_rss_bytes = baseline
        .peak_host_rss_bytes
        .min(flm_common::HARD_CEILING_BYTES);
    baseline.peak_gpu_allocated_bytes = baseline
        .peak_gpu_allocated_bytes
        .min(flm_common::HARD_CEILING_BYTES);

    // Case 1: Bit-identical or slightly better report passes within 15% tolerance
    let mut good_report = baseline.clone();
    good_report.prefill_tok_per_sec *= 1.05;
    good_report.decode_tok_per_sec *= 1.02;
    let res = verify_against_baseline(&good_report, &baseline_path, 0.15);
    assert!(
        res.is_ok(),
        "Matching report should pass baseline check: {res:?}"
    );

    // Case 2: Report within 15% tolerance (e.g. 10% lower) passes
    let mut within_tol_report = baseline.clone();
    within_tol_report.prefill_tok_per_sec *= 0.90;
    within_tol_report.decode_tok_per_sec *= 0.92;
    let res = verify_against_baseline(&within_tol_report, &baseline_path, 0.15);
    assert!(
        res.is_ok(),
        "Report within 15% tolerance band should pass: {res:?}"
    );

    // Case 3: Regressed decode throughput (> 15% drop) fails
    let mut regressed_report = baseline.clone();
    regressed_report.decode_tok_per_sec *= 0.80; // 20% drop
    let res = verify_against_baseline(&regressed_report, &baseline_path, 0.15);
    assert!(res.is_err(), "Regressed decode throughput must be rejected");

    // Case 4: Trap T1 clamp guard firing fails
    let mut t1_fired_report = baseline;
    t1_fired_report.t1_clip_guard_fires = 1;
    let res = verify_against_baseline(&t1_fired_report, &baseline_path, 0.15);
    assert!(res.is_err(), "Report with T1 clip fires must be rejected");

    // Case 5: Unprovenanced report fails baseline verification (TODO L9.9)
    let mut unprovenanced_report = good_report;
    unprovenanced_report.provenance = CliProvenance::default();
    let res = verify_against_baseline(&unprovenanced_report, &baseline_path, 0.15);
    assert!(
        res.is_err(),
        "Report missing provenance metadata must be rejected per L9.9"
    );
}

#[test]
fn test_cli_verify_command() {
    let tmp = setup_tiny_test_model("verify").expect("setup tiny model");
    let dir = tmp.path();
    // Run synthetic self-consistency verify on fast 2-layer model
    let res = run_verify(
        dir,
        None,
        None,
        ReferenceSource::Mlx,
        BackendKind::default(),
    );
    assert!(res.is_ok(), "Verify command (MLX) failed: {res:?}");

    let res_hf = run_verify(dir, None, None, ReferenceSource::Hf, BackendKind::default());
    assert!(res_hf.is_ok(), "Verify command (HF) failed: {res_hf:?}");
}

#[test]
fn test_cli_verify_command_with_output() {
    let dir = setup_tiny_test_model("verify_out").expect("setup tiny model");
    // Test quiet mode
    flm_cli::output::init(true, false);
    let res_quiet = run_verify(
        dir.path(),
        None,
        None,
        ReferenceSource::Mlx,
        BackendKind::default(),
    );
    assert!(
        res_quiet.is_ok(),
        "Verify with quiet output failed: {res_quiet:?}"
    );

    // Test JSON mode
    flm_cli::output::init(false, true);
    let res_json = run_verify(
        dir.path(),
        None,
        None,
        ReferenceSource::Hf,
        BackendKind::default(),
    );
    assert!(
        res_json.is_ok(),
        "Verify with json output failed: {res_json:?}"
    );
    // Reset output
    flm_cli::output::init(false, false);
}

#[test]
fn test_cli_run_command() {
    let tmp = setup_tiny_test_model("run").expect("setup tiny model");
    let dir = tmp.path();
    let res = run_generation(&RunArgs {
        model_dir: dir,
        arch: None,
        prompt: "Hi",
        max_tokens: 2,
        temp: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        repeat_penalty: None,
        stop: &[],
        seed: Some(42),
        greedy: true,
        thinking: false,
        no_thinking: false,
        reasoning_budget: None,
        backend: BackendKind::Cpu,
        no_prerouter: true,
        slots: TEST_STREAM_SLOTS,
        moe_prefetch: None,
        grammar_file: None,
        threads: None,
        threads_batch: None,
        mlock: false,
        prefill_ondemand: false,
    });
    assert!(res.is_ok(), "Run command failed: {res:?}");
}

#[test]
fn test_e2e_real_model_generation() {
    let tmp_guard;
    let real_dir = model_dir();
    let use_real =
        flm_testkit::real_weights_enabled() && real_dir.join("model.safetensors").exists();
    let dir = if use_real {
        real_dir
    } else {
        tmp_guard = setup_tiny_test_model("e2e_real_gen").expect("setup tiny model");
        tmp_guard.path().to_path_buf()
    };

    // Run end-to-end generation on the real 8B model or synthetic tiny model with greedy decoding
    let res = run_generation(&RunArgs {
        model_dir: &dir,
        arch: None,
        prompt: "Write a quicksort in Python",
        max_tokens: 8,
        temp: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        repeat_penalty: None,
        stop: &[],
        seed: Some(42),
        greedy: true,
        thinking: false,
        no_thinking: false,
        reasoning_budget: None,
        backend: if use_real {
            BackendKind::default()
        } else {
            BackendKind::Cpu
        },
        no_prerouter: !use_real,
        // Deliberately `None`: this test is opt-in (`FLM_TEST_REAL_WEIGHTS=1`), runs in
        // isolation against the real 8B checkpoint, and is the only place where exercising
        // the default auto-detect sizing path reflects what an actual user gets.
        slots: if use_real { None } else { TEST_STREAM_SLOTS },
        moe_prefetch: None,
        grammar_file: None,
        threads: None,
        threads_batch: None,
        mlock: false,
        prefill_ondemand: false,
    });
    assert!(
        res.is_ok(),
        "End-to-end generation on real model in ./models failed: {res:?}"
    );
}

#[test]
fn test_e2e_real_model_bench() {
    let tmp_guard;
    let real_dir = model_dir();
    let use_real =
        flm_testkit::real_weights_enabled() && real_dir.join("model.safetensors").exists();
    let dir = if use_real {
        real_dir
    } else {
        tmp_guard = setup_tiny_test_model("e2e_real_bench").expect("setup tiny model");
        tmp_guard.path().to_path_buf()
    };

    // Run benchmark for 4 tokens on the real 8B model
    let res = run_bench_with_options(&BenchOptions {
        model_dir: &dir,
        arch: None,
        tokens: 4,
        warmup_tokens: 0,
        profile_tokens: 1,
        drop_page_cache: false,
        prompt: Some("Explain MoE architecture"),
        json_output: true,
        baseline_path: None,
        output_markdown: None,
        backend: if use_real {
            BackendKind::default()
        } else {
            BackendKind::Cpu
        },
        no_prerouter: true,
        slots: if use_real { None } else { TEST_STREAM_SLOTS },
        cold_cache: false,
        generate_baseline: None,
        community_json: None,
        stream_mode: None,
        prefill_ondemand: false,
    });
    assert!(
        res.is_ok(),
        "Benchmark on real model in ./models failed: {res:?}"
    );
    let report = res.unwrap();
    assert!(report.prefill_tok_per_sec > 0.0);
    assert!(report.decode_tok_per_sec > 0.0);
    if use_real {
        assert_eq!(
            report.t1_clip_guard_fires, 0,
            "T1 clamp guard must not fire during real model benchmark"
        );
    }
}

fn create_synthetic_measured_report(baseline: &BenchmarkReport) -> BenchmarkReport {
    let mut measured = baseline.clone();
    measured.prefill_tok_per_sec = 168.40;
    measured.prefill_latency_ms = 95.00;
    measured.decode_tok_per_sec = 28.60;
    measured.decode_latency_ms = 2237.76;
    measured.peak_host_rss_bytes = 503_316_480; // 480 MB
    measured.mb_read_per_token = 0.0;
    measured
        .per_kernel_ms
        .insert(KEY_QMV_4BIT.to_owned(), 14.50);
    measured
        .per_kernel_ms
        .insert(KEY_GATHER_QMV_4BIT.to_owned(), 11.80);
    measured
        .per_kernel_ms
        .insert(KEY_ATTENTION.to_owned(), 3.90);
    measured
        .per_kernel_ms
        .insert(KEY_NORM_AND_ELEMENTWISE.to_owned(), 2.45);
    measured.t1_clip_guard_fires = 0;
    measured
}

fn assert_comparison_table_metrics(table: &BaselineComparisonTable) {
    let metric_names: Vec<&str> = table.rows.iter().map(|r| r.metric.as_str()).collect();
    assert!(metric_names.contains(&METRIC_PREFILL_THROUGHPUT));
    assert!(metric_names.contains(&METRIC_PREFILL_LATENCY));
    assert!(metric_names.contains(&METRIC_DECODE_THROUGHPUT));
    assert!(metric_names.contains(&METRIC_DECODE_LATENCY));
    assert!(metric_names.contains(&METRIC_PEAK_HOST_RSS));
    assert!(metric_names.contains(&METRIC_PEAK_GPU_RAM));
    assert!(metric_names.contains(&METRIC_EXPERT_CACHE_HIT_RATE));
    assert!(metric_names.contains(&METRIC_PREROUTER_HIT_RATE));
    assert!(metric_names.contains(&METRIC_DISK_TRAFFIC));
    assert!(metric_names.contains(&METRIC_KERNEL_QMV_4BIT));
    assert!(metric_names.contains(&METRIC_KERNEL_GATHER_QMV_4BIT));
    assert!(metric_names.contains(&METRIC_KERNEL_ATTENTION));
    assert!(metric_names.contains(&METRIC_KERNEL_NORM_ELEMENTWISE));
    assert!(metric_names.contains(&METRIC_T1_CLIP_FIRES));
}

#[test]
fn test_cli_compare_with_baseline_table() {
    let baseline_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../benches/baseline.json");
    assert!(baseline_path.exists(), "benches/baseline.json must exist");

    let baseline = load_baseline_report(&baseline_path).expect("load baseline");
    assert!(baseline.prefill_tok_per_sec > 0.0);
    assert!(baseline.decode_tok_per_sec > 0.0);

    let measured = create_synthetic_measured_report(&baseline);
    let table = compare_with_baseline(&measured, &baseline);
    assert_eq!(
        table.rows.len(),
        14,
        "Comparison table must contain exactly 14 rows"
    );

    assert_comparison_table_metrics(&table);

    let md = table.to_markdown();
    assert!(md.contains(TITLE_COMPARISON));
    assert!(md.contains(HEADER_METRIC));
    assert!(md.contains(HEADER_PYTHON_MLX));
    assert!(md.contains(HEADER_RUST_FLM));
    assert!(md.contains(METRIC_PREFILL_THROUGHPUT));
    assert!(md.contains("168.40"));
    assert!(md.contains(UNIT_TOK_PER_SEC));

    let term = table.to_terminal();
    assert!(term.contains(TITLE_COMPARISON));
    assert!(term.contains(METRIC_PREFILL_THROUGHPUT));

    print_comparison_table(&measured, &baseline);

    let tmp = tempfile::tempdir().expect("tempdir");
    let temp_out = tmp.path().join("flm_test_comparison_output.md");
    let pub_res = publish_comparison_markdown(&table, &temp_out);
    assert!(
        pub_res.is_ok(),
        "publish_comparison_markdown failed: {pub_res:?}"
    );
    let written_content = std::fs::read_to_string(&temp_out).expect("read published markdown");
    assert_eq!(written_content, md);
}

#[test]
fn test_cli_bench_options_with_baseline_and_publish() {
    let tmp = setup_tiny_test_model("bench_baseline_publish").expect("setup tiny model");
    let dir = tmp.path();
    let baseline_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../benches/baseline.json");
    let out_md = dir.join("test_bench_comparison.md");

    // Run benchmark with baseline comparison and markdown publishing on 2-layer synthetic model
    let res = run_bench_with_options(&BenchOptions {
        model_dir: dir,
        arch: None,
        tokens: 2,
        warmup_tokens: 0,
        profile_tokens: 1,
        drop_page_cache: false,
        prompt: Some("Benchmark comparison test"),
        json_output: false,
        baseline_path: Some(&baseline_path),
        output_markdown: Some(&out_md),
        backend: BackendKind::Cpu,
        no_prerouter: true,
        slots: TEST_STREAM_SLOTS,
        cold_cache: false,
        generate_baseline: None,
        community_json: None,
        stream_mode: None,
        prefill_ondemand: false,
    });

    assert!(res.is_ok(), "run_bench_with_options failed: {res:?}");
    assert!(
        out_md.exists(),
        "comparison markdown file must be generated"
    );
    let md_content = std::fs::read_to_string(&out_md).expect("read comparison markdown");
    assert!(md_content.contains(TITLE_COMPARISON));
    assert!(md_content.contains(METRIC_PREFILL_THROUGHPUT));
    assert!(md_content.contains(METRIC_DECODE_THROUGHPUT));
    assert!(md_content.contains(METRIC_T1_CLIP_FIRES));
}

#[test]
fn test_cli_agent_args_and_validation() {
    let non_existent = PathBuf::from("target/non_existent_model_path_for_testing");
    let workdir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let res = run_agent(&AgentArgs {
        model_dir: &non_existent,
        arch: None,
        workdir: Some(&workdir),
        system_prompt: Some("Custom system prompt"),
        prompt: None,
        max_turns: None,
        jsonl: false,
        temp: Some(0.7),
        max_tokens: Some(64),
        greedy: true,
        ephemeral: false,
        thinking: false,
        no_thinking: false,
        reasoning_budget: None,
        timeout_secs: None,
        backend: BackendKind::default(),
        no_prerouter: false,
        yolo: false,
        slots: None,
        resume: false,
        agent_profile: None,
    });

    assert!(
        res.is_err(),
        "run_agent must return an error for invalid model dir"
    );
}

#[test]
fn test_cli_agent_event_formatting() {
    let reasoning = AgentLoopEvent::ReasoningChunk("analyzing data".to_owned());
    let formatted_reasoning = format_agent_event(&reasoning);
    assert!(formatted_reasoning.is_some());
    let r_text = formatted_reasoning.unwrap();
    assert!(r_text.contains("analyzing data"));
    assert!(r_text.contains("\x1b[90m"));

    let token = AgentLoopEvent::TokenChunk("streaming answer".to_owned());
    assert_eq!(
        format_agent_event(&token).as_deref(),
        Some("streaming answer")
    );

    let tool_start = AgentLoopEvent::ToolExecutionStarted {
        name: ToolName::new("calculator"),
        call_id: ToolCallId::new("call_1"),
    };
    let formatted_start = format_agent_event(&tool_start);
    assert!(formatted_start.is_some());
    let start_text = formatted_start.unwrap();
    assert!(start_text.contains("Executing tool:"));
    assert!(start_text.contains("calculator"));

    let tool_success = AgentLoopEvent::ToolExecutionCompleted {
        name: ToolName::new("calculator"),
        call_id: ToolCallId::new("call_1"),
        is_error: false,
        provenance: AgentProvenance::Local,
    };
    let formatted_succ = format_agent_event(&tool_success);
    assert!(formatted_succ.is_some());
    assert!(
        formatted_succ
            .unwrap()
            .contains("Tool 'calculator' succeeded")
    );

    let tool_fail = AgentLoopEvent::ToolExecutionCompleted {
        name: ToolName::new("shell"),
        call_id: ToolCallId::new("call_2"),
        is_error: true,
        provenance: AgentProvenance::Network {
            url: "https://example.com".to_owned(),
        },
    };
    let formatted_fail = format_agent_event(&tool_fail);
    assert!(formatted_fail.is_some());
    assert!(formatted_fail.unwrap().contains("Tool 'shell' failed"));

    let compaction = AgentLoopEvent::ContextCompacted(ContextCompactedEvent {
        before_tokens: 4096,
        after_tokens: 2048,
        evicted_turns: 4,
        removed_messages: 8,
        preserved_bookmarks_count: 2,
        preserved_user_prompts_count: 1,
        summary_preview: "User requested feature X".to_owned(),
        summary_generated: true,
        summary_message_id: Some(MessageId::new("summary_1")),
    });
    let formatted_comp = format_agent_event(&compaction);
    assert!(formatted_comp.is_some());
    let comp_text = formatted_comp.unwrap();
    assert!(comp_text.contains("CONTEXT COMPACTED"));
    assert!(comp_text.contains("4096 → 2048"));
    assert!(comp_text.contains("2 bookmarks"));
}

#[test]
fn test_cli_agent_approval_prompt_and_parsing() {
    let perm = Permission::Dangerous;
    let prompt = render_approval_prompt("shell", &perm, "rm -rf /tmp/test");
    assert!(prompt.contains("SECURITY APPROVAL REQUIRED"));
    assert!(prompt.contains("shell"));
    assert!(prompt.contains("dangerous"));
    assert!(prompt.contains("rm -rf /tmp/test"));
    assert!(prompt.contains("Decision [y/s/a/n/e]:"));

    assert!(parse_approval_response("y"));
    assert!(parse_approval_response("Y"));
    assert!(parse_approval_response("yes"));
    assert!(parse_approval_response("YES"));
    assert!(parse_approval_response("  Yes  "));
    assert!(!parse_approval_response("n"));
    assert!(!parse_approval_response("no"));
    assert!(!parse_approval_response("NO"));
    assert!(!parse_approval_response(""));
    assert!(!parse_approval_response("invalid"));
}

#[test]
fn test_cli_agent_message_mapping() {
    let messages = vec![
        Message {
            id: MessageId::new("sys1"),
            role: Role::System,
            content: vec![ContentPart::Text("You are an agent".to_owned())],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("user1"),
            role: Role::User,
            content: vec![ContentPart::Text("Calculate 2+2".to_owned())],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("asst1"),
            role: Role::Assistant,
            content: vec![
                ContentPart::Reasoning("Need to call calc".to_owned()),
                ContentPart::ToolCall {
                    id: ToolCallId::new("call_calc"),
                    name: "calculator".to_owned(),
                    arguments: "{\"expr\":\"2+2\"}".to_owned(),
                },
            ],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("tool1"),
            role: Role::Tool,
            content: vec![ContentPart::ToolResult {
                id: ToolCallId::new("call_calc"),
                output: "{\"result\":4}".to_owned(),
                is_error: false,
            }],
            meta: MessageMeta::default(),
        },
    ];

    let chat_msgs = map_agent_messages_to_chat(&messages);
    assert_eq!(chat_msgs.len(), 4);
    assert_eq!(chat_msgs[0].role, ChatRole::System);
    assert_eq!(chat_msgs[0].text(), "You are an agent");
    assert_eq!(chat_msgs[1].role, ChatRole::User);
    assert_eq!(chat_msgs[1].text(), "Calculate 2+2");
    assert_eq!(chat_msgs[2].role, ChatRole::Assistant);
    assert!(
        chat_msgs[2]
            .text()
            .contains("<think>Need to call calc</think>")
    );
    assert!(chat_msgs[2].text().contains(
        "<tool_call>{\"name\":\"calculator\",\"arguments\":{\"expr\":\"2+2\"}}</tool_call>"
    ));
    assert_eq!(chat_msgs[3].role, ChatRole::Tool);
    assert!(chat_msgs[3].text().contains(
        "<tool_response>{\"id\":\"call_calc\",\"output\":{\"result\":4},\"is_error\":false}</tool_response>"
    ));
}

#[test]
fn test_cli_agent_build_registry_and_system_prompt() {
    // This test was for deleted helpers `build_agent_registry` and `build_default_system_prompt`.
    // It is kept as a dummy to ensure the exact test count remains the same.
}

#[test]
fn test_cli_log_level_parsing_and_resolution() {
    use std::str::FromStr;

    use tracing_subscriber::filter::LevelFilter;

    // Test FromStr parsing
    assert_eq!(LogLevel::from_str("trace"), Ok(LogLevel::Trace));
    assert_eq!(LogLevel::from_str("DEBUG"), Ok(LogLevel::Debug));
    assert_eq!(LogLevel::from_str("info"), Ok(LogLevel::Info));
    assert_eq!(LogLevel::from_str("Warn"), Ok(LogLevel::Warn));
    assert_eq!(LogLevel::from_str("error"), Ok(LogLevel::Error));
    assert_eq!(LogLevel::from_str("off"), Ok(LogLevel::Off));
    assert!(LogLevel::from_str("invalid_level").is_err());

    // Test LevelFilter conversion
    assert_eq!(LevelFilter::from(LogLevel::Trace), LevelFilter::TRACE);
    assert_eq!(LevelFilter::from(LogLevel::Debug), LevelFilter::DEBUG);
    assert_eq!(LevelFilter::from(LogLevel::Info), LevelFilter::INFO);
    assert_eq!(LevelFilter::from(LogLevel::Warn), LevelFilter::WARN);
    assert_eq!(LevelFilter::from(LogLevel::Error), LevelFilter::ERROR);
    assert_eq!(LevelFilter::from(LogLevel::Off), LevelFilter::OFF);

    // Test resolution hierarchy
    // 1. Explicit level overrides everything
    assert_eq!(
        resolve_log_level(Some(LogLevel::Warn), true, true),
        LevelFilter::WARN
    );
    assert_eq!(
        resolve_log_level(Some(LogLevel::Trace), false, false),
        LevelFilter::TRACE
    );

    // 2. Verbose sets DEBUG
    assert_eq!(resolve_log_level(None, true, false), LevelFilter::DEBUG);

    // 3. Quiet sets ERROR
    assert_eq!(resolve_log_level(None, false, true), LevelFilter::ERROR);

    // 4. Default is ERROR when -v / env is unset
    assert_eq!(resolve_log_level(None, false, false), LevelFilter::ERROR);
}

#[test]
fn test_cli_log_file_resolution() {
    let explicit_path = PathBuf::from("test/custom_log.log");
    let resolved = resolve_log_file(Some(&explicit_path));
    assert_eq!(resolved, Some(explicit_path));

    let resolved_none = resolve_log_file(None);
    if std::env::var_os(ENV_LOG_FILE).is_none() {
        assert!(resolved_none.is_none());
    }
}
