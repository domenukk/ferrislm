// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `flm-ffi` unified in-app model benchmark runner (`L115.B.1`).
#![cfg(test)]

use flm_ffi::api::benchmark::{
    BenchmarkStreamSink, ModelBenchmarkConfig, ModelBenchmarkEvent, ModelBenchmarkPreset,
    cancel_model_benchmark, run_model_benchmark_native,
};

#[tokio::test]
async fn test_in_app_model_benchmark_emits_monotonic_phases_and_valid_report() {
    let spec = flm_testkit::TinyModelSpec {
        num_layers: 1,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let rt = flm_runtime::Runtime::with_dummy_engine(
        &spec.config_json_string(),
        flm_runtime::RuntimeOptions::default(),
    )
    .expect("dummy runtime must initialize");
    rt.engine()
        .model
        .ensure_graph_weights()
        .expect("ensure graph weights on dummy engine");
    flm_ffi::state::set_local_backend(Some(std::sync::Arc::new(flm_runtime::LocalBackend::new(
        rt,
    ))));

    let config: ModelBenchmarkConfig =
        ModelBenchmarkPreset::Quick16TokenProbe.into_config("edge0-8b");
    let (sink, mut rx) = BenchmarkStreamSink::channel();

    let report = run_model_benchmark_native(config.clone(), sink)
        .await
        .expect("benchmark stream must succeed");

    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }

    assert!(
        events.len() >= 19,
        "expected Warmup + Prefill + 16 DecodeToken + Completed events, got {}",
        events.len()
    );

    let mut saw_warmup = false;
    let mut saw_prefill = false;
    let mut last_decode_idx = 0_u32;
    let mut completed_report = None;

    for ev in &events {
        match ev {
            ModelBenchmarkEvent::Warmup(progress) => {
                assert!(!saw_prefill, "Warmup must precede Prefill");
                assert_eq!(progress.phase, "warmup");
                saw_warmup = true;
            }
            ModelBenchmarkEvent::Prefill(progress) => {
                assert!(saw_warmup, "Prefill must follow Warmup");
                assert_eq!(
                    last_decode_idx, 0,
                    "Prefill must precede DecodeToken events"
                );
                assert_eq!(progress.phase, "prefill");
                saw_prefill = true;
            }
            ModelBenchmarkEvent::DecodeToken {
                index,
                total,
                token_text,
                instantaneous_tok_per_s,
                rss_bytes,
                vram_bytes,
            } => {
                assert!(saw_prefill, "DecodeToken must follow Prefill");
                assert!(
                    completed_report.is_none(),
                    "DecodeToken must precede Completed"
                );
                assert_eq!(
                    *index,
                    last_decode_idx + 1,
                    "DecodeToken index must be monotonic"
                );
                assert_eq!(*total, config.decode_tokens);
                assert_ne!(token_text, "");
                assert!(*instantaneous_tok_per_s > 0.0);
                assert!(*rss_bytes > 0);
                assert!(*vram_bytes > 0);
                last_decode_idx = *index;
            }
            ModelBenchmarkEvent::Completed(rep) => {
                assert_eq!(
                    last_decode_idx, config.decode_tokens,
                    "Completed must arrive after all decode tokens"
                );
                completed_report = Some((**rep).clone());
            }
            ModelBenchmarkEvent::Cancelled { .. } => {
                panic!("unexpected Cancelled event in normal benchmark run");
            }
        }
    }

    let final_report =
        completed_report.expect("Completed(ModelBenchmarkReport) event must be emitted");
    assert_eq!(final_report.model_id, "edge0-8b");
    assert!(
        final_report.prefill_tok_per_s > 0.0,
        "prefill_tok_per_s must be non-zero, got {}",
        final_report.prefill_tok_per_s
    );
    assert!(
        final_report.decode_tok_per_s > 0.0,
        "decode_tok_per_s must be non-zero, got {}",
        final_report.decode_tok_per_s
    );
    assert!(final_report.ttft_ms > 0.0);
    assert!(final_report.itl_p10_ms > 0.0);
    assert!(final_report.itl_p50_ms >= final_report.itl_p10_ms);
    assert!(final_report.itl_p90_ms >= final_report.itl_p50_ms);
    assert!(final_report.itl_mpr >= 1.0);
    assert!(final_report.peak_rss_bytes > 0);
    assert!(final_report.peak_vram_bytes > 0);

    let pct_sum = final_report.phase_breakdown_sum_pct();
    assert!(
        (pct_sum - 100.0).abs() < 1e-6,
        "phase breakdown percentages must sum to 100%, got {pct_sum}"
    );
    assert!(
        final_report
            .markdown_receipt
            .contains("FerrisLM Model Benchmark Receipt")
    );
    assert!(final_report.json_receipt.contains("\"prefill_tok_per_s\""));
    assert_eq!(report, final_report);

    let cancelled = cancel_model_benchmark().expect("cancel_model_benchmark must succeed");
    assert!(
        cancelled,
        "cancel_model_benchmark should transition cancel flag from false to true"
    );
}
