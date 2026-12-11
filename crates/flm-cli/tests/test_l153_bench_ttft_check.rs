// verification-level: V5
//! Acceptance tests for `flm bench ttft --check` ratio targets (`L153.G.4`).
#![cfg(test)]

use std::time::Duration;

use flm_cli::{
    CHUNK_SIZE_256, CHUNK_SIZE_2048, MAX_TURN2_TO_TURN1_TTFT_RATIO,
    MAX_WARM_LAUNCH_PIPELINE_COMPILES, MIN_CHUNK_2048_TO_256_THROUGHPUT_RATIO,
    TtftBenchMeasurement, TtftRatioTargetKind, TtftRatioTargetSpec, evaluate_ttft_ratio_targets,
    run_ttft_bench_check, run_ttft_bench_check_from_json_path,
};
use flm_runtime::{ReuseOutcome, TtftBreakdown};

const TURN1_PROMPT_TOKENS: u32 = 64;
const TURN1_REUSED_TOKENS: u32 = 0;
const LATER_TURN_PROMPT_TOKENS: u32 = 192;
const LATER_TURN_REUSED_TOKENS: u32 = 128;
const PREPARE_MS: u64 = 2;
const LOOKUP_MS: u64 = 1;
const RESTORE_MS: u64 = 1;
const FIRST_SAMPLE_MS: u64 = 2;
const TURN1_PREFILL_MS: u64 = 34;
const PASSING_TURN2_PREFILL_MS: u64 = 42;
const FAILING_TURN2_PREFILL_MS: u64 = 70;
const WARM_LAUNCH_PASSING_COMPILES: u32 = 0;
const WARM_LAUNCH_FAILING_COMPILES: u32 = 3;
const CHUNK_256_PREFILL_MS: u64 = 40;
const PASSING_CHUNK_2048_PREFILL_MS: u64 = 64;
const FAILING_CHUNK_2048_PREFILL_MS: u64 = 160;
const SINGLE_CHUNK: u32 = 1;
const SINGLE_HOST_SYNC: u32 = 1;
const RATIO_EPSILON: f64 = 1e-6;
const JSON_FIXTURE_FILENAME: &str = "ttft_measurement_fixture.json";

const fn make_breakdown(
    prompt_tokens: u32,
    reused_tokens: u32,
    reuse_outcome: ReuseOutcome,
    prefill_ms: u64,
    pipeline_compiles: u32,
) -> TtftBreakdown {
    TtftBreakdown {
        mount: Duration::ZERO,
        warm_up_wait: Duration::ZERO,
        prepare: Duration::from_millis(PREPARE_MS),
        prefix_lookup: Duration::from_millis(LOOKUP_MS),
        restore: Duration::from_millis(RESTORE_MS),
        prefill: Duration::from_millis(prefill_ms),
        first_sample: Duration::from_millis(FIRST_SAMPLE_MS),
        prompt_tokens,
        reused_tokens,
        reuse_outcome,
        pipeline_compiles,
        host_syncs: SINGLE_HOST_SYNC,
        prefill_chunks: SINGLE_CHUNK,
    }
}

fn build_passing_measurement() -> TtftBenchMeasurement {
    TtftBenchMeasurement {
        turn1_breakdown: make_breakdown(
            TURN1_PROMPT_TOKENS,
            TURN1_REUSED_TOKENS,
            ReuseOutcome::Cold,
            TURN1_PREFILL_MS,
            WARM_LAUNCH_PASSING_COMPILES,
        ),
        later_turn_breakdowns: vec![make_breakdown(
            LATER_TURN_PROMPT_TOKENS,
            LATER_TURN_REUSED_TOKENS,
            ReuseOutcome::AnchorRestore {
                anchor_position: LATER_TURN_REUSED_TOKENS,
            },
            PASSING_TURN2_PREFILL_MS,
            WARM_LAUNCH_PASSING_COMPILES,
        )],
        warm_launch_breakdown: make_breakdown(
            TURN1_PROMPT_TOKENS,
            TURN1_REUSED_TOKENS,
            ReuseOutcome::Cold,
            TURN1_PREFILL_MS,
            WARM_LAUNCH_PASSING_COMPILES,
        ),
        chunk_256_breakdown: make_breakdown(
            CHUNK_SIZE_256,
            TURN1_REUSED_TOKENS,
            ReuseOutcome::Cold,
            CHUNK_256_PREFILL_MS,
            WARM_LAUNCH_PASSING_COMPILES,
        ),
        chunk_2048_breakdown: make_breakdown(
            CHUNK_SIZE_2048,
            TURN1_REUSED_TOKENS,
            ReuseOutcome::Cold,
            PASSING_CHUNK_2048_PREFILL_MS,
            WARM_LAUNCH_PASSING_COMPILES,
        ),
        is_resident_model: true,
    }
}

#[test]
fn test_l153_bench_ttft_check_passes_all_normative_targets_and_json_roundtrip() {
    let spec = TtftRatioTargetSpec::normative();
    assert!(
        (spec.max_turn2_to_turn1_ttft_ratio - MAX_TURN2_TO_TURN1_TTFT_RATIO).abs() < RATIO_EPSILON
    );
    assert_eq!(
        spec.max_warm_launch_pipeline_compiles,
        MAX_WARM_LAUNCH_PIPELINE_COMPILES
    );
    assert!(
        (spec.min_chunk_2048_to_256_throughput_ratio - MIN_CHUNK_2048_TO_256_THROUGHPUT_RATIO)
            .abs()
            < RATIO_EPSILON
    );

    let measurement = build_passing_measurement();
    let report = run_ttft_bench_check(&measurement).expect("passing fixture must pass --check");
    assert!(report.passed());
    assert_eq!(report.violations.len(), 0);
    assert!(report.max_turn2_to_turn1_ttft_ratio <= MAX_TURN2_TO_TURN1_TTFT_RATIO);
    assert_eq!(
        report.warm_launch_pipeline_compiles,
        MAX_WARM_LAUNCH_PIPELINE_COMPILES
    );
    assert!(report.chunk_2048_to_256_throughput_ratio >= MIN_CHUNK_2048_TO_256_THROUGHPUT_RATIO);

    let tmp_dir = tempfile::tempdir().expect("tempdir creation must succeed");
    let json_path = tmp_dir.path().join(JSON_FIXTURE_FILENAME);
    let serialized = serde_json::to_string_pretty(&measurement).expect("serialize fixture");
    std::fs::write(&json_path, serialized).expect("write fixture json");
    let from_json = run_ttft_bench_check_from_json_path(&json_path).expect("json check must pass");
    assert_eq!(from_json, report);
}

#[test]
fn test_l153_bench_ttft_check_fails_when_turn2_ttft_ratio_exceeds_bound() {
    let mut measurement = build_passing_measurement();
    measurement.later_turn_breakdowns = vec![make_breakdown(
        LATER_TURN_PROMPT_TOKENS,
        LATER_TURN_REUSED_TOKENS,
        ReuseOutcome::AnchorRestore {
            anchor_position: LATER_TURN_REUSED_TOKENS,
        },
        FAILING_TURN2_PREFILL_MS,
        WARM_LAUNCH_PASSING_COMPILES,
    )];

    let report = evaluate_ttft_ratio_targets(&measurement, &TtftRatioTargetSpec::normative());
    assert!(!report.passed());
    assert_eq!(report.violations.len(), 1);
    assert_eq!(
        report.violations[0].target,
        TtftRatioTargetKind::Turn2ToTurn1TtftRatio
    );
    assert!(report.violations[0].measured > MAX_TURN2_TO_TURN1_TTFT_RATIO);

    let check_err = run_ttft_bench_check(&measurement)
        .expect_err("turn >= 2 TTFT > 1.5x turn 1 must fail --check");
    assert!(check_err.to_string().contains("normalized TTFT ratio"));
}

#[test]
fn test_l153_bench_ttft_check_fails_when_warm_launch_compiles_nonzero() {
    let mut measurement = build_passing_measurement();
    measurement.warm_launch_breakdown.pipeline_compiles = WARM_LAUNCH_FAILING_COMPILES;

    let report = evaluate_ttft_ratio_targets(&measurement, &TtftRatioTargetSpec::normative());
    assert!(!report.passed());
    assert_eq!(report.violations.len(), 1);
    assert_eq!(
        report.violations[0].target,
        TtftRatioTargetKind::WarmLaunchZeroCompiles
    );
    assert_eq!(
        report.warm_launch_pipeline_compiles,
        WARM_LAUNCH_FAILING_COMPILES
    );

    let check_err = run_ttft_bench_check(&measurement)
        .expect_err("warm-launch pipeline_compiles > 0 must fail --check");
    assert!(check_err.to_string().contains("pipeline compiles"));
}

#[test]
fn test_l153_bench_ttft_check_fails_when_resident_chunk_2048_throughput_below_4x() {
    let mut measurement = build_passing_measurement();
    measurement.chunk_2048_breakdown = make_breakdown(
        CHUNK_SIZE_2048,
        TURN1_REUSED_TOKENS,
        ReuseOutcome::Cold,
        FAILING_CHUNK_2048_PREFILL_MS,
        WARM_LAUNCH_PASSING_COMPILES,
    );

    let report = evaluate_ttft_ratio_targets(&measurement, &TtftRatioTargetSpec::normative());
    assert!(!report.passed());
    assert_eq!(report.violations.len(), 1);
    assert_eq!(
        report.violations[0].target,
        TtftRatioTargetKind::ResidentChunk2048ThroughputRatio
    );
    assert!(report.chunk_2048_to_256_throughput_ratio < MIN_CHUNK_2048_TO_256_THROUGHPUT_RATIO);

    let check_err = run_ttft_bench_check(&measurement)
        .expect_err("resident chunk-2048 throughput < 4x chunk-256 must fail --check");
    assert!(check_err.to_string().contains("prefill throughput ratio"));

    measurement.is_resident_model = false;
    let non_resident_report =
        run_ttft_bench_check(&measurement).expect("non-resident model should pass");
    assert!(non_resident_report.passed());
}
