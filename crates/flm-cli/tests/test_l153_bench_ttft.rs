// verification-level: V5
//! Acceptance tests for `flm bench ttft` scripted chat benchmark (`L153.G.1`).
#![cfg(test)]

use std::error::Error;

use flm_cli::{
    ALL_STAGES, BackendKind, TTFT_STAGE_TOOL_LOOP_STEPS, TTFT_STAGE_TURN5_TURNS,
    TtftBenchMprRecord, TtftBenchStage, run_ttft_scripted_chat_bench, validate_ttft_mpr_record,
};
use flm_runtime::ReuseOutcome;

const FIXTURE_VOCAB_SIZE: usize = flm_testkit::tiny_tokenizer::TINY_MODEL_VOCAB_SIZE;
const FIXTURE_NUM_LAYERS: usize = 2;
const FIXTURE_INTERMEDIATE_SIZE: usize = 128;
const EXPECTED_TOTAL_REQUESTS: usize =
    1 + 1 + 1 + TTFT_STAGE_TURN5_TURNS + TTFT_STAGE_TOOL_LOOP_STEPS + 1;
const TEMP_PREFIX: &str = "flm_test_l153_bench_ttft_";
const BENCHES_DIR: &str = "benches";
const MPR_DIR: &str = "mpr";
const MPR_FILENAME: &str = "ttft_tiny_lavapipe.json";

fn setup_tiny_model_dir() -> Result<tempfile::TempDir, Box<dyn Error>> {
    let temp_dir = tempfile::Builder::new().prefix(TEMP_PREFIX).tempdir()?;
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: FIXTURE_VOCAB_SIZE,
        num_layers: FIXTURE_NUM_LAYERS,
        intermediate_size: FIXTURE_INTERMEDIATE_SIZE,
        ..Default::default()
    };
    spec.create_in_dir(temp_dir.path())?;
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size)?;
    let config_path = temp_dir.path().join("config.json");
    let config_str = std::fs::read_to_string(&config_path)?;
    let mut config_val: serde_json::Value = serde_json::from_str(&config_str)?;
    config_val["max_position_embeddings"] = serde_json::json!(131_072);
    std::fs::write(&config_path, serde_json::to_string_pretty(&config_val)?)?;
    Ok(temp_dir)
}

const fn has_valid_reuse_outcome(outcome: &ReuseOutcome) -> bool {
    matches!(
        outcome,
        ReuseOutcome::Extension
            | ReuseOutcome::AnchorRestore { .. }
            | ReuseOutcome::Truncated { .. }
            | ReuseOutcome::CrossSessionFork
            | ReuseOutcome::Miss { .. }
            | ReuseOutcome::Cold
    )
}

#[test]
fn test_l153_bench_ttft_runs_scripted_chat_stages_and_validates_mpr_schema() {
    let temp_dir = setup_tiny_model_dir().expect("setup tiny model dir");
    let mpr_dir = temp_dir.path().join(BENCHES_DIR).join(MPR_DIR);
    std::fs::create_dir_all(&mpr_dir).expect("create benches/mpr directory");
    let mpr_path = mpr_dir.join(MPR_FILENAME);

    let record =
        run_ttft_scripted_chat_bench(temp_dir.path(), BackendKind::Vulkan, Some(&mpr_path))
            .expect("run_ttft_scripted_chat_bench must succeed on tiny model under Lavapipe");

    assert!(
        mpr_path.is_file(),
        "MPR record must be written under benches/mpr/"
    );
    let raw_json = std::fs::read_to_string(&mpr_path).expect("read written MPR JSON");
    let loaded: TtftBenchMprRecord =
        serde_json::from_str(&raw_json).expect("deserialize TtftBenchMprRecord from JSON");
    assert_eq!(loaded.mpr.id, record.mpr.id);
    assert_eq!(loaded.total_requests, record.total_requests);
    assert_eq!(loaded.stages.len(), record.stages.len());
    for (l_stage, r_stage) in loaded.stages.iter().zip(record.stages.iter()) {
        assert_eq!(l_stage.stage, r_stage.stage);
        assert_eq!(l_stage.request_count, r_stage.request_count);
        assert!(
            (l_stage.total_ttft_ms - r_stage.total_ttft_ms).abs() < 1e-3,
            "total_ttft_ms mismatch for stage {:?}: {} vs {}",
            l_stage.stage,
            l_stage.total_ttft_ms,
            r_stage.total_ttft_ms
        );
    }

    validate_ttft_mpr_record(&loaded)
        .expect("loaded TtftBenchMprRecord must pass schema validation");
    assert!(
        loaded.mpr.missing_fields().is_empty(),
        "MPR schema must have zero missing fields"
    );

    for required_stage in ALL_STAGES {
        assert!(
            loaded.stages.iter().any(|s| s.stage == required_stage),
            "scripted benchmark must include stage `{}`",
            required_stage.as_str()
        );
    }
    assert_eq!(loaded.stages.len(), ALL_STAGES.len());
    assert_eq!(loaded.total_requests, EXPECTED_TOTAL_REQUESTS);

    for stage_result in &loaded.stages {
        assert_eq!(stage_result.request_count, stage_result.breakdowns.len());
        match stage_result.stage {
            TtftBenchStage::ColdLaunch
            | TtftBenchStage::WarmLaunch
            | TtftBenchStage::Turn1
            | TtftBenchStage::Paste16k => {
                assert_eq!(stage_result.request_count, 1);
            }
            TtftBenchStage::Turn5 => {
                assert_eq!(stage_result.request_count, TTFT_STAGE_TURN5_TURNS);
            }
            TtftBenchStage::ToolLoop10Step => {
                assert_eq!(stage_result.request_count, TTFT_STAGE_TOOL_LOOP_STEPS);
            }
        }
        for breakdown in &stage_result.breakdowns {
            assert!(
                breakdown.prompt_tokens > 0,
                "every request in stage `{}` must record prompt_tokens > 0",
                stage_result.stage.as_str()
            );
            assert!(
                has_valid_reuse_outcome(&breakdown.reuse_outcome),
                "every request in stage `{}` must record a ReuseOutcome",
                stage_result.stage.as_str()
            );
        }
    }

    let mut missing_tool_loop = loaded;
    missing_tool_loop
        .stages
        .retain(|s| s.stage != TtftBenchStage::ToolLoop10Step);
    missing_tool_loop.total_requests = missing_tool_loop
        .stages
        .iter()
        .map(|s| s.breakdowns.len())
        .sum();
    let err = validate_ttft_mpr_record(&missing_tool_loop)
        .expect_err("dropping tool_loop_10_step stage must fail stage-coverage validation");
    assert!(err.to_string().contains("tool_loop_10_step"));
}
