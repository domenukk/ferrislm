// verification-level: V5
//! Acceptance test suite for `L119.B.3` (`TrajectoryDatasetCurator`, loss-masked SFT with `0.0`
//! prompt-token gradient leakage, and 8-step monotonic `ORPO`/`DPO` preference margin increase
//! over `MultiBranchDecodeGroup` split turns and user regenerations; `docs/design/training_and_quant.md` §9.2, §9.3, §9.5 T3).
#![cfg(test)]

pub use flm_train::{
    JsonlChatTurn, JsonlSftExample, LoraAdapterGradients, SFT_IGNORE_INDEX, TinyCpuTrainer,
    TinyLayerWeights, TinyTrainConfig, trajectory_curator,
};
use trajectory_curator::{
    DEFAULT_POST_TRAIN_LR, DEFAULT_POST_TRAIN_STEPS, PostTrainMode, TrajectoryDatasetCurator,
    TrajectoryRatingFilter, TrajectoryTurnRole, audit_prompt_token_zero_gradient_leakage,
    run_preference_training_steps,
};

/// Tiny model dimensions (`hidden_size = 64, num_layers = 2, vocab_size = 64`) keeping test RSS well below 50 MB.
const TEST_NUM_LAYERS: usize = 2;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 64;
const TEST_VOCAB_SIZE: usize = 64;
const TEST_LORA_RANK: usize = 4;
const TEST_LORA_SCALE: f32 = 2.0;
const TEST_SEED: u64 = 42;

#[test]
fn test_trajectory_curator_loss_masked_sft_zero_prompt_gradient_leakage()
-> Result<(), Box<dyn std::error::Error>> {
    let trajectories = TrajectoryDatasetCurator::default_high_signal_trajectories();
    let curator =
        TrajectoryDatasetCurator::new(trajectories, TrajectoryRatingFilter::StarredOrAccepted);

    let sft_examples = curator.curate_sft_examples();
    assert_eq!(
        sft_examples.len(),
        1,
        "expected 1 curated high-signal conversation example"
    );
    let example = sft_examples
        .first()
        .ok_or("missing first curated SFT example")?;

    // Verify failing tool turn (tokens [29, 30, 31], exit_code = Some(1)) was completely excluded
    for &tok in &example.target_ids {
        assert!(
            !(29..=31).contains(&tok),
            "failing tool turn token {tok} must be excluded from curated SFT sequence"
        );
    }

    // Verify exact role-based masking invariant:
    // label_mask == 1 strictly on Assistant and passing ToolCall;
    // label_mask == 0 and label == SFT_IGNORE_INDEX (-100) on System, User, and ToolStdout.
    assert!(example.supervised_token_count > 0);
    assert!(example.masked_prompt_and_stdout_token_count > 0);

    for ((&role, &mask_bit), &label_val) in example
        .target_roles
        .iter()
        .zip(example.label_mask.iter())
        .zip(example.labels.iter())
    {
        match role {
            TrajectoryTurnRole::System
            | TrajectoryTurnRole::User
            | TrajectoryTurnRole::ToolStdout => {
                assert_eq!(
                    mask_bit, 0,
                    "role {role:?} must have label_mask == 0 (never supervised)"
                );
                assert_eq!(
                    label_val, SFT_IGNORE_INDEX,
                    "role {role:?} must have label == SFT_IGNORE_INDEX (-100)"
                );
            }
            TrajectoryTurnRole::Assistant | TrajectoryTurnRole::ToolCall => {
                assert_eq!(
                    mask_bit, 1,
                    "passing role {role:?} must have label_mask == 1"
                );
                assert_ne!(
                    label_val, SFT_IGNORE_INDEX,
                    "passing role {role:?} must have unmasked target label"
                );
            }
        }
    }

    let config = TinyTrainConfig::new(
        TEST_NUM_LAYERS,
        TEST_HIDDEN_SIZE,
        TEST_INTERMEDIATE_SIZE,
        TEST_VOCAB_SIZE,
        TEST_LORA_RANK,
        TEST_LORA_SCALE,
    );
    let trainer = TinyCpuTrainer::new_seeded(config, TEST_SEED);
    let audit = audit_prompt_token_zero_gradient_leakage(&trainer, example)?;

    assert!(
        audit.max_prompt_or_stdout_logit_grad_abs.abs() < f32::EPSILON,
        "upstream gradient on prompt/system/tool_stdout tokens must be exact 0.0"
    );
    assert!(
        audit.prompt_only_adapter_grad_norm.abs() < f32::EPSILON,
        "LoRA adapter gradient norm when only prompt/stdout tokens are unmasked must be exact 0.0"
    );
    assert!(
        audit.mutated_prompt_target_loss_diff.abs() < f32::EPSILON,
        "perturbing target token IDs at label_mask == 0 positions must produce exact 0.0 loss change"
    );
    assert!(
        audit.mutated_prompt_target_grad_max_abs_diff.abs() < f32::EPSILON,
        "perturbing target token IDs at label_mask == 0 positions must produce exact 0.0 gradient leakage"
    );
    assert!(
        audit.supervised_adapter_grad_norm > 1.0e-4,
        "supervised assistant and passing tool-call completions must produce non-zero adapter gradients (got {})",
        audit.supervised_adapter_grad_norm
    );

    Ok(())
}

#[test]
fn test_orpo_and_dpo_monotonic_8_step_log_odds_preference_margin_increase()
-> Result<(), Box<dyn std::error::Error>> {
    let trajectories = TrajectoryDatasetCurator::default_high_signal_trajectories();
    let curator =
        TrajectoryDatasetCurator::new(trajectories, TrajectoryRatingFilter::StarredOrAccepted);

    let pairs = curator.curate_preference_pairs();
    assert_eq!(
        pairs.len(),
        3,
        "expected 2 preference pairs from 3-branch MultiBranchDecodeGroup split turn + 1 from user regeneration"
    );
    assert_eq!(
        pairs.iter().filter(|p| p.from_ensemble_split_group).count(),
        2,
        "expected 2 preference pairs from MultiBranchDecodeGroup"
    );
    assert_eq!(
        pairs
            .iter()
            .filter(|p| !p.from_ensemble_split_group)
            .count(),
        1,
        "expected 1 preference pair from user regeneration"
    );

    for pair in &pairs {
        assert!(
            pair.prompt_label_mask.iter().all(|&m| m == 0),
            "prompt_label_mask must be all 0"
        );
        assert!(
            pair.win_label_mask.iter().all(|&m| m == 1),
            "win_label_mask must be all 1"
        );
        assert!(
            pair.lose_label_mask.iter().all(|&m| m == 1),
            "lose_label_mask must be all 1"
        );
    }

    let config = TinyTrainConfig::new(
        TEST_NUM_LAYERS,
        TEST_HIDDEN_SIZE,
        TEST_INTERMEDIATE_SIZE,
        TEST_VOCAB_SIZE,
        TEST_LORA_RANK,
        TEST_LORA_SCALE,
    );

    // 1. Verify 8-step ORPO preference optimization
    let mut orpo_trainer = TinyCpuTrainer::new_seeded(config, TEST_SEED);
    let orpo_report = run_preference_training_steps(
        &mut orpo_trainer,
        &pairs,
        PostTrainMode::Orpo,
        DEFAULT_POST_TRAIN_STEPS,
        DEFAULT_POST_TRAIN_LR,
    )?;

    assert_eq!(orpo_report.steps.len(), DEFAULT_POST_TRAIN_STEPS);
    assert!(
        orpo_report.prompt_grad_leakage_max_abs.abs() < f32::EPSILON,
        "ORPO training must have 0.0 prompt-token gradient leakage"
    );
    assert!(
        orpo_report.is_strictly_monotonic_margin_increase,
        "ORPO log-odds preference margin must increase strictly monotonically across all 8 steps: {:?}",
        orpo_report
            .steps
            .iter()
            .map(|s| s.log_odds_margin)
            .collect::<Vec<_>>()
    );
    assert!(
        orpo_report.final_log_odds_margin > orpo_report.initial_log_odds_margin + 0.25,
        "ORPO final log-odds margin ({}) must exceed initial ({}) by > 0.25",
        orpo_report.final_log_odds_margin,
        orpo_report.initial_log_odds_margin
    );

    let first_orpo = orpo_report.steps.first().ok_or("missing step 0")?;
    let last_orpo = orpo_report.steps.last().ok_or("missing final step")?;
    assert!(
        last_orpo.objective_loss < first_orpo.objective_loss,
        "ORPO objective loss must decrease from step 0 ({}) to step 7 ({})",
        first_orpo.objective_loss,
        last_orpo.objective_loss
    );

    // 2. Verify 8-step anchored DPO preference optimization
    let mut dpo_trainer = TinyCpuTrainer::new_seeded(config, TEST_SEED);
    let dpo_report = run_preference_training_steps(
        &mut dpo_trainer,
        &pairs,
        PostTrainMode::Dpo,
        DEFAULT_POST_TRAIN_STEPS,
        DEFAULT_POST_TRAIN_LR,
    )?;

    assert_eq!(dpo_report.steps.len(), DEFAULT_POST_TRAIN_STEPS);
    assert!(
        dpo_report.prompt_grad_leakage_max_abs.abs() < f32::EPSILON,
        "DPO training must have 0.0 prompt-token gradient leakage"
    );
    assert!(
        dpo_report.is_strictly_monotonic_margin_increase,
        "DPO log-odds preference margin must increase strictly monotonically across all 8 steps: {:?}",
        dpo_report
            .steps
            .iter()
            .map(|s| s.log_odds_margin)
            .collect::<Vec<_>>()
    );
    let first_dpo = dpo_report.steps.first().ok_or("missing step 0")?;
    let last_dpo = dpo_report.steps.last().ok_or("missing final step")?;
    assert!(
        last_dpo.objective_loss < first_dpo.objective_loss,
        "DPO objective loss must decrease from step 0 ({}) to step 7 ({})",
        first_dpo.objective_loss,
        last_dpo.objective_loss
    );

    Ok(())
}

#[test]
fn test_curator_jsonl_export_and_cli_mode_parsing() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(PostTrainMode::parse_cli_str("sft")?, PostTrainMode::Sft);
    assert_eq!(PostTrainMode::parse_cli_str("ORPO")?, PostTrainMode::Orpo);
    assert_eq!(PostTrainMode::parse_cli_str("dpo")?, PostTrainMode::Dpo);
    assert!(PostTrainMode::parse_cli_str("unknown_mode").is_err());

    assert_eq!(
        TrajectoryRatingFilter::parse_cli_str("starred_or_accepted")?,
        TrajectoryRatingFilter::StarredOrAccepted
    );
    assert_eq!(
        TrajectoryRatingFilter::parse_cli_str("passing_tool_runs")?,
        TrajectoryRatingFilter::PassingToolRunsOnly
    );
    assert!(TrajectoryRatingFilter::parse_cli_str("invalid_filter").is_err());

    let tmp_dir = tempfile::tempdir()?;
    let snapshot_json = tmp_dir.path().join("trajectories_snapshot.json");
    let raw_json = serde_json::to_string_pretty(
        &TrajectoryDatasetCurator::default_high_signal_trajectories(),
    )?;
    std::fs::write(&snapshot_json, raw_json)?;

    let loaded_curator = TrajectoryDatasetCurator::load_or_default(
        &snapshot_json,
        TrajectoryRatingFilter::StarredOrAccepted,
    )?;
    let out_jsonl = tmp_dir.path().join("curated_sft.jsonl");
    let written = loaded_curator.write_curated_sft_jsonl(&out_jsonl)?;
    assert_eq!(written, 1);
    assert_eq!(
        TrajectoryDatasetCurator::count_jsonl_records(&out_jsonl)?,
        1
    );

    Ok(())
}

#[test]
fn test_l166_b2_binary_redb_trajectory_curator_and_snapshot_loading()
-> Result<(), Box<dyn std::error::Error>> {
    use flm_train::trajectory_curator::{DEFAULT_TRAJECTORY_REDB_FILENAME, REDB_FILE_MAGIC};

    let tmp_dir = tempfile::tempdir()?;
    let redb_path = tmp_dir.path().join(DEFAULT_TRAJECTORY_REDB_FILENAME);

    let baseline = TrajectoryDatasetCurator::new(
        TrajectoryDatasetCurator::default_high_signal_trajectories(),
        TrajectoryRatingFilter::StarredOrAccepted,
    );
    let written_count = baseline.write_redb_file(&redb_path)?;
    assert_eq!(written_count, 1);

    let raw_bytes = std::fs::read(&redb_path)?;
    assert!(
        raw_bytes.starts_with(&REDB_FILE_MAGIC),
        "written trajectories.redb must begin with 9-byte redb magic header"
    );

    // Load from explicit trajectories.redb path and from parent directory
    let loaded_from_file = TrajectoryDatasetCurator::load_or_default(
        &redb_path,
        TrajectoryRatingFilter::StarredOrAccepted,
    )?;
    assert_eq!(loaded_from_file.trajectories().len(), 1);
    assert_eq!(loaded_from_file.curate_sft_examples().len(), 1);
    assert_eq!(loaded_from_file.curate_preference_pairs().len(), 3);

    let loaded_from_dir = TrajectoryDatasetCurator::load_or_default(
        tmp_dir.path(),
        TrajectoryRatingFilter::StarredOrAccepted,
    )?;
    assert_eq!(
        loaded_from_dir.trajectories(),
        loaded_from_file.trajectories()
    );

    // Also verify parsing a ConversationTree snapshot embedded inside a redb binary page
    let mut tree_redb = Vec::from(REDB_FILE_MAGIC);
    tree_redb.resize(4096, 0_u8);
    let tree_json = serde_json::json!({
        "conversation_id": "conv_from_redb_snapshot",
        "root": "msg_1",
        "cursor": "msg_2",
        "nodes": {
            "msg_1": {
                "id": "msg_1",
                "created_at": 100,
                "execution_status": "completed",
                "message": {
                    "role": "user",
                    "content": [{"Text": "Explain QLoRA 4-bit adapter fine-tuning"}]
                }
            },
            "msg_2": {
                "id": "msg_2",
                "created_at": 101,
                "execution_status": "completed",
                "message": {
                    "role": "assistant",
                    "content": [{"Text": "QLoRA freezes 4-bit base weights and updates low-rank A and B matrices."}]
                }
            }
        }
    });
    tree_redb.extend_from_slice(&serde_json::to_vec(&tree_json)?);
    tree_redb.resize(8192, 0_u8);

    let tree_curator = TrajectoryDatasetCurator::from_redb_bytes(
        &tree_redb,
        TrajectoryRatingFilter::StarredOrAccepted,
    )?;
    assert_eq!(tree_curator.trajectories().len(), 1);
    assert_eq!(
        tree_curator.trajectories()[0].conversation_id,
        "conv_from_redb_snapshot"
    );
    let curated_sft = tree_curator.curate_sft_examples();
    assert_eq!(curated_sft.len(), 1);
    assert!(curated_sft[0].supervised_token_count > 0);
    assert!(curated_sft[0].masked_prompt_and_stdout_token_count > 0);

    // Corrupted redb file without valid records must fail loudly
    let corrupt_path = tmp_dir.path().join("corrupt.redb");
    std::fs::write(&corrupt_path, b"redb\x1a\x0a\r\n\x00not_json_pages")?;
    assert!(
        TrajectoryDatasetCurator::load_or_default(
            &corrupt_path,
            TrajectoryRatingFilter::StarredOrAccepted
        )
        .is_err(),
        "corrupted redb file with zero valid trajectory records must return Err"
    );

    Ok(())
}
