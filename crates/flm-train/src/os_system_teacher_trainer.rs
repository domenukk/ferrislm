//! Execution engine and JSONL curation helpers for [`crate::os_system_teacher`].
//!
//! Separated from [`crate::os_system_teacher`] so every module stays well below the 1200-line ceiling.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use crate::{
    JsonlChatTurn, JsonlSftExample, SFT_IGNORE_INDEX, TinyCpuTrainer,
    os_system_teacher::{
        DEFAULT_OS_TEACHER_MAX_TOKENS, DEFAULT_OS_TEACHER_TEMPERATURE,
        OS_TEACHER_SFT_JSONL_FILENAME, OsLocalModelBridge, OsLocalModelRuntimeKind,
        OsModelAvailability, OsTeacherCompletion, OsTeacherDistilStrategy, OsTeacherError,
        OsTeacherGenerateRequest, OsTeacherPromptItem, OsTeacherResourcePlan,
        OsTeacherTrainReceipt, build_os_teacher_judge_request, parse_os_teacher_judge_verdict,
    },
    trajectory_curator::{
        ConversationTrajectory, CuratedSftTrajectoryExample, EnsembleSplitBranchRecord,
        EnsembleSplitTurnGroup, PostTrainMode, PreferencePairExample, TrajectoryDatasetCurator,
        TrajectoryRatingFilter, TrajectoryTurnRecord, TrajectoryTurnRole,
        audit_prompt_token_zero_gradient_leakage, forward_and_backward_masked_sft,
        run_preference_training_steps,
    },
};

/// Deterministic tokenizer callback mapping a teacher completion string into token IDs (`Vec<u32>`).
pub type CompletionTokenizerFn<'a> = &'a dyn Fn(&str) -> Vec<u32>;

/// Compute the pre-flight [`OsTeacherResourcePlan`] for training a student/adapter of `trainer` using an OS local model.
#[must_use]
pub fn plan_os_teacher_training_job(
    runtime_kind: OsLocalModelRuntimeKind,
    trainer: &TinyCpuTrainer,
    estimated_examples: usize,
    available_budget_bytes: u64,
) -> OsTeacherResourcePlan {
    let teacher_app_ram_bytes = runtime_kind.app_process_ram_overhead_bytes();
    let param_floats: usize = trainer
        .adapters
        .iter()
        .map(|a| a.lora_a.len() + a.lora_b.len())
        .sum::<usize>()
        + trainer.embeddings.len()
        + trainer.final_norm.len();
    let student_host_bytes_peak = (param_floats as u64)
        .saturating_mul(16)
        .saturating_add(2 * 1024 * 1024);
    let student_device_bytes_peak = student_host_bytes_peak;
    let scratch_disk_bytes = (estimated_examples.max(1) as u64).saturating_mul(4096);
    let total_app_ram_bytes_peak = teacher_app_ram_bytes.saturating_add(student_host_bytes_peak);
    let admitted = total_app_ram_bytes_peak <= available_budget_bytes;

    OsTeacherResourcePlan {
        teacher_app_ram_bytes,
        student_host_bytes_peak,
        student_device_bytes_peak,
        scratch_disk_bytes,
        total_app_ram_bytes_peak,
        available_budget_bytes,
        admitted,
    }
}

/// Rust-side orchestrator for OS local model distillation and preference training.
///
/// Harvests completions or preference judgments from any [`OsLocalModelBridge`]
/// (`iOS FoundationModels`, `Android AICore`, `macOS`, `Web`) and trains the local `flm` model/adapter.
#[derive(Debug, Clone)]
pub struct OsSystemTeacherTrainer {
    /// Distillation strategy (`SequenceSft`, `TeacherVsStudentPreference`, or `JudgeMultiBranchCandidates`).
    pub strategy: OsTeacherDistilStrategy,
    /// Number of gradient optimization steps to run on the student.
    pub steps: usize,
    /// Learning rate for student updates.
    pub learning_rate: f32,
    /// Available host/app memory budget in bytes (`jetsam` / `lmkd` floor).
    pub available_budget_bytes: u64,
    /// Optional directory to export curated `.jsonl` training artifacts.
    pub export_dir: Option<PathBuf>,
}

impl OsSystemTeacherTrainer {
    /// Create a new [`OsSystemTeacherTrainer`] with explicit parameters.
    #[must_use]
    pub const fn new(
        strategy: OsTeacherDistilStrategy,
        steps: usize,
        learning_rate: f32,
        available_budget_bytes: u64,
        export_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            strategy,
            steps,
            learning_rate,
            available_budget_bytes,
            export_dir,
        }
    }

    /// Reject any attempt to use an OS black-box runtime (`FoundationModels` / `AICore`) for raw logit distillation.
    ///
    /// # Errors
    /// Always returns [`OsTeacherError::RawLogitsUnsupportedByOsRuntime`] if `!runtime_kind.supports_raw_logits()`.
    pub fn verify_raw_logits_supported(
        runtime_kind: OsLocalModelRuntimeKind,
    ) -> Result<(), OsTeacherError> {
        if !runtime_kind.supports_raw_logits() {
            return Err(OsTeacherError::RawLogitsUnsupportedByOsRuntime(
                runtime_kind.as_str().to_owned(),
            ));
        }
        Ok(())
    }

    /// Execute end-to-end harvesting + on-device student training over `prompts` or `candidate_groups`.
    ///
    /// # Errors
    /// Returns [`OsTeacherError`] if the OS runtime is unavailable, the `ResourcePlan` is refused,
    /// generation/judging fails, or gradient optimization fails.
    pub fn run_training(
        &self,
        bridge: &dyn OsLocalModelBridge,
        trainer: &mut TinyCpuTrainer,
        prompts: &[OsTeacherPromptItem],
        candidate_groups: &[EnsembleSplitTurnGroup],
        tokenize_fn: CompletionTokenizerFn<'_>,
    ) -> Result<OsTeacherTrainReceipt, OsTeacherError> {
        let availability = bridge.probe_availability();
        let (runtime_kind, teacher_model_id) = match availability {
            OsModelAvailability::Available {
                runtime_kind,
                model_id,
                ..
            } => (runtime_kind, model_id),
            OsModelAvailability::Unavailable {
                runtime_kind,
                reason,
                detail,
            } => {
                return Err(OsTeacherError::RuntimeUnavailable {
                    runtime_kind: runtime_kind.as_str().to_owned(),
                    reason: reason.as_str().to_owned(),
                    detail,
                });
            }
        };

        let estimated_items = prompts.len().max(candidate_groups.len()).max(1);
        let resource_plan = plan_os_teacher_training_job(
            runtime_kind,
            trainer,
            estimated_items,
            self.available_budget_bytes,
        );
        if !resource_plan.admitted {
            return Err(OsTeacherError::ResourcePlanRefused {
                required_bytes: resource_plan.total_app_ram_bytes_peak,
                available_bytes: resource_plan.available_budget_bytes,
            });
        }

        match self.strategy {
            OsTeacherDistilStrategy::SequenceSft => self.run_sequence_sft(
                bridge,
                (runtime_kind, teacher_model_id, resource_plan),
                trainer,
                prompts,
                tokenize_fn,
            ),
            OsTeacherDistilStrategy::TeacherVsStudentPreference(mode) => self
                .run_teacher_vs_student_preference(
                    bridge,
                    (runtime_kind, teacher_model_id, resource_plan),
                    mode,
                    trainer,
                    prompts,
                    tokenize_fn,
                ),
            OsTeacherDistilStrategy::JudgeMultiBranchCandidates(mode) => self
                .run_judge_multi_branch_candidates(
                    bridge,
                    (runtime_kind, teacher_model_id, resource_plan),
                    mode,
                    trainer,
                    candidate_groups,
                ),
        }
    }

    fn run_sequence_sft(
        &self,
        bridge: &dyn OsLocalModelBridge,
        (runtime_kind, teacher_model_id, resource_plan): (
            OsLocalModelRuntimeKind,
            String,
            OsTeacherResourcePlan,
        ),
        trainer: &mut TinyCpuTrainer,
        prompts: &[OsTeacherPromptItem],
        tokenize_fn: CompletionTokenizerFn<'_>,
    ) -> Result<OsTeacherTrainReceipt, OsTeacherError> {
        if prompts.is_empty() {
            return Err(OsTeacherError::TrainingFailed(
                "prompts slice cannot be empty for SequenceSft".to_owned(),
            ));
        }

        let mut trajectories = Vec::with_capacity(prompts.len());
        for item in prompts {
            let gen_req = OsTeacherGenerateRequest {
                prompt_id: item.prompt_id.clone(),
                system_instructions: item.system_instructions.clone(),
                user_prompt: item.user_prompt.clone(),
                max_tokens: DEFAULT_OS_TEACHER_MAX_TOKENS,
                temperature: DEFAULT_OS_TEACHER_TEMPERATURE,
                response_json_schema: None,
            };
            let completion = bridge.generate_completion(&gen_req)?;
            let completion_tokens = tokenize_fn(&completion.completion_text);
            if completion_tokens.is_empty() {
                return Err(OsTeacherError::GenerationFailed {
                    prompt_id: item.prompt_id.clone(),
                    message: "tokenized OS teacher completion produced zero tokens".to_owned(),
                });
            }

            let turns = vec![
                TrajectoryTurnRecord {
                    turn_id: format!("{}:user", item.prompt_id),
                    role: TrajectoryTurnRole::User,
                    content: item.user_prompt.clone(),
                    token_ids: item.prompt_tokens.clone(),
                    tool_exit_code: None,
                    verification_passed: true,
                    diff_accepted: false,
                    user_starred: false,
                },
                TrajectoryTurnRecord {
                    turn_id: format!("{}:os_teacher", item.prompt_id),
                    role: TrajectoryTurnRole::Assistant,
                    content: completion.completion_text,
                    token_ids: completion_tokens,
                    tool_exit_code: Some(0),
                    verification_passed: true,
                    diff_accepted: true,
                    user_starred: true,
                },
            ];
            trajectories.push(ConversationTrajectory {
                conversation_id: format!("os_teacher:{}:{}", runtime_kind.as_str(), item.prompt_id),
                turns,
                ensemble_groups: Vec::new(),
            });
        }

        let curator =
            TrajectoryDatasetCurator::new(trajectories, TrajectoryRatingFilter::StarredOrAccepted);
        let sft_examples = curator.curate_sft_examples();
        let Some(first_example) = sft_examples.first() else {
            return Err(OsTeacherError::TrainingFailed(
                "TrajectoryDatasetCurator produced zero SFT examples from OS teacher".to_owned(),
            ));
        };

        let exported_sft_jsonl_path = if let Some(dir) = &self.export_dir {
            let out_file = dir.join(OS_TEACHER_SFT_JSONL_FILENAME);
            let exported_count = curator
                .write_curated_sft_jsonl(&out_file)
                .map_err(OsTeacherError::TrainingFailed)?;
            tracing::trace!(exported_count, path = %out_file.display(), "exported curated SFT JSONL");
            Some(out_file)
        } else {
            None
        };

        let leakage_audit = audit_prompt_token_zero_gradient_leakage(trainer, first_example)
            .map_err(OsTeacherError::TrainingFailed)?;

        let mut initial_loss = 0.0_f32;
        let mut final_loss = 0.0_f32;
        let steps_to_run = self.steps.max(1);
        let example_count_f32 = {
            let clamped = sft_examples.len().min(usize::from(u16::MAX));
            let bytes = clamped.to_le_bytes();
            f32::from(u16::from_le_bytes([bytes[0], bytes[1]])).max(1.0)
        };

        for step in 0..steps_to_run {
            let mut step_loss_sum = 0.0_f32;
            for ex in &sft_examples {
                let (loss, grads, _) = forward_and_backward_masked_sft(
                    trainer,
                    &ex.input_ids,
                    &ex.target_ids,
                    &ex.label_mask,
                )
                .map_err(OsTeacherError::TrainingFailed)?;
                step_loss_sum += loss;
                trainer.apply_sgd_step(&grads, self.learning_rate);
            }
            let mean_loss = step_loss_sum / example_count_f32;
            if step == 0 {
                initial_loss = mean_loss;
            }
            final_loss = mean_loss;
        }

        Ok(OsTeacherTrainReceipt {
            runtime_kind,
            teacher_model_id,
            strategy: OsTeacherDistilStrategy::SequenceSft,
            resource_plan,
            harvested_examples_count: sft_examples.len(),
            steps_completed: steps_to_run,
            initial_loss,
            final_loss,
            preference_report: None,
            prompt_leakage_audit: Some(leakage_audit),
            exported_sft_jsonl_path,
        })
    }

    fn run_teacher_vs_student_preference(
        &self,
        bridge: &dyn OsLocalModelBridge,
        (runtime_kind, teacher_model_id, resource_plan): (
            OsLocalModelRuntimeKind,
            String,
            OsTeacherResourcePlan,
        ),
        mode: PostTrainMode,
        trainer: &mut TinyCpuTrainer,
        prompts: &[OsTeacherPromptItem],
        tokenize_fn: CompletionTokenizerFn<'_>,
    ) -> Result<OsTeacherTrainReceipt, OsTeacherError> {
        if prompts.is_empty() {
            return Err(OsTeacherError::TrainingFailed(
                "prompts slice cannot be empty for TeacherVsStudentPreference".to_owned(),
            ));
        }

        let mut pairs = Vec::with_capacity(prompts.len());
        for item in prompts {
            if item.student_completion_tokens.is_empty() {
                return Err(OsTeacherError::TrainingFailed(format!(
                    "prompt '{}' is missing student_completion_tokens for TeacherVsStudentPreference",
                    item.prompt_id
                )));
            }
            let gen_req = OsTeacherGenerateRequest {
                prompt_id: item.prompt_id.clone(),
                system_instructions: item.system_instructions.clone(),
                user_prompt: item.user_prompt.clone(),
                max_tokens: DEFAULT_OS_TEACHER_MAX_TOKENS,
                temperature: DEFAULT_OS_TEACHER_TEMPERATURE,
                response_json_schema: None,
            };
            let teacher_completion = bridge.generate_completion(&gen_req)?;
            let y_win_tokens = tokenize_fn(&teacher_completion.completion_text);
            if y_win_tokens.is_empty() {
                return Err(OsTeacherError::GenerationFailed {
                    prompt_id: item.prompt_id.clone(),
                    message: "tokenized OS teacher winning completion is empty".to_owned(),
                });
            }

            pairs.push(PreferencePairExample {
                group_id: format!("os_vs_student:{}", item.prompt_id),
                prompt_tokens: item.prompt_tokens.clone(),
                y_win_tokens: y_win_tokens.clone(),
                y_lose_tokens: item.student_completion_tokens.clone(),
                prompt_label_mask: vec![0_u8; item.prompt_tokens.len()],
                win_label_mask: vec![1_u8; y_win_tokens.len()],
                lose_label_mask: vec![1_u8; item.student_completion_tokens.len()],
                from_ensemble_split_group: false,
            });
        }

        let steps_to_run = self.steps.max(1);
        let report =
            run_preference_training_steps(trainer, &pairs, mode, steps_to_run, self.learning_rate)
                .map_err(OsTeacherError::TrainingFailed)?;
        let initial_loss = report.steps.first().map_or(0.0, |s| s.objective_loss);
        let final_loss = report.steps.last().map_or(0.0, |s| s.objective_loss);

        Ok(OsTeacherTrainReceipt {
            runtime_kind,
            teacher_model_id,
            strategy: OsTeacherDistilStrategy::TeacherVsStudentPreference(mode),
            resource_plan,
            harvested_examples_count: pairs.len(),
            steps_completed: steps_to_run,
            initial_loss,
            final_loss,
            preference_report: Some(report),
            prompt_leakage_audit: None,
            exported_sft_jsonl_path: None,
        })
    }

    fn run_judge_multi_branch_candidates(
        &self,
        bridge: &dyn OsLocalModelBridge,
        (runtime_kind, teacher_model_id, resource_plan): (
            OsLocalModelRuntimeKind,
            String,
            OsTeacherResourcePlan,
        ),
        mode: PostTrainMode,
        trainer: &mut TinyCpuTrainer,
        candidate_groups: &[EnsembleSplitTurnGroup],
    ) -> Result<OsTeacherTrainReceipt, OsTeacherError> {
        if candidate_groups.is_empty() {
            return Err(OsTeacherError::TrainingFailed(
                "candidate_groups cannot be empty for JudgeMultiBranchCandidates".to_owned(),
            ));
        }

        let mut judged_groups = Vec::with_capacity(candidate_groups.len());
        for group in candidate_groups {
            let judge_req = build_os_teacher_judge_request(group);
            let completion = bridge.generate_completion(&judge_req)?;
            let verdict = parse_os_teacher_judge_verdict(group, &completion.completion_text)?;

            let updated_branches: Vec<EnsembleSplitBranchRecord> = group
                .branches
                .iter()
                .filter(|b| {
                    b.branch_index == verdict.winner_branch_index
                        || b.branch_index == verdict.loser_branch_index
                })
                .map(|b| {
                    let mut cloned = b.clone();
                    cloned.selected_as_winner = b.branch_index == verdict.winner_branch_index;
                    cloned
                })
                .collect();

            judged_groups.push(EnsembleSplitTurnGroup {
                group_id: group.group_id.clone(),
                prompt_text: group.prompt_text.clone(),
                prompt_tokens: group.prompt_tokens.clone(),
                branches: updated_branches,
                is_user_regeneration: group.is_user_regeneration,
            });
        }

        let curator = TrajectoryDatasetCurator::new(
            vec![ConversationTrajectory {
                conversation_id: format!("os_judged:{}", runtime_kind.as_str()),
                turns: Vec::new(),
                ensemble_groups: judged_groups,
            }],
            TrajectoryRatingFilter::AllHighSignal,
        );
        let pairs = curator.curate_preference_pairs();
        if pairs.is_empty() {
            return Err(OsTeacherError::TrainingFailed(
                "zero preference pairs produced from OS-judged candidate groups".to_owned(),
            ));
        }

        let steps_to_run = self.steps.max(1);
        let report =
            run_preference_training_steps(trainer, &pairs, mode, steps_to_run, self.learning_rate)
                .map_err(OsTeacherError::TrainingFailed)?;
        let initial_loss = report.steps.first().map_or(0.0, |s| s.objective_loss);
        let final_loss = report.steps.last().map_or(0.0, |s| s.objective_loss);

        Ok(OsTeacherTrainReceipt {
            runtime_kind,
            teacher_model_id,
            strategy: OsTeacherDistilStrategy::JudgeMultiBranchCandidates(mode),
            resource_plan,
            harvested_examples_count: pairs.len(),
            steps_completed: steps_to_run,
            initial_loss,
            final_loss,
            preference_report: Some(report),
            prompt_leakage_audit: None,
            exported_sft_jsonl_path: None,
        })
    }
}

/// Helper to build a single [`CuratedSftTrajectoryExample`] directly from prompt and teacher completion tokens
/// with `label_mask = 0` on prompt tokens and `label_mask = 1` on teacher completion tokens.
#[must_use]
pub fn build_os_teacher_sft_example(
    prompt_id: &str,
    prompt_tokens: &[u32],
    teacher_completion_tokens: &[u32],
) -> Option<CuratedSftTrajectoryExample> {
    if prompt_tokens.is_empty() || teacher_completion_tokens.is_empty() {
        return None;
    }
    let mut full_tokens = Vec::with_capacity(prompt_tokens.len() + teacher_completion_tokens.len());
    full_tokens.extend_from_slice(prompt_tokens);
    full_tokens.extend_from_slice(teacher_completion_tokens);

    let mut full_roles = Vec::with_capacity(full_tokens.len());
    full_roles.resize(prompt_tokens.len(), TrajectoryTurnRole::User);
    full_roles.resize(full_tokens.len(), TrajectoryTurnRole::Assistant);

    let seq_len = full_tokens.len() - 1;
    let input_ids: Vec<u32> = full_tokens.get(..seq_len)?.to_vec();
    let target_ids: Vec<u32> = full_tokens.get(1..)?.to_vec();
    let target_roles: Vec<TrajectoryTurnRole> = full_roles.get(1..)?.to_vec();

    let mut label_mask = Vec::with_capacity(seq_len);
    let mut labels = Vec::with_capacity(seq_len);
    let mut supervised_token_count = 0_usize;
    let mut masked_prompt_and_stdout_token_count = 0_usize;

    for (&tgt, &role) in target_ids.iter().zip(target_roles.iter()) {
        if role.is_supervised_assistant_or_tool_call() {
            label_mask.push(1_u8);
            labels.push(i32::from_le_bytes((tgt & 0x7FFF_FFFF).to_le_bytes()));
            supervised_token_count += 1;
        } else {
            label_mask.push(0_u8);
            labels.push(SFT_IGNORE_INDEX);
            masked_prompt_and_stdout_token_count += 1;
        }
    }

    Some(CuratedSftTrajectoryExample {
        conversation_id: prompt_id.to_owned(),
        input_ids,
        target_ids,
        labels,
        label_mask,
        target_roles,
        supervised_token_count,
        masked_prompt_and_stdout_token_count,
    })
}

/// Convert a batch of [`OsTeacherPromptItem`]s and [`OsTeacherCompletion`]s into [`JsonlSftExample`] records
/// ready for `flm finetune`.
#[must_use]
pub fn format_os_teacher_completions_as_jsonl(
    prompts: &[OsTeacherPromptItem],
    completions: &[OsTeacherCompletion],
) -> Vec<JsonlSftExample> {
    let by_id: BTreeMap<&str, &OsTeacherCompletion> = completions
        .iter()
        .map(|c| (c.prompt_id.as_str(), c))
        .collect();
    let mut out = Vec::with_capacity(prompts.len());
    for item in prompts {
        let Some(comp) = by_id.get(item.prompt_id.as_str()) else {
            continue;
        };
        let mut messages = Vec::with_capacity(3);
        if let Some(sys) = &item.system_instructions
            && !sys.trim().is_empty()
        {
            messages.push(JsonlChatTurn {
                role: "system".to_owned(),
                content: sys.clone(),
            });
        }
        messages.push(JsonlChatTurn {
            role: "user".to_owned(),
            content: item.user_prompt.clone(),
        });
        messages.push(JsonlChatTurn {
            role: "assistant".to_owned(),
            content: comp.completion_text.clone(),
        });
        out.push(JsonlSftExample { messages });
    }
    out
}

/// Write [`JsonlSftExample`] records harvested from an OS local model to `out_path`.
///
/// # Errors
/// Returns [`OsTeacherError::TrainingFailed`] if `examples` is empty or disk I/O fails.
pub fn write_os_teacher_jsonl_file(
    out_path: &Path,
    examples: &[JsonlSftExample],
) -> Result<usize, OsTeacherError> {
    use std::io::{BufWriter, Write};

    if examples.is_empty() {
        return Err(OsTeacherError::TrainingFailed(
            "cannot write empty OS teacher JsonlSftExample slice".to_owned(),
        ));
    }
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            OsTeacherError::TrainingFailed(format!("create_dir_all '{}': {e}", parent.display()))
        })?;
    }
    let file = std::fs::File::create(out_path).map_err(|e| {
        OsTeacherError::TrainingFailed(format!("create '{}': {e}", out_path.display()))
    })?;
    let mut writer = BufWriter::new(file);
    for ex in examples {
        let line = serde_json::to_string(ex)
            .map_err(|e| OsTeacherError::TrainingFailed(format!("serialize JSONL: {e}")))?;
        writeln!(writer, "{line}")
            .map_err(|e| OsTeacherError::TrainingFailed(format!("write JSONL line: {e}")))?;
    }
    writer
        .flush()
        .map_err(|e| OsTeacherError::TrainingFailed(format!("flush JSONL: {e}")))?;
    Ok(examples.len())
}
