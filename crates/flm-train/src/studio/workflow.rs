#![forbid(unsafe_code)]
//! Pre-flight `ResourcePlan` admission and real execution workflows (`PretrainFromScratch`,
//! `TeacherStudentDistil`, `PostTrainChats`, `FineTuneCheckpoint`) for Training Studio (`L181.A`).

use std::path::{Path, PathBuf};

use flm_common::{
    policy::DeviceProfile,
    resource_plan::{
        Admission, ArchiveHeaderSummary, DEFAULT_JOB_HEADROOM_BYTES, DistilJobParams, DistilPhase,
        FinetuneJobParams, JobSpec, plan_and_admit_job,
    },
};

use super::{
    DEFAULT_STUDIO_ROLLOUT_POSITIONS, DEFAULT_STUDIO_SCRATCH_DISK_BYTES, InspectedStudioCheckpoint,
    StudioEnvironment, TrainingStudioError, TrainingStudioJobReceiptDto,
    TrainingStudioJobRequestDto, TrainingStudioPlanDto, TrainingStudioWorkflowKind,
    build_studio_device_and_header_with_env, compute_teacher_bytes_per_position,
    probe_studio_device_profile, resolve_existing_checkpoint_path_with_env,
    resolve_existing_dataset_path_with_env,
};
use crate::{
    FinetuneJobReceipt, FinetuneJobRequest, PEFT_ADAPTER_WEIGHTS_FILENAME, PretrainArchPreset,
    PretrainJobRequest, SpeculativeHeadTrainConfig, SpeculativeHeadTrainMode,
    compute_retained_mass_stats, extract_teacher_blocks_from_checkpoint,
    run_finetune_job_controlled, run_finetune_job_controlled_with_device, run_pretrain_job,
    student::{OptDataset, OptDatasetConfig},
    train_speculative_head_with_cached_blocks,
};

const MIN_PLAN_SEQ_LEN: usize = 64;
const MAX_PLAN_SEQ_LEN: usize = 4096;
const MIN_PLAN_RANK: usize = 1;
const MAX_PLAN_RANK: usize = 64;
const LOSS_CHUNK_TOKENS: usize = 64;
const DEFAULT_PRETRAIN_SEED: u64 = 42;
const BYTE_LEVEL_VOCAB_SIZE: usize = 256;

const NANO_PLAN_HIDDEN: usize = 384;
const MICRO_MOE_PLAN_HIDDEN: usize = 512;
const COMPACT_PLAN_HIDDEN: usize = 1024;

const NANO_STUDIO_EXEC_HIDDEN: usize = 64;
const MICRO_MOE_STUDIO_EXEC_HIDDEN: usize = 80;
const COMPACT_STUDIO_EXEC_HIDDEN: usize = 96;

const BYTES_PER_KIB: u64 = 1024;
const BYTES_PER_MIB: u64 = 1024 * 1024;
const POST_TRAIN_RECORD_BYTES: u64 = 24;
const FINETUNE_MIN_SCRATCH_BYTES: u64 = 4 * BYTES_PER_MIB;

const fn canonical_plan_hidden_size(arch: PretrainArchPreset) -> usize {
    match arch {
        PretrainArchPreset::Nano15m => NANO_PLAN_HIDDEN,
        PretrainArchPreset::MicroMoe120m => MICRO_MOE_PLAN_HIDDEN,
        PretrainArchPreset::Compact350m => COMPACT_PLAN_HIDDEN,
    }
}

const fn studio_exec_hidden_size(arch: PretrainArchPreset) -> usize {
    match arch {
        PretrainArchPreset::Nano15m => NANO_STUDIO_EXEC_HIDDEN,
        PretrainArchPreset::MicroMoe120m => MICRO_MOE_STUDIO_EXEC_HIDDEN,
        PretrainArchPreset::Compact350m => COMPACT_STUDIO_EXEC_HIDDEN,
    }
}

fn build_pretrain_header_and_spec(
    req: &TrainingStudioJobRequestDto,
    seq_len: usize,
) -> Result<(ArchiveHeaderSummary, JobSpec, u64, String), TrainingStudioError> {
    let arch_raw = req.pretrain_arch.as_deref().unwrap_or("nano-15m");
    let arch = PretrainArchPreset::parse_cli_str(arch_raw)
        .map_err(|detail| TrainingStudioError::InvalidRequest { detail })?;
    let param_count = arch.canonical_param_count();
    let layers = arch.canonical_layers();
    let hidden = canonical_plan_hidden_size(arch);
    let total_tensor_bytes = param_count.saturating_mul(4);
    let header = ArchiveHeaderSummary {
        header_bytes: 4096,
        tensor_count: 2 + layers * (9 + arch.num_experts() * 3),
        total_tensor_bytes,
        non_expert_tensor_bytes: if arch.is_moe() {
            total_tensor_bytes.div_euclid(4)
        } else {
            total_tensor_bytes
        },
        expert_tensor_bytes: if arch.is_moe() {
            total_tensor_bytes.saturating_sub(total_tensor_bytes.div_euclid(4))
        } else {
            0
        },
        largest_tensor_bytes: (hidden.saturating_mul(hidden).saturating_mul(4)) as u64,
        largest_row_block_bytes: 4096,
        inferred_vocab_size: BYTE_LEVEL_VOCAB_SIZE,
        inferred_hidden_size: hidden,
        inferred_num_layers: layers,
    };
    let cli = format!(
        "flm pretrain --arch {} --corpus workspace/docs --seq-len {seq_len} --steps {} --out {}",
        arch.as_str(),
        req.steps.max(1),
        req.output_path
    );
    let spec = JobSpec::Distil(DistilJobParams {
        phase: DistilPhase::StudentTrain,
        student_param_count: param_count,
        student_layers: layers,
        student_hidden_size: hidden,
        max_seq_len: seq_len,
        top_k: 8,
        corpus_tokens: (seq_len as u64).saturating_mul(16),
    });
    let scratch = param_count
        .div_euclid(1_000_000)
        .saturating_mul(4 * BYTES_PER_MIB);
    Ok((header, spec, scratch, cli))
}

fn resolve_distil_teacher_and_student(
    req: &TrainingStudioJobRequestDto,
    env: &StudioEnvironment,
) -> Result<
    (
        DeviceProfile,
        InspectedStudioCheckpoint,
        InspectedStudioCheckpoint,
    ),
    TrainingStudioError,
> {
    let explicit_teacher = req
        .teacher_model_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let teacher_hint = explicit_teacher.unwrap_or(&req.model_id);
    let (device_profile, teacher_ckpt) =
        build_studio_device_and_header_with_env(req.host_budget_bytes, Some(teacher_hint), env)?;
    let (_, student_ckpt) =
        build_studio_device_and_header_with_env(req.host_budget_bytes, Some(&req.model_id), env)?;
    Ok((device_profile, teacher_ckpt, student_ckpt))
}

/// Computes the pre-flight [`TrainingStudioPlanDto`] using real device capabilities and on-disk checkpoint headers (`L181.A`).
///
/// # Errors
/// Returns [`TrainingStudioError`] if the workflow, architecture, or `teacher_top_k` is invalid,
/// or if any required checkpoint is missing or malformed on disk.
pub fn plan_training_studio_job_with_env(
    req: &TrainingStudioJobRequestDto,
    env: &StudioEnvironment,
) -> Result<TrainingStudioPlanDto, TrainingStudioError> {
    let workflow = TrainingStudioWorkflowKind::parse_id(&req.workflow)
        .map_err(|detail| TrainingStudioError::InvalidRequest { detail })?;
    if req.teacher_top_k == 0 {
        return Err(TrainingStudioError::InvalidRequest {
            detail: "teacher_top_k must be >= 1 (e.g. 64, 128, or 256)".to_owned(),
        });
    }
    let disk_budget = req
        .scratch_disk_budget_bytes
        .unwrap_or(DEFAULT_STUDIO_SCRATCH_DISK_BYTES);
    let seq_len = req.seq_len.clamp(MIN_PLAN_SEQ_LEN, MAX_PLAN_SEQ_LEN);
    let rank = req.lora_rank.clamp(MIN_PLAN_RANK, MAX_PLAN_RANK);
    let teacher_bytes_per_position = compute_teacher_bytes_per_position(req.teacher_top_k);

    let (device_profile, header, spec, scratch_override, cli_preview) = match workflow {
        TrainingStudioWorkflowKind::PretrainFromScratch => {
            let profile = probe_studio_device_profile(
                req.host_budget_bytes,
                env.compute_device.as_deref(),
                env.workdir.as_deref(),
            );
            let (hdr, job_spec, scratch, cli) = build_pretrain_header_and_spec(req, seq_len)?;
            (profile, hdr, job_spec, scratch, cli)
        }
        TrainingStudioWorkflowKind::TeacherStudentDistil => {
            let (profile, teacher_ckpt, student_ckpt) =
                resolve_distil_teacher_and_student(req, env)?;
            let teacher_id_display = req
                .teacher_model_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&req.model_id);
            let kl_alpha = req.sanitized_kl_blend_alpha();
            let cli = format!(
                "flm distil --teacher {teacher_id_display} --student {} --top-k {} --kl-alpha {kl_alpha:.2} --seq-len {seq_len} --out {}",
                req.model_id, req.teacher_top_k, req.output_path
            );
            let scratch =
                DEFAULT_STUDIO_ROLLOUT_POSITIONS.saturating_mul(teacher_bytes_per_position);
            let job_spec = JobSpec::Distil(DistilJobParams {
                phase: DistilPhase::StudentTrain,
                student_param_count: student_ckpt.param_count,
                student_layers: student_ckpt.num_layers,
                student_hidden_size: student_ckpt.hidden_size,
                max_seq_len: seq_len,
                top_k: req.teacher_top_k,
                corpus_tokens: DEFAULT_STUDIO_ROLLOUT_POSITIONS,
            });
            (profile, teacher_ckpt.header, job_spec, scratch, cli)
        }
        TrainingStudioWorkflowKind::PostTrainChats => {
            let (profile, ckpt) = build_studio_device_and_header_with_env(
                req.host_budget_bytes,
                Some(&req.model_id),
                env,
            )?;
            let filter_id = req
                .post_train_filter
                .as_deref()
                .unwrap_or("passing_tools_diffs");
            let mode = req.post_train_mode.as_deref().unwrap_or("sft");
            let cli = format!(
                "flm finetune --model {} --from-conversations --filter {filter_id} --objective {mode} --param-filter {} --rank {rank} --seq-len {seq_len} --out {}",
                req.model_id, req.param_filter, req.output_path
            );
            let job_spec = JobSpec::Finetune(FinetuneJobParams {
                rank,
                adapted_projections_per_layer: ckpt.adapted_projections_per_layer,
                max_seq_len: seq_len,
                micro_batch_size: 1,
                loss_chunk_tokens: LOSS_CHUNK_TOKENS,
                is_background_service: false,
            });
            let scratch = DEFAULT_STUDIO_ROLLOUT_POSITIONS.saturating_mul(POST_TRAIN_RECORD_BYTES);
            (profile, ckpt.header, job_spec, scratch, cli)
        }
        TrainingStudioWorkflowKind::FineTuneCheckpoint => {
            let (profile, ckpt) = build_studio_device_and_header_with_env(
                req.host_budget_bytes,
                Some(&req.model_id),
                env,
            )?;
            let cli = format!(
                "flm finetune --model {} --param-filter {} --rank {rank} --seq-len {seq_len} --out {}",
                req.model_id, req.param_filter, req.output_path
            );
            let job_spec = JobSpec::Finetune(FinetuneJobParams {
                rank,
                adapted_projections_per_layer: ckpt.adapted_projections_per_layer,
                max_seq_len: seq_len,
                micro_batch_size: 1,
                loss_chunk_tokens: LOSS_CHUNK_TOKENS,
                is_background_service: false,
            });
            let adapter_scratch = (ckpt.num_layers as u64)
                .saturating_mul(ckpt.adapted_projections_per_layer as u64)
                .saturating_mul(ckpt.hidden_size as u64)
                .saturating_mul(rank as u64)
                .saturating_mul(16)
                .max(FINETUNE_MIN_SCRATCH_BYTES);
            (profile, ckpt.header, job_spec, adapter_scratch, cli)
        }
    };

    let admission = plan_and_admit_job(
        &header,
        None,
        false,
        &spec,
        &device_profile,
        disk_budget,
        DEFAULT_JOB_HEADROOM_BYTES,
    );
    let base_plan = *admission.plan();
    let host_peak_bytes = base_plan.host_bytes_peak;
    let device_peak_bytes = base_plan.device_bytes_peak;
    let scratch_disk_bytes = scratch_override.max(base_plan.scratch_disk_bytes);

    let (admitted, refusal_reason) = match admission {
        Admission::Admitted(_) if scratch_disk_bytes <= disk_budget => (true, None),
        Admission::Admitted(_) => (
            false,
            Some(format!(
                "ScratchDiskExceeded: required {scratch_disk_bytes} B > available {disk_budget} B"
            )),
        ),
        Admission::Refused { reason, .. } => (false, Some(format!("{reason:?}"))),
    };
    let summary_badge = if admitted {
        format!(
            "Admitted • Host {} MiB • Scratch {} KiB",
            host_peak_bytes.div_euclid(BYTES_PER_MIB),
            scratch_disk_bytes.div_euclid(BYTES_PER_KIB)
        )
    } else {
        format!(
            "Refused ({})",
            refusal_reason.as_deref().unwrap_or("BudgetExceeded")
        )
    };

    Ok(TrainingStudioPlanDto {
        workflow: workflow.as_str().to_owned(),
        admitted,
        refusal_reason,
        host_peak_bytes,
        device_peak_bytes,
        scratch_disk_bytes,
        teacher_bytes_per_position,
        cli_command_preview: cli_preview,
        summary_badge,
    })
}

/// Executes a controlled `LoRA` fine-tuning job on `env.compute_device` (when attached) or CPU reference (`L181.A`).
///
/// # Errors
/// Returns an error string if fine-tuning fails or is refused.
pub fn execute_studio_finetune_with_env(
    base_checkpoint_path: PathBuf,
    dataset_path: PathBuf,
    output_adapter_dir: PathBuf,
    (rank, alpha, max_seq_len, steps, learning_rate): (usize, f32, usize, usize, f32),
    device_profile: DeviceProfile,
    available_scratch_disk_bytes: u64,
    env: &StudioEnvironment,
) -> Result<FinetuneJobReceipt, String> {
    let finetune_req = FinetuneJobRequest {
        base_checkpoint_path,
        dataset_jsonl_path: Some(dataset_path),
        job_dir: output_adapter_dir.join("job"),
        output_adapter_dir,
        rank: rank.max(1),
        alpha,
        target_modules: vec!["q_proj".to_owned(), "v_proj".to_owned()],
        max_seq_len: max_seq_len.clamp(MIN_PLAN_SEQ_LEN, MAX_PLAN_SEQ_LEN),
        micro_batch_size: 1,
        steps: steps.max(1),
        learning_rate,
        seed: DEFAULT_PRETRAIN_SEED,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: None,
        device_profile,
        available_scratch_disk_bytes,
    };
    if let Some(ref device) = env.compute_device {
        run_finetune_job_controlled_with_device(&finetune_req, None, None, None, Some(device))
            .map_err(|err| err.to_string())
    } else {
        run_finetune_job_controlled(&finetune_req, None, None, None).map_err(|err| err.to_string())
    }
}

fn resolve_studio_output_path(
    raw_output_path: &str,
    env: &StudioEnvironment,
) -> Result<PathBuf, TrainingStudioError> {
    let trimmed = raw_output_path.trim();
    if trimmed.is_empty() {
        return Err(TrainingStudioError::InvalidRequest {
            detail: "output_path must not be empty".to_owned(),
        });
    }
    let candidate = PathBuf::from(trimmed);
    if !candidate.is_absolute()
        && let Some(ref workdir) = env.workdir
    {
        return Ok(workdir.join(candidate));
    }
    Ok(candidate)
}

fn resolve_pretrain_corpus_path(
    req: &TrainingStudioJobRequestDto,
    out_path: &Path,
    env: &StudioEnvironment,
) -> Result<PathBuf, TrainingStudioError> {
    if let Some(p) = resolve_existing_dataset_path_with_env(&req.model_id, env)
        .or_else(|| resolve_existing_checkpoint_path_with_env(Some(&req.model_id), env))
    {
        return Ok(p);
    }
    let out_dir = if out_path.extension().is_some() {
        out_path.parent().unwrap_or_else(|| Path::new("."))
    } else {
        out_path
    };
    for cand_name in [
        "corpus.txt",
        "corpus.jsonl",
        "train.jsonl",
        "workspace/docs",
    ] {
        let cand = out_dir.join(cand_name);
        if cand.exists() {
            return Ok(cand);
        }
        if let Some(found) = resolve_existing_dataset_path_with_env(cand_name, env)
            .or_else(|| resolve_existing_checkpoint_path_with_env(Some(cand_name), env))
        {
            return Ok(found);
        }
    }
    Err(TrainingStudioError::DatasetNotFound {
        path: req.model_id.clone(),
    })
}

fn resolve_studio_finetune_dataset_path(
    req: &TrainingStudioJobRequestDto,
    base_ckpt_path: &Path,
    out_path: &Path,
    env: &StudioEnvironment,
) -> Result<PathBuf, TrainingStudioError> {
    if let Some(ref filter_hint) = req.post_train_filter
        && let Some(found) = resolve_existing_dataset_path_with_env(filter_hint, env)
    {
        return Ok(found);
    }
    for dir in [
        out_path.parent(),
        base_ckpt_path.is_dir().then_some(base_ckpt_path),
        base_ckpt_path.parent(),
    ]
    .into_iter()
    .flatten()
    {
        for name in ["train.jsonl", "dataset.jsonl", "sft.jsonl", "corpus.jsonl"] {
            let cand = dir.join(name);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    for default_rel in ["data/train.jsonl", "train.jsonl"] {
        if let Some(found) = resolve_existing_dataset_path_with_env(default_rel, env) {
            return Ok(found);
        }
    }
    Err(TrainingStudioError::DatasetNotFound {
        path: req
            .post_train_filter
            .clone()
            .unwrap_or_else(|| "data/train.jsonl".to_owned()),
    })
}

fn stage_teacher_safetensors_for_sidecar(
    teacher_ckpt_path: &Path,
    target_dir: &Path,
) -> Result<(), TrainingStudioError> {
    let src_file = if teacher_ckpt_path.is_file() {
        teacher_ckpt_path.to_path_buf()
    } else {
        [
            "model.safetensors",
            "teacher.safetensors",
            "teacher_topk_logits.distil.safetensors",
        ]
        .into_iter()
        .map(|n| teacher_ckpt_path.join(n))
        .find(|p| p.is_file())
        .ok_or_else(|| TrainingStudioError::CheckpointNotFound {
            path: teacher_ckpt_path.display().to_string(),
        })?
    };
    let dst_teacher = target_dir.join("teacher.safetensors");
    if !dst_teacher.is_file() && src_file != dst_teacher {
        std::fs::copy(&src_file, &dst_teacher).map_err(|e| {
            TrainingStudioError::ExecutionFailed {
                detail: format!(
                    "failed staging teacher checkpoint to '{}': {e}",
                    dst_teacher.display()
                ),
            }
        })?;
    }
    Ok(())
}

const PROB_NORM_FLOOR: f32 = 1.0e-12;

fn decode_safetensor_matrix_f32(
    st: &flm_safetensors::SafeTensors,
    name: &str,
) -> Option<(usize, usize, Vec<f32>)> {
    let info = st.header().tensors.get(name)?;
    let &[rows, cols] = info.shape.as_slice() else {
        return None;
    };
    if rows == 0 || cols == 0 {
        return None;
    }
    let raw = match st.bytes(name) {
        Ok(b) => b,
        Err(err) => {
            tracing::debug!(tensor = name, error = %err, "Failed reading teacher tensor bytes");
            return None;
        }
    };
    let elems = rows.saturating_mul(cols);
    let values: Vec<f32> = match info.dtype {
        flm_common::DType::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .take(elems)
            .map(|c| {
                let mut arr = [0_u8; 4];
                arr.copy_from_slice(c);
                f32::from_le_bytes(arr)
            })
            .collect(),
        flm_common::DType::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .take(elems)
            .map(|c| {
                let mut arr = [0_u8; 2];
                arr.copy_from_slice(c);
                f32::from(half::bf16::from_le_bytes(arr))
            })
            .collect(),
        flm_common::DType::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .take(elems)
            .map(|c| {
                let mut arr = [0_u8; 2];
                arr.copy_from_slice(c);
                f32::from(half::f16::from_le_bytes(arr))
            })
            .collect(),
        _ => return None,
    };
    (values.len() == elems).then_some((rows, cols, values))
}

fn measure_authentic_retained_teacher_mass(
    staged_teacher_path: &Path,
    blocks: &[crate::CachedDistilBlock],
    requested_top_k: usize,
) -> Option<f32> {
    match crate::TeacherLogitDataset::load_from_safetensors(staged_teacher_path) {
        Ok(ds) => return Some(ds.mean_retained_mass.clamp(0.0, 1.0)),
        Err(err) => {
            tracing::trace!(
                error = %err,
                "staged teacher checkpoint is a model weights archive rather than TeacherLogitDataset"
            );
        }
    }
    let st = match flm_safetensors::SafeTensors::open(staged_teacher_path) {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, "Failed opening staged teacher safetensors for retained mass");
            return None;
        }
    };
    let (vocab_rows, row_dim, weights) = decode_safetensor_matrix_f32(&st, "lm_head.weight")
        .or_else(|| decode_safetensor_matrix_f32(&st, "model.embed_tokens.weight"))?;
    let effective_k = requested_top_k.max(1).min(vocab_rows);
    let mut masses = Vec::new();
    let mut logits = vec![0.0_f32; vocab_rows];
    let mut probs = vec![0.0_f32; vocab_rows];
    for tgt_h in blocks.iter().flat_map(|b| b.per_pos_target_hidden.iter()) {
        let dot_dim = tgt_h.len().min(row_dim);
        if dot_dim == 0 {
            continue;
        }
        let mut max_logit = f32::NEG_INFINITY;
        for (v_idx, logit_slot) in logits.iter_mut().enumerate() {
            let row_start = v_idx * row_dim;
            let row_slice = weights.get(row_start..row_start + dot_dim).unwrap_or(&[]);
            let h_slice = tgt_h.get(..dot_dim).unwrap_or(&[]);
            let dot: f32 = row_slice
                .iter()
                .zip(h_slice.iter())
                .map(|(&w, &h)| w * h)
                .sum();
            *logit_slot = dot;
            if dot > max_logit {
                max_logit = dot;
            }
        }
        let mut sum_exp = 0.0_f32;
        for (prob_slot, &l_val) in probs.iter_mut().zip(logits.iter()) {
            let e = (l_val - max_logit).exp();
            *prob_slot = e;
            sum_exp += e;
        }
        let inv_sum = 1.0_f32 / sum_exp.max(PROB_NORM_FLOOR);
        for prob_slot in &mut probs {
            *prob_slot *= inv_sum;
        }
        probs.sort_by(|a, b| b.total_cmp(a));
        let topk_mass: f32 = probs.iter().take(effective_k).copied().sum();
        masses.push(topk_mass.clamp(0.0, 1.0));
    }
    if masses.is_empty() {
        return None;
    }
    let (mean_mass, _, _) = compute_retained_mass_stats(&masses);
    Some(mean_mass.clamp(0.0, 1.0))
}

fn run_studio_distil_workflow(
    req: &TrainingStudioJobRequestDto,
    out_path: &Path,
    steps: usize,
    lr: f32,
    env: &StudioEnvironment,
) -> Result<(f32, f32, Option<f32>, String), String> {
    let (_profile, teacher_ckpt, student_ckpt) =
        resolve_distil_teacher_and_student(req, env).map_err(|e| e.to_string())?;
    let st_out = if out_path.extension().is_some() {
        out_path.to_path_buf()
    } else {
        out_path.join("student_distilled.safetensors")
    };
    let st_dir = st_out
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    std::fs::create_dir_all(&st_dir).map_err(|e| e.to_string())?;
    stage_teacher_safetensors_for_sidecar(&teacher_ckpt.path, &st_dir)
        .map_err(|e| e.to_string())?;
    let spec_cfg = SpeculativeHeadTrainConfig {
        mode: SpeculativeHeadTrainMode::DSpark,
        num_layers: student_ckpt.num_layers.max(1),
        hidden_size: student_ckpt.hidden_size.clamp(4, 256),
        target_hidden_size: teacher_ckpt.hidden_size.clamp(4, 256),
        block_size: 4,
        selector_rank: req.lora_rank.clamp(4, 16),
        top_k_teacher: req.teacher_top_k.clamp(8, 256),
        steps,
        learning_rate: lr,
        seed: DEFAULT_PRETRAIN_SEED,
    };
    let (_vocab, blocks) = extract_teacher_blocks_from_checkpoint(&spec_cfg, Some(&st_dir))
        .map_err(|e| e.to_string())?;
    let receipt = train_speculative_head_with_cached_blocks(&spec_cfg, Some(&blocks), &st_out)
        .map_err(|e| e.to_string())?;
    let staged_teacher = st_dir.join("teacher.safetensors");
    let retained_mass =
        measure_authentic_retained_teacher_mass(&staged_teacher, &blocks, req.teacher_top_k);
    Ok((
        receipt.initial_kl_loss,
        receipt.final_kl_loss,
        retained_mass,
        receipt
            .output_safetensors_path
            .to_string_lossy()
            .into_owned(),
    ))
}

fn run_studio_pretrain_workflow(
    req: &TrainingStudioJobRequestDto,
    out_path: &Path,
    steps: usize,
    lr: f32,
    disk_budget: u64,
    env: &StudioEnvironment,
) -> Result<(f32, f32, Option<f32>, String), String> {
    let arch_raw = req.pretrain_arch.as_deref().unwrap_or("nano-15m");
    let arch = PretrainArchPreset::parse_cli_str(arch_raw)
        .map_err(|detail| TrainingStudioError::InvalidRequest { detail }.to_string())?;
    let corpus_path =
        resolve_pretrain_corpus_path(req, out_path, env).map_err(|e| e.to_string())?;
    let vocab_size = BYTE_LEVEL_VOCAB_SIZE;
    let hidden_size = studio_exec_hidden_size(arch);
    let clamped_seq_len = req.seq_len.clamp(4, 16);
    let ds_cfg = OptDatasetConfig {
        seq_len: clamped_seq_len,
        stride: clamped_seq_len,
        val_split: 0.2,
        seed: DEFAULT_PRETRAIN_SEED,
    };
    let dataset =
        OptDataset::from_path(&corpus_path, vocab_size, ds_cfg).map_err(|e| e.to_string())?;
    let device_profile = probe_studio_device_profile(
        req.host_budget_bytes,
        env.compute_device.as_deref(),
        out_path.parent(),
    );
    let pretrain_req = PretrainJobRequest {
        arch,
        dataset,
        output_path: out_path.to_path_buf(),
        vocab_size,
        hidden_size,
        steps,
        learning_rate: lr,
        seed: DEFAULT_PRETRAIN_SEED,
        plan_only: false,
        device_profile,
        available_scratch_disk_bytes: disk_budget,
    };
    let receipt = run_pretrain_job(&pretrain_req).map_err(|e| e.to_string())?;
    Ok((
        receipt.initial_loss,
        receipt.final_loss,
        None,
        receipt
            .model_safetensors_path
            .to_string_lossy()
            .into_owned(),
    ))
}

fn run_studio_finetune_workflow(
    req: &TrainingStudioJobRequestDto,
    out_path: &Path,
    steps: usize,
    lr: f32,
    disk_budget: u64,
    env: &StudioEnvironment,
) -> Result<(f32, f32, Option<f32>, String), String> {
    let (device_profile, base_ckpt) =
        build_studio_device_and_header_with_env(req.host_budget_bytes, Some(&req.model_id), env)
            .map_err(|e| e.to_string())?;
    let dataset_path = resolve_studio_finetune_dataset_path(req, &base_ckpt.path, out_path, env)
        .map_err(|e| e.to_string())?;
    let adapter_dir = if out_path.extension().is_some() {
        out_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("studio_adapter")
    } else {
        out_path.to_path_buf()
    };
    let ft_receipt = execute_studio_finetune_with_env(
        base_ckpt.path,
        dataset_path,
        adapter_dir,
        (req.lora_rank, 16.0, req.seq_len, steps, lr),
        device_profile,
        disk_budget,
        env,
    )?;
    if out_path.extension().is_some() {
        let adapter_st = ft_receipt
            .output_adapter_dir
            .join(PEFT_ADAPTER_WEIGHTS_FILENAME);
        if adapter_st.is_file() && adapter_st != out_path {
            std::fs::copy(&adapter_st, out_path).map_err(|e| e.to_string())?;
        }
    }
    Ok((
        ft_receipt.initial_loss,
        ft_receipt.final_loss,
        None,
        out_path.to_string_lossy().into_owned(),
    ))
}

/// Evaluates [`plan_training_studio_job_with_env`] and executes the requested Studio workflow (`L181.A`).
///
/// # Errors
/// Returns an error string if admission is refused, inputs are missing/malformed, or execution fails.
pub fn start_training_studio_job_with_env(
    mut req: TrainingStudioJobRequestDto,
    env: &StudioEnvironment,
) -> Result<TrainingStudioJobReceiptDto, String> {
    let lr = req.sanitized_learning_rate();
    req.learning_rate = lr;
    req.kl_blend_alpha = req.sanitized_kl_blend_alpha();
    let plan = plan_training_studio_job_with_env(&req, env).map_err(|e| e.to_string())?;
    if !plan.admitted {
        return Err(TrainingStudioError::ResourcePlanRefused {
            reason: plan
                .refusal_reason
                .unwrap_or_else(|| "insufficient budget".to_owned()),
        }
        .to_string());
    }
    let workflow = TrainingStudioWorkflowKind::parse_id(&req.workflow)?;
    let steps = req.steps.max(1);
    let disk_budget = req
        .scratch_disk_budget_bytes
        .unwrap_or(DEFAULT_STUDIO_SCRATCH_DISK_BYTES);
    let out_path = resolve_studio_output_path(&req.output_path, env).map_err(|e| e.to_string())?;
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let (initial_metric, final_metric, retained_teacher_mass, written_path) = match workflow {
        TrainingStudioWorkflowKind::TeacherStudentDistil => {
            run_studio_distil_workflow(&req, &out_path, steps, lr, env)?
        }
        TrainingStudioWorkflowKind::PretrainFromScratch => {
            run_studio_pretrain_workflow(&req, &out_path, steps, lr, disk_budget, env)?
        }
        TrainingStudioWorkflowKind::PostTrainChats
        | TrainingStudioWorkflowKind::FineTuneCheckpoint => {
            run_studio_finetune_workflow(&req, &out_path, steps, lr, disk_budget, env)?
        }
    };

    Ok(TrainingStudioJobReceiptDto {
        job_id: format!("studio-{}-{}", workflow.as_str(), req.teacher_top_k),
        workflow: workflow.as_str().to_owned(),
        plan,
        status: "completed".to_owned(),
        completed_steps: steps,
        initial_metric,
        final_metric,
        retained_teacher_mass,
        output_path: written_path,
    })
}
