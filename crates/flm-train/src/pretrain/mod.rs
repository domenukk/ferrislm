//! Causal multi-token pretraining jobs and architecture presets (`L119.B.4`, `L179.D`,
//! `docs/design/training_and_quant.md` §5.3).

pub mod causal_step;
mod checkpoint;
pub mod model;

use std::path::{Path, PathBuf};

use checkpoint::{export_pretrain_checkpoint, sample_greedy_causal_tokens};
use flm_common::{policy::DeviceProfile, resource_plan::Admission};
pub use model::{PretrainLayer, PretrainModelState, PretrainMoeExpert};
use serde::{Deserialize, Serialize};

use crate::{
    finetune::JobError,
    student::{
        HF_CONFIG_JSON_FILENAME, OptDataset, STUDENT_SAFETENSORS_FILENAME, StudentInitScheme,
        StudentScratchRequest, plan_student_from_scratch,
    },
    trainer::usize_to_f32_bounded,
};

const MIN_PLAN_DIM: usize = 64;
const PREFIX_CONTEXT_WINDOW: usize = 7;
const PREFIX_DECAY_BASE: f32 = 0.5;
const PREFIX_NORM_FLOOR: f32 = 1.0e-7;

/// Closed architecture preset enum for `flm pretrain --arch <nano-15m|micro-moe-120m|compact-350m>` (`L119.B.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PretrainArchPreset {
    #[doc = "Dense 15M parameter preset (`nano-15m`)."]
    Nano15m,
    #[doc = "Sparse 8-expert top-2 Micro-MoE 120M parameter preset (`micro-moe-120m`)."]
    MicroMoe120m,
    #[doc = "Dense 350M parameter preset (`compact-350m`)."]
    Compact350m,
}

impl PretrainArchPreset {
    /// Parse `--arch` CLI specification (`nano-15m`, `micro-moe-120m`, `compact-350m`).
    ///
    /// # Errors
    /// Returns an error string if `spec` is unknown.
    pub fn parse_cli_str(spec: &str) -> Result<Self, String> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "nano-15m" | "nano15m" | "nano_15m" => Ok(Self::Nano15m),
            "micro-moe-120m" | "micromoe120m" | "micro_moe_120m" => Ok(Self::MicroMoe120m),
            "compact-350m" | "compact350m" | "compact_350m" => Ok(Self::Compact350m),
            other => Err(format!(
                "unsupported --arch '{other}' (expected 'nano-15m', 'micro-moe-120m', or 'compact-350m')"
            )),
        }
    }

    #[doc = "Canonical CLI identifier string for this preset."]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nano15m => "nano-15m",
            Self::MicroMoe120m => "micro-moe-120m",
            Self::Compact350m => "compact-350m",
        }
    }

    #[doc = "Return true if this preset uses sparse Mixture-of-Experts routing (`micro-moe-120m`)."]
    #[must_use]
    pub const fn is_moe(self) -> bool {
        matches!(self, Self::MicroMoe120m)
    }

    #[doc = "Number of experts per MoE layer (8 for `micro-moe-120m`, 0 for dense presets)."]
    #[must_use]
    pub const fn num_experts(self) -> usize {
        if self.is_moe() { 8 } else { 0 }
    }

    #[doc = "Active top-K experts per token (2 for `micro-moe-120m`, 0 for dense presets)."]
    #[must_use]
    pub const fn top_k_experts(self) -> usize {
        if self.is_moe() { 2 } else { 0 }
    }

    #[doc = "Canonical depth in layers for residual variance scaling."]
    #[must_use]
    pub const fn canonical_layers(self) -> usize {
        match self {
            Self::Nano15m => 6,
            Self::MicroMoe120m => 8,
            Self::Compact350m => 16,
        }
    }

    #[doc = "Canonical parameter count for this preset."]
    #[must_use]
    pub const fn canonical_param_count(self) -> u64 {
        match self {
            Self::Nano15m => 15_000_000,
            Self::MicroMoe120m => 120_000_000,
            Self::Compact350m => 350_000_000,
        }
    }
}

/// Request descriptor for `flm pretrain` (`L119.B.4`).
#[derive(Debug, Clone, PartialEq)]
pub struct PretrainJobRequest {
    #[doc = "Student architecture preset (`nano-15m`, `micro-moe-120m`, or `compact-350m`)."]
    pub arch: PretrainArchPreset,
    #[doc = "Sharded sliding-window training and validation dataset."]
    pub dataset: OptDataset,
    #[doc = "Output directory or safetensors path."]
    pub output_path: PathBuf,
    #[doc = "Vocabulary size."]
    pub vocab_size: usize,
    #[doc = "Hidden dimension."]
    pub hidden_size: usize,
    #[doc = "Number of optimization steps."]
    pub steps: usize,
    #[doc = "`AdamW` learning rate."]
    pub learning_rate: f32,
    #[doc = "Deterministic RNG seed."]
    pub seed: u64,
    #[doc = "Whether to return pre-flight `ResourcePlan` admission without running training."]
    pub plan_only: bool,
    #[doc = "Hardware device memory profile."]
    pub device_profile: DeviceProfile,
    #[doc = "Available scratch disk space in bytes."]
    pub available_scratch_disk_bytes: u64,
}

/// Receipt returned by [`run_pretrain_job`] (`L119.B.4`).
#[derive(Debug, Clone, PartialEq)]
pub struct PretrainJobReceipt {
    #[doc = "Pre-flight `ResourcePlan` admission verdict."]
    pub admission: Admission,
    #[doc = "Architecture preset executed."]
    pub arch: PretrainArchPreset,
    #[doc = "Initial training cross-entropy loss at step 0."]
    pub initial_loss: f32,
    #[doc = "Final training cross-entropy loss."]
    pub final_loss: f32,
    #[doc = "Per-step training cross-entropy loss trajectory."]
    pub loss_history: Vec<f32>,
    #[doc = "Initial held-out validation perplexity at step 0."]
    pub initial_val_ppl: f32,
    #[doc = "Final held-out validation perplexity."]
    pub final_val_ppl: f32,
    #[doc = "Per-step held-out validation perplexity trajectory."]
    pub val_ppl_history: Vec<f32>,
    #[doc = "Per-expert token routing counts (length 8 for `micro-moe-120m`, empty for dense)."]
    pub expert_activation_counts: Vec<usize>,
    #[doc = "Sampled evaluation continuation token IDs."]
    pub sample_tokens: Vec<u32>,
    #[doc = "Path to exported `HuggingFace` `config.json`."]
    pub config_json_path: PathBuf,
    #[doc = "Path to exported student safetensors weights."]
    pub model_safetensors_path: PathBuf,
}

/// Pre-flight `ResourcePlan` admission for `flm pretrain` (`L119.B.4`).
#[must_use]
pub fn plan_pretrain_job(req: &PretrainJobRequest) -> Admission {
    plan_student_from_scratch(&StudentScratchRequest {
        output_dir: req.output_path.clone(),
        init_scheme: StudentInitScheme::ScaledResidual,
        vocab_size: req.vocab_size.max(MIN_PLAN_DIM),
        hidden_size: req.hidden_size.max(MIN_PLAN_DIM),
        intermediate_size: req.hidden_size.max(MIN_PLAN_DIM),
        tie_word_embeddings: true,
        corpus_tokens: vec![1, 2, 3, 4],
        steps: req.steps.max(1),
        learning_rate: req.learning_rate,
        seed: req.seed,
        resume_from: None,
        is_background_service: false,
        device_profile: req.device_profile.clone(),
        available_scratch_disk_bytes: req.available_scratch_disk_bytes,
    })
}

struct PretrainLoopOutcome {
    loss_history: Vec<f32>,
    final_loss: f32,
    val_ppl_history: Vec<f32>,
    expert_activation_counts: Vec<usize>,
    sample_tokens: Vec<u32>,
}

fn execute_pretrain_training_loop(
    req: &PretrainJobRequest,
    state: &mut PretrainModelState,
) -> Result<PretrainLoopOutcome, JobError> {
    if req.dataset.train_windows.is_empty() {
        return Err(JobError::Dataset(
            "pretrain dataset has zero train_windows".to_owned(),
        ));
    }
    let total_supervised: usize = req
        .dataset
        .train_windows
        .iter()
        .map(|w| w.len().saturating_sub(1))
        .sum();
    if total_supervised == 0 {
        return Err(JobError::Dataset(
            "pretrain train_windows contain zero supervised target positions".to_owned(),
        ));
    }
    let inv_total = 1.0_f32 / usize_to_f32_bounded(total_supervised);
    let step_count = req.steps.max(1);
    let mut loss_history = Vec::with_capacity(step_count);
    let mut val_ppl_history = Vec::with_capacity(step_count + 1);
    let mut expert_activation_counts = vec![0_usize; req.arch.num_experts()];

    val_ppl_history.push(state.eval_causal_val_ppl(&req.dataset.val_windows)?);
    for _step in 0..step_count {
        state.zero_grad();
        let mut step_nll_sum = 0.0_f32;
        for win in &req.dataset.train_windows {
            if win.len() < 2 {
                continue;
            }
            let (win_nll, _rep) = state.forward_and_backward_window(
                win,
                inv_total,
                Some(&mut expert_activation_counts),
            )?;
            step_nll_sum += win_nll;
        }
        state.step_adamw(req.learning_rate)?;
        loss_history.push(step_nll_sum * inv_total);
        val_ppl_history.push(state.eval_causal_val_ppl(&req.dataset.val_windows)?);
    }
    let final_loss =
        state.eval_causal_mean_nll(&req.dataset.train_windows, "pretrain final eval")?;
    let first_win = req
        .dataset
        .train_windows
        .first()
        .map_or(&[][..], Vec::as_slice);
    let sample_tokens = sample_greedy_causal_tokens(first_win, state)?;
    Ok(PretrainLoopOutcome {
        loss_history,
        final_loss,
        val_ppl_history,
        expert_activation_counts,
        sample_tokens,
    })
}

/// Execute causal multi-token `flm pretrain` over `OptDataset` sliding windows (`L119.B.4`, `L179.D`).
///
/// # Errors
/// Returns [`JobError`] if admission is refused, any token ID is out of vocabulary bounds, or export fails.
pub fn run_pretrain_job(req: &PretrainJobRequest) -> Result<PretrainJobReceipt, JobError> {
    let admission = plan_pretrain_job(req);
    if let Admission::Refused {
        plan,
        shortfall,
        reason,
        ..
    } = admission
    {
        return Err(JobError::AdmissionRefused {
            reason,
            shortfall,
            plan: Box::new(plan),
        });
    }
    let out_dir = if req.output_path.extension().is_some() {
        req.output_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    } else {
        req.output_path.clone()
    };
    std::fs::create_dir_all(&out_dir).map_err(|e| JobError::Io(e.to_string()))?;
    let config_json_path = out_dir.join(HF_CONFIG_JSON_FILENAME);
    let model_safetensors_path = if req.output_path.extension().is_some() {
        req.output_path.clone()
    } else {
        out_dir.join(STUDENT_SAFETENSORS_FILENAME)
    };
    if req.plan_only {
        return Ok(PretrainJobReceipt {
            admission,
            arch: req.arch,
            initial_loss: 0.0,
            final_loss: 0.0,
            loss_history: Vec::new(),
            initial_val_ppl: 1.0,
            final_val_ppl: 1.0,
            val_ppl_history: Vec::new(),
            expert_activation_counts: vec![0; req.arch.num_experts()],
            sample_tokens: Vec::new(),
            config_json_path,
            model_safetensors_path,
        });
    }
    let num_layers = req.arch.canonical_layers().max(1);
    let mut state = PretrainModelState::init_seeded(
        req.arch,
        req.vocab_size,
        req.hidden_size,
        num_layers,
        req.seed,
    )?;
    let outcome = execute_pretrain_training_loop(req, &mut state)?;
    let exported_cfg = export_pretrain_checkpoint(req, &out_dir, &model_safetensors_path, &state)?;
    Ok(PretrainJobReceipt {
        admission,
        arch: req.arch,
        initial_loss: outcome.loss_history.first().copied().unwrap_or(0.0),
        final_loss: outcome.final_loss,
        loss_history: outcome.loss_history,
        initial_val_ppl: outcome.val_ppl_history.first().copied().unwrap_or(1.0),
        final_val_ppl: outcome.val_ppl_history.last().copied().unwrap_or(1.0),
        val_ppl_history: outcome.val_ppl_history,
        expert_activation_counts: outcome.expert_activation_counts,
        sample_tokens: outcome.sample_tokens,
        config_json_path: exported_cfg,
        model_safetensors_path,
    })
}

/// Compute exponentially decayed causal prefix context embedding (`L128.C.1`).
#[must_use]
pub fn causal_prefix_context(
    embed_weights: &[f32],
    tokens: &[u32],
    pos: usize,
    vocab_size: usize,
    h: usize,
) -> Vec<f32> {
    let mut ctx = vec![0.0_f32; h];
    let start = pos.saturating_sub(PREFIX_CONTEXT_WINDOW);
    let mut weight_sum = 0.0_f32;
    let window = tokens.get(start..=pos).unwrap_or(&[]);
    for (prev_idx, &tok_u32) in window.iter().enumerate() {
        let dist = i32::try_from(pos.saturating_sub(start + prev_idx)).unwrap_or(7);
        let w = PREFIX_DECAY_BASE.powi(dist);
        weight_sum += w;
        let tok = tok_u32 as usize;
        if tok < vocab_size
            && let Some(emb) = embed_weights.get(tok * h..(tok + 1) * h)
        {
            for (c, &e) in ctx.iter_mut().zip(emb.iter()) {
                *c += w * e;
            }
        }
    }
    let inv_sum = 1.0_f32 / weight_sum.max(PREFIX_NORM_FLOOR);
    for v in &mut ctx {
        *v *= inv_sum;
    }
    ctx
}

/// Accumulate gradient back across causal prefix positions (`L128.C.1`).
pub fn accumulate_causal_prefix_grad(
    d_embed_hidden: &mut [f32],
    d_ctx: &[f32],
    pos: usize,
    h: usize,
) {
    let start = pos.saturating_sub(PREFIX_CONTEXT_WINDOW);
    let mut weight_sum = 0.0_f32;
    for prev_pos in start..=pos {
        let dist = i32::try_from(pos.saturating_sub(prev_pos)).unwrap_or(7);
        weight_sum += PREFIX_DECAY_BASE.powi(dist);
    }
    let inv_sum = 1.0_f32 / weight_sum.max(PREFIX_NORM_FLOOR);
    for prev_pos in start..=pos {
        let dist = i32::try_from(pos.saturating_sub(prev_pos)).unwrap_or(7);
        let w = PREFIX_DECAY_BASE.powi(dist) * inv_sum;
        if let Some(dst) = d_embed_hidden.get_mut(prev_pos * h..(prev_pos + 1) * h) {
            for (d, &dc) in dst.iter_mut().zip(d_ctx.iter()) {
                *d += w * dc;
            }
        }
    }
}
