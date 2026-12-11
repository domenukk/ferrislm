//! Disk-streamed causal `SafeTensors` `MoE` / `LOMO` trainer (`StreamedMoeTrainer`, `L179.D`).

mod step;
mod storage;

use std::{path::Path, sync::Arc};

use flm_common::LayerIdx;
use flm_model::{ArenaPolicy, modules::lora::PagedExpertLoraBank};
use step::LayerStepStats;
use storage::{OwnedScratchDir, StreamedMoeCheckpointStore, probe_and_load_boundary_tables};
pub use storage::{StreamedLayerWeights, write_moe_safetensors_checkpoint};

pub use crate::param_filter::*;
use crate::{
    optim::JobSeededRng,
    saved::SavedTensors,
    student::STUDENT_SAFETENSORS_FILENAME,
    tape::{BackwardExecutionReport, Tape},
    trainer::usize_to_f32_bounded,
};

const MOE_LORA_INIT_LIMIT: f32 = 0.08;
const EXPERT_LORA_A_INIT_LIMIT: f32 = 0.80;
pub(super) const BYTES_PER_F32_PARAM: u64 = 4;
const DEFAULT_ACT_SEQ_BUDGET: u64 = 64;
const STREAMED_LOMO_SAFETY_HEADROOM_BYTES: u64 = 128 * 1024 * 1024;
const STREAMED_LOMO_IO_STAGING_BYTES: u64 = 2 * 1024 * 1024;
const STREAMED_LOMO_INFERENCE_FLOOR_BYTES: u64 = 64 * 1024 * 1024;
const STREAMED_LOMO_HEADER_BYTES: u64 = 4096;
const MIN_RETAINED_ARENA_BYTES: u64 = 65_536;
const ARENA_HEADROOM_FACTOR: u64 = 4;
const LORA_BANK_SEED_STRIDE: u64 = 1_009;

/// Telemetry receipt for a single disk-streamed `MoE` / `LOMO` micro-batch step.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamedMoeStepReport {
    /// Cross-entropy loss evaluated on the micro-batch before applying parameter updates.
    pub loss: f32,
    /// Sorted, deduplicated expert IDs that were routed to at least once in the micro-batch.
    pub active_experts: Vec<usize>,
    /// Number of routed experts that received zero tokens and zero gradient/mutation.
    pub inactive_expert_count: usize,
    /// Global L2 norm of `MoE` router gate `LoRA` gradients (`gate.weight`).
    pub router_gate_grad_norm: f32,
    /// Global L2 norm of active routed expert `LoRA` gradients `(A_e, B_e)`.
    pub active_expert_grad_norm: f32,
    /// Maximum absolute gradient value observed on any inactive routed expert outside `top_k`.
    pub max_inactive_expert_grad: f32,
    /// Maximum absolute parameter mutation observed on any inactive routed expert outside `top_k`.
    pub max_inactive_expert_param_delta: f32,
    /// Peak working-set bytes of live gradients + single-layer streamed weights held simultaneously.
    pub working_set_bytes_peak: u64,
    /// Planned peak host RAM ceiling from [`flm_common::resource_plan::ResourcePlan`].
    pub planned_host_bytes_peak: u64,
    /// Observed process RSS (`VmHWM` / `VmRSS`) in bytes during the step.
    pub observed_rss_bytes: u64,
}

/// Geometry and `LoRA` hyperparameters for constructing a [`StreamedMoeTrainer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamedMoeConfig {
    /// Number of transformer/`MoE` blocks.
    pub num_layers: usize,
    /// Hidden dimension `d`.
    pub hidden_size: usize,
    /// Total number of routed experts `E` per layer.
    pub num_experts: usize,
    /// Active experts `k` selected per token.
    pub top_k: usize,
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Low-rank adapter dimension `r`.
    pub lora_rank: usize,
    /// `LoRA` scaling factor `alpha / r`.
    pub lora_scale: f32,
}

/// Disk-streamed causal `MoE` trainer supporting `LoRA` and zero-PRNG `LOMO` parameter filter modes (`L179.D`).
///
/// Base layer and expert matrices reside on disk in `SafeTensors` and are streamed **one layer at a time**
/// (`O(1 layer)` host working set) during causal forward and reverse-layer fused `LOMO` backward updates.
#[derive(Debug, Clone)]
pub struct StreamedMoeTrainer {
    /// Number of transformer/`MoE` blocks.
    pub num_layers: usize,
    /// Hidden dimension `d`.
    pub hidden_size: usize,
    /// Total number of routed experts `E` per layer.
    pub num_experts: usize,
    /// Active experts `k` selected per token.
    pub top_k: usize,
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Token embedding table `[vocab_size, hidden_size]`.
    pub tok_embd: Vec<f32>,
    /// Output LM head table `[vocab_size, hidden_size]`.
    pub lm_head: Vec<f32>,
    /// Attention `LoRA` adapter per layer `[hidden_size -> hidden_size]`.
    pub attn_loras: Vec<flm_model::LoraDelta>,
    /// Paged per-expert + router-gate `LoRA` bank per layer.
    pub moe_banks: Vec<PagedExpertLoraBank>,
    /// Pre-admitted `O(1 layer)` resource plan bounding peak host memory.
    pub resource_plan: flm_common::resource_plan::ResourcePlan,
    pub(crate) checkpoint_store: StreamedMoeCheckpointStore,
}

const fn build_o1_layer_resource_plan(
    hidden_size: usize,
    num_experts: usize,
    vocab_size: usize,
    lora_rank: usize,
) -> flm_common::resource_plan::ResourcePlan {
    let attn_elems = hidden_size * hidden_size;
    let gate_elems = num_experts * hidden_size;
    let expert_elems = num_experts * hidden_size * hidden_size;
    let single_layer_elems = attn_elems + gate_elems + expert_elems;
    let single_layer_lora_elems =
        lora_rank * (3 * hidden_size + num_experts + 2 * num_experts * hidden_size);
    let single_layer_bytes = (single_layer_elems as u64) * BYTES_PER_F32_PARAM;
    let single_layer_lora_bytes = (single_layer_lora_elems as u64) * BYTES_PER_F32_PARAM;
    let weight_working_set_bytes = single_layer_bytes;
    let trainable_param_and_grad_bytes = (single_layer_bytes + single_layer_lora_bytes) * 2;
    let activation_working_set_bytes =
        (hidden_size as u64) * DEFAULT_ACT_SEQ_BUDGET * BYTES_PER_F32_PARAM;
    let chunked_logits_bytes = (vocab_size as u64) * DEFAULT_ACT_SEQ_BUDGET * BYTES_PER_F32_PARAM;
    let host_bytes_peak = STREAMED_LOMO_HEADER_BYTES
        + weight_working_set_bytes
        + trainable_param_and_grad_bytes
        + activation_working_set_bytes
        + chunked_logits_bytes
        + STREAMED_LOMO_IO_STAGING_BYTES
        + STREAMED_LOMO_INFERENCE_FLOOR_BYTES
        + STREAMED_LOMO_SAFETY_HEADROOM_BYTES;

    flm_common::resource_plan::ResourcePlan {
        host_bytes_peak,
        device_bytes_peak: 0,
        scratch_disk_bytes: 0,
        inference_floor_bytes: STREAMED_LOMO_INFERENCE_FLOOR_BYTES,
        breakdown: flm_common::resource_plan::PlanBreakdown {
            header_bytes: STREAMED_LOMO_HEADER_BYTES,
            weight_working_set_bytes,
            trainable_param_and_grad_bytes,
            optimizer_state_bytes: 0,
            activation_working_set_bytes,
            chunked_logits_bytes,
            io_staging_bytes: STREAMED_LOMO_IO_STAGING_BYTES,
            scratch_disk_bytes: 0,
            inference_floor_bytes: STREAMED_LOMO_INFERENCE_FLOOR_BYTES,
            safety_headroom_bytes: STREAMED_LOMO_SAFETY_HEADROOM_BYTES,
        },
    }
}

fn validate_tokens_and_targets(
    tokens: &[u32],
    targets: &[u32],
    vocab_size: usize,
) -> Result<usize, String> {
    if tokens.is_empty() || tokens.len() != targets.len() {
        return Err(format!(
            "StreamedMoeTrainer requires non-empty equal-length tokens ({}) and targets ({})",
            tokens.len(),
            targets.len()
        ));
    }
    for (pos, (&tok, &tgt)) in tokens.iter().zip(targets).enumerate() {
        if (tok as usize) >= vocab_size {
            return Err(format!(
                "StreamedMoeTrainer input token_id {tok} at pos {pos} >= vocab_size {vocab_size}"
            ));
        }
        if (tgt as usize) >= vocab_size {
            return Err(format!(
                "StreamedMoeTrainer target token_id {tgt} at pos {pos} >= vocab_size {vocab_size}"
            ));
        }
    }
    Ok(tokens.len())
}

fn make_lomo_tape(num_layers: usize, seq_len: usize, hidden_size: usize) -> Result<Tape, String> {
    let retained_cap = ((num_layers + 2) as u64)
        .saturating_mul(seq_len as u64)
        .saturating_mul(hidden_size as u64)
        .saturating_mul(BYTES_PER_F32_PARAM)
        .saturating_mul(ARENA_HEADROOM_FACTOR)
        .max(MIN_RETAINED_ARENA_BYTES);
    let saved = SavedTensors::from_policy(ArenaPolicy::TrainingRetained {
        num_layers: num_layers.max(1),
        seq_len: seq_len.max(1),
        micro_batch_size: 1,
        hidden_size,
        retained_bytes_cap: retained_cap,
    })
    .map_err(str::to_owned)?;
    Ok(Tape::new(saved, LayerIdx::new(0)))
}

impl StreamedMoeTrainer {
    /// Construct a zero-PRNG disk-streamed `LOMO` trainer directly from a `SafeTensors` checkpoint on disk (`L179.D`).
    ///
    /// Validates all layer and expert tensor shapes upfront without keeping multi-layer weights in host RAM.
    ///
    /// # Errors
    /// Returns an error if `checkpoint_path` is missing, malformed, or lacks required layer/expert tensors.
    pub fn from_safetensors_lomo(
        checkpoint_path: &Path,
        work_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let (resolved, probed, tok_embd, lm_head) =
            probe_and_load_boundary_tables(checkpoint_path, None)?;
        let (d, nl, ne, tk, v) = (
            probed.hidden_size,
            probed.num_layers,
            probed.num_experts,
            probed.top_k,
            probed.vocab_size,
        );
        let mut attn_loras = Vec::with_capacity(nl);
        let mut moe_banks = Vec::with_capacity(nl);
        for l_idx in 0..nl {
            let attn_delta = flm_model::LoraDelta::new_with_scale(
                format!("model.layers.{l_idx}.self_attn.q_proj.lora_A.weight"),
                d,
                d,
                0.0,
                vec![0.0_f32; d],
                vec![0.0_f32; d],
            )
            .map_err(|e| e.to_string())?;
            attn_loras.push(attn_delta);
            let mut bank = PagedExpertLoraBank::new_seeded(l_idx, d, ne, tk, 1, 0.0, 0)
                .map_err(|e| e.to_string())?;
            bank.router_gate_lora.lora_a.fill(0.0);
            bank.router_gate_lora.lora_b.fill(0.0);
            for ad in &mut bank.expert_adapters {
                ad.lora_a.fill(0.0);
                ad.lora_b.fill(0.0);
            }
            moe_banks.push(bank);
        }
        let checkpoint_store = StreamedMoeCheckpointStore::new(resolved, work_dir, None)?;
        let resource_plan = build_o1_layer_resource_plan(d, ne, v, 0);
        Ok(Self {
            num_layers: nl,
            hidden_size: d,
            num_experts: ne,
            top_k: tk,
            vocab_size: v,
            tok_embd,
            lm_head,
            attn_loras,
            moe_banks,
            resource_plan,
            checkpoint_store,
        })
    }

    /// Construct a disk-streamed `MoE` trainer from a `SafeTensors` checkpoint on disk with trainable `LoRA` banks.
    ///
    /// # Errors
    /// Returns an error if `checkpoint_path` fails validation or `LoRA` initialization fails.
    pub fn from_safetensors_with_lora(
        checkpoint_path: &Path,
        work_dir: Option<&Path>,
        (top_k, lora_rank, lora_scale): (usize, usize, f32),
        seed: u64,
    ) -> Result<Self, String> {
        Self::init_from_checkpoint_inner(
            checkpoint_path,
            work_dir,
            None,
            (Some(top_k), lora_rank, lora_scale),
            seed,
        )
    }

    fn init_from_checkpoint_inner(
        checkpoint_path: &Path,
        work_dir: Option<&Path>,
        owned_src: Option<Arc<OwnedScratchDir>>,
        (opt_top_k, lora_rank, lora_scale): (Option<usize>, usize, f32),
        seed: u64,
    ) -> Result<Self, String> {
        if lora_rank == 0 {
            return Err("StreamedMoeTrainer lora_rank must be > 0".to_owned());
        }
        let (resolved, probed, tok_embd, lm_head) =
            probe_and_load_boundary_tables(checkpoint_path, opt_top_k)?;
        let (d, nl, ne, tk, v) = (
            probed.hidden_size,
            probed.num_layers,
            probed.num_experts,
            probed.top_k,
            probed.vocab_size,
        );
        let mut rng = JobSeededRng::new(seed);
        let mut attn_loras = Vec::with_capacity(nl);
        let mut moe_banks = Vec::with_capacity(nl);
        for layer_idx in 0..nl {
            let lora_a: Vec<f32> = (0..lora_rank * d)
                .map(|_i| rng.uniform_signed_f32(MOE_LORA_INIT_LIMIT))
                .collect();
            let lora_b: Vec<f32> = (0..d * lora_rank)
                .map(|_i| rng.uniform_signed_f32(MOE_LORA_INIT_LIMIT))
                .collect();
            let attn_delta = flm_model::LoraDelta::new_with_scale(
                format!("model.layers.{layer_idx}.self_attn.q_proj.lora_A.weight"),
                d,
                d,
                lora_scale,
                lora_a,
                lora_b,
            )
            .map_err(|e| e.to_string())?;
            attn_loras.push(attn_delta);

            let mut bank = PagedExpertLoraBank::new_seeded(
                layer_idx,
                d,
                ne,
                tk,
                lora_rank,
                lora_scale,
                seed.wrapping_add((layer_idx as u64 + 1) * LORA_BANK_SEED_STRIDE),
            )
            .map_err(|e| e.to_string())?;
            for exp_adapter in &mut bank.expert_adapters {
                for val in &mut exp_adapter.lora_a {
                    *val = rng.uniform_signed_f32(EXPERT_LORA_A_INIT_LIMIT);
                }
            }
            moe_banks.push(bank);
        }
        let checkpoint_store = StreamedMoeCheckpointStore::new(resolved, work_dir, owned_src)?;
        let resource_plan = build_o1_layer_resource_plan(d, ne, v, lora_rank);
        Ok(Self {
            num_layers: nl,
            hidden_size: d,
            num_experts: ne,
            top_k: tk,
            vocab_size: v,
            tok_embd,
            lm_head,
            attn_loras,
            moe_banks,
            resource_plan,
            checkpoint_store,
        })
    }

    /// Build a disk-streamed `MoE` trainer from [`StreamedMoeConfig`] and `seed` by materializing an on-disk `SafeTensors` checkpoint.
    ///
    /// # Errors
    /// Returns an error if any dimension is zero, `top_k > num_experts`, or disk/adapter construction fails.
    pub fn from_config(config: StreamedMoeConfig, seed: u64) -> Result<Self, String> {
        Self::new_seeded(
            config.num_layers,
            config.hidden_size,
            config.num_experts,
            config.top_k,
            config.vocab_size,
            (config.lora_rank, config.lora_scale),
            seed,
        )
    }

    /// Build a disk-streamed `MoE` trainer backed by an on-disk `SafeTensors` checkpoint with `O(1 layer)` [`flm_common::resource_plan::ResourcePlan`].
    ///
    /// # Errors
    /// Returns an error if any dimension is zero, `top_k > num_experts`, or checkpoint/adapter construction fails.
    pub fn new_seeded(
        num_layers: usize,
        hidden_size: usize,
        num_experts: usize,
        top_k: usize,
        vocab_size: usize,
        (lora_rank, lora_scale): (usize, f32),
        seed: u64,
    ) -> Result<Self, String> {
        let cfg = StreamedMoeConfig {
            num_layers,
            hidden_size,
            num_experts,
            top_k,
            vocab_size,
            lora_rank,
            lora_scale,
        };
        let src_dir = Arc::new(OwnedScratchDir::create_unique("src")?);
        let st_path = src_dir.path().join(STUDENT_SAFETENSORS_FILENAME);
        write_moe_safetensors_checkpoint(&st_path, cfg, seed)?;
        Self::init_from_checkpoint_inner(
            &st_path,
            None,
            Some(src_dir),
            (Some(top_k), lora_rank, lora_scale),
            seed.wrapping_add(1),
        )
    }

    /// Return the underlying source `.safetensors` checkpoint path on disk.
    #[must_use]
    pub fn checkpoint_path(&self) -> &Path {
        self.checkpoint_store.source_path()
    }

    /// Return the cumulative count of per-layer `SafeTensors` disk streams executed by this trainer.
    #[must_use]
    pub fn streamed_layer_loads_count(&self) -> usize {
        self.checkpoint_store.loads_count()
    }

    /// Stream a single layer's weights (`attn_w`, `gate_w`, `expert_w`) from `SafeTensors` on disk.
    ///
    /// # Errors
    /// Returns an error if the on-disk `SafeTensors` file or any layer tensor is missing/corrupt.
    pub fn stream_layer_from_disk(&self, layer_idx: usize) -> Result<StreamedLayerWeights, String> {
        self.checkpoint_store
            .stream_layer(layer_idx, self.hidden_size, self.num_experts)
    }

    /// Export the complete updated `MoE` model (incorporating any `LOMO` layer shards) to `dst_path`.
    ///
    /// # Errors
    /// Returns an error if streaming or writing any layer fails.
    pub fn export_updated_safetensors(&self, dst_path: &Path) -> Result<(), String> {
        self.checkpoint_store.export_full_checkpoint(
            dst_path,
            (
                self.vocab_size,
                self.hidden_size,
                self.num_layers,
                self.num_experts,
                self.top_k,
            ),
            &self.tok_embd,
            &self.lm_head,
        )
    }

    /// Evaluate causal sequence logits (`[tokens.len(), vocab_size]`) by streaming one layer at a time from disk.
    ///
    /// # Errors
    /// Returns an error if `tokens` is empty, any token ID `>= vocab_size`, or disk streaming fails.
    pub fn forward_causal_logits(
        &self,
        tokens: &[u32],
        mode: ParamFilterMode,
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("forward_causal_logits requires non-empty tokens".to_owned());
        }
        for (pos, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= self.vocab_size {
                return Err(format!(
                    "forward_causal_logits token_id {tok} at pos {pos} >= vocab_size {}",
                    self.vocab_size
                ));
            }
        }
        let mut tape = make_lomo_tape(self.num_layers, tokens.len(), self.hidden_size)?;
        let acts = self.forward_micro_batch_with_tape(
            &mut tape,
            tokens,
            mode.uses_attn_or_router_lora(),
            mode.uses_expert_lora(),
        )?;
        let d = self.hidden_size;
        let mut logits = vec![0.0_f32; tokens.len() * self.vocab_size];
        for (h_tok, l_row) in acts
            .final_h
            .chunks_exact(d)
            .zip(logits.chunks_exact_mut(self.vocab_size))
        {
            for (dst, w_row) in l_row.iter_mut().zip(self.lm_head.chunks_exact(d)) {
                *dst = w_row.iter().zip(h_tok).map(|(&r, &x)| r * x).sum();
            }
        }
        Ok(logits)
    }

    /// Strictly validated causal cross-entropy loss streaming layer weights from `SafeTensors` on disk.
    ///
    /// # Errors
    /// Returns an error if `tokens` / `targets` are empty, mismatched, out-of-bounds, or disk streaming fails.
    pub fn try_forward_loss(
        &self,
        tokens: &[u32],
        targets: &[u32],
        mode: ParamFilterMode,
    ) -> Result<f32, String> {
        let seq_len = validate_tokens_and_targets(tokens, targets, self.vocab_size)?;
        let logits = self.forward_causal_logits(tokens, mode)?;
        let mut total_loss = 0.0_f32;
        for (l_row, &tgt_u32) in logits.chunks_exact(self.vocab_size).zip(targets) {
            let tgt = tgt_u32 as usize;
            let max_l = l_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denom: f32 = l_row.iter().map(|&v| (v - max_l).exp()).sum();
            let tgt_l = l_row.get(tgt).copied().ok_or_else(|| {
                format!("target token {tgt} outside vocab_size {}", self.vocab_size)
            })?;
            total_loss -= (tgt_l - max_l) - denom.ln();
        }
        Ok(total_loss / usize_to_f32_bounded(seq_len))
    }

    /// Evaluate the scalar mean causal cross-entropy loss over `tokens` and `targets`.
    ///
    /// Logs an error and returns `f32::NAN` if any token/target is out of vocabulary bounds or disk streaming fails.
    #[must_use]
    pub fn forward_loss(&self, tokens: &[u32], targets: &[u32], mode: ParamFilterMode) -> f32 {
        match self.try_forward_loss(tokens, targets, mode) {
            Ok(loss) => loss,
            Err(err) => {
                tracing::error!(error = %err, "StreamedMoeTrainer::forward_loss failed validation or disk stream");
                f32::NAN
            }
        }
    }

    /// Execute a single causal micro-batch forward + [`Tape`]-driven disk-streamed backward + fused/filtered update step.
    ///
    /// # Errors
    /// Returns an error if `tokens` / `targets` are invalid or any `SafeTensors` layer stream/write fails.
    pub fn step_micro_batch(
        &mut self,
        tokens: &[u32],
        targets: &[u32],
        mode: ParamFilterMode,
        learning_rate: f32,
    ) -> Result<StreamedMoeStepReport, String> {
        let seq_len = validate_tokens_and_targets(tokens, targets, self.vocab_size)?;
        let mut tape = make_lomo_tape(self.num_layers, seq_len, self.hidden_size)?;
        let (report, _tape_rep) =
            self.step_micro_batch_with_tape(&mut tape, tokens, targets, mode, learning_rate)?;
        Ok(report)
    }

    /// Execute a single causal micro-batch step recording onto an explicit [`Tape`].
    ///
    /// # Errors
    /// Returns an error if validation, `Tape` checkpointing, or disk `SafeTensors` streaming fails.
    pub fn step_micro_batch_with_tape(
        &mut self,
        tape: &mut Tape,
        tokens: &[u32],
        targets: &[u32],
        mode: ParamFilterMode,
        learning_rate: f32,
    ) -> Result<(StreamedMoeStepReport, BackwardExecutionReport), String> {
        let seq_len = validate_tokens_and_targets(tokens, targets, self.vocab_size)?;
        let d = self.hidden_size;
        let inv_seq = 1.0_f32 / usize_to_f32_bounded(seq_len);

        let activations = self.forward_micro_batch_with_tape(
            tape,
            tokens,
            mode.uses_attn_or_router_lora(),
            mode.uses_expert_lora(),
        )?;
        let tape_report = tape.plan_backward_traversal();

        let (total_loss, mut grad_h_flat) =
            self.backward_lm_head(targets, &activations.final_h, mode, learning_rate, inv_seq)?;

        let mut stats = LayerStepStats {
            peak_working_bytes: activations.peak_streamed_layer_bytes,
            ..LayerStepStats::default()
        };
        for &lidx in &tape_report.recomputed_layers {
            let layer_idx = lidx.get();
            let boundary = tape
                .saved()
                .layer_boundary(lidx)
                .map_err(str::to_owned)?
                .to_vec();
            tape.saved_mut()
                .recompute_scratch_mut()
                .copy_from_slice(&boundary);
            self.backward_and_update_layer(
                layer_idx,
                &boundary,
                &activations,
                (mode, learning_rate),
                &mut grad_h_flat,
                &mut stats,
            )?;
        }

        if mode == ParamFilterMode::AllParameters {
            for (&raw_tok, grad_h) in tokens.iter().zip(grad_h_flat.chunks_exact(d)) {
                let tok = raw_tok as usize;
                if let Some(row) = self.tok_embd.get_mut(tok * d..(tok + 1) * d) {
                    for (r_val, &g_val) in row.iter_mut().zip(grad_h) {
                        *r_val -= learning_rate * g_val;
                    }
                }
            }
        }

        let active_experts: Vec<usize> = activations.global_active_set.into_iter().collect();
        let observed_rss = flm_model::current_peak_rss_bytes().max(stats.peak_working_bytes);
        let inactive_expert_count = self.num_experts.saturating_sub(active_experts.len());

        let step_report = StreamedMoeStepReport {
            loss: total_loss * inv_seq,
            active_experts,
            inactive_expert_count,
            router_gate_grad_norm: stats.router_gate_grad_sq_sum.sqrt(),
            active_expert_grad_norm: stats.active_expert_grad_sq_sum.sqrt(),
            max_inactive_expert_grad: stats.max_inactive_expert_grad,
            max_inactive_expert_param_delta: stats.max_inactive_expert_param_delta,
            working_set_bytes_peak: stats.peak_working_bytes,
            planned_host_bytes_peak: self.resource_plan.host_bytes_peak,
            observed_rss_bytes: observed_rss,
        };
        Ok((step_report, tape_report))
    }
}
