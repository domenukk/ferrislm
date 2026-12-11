//! Batched GPU multi-session lockstep decode (`M = slots.len()`) (`L172.C.2`).

mod attention;
mod mlp;

use std::sync::Arc;

use attention::{
    record_lockstep_gqa_attention, record_lockstep_kda_attention, record_lockstep_mla_attention,
};
use flm_common::{LayerIdx, Result};
use flm_model::{
    AttentionModule, MlpModule,
    model::{
        LayerState, Model,
        graph_weights::{AttentionWeights, MlpWeights},
    },
    modules::FusedAddRmsNormBindings,
};
use flm_ops::kernels::embed_gather::{EMBED_GATHER_WORKGROUP_SIZE, EmbedGatherParams};
use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch, Stage, TypedBuffer};
use mlp::{execute_lockstep_moe_mlp, record_lockstep_dense_mlp};

use super::{
    DECODE_STEP_TOKENS, HeterogeneousBranchSlot,
    helpers::{decode_uses_gpu_embed_gather, map_compute_error},
    replay::record_submissions_for_step,
};
use crate::{
    control_vector::active_control_vectors,
    gpu_decode_state::GpuDecodeState,
    prefill::SMALL_M_MAX_BATCH,
    speculative::gpu_verify::{
        BatchedLinearBuffers, BatchedLinearCtx, dispatch_batched_linear_rows,
    },
};

pub(super) const BYTES_PER_F32: u64 = 4;
pub(super) const BYTES_PER_U32: u64 = 4;
const KV_VIEW_TABLE_SLOTS: usize = 8;
const KV_VIEW_TABLE_WORDS: usize = 32;
const MIN_LOCKSTEP_GPU_SLOTS: usize = 2;
pub(super) const SINGLE_ROW: usize = 1;
pub(super) const SINGLE_ROW_U32: u32 = 1;
const NO_POSITIONS_FLAG: u32 = 0;
const CLIP_COUNTER_ZERO: u32 = 0;
const SINGLE_SUBMISSION_COUNT: usize = 1;
pub(super) const DEFAULT_ROPE_THETA_F32: f32 = 10_000.0;
pub(super) const FALLBACK_STORAGE_ALIGN_BYTES: u64 = 256;
pub(super) const ALIGNED_STEP_WORDS_STRIDE: usize = 64;
const NIBBLES_PER_WORD: usize = 8;

const ERR_DIM_OVERFLOW: &str = "Lockstep GPU dimension overflowed u32";
pub(super) const ERR_SLICE_OOB: &str = "Lockstep GPU buffer slice out of bounds";
const ERR_MISSING_GPU_STATE: &str = "Lockstep GPU slot missing initialized GpuDecodeState";
pub(super) const ERR_MISSING_KV_BUF: &str =
    "Lockstep GPU attention layer missing device KV/recurrent buffer";
pub(super) const ERR_UNALIGNED_MLA_KV_A: &str =
    "Lockstep GPU MLA kv_a rows violate storage offset alignment";

static LOCKSTEP_SCRATCH_ALLOCATIONS_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Total number of `LockstepGpuScratch` buffer-arena allocations executed (`L180.E`).
#[must_use]
pub fn lockstep_scratch_allocations_total() -> u64 {
    LOCKSTEP_SCRATCH_ALLOCATIONS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset [`lockstep_scratch_allocations_total`] to zero (`L180.E`).
pub fn reset_lockstep_scratch_allocations_total() {
    LOCKSTEP_SCRATCH_ALLOCATIONS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// `#[repr(C)]` 32-word (`128 B`) GPU descriptor table matching `flm_runtime::KvViewTable` (`L172.C.2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LockstepGpuKvViewTable {
    /// Per-slot KV base offset (`[u32; 8]`).
    pub base_offset: [u32; KV_VIEW_TABLE_SLOTS],
    /// Per-slot active KV length (`[u32; 8]`).
    pub seq_len: [u32; KV_VIEW_TABLE_SLOTS],
    /// Per-slot ring capacity (`[u32; 8]`).
    pub ring_capacity: [u32; KV_VIEW_TABLE_SLOTS],
    /// Per-slot RoPE position (`[u32; 8]`).
    pub rope_pos: [u32; KV_VIEW_TABLE_SLOTS],
}

impl LockstepGpuKvViewTable {
    fn to_words_for_slots(
        slots: &[HeterogeneousBranchSlot<'_>],
        pos_offsets: &[u32],
    ) -> [u32; KV_VIEW_TABLE_WORDS] {
        let mut words = [0u32; KV_VIEW_TABLE_WORDS];
        for (idx, (slot, &pos)) in slots
            .iter()
            .zip(pos_offsets.iter())
            .take(KV_VIEW_TABLE_SLOTS)
            .enumerate()
        {
            let mut ring_cap = 0u32;
            for ls in &slot.state.model_state.layers {
                match ls {
                    LayerState::Mla(m) if m.max_seq_len > 0 => {
                        ring_cap = match u32::try_from(m.max_seq_len) {
                            Ok(v) => v,
                            Err(err) => {
                                tracing::debug!(error = %err, "max_seq_len overflowed u32");
                                u32::MAX
                            }
                        };
                        break;
                    }
                    LayerState::Gqa(g) if g.max_seq_len > 0 => {
                        ring_cap = match u32::try_from(g.max_seq_len) {
                            Ok(v) => v,
                            Err(err) => {
                                tracing::debug!(error = %err, "max_seq_len overflowed u32");
                                u32::MAX
                            }
                        };
                        break;
                    }
                    _ => {}
                }
            }
            let base_off = match u32::try_from(idx) {
                Ok(v) => v.saturating_mul(ring_cap),
                Err(err) => {
                    tracing::debug!(error = %err, "slot index overflowed u32");
                    0
                }
            };
            if let Some(w) = words.get_mut(idx) {
                *w = base_off;
            }
            if let Some(w) = words.get_mut(KV_VIEW_TABLE_SLOTS + idx) {
                *w = pos;
            }
            if let Some(w) = words.get_mut(KV_VIEW_TABLE_SLOTS * 2 + idx) {
                *w = ring_cap;
            }
            if let Some(w) = words.get_mut(KV_VIEW_TABLE_SLOTS * 3 + idx) {
                *w = pos;
            }
        }
        words
    }
}

/// Returns `true` when `slots` can execute in a true batched GPU multi-session lockstep pass (`L172.C.2`).
#[must_use]
pub fn can_use_batched_gpu_lockstep(
    model: &Model,
    slots: &[HeterogeneousBranchSlot<'_>],
    is_cpu_device: bool,
) -> bool {
    if is_cpu_device
        || slots.len() < MIN_LOCKSTEP_GPU_SLOTS
        || slots.len() > SMALL_M_MAX_BATCH
        || model.config.hidden_size == 0
        || model.config.vocab_size == 0
        || model.gemma4_ext.is_some()
        || model.requires_per_token_gpu_prefill()
        || model.embedding_multiplier().is_some()
        || model.residual_multiplier().is_some()
        || model.logit_scale().is_some()
    {
        return false;
    }
    let align = match model.context.caps().min_storage_buffer_offset_alignment {
        0 => FALLBACK_STORAGE_ALIGN_BYTES,
        v => v,
    };
    for layer in &model.layers {
        if !layer.is_active() {
            continue;
        }
        match &layer.attention {
            AttentionModule::Gqa(gqa) => {
                if gqa.has_active_lora() || gqa.attn_output_gate {
                    return false;
                }
            }
            AttentionModule::Mla(mla) => {
                if mla.has_active_lora() || mla.dsa_indexer.is_some() {
                    return false;
                }
                if !mla.is_standard_dims() {
                    return false;
                }
                let kv_rank = mla.kv_a_layernorm.dim;
                let hidden = mla.hidden_size;
                let words_per_row = hidden.div_euclid(NIBBLES_PER_WORD);
                let groups_per_row =
                    hidden.div_euclid(flm_model::constants::QUANT_GROUP_SIZE.max(1));
                let w_bytes =
                    (kv_rank.saturating_mul(words_per_row) as u64).saturating_mul(BYTES_PER_F32);
                let g_bytes =
                    (kv_rank.saturating_mul(groups_per_row) as u64).saturating_mul(BYTES_PER_F32);
                if !w_bytes.is_multiple_of(align) || !g_bytes.is_multiple_of(align) {
                    return false;
                }
            }
            AttentionModule::Kda(kda) => {
                if kda.has_active_lora() {
                    return false;
                }
            }
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {
                return false;
            }
        }
        match &layer.mlp {
            MlpModule::Dense(d) => {
                if d.has_active_lora() {
                    return false;
                }
            }
            MlpModule::Moe(m) => {
                if m.has_active_lora() {
                    return false;
                }
            }
        }
    }
    if model.lm_head_lora.is_some() {
        return false;
    }
    slots.iter().all(|s| {
        !s.state.force_cpu
            && !s.state.is_streaming_active()
            && active_control_vectors(model, s.state).is_none()
            && s.out_logits.len() == model.config.vocab_size
            && (s.token as usize) < model.word_embeddings.out_features
            && s.state.model_state.layers.iter().all(|ls| match ls {
                LayerState::Mla(c) => c.precision == flm_common::KvPrecision::F32,
                LayerState::Gqa(_) | LayerState::Kda { .. } => true,
                LayerState::Mamba2(_) | LayerState::Rwkv7(_) => false,
            })
    })
}

pub(super) fn dim_u32(val: usize) -> Result<u32> {
    u32::try_from(val)
        .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_DIM_OVERFLOW}: {e}")))
}

pub(super) fn dispatch_elementwise(
    cmd: &mut CommandStream,
    model: &Model,
    kernel: &dyn ComputeKernel,
    elements: usize,
    bindings: &[&dyn Binding],
    push: &[u8],
) -> Result<()> {
    let [wg_x, _, _] = kernel.workgroup_size();
    let elems_u32 = dim_u32(elements)?;
    cmd.dispatch_with(
        kernel,
        Dispatch::linear(elems_u32.div_ceil(wg_x.max(1))),
        bindings,
        push,
    )
    .map_err(|e| map_compute_error(model, &e))
}

#[derive(Debug)]
pub(crate) struct LockstepGpuScratch {
    pub(super) cap_m: usize,
    pub(super) hidden_dim: usize,
    pub(super) vocab_size: usize,
    pub(super) num_layers: usize,
    pub(super) max_top_k: usize,
    pub(super) max_union: usize,
    pub(super) moe_hazard_capacity_primed: bool,
    pub(super) cmd_stream: Option<CommandStream>,
    pub(super) host_tokens: Vec<u32>,
    pub(super) host_logits: Vec<f32>,
    pub(super) host_h: Vec<f32>,
    pub(super) host_mla_step_words: Vec<u32>,
    pub(super) host_router_idx_batch: Vec<u32>,
    pub(super) host_moe_pairs: Vec<(u32, usize, usize)>,
    pub(super) host_moe_unique_ids: Vec<u32>,
    pub(super) host_moe_masks: Vec<u32>,
    pub(super) host_moe_group_ranges: Vec<(usize, usize)>,
    pub(super) host_moe_down_masks: Vec<u32>,
    pub(super) tokens_buf: TypedBuffer<u32>,
    pub(super) kv_view_table_buf: TypedBuffer<u32>,
    pub(super) h_batch_buf: TypedBuffer<f32>,
    pub(super) attn_in_batch_buf: TypedBuffer<f32>,
    pub(super) attn_out_batch_buf: TypedBuffer<f32>,
    pub(super) m_in_batch_buf: TypedBuffer<f32>,
    pub(super) normed_batch_buf: TypedBuffer<f32>,
    pub(super) batch_logits_buf: TypedBuffer<f32>,
    pub(super) tile_a_buf: TypedBuffer<f32>,
    pub(super) tile_b_buf: TypedBuffer<f32>,
    pub(super) gqa_q_batch: TypedBuffer<f32>,
    pub(super) gqa_k_batch: TypedBuffer<f32>,
    pub(super) gqa_v_batch: TypedBuffer<f32>,
    pub(super) gqa_mid_batch: TypedBuffer<f32>,
    pub(super) gqa_q_row: TypedBuffer<f32>,
    pub(super) gqa_k_row: TypedBuffer<f32>,
    pub(super) gqa_v_row: TypedBuffer<f32>,
    pub(super) gqa_out_row: TypedBuffer<f32>,
    pub(super) mla_qa_batch: TypedBuffer<f32>,
    pub(super) mla_qa_norm_batch: TypedBuffer<f32>,
    pub(super) mla_q_full_batch: TypedBuffer<f32>,
    pub(super) mla_kv_lat_batch: TypedBuffer<f32>,
    pub(super) mla_kv_lat_norm_batch: TypedBuffer<f32>,
    pub(super) mla_k_pe_batch: TypedBuffer<f32>,
    pub(super) mla_v_batch: TypedBuffer<f32>,
    pub(super) mla_gate_batch: TypedBuffer<f32>,
    pub(super) mla_q_row: TypedBuffer<f32>,
    pub(super) mla_k_pe_row: TypedBuffer<f32>,
    pub(super) mla_v_row: TypedBuffer<f32>,
    pub(super) mla_step_words: TypedBuffer<u32>,
    pub(super) kda_q_batch: TypedBuffer<f32>,
    pub(super) kda_k_batch: TypedBuffer<f32>,
    pub(super) kda_v_batch: TypedBuffer<f32>,
    pub(super) kda_f_batch: TypedBuffer<f32>,
    pub(super) kda_b_batch: TypedBuffer<f32>,
    pub(super) kda_g_batch: TypedBuffer<f32>,
    pub(super) kda_mid_batch: TypedBuffer<f32>,
    pub(super) kda_q_row: TypedBuffer<f32>,
    pub(super) kda_k_row: TypedBuffer<f32>,
    pub(super) kda_v_row: TypedBuffer<f32>,
    pub(super) kda_f_row: TypedBuffer<f32>,
    pub(super) kda_b_row: TypedBuffer<f32>,
    pub(super) kda_g_row: TypedBuffer<f32>,
    pub(super) kda_q_conv: TypedBuffer<f32>,
    pub(super) kda_k_conv: TypedBuffer<f32>,
    pub(super) kda_v_conv: TypedBuffer<f32>,
    pub(super) kda_decay: TypedBuffer<f32>,
    pub(super) kda_beta: TypedBuffer<f32>,
    pub(super) kda_ssm_out: TypedBuffer<f32>,
    pub(super) kda_norm_out: TypedBuffer<f32>,
    pub(super) dense_gate_batch: TypedBuffer<f32>,
    pub(super) dense_up_batch: TypedBuffer<f32>,
    pub(super) dense_act_batch: TypedBuffer<f32>,
    pub(super) dense_out_batch: TypedBuffer<f32>,
    pub(super) slot_m_in_bufs: Vec<TypedBuffer<f32>>,
    pub(super) slot_idx_bufs: Vec<TypedBuffer<u32>>,
    pub(super) slot_w_bufs: Vec<TypedBuffer<f32>>,
    pub(super) slot_expert_out_bufs: Vec<TypedBuffer<f32>>,
    pub(super) slot_mlp_out_bufs: Vec<TypedBuffer<f32>>,
    pub(super) moe_router_idx_batch: TypedBuffer<u32>,
    pub(super) moe_mlp_out_batch: TypedBuffer<f32>,
    pub(super) moe_routed_gate: TypedBuffer<f32>,
    pub(super) moe_routed_up: TypedBuffer<f32>,
    pub(super) moe_routed_act: TypedBuffer<f32>,
    pub(super) moe_down_in: TypedBuffer<f32>,
    pub(super) moe_down_out: TypedBuffer<f32>,
    pub(super) moe_unique_slots: TypedBuffer<u32>,
    pub(super) moe_token_mask: TypedBuffer<u32>,
    pub(super) moe_down_masks: TypedBuffer<u32>,
    pub(super) moe_down_slot_buf: TypedBuffer<u32>,
    pub(super) moe_down_mask_buf: TypedBuffer<u32>,
}

impl LockstepGpuScratch {
    fn allocate(model: &Model, m: usize) -> Result<Self> {
        let ctx = model.context.as_ref();
        let hidden = model.config.hidden_size.max(1);
        let vocab = model.config.vocab_size.max(1);
        let mut max_top_k = model.config.num_experts_per_tok.max(1);
        let mut max_experts = model.config.num_experts.max(1);
        let mut max_gqa = (1usize, 1usize);
        let mut max_mla = (1usize, 1usize, 1usize, 1usize, 1usize, 1usize);
        let mut max_kda = (1usize, 1usize);
        let mut max_inter = (1usize, 1usize);

        for layer in &model.layers {
            match &layer.attention {
                AttentionModule::Gqa(g) => {
                    max_gqa.0 = max_gqa.0.max(g.num_heads * g.head_dim);
                    max_gqa.1 = max_gqa.1.max(g.num_kv_heads * g.head_dim);
                }
                AttentionModule::Mla(mla) => {
                    max_mla.0 = max_mla.0.max(mla.q_a_layernorm.dim);
                    max_mla.1 = max_mla.1.max(mla.num_heads * mla.qk_head_dim);
                    max_mla.2 = max_mla.2.max(mla.kv_a_layernorm.dim);
                    max_mla.3 = max_mla.3.max(mla.qk_rope_head_dim);
                    max_mla.4 = max_mla.4.max(mla.num_heads * mla.v_head_dim);
                    max_mla.5 = max_mla.5.max(mla.num_heads);
                }
                AttentionModule::Kda(k) => {
                    max_kda.0 = max_kda.0.max(k.proj_dim);
                    max_kda.1 = max_kda.1.max(k.num_heads);
                }
                AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
            }
            match &layer.mlp {
                MlpModule::Dense(d) => max_inter.0 = max_inter.0.max(d.intermediate_size),
                MlpModule::Moe(moe) => {
                    max_top_k = max_top_k.max(moe.top_k.max(1));
                    max_experts = max_experts.max(moe.num_experts.max(1));
                    max_inter.0 = max_inter.0.max(moe.shared_gate_proj.out_features);
                    max_inter.1 = max_inter.1.max(moe.moe_intermediate_size);
                }
            }
        }
        let max_wide_col = vocab
            .max(hidden)
            .max(max_inter.0)
            .max(max_gqa.0)
            .max(max_mla.1)
            .max(max_mla.4)
            .max(max_kda.0);
        let alloc_floats = |len: usize| {
            TypedBuffer::<f32>::storage(ctx, len.max(1)).map_err(|e| map_compute_error(model, &e))
        };
        let alloc_words = |len: usize| {
            TypedBuffer::<u32>::storage(ctx, len.max(1)).map_err(|e| map_compute_error(model, &e))
        };
        let mut slot_m_in_bufs = Vec::with_capacity(m);
        let mut slot_idx_bufs = Vec::with_capacity(m);
        let mut slot_w_bufs = Vec::with_capacity(m);
        let mut slot_expert_out_bufs = Vec::with_capacity(m);
        let mut slot_mlp_out_bufs = Vec::with_capacity(m);
        for _ in 0..m {
            slot_m_in_bufs.push(alloc_floats(hidden)?);
            slot_idx_bufs.push(alloc_words(max_top_k)?);
            slot_w_bufs.push(alloc_floats(max_top_k)?);
            slot_expert_out_bufs.push(alloc_floats(max_top_k * hidden)?);
            slot_mlp_out_bufs.push(alloc_floats(hidden)?);
        }
        let max_pairs = m.saturating_mul(max_top_k).max(1);
        let max_union = max_pairs.min(max_experts).max(1);
        let moe_router_idx_batch =
            GpuDecodeState::allocate_readback_buffer(&model.context, max_pairs)?;
        let mut cmd_stream = CommandStream::new(Arc::clone(&model.context));
        cmd_stream.set_histogram_enabled(false);
        LOCKSTEP_SCRATCH_ALLOCATIONS_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Self {
            cap_m: m,
            hidden_dim: hidden,
            vocab_size: vocab,
            num_layers: model.layers.len(),
            max_top_k,
            max_union,
            moe_hazard_capacity_primed: false,
            cmd_stream: Some(cmd_stream),
            host_tokens: vec![0u32; m],
            host_logits: vec![0.0_f32; m * vocab],
            host_h: vec![0.0_f32; m * hidden],
            host_mla_step_words: vec![0u32; m * ALIGNED_STEP_WORDS_STRIDE],
            host_router_idx_batch: vec![0u32; max_pairs],
            host_moe_pairs: Vec::with_capacity(max_pairs),
            host_moe_unique_ids: Vec::with_capacity(max_union),
            host_moe_masks: Vec::with_capacity(max_union),
            host_moe_group_ranges: Vec::with_capacity(max_union),
            host_moe_down_masks: Vec::with_capacity(max_union),
            tokens_buf: alloc_words(m)?,
            kv_view_table_buf: alloc_words(KV_VIEW_TABLE_WORDS)?,
            h_batch_buf: alloc_floats(m * hidden)?,
            attn_in_batch_buf: alloc_floats(m * hidden)?,
            attn_out_batch_buf: alloc_floats(m * hidden)?,
            m_in_batch_buf: alloc_floats(m * hidden)?,
            normed_batch_buf: alloc_floats(m * hidden)?,
            batch_logits_buf: alloc_floats(m * vocab)?,
            tile_a_buf: alloc_floats(m * max_wide_col)?,
            tile_b_buf: alloc_floats(m * max_wide_col)?,
            gqa_q_batch: alloc_floats(m * max_gqa.0)?,
            gqa_k_batch: alloc_floats(m * max_gqa.1)?,
            gqa_v_batch: alloc_floats(m * max_gqa.1)?,
            gqa_mid_batch: alloc_floats(m * max_gqa.0)?,
            gqa_q_row: alloc_floats(max_gqa.0)?,
            gqa_k_row: alloc_floats(max_gqa.1)?,
            gqa_v_row: alloc_floats(max_gqa.1)?,
            gqa_out_row: alloc_floats(max_gqa.0)?,
            mla_qa_batch: alloc_floats(m * max_mla.0)?,
            mla_qa_norm_batch: alloc_floats(m * max_mla.0)?,
            mla_q_full_batch: alloc_floats(m * max_mla.1)?,
            mla_kv_lat_batch: alloc_floats(m * max_mla.2)?,
            mla_kv_lat_norm_batch: alloc_floats(m * max_mla.2)?,
            mla_k_pe_batch: alloc_floats(m * max_mla.3)?,
            mla_v_batch: alloc_floats(m * max_mla.4)?,
            mla_gate_batch: alloc_floats(m * max_mla.5)?,
            mla_q_row: alloc_floats(max_mla.1)?,
            mla_k_pe_row: alloc_floats(max_mla.3)?,
            mla_v_row: alloc_floats(max_mla.4)?,
            mla_step_words: alloc_words(m * ALIGNED_STEP_WORDS_STRIDE)?,
            kda_q_batch: alloc_floats(m * max_kda.0)?,
            kda_k_batch: alloc_floats(m * max_kda.0)?,
            kda_v_batch: alloc_floats(m * max_kda.0)?,
            kda_f_batch: alloc_floats(m * max_kda.0)?,
            kda_b_batch: alloc_floats(m * max_kda.1)?,
            kda_g_batch: alloc_floats(m * max_kda.0)?,
            kda_mid_batch: alloc_floats(m * max_kda.0)?,
            kda_q_row: alloc_floats(max_kda.0)?,
            kda_k_row: alloc_floats(max_kda.0)?,
            kda_v_row: alloc_floats(max_kda.0)?,
            kda_f_row: alloc_floats(max_kda.0)?,
            kda_b_row: alloc_floats(max_kda.1)?,
            kda_g_row: alloc_floats(max_kda.0)?,
            kda_q_conv: alloc_floats(max_kda.0)?,
            kda_k_conv: alloc_floats(max_kda.0)?,
            kda_v_conv: alloc_floats(max_kda.0)?,
            kda_decay: alloc_floats(max_kda.0)?,
            kda_beta: alloc_floats(max_kda.1)?,
            kda_ssm_out: alloc_floats(max_kda.0)?,
            kda_norm_out: alloc_floats(max_kda.0)?,
            dense_gate_batch: alloc_floats(m * max_inter.0)?,
            dense_up_batch: alloc_floats(m * max_inter.0)?,
            dense_act_batch: alloc_floats(m * max_inter.0)?,
            dense_out_batch: alloc_floats(m * hidden)?,
            slot_m_in_bufs,
            slot_idx_bufs,
            slot_w_bufs,
            slot_expert_out_bufs,
            slot_mlp_out_bufs,
            moe_router_idx_batch,
            moe_mlp_out_batch: alloc_floats(m * hidden)?,
            moe_routed_gate: alloc_floats(m * max_union * max_inter.1)?,
            moe_routed_up: alloc_floats(m * max_union * max_inter.1)?,
            moe_routed_act: alloc_floats(m * max_union * max_inter.1)?,
            moe_down_in: alloc_floats(m * max_inter.1)?,
            moe_down_out: alloc_floats(m * hidden)?,
            moe_unique_slots: alloc_words(max_union)?,
            moe_token_mask: alloc_words(max_union)?,
            moe_down_masks: alloc_words(max_union)?,
            moe_down_slot_buf: alloc_words(SINGLE_ROW)?,
            moe_down_mask_buf: alloc_words(SINGLE_ROW)?,
        })
    }
}

pub(super) struct LockstepExecCtx<'a> {
    pub(super) model: &'a Model,
    pub(super) gpu: &'a Arc<GpuDecodeState>,
    pub(super) gather_qmm_kernel: &'a dyn ComputeKernel,
    pub(super) active_m: usize,
}

impl<'a> LockstepExecCtx<'a> {
    pub(super) fn linear_ctx(&self) -> BatchedLinearCtx<'a> {
        BatchedLinearCtx {
            model: self.model,
            gpu: self.gpu,
        }
    }
}

fn record_lockstep_embed_gather(
    cmd: &mut CommandStream,
    ctx: &LockstepExecCtx<'_>,
    sc: &mut LockstepGpuScratch,
    kv_words: &[u32; KV_VIEW_TABLE_WORDS],
) -> Result<()> {
    let model = ctx.model;
    sc.kv_view_table_buf
        .write(kv_words)
        .map_err(|e| map_compute_error(model, &e))?;
    let hidden = model.config.hidden_size;
    if decode_uses_gpu_embed_gather(model, ctx.gpu)
        && let Some(ew) = ctx.gpu.weights.word_embeddings()
    {
        sc.tokens_buf
            .write(&sc.host_tokens)
            .map_err(|e| map_compute_error(model, &e))?;
        let m_u32 = dim_u32(ctx.active_m)?;
        let hidden_u32 = dim_u32(hidden)?;
        let params = EmbedGatherParams {
            num_tokens: m_u32,
            hidden_dim: hidden_u32,
            has_positions: NO_POSITIONS_FLAG,
            vocab_size: dim_u32(model.config.vocab_size)?,
        };
        let grid = Dispatch::xy(hidden_u32.div_ceil(EMBED_GATHER_WORKGROUP_SIZE), m_u32);
        let recorded = match &ew.scale_bias {
            flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => {
                let kernel = ctx.gpu.kernels.embed_gather_4bit_packed_kernel()?;
                cmd.dispatch_with(
                    kernel,
                    grid,
                    &[
                        &sc.tokens_buf,
                        &sc.tokens_buf,
                        ew.w_q.as_ref(),
                        packed_sb.as_ref(),
                        &sc.h_batch_buf,
                    ],
                    bytemuck::bytes_of(&params),
                )
            }
            flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 {
                scales,
                biases,
            } => cmd.dispatch_with(
                ctx.gpu.kernels.embed_gather_4bit.as_ref(),
                grid,
                &[
                    &sc.tokens_buf,
                    &sc.tokens_buf,
                    ew.w_q.as_ref(),
                    scales,
                    biases,
                    &sc.h_batch_buf,
                ],
                bytemuck::bytes_of(&params),
            ),
            flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
                return Err(flm_common::Error::Config(
                    "lockstep GPU embed_gather does not support MXFP4 scale buffers".to_owned(),
                ));
            }
        };
        recorded
            .and_then(|()| cmd.barrier_compute())
            .map_err(|e| map_compute_error(model, &e))
    } else {
        let embed_len = ctx.active_m * hidden;
        let host_embed = sc
            .host_h
            .get_mut(..embed_len)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        host_embed.fill(0.0);
        model
            .word_embeddings
            .embed_gather(&sc.host_tokens, None, host_embed)?;
        sc.h_batch_buf
            .write(host_embed)
            .map_err(|e| map_compute_error(model, &e))
    }
}

fn finalize_lockstep_head_and_slots(
    cmd: &mut CommandStream,
    ctx: &LockstepExecCtx<'_>,
    sc: &mut LockstepGpuScratch,
    slots: &mut [HeterogeneousBranchSlot<'_>],
    prior_submissions: usize,
) -> Result<()> {
    let model = ctx.model;
    let active_m = ctx.active_m;
    let hidden = model.config.hidden_size;
    let vocab = model.config.vocab_size;
    let hidden_bytes = (hidden as u64) * BYTES_PER_F32;
    let vocab_bytes = (vocab as u64) * BYTES_PER_F32;

    model.norm.record_rows(
        cmd,
        ctx.gpu.kernels.rmsnorm.as_ref(),
        &sc.h_batch_buf,
        ctx.gpu.weights.final_norm(),
        &sc.normed_batch_buf,
        active_m,
    )?;
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;
    let lctx = ctx.linear_ctx();
    dispatch_batched_linear_rows(
        cmd,
        &lctx,
        &model.lm_head,
        ctx.gpu.weights.lm_head(),
        &BatchedLinearBuffers {
            in_batch: &sc.normed_batch_buf,
            out_batch: &sc.batch_logits_buf,
            tile_in: &sc.tile_a_buf,
            tile_out: &sc.tile_b_buf,
        },
        active_m,
    )?;

    cmd.barrier(Stage::Compute, Stage::Transfer)
        .map_err(|e| map_compute_error(model, &e))?;
    for (slot_i, slot) in slots.iter().enumerate() {
        if let Some(ref slot_gpu) = slot.state.gpu_state {
            cmd.copy_buffer_offsets(
                &sc.h_batch_buf,
                (slot_i as u64) * hidden_bytes,
                &slot_gpu.h_buf,
                0,
                hidden_bytes,
            )
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.batch_logits_buf,
                    (slot_i as u64) * vocab_bytes,
                    &slot_gpu.out_logits_buf,
                    0,
                    vocab_bytes,
                )
            })
            .map_err(|e| map_compute_error(model, &e))?;
        }
    }
    cmd.barrier(Stage::Transfer, Stage::Compute)
        .and_then(|()| cmd.submit_and_wait())
        .map_err(|e| map_compute_error(model, &e))?;
    record_submissions_for_step(prior_submissions.saturating_add(SINGLE_SUBMISSION_COUNT));

    if model.hidden_clip.is_some() {
        ctx.gpu
            .clip_counter_buf
            .write(&[CLIP_COUNTER_ZERO])
            .map_err(|e| map_compute_error(model, &e))?;
    }

    let logits_len = active_m * vocab;
    let h_len = active_m * hidden;
    let flat_logits = sc
        .host_logits
        .get_mut(..logits_len)
        .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
    sc.batch_logits_buf
        .read_into(flat_logits)
        .map_err(|e| map_compute_error(model, &e))?;
    let flat_h = sc
        .host_h
        .get_mut(..h_len)
        .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
    sc.h_batch_buf
        .read_into(flat_h)
        .map_err(|e| map_compute_error(model, &e))?;
    for (slot_i, slot) in slots.iter_mut().enumerate() {
        let src_logits = flat_logits
            .get(slot_i * vocab..(slot_i + 1) * vocab)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        slot.out_logits.copy_from_slice(src_logits);
        if let Some(src_h) = flat_h.get(slot_i * hidden..(slot_i + 1) * hidden) {
            if slot.state.model_state.last_hidden.len() != hidden {
                slot.state.model_state.last_hidden.resize(hidden, 0.0);
            }
            slot.state.model_state.last_hidden.copy_from_slice(src_h);
        }
        slot.state.step = slot.state.step.saturating_add(DECODE_STEP_TOKENS);
        slot.state.token_history.push(slot.token);
        slot.state.last_sampled_token = None;
        slot.state.mark_device_state_dirty();
        slot.state.stage_prerouter(model);
        crate::sampling::invalidate_fast_gpu_argmax_for_ptr(slot.out_logits.as_ptr() as usize);
    }
    Ok(())
}

/// Execute a true batched GPU multi-session lockstep step across `slots` (`L172.C.2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if GPU allocation, recording, or readback fails.
pub fn decode_step_heterogeneous_lockstep_gpu(
    model: &Model,
    slots: &mut [HeterogeneousBranchSlot<'_>],
    pos_offsets: &[u32],
) -> Result<()> {
    let active_m = slots.len();
    let max_pos = model.config.max_position_embeddings.max(1);
    for slot in slots.iter_mut() {
        slot.state.model_state.decode_input_token = Some(slot.token);
        let req_len = slot.state.step.saturating_add(DECODE_STEP_TOKENS).max(1);
        slot.state.model_state.ensure_device_capacity(
            model.context.as_ref(),
            req_len,
            slot.state.step,
            max_pos,
        )?;
        let gpu_ref = slot.state.ensure_gpu_capacity(model, DECODE_STEP_TOKENS)?;
        tracing::trace!(h_len = gpu_ref.h_buf.len(), "Initialized slot GPU state");
    }

    let gpu_0 = slots
        .first()
        .and_then(|s| s.state.gpu_state.as_ref())
        .map(Arc::clone)
        .ok_or_else(|| flm_common::Error::Compute(ERR_MISSING_GPU_STATE.to_owned()))?;
    let expert_gs = model
        .layers
        .iter()
        .find_map(|l| match &l.mlp {
            MlpModule::Moe(moe) => moe.experts.first().map(|e| e.gate_proj.group_size),
            MlpModule::Dense(_) => None,
        })
        .filter(|&gs| gs > 0);
    let quant_gs_u32 = dim_u32(match expert_gs {
        Some(gs) => gs,
        None => model.lm_head.group_size,
    })?;
    let tile_m_u32 = dim_u32(SMALL_M_MAX_BATCH)?;
    let is_cpu = model.context.as_any().is::<flm_ops::CpuDevice>();
    let gather_qmm_kernel = if is_cpu {
        gpu_0
            .kernels
            .gather_qmm_small_m_variant(tile_m_u32, quant_gs_u32)?
    } else {
        gpu_0
            .kernels
            .gather_qmm_small_m_packed_variant(tile_m_u32, quant_gs_u32)?
    };

    let mut sc = match gpu_0.take_lockstep_scratch() {
        Some(existing)
            if existing.cap_m >= active_m
                && existing.hidden_dim == model.config.hidden_size.max(1)
                && existing.vocab_size == model.config.vocab_size.max(1)
                && existing.num_layers == model.layers.len()
                && existing.max_top_k >= model.config.num_experts_per_tok.max(1) =>
        {
            existing
        }
        _ => LockstepGpuScratch::allocate(model, active_m)?,
    };
    sc.host_tokens.clear();
    sc.host_tokens.extend(slots.iter().map(|s| s.token));
    let kv_words = LockstepGpuKvViewTable::to_words_for_slots(slots, pos_offsets);
    let ctx = LockstepExecCtx {
        model,
        gpu: &gpu_0,
        gather_qmm_kernel: gather_qmm_kernel.as_ref(),
        active_m,
    };

    let mut cmd = sc
        .cmd_stream
        .take()
        .unwrap_or_else(|| CommandStream::new(Arc::clone(&model.context)));
    let step_res = (|| -> Result<()> {
        cmd.reset().map_err(|e| map_compute_error(model, &e))?;
        record_lockstep_embed_gather(&mut cmd, &ctx, &mut sc, &kv_words)?;

        let mut moe_submissions = 0usize;
        for layer_idx in 0..model.layers.len() {
            let Some(layer) = model.layers.get(layer_idx) else {
                continue;
            };
            if !layer.is_active() {
                continue;
            }
            let lw = gpu_0.weights.layer(LayerIdx::new(layer_idx))?;
            layer.input_layernorm.record_rows(
                &mut cmd,
                gpu_0.kernels.rmsnorm.as_ref(),
                &sc.h_batch_buf,
                &lw.input_norm,
                &sc.attn_in_batch_buf,
                active_m,
            )?;
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(model, &e))?;

            match (&layer.attention, &lw.attention) {
                (AttentionModule::Gqa(gqa), AttentionWeights::Gqa(gw)) => {
                    record_lockstep_gqa_attention(
                        &mut cmd,
                        &ctx,
                        &sc,
                        (gqa, gw),
                        slots,
                        (layer_idx, pos_offsets),
                    )?;
                }
                (AttentionModule::Mla(mla), AttentionWeights::Mla(mw)) => {
                    record_lockstep_mla_attention(
                        &mut cmd,
                        &ctx,
                        &mut sc,
                        (mla, mw),
                        slots,
                        (layer_idx, pos_offsets),
                    )?;
                }
                (AttentionModule::Kda(kda), AttentionWeights::Kda(kw)) => {
                    record_lockstep_kda_attention(
                        &mut cmd,
                        &ctx,
                        &sc,
                        (kda, kw),
                        slots,
                        layer_idx,
                    )?;
                }
                _ => {}
            }

            layer
                .post_attention_layernorm
                .record_fused_add_rms_norm_rows(
                    &mut cmd,
                    gpu_0.kernels.fused_add_rms_norm.as_ref(),
                    &FusedAddRmsNormBindings {
                        residual_inout: &sc.h_batch_buf,
                        in_delta: &sc.attn_out_batch_buf,
                        weight: &lw.post_attention_norm,
                        norm_out: &sc.m_in_batch_buf,
                    },
                    active_m,
                )?;
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(model, &e))?;

            match (&layer.mlp, &lw.mlp) {
                (MlpModule::Dense(dense), MlpWeights::Dense(dw)) => {
                    for slot in slots.iter_mut() {
                        if let Some(slot_topk) = slot.state.model_state.prev_topk.get_mut(layer_idx)
                        {
                            *slot_topk = None;
                        }
                    }
                    record_lockstep_dense_mlp(&mut cmd, &ctx, &sc, (dense, dw))?;
                }
                (MlpModule::Moe(moe), MlpWeights::Moe(mw)) => {
                    execute_lockstep_moe_mlp(&mut cmd, &ctx, &mut sc, (moe, mw, layer_idx), slots)?;
                    moe_submissions = moe_submissions.saturating_add(SINGLE_SUBMISSION_COUNT);
                }
                _ => {}
            }
        }

        finalize_lockstep_head_and_slots(&mut cmd, &ctx, &mut sc, slots, moe_submissions)
    })();
    if step_res.is_ok() {
        sc.moe_hazard_capacity_primed = true;
    }
    sc.cmd_stream = Some(cmd);
    gpu_0.restore_lockstep_scratch(sc);
    step_res
}
