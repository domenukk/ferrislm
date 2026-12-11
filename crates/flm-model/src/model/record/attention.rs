//! Attention recording: dispatches each layer's attention module to its recorder.

use std::sync::atomic::{AtomicUsize, Ordering};

use gpu_compute::TypedBuffer;

use super::{
    params::BlockIo,
    recorder::GraphRecorder,
    types::{
        GQA_KV_CACHE_STATE, KDA_CONV_K_STATE, KDA_CONV_Q_STATE, KDA_CONV_V_STATE,
        KDA_RECURRENT_STATE, KdaConvBindings, MLA_KV_CACHE_STATE, ScratchRegion,
        state_not_resident,
    },
};
use crate::model::{
    AttentionModule, DecoderLayer, LayerState, Model, graph_weights::AttentionWeights,
};

const DEFAULT_ATTENTION_BATCH_M: usize = 1;

static ACTIVE_ATTENTION_BATCH_M: AtomicUsize = AtomicUsize::new(DEFAULT_ATTENTION_BATCH_M);

const fn layer_attention_group_size(layer: &DecoderLayer) -> usize {
    match &layer.attention {
        AttentionModule::Mla(mla) => mla.q_b_proj.group_size,
        AttentionModule::Kda(kda) => kda.q_proj.group_size,
        AttentionModule::Gqa(gqa) => gqa.q_proj.group_size,
        AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {
            crate::constants::QUANT_GROUP_SIZE
        }
    }
}

impl Model {
    /// Execute `f` with an active attention chunk batch size `m_tokens` for `MatmulPlan` resolution (`L153.C.1`).
    pub fn with_attention_batch_m<R>(m_tokens: usize, f: impl FnOnce() -> R) -> R {
        struct AttentionBatchGuard(usize);
        impl Drop for AttentionBatchGuard {
            fn drop(&mut self) {
                ACTIVE_ATTENTION_BATCH_M.store(self.0, Ordering::Relaxed);
            }
        }
        let prev = ACTIVE_ATTENTION_BATCH_M
            .swap(m_tokens.max(DEFAULT_ATTENTION_BATCH_M), Ordering::Relaxed);
        let _guard = AttentionBatchGuard(prev);
        f()
    }

    /// Resolve the attention [`flm_ops::registry::MatmulPlan`] for `idx` at chunk length `m_tokens` (`L153.C.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `idx` is out of bounds.
    pub fn resolve_layer_attention_plan(
        &self,
        kernels: &flm_ops::KernelRegistry,
        idx: flm_common::LayerIdx,
        m_tokens: usize,
    ) -> flm_common::Result<flm_ops::registry::MatmulPlan> {
        let layer_idx = idx.get();
        let layer = self
            .layers
            .get(layer_idx)
            .ok_or_else(|| flm_common::Error::Config(format!("layer {layer_idx} out of bounds")))?;
        let group_size = layer_attention_group_size(layer);
        Ok(kernels.cached_or_resolve_plan(
            Some(layer_idx),
            flm_ops::registry::MatmulProjectionKind::Attention,
            m_tokens.max(DEFAULT_ATTENTION_BATCH_M),
            flm_common::WeightScheme::Affine4 { group: group_size },
        ))
    }
}

impl GraphRecorder<'_, '_> {
    pub(super) fn record_attention_with_norm(
        &mut self,
        layer: &DecoderLayer,
        weights: &AttentionWeights,
        state: &LayerState,
        io: &BlockIo<'_>,
        norm_prologue: Option<(&dyn gpu_compute::Binding, f32)>,
        accumulate_out: bool,
    ) -> flm_common::Result<()> {
        let group_size = layer_attention_group_size(layer);
        let batch_m = ACTIVE_ATTENTION_BATCH_M
            .load(Ordering::Relaxed)
            .max(DEFAULT_ATTENTION_BATCH_M);
        let resolved_plan = self.params.kernels.cached_or_resolve_plan(
            Some(layer.layer_idx.get()),
            flm_ops::registry::MatmulProjectionKind::Attention,
            batch_m,
            flm_common::WeightScheme::Affine4 { group: group_size },
        );
        if batch_m > DEFAULT_ATTENTION_BATCH_M && !crate::modules::is_bypass_record_qmv_plan() {
            flm_ops::registry::record_gpu_matmul_plan_selected(
                flm_ops::registry::MatmulProjectionKind::Attention,
                batch_m,
                resolved_plan,
            );
        }
        let scope_plan = resolved_plan;
        flm_ops::registry::with_matmul_projection_scope(
            flm_ops::registry::MatmulProjectionKind::Attention,
            scope_plan,
            || match (&layer.attention, weights, state) {
                (AttentionModule::Mla(mla), AttentionWeights::Mla(w), LayerState::Mla(cache)) => {
                    let kv_cache = cache
                        .device_buffer()
                        .ok_or_else(|| state_not_resident(layer.layer_idx, MLA_KV_CACHE_STATE))?;
                    self.record_mla_with_norm(
                        mla,
                        w,
                        kv_cache,
                        cache.len(),
                        io,
                        super::mla::MlaBlockFusion {
                            norm_prologue,
                            accumulate_out,
                        },
                    )
                }
                (
                    AttentionModule::Kda(kda),
                    AttentionWeights::Kda(w),
                    LayerState::Kda {
                        conv_q,
                        conv_k,
                        conv_v,
                        ssm,
                    },
                ) => {
                    let conv = KdaConvBindings {
                        q: conv_q
                            .as_binding()
                            .ok_or_else(|| state_not_resident(layer.layer_idx, KDA_CONV_Q_STATE))?,
                        k: conv_k
                            .as_binding()
                            .ok_or_else(|| state_not_resident(layer.layer_idx, KDA_CONV_K_STATE))?,
                        v: conv_v
                            .as_binding()
                            .ok_or_else(|| state_not_resident(layer.layer_idx, KDA_CONV_V_STATE))?,
                        ssm: ssm.as_binding().ok_or_else(|| {
                            state_not_resident(layer.layer_idx, KDA_RECURRENT_STATE)
                        })?,
                    };
                    self.record_kda_with_norm(kda, w, &conv, io, norm_prologue, accumulate_out)
                }
                (AttentionModule::Gqa(gqa), AttentionWeights::Gqa(w), LayerState::Gqa(cache)) => {
                    let kv_cache = cache
                        .device_buffer()
                        .ok_or_else(|| state_not_resident(layer.layer_idx, GQA_KV_CACHE_STATE))?;
                    self.record_gqa_with_norm(
                        gqa,
                        w,
                        kv_cache,
                        cache,
                        io,
                        crate::modules::gqa::record::GqaLayerFusion {
                            norm_prologue,
                            accumulate_out,
                            attn_sinks: None,
                            o_bias: None,
                        },
                    )
                }
                _ => Err(flm_common::Error::Config(format!(
                    "layer {}: attention module, device weights and execution state disagree: mod={}, weights={}, state={}",
                    layer.layer_idx.get(),
                    match &layer.attention {
                        AttentionModule::Mla(_) => "Mla",
                        AttentionModule::Kda(_) => "Kda",
                        AttentionModule::Gqa(_) => "Gqa",
                        AttentionModule::Mamba2(_) => "Mamba2 (requires step_token_gpu)",
                        AttentionModule::Rwkv7(_) => "Rwkv7 (requires step_token_gpu)",
                    },
                    match weights {
                        AttentionWeights::Mla(_) => "Mla",
                        AttentionWeights::Kda(_) => "Kda",
                        AttentionWeights::Gqa(_) => "Gqa",
                    },
                    match state {
                        LayerState::Mla(_) => "Mla",
                        LayerState::Kda { .. } => "Kda",
                        LayerState::Gqa(_) => "Gqa",
                        LayerState::Mamba2(_) => "Mamba2",
                        LayerState::Rwkv7(_) => "Rwkv7",
                    },
                ))),
            },
        )
    }

    /// Rank-sized scratch for `LoRA` deltas supporting up to `MAX_STACKED_LORA_PROJS` parallel projections.
    pub(super) fn alloc_lora_scratch_with_rank(
        &mut self,
        active: bool,
        rank: usize,
    ) -> flm_common::Result<Option<TypedBuffer<u32>>> {
        let slots = flm_ops::kernels::gemv_lora::MAX_STACKED_LORA_PROJS as usize;
        let words = rank
            .max(crate::constants::LORA_RANK)
            .saturating_mul(slots.max(1));
        active
            .then(|| self.scratch.alloc(ScratchRegion::LoraIntermediate, words))
            .transpose()
    }
}
