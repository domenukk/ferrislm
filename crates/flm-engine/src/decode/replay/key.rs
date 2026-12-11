//! Replay cache graph key derivation, KV capacity tracking, and session eligibility (`L172.A.1`,
//! `L196.A`).

use std::{
    any::Any,
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    sync::{Arc, Weak},
};

use flm_common::{LayerIdx, Result};
use flm_model::{
    model::{AttentionModule, LayerState, MlpModule, Model, graph_weights::MlpWeights},
    modules::{gqa::KvLayout, lora::LoraDelta},
};
use gpu_compute::TypedBuffer;

use super::{
    ModelReplayDigest, SlotLayout, context_supports_decode_replay,
    indirect::{gqa_precision_replay_eligible, hash_sampling_plan, mla_layer_replay_eligible},
    kernels::{FBuf, vk_err},
};
use crate::{
    decode::helpers::decode_uses_gpu_embed_gather,
    gpu_decode_state::GpuDecodeState,
    sampling::InlineSamplingPlan,
    state::SessionState,
    state_machine::{
        DecodeStateMachine, record::is_state_layer_window_bindable, slots::resolve_slot_window,
    },
};

const SPLITK_THRESHOLD: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(super) struct FastDecodeKey {
    pub(super) model_digest: ModelReplayDigest,
    pub(super) slot_layout: SlotLayout,
    pub(super) adapter_digest: [u8; 32],
    pub(super) policy_digest: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(super) struct ReplayKvCaps {
    pub(super) linear_min: usize,
    pub(super) linear_max: usize,
    pub(super) ring_min: usize,
    pub(super) ring_max: usize,
}

impl ReplayKvCaps {
    #[must_use]
    pub(super) fn from_session(state: &SessionState) -> Self {
        let mut caps = Self::default();
        let update = |slot_min: &mut usize, slot_max: &mut usize, val: usize| {
            if val == 0 {
                return;
            }
            if *slot_max == 0 || val < *slot_min {
                *slot_min = val;
            }
            if val > *slot_max {
                *slot_max = val;
            }
        };
        for ls in &state.model_state.layers {
            match ls {
                LayerState::Mla(m) => {
                    update(&mut caps.linear_min, &mut caps.linear_max, m.max_seq_len);
                }
                LayerState::Gqa(g) => {
                    let is_ring = matches!(
                        g.effective_layout(g.max_seq_len),
                        KvLayout::Ring { window, .. } if window > 0
                    );
                    if is_ring {
                        update(&mut caps.ring_min, &mut caps.ring_max, g.max_seq_len);
                    } else {
                        update(&mut caps.linear_min, &mut caps.linear_max, g.max_seq_len);
                    }
                }
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
            }
        }
        caps
    }

    #[must_use]
    pub(super) const fn grew_from(self, prev: Self) -> bool {
        let linear_grew = prev.linear_max > 0
            && (self.linear_max > prev.linear_max || self.linear_min > prev.linear_min);
        let ring_grew =
            prev.ring_max > 0 && (self.ring_max > prev.ring_max || self.ring_min > prev.ring_min);
        linear_grew || ring_grew
    }

    #[must_use]
    pub(super) const fn should_invalidate_min_cap_growth(self, prev: usize, new: usize) -> bool {
        if self.ring_min > 0 && prev == self.ring_min {
            self.linear_max > 0 && new > self.linear_min
        } else {
            true
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct FastReplayGraphKey {
    pub(super) decode_key: FastDecodeKey,
    pub(super) kv_caps: ReplayKvCaps,
    pub(super) splitk_bucket: u32,
    pub(super) state_binding_digest: u64,
}

#[must_use]
pub(super) fn hash_execution_policy(
    policy: Option<&flm_common::policy::ExecutionPolicy>,
) -> Option<u64> {
    let p = policy?;
    let mut h = DefaultHasher::new();
    std::mem::discriminant(&p.residency).hash(&mut h);
    (p.slots, p.kv_pages, p.attention, p.quant).hash(&mut h);
    (p.scheduling, p.floor, p.io_threads).hash(&mut h);
    Some(h.finish())
}

fn hash_lora_delta(h: &mut DefaultHasher, opt: Option<&LoraDelta>) {
    match opt {
        None => 0_u8.hash(h),
        Some(d) => {
            1_u8.hash(h);
            (d.rank, d.in_features, d.out_features, d.scale.to_bits()).hash(h);
            (d.lora_a.as_ptr() as usize, d.lora_b.as_ptr() as usize).hash(h);
        }
    }
}

fn hash_model_loras(h: &mut DefaultHasher, model: &Model) {
    hash_lora_delta(h, model.lm_head_lora.as_ref());
    for layer in &model.layers {
        match &layer.attention {
            AttentionModule::Mla(mla) => {
                for l in [
                    mla.q_b_lora.as_ref(),
                    mla.kv_b_lora.as_ref(),
                    mla.g_lora.as_ref(),
                    mla.dense_lora.as_ref(),
                ] {
                    hash_lora_delta(h, l);
                }
            }
            AttentionModule::Kda(kda) => {
                for l in [
                    kda.q_lora.as_ref(),
                    kda.k_lora.as_ref(),
                    kda.v_lora.as_ref(),
                    kda.f_lora.as_ref(),
                    kda.b_lora.as_ref(),
                    kda.g_lora.as_ref(),
                    kda.o_lora.as_ref(),
                ] {
                    hash_lora_delta(h, l);
                }
            }
            AttentionModule::Gqa(gqa) => {
                for l in [
                    gqa.q_lora.as_ref(),
                    gqa.k_lora.as_ref(),
                    gqa.v_lora.as_ref(),
                    gqa.o_lora.as_ref(),
                ] {
                    hash_lora_delta(h, l);
                }
            }
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
        }
        match &layer.mlp {
            MlpModule::Dense(dense) => {
                for l in [
                    dense.gate_lora.as_ref(),
                    dense.up_lora.as_ref(),
                    dense.down_lora.as_ref(),
                ] {
                    hash_lora_delta(h, l);
                }
            }
            MlpModule::Moe(moe) => {
                for l in [
                    moe.shared_gate_lora.as_ref(),
                    moe.shared_up_lora.as_ref(),
                    moe.shared_down_lora.as_ref(),
                ] {
                    hash_lora_delta(h, l);
                }
                match moe.paged_lora_bank.as_ref() {
                    None => 0_u8.hash(h),
                    Some(bank) => {
                        1_u8.hash(h);
                        hash_lora_delta(h, Some(&bank.router_gate_lora));
                        bank.expert_adapters.len().hash(h);
                        for adapter in &bank.expert_adapters {
                            hash_lora_delta(h, Some(adapter));
                        }
                    }
                }
            }
        }
    }
}

fn hb(h: &mut DefaultHasher, b: &dyn gpu_compute::Binding) {
    (b.buffer().handle().0, b.offset_bytes(), b.size_bytes()).hash(h);
}

fn hb_opt<T: bytemuck::Pod + gpu_compute::layout::ShaderType + Send + Sync + 'static>(
    h: &mut DefaultHasher,
    opt: Option<&Arc<TypedBuffer<T>>>,
) {
    if let Some(b) = opt {
        hb(h, b.as_ref());
    }
}

fn compute_splitk_bucket(model: &Model, state: &SessionState, seq_len: usize) -> u32 {
    if seq_len < SPLITK_THRESHOLD {
        return 0;
    }
    u32::from(
        model
            .layers
            .iter()
            .zip(&state.model_state.layers)
            .any(|(layer, ls)| match (&layer.attention, ls) {
                (AttentionModule::Mla(mla), LayerState::Mla(mc)) => {
                    mla.dsa_indexer.is_none() && mc.precision != flm_common::KvPrecision::WhtKv4
                }
                (AttentionModule::Gqa(_), LayerState::Gqa(gc)) => {
                    let eff = if gc.max_seq_len > 0 {
                        seq_len.min(gc.max_seq_len)
                    } else {
                        seq_len
                    };
                    gc.gqa_precision() != flm_model::modules::gqa::cache::GqaKvPrecision::WhtKv4
                        && eff >= SPLITK_THRESHOLD
                }
                _ => false,
            }),
    )
}

#[must_use]
pub(super) fn kv_decode_position(state: &SessionState) -> usize {
    for ls in &state.model_state.layers {
        match ls {
            LayerState::Mla(m) => return m.len(),
            LayerState::Gqa(g) => return g.len(),
            LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
        }
    }
    state.step
}

pub(super) fn graph_key(
    sm: &DecodeStateMachine<'_>,
    gpu: &Arc<GpuDecodeState>,
    dk: FastDecodeKey,
    kv_caps: ReplayKvCaps,
) -> Result<FastReplayGraphKey> {
    let mut h = DefaultHasher::new();
    sm.model.context.backend_kind().hash(&mut h);
    sm.model.instance_id().hash(&mut h);
    (Arc::as_ptr(&sm.model.context).cast::<()>() as usize).hash(&mut h);
    (sm.model.word_embeddings.w_q.as_slice().as_ptr() as usize).hash(&mut h);
    (Arc::as_ptr(gpu) as usize).hash(&mut h);
    (Arc::as_ptr(&gpu.weights) as usize).hash(&mut h);
    if let Some(sp) = sm.state.slot_pool.as_ref() {
        (Arc::as_ptr(sp).cast::<()>() as usize).hash(&mut h);
        (sp.num_chunks(), sp.slots_per_chunk()).hash(&mut h);
        for chunk_idx in 0..sp.num_chunks() {
            let slice = sp.chunk_slice(chunk_idx).map_err(vk_err)?;
            hb(&mut h, &slice);
        }
        for l_idx in 0..sm.model.layers.len() {
            let win = resolve_slot_window(sm.state, LayerIdx::new(l_idx));
            (win.base.get(), win.count).hash(&mut h);
        }
    }
    let state_binds: [&dyn gpu_compute::Binding; 12] = [
        &gpu.h_buf,
        &gpu.arena,
        &gpu.out_logits_buf,
        &gpu.in_token_id_buf,
        &gpu.out_token_id_buf,
        &gpu.clip_counter_buf,
        &gpu.moe_topk_idx,
        &gpu.prev_token_topk_idx,
        &gpu.expert_to_slot_buf,
        &gpu.router_slots_buf,
        &gpu.router_masks_buf,
        &gpu.device_token_state_buf,
    ];
    for b in state_binds {
        hb(&mut h, b);
    }
    if let (Some(ext), Some(gw)) = (&sm.model.gemma4_ext, gpu.weights.gemma4())
        && ext.per_layer_embed.is_some()
        && let Some(ref ple_w) = gw.ple
    {
        let ple_scratch = ple_w.decode_scratch_for_arena(
            &sm.model.context,
            gpu.arena.device_buffer(),
            sm.model.config.hidden_size,
        )?;
        hb(&mut h, &ple_scratch.ple_tok_buf);
        hb(&mut h, &ple_scratch.ple_proj_buf);
        hb(&mut h, &ple_scratch.ple_gate_buf);
    }
    decode_uses_gpu_embed_gather(sm.model, gpu).hash(&mut h);
    hash_sampling_plan(&mut h, gpu)?;
    if sm.model.lora_adapter_digest != [0_u8; 32] || sm.model.lm_head_lora.is_some() {
        hash_model_loras(&mut h, sm.model);
    }
    let dev = sm.model.context.as_ref();
    for (ld, ls) in sm.model.layers.iter().zip(&sm.state.model_state.layers) {
        match ls {
            LayerState::Mla(m) => {
                std::mem::discriminant(&m.precision).hash(&mut h);
                if let Some(b) = m.device_buffer() {
                    hb(&mut h, b);
                }
                if let AttentionModule::Mla(mla) = &ld.attention
                    && let Some(ref idx) = mla.dsa_indexer
                {
                    (
                        idx.spec.index_n_heads,
                        idx.spec.index_head_dim,
                        idx.spec.index_topk,
                    )
                        .hash(&mut h);
                    let k_buf = m.ensure_device_indexer_k_buffer(dev, idx.spec.key_dim())?;
                    hb(&mut h, k_buf.as_ref());
                }
            }
            LayerState::Gqa(g) => {
                (std::mem::discriminant(&g.gqa_precision()), g.max_seq_len).hash(&mut h);
                if let Some(b) = g.device_buffer() {
                    hb(&mut h, b);
                }
            }
            LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                hb_opt(&mut h, conv_q.device_buffer.as_ref());
                hb_opt(&mut h, conv_k.device_buffer.as_ref());
                hb_opt(&mut h, conv_v.device_buffer.as_ref());
                hb_opt(&mut h, ssm.device_state.as_ref());
            }
            LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
        }
    }
    let seq_len = kv_decode_position(sm.state).saturating_add(1);
    let bucket = compute_splitk_bucket(sm.model, sm.state, seq_len);
    Ok(FastReplayGraphKey {
        decode_key: dk,
        kv_caps,
        splitk_bucket: bucket,
        state_binding_digest: h.finish(),
    })
}

fn push_keepalive(keep: &mut Vec<Weak<dyn Any + Send + Sync>>, opt: Option<&Arc<FBuf>>) {
    if let Some(buf) = opt {
        let any_arc: Arc<dyn Any + Send + Sync> = Arc::<FBuf>::clone(buf);
        keep.push(Arc::downgrade(&any_arc));
    }
}

pub(super) fn collect_layer_keepalive(st: &SessionState) -> Vec<Weak<dyn Any + Send + Sync>> {
    let mut keep: Vec<Weak<dyn Any + Send + Sync>> = Vec::new();
    for ls in &st.model_state.layers {
        match ls {
            LayerState::Mla(m) => push_keepalive(&mut keep, m.device_buffer.as_ref()),
            LayerState::Gqa(g) => push_keepalive(&mut keep, g.device_buffer.as_ref()),
            LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                push_keepalive(&mut keep, conv_q.device_buffer.as_ref());
                push_keepalive(&mut keep, conv_k.device_buffer.as_ref());
                push_keepalive(&mut keep, conv_v.device_buffer.as_ref());
                push_keepalive(&mut keep, ssm.device_state.as_ref());
            }
            LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
        }
    }
    keep
}

pub(super) fn eligible(m: &Model, st: &SessionState, gpu: &GpuDecodeState) -> Result<bool> {
    if st.profile_timestamps
        || flm_model::model::graph_weights::affine_bits::model_has_affine_bits_weights(m)
        || !context_supports_decode_replay(m.context.as_ref())
        || crate::state::resolve_discrete_gtt_max_layers_per_submit(
            m,
            &gpu.weights,
            st.slot_pool(),
            1,
        )
        .is_some()
    {
        return Ok(false);
    }
    if let Some(ref ext) = m.gemma4_ext {
        let Some(gw) = gpu.weights.gemma4() else {
            return Ok(false);
        };
        if ext.per_layer_embed.is_some()
            && gw
                .ple
                .as_ref()
                .is_none_or(|ple_w| ple_w.embed_tokens_per_layer.is_none())
        {
            return Ok(false);
        }
    }
    if st.is_streaming_active() {
        let resident_bindable = st
            .slot_pool()
            .is_some_and(|p| p.num_chunks() >= 1 && p.chunk_slice(0).is_ok())
            && (0..m.layers.len()).all(|i| {
                let idx = LayerIdx::new(i);
                st.is_layer_hit_guaranteed(m, idx) && is_state_layer_window_bindable(st, idx)
            });
        if !resident_bindable {
            return Ok(false);
        }
    } else {
        for (i, layer) in m.layers.iter().enumerate() {
            if let MlpModule::Moe(ref moe) = layer.mlp {
                let lw = gpu.weights.layer(LayerIdx::new(i))?;
                let MlpWeights::Moe(ref mw) = lw.mlp else {
                    return Ok(false);
                };
                if mw.is_streaming || moe.experts.is_empty() || mw.experts_gate.w_q.len() <= 1 {
                    return Ok(false);
                }
            }
        }
    }
    let plan = InlineSamplingPlan::for_gpu(gpu)?;
    if plan.repetition_penalty.is_some() {
        return Ok(false);
    }
    Ok(m.layers
        .iter()
        .zip(&st.model_state.layers)
        .enumerate()
        .all(|(idx, (ld, ls))| match (&ld.attention, ls) {
            (AttentionModule::Mla(mla), LayerState::Mla(x)) => mla_layer_replay_eligible(mla, x),
            (_, LayerState::Gqa(x)) => {
                if x.kv_heads == 0
                    && let Some(donor_idx) = m
                        .gemma4_ext
                        .as_deref()
                        .and_then(|ext| ext.layers.get(idx))
                        .and_then(|le| le.kv_shared_from)
                {
                    matches!(
                        st.model_state.layers.get(donor_idx),
                        Some(LayerState::Gqa(donor)) if gqa_precision_replay_eligible(donor)
                    )
                } else {
                    gqa_precision_replay_eligible(x)
                }
            }
            (_, LayerState::Kda { .. }) => true,
            _ => false,
        }))
}
