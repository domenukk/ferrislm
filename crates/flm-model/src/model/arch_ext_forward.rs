//! CPU forward execution for late-2026 architecture extensions (`Track L207.B`):
//! - Multi-stream Sinkhorn `mHC` (`GLM-5.3-Flash`) & low-rank 4-stream `HC` (`Qwen4`)
//! - `Amazon-FMR/Ergo` learnable post-residual scales & `moe_expert_output_rms_norm`
//! - `LiquidAI/LFM3` causal short-conv (`conv_L_cache = 7`) & scaled zero-tail partial `RoPE`
//! - `DeepSeek-V4` grouped low-rank output projection (`o_lora_rank`) & `MQA-512` `wkv`

use std::sync::Arc;

use flm_common::{Error, Result, RopeStyle, sampling::f64_to_f32_lossy};
use flm_ops::kernels::{
    attention_gqa::GqaParams,
    attention_gqa_decode::{KvRows, gqa_decode_rows_cpu_with_sinks},
    rope::{RopeTable, rope_cpu_table},
};

use super::{
    AttentionModule, DecoderLayer, LayerState, MlpModule, Model, ModelState, SCRATCH_H,
    SCRATCH_H_ATTN, SCRATCH_H_MLP, SCRATCH_H_NORM, SCRATCH_LAST_HIDDEN, SCRATCH_M_IN,
    arch_ext::{
        ArchRuntimeExt, CustomLayerRope, DeepSeekV4AttnLayer, DeepSeekV4MqaWkvWeights,
        DeepSeekV4OutputProj, MhcModelExt, MoeExpertOutputNorms,
    },
    forward::SCRATCH_FINAL_NORMED,
    qwen4_ext::{Qwen4IndexerLayer, Qwen4PleLayer},
    record_cpu_layer_moe_routing, scratch_slice,
};
use crate::modules::{
    gqa::{GqaAttention, GqaKvCache},
    mhc::{MhcCollapseMode, MhcStreamState},
    mla::{MlaAttention, MlaKvCache, MlaTokenDims},
    moe::{MoeBlock, RouterParams, RouterScratch},
    recurrent::RecurrentLayerState,
};

const ZERO_F32: f32 = 0.0;
const ONE_F32: f32 = 1.0;
const SOFTMAX_EPS: f32 = 1e-9;
const DEFAULT_FLUNG_FLOW_STEP_T: f32 = 0.5;

fn apply_rope_slice(
    style: RopeStyle,
    vec: &mut [f32],
    inv_freqs: &[f32],
    pos: usize,
) -> Result<()> {
    let pos_u32 = u32::try_from(pos)
        .map_err(|err| Error::InvalidArgument(format!("RoPE pos {pos} overflow: {err}")))?;
    let position_scalar = f64::from(pos_u32);
    match style {
        RopeStyle::Interleaved => {
            for ([v_even, v_odd], &freq) in vec.as_chunks_mut::<2>().0.iter_mut().zip(inv_freqs) {
                let (sin_v, cos_v) = (position_scalar * f64::from(freq)).sin_cos();
                let cos = f64_to_f32_lossy(cos_v, ONE_F32);
                let sin = f64_to_f32_lossy(sin_v, ZERO_F32);
                let old_e = *v_even;
                let old_o = *v_odd;
                *v_even = old_e * cos - old_o * sin;
                *v_odd = old_e * sin + old_o * cos;
            }
        }
        RopeStyle::Neox => {
            let half = inv_freqs.len();
            let vec_len = vec.len();
            let (first, second) = vec.split_at_mut_checked(half).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "NeoX RoPE vector len {vec_len} < 2 * half ({})",
                    half.saturating_mul(2)
                ))
            })?;
            for ((a, b), &freq) in first.iter_mut().zip(second.iter_mut()).zip(inv_freqs) {
                let (sin_v, cos_v) = (position_scalar * f64::from(freq)).sin_cos();
                let cos = f64_to_f32_lossy(cos_v, ONE_F32);
                let sin = f64_to_f32_lossy(sin_v, ZERO_F32);
                let old_a = *a;
                let old_b = *b;
                *a = old_a * cos - old_b * sin;
                *b = old_a * sin + old_b * cos;
            }
        }
    }
    Ok(())
}

fn forward_mla_with_lowrank_out(
    mla: &MlaAttention,
    o_proj: &DeepSeekV4OutputProj,
    x: &[f32],
    pos: usize,
    cache: &mut MlaKvCache,
    out: &mut [f32],
) -> Result<()> {
    let q_rank = mla.q_a_layernorm.dim;
    let kv_rank = mla.kv_a_layernorm.dim;
    let q_out_dim = mla.num_heads.saturating_mul(mla.qk_head_dim);
    let total_v_dim = mla.num_heads.saturating_mul(mla.v_head_dim);

    let mut q_latent = vec![ZERO_F32; q_rank];
    mla.q_a_proj.forward(x, &mut q_latent);
    mla.q_a_layernorm.forward_inplace(&mut q_latent);
    let mut q = vec![ZERO_F32; q_out_dim];
    mla.q_b_proj.forward(&q_latent, &mut q);
    for head_q in q.chunks_exact_mut(mla.qk_head_dim) {
        if let Some(q_rope) = head_q.get_mut(mla.qk_nope_head_dim..mla.qk_head_dim) {
            apply_rope_slice(mla.rope_style(), q_rope, mla.rope_inv_freqs(), pos)?;
        }
    }

    let mut comp = vec![ZERO_F32; kv_rank.saturating_add(mla.qk_rope_head_dim)];
    mla.kv_a_proj_with_mqa.forward(x, &mut comp);
    let (kv_lat, k_pe) = comp.split_at_mut(kv_rank);
    mla.kv_a_layernorm.forward_inplace(kv_lat);
    apply_rope_slice(mla.rope_style(), k_pe, mla.rope_inv_freqs(), pos)?;
    cache.push(kv_lat, k_pe);

    let mut unpacked = Vec::new();
    let views = cache.token_views(mla.token_dims(), &mut unpacked)?;
    let seq_len = views.len();
    let head_kv_stride = mla.qk_nope_head_dim.saturating_add(mla.v_head_dim);
    let kv_b_dim = mla.num_heads.saturating_mul(head_kv_stride);
    let mut expanded_kvs = vec![ZERO_F32; seq_len.saturating_mul(kv_b_dim)];
    for (entry, chunk) in views.iter().zip(expanded_kvs.chunks_exact_mut(kv_b_dim)) {
        mla.kv_b_proj.forward(entry.latent, chunk);
    }

    let mut attn_out = vec![ZERO_F32; total_v_dim];
    let mut scores = vec![ZERO_F32; seq_len];
    for (h, (q_head, out_slice)) in q
        .chunks_exact(mla.qk_head_dim)
        .zip(attn_out.chunks_exact_mut(mla.v_head_dim))
        .enumerate()
    {
        let (q_content, q_rotary) = q_head.split_at(mla.qk_nope_head_dim);
        let head_off = h.saturating_mul(head_kv_stride);
        for (t, (entry, score_slot)) in views.iter().zip(scores.iter_mut()).enumerate() {
            let start = t.saturating_mul(kv_b_dim).saturating_add(head_off);
            let head_kv = expanded_kvs
                .get(start..start + head_kv_stride)
                .ok_or_else(|| Error::InvalidShape("MLA expanded_kvs OOB".to_owned()))?;
            let (k_nope, _v) = head_kv.split_at(mla.qk_nope_head_dim);
            let dot_n: f32 = q_content.iter().zip(k_nope).map(|(&a, &b)| a * b).sum();
            let dot_r: f32 = q_rotary.iter().zip(entry.k_pe).map(|(&a, &b)| a * b).sum();
            *score_slot = (dot_n + dot_r) * mla.scale;
        }
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = ZERO_F32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let inv_sum = ONE_F32 / (sum_e + SOFTMAX_EPS);
        for s in &mut scores {
            *s *= inv_sum;
        }
        out_slice.fill(ZERO_F32);
        for (t, &w) in scores.iter().enumerate() {
            let start = t.saturating_mul(kv_b_dim).saturating_add(head_off);
            let head_kv = expanded_kvs
                .get(start..start + head_kv_stride)
                .ok_or_else(|| Error::InvalidShape("MLA expanded_kvs value OOB".to_owned()))?;
            let (_k_nope, v) = head_kv.split_at(mla.qk_nope_head_dim);
            for (dst, &vv) in out_slice.iter_mut().zip(v) {
                *dst = w.mul_add(vv, *dst);
            }
        }
    }

    o_proj.forward(&attn_out, out)
}

fn forward_dsv4_mqa_wkv(
    attn: &DeepSeekV4MqaWkvWeights,
    x: &[f32],
    pos: usize,
    cache: &mut MlaKvCache,
    out: &mut [f32],
) -> Result<()> {
    let DeepSeekV4MqaWkvWeights {
        q_a_proj,
        q_a_layernorm,
        q_b_proj,
        wkv,
        kv_norm,
        num_heads,
        head_dim,
        qk_rope_head_dim,
        scale,
        rope_inv_freqs,
        rope_style,
        o_proj,
    } = attn;

    let qk_dim = head_dim.saturating_add(*qk_rope_head_dim);
    let mut q_latent = vec![ZERO_F32; q_a_layernorm.dim];
    q_a_proj.forward(x, &mut q_latent);
    q_a_layernorm.forward_inplace(&mut q_latent);
    let mut q = vec![ZERO_F32; num_heads.saturating_mul(qk_dim)];
    q_b_proj.forward(&q_latent, &mut q);
    for head_q in q.chunks_exact_mut(qk_dim) {
        if let Some(q_rope) = head_q.get_mut(*head_dim..qk_dim) {
            apply_rope_slice(*rope_style, q_rope, rope_inv_freqs, pos)?;
        }
    }

    let mut kv_comp = vec![ZERO_F32; qk_dim];
    wkv.forward(x, &mut kv_comp);
    let (kv_vec, k_pe) = kv_comp.split_at_mut(*head_dim);
    if let Some(norm) = kv_norm {
        norm.forward_inplace(kv_vec);
    }
    apply_rope_slice(*rope_style, k_pe, rope_inv_freqs, pos)?;
    cache.push(kv_vec, k_pe);

    let dims = MlaTokenDims {
        latent: *head_dim,
        rope: *qk_rope_head_dim,
    };
    let mut unpacked = Vec::new();
    let views = cache.token_views(dims, &mut unpacked)?;
    let seq_len = views.len();
    let mut scores = vec![ZERO_F32; seq_len];
    let mut attn_out = vec![ZERO_F32; num_heads.saturating_mul(*head_dim)];

    for (q_head, out_slice) in q
        .chunks_exact(qk_dim)
        .zip(attn_out.chunks_exact_mut(*head_dim))
    {
        let (q_content, q_rotary) = q_head.split_at(*head_dim);
        for (entry, score_slot) in views.iter().zip(scores.iter_mut()) {
            let dot_n: f32 = q_content
                .iter()
                .zip(entry.latent)
                .map(|(&a, &b)| a * b)
                .sum();
            let dot_r: f32 = q_rotary.iter().zip(entry.k_pe).map(|(&a, &b)| a * b).sum();
            *score_slot = (dot_n + dot_r) * *scale;
        }
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = ZERO_F32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let inv_sum = ONE_F32 / (sum_e + SOFTMAX_EPS);
        for s in &mut scores {
            *s *= inv_sum;
        }
        out_slice.fill(ZERO_F32);
        for (entry, &w) in views.iter().zip(scores.iter()) {
            for (dst, &vv) in out_slice.iter_mut().zip(entry.latent) {
                *dst = w.mul_add(vv, *dst);
            }
        }
    }

    o_proj.forward(&attn_out, out)
}

fn add_checked_bias(target: &mut [f32], bias: Option<&[f32]>, label: &str) -> Result<()> {
    if let Some(b) = bias {
        if b.len() != target.len() {
            return Err(Error::InvalidShape(format!(
                "GQA {label} bias len {} != projection output len {}",
                b.len(),
                target.len()
            )));
        }
        for (val, &bv) in target.iter_mut().zip(b) {
            *val += bv;
        }
    }
    Ok(())
}

fn gather_sparse_kv_rows(
    k_all: &[f32],
    v_all: &[f32],
    kv_dim: usize,
    selected: &[usize],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut k_sel = Vec::with_capacity(selected.len().saturating_mul(kv_dim));
    let mut v_sel = Vec::with_capacity(selected.len().saturating_mul(kv_dim));
    for &pos in selected {
        let start = pos.saturating_mul(kv_dim);
        let end = start.saturating_add(kv_dim);
        let k_row = k_all
            .get(start..end)
            .ok_or_else(|| Error::InvalidShape(format!("Sparse KV k_all OOB at pos {pos}")))?;
        let v_row = v_all
            .get(start..end)
            .ok_or_else(|| Error::InvalidShape(format!("Sparse KV v_all OOB at pos {pos}")))?;
        k_sel.extend_from_slice(k_row);
        v_sel.extend_from_slice(v_row);
    }
    Ok((k_sel, v_sel))
}

fn forward_gqa_with_ext(
    gqa: &GqaAttention,
    custom_rope: Option<&CustomLayerRope>,
    indexer: Option<&Qwen4IndexerLayer>,
    indexer_key_store: &mut Vec<f32>,
    x: &[f32],
    cache: &mut GqaKvCache,
    out: &mut [f32],
) -> Result<()> {
    cache.ensure_geometry(gqa.num_kv_heads, gqa.head_dim);
    let q_dim = gqa.num_heads.saturating_mul(gqa.head_dim);
    let kv_dim = gqa.num_kv_heads.saturating_mul(gqa.head_dim);
    let q_proj_dim = if gqa.attn_output_gate {
        q_dim.saturating_mul(2)
    } else {
        q_dim
    };
    let pos = cache.len();
    let mut q_raw = vec![ZERO_F32; q_proj_dim];
    let mut k = vec![ZERO_F32; kv_dim];
    let mut v = vec![ZERO_F32; kv_dim];
    gqa.q_proj.forward(x, &mut q_raw);
    gqa.k_proj.forward(x, &mut k);
    gqa.v_proj.forward(x, &mut v);
    add_checked_bias(&mut q_raw, gqa.q_bias.as_deref(), "q_proj")?;
    add_checked_bias(&mut k, gqa.k_bias.as_deref(), "k_proj")?;
    add_checked_bias(&mut v, gqa.v_bias.as_deref(), "v_proj")?;
    let (q, gate) = q_raw.split_at_mut(q_dim);
    if let Some(ref qn) = gqa.q_norm {
        for head in q.chunks_exact_mut(gqa.head_dim) {
            qn.forward_inplace(head);
        }
    }
    if let Some(ref kn) = gqa.k_norm {
        for head in k.chunks_exact_mut(gqa.head_dim) {
            kn.forward_inplace(head);
        }
    }
    let (inv_freqs, attn_scaling) = match custom_rope {
        Some(cr) => (cr.inv_freqs.as_slice(), cr.attention_scaling),
        None => (gqa.inv_freqs(), gqa.rope_attention_scaling()),
    };
    if gqa.rope_mode == flm_common::GqaRopeMode::Rotary && !inv_freqs.is_empty() {
        let table = RopeTable {
            inv_freq: inv_freqs,
            attention_scaling: attn_scaling,
        };
        rope_cpu_table(
            q,
            (1, gqa.num_heads, gqa.head_dim),
            pos,
            gqa.rope_layout(),
            table,
        );
        rope_cpu_table(
            &mut k,
            (1, gqa.num_kv_heads, gqa.head_dim),
            pos,
            gqa.rope_layout(),
            table,
        );
    }
    cache.push(&k, &v);
    let (k_all, v_all) = (cache.unpack_k_f32(), cache.unpack_v_f32());
    let stored_seq = cache.stored_tokens();
    let selected_sparse = match indexer {
        Some(idx) => idx.record_and_select_positions(x, stored_seq, indexer_key_store)?,
        None => None,
    };
    let (k_sparse, v_sparse, effective_seq, effective_sw) = match selected_sparse {
        Some(ref positions) => {
            let (ks, vs) = gather_sparse_kv_rows(&k_all, &v_all, kv_dim, positions)?;
            (Some(ks), Some(vs), positions.len(), 0usize)
        }
        None => (None, None, stored_seq, gqa.sliding_window),
    };
    let seq_u32 = u32::try_from(effective_seq)
        .map_err(|err| Error::InvalidShape(format!("GQA seq_len overflow: {err}")))?;
    let nh_u32 = u32::try_from(gqa.num_heads)
        .map_err(|err| Error::InvalidShape(format!("GQA num_heads overflow: {err}")))?;
    let nkv_u32 = u32::try_from(gqa.num_kv_heads)
        .map_err(|err| Error::InvalidShape(format!("GQA num_kv_heads overflow: {err}")))?;
    let hd_u32 = u32::try_from(gqa.head_dim)
        .map_err(|err| Error::InvalidShape(format!("GQA head_dim overflow: {err}")))?;
    let sw_u32 = u32::try_from(effective_sw)
        .map_err(|err| Error::InvalidShape(format!("GQA sliding_window overflow: {err}")))?;
    let params = GqaParams {
        seq_len: seq_u32,
        num_heads: nh_u32,
        num_kv_heads: nkv_u32,
        head_dim: hd_u32,
        scale: gqa.scale,
        softcap: gqa.softcap,
        sliding_window: sw_u32,
    };
    let k_slice = k_sparse.as_deref().unwrap_or(&k_all);
    let v_slice = v_sparse.as_deref().unwrap_or(&v_all);
    let mut attn_out = vec![ZERO_F32; q_dim];
    gqa_decode_rows_cpu_with_sinks(
        q,
        KvRows::F32(k_slice),
        KvRows::F32(v_slice),
        &params,
        gqa.attn_sinks.as_deref(),
        &mut attn_out,
    )?;
    if gqa.attn_output_gate {
        for (ov, &gv) in attn_out.iter_mut().zip(gate.iter()) {
            *ov *= ONE_F32 / (ONE_F32 + (-gv).exp());
        }
    }
    crate::modules::gqa::head_gate::apply_head_attn_gate_single(
        gqa.head_attn_gate_proj.as_ref(),
        x,
        gqa.num_heads,
        gqa.head_dim,
        &mut attn_out,
    )?;
    gqa.o_proj.forward(&attn_out, out);
    add_checked_bias(out, gqa.o_bias.as_deref(), "o_proj")?;
    Ok(())
}

fn forward_moe_with_output_norms(
    moe: &MoeBlock,
    norms: &MoeExpertOutputNorms,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let mut logits = vec![ZERO_F32; moe.num_experts];
    moe.compute_router_logits(x, &mut logits);
    let top_k = moe.top_k.min(moe.num_experts);
    let mut indices = vec![0usize; top_k];
    let mut weights = vec![ZERO_F32; top_k];
    let mut router_scratch = RouterScratch::for_dims(moe.num_experts, moe.n_group.max(1), top_k);
    if moe.is_softmax_routing {
        MoeBlock::select_experts_softmax_with_norm_topk_scratch(
            &logits,
            top_k,
            moe.norm_topk,
            moe.routed_scaling,
            &mut indices,
            &mut weights,
            &mut router_scratch,
        );
    } else {
        let params = RouterParams {
            top_k,
            n_group: moe.n_group.max(1),
            topk_group: moe.topk_group.max(1),
            routed_scaling: moe.routed_scaling,
        };
        let bias = (!moe.expert_bias.is_empty()).then_some(moe.expert_bias.as_slice());
        MoeBlock::select_experts_with_norm_topk_scratch(
            &logits,
            bias,
            params,
            moe.norm_topk,
            &mut indices,
            &mut weights,
            &mut router_scratch,
        );
    }

    let max_inter = moe
        .moe_intermediate_size
        .max(moe.shared_gate_proj.out_features);
    let mut gate_buf = vec![ZERO_F32; max_inter];
    let mut up_buf = vec![ZERO_F32; max_inter];
    let mut inter_buf = vec![ZERO_F32; max_inter];
    let mut exp_out = vec![ZERO_F32; moe.hidden_size];

    out.fill(ZERO_F32);
    for (&idx, &w) in indices.iter().zip(weights.iter()) {
        let expert = moe.experts.get(idx).ok_or_else(|| {
            Error::InvalidShape(format!(
                "MoE routed expert index {idx} out of range for num_experts={}",
                moe.experts.len()
            ))
        })?;
        expert.forward_with_scratch_variant(
            x,
            moe.effective_swiglu_variant(),
            &mut gate_buf,
            &mut up_buf,
            &mut inter_buf,
            &mut exp_out,
        );
        for (dst, &ev) in out.iter_mut().zip(exp_out.iter()) {
            *dst = w.mul_add(ev, *dst);
        }
    }

    if let Some(ref exp_norm) = norms.expert_output_norm {
        exp_norm.forward_inplace(out);
    }

    if moe.shared_gate_proj.out_features > 0 {
        exp_out.fill(ZERO_F32);
        moe.forward_shared_with_scratch(
            x,
            &mut gate_buf,
            &mut up_buf,
            &mut inter_buf,
            &mut exp_out,
        );
        if let Some(ref sh_norm) = norms.shared_expert_output_norm {
            sh_norm.forward_inplace(&mut exp_out);
        }
        let scale = moe.shared_expert_gate.as_ref().map_or(ONE_F32, |s_gate| {
            let dot = flm_simd::dot_f32(x, s_gate);
            ONE_F32 / (ONE_F32 + (-dot).exp())
        });
        for (dst, &sv) in out.iter_mut().zip(exp_out.iter()) {
            *dst = scale.mul_add(sv, *dst);
        }
    }
    Ok(())
}

fn eval_layer_attention_with_ext(
    layer: &DecoderLayer,
    layer_idx: usize,
    layer_state: &mut LayerState,
    arch_ext: Option<&ArchRuntimeExt>,
    indexer_key_store: &mut Vec<f32>,
    h_norm: &[f32],
    h_attn: &mut [f32],
) -> Result<()> {
    if let Some(short_conv) = arch_ext
        .and_then(|e| e.short_conv_layers.get(layer_idx))
        .and_then(Option::as_ref)
    {
        let LayerState::Mamba2(mamba) = layer_state else {
            return Err(Error::Config(format!(
                "layer {layer_idx}: LFM3 short-conv requires LayerState::Mamba2 conv_state buffer"
            )));
        };
        short_conv.ensure_conv_state(&mut mamba.conv_state);
        return short_conv.step_token(h_norm, &mut mamba.conv_state, h_attn);
    }

    if let Some(dsv4_attn) = arch_ext
        .and_then(|e| e.dsv4_attn_layers.get(layer_idx))
        .and_then(Option::as_ref)
    {
        let LayerState::Mla(cache) = layer_state else {
            return Err(Error::Config(format!(
                "layer {layer_idx}: DeepSeek-V4 attention requires LayerState::Mla cache"
            )));
        };
        let pos = cache.len();
        return match dsv4_attn {
            DeepSeekV4AttnLayer::MlaLowRankOut { o_proj } => {
                let AttentionModule::Mla(mla) = &layer.attention else {
                    return Err(Error::Config(format!(
                        "layer {layer_idx}: DeepSeek-V4 MlaLowRankOut requires AttentionModule::Mla"
                    )));
                };
                forward_mla_with_lowrank_out(mla, o_proj, h_norm, pos, cache, h_attn)
            }
            DeepSeekV4AttnLayer::MqaWkv(wkv_attn) => {
                forward_dsv4_mqa_wkv(wkv_attn, h_norm, pos, cache, h_attn)
            }
        };
    }

    let custom_rope = arch_ext
        .and_then(|e| e.custom_gqa_ropes.get(layer_idx))
        .and_then(Option::as_ref);
    let indexer = arch_ext
        .and_then(|e| e.qwen4_indexer_layers.get(layer_idx))
        .and_then(Option::as_ref);
    if (custom_rope.is_some() || indexer.is_some())
        && let (AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) =
            (&layer.attention, &mut *layer_state)
    {
        return forward_gqa_with_ext(
            gqa,
            custom_rope,
            indexer,
            indexer_key_store,
            h_norm,
            cache,
            h_attn,
        );
    }

    match (&layer.attention, layer_state) {
        (AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) => {
            let pos = cache.len();
            gqa.try_forward(h_norm, pos, cache, h_attn)?;
        }
        (AttentionModule::Mla(mla), LayerState::Mla(cache)) => {
            let pos = cache.len();
            mla.forward(h_norm, pos, cache, h_attn);
        }
        (
            AttentionModule::Kda(kda),
            LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            },
        ) => {
            kda.forward(h_norm, conv_q, conv_k, conv_v, ssm, h_attn);
        }
        (AttentionModule::Mamba2(weights), LayerState::Mamba2(mamba)) => {
            mamba.ensure_layer_weights(weights);
            RecurrentLayerState::step_token(mamba.as_mut(), h_norm, h_attn)?;
        }
        (AttentionModule::Rwkv7(weights), LayerState::Rwkv7(rwkv)) => {
            rwkv.ensure_layer_weights(weights);
            RecurrentLayerState::step_token(rwkv.as_mut(), h_norm, h_attn)?;
        }
        _ => {
            return Err(Error::Config(format!(
                "layer {layer_idx}: attention module and execution state disagree"
            )));
        }
    }
    Ok(())
}

fn eval_layer_mlp_with_ext(
    layer: &DecoderLayer,
    layer_idx: usize,
    arch_ext: Option<&ArchRuntimeExt>,
    m_in: &[f32],
    h_mlp: &mut [f32],
) -> Result<()> {
    match &layer.mlp {
        MlpModule::Dense(dense) => dense.try_forward_batch(m_in, 1, h_mlp),
        MlpModule::Moe(moe) => {
            if let Some(norms) = arch_ext.and_then(|e| e.moe_output_norms.get(layer_idx))
                && (norms.expert_output_norm.is_some() || norms.shared_expert_output_norm.is_some())
            {
                return forward_moe_with_output_norms(moe, norms, m_in, h_mlp);
            }
            moe.forward_batch(m_in, 1, h_mlp);
            Ok(())
        }
    }
}

fn apply_post_branch_transforms(
    norm: Option<&crate::modules::norm::RmsNorm>,
    res_scale: Option<&super::arch_ext::ResidualScale>,
    global_res_mult: Option<f32>,
    branch_out: &mut [f32],
) -> Result<()> {
    if let Some(post_norm) = norm {
        post_norm.forward_inplace(branch_out);
    }
    if let Some(scale) = res_scale {
        scale.scale_inplace(branch_out)?;
    }
    if let Some(mult) = global_res_mult {
        for v in branch_out.iter_mut() {
            *v *= mult;
        }
    }
    Ok(())
}

fn update_qwen4_ple_token_history(
    ple_tok_bits: &mut Vec<f32>,
    ple_conv_histories: &mut std::collections::BTreeMap<usize, Vec<f32>>,
    layers: &[LayerState],
    tok: u32,
    max_ngram: usize,
) -> Vec<u32> {
    let is_fresh_seq = layers.iter().all(|ls| match ls {
        LayerState::Gqa(c) => c.is_empty(),
        LayerState::Mla(c) => c.is_empty(),
        LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => true,
    }) && ple_tok_bits.is_empty();
    if is_fresh_seq {
        ple_conv_histories.clear();
    }
    ple_tok_bits.push(f32::from_bits(tok));
    let cap = max_ngram.max(1);
    if ple_tok_bits.len() > cap {
        let excess = ple_tok_bits.len().saturating_sub(cap);
        ple_tok_bits.drain(0..excess);
    }
    ple_tok_bits.iter().map(|v| v.to_bits()).collect()
}

fn apply_qwen4_ple_into_streams(
    ple: &Qwen4PleLayer,
    recent_tokens: &[u32],
    ple_conv_hist: &mut Vec<f32>,
    ple_buf: &mut [f32],
    streams: &mut MhcStreamState,
) -> Result<()> {
    ple.step_token(recent_tokens, ple_conv_hist, ple_buf)?;
    let hidden = ple.hidden_size;
    for stream_chunk in streams.streams.chunks_exact_mut(hidden) {
        for (dst, &add) in stream_chunk.iter_mut().zip(ple_buf.iter()) {
            *dst += add;
        }
    }
    Ok(())
}

fn apply_qwen4_ple_into_hidden(
    ple: &Qwen4PleLayer,
    recent_tokens: &[u32],
    ple_conv_hist: &mut Vec<f32>,
    ple_buf: &mut [f32],
    h_cur: &mut [f32],
) -> Result<()> {
    ple.step_token(recent_tokens, ple_conv_hist, ple_buf)?;
    for (dst, &add) in h_cur.iter_mut().zip(ple_buf.iter()) {
        *dst += add;
    }
    Ok(())
}

struct ExtTokenScratch<'a> {
    h_cur: &'a mut [f32],
    h_attn_tok: &'a mut [f32],
    m_in_tok: &'a mut [f32],
    h_mlp_tok: &'a mut [f32],
    norm_tmp: &'a mut [f32],
    branch_in: &'a mut [f32],
    ple_buf: &'a mut [f32],
    next_streams: &'a mut Vec<f32>,
    qwen4_ple_conv_histories: &'a mut std::collections::BTreeMap<usize, Vec<f32>>,
    ple_gate: &'a mut Vec<f32>,
    layers: &'a mut [LayerState],
    prev_topk: &'a mut Vec<Option<Vec<usize>>>,
    prev_prev_topk: &'a mut Vec<Option<Vec<usize>>>,
    topk_recycle_pool: &'a mut Vec<Vec<usize>>,
    layer_m_in: &'a mut Vec<Vec<f32>>,
}

impl Model {
    fn step_mhc_token_layers(
        &self,
        mhc: &MhcModelExt,
        arch_ext: Option<&ArchRuntimeExt>,
        recent_tokens: &[u32],
        res_mult: Option<f32>,
        sc: &mut ExtTokenScratch<'_>,
    ) -> Result<()> {
        let hidden_dim = self.config.hidden_size;
        let mut streams = if let Some(ref mixer) = mhc.initial_mixer {
            mixer.expand_embedding(sc.h_cur)?
        } else {
            MhcStreamState::init_from_embedding(sc.h_cur, mhc.spec.hc_mult)?
        };
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if !layer.is_active() {
                continue;
            }
            if let Some(ple) = arch_ext
                .and_then(|e| e.qwen4_ple_layers.get(layer_idx))
                .and_then(Option::as_ref)
            {
                let conv_hist = sc.qwen4_ple_conv_histories.entry(layer_idx).or_default();
                apply_qwen4_ple_into_streams(
                    ple,
                    recent_tokens,
                    conv_hist,
                    sc.ple_buf,
                    &mut streams,
                )?;
            }
            let layer_state = sc.layers.get_mut(layer_idx).ok_or_else(|| {
                Error::Config(format!("layer {layer_idx}: missing execution state"))
            })?;
            let site_pair = mhc.layers.get(layer_idx).ok_or_else(|| {
                Error::Config(format!("layer {layer_idx}: missing mHC layer sites"))
            })?;
            let scales = arch_ext.and_then(|e| e.residual_scales.get(layer_idx));

            let attn_coeffs = site_pair.attn.mix_pre(&streams, &mhc.spec, sc.branch_in)?;
            layer.input_layernorm.forward(sc.branch_in, sc.norm_tmp);
            eval_layer_attention_with_ext(
                layer,
                layer_idx,
                layer_state,
                arch_ext,
                sc.ple_gate,
                sc.norm_tmp,
                sc.h_attn_tok,
            )?;
            apply_post_branch_transforms(
                layer.post_self_attn_layernorm.as_ref(),
                scales.and_then(|s| s.post_attn.as_ref()),
                res_mult,
                sc.h_attn_tok,
            )?;
            site_pair
                .attn
                .mix_post(&mut streams, &attn_coeffs, sc.h_attn_tok, sc.next_streams)?;

            let mlp_coeffs = site_pair.mlp.mix_pre(&streams, &mhc.spec, sc.branch_in)?;
            layer
                .post_attention_layernorm
                .forward(sc.branch_in, sc.m_in_tok);
            record_cpu_layer_moe_routing(
                &layer.mlp,
                layer_idx,
                sc.m_in_tok,
                (1, hidden_dim),
                (sc.layer_m_in, sc.topk_recycle_pool),
                sc.prev_topk,
                sc.prev_prev_topk,
            );
            eval_layer_mlp_with_ext(layer, layer_idx, arch_ext, sc.m_in_tok, sc.h_mlp_tok)?;
            apply_post_branch_transforms(
                layer.post_feedforward_layernorm.as_ref(),
                scales.and_then(|s| s.post_ffn.as_ref()),
                res_mult,
                sc.h_mlp_tok,
            )?;
            site_pair
                .mlp
                .mix_post(&mut streams, &mlp_coeffs, sc.h_mlp_tok, sc.next_streams)?;

            for s_chunk in streams.streams.chunks_exact_mut(hidden_dim) {
                Self::apply_t1_guard_bound(s_chunk, &self.clip_guard_counter, self.hidden_clip);
            }
        }
        let collapsed = match mhc.collapse {
            MhcCollapseMode::Mean => streams.collapse_mean()?,
            MhcCollapseMode::Sum => streams.collapse_sum()?,
        };
        sc.h_cur.copy_from_slice(&collapsed);
        Ok(())
    }

    fn step_single_stream_ext_layers(
        &self,
        arch_ext: Option<&ArchRuntimeExt>,
        recent_tokens: &[u32],
        res_mult: Option<f32>,
        sc: &mut ExtTokenScratch<'_>,
    ) -> Result<()> {
        let hidden_dim = self.config.hidden_size;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if !layer.is_active() {
                continue;
            }
            if let Some(ple) = arch_ext
                .and_then(|e| e.qwen4_ple_layers.get(layer_idx))
                .and_then(Option::as_ref)
            {
                let conv_hist = sc.qwen4_ple_conv_histories.entry(layer_idx).or_default();
                apply_qwen4_ple_into_hidden(ple, recent_tokens, conv_hist, sc.ple_buf, sc.h_cur)?;
            }
            let layer_state = sc.layers.get_mut(layer_idx).ok_or_else(|| {
                Error::Config(format!("layer {layer_idx}: missing execution state"))
            })?;
            let scales = arch_ext.and_then(|e| e.residual_scales.get(layer_idx));

            layer.input_layernorm.forward(sc.h_cur, sc.norm_tmp);
            eval_layer_attention_with_ext(
                layer,
                layer_idx,
                layer_state,
                arch_ext,
                sc.ple_gate,
                sc.norm_tmp,
                sc.h_attn_tok,
            )?;
            apply_post_branch_transforms(
                layer.post_self_attn_layernorm.as_ref(),
                scales.and_then(|s| s.post_attn.as_ref()),
                res_mult,
                sc.h_attn_tok,
            )?;
            for (hv, &av) in sc.h_cur.iter_mut().zip(sc.h_attn_tok.iter()) {
                *hv += av;
            }

            layer
                .post_attention_layernorm
                .forward(sc.h_cur, sc.m_in_tok);
            record_cpu_layer_moe_routing(
                &layer.mlp,
                layer_idx,
                sc.m_in_tok,
                (1, hidden_dim),
                (sc.layer_m_in, sc.topk_recycle_pool),
                sc.prev_topk,
                sc.prev_prev_topk,
            );
            eval_layer_mlp_with_ext(layer, layer_idx, arch_ext, sc.m_in_tok, sc.h_mlp_tok)?;
            apply_post_branch_transforms(
                layer.post_feedforward_layernorm.as_ref(),
                scales.and_then(|s| s.post_ffn.as_ref()),
                res_mult,
                sc.h_mlp_tok,
            )?;
            for (hv, &mv) in sc.h_cur.iter_mut().zip(sc.h_mlp_tok.iter()) {
                *hv += mv;
            }
            Self::apply_t1_guard_bound(sc.h_cur, &self.clip_guard_counter, self.hidden_clip);
        }
        Ok(())
    }

    /// Fail loudly when a GPU graph recorder attempts to bypass late-2026 CPU-only runtime
    /// extensions (`mHC` / `Qwen4` / `Ergo` / `LFM3` / `DeepSeek-V4`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] when [`Self::has_runtime_extensions`] is `true`.
    pub(crate) fn ensure_no_cpu_only_runtime_extensions(&self) -> Result<()> {
        if self.has_runtime_extensions() {
            return Err(Error::Compute(
                "GPU graph recording does not execute late-2026 runtime extensions (mHC/Qwen4/Ergo/LFM3/DeepSeek-V4); route via DecodeStateMachine or Model::forward/step_token".to_owned(),
            ));
        }
        Ok(())
    }

    /// Attach multi-stream Hyper-Connection (`mHC` / `Qwen4` 4-stream `HC`) runtime weights (`Track L207.B`).
    #[must_use]
    pub fn with_mhc_ext(mut self, ext: MhcModelExt) -> Self {
        self.mhc_ext = Some(Arc::new(ext));
        self
    }

    /// Attach per-layer late-2026 architecture runtime extensions (`Ergo`, `LFM3`, `DeepSeek-V4`, `Track L207.B`).
    #[must_use]
    pub fn with_arch_ext(mut self, ext: ArchRuntimeExt) -> Self {
        self.arch_ext = Some(Arc::new(ext));
        self
    }

    /// Attach `black-forest-labs/flung-8b` `TextDiT` continuous flow-map runtime (`Track L208.C`).
    #[must_use]
    pub fn with_flung_runtime(mut self, runtime: crate::modules::flung::FlungRuntime) -> Self {
        self.flung_runtime = Some(Arc::new(runtime));
        self
    }

    /// Attach `Qwen3-TTS` 15-codebook acoustic `code_predictor` runtime (`Track L208.C`).
    #[must_use]
    pub fn with_qwen3_tts_code_predictor(
        mut self,
        predictor: crate::loader::layers::Qwen3TtsCodePredictor,
    ) -> Self {
        self.qwen3_tts_code_predictor = Some(Arc::new(predictor));
        self
    }

    /// Attach end-to-end `GenericLoopedSchedule` runtime (`SenseNova-Loop`, `Ouro`, `Huginn`, `Track L208.C`).
    #[must_use]
    pub fn with_looped_runtime(
        mut self,
        runtime: crate::modules::looped_core::generic_loop::ModelLoopedRuntime,
    ) -> Self {
        self.looped_runtime = Some(Arc::new(runtime));
        self
    }

    /// Attach `UltravoxModel` audio `multi_modal_projector` runtime (`Track L208.C`).
    #[must_use]
    pub fn with_ultravox_projector(
        mut self,
        projector: crate::loader::layers::UltravoxAudioProjector,
    ) -> Self {
        self.ultravox_projector = Some(Arc::new(projector));
        self
    }

    /// Returns `true` when any active linear weight stores compact `BonsaiTernary` (`Q1_0`/`Q2_0`/`PQ2_0`/`PTQ1_0`) tiles,
    /// including routed `MoE` experts and all auxiliary `GQA`/`KDA`/`MLA`/`ArchRuntimeExt` projections.
    #[must_use]
    pub fn has_bonsai_ternary_weights(&self) -> bool {
        super::qwen4_ext::model_has_bonsai_ternary_weights(self)
    }

    /// Returns `true` when this model carries active multi-stream `mHC`, per-layer late-2026
    /// runtime extensions, per-head GQA sigmoid gates (`LFM3`), negative-eigenvalue `DeltaNet`
    /// (`OLMicro`), `Flung` flow-map blocks, `GenericLoopedSchedule` runtime, or compact
    /// `BonsaiTernary` weights requiring non-`GraphWeights` dispatch.
    #[must_use]
    pub fn has_runtime_extensions(&self) -> bool {
        self.mhc_ext.is_some()
            || self
                .arch_ext
                .as_deref()
                .is_some_and(ArchRuntimeExt::has_any_active)
            || self.flung_runtime.is_some()
            || self.looped_runtime.is_some()
            || self.mixer_stack.is_some()
            || self
                .layers
                .iter()
                .filter(|l| l.is_active())
                .any(|layer| match &layer.attention {
                    AttentionModule::Gqa(gqa) => gqa.head_attn_gate_proj.is_some(),
                    AttentionModule::Kda(kda) => kda.allow_neg_eigval,
                    AttentionModule::Mla(_)
                    | AttentionModule::Mamba2(_)
                    | AttentionModule::Rwkv7(_) => false,
                })
            || self.has_bonsai_ternary_weights()
    }

    /// Execute embedding lookup, all decoder layers with active `mHC` / `Ergo` / `LFM3` / `DeepSeek-V4`
    /// / `Flung` / `GenericLoopedSchedule` extensions, Trap T1 clipping, and final `RMSNorm` across
    /// `tokens` (`Track L207.B`, `Track L208.C`).
    ///
    /// # Errors
    /// Returns [`Error`] on empty `tokens`, invalid shapes, missing layer states, or `NaN` poisoning.
    pub(crate) fn forward_layers_with_extensions(
        &self,
        tokens: &[u32],
        state: &mut ModelState,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::Config("forward called with no tokens".to_owned()));
        }
        if let Some(ref flung) = self.flung_runtime {
            let hidden_dim = self.config.hidden_size;
            let total_elems = tokens.len().saturating_mul(hidden_dim);
            state.ensure_scratch_capacity(total_elems);
            let max_prefix = self.config.max_position_embeddings.max(1);
            for &tok in tokens {
                state.ple_tok.push(f32::from_bits(tok));
            }
            if state.ple_tok.len() > max_prefix {
                let excess = state.ple_tok.len().saturating_sub(max_prefix);
                state.ple_tok.drain(0..excess);
            }
            let prefix_ids: Vec<u32> = state.ple_tok.iter().map(|v| v.to_bits()).collect();
            let h_norm_batch = scratch_slice(&mut state.h_norm, total_elems, SCRATCH_H_NORM)?;
            if tokens.len() > 1 {
                let t_ref = flung.spec.flow_map.then_some(ZERO_F32);
                flung.forward_tokens_to_pre_head_hidden(
                    tokens,
                    DEFAULT_FLUNG_FLOW_STEP_T,
                    t_ref,
                    None,
                    h_norm_batch,
                )?;
            }
            let last_hidden_slice =
                scratch_slice(&mut state.last_hidden, hidden_dim, SCRATCH_LAST_HIDDEN)?;
            flung.forward_prefix_flow_map_step(
                &prefix_ids,
                crate::modules::flung::DEFAULT_FLUNG_EULER_STEPS,
                last_hidden_slice,
            )?;
            let last_off = tokens.len().saturating_sub(1).saturating_mul(hidden_dim);
            if let Some(last_row) = h_norm_batch.get_mut(last_off..last_off + hidden_dim) {
                last_row.copy_from_slice(last_hidden_slice);
            }
            return Ok(());
        }
        if let Some(ref looped) = self.looped_runtime {
            return looped.forward_model_tokens(self, tokens, state);
        }
        if let Some(ref stack) = self.mixer_stack {
            return stack.forward_model_tokens(self, tokens, state);
        }
        let hidden_dim = self.config.hidden_size;
        let num_tokens = tokens.len();
        let total_elems = num_tokens.saturating_mul(hidden_dim);
        state.ensure_scratch_capacity(total_elems);

        let embed_mult = self.embedding_multiplier();
        let res_mult = self.residual_multiplier();
        let mhc_ext = self.mhc_ext.as_deref();
        let arch_ext = self.arch_ext.as_deref();

        let ModelState {
            ref mut layers,
            ref mut prev_topk,
            ref mut prev_prev_topk,
            ref mut topk_recycle_pool,
            ref mut layer_m_in,
            ref mut h,
            ref mut h_norm,
            ref mut h_attn,
            ref mut m_in,
            ref mut h_mlp,
            ref mut last_hidden,
            ref mut final_normed,
            ref mut ple_tok,
            ref mut ple_gate,
            ref mut qwen4_ple_conv_histories,
            ..
        } = *state;

        let h_cur = scratch_slice(h, hidden_dim, SCRATCH_H)?;
        let h_norm_batch = scratch_slice(h_norm, total_elems, SCRATCH_H_NORM)?;
        let h_attn_tok = scratch_slice(h_attn, hidden_dim, SCRATCH_H_ATTN)?;
        let m_in_tok = scratch_slice(m_in, hidden_dim, SCRATCH_M_IN)?;
        let h_mlp_tok = scratch_slice(h_mlp, hidden_dim, SCRATCH_H_MLP)?;
        let last_hidden_slice = scratch_slice(last_hidden, hidden_dim, SCRATCH_LAST_HIDDEN)?;
        let norm_tmp = scratch_slice(final_normed, hidden_dim, SCRATCH_FINAL_NORMED)?;
        let mut branch_in = vec![ZERO_F32; hidden_dim];
        let mut ple_buf = vec![ZERO_F32; hidden_dim];
        let mut next_streams = Vec::new();
        let max_ple_ngram = arch_ext.map_or(0, |e| {
            e.qwen4_ple_layers
                .iter()
                .filter_map(Option::as_ref)
                .map(|p| p.ngram_size)
                .fold(0usize, usize::max)
        });

        let mut sc = ExtTokenScratch {
            h_cur,
            h_attn_tok,
            m_in_tok,
            h_mlp_tok,
            norm_tmp,
            branch_in: &mut branch_in,
            ple_buf: &mut ple_buf,
            next_streams: &mut next_streams,
            qwen4_ple_conv_histories,
            ple_gate,
            layers,
            prev_topk,
            prev_prev_topk,
            topk_recycle_pool,
            layer_m_in,
        };

        for (&tok, out_norm_row) in tokens.iter().zip(h_norm_batch.chunks_exact_mut(hidden_dim)) {
            let recent_tokens = if max_ple_ngram > 0 {
                update_qwen4_ple_token_history(
                    ple_tok,
                    sc.qwen4_ple_conv_histories,
                    sc.layers,
                    tok,
                    max_ple_ngram,
                )
            } else {
                Vec::new()
            };
            self.word_embeddings
                .embed_gather(core::slice::from_ref(&tok), None, sc.h_cur)?;
            if let Some(mult) = embed_mult {
                for v in sc.h_cur.iter_mut() {
                    *v *= mult;
                }
            }

            if let Some(mhc) = mhc_ext {
                self.step_mhc_token_layers(mhc, arch_ext, &recent_tokens, res_mult, &mut sc)?;
            } else {
                self.step_single_stream_ext_layers(arch_ext, &recent_tokens, res_mult, &mut sc)?;
            }

            self.norm.forward(sc.h_cur, out_norm_row);
        }
        last_hidden_slice.copy_from_slice(sc.h_cur);
        Ok(())
    }
}
