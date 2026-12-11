//! Speculative candidate tree-masked attention execution across GQA, MLA, and KDA layers.

use crate::{
    model::{AttentionModule, DecoderLayer, Gemma4LayerExt, LayerState},
    modules::gqa::{GqaAttention, GqaKvCache},
};

/// Parameters for evaluating a speculative tree-masked attention layer.
pub(crate) struct TreeMaskedAttentionParams<'a> {
    pub(crate) layer: &'a DecoderLayer,
    pub(crate) layer_idx: usize,
    pub(crate) layer_ext: Option<&'a Gemma4LayerExt>,
    pub(crate) layers: &'a mut [LayerState],
    pub(crate) h_norm_batch: &'a [f32],
    pub(crate) num_tokens: usize,
    pub(crate) tree_mask: &'a [bool],
    pub(crate) h_attn_batch: &'a mut [f32],
}

pub(crate) fn forward_cpu_layer_attention_tree_masked(
    params: TreeMaskedAttentionParams<'_>,
) -> flm_common::Result<()> {
    let TreeMaskedAttentionParams {
        layer,
        layer_idx,
        layer_ext,
        layers,
        h_norm_batch,
        num_tokens,
        tree_mask,
        h_attn_batch,
    } = params;
    let hidden_dim = h_norm_batch.len().div_euclid(num_tokens.max(1));
    if let Some(src_idx) = layer_ext.and_then(|le| le.kv_shared_from) {
        let Some(LayerState::Gqa(shared_cache)) = layers.get(src_idx).cloned() else {
            return Err(flm_common::Error::Config(format!(
                "layer {layer_idx}: shared KV source layer {src_idx} is not a GQA state"
            )));
        };
        let AttentionModule::Gqa(gqa) = &layer.attention else {
            return Err(flm_common::Error::Config(format!(
                "layer {layer_idx}: shared KV layer must have a GQA attention module"
            )));
        };
        let mut sc = shared_cache;
        return forward_gqa_tree_masked(
            gqa,
            &mut sc,
            true,
            h_norm_batch,
            num_tokens,
            tree_mask,
            h_attn_batch,
        );
    }
    if let (AttentionModule::Gqa(gqa), Some(LayerState::Gqa(cache))) =
        (&layer.attention, layers.get_mut(layer_idx))
    {
        return forward_gqa_tree_masked(
            gqa,
            cache,
            false,
            h_norm_batch,
            num_tokens,
            tree_mask,
            h_attn_batch,
        );
    }
    let Some(base_state) = layers.get(layer_idx).cloned() else {
        return Err(flm_common::Error::Config(format!(
            "layer {layer_idx}: missing execution state"
        )));
    };
    let mut node_states: Vec<LayerState> = Vec::with_capacity(num_tokens);
    for i in 0..num_tokens {
        let parent_idx = (0..i)
            .rev()
            .find(|&j| tree_mask.get(i * num_tokens + j).is_some_and(|&v| v));
        let mut node_state = parent_idx
            .and_then(|p| node_states.get(p))
            .map_or_else(|| base_state.clone(), Clone::clone);
        let (Some(x_tok), Some(out_tok)) = (
            h_norm_batch.get(i * hidden_dim..(i + 1) * hidden_dim),
            h_attn_batch.get_mut(i * hidden_dim..(i + 1) * hidden_dim),
        ) else {
            continue;
        };
        match (&layer.attention, &mut node_state) {
            (AttentionModule::Mla(mla), LayerState::Mla(cache)) => {
                mla.forward(x_tok, cache.len(), cache, out_tok);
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
                kda.forward(x_tok, conv_q, conv_k, conv_v, ssm, out_tok);
            }
            (AttentionModule::Mamba2(weights), LayerState::Mamba2(mamba)) => {
                mamba.ensure_layer_weights(weights);
                crate::modules::RecurrentLayerState::step_token(mamba.as_mut(), x_tok, out_tok)?;
            }
            (AttentionModule::Rwkv7(weights), LayerState::Rwkv7(rwkv)) => {
                rwkv.ensure_layer_weights(weights);
                crate::modules::RecurrentLayerState::step_token(rwkv.as_mut(), x_tok, out_tok)?;
            }
            _ => {
                return Err(flm_common::Error::Config(format!(
                    "layer {layer_idx}: attention module and execution state disagree"
                )));
            }
        }
        node_states.push(node_state);
    }
    if let (Some(last_node_state), Some(slot)) = (node_states.pop(), layers.get_mut(layer_idx)) {
        *slot = last_node_state;
    }
    Ok(())
}

pub(crate) fn forward_gqa_tree_masked(
    gqa: &GqaAttention,
    cache: &mut GqaKvCache,
    is_shared: bool,
    x_batch: &[f32],
    num_tokens: usize,
    tree_mask: &[bool],
    out_batch: &mut [f32],
) -> flm_common::Result<()> {
    cache.ensure_geometry(gqa.num_kv_heads, gqa.head_dim);
    let (q_dim, kv_dim) = (
        gqa.num_heads * gqa.head_dim,
        gqa.num_kv_heads * gqa.head_dim,
    );
    let q_proj_dim = if gqa.attn_output_gate {
        q_dim * 2
    } else {
        q_dim
    };
    let base_pos = if is_shared {
        cache.len().saturating_sub(num_tokens)
    } else {
        cache.len()
    };
    let total_seq = base_pos + num_tokens;
    let mut full_mask = vec![false; num_tokens * total_seq];
    for i in 0..num_tokens {
        let row_off = i * total_seq;
        if let Some(p) = full_mask.get_mut(row_off..row_off + base_pos) {
            p.fill(true);
        }
        for j in 0..num_tokens {
            if let Some(slot) = full_mask.get_mut(row_off + base_pos + j) {
                *slot = tree_mask.get(i * num_tokens + j).copied().unwrap_or(false);
            }
        }
    }
    let mut q_raw_batch = vec![0.0_f32; num_tokens * q_proj_dim];
    let mut k_batch = vec![0.0_f32; num_tokens * kv_dim];
    let mut v_batch = vec![0.0_f32; num_tokens * kv_dim];
    if is_shared {
        gqa.q_proj
            .forward_batch(x_batch, num_tokens, &mut q_raw_batch);
    } else {
        crate::modules::linear::QuantLinear::forward_group(
            [&gqa.q_proj, &gqa.k_proj, &gqa.v_proj],
            x_batch,
            num_tokens,
            [&mut q_raw_batch, &mut k_batch, &mut v_batch],
        );
    }
    let rope_table = flm_ops::kernels::rope::RopeTable {
        inv_freq: gqa.inv_freqs(),
        attention_scaling: gqa.rope_attention_scaling(),
    };
    for i in 0..num_tokens {
        let x_tok = x_batch
            .get(i * gqa.hidden_size..(i + 1) * gqa.hidden_size)
            .unwrap_or(&[]);
        let q_raw_tok = q_raw_batch
            .get_mut(i * q_proj_dim..(i + 1) * q_proj_dim)
            .unwrap_or(&mut []);
        if let Some(ref l) = gqa.q_lora {
            l.apply(x_tok, q_raw_tok);
        }
        if let Some(ref b) = gqa.q_bias {
            for (v, &bv) in q_raw_tok.iter_mut().zip(b) {
                *v += bv;
            }
        }
        let (q_tok, _) = q_raw_tok.split_at_mut(q_dim.min(q_raw_tok.len()));
        if let Some(ref qn) = gqa.q_norm {
            for h in q_tok.chunks_exact_mut(gqa.head_dim) {
                qn.forward_inplace(h);
            }
        }
        let depth = (0..=i)
            .filter(|&j| tree_mask.get(i * num_tokens + j) == Some(&true))
            .count()
            .saturating_sub(1);
        let pos = base_pos + depth;
        let use_rope =
            gqa.rope_mode == flm_common::GqaRopeMode::Rotary && !gqa.inv_freqs().is_empty();
        if use_rope {
            flm_ops::kernels::rope::rope_cpu_table(
                q_tok,
                (1, gqa.num_heads, gqa.head_dim),
                pos,
                gqa.rope_layout(),
                rope_table,
            );
        }
        if !is_shared {
            let k_tok = k_batch
                .get_mut(i * kv_dim..(i + 1) * kv_dim)
                .unwrap_or(&mut []);
            let v_tok = v_batch
                .get_mut(i * kv_dim..(i + 1) * kv_dim)
                .unwrap_or(&mut []);
            if let Some(ref l) = gqa.k_lora {
                l.apply(x_tok, k_tok);
            }
            if let Some(ref l) = gqa.v_lora {
                l.apply(x_tok, v_tok);
            }
            if let Some(ref b) = gqa.k_bias {
                for (v, &bv) in k_tok.iter_mut().zip(b) {
                    *v += bv;
                }
            }
            if let Some(ref b) = gqa.v_bias {
                for (v, &bv) in v_tok.iter_mut().zip(b) {
                    *v += bv;
                }
            }
            if let Some(ref kn) = gqa.k_norm {
                for h in k_tok.chunks_exact_mut(gqa.head_dim) {
                    kn.forward_inplace(h);
                }
            }
            if let Some(eps) = gqa.v_norm_eps {
                for h in v_tok.chunks_exact_mut(gqa.head_dim) {
                    flm_ops::kernels::norm::rmsnorm_no_scale_inplace_cpu(h, eps);
                }
            }
            if use_rope {
                flm_ops::kernels::rope::rope_cpu_table(
                    k_tok,
                    (1, gqa.num_kv_heads, gqa.head_dim),
                    pos,
                    gqa.rope_layout(),
                    rope_table,
                );
            }
            cache.push(k_tok, v_tok);
        }
    }
    let (k_all, v_all) = (cache.unpack_k_f32(), cache.unpack_v_f32());
    let mut attn_out_batch = vec![0.0_f32; num_tokens * q_dim];
    for i in 0..num_tokens {
        let mask_row = full_mask
            .get(i * total_seq..(i + 1) * total_seq)
            .unwrap_or(&[]);
        let q_raw_tok = q_raw_batch
            .get(i * q_proj_dim..(i + 1) * q_proj_dim)
            .unwrap_or(&[]);
        let (q_tok, gate_tok) = q_raw_tok.split_at(q_dim.min(q_raw_tok.len()));
        let attn_out_tok = attn_out_batch
            .get_mut(i * q_dim..(i + 1) * q_dim)
            .unwrap_or(&mut []);
        let (mut k_anc, mut v_anc, mut anc_count) = (Vec::new(), Vec::new(), 0usize);
        for (t, &allowed) in mask_row.iter().enumerate() {
            if allowed
                && let (Some(kr), Some(vr)) = (
                    k_all.get(t * kv_dim..(t + 1) * kv_dim),
                    v_all.get(t * kv_dim..(t + 1) * kv_dim),
                )
            {
                k_anc.extend_from_slice(kr);
                v_anc.extend_from_slice(vr);
                anc_count += 1;
            }
        }
        let params = build_gqa_tree_decode_params(gqa, anc_count);
        flm_ops::kernels::attention_gqa_decode::gqa_decode_rows_cpu(
            q_tok,
            flm_ops::kernels::attention_gqa_decode::KvRows::F32(&k_anc),
            flm_ops::kernels::attention_gqa_decode::KvRows::F32(&v_anc),
            &params,
            attn_out_tok,
        )?;
        if gqa.attn_output_gate {
            for (out_val, &gate_val) in attn_out_tok.iter_mut().zip(gate_tok.iter()) {
                *out_val *= 1.0 / (1.0 + (-gate_val).exp());
            }
        }
    }
    gqa.o_proj
        .forward_batch(&attn_out_batch, num_tokens, out_batch);
    if let Some(ref lora) = gqa.o_lora {
        for (a_tok, o_tok) in attn_out_batch
            .chunks_exact(q_dim)
            .zip(out_batch.chunks_exact_mut(gqa.hidden_size))
        {
            lora.apply(a_tok, o_tok);
        }
    }
    Ok(())
}

fn build_gqa_tree_decode_params(
    gqa: &GqaAttention,
    anc_count: usize,
) -> flm_ops::kernels::attention_gqa::GqaParams {
    let to_u32 = |n: usize| match u32::try_from(n).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    };
    flm_ops::kernels::attention_gqa::GqaParams {
        seq_len: to_u32(anc_count),
        num_heads: to_u32(gqa.num_heads),
        num_kv_heads: to_u32(gqa.num_kv_heads),
        head_dim: to_u32(gqa.head_dim),
        scale: gqa.scale,
        softcap: gqa.softcap,
        sliding_window: to_u32(gqa.sliding_window),
    }
}
