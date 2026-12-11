//! CPU layer-range execution helpers for Gemma-4 PLE/shared-KV and general transformer layers
//! (with optional KDA speculative step snapshots and Granite/GigaChat4 embedding/residual scaling).

use flm_common::{Error, Result};
use flm_model::{
    model::{AttentionModule, DecoderLayer, Gemma4LayerExt, LayerState, MlpModule, Model},
    modules::gqa::{
        GqaKvCache, KvLayout,
        cache::{GqaKvPrecision, try_unpack_kv_slice_words},
    },
};

use crate::device::{
    RemoteLayerRangeRequest, RemoteLayerRangeResponse,
    layer_range::{
        Gemma4PleSlice, LayerRangeAuxiliaryState, LayerScratch, RangeModelState,
        SharedKvDonorSlice, downstream_needed_donors,
    },
};

enum PreparedGemma4Ple<'a> {
    None,
    HeadSlice(&'a Gemma4PleSlice),
    LocalScratch { ple_dim: usize, num_layers: usize },
}

/// Executes a Gemma-4 layer range `[req.start_layer..req.end_layer)` with per-layer input (PLE)
/// embeddings and intra-range or cross-shard shared-KV layers (`L162.E.1`, `L203.F(2)`).
pub(in crate::device) fn forward_gemma4_layer_range_with_aux(
    model: &Model,
    req: &RemoteLayerRangeRequest,
    in_aux: &LayerRangeAuxiliaryState,
    device_id: usize,
    range_state: &mut RangeModelState,
    scratch: &mut LayerScratch,
) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)> {
    let num_tokens = req.batch_tokens;
    let hidden_dim = req.hidden_size;
    let total_elems = num_tokens.saturating_mul(hidden_dim);
    if req.hidden_state.len() != total_elems {
        return Err(Error::InvalidShape(format!(
            "RemoteLayerRangeRequest hidden_state length {} != batch_tokens ({num_tokens}) * hidden_size ({hidden_dim})",
            req.hidden_state.len()
        )));
    }
    let Some(ext) = model.gemma4_ext.as_deref() else {
        return Err(Error::Config(
            "Gemma-4 model is missing gemma4_ext".to_owned(),
        ));
    };
    let prepared_ple = prepare_gemma4_range_ple(model, ext, req, in_aux, scratch, total_elems)?;

    scratch.resize_to(total_elems);
    let LayerScratch {
        h_norm,
        h_attn,
        m_in,
        h_mlp,
        ple_proj,
        ple_gate,
        ..
    } = scratch;
    let mut h_batch = req.hidden_state.clone();
    let num_layers = model.layers.len();
    for layer_idx in req.start_layer..req.end_layer {
        let Some(layer) = model.layers.get(layer_idx) else {
            return Err(Error::Config(format!("layer {layer_idx} out of bounds")));
        };
        if !layer.is_active() {
            return Err(Error::Config(format!(
                "layer {layer_idx} is inactive on this node (loaded with sparse ActiveLayerMask)"
            )));
        }
        let Some(le) = ext.layers.get(layer_idx) else {
            return Err(Error::Config(format!(
                "layer {layer_idx} missing Gemma4LayerExt"
            )));
        };
        layer
            .input_layernorm
            .forward_batch(&h_batch, num_tokens, h_norm);

        forward_gemma4_range_layer_attention(
            layer,
            le,
            range_state,
            in_aux,
            RangeAttentionArgs {
                layer_idx,
                seq_pos: req.seq_pos,
                num_tokens,
                h_norm_batch: h_norm,
                h_attn_batch: h_attn,
            },
        )?;

        layer
            .post_attention_layernorm
            .forward_batch_inplace(h_attn, num_tokens);
        add_slice_inplace(&mut h_batch, h_attn);
        le.pre_feedforward_layernorm
            .forward_batch(&h_batch, num_tokens, m_in);
        match &layer.mlp {
            MlpModule::Dense(dense) => dense.try_forward_batch(m_in, num_tokens, h_mlp)?,
            MlpModule::Moe(moe) => moe.forward_batch(m_in, num_tokens, h_mlp),
        }
        le.post_feedforward_layernorm
            .forward_batch_inplace(h_mlp, num_tokens);
        add_slice_inplace(&mut h_batch, h_mlp);

        apply_gemma4_range_layer_ple_and_clip(
            model,
            le,
            RangePleClipArgs {
                layer_idx,
                num_tokens,
                hidden_dim,
                prepared_ple: &prepared_ple,
                local_ple_proj: ple_proj,
                ple_gate,
                h_mlp_batch: h_mlp,
                h_batch: &mut h_batch,
            },
        )?;
    }

    let out_aux = build_downstream_gemma4_aux(ext, req, in_aux, range_state, num_layers)?;
    Ok((
        RemoteLayerRangeResponse {
            start_layer: req.start_layer,
            end_layer: req.end_layer,
            device: device_id,
            hidden_state: h_batch,
        },
        out_aux,
    ))
}

fn prepare_gemma4_range_ple<'a>(
    model: &Model,
    ext: &flm_model::model::Gemma4ModelExt,
    req: &RemoteLayerRangeRequest,
    in_aux: &'a LayerRangeAuxiliaryState,
    scratch: &mut LayerScratch,
    total_elems: usize,
) -> Result<PreparedGemma4Ple<'a>> {
    let num_tokens = req.batch_tokens;
    if let Some(ref toks) = req.tokens
        && toks.len() != num_tokens
    {
        return Err(Error::InvalidShape(format!(
            "Gemma-4 request carries {} token_ids for batch_tokens={num_tokens}",
            toks.len()
        )));
    }
    if let Some(ref ple_slice) = in_aux.ple_slice {
        ple_slice.validate()?;
        if ple_slice.batch_tokens != num_tokens {
            return Err(Error::InvalidShape(format!(
                "Gemma-4 PLE slice batch_tokens ({}) != request batch_tokens ({num_tokens})",
                ple_slice.batch_tokens
            )));
        }
        if ple_slice.start_layer > req.start_layer || ple_slice.end_layer < req.end_layer {
            return Err(Error::InvalidShape(format!(
                "Gemma-4 PLE slice layers {}..{} do not cover requested range {}..{}",
                ple_slice.start_layer, ple_slice.end_layer, req.start_layer, req.end_layer
            )));
        }
        return Ok(PreparedGemma4Ple::HeadSlice(ple_slice));
    }

    let range_requires_ple = (req.start_layer..req.end_layer).any(|l_idx| {
        ext.layers
            .get(l_idx)
            .is_some_and(|le| le.per_layer_input_gate.is_some())
    });
    if !range_requires_ple {
        return Ok(PreparedGemma4Ple::None);
    }
    if ext.per_layer_embed.is_none() {
        return Err(Error::Config(format!(
            "Gemma-4 range {}..{} has PLE-gated layers but neither head ple_slice nor local per_layer_embed is available",
            req.start_layer, req.end_layer
        )));
    }
    let Some(ref tokens) = req.tokens else {
        return Err(Error::InvalidArgument(format!(
            "Gemma-4 range {}..{} requires token_ids (x-flm-tokens) or head ple_slice for PLE computation",
            req.start_layer, req.end_layer
        )));
    };
    let ple_dim_opt = if req.start_layer == 0 {
        model.prepare_gemma4_ple_batch(
            tokens,
            num_tokens,
            &req.hidden_state,
            &mut scratch.ple_tok,
            &mut scratch.ple_proj,
        )?
    } else {
        if model.word_embeddings.out_features == 0 {
            return Err(Error::Config(format!(
                "Gemma-4 range {}..{} requires head ple_slice or resident word_embeddings to compute PLE locally",
                req.start_layer, req.end_layer
            )));
        }
        let mut embed_h = vec![0.0_f32; total_elems];
        model
            .word_embeddings
            .embed_gather(tokens, None, &mut embed_h)?;
        for val in &mut embed_h {
            *val *= ext.embed_scale;
        }
        model.prepare_gemma4_ple_batch(
            tokens,
            num_tokens,
            &embed_h,
            &mut scratch.ple_tok,
            &mut scratch.ple_proj,
        )?
    };
    match ple_dim_opt {
        Some(ple_dim) => Ok(PreparedGemma4Ple::LocalScratch {
            ple_dim,
            num_layers: model.layers.len(),
        }),
        None => Err(Error::Config(format!(
            "Gemma-4 range {}..{} failed to initialize PLE scratch for PLE-gated layers",
            req.start_layer, req.end_layer
        ))),
    }
}

struct RangeAttentionArgs<'a> {
    layer_idx: usize,
    seq_pos: usize,
    num_tokens: usize,
    h_norm_batch: &'a [f32],
    h_attn_batch: &'a mut [f32],
}

fn ingest_cross_shard_donor_slice(
    layer_idx: usize,
    src_idx: usize,
    seq_pos: usize,
    num_tokens: usize,
    donor_cache: &mut GqaKvCache,
    in_aux: &LayerRangeAuxiliaryState,
) -> Result<()> {
    let target_kv_len = seq_pos.saturating_add(num_tokens);
    if donor_cache.len() >= target_kv_len {
        return Ok(());
    }
    let Some(donor_slice) = in_aux.find_donor(src_idx) else {
        return Err(Error::InvalidArgument(format!(
            "layer {layer_idx}: missing cross-shard shared-KV donor slice for donor layer {src_idx} at seq_pos={seq_pos}, batch_tokens={num_tokens}"
        )));
    };
    donor_slice.validate()?;
    if donor_slice.seq_pos != seq_pos || donor_slice.batch_tokens != num_tokens {
        return Err(Error::InvalidArgument(format!(
            "layer {layer_idx}: donor layer {src_idx} slice covers seq_pos={} batch={} but request is seq_pos={seq_pos} batch={num_tokens}",
            donor_slice.seq_pos, donor_slice.batch_tokens
        )));
    }
    if donor_slice.kv_heads != donor_cache.kv_heads
        || donor_slice.head_dim != donor_cache.raw_head_dim()
    {
        return Err(Error::InvalidShape(format!(
            "layer {layer_idx}: donor layer {src_idx} geometry (kv_heads={}, head_dim={}) mismatches cache ({}, {})",
            donor_slice.kv_heads,
            donor_slice.head_dim,
            donor_cache.kv_heads,
            donor_cache.raw_head_dim()
        )));
    }
    if donor_cache.len() != seq_pos {
        return Err(Error::InvalidArgument(format!(
            "layer {layer_idx}: donor layer {src_idx} cache len ({}) != expected seq_pos ({seq_pos})",
            donor_cache.len()
        )));
    }
    donor_cache.append_tokens_f32(&donor_slice.k_data, &donor_slice.v_data);
    Ok(())
}

fn forward_gemma4_range_layer_attention(
    layer: &DecoderLayer,
    le: &Gemma4LayerExt,
    range_state: &mut RangeModelState,
    in_aux: &LayerRangeAuxiliaryState,
    args: RangeAttentionArgs<'_>,
) -> Result<()> {
    let RangeAttentionArgs {
        layer_idx,
        seq_pos,
        num_tokens,
        h_norm_batch,
        h_attn_batch,
    } = args;

    if let Some(src_idx) = le.kv_shared_from {
        let AttentionModule::Gqa(gqa) = &layer.attention else {
            return Err(Error::Config(format!(
                "layer {layer_idx}: shared KV layer must have a GQA attention module"
            )));
        };
        if let Some(src_local) = src_idx.checked_sub(range_state.range.start) {
            let Some(LayerState::Gqa(shared_cache)) = range_state.layers.get(src_local) else {
                return Err(Error::Config(format!(
                    "layer {layer_idx}: shared KV source layer {src_idx} is not a GQA state"
                )));
            };
            gqa.forward_batch_shared_kv(h_norm_batch, num_tokens, shared_cache, h_attn_batch)?;
            return Ok(());
        }
        let Some(LayerState::Gqa(donor_cache)) = range_state.donor_layers.get_mut(&src_idx) else {
            return Err(Error::Config(format!(
                "layer {layer_idx}: cross-shard shared KV donor layer {src_idx} missing from range state {:?}",
                range_state.range
            )));
        };
        ingest_cross_shard_donor_slice(
            layer_idx,
            src_idx,
            seq_pos,
            num_tokens,
            donor_cache,
            in_aux,
        )?;
        gqa.forward_batch_shared_kv(h_norm_batch, num_tokens, donor_cache, h_attn_batch)?;
        return Ok(());
    }

    let Some(layer_state) = range_state.get_layer_mut(layer_idx) else {
        return Err(Error::Config(format!(
            "layer {layer_idx}: outside range {:?}",
            range_state.range
        )));
    };
    match (&layer.attention, layer_state) {
        (AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) => {
            gqa.forward_batch(h_norm_batch, num_tokens, cache, h_attn_batch)?;
        }
        (AttentionModule::Mla(mla), LayerState::Mla(cache)) => {
            mla.forward_batch(h_norm_batch, num_tokens, cache, h_attn_batch);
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
            let mut kda_step_snaps = Vec::with_capacity(num_tokens);
            kda.forward_batch_with_snapshots(
                h_norm_batch,
                num_tokens,
                (conv_q, conv_k, conv_v),
                ssm,
                h_attn_batch,
                Some(&mut kda_step_snaps),
            );
            let local_idx = layer_idx.saturating_sub(range_state.range.start);
            range_state.record_kda_layer_snapshots(local_idx, seq_pos, &kda_step_snaps);
        }
        _ => {
            return Err(Error::Config(format!(
                "layer {layer_idx}: attention module and execution state disagree"
            )));
        }
    }
    Ok(())
}

fn extract_donor_slice_from_range_state(
    range_state: &RangeModelState,
    donor_layer_idx: usize,
    seq_pos: usize,
    batch_tokens: usize,
) -> Result<SharedKvDonorSlice> {
    let local_idx = donor_layer_idx
        .checked_sub(range_state.range.start)
        .ok_or_else(|| {
            Error::InvalidArgument(format!(
                "donor layer {donor_layer_idx} < range start {}",
                range_state.range.start
            ))
        })?;
    let Some(LayerState::Gqa(cache)) = range_state.layers.get(local_idx) else {
        return Err(Error::Config(format!(
            "donor layer {donor_layer_idx} is not a GQA KV cache in range {:?}",
            range_state.range
        )));
    };
    let expected_len = seq_pos.saturating_add(batch_tokens);
    if cache.len() != expected_len {
        return Err(Error::InvalidShape(format!(
            "donor layer {donor_layer_idx} cache len ({}) != expected {expected_len}",
            cache.len()
        )));
    }
    let kv_heads = cache.kv_heads;
    let head_dim = cache.raw_head_dim();
    let stride = kv_heads.saturating_mul(head_dim);
    let elems = batch_tokens.saturating_mul(stride);
    let prec = cache.gqa_precision();
    let w1 = cache.words_for_tokens(1);
    let linear_direct = !cache.is_paged_only()
        && prec != GqaKvPrecision::WhtKv4
        && matches!(
            cache.effective_layout(cache.max_seq_len),
            KvLayout::Linear { .. }
        )
        && w1 > 0
        && cache.words_for_tokens(seq_pos) == seq_pos.saturating_mul(w1)
        && cache.words_for_tokens(expected_len) == expected_len.saturating_mul(w1);

    let (k_data, v_data) = if linear_direct {
        let word_start = seq_pos.saturating_mul(w1);
        let word_end = expected_len.saturating_mul(w1);
        let k_words = cache.k.get(word_start..word_end).ok_or_else(|| {
            Error::InvalidShape(format!(
                "donor layer {donor_layer_idx} k words {word_start}..{word_end} out of bounds ({})",
                cache.k.len()
            ))
        })?;
        let v_words = cache.v.get(word_start..word_end).ok_or_else(|| {
            Error::InvalidShape(format!(
                "donor layer {donor_layer_idx} v words {word_start}..{word_end} out of bounds ({})",
                cache.v.len()
            ))
        })?;
        (
            try_unpack_kv_slice_words(k_words, prec, elems)?,
            try_unpack_kv_slice_words(v_words, prec, elems)?,
        )
    } else {
        let full_k = cache.unpack_k_f32();
        let full_v = cache.unpack_v_f32();
        let elem_start = seq_pos.saturating_mul(stride);
        let elem_end = expected_len.saturating_mul(stride);
        let k_slice = full_k.get(elem_start..elem_end).ok_or_else(|| {
            Error::InvalidShape(format!(
                "donor layer {donor_layer_idx} unpacked k {elem_start}..{elem_end} out of bounds ({})",
                full_k.len()
            ))
        })?;
        let v_slice = full_v.get(elem_start..elem_end).ok_or_else(|| {
            Error::InvalidShape(format!(
                "donor layer {donor_layer_idx} unpacked v {elem_start}..{elem_end} out of bounds ({})",
                full_v.len()
            ))
        })?;
        (k_slice.to_vec(), v_slice.to_vec())
    };
    let slice = SharedKvDonorSlice {
        donor_layer_idx,
        kv_heads,
        head_dim,
        seq_pos,
        batch_tokens,
        k_data,
        v_data,
    };
    slice.validate()?;
    Ok(slice)
}

fn build_downstream_gemma4_aux(
    ext: &flm_model::model::Gemma4ModelExt,
    req: &RemoteLayerRangeRequest,
    in_aux: &LayerRangeAuxiliaryState,
    range_state: &RangeModelState,
    num_layers: usize,
) -> Result<LayerRangeAuxiliaryState> {
    let mut out_aux = LayerRangeAuxiliaryState::default();
    for src_idx in downstream_needed_donors(ext, req.end_layer) {
        if src_idx >= req.start_layer && src_idx < req.end_layer {
            let slice = extract_donor_slice_from_range_state(
                range_state,
                src_idx,
                req.seq_pos,
                req.batch_tokens,
            )?;
            out_aux.upsert_donor(slice);
        } else if let Some(existing) = in_aux.find_donor(src_idx) {
            out_aux.upsert_donor(existing.clone());
        } else {
            return Err(Error::InvalidArgument(format!(
                "downstream layers >= {} require shared-KV donor layer {src_idx}, which was neither produced in {}..{} nor provided in auxiliary state",
                req.end_layer, req.start_layer, req.end_layer
            )));
        }
    }
    if let Some(ref ple) = in_aux.ple_slice
        && req.end_layer < num_layers
    {
        let next_end = ple.end_layer.min(num_layers);
        out_aux.ple_slice = ple.slice_for_range(req.end_layer, next_end)?;
    }
    Ok(out_aux)
}

struct RangePleClipArgs<'a> {
    layer_idx: usize,
    num_tokens: usize,
    hidden_dim: usize,
    prepared_ple: &'a PreparedGemma4Ple<'a>,
    local_ple_proj: &'a [f32],
    ple_gate: &'a mut Vec<f32>,
    h_mlp_batch: &'a mut [f32],
    h_batch: &'a mut [f32],
}

fn apply_gemma4_range_layer_ple_and_clip(
    model: &Model,
    le: &Gemma4LayerExt,
    args: RangePleClipArgs<'_>,
) -> Result<()> {
    let RangePleClipArgs {
        layer_idx,
        num_tokens,
        hidden_dim,
        prepared_ple,
        local_ple_proj,
        ple_gate,
        h_mlp_batch,
        h_batch,
    } = args;

    if let (Some(gate_proj), Some(ple_layer_proj), Some(post_ple_norm)) = (
        &le.per_layer_input_gate,
        &le.per_layer_projection,
        &le.post_per_layer_input_norm,
    ) {
        let ple_dim = match prepared_ple {
            PreparedGemma4Ple::HeadSlice(slice) => slice.ple_dim,
            PreparedGemma4Ple::LocalScratch { ple_dim, .. } => *ple_dim,
            PreparedGemma4Ple::None => {
                return Err(Error::Config(format!(
                    "layer {layer_idx}: PLE-gated Gemma-4 layer has no prepared PLE inputs"
                )));
            }
        };
        let gate_elems = num_tokens.saturating_mul(ple_dim);
        if ple_gate.len() != gate_elems {
            ple_gate.resize(gate_elems, 0.0);
        }
        let gate_buf = ple_gate.as_mut_slice();
        gate_proj.forward_batch(h_batch, num_tokens, gate_buf);
        for tok_idx in 0..num_tokens {
            let g_start = tok_idx.saturating_mul(ple_dim);
            let g_end = g_start.saturating_add(ple_dim);
            let gate_tok = gate_buf.get_mut(g_start..g_end).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "layer {layer_idx}: ple_gate slice {g_start}..{g_end} out of bounds"
                ))
            })?;
            let ple_tok_row = match prepared_ple {
                PreparedGemma4Ple::HeadSlice(slice) => slice.row_for(tok_idx, layer_idx)?,
                PreparedGemma4Ple::LocalScratch { num_layers, .. } => {
                    let total_ple_dim = num_layers.saturating_mul(ple_dim);
                    let ple_offset = tok_idx
                        .saturating_mul(total_ple_dim)
                        .saturating_add(layer_idx.saturating_mul(ple_dim));
                    local_ple_proj
                        .get(ple_offset..ple_offset.saturating_add(ple_dim))
                        .ok_or_else(|| {
                            Error::InvalidShape(format!(
                                "layer {layer_idx}: local ple_proj offset {ple_offset}..{} out of bounds ({})",
                                ple_offset.saturating_add(ple_dim),
                                local_ple_proj.len()
                            ))
                        })?
                }
                PreparedGemma4Ple::None => {
                    return Err(Error::Config(format!(
                        "layer {layer_idx}: missing prepared PLE row"
                    )));
                }
            };
            flm_ops::kernels::elementwise::geglu_inplace_cpu(gate_tok, ple_tok_row);
        }
        ple_layer_proj.forward_batch(gate_buf, num_tokens, h_mlp_batch);
        post_ple_norm.forward_batch_inplace(h_mlp_batch, num_tokens);
        add_slice_inplace(h_batch, h_mlp_batch);
    }

    if let Some(scalar) = le.layer_scalar {
        for val in h_batch.iter_mut() {
            *val *= scalar;
        }
    }

    for h_tok in h_batch.chunks_exact_mut(hidden_dim) {
        Model::apply_t1_guard_bound(h_tok, &model.clip_guard_counter, model.hidden_clip);
    }
    Ok(())
}

/// Executes layer `layer_idx` over `[num_tokens, hidden_size]` activations and optionally records
/// per-token [`flm_model::modules::kda::KdaSpeculativeStepSnapshot`]s for KDA rollback (`L162.F.4`).
///
/// Applies `model.embedding_multiplier()` at `layer_idx == 0` (matching GPU `GraphRecorder::record_layer(0)`)
/// and scales both attention and MLP residual branches by `model.residual_multiplier()`.
///
/// # Errors
/// Returns [`Error::Config`] if `layer_idx` is missing, has incompatible attention/state, or is
/// inactive under a sparse [`flm_model::loader::ActiveLayerMask`].
pub fn forward_single_layer_tokens_with_kda_snapshots(
    model: &Model,
    layer_idx: usize,
    layer_state: &mut LayerState,
    h: &mut [f32],
    num_tokens: usize,
    scratch: &mut LayerScratch,
    kda_snapshots: Option<&mut Vec<flm_model::modules::kda::KdaSpeculativeStepSnapshot>>,
) -> Result<()> {
    let Some(layer) = model.layers.get(layer_idx) else {
        return Err(Error::Config(format!("layer {layer_idx} out of bounds")));
    };
    if !layer.is_active() {
        return Err(Error::Config(format!(
            "layer {layer_idx} is inactive on this node (loaded with sparse ActiveLayerMask)"
        )));
    }
    if let Some(ext) = model.gemma4_ext.as_deref()
        && ext
            .layers
            .get(layer_idx)
            .is_some_and(|le| le.kv_shared_from.is_some())
    {
        return Err(Error::Config(format!(
            "layer {layer_idx}: shared-KV layers are not supported by the layer-range pipeline"
        )));
    }
    let hidden_size = model.config.hidden_size;
    let expected_len = num_tokens.saturating_mul(hidden_size);
    if h.len() != expected_len {
        return Err(Error::InvalidShape(format!(
            "layer {layer_idx}: activation len {} != {num_tokens} * {hidden_size}",
            h.len()
        )));
    }
    if layer_idx == 0
        && let Some(embed_mult) = model.embedding_multiplier()
    {
        scale_slice_inplace(h, embed_mult);
    }
    scratch.resize_to(expected_len);
    let LayerScratch {
        h_norm,
        h_attn,
        m_in,
        h_mlp,
        ..
    } = scratch;
    layer.input_layernorm.forward_batch(h, num_tokens, h_norm);
    forward_range_layer_attention(
        layer_idx,
        layer,
        layer_state,
        h_norm,
        num_tokens,
        h_attn,
        kda_snapshots,
    )?;
    let residual_mult = model.residual_multiplier();
    layer.apply_post_self_attn_norm_batch_inplace(h_attn, num_tokens);
    if let Some(mult) = residual_mult {
        scale_slice_inplace(h_attn, mult);
    }
    add_slice_inplace(h, h_attn);
    layer
        .post_attention_layernorm
        .forward_batch(h, num_tokens, m_in);
    match &layer.mlp {
        MlpModule::Dense(dense) => dense.forward_batch(m_in, num_tokens, h_mlp),
        MlpModule::Moe(moe) => moe.forward_batch(m_in, num_tokens, h_mlp),
    }
    layer.apply_post_feedforward_norm_batch_inplace(h_mlp, num_tokens);
    if let Some(mult) = residual_mult {
        scale_slice_inplace(h_mlp, mult);
    }
    add_slice_inplace(h, h_mlp);
    for h_tok in h.chunks_exact_mut(hidden_size) {
        Model::apply_t1_guard_bound(h_tok, &model.clip_guard_counter, model.hidden_clip);
    }
    Ok(())
}

fn forward_range_layer_attention(
    layer_idx: usize,
    layer: &DecoderLayer,
    layer_state: &mut LayerState,
    h_norm: &[f32],
    num_tokens: usize,
    h_attn: &mut [f32],
    kda_snapshots: Option<&mut Vec<flm_model::modules::kda::KdaSpeculativeStepSnapshot>>,
) -> Result<()> {
    match (&layer.attention, layer_state) {
        (AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) => {
            gqa.forward_batch(h_norm, num_tokens, cache, h_attn)?;
        }
        (AttentionModule::Mla(mla), LayerState::Mla(cache)) => {
            mla.forward_batch(h_norm, num_tokens, cache, h_attn);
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
            kda.forward_batch_with_snapshots(
                h_norm,
                num_tokens,
                (conv_q, conv_k, conv_v),
                ssm,
                h_attn,
                kda_snapshots,
            );
        }
        _ => {
            return Err(Error::Config(format!(
                "layer {layer_idx}: attention module and execution state disagree"
            )));
        }
    }
    Ok(())
}

fn scale_slice_inplace(vals: &mut [f32], factor: f32) {
    for val in vals.iter_mut() {
        *val *= factor;
    }
}

fn add_slice_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}
