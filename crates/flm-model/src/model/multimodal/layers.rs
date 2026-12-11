//! Layer-stack execution on pre-assembled multimodal hidden states and spatial/temporal helpers.

use flm_ops::{
    kernels::{
        attention_gqa::GqaParams,
        attention_gqa_decode::{KvRows, gqa_decode_rows_cpu_with_sinks},
        rope::{RopeTable, rope_cpu_table},
    },
    registry::KernelRegistry,
};

use super::{
    AUDIO_CONV2_STRIDE, DEFAULT_AUDIO_HOP_LENGTH, DEFAULT_AUDIO_WINDOW_SIZE, ERR_AUDIO_MEL_PROCESS,
    ERR_FORWARD_EMPTY_EMBEDDINGS, ERR_VISION_PROJECT, MIN_PCM_SAMPLES_FOR_MEL, PIXEL_U8_NORM_SCALE,
    RGB_CHANNELS, VIDEO_POOL_FACTOR_2X2,
};
use crate::{
    model::{
        ArchRuntimeExt, AttentionModule, CustomLayerRope, DecoderLayer, Gemma4LayerExt, LayerState,
        MlpModule, Model, ModelState, SCRATCH_H, SCRATCH_H_ATTN, SCRATCH_H_MLP, SCRATCH_H_NORM,
        SCRATCH_LAST_HIDDEN, SCRATCH_M_IN, SCRATCH_PLE_GATE, SCRATCH_PLE_PROJ, SCRATCH_PLE_TOK,
        record_cpu_layer_moe_routing, scratch_slice,
    },
    modules::gqa::{GqaAttention, GqaKvCache},
};

impl Model {
    /// Evaluate all transformer decoder layers (including Gemma 4 E4B extensions when enabled),
    /// Trap T1 guard, final `RMSNorm`, and `lm_head` over a pre-assembled hidden state matrix
    /// `assembled_h` (`[num_tokens, hidden_size]`) containing gathered text embeddings and
    /// scattered continuous multimodal (`VisionPatchProjector` / `AudioEncoder`) embeddings.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `num_tokens == 0`, buffer dimensions mismatch, or layer states disagree.
    pub fn forward_with_embeddings(
        &self,
        assembled_h: &[f32],
        flat_tokens: &[u32],
        num_tokens: usize,
        state: &mut ModelState,
        out_logits: &mut [f32],
    ) -> flm_common::Result<()> {
        self.forward_with_embeddings_mrope(
            assembled_h,
            flat_tokens,
            num_tokens,
            None,
            state,
            out_logits,
        )
    }

    /// Evaluate all transformer decoder layers, Trap T1 guard, final `RMSNorm`, and `lm_head`
    /// over `assembled_h` (`[num_tokens, hidden_size]`) with optional explicit 3D `M-RoPE`
    /// coordinates `[t, h, w]` and section pair widths `[s0, s1, s2]` (`L180.E`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `num_tokens == 0`, dimensions mismatch, or layer evaluation fails.
    pub fn forward_with_embeddings_mrope(
        &self,
        assembled_h: &[f32],
        flat_tokens: &[u32],
        num_tokens: usize,
        mrope_spec: Option<(&[[u32; 3]], [u32; 3])>,
        state: &mut ModelState,
        out_logits: &mut [f32],
    ) -> flm_common::Result<()> {
        if num_tokens == 0 {
            return Err(flm_common::Error::Config(
                ERR_FORWARD_EMPTY_EMBEDDINGS.to_owned(),
            ));
        }
        if out_logits.len() != self.config.vocab_size {
            return Err(flm_common::Error::InvalidShape(format!(
                "logit buffer holds {} elements but vocab_size is {}",
                out_logits.len(),
                self.config.vocab_size
            )));
        }
        if let Some((coords, _)) = mrope_spec
            && coords.len() < num_tokens
        {
            return Err(flm_common::Error::InvalidShape(format!(
                "M-RoPE coordinates length ({}) < num_tokens ({num_tokens})",
                coords.len()
            )));
        }
        let hidden_dim = self.config.hidden_size;
        let total_elems = num_tokens.saturating_mul(hidden_dim);
        let assembled_prefix = assembled_h.get(..total_elems).ok_or_else(|| {
            flm_common::Error::InvalidShape(format!(
                "assembled_h length ({}) < required ({total_elems})",
                assembled_h.len()
            ))
        })?;

        state.ensure_scratch_capacity(total_elems);
        {
            let h_batch = scratch_slice(&mut state.h, total_elems, SCRATCH_H)?;
            h_batch.copy_from_slice(assembled_prefix);
        }
        self.run_layers_on_state_h_inner(flat_tokens, num_tokens, None, mrope_spec, false, state)?;
        self.evaluate_final_head(state, out_logits)
    }

    /// Execute all decoder layers and final `RMSNorm` in-place on `state.h` for `num_tokens` tokens.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if any attention or MLP layer evaluation fails.
    pub fn run_layers_on_state_h(
        &self,
        tokens: &[u32],
        num_tokens: usize,
        state: &mut ModelState,
    ) -> flm_common::Result<()> {
        self.run_layers_on_state_h_with_tree_mask(tokens, num_tokens, None, state)
    }

    /// Execute all decoder layers and final `RMSNorm` in-place on `state.h` for `num_tokens` tokens
    /// with an optional 2D speculative tree attention mask (`[num_tokens * num_tokens]`) (`L166.B.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if any attention or MLP layer evaluation fails.
    pub fn run_layers_on_state_h_with_tree_mask(
        &self,
        tokens: &[u32],
        num_tokens: usize,
        tree_mask: Option<&[bool]>,
        state: &mut ModelState,
    ) -> flm_common::Result<()> {
        self.run_layers_on_state_h_inner(tokens, num_tokens, tree_mask, None, true, state)
    }

    fn run_layers_on_state_h_inner(
        &self,
        tokens: &[u32],
        num_tokens: usize,
        tree_mask: Option<&[bool]>,
        mrope_spec: Option<(&[[u32; 3]], [u32; 3])>,
        apply_embed_scale: bool,
        state: &mut ModelState,
    ) -> flm_common::Result<()> {
        let hidden_dim = self.config.hidden_size;
        let total_elems = num_tokens * hidden_dim;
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
            ref mut ple_tok,
            ref mut ple_proj,
            ref mut ple_gate,
            ..
        } = *state;

        let h_batch = scratch_slice(h, total_elems, SCRATCH_H)?;
        let h_norm_batch = scratch_slice(h_norm, total_elems, SCRATCH_H_NORM)?;
        let h_attn_batch = scratch_slice(h_attn, total_elems, SCRATCH_H_ATTN)?;
        let m_in_batch = scratch_slice(m_in, total_elems, SCRATCH_M_IN)?;
        let h_mlp_batch = scratch_slice(h_mlp, total_elems, SCRATCH_H_MLP)?;
        let last_hidden = scratch_slice(last_hidden, hidden_dim, SCRATCH_LAST_HIDDEN)?;

        let gemma4_ext = self.gemma4_ext.as_deref();
        if apply_embed_scale {
            if let Some(ext) = gemma4_ext {
                for val in h_batch.iter_mut() {
                    *val *= ext.embed_scale;
                }
            } else if let Some(embed_mult) = self.embedding_multiplier() {
                for val in h_batch.iter_mut() {
                    *val *= embed_mult;
                }
            }
        }
        let residual_mult = self.residual_multiplier();

        let num_layers = self.layers.len();
        let ple_dim_opt: Option<usize> =
            self.prepare_gemma4_ple_batch(tokens, num_tokens, h_batch, ple_tok, ple_proj)?;

        let arch_ext = self.arch_ext.as_deref();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let layer_ext = gemma4_ext.and_then(|ext| ext.layers.get(layer_idx));
            let has_layer_arch_ext = arch_ext.is_some_and(ArchRuntimeExt::has_any_active);
            if num_tokens == 1
                && tree_mask.is_none()
                && mrope_spec.is_none()
                && layer_ext.is_none()
                && !has_layer_arch_ext
                && layer.is_active()
                && matches!(layer.mlp, MlpModule::Dense(_))
            {
                let layer_state = layers.get_mut(layer_idx).ok_or_else(|| {
                    flm_common::Error::Config(format!("layer {layer_idx}: missing execution state"))
                })?;
                let mut token_scratch = crate::model::LayerTokenScratch {
                    h_norm: h_norm_batch,
                    h_attn: h_attn_batch,
                    m_in: m_in_batch,
                    h_mlp: h_mlp_batch,
                };
                layer.forward_token(h_batch, layer_state, residual_mult, &mut token_scratch)?;
                Self::apply_t1_guard_bound(h_batch, &self.clip_guard_counter, self.hidden_clip);
                continue;
            }
            layer
                .input_layernorm
                .forward_batch(h_batch, num_tokens, h_norm_batch);

            forward_cpu_layer_attention(CpuLayerAttentionBatch {
                layer,
                layer_idx,
                layer_ext,
                arch_ext,
                layers,
                h_norm_batch,
                num_tokens,
                tree_mask,
                mrope_spec,
                h_attn_batch,
            })?;

            if let Some(le) = layer_ext {
                layer
                    .post_attention_layernorm
                    .forward_batch_inplace(h_attn_batch, num_tokens);
                for (h_val, &attn_val) in h_batch.iter_mut().zip(h_attn_batch.iter()) {
                    *h_val += attn_val;
                }
                le.pre_feedforward_layernorm
                    .forward_batch(h_batch, num_tokens, m_in_batch);
                record_cpu_layer_moe_routing(
                    &layer.mlp,
                    layer_idx,
                    m_in_batch,
                    (num_tokens, hidden_dim),
                    (layer_m_in, topk_recycle_pool),
                    prev_topk,
                    prev_prev_topk,
                );
                match &layer.mlp {
                    MlpModule::Dense(dense) => {
                        dense.try_forward_batch(m_in_batch, num_tokens, h_mlp_batch)?;
                    }
                    MlpModule::Moe(moe) => {
                        moe.forward_batch(m_in_batch, num_tokens, h_mlp_batch);
                    }
                }
                le.post_feedforward_layernorm
                    .forward_batch_inplace(h_mlp_batch, num_tokens);
                for (h_val, &mlp_val) in h_batch.iter_mut().zip(h_mlp_batch.iter()) {
                    *h_val += mlp_val;
                }
                forward_gemma4_ple_epilogue_cpu(
                    le,
                    Gemma4PleBatchContext {
                        layer_idx,
                        num_layers,
                        num_tokens,
                        ple_dim_opt,
                        ple_proj,
                        ple_gate,
                        h_mlp_batch,
                        h_batch,
                    },
                )?;
            } else {
                layer.apply_post_self_attn_norm_batch_inplace(h_attn_batch, num_tokens);
                if let Some(res_mult) = residual_mult {
                    for (h_val, &attn_val) in h_batch.iter_mut().zip(h_attn_batch.iter()) {
                        *h_val += attn_val * res_mult;
                    }
                    layer
                        .post_attention_layernorm
                        .forward_batch(h_batch, num_tokens, m_in_batch);
                } else if layer.post_attention_layernorm.has_lowrank_gate() {
                    for (h_val, &attn_val) in h_batch.iter_mut().zip(h_attn_batch.iter()) {
                        *h_val += attn_val;
                    }
                    layer
                        .post_attention_layernorm
                        .forward_batch(h_batch, num_tokens, m_in_batch);
                } else {
                    flm_ops::kernels::attention_gqa_decode::parallel_add_rmsnorm_cpu(
                        h_batch,
                        h_attn_batch,
                        None,
                        &layer.post_attention_layernorm.weight,
                        layer.post_attention_layernorm.eps,
                        m_in_batch,
                    );
                }
                record_cpu_layer_moe_routing(
                    &layer.mlp,
                    layer_idx,
                    m_in_batch,
                    (num_tokens, hidden_dim),
                    (layer_m_in, topk_recycle_pool),
                    prev_topk,
                    prev_prev_topk,
                );
                match &layer.mlp {
                    MlpModule::Dense(dense) => {
                        dense.try_forward_batch(m_in_batch, num_tokens, h_mlp_batch)?;
                    }
                    MlpModule::Moe(moe) => {
                        moe.forward_batch(m_in_batch, num_tokens, h_mlp_batch);
                    }
                }
                layer.apply_post_feedforward_norm_batch_inplace(h_mlp_batch, num_tokens);
                if let Some(res_mult) = residual_mult {
                    for (h_val, &mlp_val) in h_batch.iter_mut().zip(h_mlp_batch.iter()) {
                        *h_val += mlp_val * res_mult;
                    }
                } else {
                    for (h_val, &mlp_val) in h_batch.iter_mut().zip(h_mlp_batch.iter()) {
                        *h_val += mlp_val;
                    }
                }
            }

            for h_tok in h_batch.chunks_exact_mut(hidden_dim) {
                Self::apply_t1_guard_bound(h_tok, &self.clip_guard_counter, self.hidden_clip);
            }
        }

        self.norm.forward_batch(h_batch, num_tokens, h_norm_batch);
        if let Some(last_tok_h) =
            h_batch.get((num_tokens - 1) * hidden_dim..num_tokens * hidden_dim)
        {
            last_hidden.copy_from_slice(last_tok_h);
            if num_tokens > 1 {
                h_batch.copy_within((num_tokens - 1) * hidden_dim..num_tokens * hidden_dim, 0);
            }
        }
        Ok(())
    }

    /// Prepare Gemma-4 per-layer embeddings (`ple_proj`) for a micro-batch of `tokens` and initial `h_batch`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if token embedding gather or scratch slicing fails.
    pub fn prepare_gemma4_ple_batch(
        &self,
        tokens: &[u32],
        num_tokens: usize,
        h_batch: &[f32],
        ple_tok: &mut Vec<f32>,
        ple_proj: &mut Vec<f32>,
    ) -> flm_common::Result<Option<usize>> {
        let Some(ext) = self.gemma4_ext.as_deref() else {
            return Ok(None);
        };
        let Some(ref ple) = ext.per_layer_embed else {
            return Ok(None);
        };
        if tokens.len() != num_tokens {
            return Ok(None);
        }
        let hidden_dim = self.config.hidden_size;
        let num_layers = self.layers.len();
        let ple_dim = ple.ple_dim;
        let total_ple_dim = num_layers * ple_dim;
        let total_ple_elems = num_tokens * total_ple_dim;
        if ple_tok.len() < total_ple_elems {
            ple_tok.resize(total_ple_elems, 0.0);
        }
        if ple_proj.len() < total_ple_elems {
            ple_proj.resize(total_ple_elems, 0.0);
        }
        let ple_tok_slice = scratch_slice(ple_tok, total_ple_elems, SCRATCH_PLE_TOK)?;
        let ple_proj_slice = scratch_slice(ple_proj, total_ple_elems, SCRATCH_PLE_PROJ)?;
        let gemma4_ple_ids: Vec<u32> = tokens
            .iter()
            .map(|&tok| match tok {
                // Gemma-4 replaces multimodal placeholder IDs (`<|image|>`, `<|audio|>`,
                // `<|video|>`) with `pad_token_id` (`0`) before `embed_tokens_per_layer`
                // lookup (`modeling_gemma4.py` lines 2382-2390).
                258_880 | 258_881 | 258_884 => 0,
                other => other,
            })
            .collect();
        ple.embed_tokens_per_layer
            .embed_gather(&gemma4_ple_ids, None, ple_tok_slice)?;
        let ple_dim_u16 = u16::try_from(ple_dim).map_err(|e| {
            flm_common::Error::Config(format!("Gemma-4 ple_dim {ple_dim} exceeds u16::MAX: {e}"))
        })?;
        let ple_tok_scale = f32::from(ple_dim_u16).sqrt();
        for val in ple_tok_slice.iter_mut() {
            *val *= ple_tok_scale;
        }
        ple.per_layer_model_projection
            .forward_batch(h_batch, num_tokens, ple_proj_slice);
        let hidden_u16 = u16::try_from(hidden_dim).map_err(|e| {
            flm_common::Error::Config(format!(
                "Gemma-4 hidden_size {hidden_dim} exceeds u16::MAX: {e}"
            ))
        })?;
        let inv_hidden_sqrt = 1.0 / f32::from(hidden_u16).sqrt();
        for val in ple_proj_slice.iter_mut() {
            *val *= inv_hidden_sqrt;
        }
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
        for (proj_chunk, tok_chunk) in ple_proj_slice
            .chunks_exact_mut(ple_dim)
            .zip(ple_tok_slice.chunks_exact(ple_dim))
        {
            ple.per_layer_projection_norm.forward_inplace(proj_chunk);
            for (p, &t) in proj_chunk.iter_mut().zip(tok_chunk.iter()) {
                *p = (*p + t) * inv_sqrt_2;
            }
        }
        Ok(Some(ple_dim))
    }
}

pub(super) fn resample_rgb_canvas(
    src: &[f32],
    sw: usize,
    sh: usize,
    target_w: usize,
    target_h: usize,
) -> Vec<f32> {
    if sw == target_w && sh == target_h && src.len() == target_w * target_h * RGB_CHANNELS {
        return src.to_vec();
    }
    let mut dst = vec![0.0_f32; target_w * target_h * RGB_CHANNELS];
    if sw == 0 || sh == 0 || src.is_empty() {
        return dst;
    }
    for y in 0..target_h {
        let Some(sy) = (y * sh).checked_div(target_h.max(1)) else {
            continue;
        };
        for x in 0..target_w {
            let Some(sx) = (x * sw).checked_div(target_w.max(1)) else {
                continue;
            };
            let src_idx = (sy * sw + sx) * RGB_CHANNELS;
            let dst_idx = (y * target_w + x) * RGB_CHANNELS;
            if let (Some(s_px), Some(d_px)) = (
                src.get(src_idx..src_idx + RGB_CHANNELS),
                dst.get_mut(dst_idx..dst_idx + RGB_CHANNELS),
            ) {
                d_px.copy_from_slice(s_px);
            }
        }
    }
    dst
}

pub(super) fn extract_rgb_canvas_from_bytes(
    raw_bytes: &[u8],
    target_w: usize,
    target_h: usize,
) -> flm_common::Result<Vec<f32>> {
    if raw_bytes.is_empty() || target_w == 0 || target_h == 0 {
        return Err(flm_common::Error::Header(
            "empty image payload or zero target canvas dimensions".to_owned(),
        ));
    }
    let decoded = flm_ops::image::decode_image_rgb8(raw_bytes)?;
    let rgb_f32: Vec<f32> = decoded
        .data
        .iter()
        .map(|&b| (f32::from(b) * PIXEL_U8_NORM_SCALE) * 2.0 - 1.0)
        .collect();
    Ok(resample_rgb_canvas(
        &rgb_f32,
        decoded.width as usize,
        decoded.height as usize,
        target_w,
        target_h,
    ))
}

pub(super) fn decode_pcm_f32_from_audio_bytes(
    raw_bytes: &[u8],
    target_audio_tokens: usize,
) -> flm_common::Result<Vec<f32>> {
    let required_mel_frames = target_audio_tokens
        .saturating_mul(AUDIO_CONV2_STRIDE)
        .max(1);
    let min_samples = (DEFAULT_AUDIO_WINDOW_SIZE
        + required_mel_frames
            .saturating_sub(1)
            .saturating_mul(DEFAULT_AUDIO_HOP_LENGTH))
    .max(MIN_PCM_SAMPLES_FOR_MEL);

    let samples = crate::modules::audio::decode_audio_to_16khz_mono_f32(raw_bytes)
        .map_err(|err| flm_common::Error::Config(format!("{ERR_AUDIO_MEL_PROCESS}: {err}")))?;
    if samples.len() < min_samples {
        return Err(flm_common::Error::InvalidArgument(format!(
            "InvalidInput: sub-window audio clip has {} samples, minimum required is {min_samples}",
            samples.len()
        )));
    }
    Ok(samples)
}

pub(super) fn encode_rgb_with_generic_vision_tower(
    tower: &crate::vision::projector_registry::GenericVisionTower,
    registry: Option<&KernelRegistry>,
    padded_rgb: &[f32],
    (pw, ph): (usize, usize),
    (grid_h, grid_w): (usize, usize),
    out_hidden_size: usize,
) -> flm_common::Result<Vec<f32>> {
    let spec = tower.spec();
    let patch_size = spec.config.patch_size.max(1);
    let scale = spec.spatial_merge_factor().max(1);
    let raw_grid_h = grid_h.saturating_mul(scale);
    let raw_grid_w = grid_w.saturating_mul(scale);
    let raw_w = raw_grid_w.saturating_mul(patch_size);
    let raw_h = raw_grid_h.saturating_mul(patch_size);
    let exact_rgb = resample_rgb_canvas(padded_rgb, pw, ph, raw_w, raw_h);

    let num_patches = raw_grid_h.saturating_mul(raw_grid_w);
    let patch_dim = spec.patch_embedding.patch_dim();
    let rgb_patch_dim = (patch_size * patch_size * RGB_CHANNELS).max(1);
    let patch_row_len = patch_size * RGB_CHANNELS;
    let mut patches = vec![0.0_f32; num_patches.saturating_mul(patch_dim)];
    let mut single_patch = vec![0.0_f32; rgb_patch_dim];

    for py in 0..raw_grid_h {
        for px in 0..raw_grid_w {
            let p_idx = py * raw_grid_w + px;
            for y_in in 0..patch_size {
                let img_y = py * patch_size + y_in;
                let src_off = (img_y * raw_w + px * patch_size) * RGB_CHANNELS;
                let dst_off = y_in * patch_row_len;
                let dst_row = single_patch
                    .get_mut(dst_off..dst_off + patch_row_len)
                    .ok_or_else(|| {
                        flm_common::Error::InvalidShape("single_patch row OOB".to_owned())
                    })?;
                let src_row = exact_rgb
                    .get(src_off..src_off + patch_row_len)
                    .ok_or_else(|| {
                        flm_common::Error::InvalidShape("exact_rgb row OOB".to_owned())
                    })?;
                dst_row.copy_from_slice(src_row);
            }
            let dst_patch = patches
                .get_mut(p_idx * patch_dim..(p_idx + 1) * patch_dim)
                .ok_or_else(|| flm_common::Error::InvalidShape("patches slice OOB".to_owned()))?;
            for (i, slot) in dst_patch.iter_mut().enumerate() {
                let val = *single_patch.get(i % rgb_patch_dim).ok_or_else(|| {
                    flm_common::Error::InvalidShape("single_patch index OOB".to_owned())
                })?;
                *slot = val;
            }
        }
    }

    let merged = match registry {
        Some(reg) => tower
            .forward_gpu(reg, &patches, raw_grid_h, raw_grid_w)
            .map_err(|e| flm_common::Error::Config(format!("{ERR_VISION_PROJECT}: {e}")))?,
        None => tower
            .forward_cpu(&patches, raw_grid_h, raw_grid_w)
            .map_err(|e| flm_common::Error::Config(format!("{ERR_VISION_PROJECT}: {e}")))?,
    };
    let merged_tokens = merged.len().div_euclid(out_hidden_size.max(1));
    let target_tokens = grid_h.saturating_mul(grid_w);
    Ok(align_temporal_embeddings(
        &merged,
        merged_tokens,
        target_tokens,
        out_hidden_size,
    ))
}

pub(super) fn align_temporal_embeddings(
    encoded: &[f32],
    out_tokens: usize,
    target_tokens: usize,
    hidden_size: usize,
) -> Vec<f32> {
    if out_tokens == target_tokens && encoded.len() == target_tokens * hidden_size {
        return encoded.to_vec();
    }
    let mut aligned = vec![0.0_f32; target_tokens * hidden_size];
    if out_tokens == 0 || encoded.len() < hidden_size {
        return aligned;
    }
    for t in 0..target_tokens {
        let Some(src_t) = (t * out_tokens).checked_div(target_tokens.max(1)) else {
            continue;
        };
        let src_start = src_t.min(out_tokens - 1) * hidden_size;
        let dst_start = t * hidden_size;
        if let (Some(src_row), Some(dst_row)) = (
            encoded.get(src_start..src_start + hidden_size),
            aligned.get_mut(dst_start..dst_start + hidden_size),
        ) {
            dst_row.copy_from_slice(src_row);
        }
    }
    aligned
}

/// Computes timestamp-scaled `M-RoPE` temporal position IDs `pos_t = round(timestamp_ms / time_quant_ms)`
/// for paired `temporal_patch_size = 2` video tubelets (`L115.B.4`).
#[must_use]
pub fn compute_video_mrope_temporal_positions(
    timestamps_ms: &[u64],
    time_quant_ms: u64,
) -> Vec<u32> {
    let q = time_quant_ms.max(1);
    timestamps_ms
        .chunks(VIDEO_POOL_FACTOR_2X2)
        .map(|pair| {
            let avg_ms = match pair {
                [a, b, ..] => u64::midpoint(*a, *b),
                [a] => *a,
                [] => 0,
            };
            let pos = avg_ms.saturating_add(q.div_euclid(2)).div_euclid(q);
            match u32::try_from(pos) {
                Ok(v) => v,
                Err(err) => {
                    tracing::warn!(error = %err, "video M-RoPE position overflowed u32");
                    u32::MAX
                }
            }
        })
        .collect()
}

struct CpuLayerAttentionBatch<'a> {
    layer: &'a DecoderLayer,
    layer_idx: usize,
    layer_ext: Option<&'a Gemma4LayerExt>,
    arch_ext: Option<&'a ArchRuntimeExt>,
    layers: &'a mut [LayerState],
    h_norm_batch: &'a [f32],
    num_tokens: usize,
    tree_mask: Option<&'a [bool]>,
    mrope_spec: Option<(&'a [[u32; 3]], [u32; 3])>,
    h_attn_batch: &'a mut [f32],
}

fn forward_cpu_layer_attention(batch: CpuLayerAttentionBatch<'_>) -> flm_common::Result<()> {
    let CpuLayerAttentionBatch {
        layer,
        layer_idx,
        layer_ext,
        arch_ext,
        layers,
        h_norm_batch,
        num_tokens,
        tree_mask,
        mrope_spec,
        h_attn_batch,
    } = batch;
    if let Some(mask) = tree_mask {
        return crate::model::tree_masked::forward_cpu_layer_attention_tree_masked(
            crate::model::tree_masked::TreeMaskedAttentionParams {
                layer,
                layer_idx,
                layer_ext,
                layers,
                h_norm_batch,
                num_tokens,
                tree_mask: mask,
                h_attn_batch,
            },
        );
    }
    if let Some(src_idx) = layer_ext.and_then(|le| le.kv_shared_from) {
        let Some(LayerState::Gqa(shared_cache)) = layers.get(src_idx) else {
            let msg =
                format!("layer {layer_idx}: shared KV source layer {src_idx} is not a GQA state");
            return Err(flm_common::Error::Config(msg));
        };
        let AttentionModule::Gqa(gqa) = &layer.attention else {
            let msg =
                format!("layer {layer_idx}: shared KV layer must have a GQA attention module");
            return Err(flm_common::Error::Config(msg));
        };
        match mrope_spec {
            Some(mrope) => gqa.forward_batch_shared_kv_mrope(
                h_norm_batch,
                num_tokens,
                mrope,
                shared_cache,
                h_attn_batch,
            ),
            None => {
                gqa.forward_batch_shared_kv(h_norm_batch, num_tokens, shared_cache, h_attn_batch)
            }
        }
    } else {
        let Some(layer_state) = layers.get_mut(layer_idx) else {
            let msg = format!("layer {layer_idx}: missing execution state");
            return Err(flm_common::Error::Config(msg));
        };
        if let Some(short_conv) = arch_ext
            .and_then(|e| e.short_conv_layers.get(layer_idx))
            .and_then(Option::as_ref)
        {
            let LayerState::Mamba2(mamba) = layer_state else {
                return Err(flm_common::Error::Config(format!(
                    "layer {layer_idx}: LFM3 short-conv requires LayerState::Mamba2 conv_state"
                )));
            };
            short_conv.ensure_conv_state(&mut mamba.conv_state);
            let d = h_norm_batch.len().div_euclid(num_tokens.max(1));
            for (in_row, out_row) in h_norm_batch
                .chunks_exact(d)
                .zip(h_attn_batch.chunks_exact_mut(d))
            {
                short_conv.step_token(in_row, &mut mamba.conv_state, out_row)?;
            }
            return Ok(());
        }
        if let Some(custom_rope) = arch_ext
            .and_then(|e| e.custom_gqa_ropes.get(layer_idx))
            .and_then(Option::as_ref)
            && let (AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) =
                (&layer.attention, &mut *layer_state)
        {
            return forward_gqa_batch_custom_rope(
                gqa,
                custom_rope,
                h_norm_batch,
                num_tokens,
                cache,
                h_attn_batch,
            );
        }
        match (&layer.attention, layer_state) {
            (AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) => match mrope_spec {
                Some(mrope) => {
                    gqa.forward_batch_mrope(h_norm_batch, num_tokens, mrope, cache, h_attn_batch)
                }
                None => gqa.forward_batch(h_norm_batch, num_tokens, cache, h_attn_batch),
            },
            (AttentionModule::Mla(mla), LayerState::Mla(cache)) => {
                if let Some(mrope) = mrope_spec {
                    mla.forward_batch_mrope(h_norm_batch, num_tokens, mrope, cache, h_attn_batch)
                } else {
                    mla.forward_batch(h_norm_batch, num_tokens, cache, h_attn_batch);
                    Ok(())
                }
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
                kda.forward_batch(
                    h_norm_batch,
                    num_tokens,
                    (conv_q, conv_k, conv_v),
                    ssm,
                    h_attn_batch,
                );
                Ok(())
            }
            (AttentionModule::Mamba2(weights), LayerState::Mamba2(mamba)) => {
                mamba.ensure_layer_weights(weights);
                crate::modules::RecurrentLayerState::step_chunk(
                    mamba.as_mut(),
                    h_norm_batch,
                    num_tokens,
                    h_attn_batch,
                )
            }
            (AttentionModule::Rwkv7(weights), LayerState::Rwkv7(rwkv)) => {
                rwkv.ensure_layer_weights(weights);
                crate::modules::RecurrentLayerState::step_chunk(
                    rwkv.as_mut(),
                    h_norm_batch,
                    num_tokens,
                    h_attn_batch,
                )
            }
            _ => {
                let msg =
                    format!("layer {layer_idx}: attention module and execution state disagree");
                tracing::error!(layer_idx, "{msg}");
                Err(flm_common::Error::Config(msg))
            }
        }
    }
}

pub(crate) struct Gemma4PleBatchContext<'a> {
    pub(crate) layer_idx: usize,
    pub(crate) num_layers: usize,
    pub(crate) num_tokens: usize,
    pub(crate) ple_dim_opt: Option<usize>,
    pub(crate) ple_proj: &'a [f32],
    pub(crate) ple_gate: &'a mut Vec<f32>,
    pub(crate) h_mlp_batch: &'a mut [f32],
    pub(crate) h_batch: &'a mut [f32],
}

fn forward_gemma4_ple_epilogue_cpu(
    le: &Gemma4LayerExt,
    ctx: Gemma4PleBatchContext<'_>,
) -> flm_common::Result<()> {
    let Gemma4PleBatchContext {
        layer_idx,
        num_layers,
        num_tokens,
        ple_dim_opt,
        ple_proj,
        ple_gate,
        h_mlp_batch,
        h_batch,
    } = ctx;
    if let (Some(gate_proj), Some(ple_layer_proj), Some(post_ple_norm), Some(ple_dim)) = (
        &le.per_layer_input_gate,
        &le.per_layer_projection,
        &le.post_per_layer_input_norm,
        ple_dim_opt,
    ) {
        let gate_elems = num_tokens * ple_dim;
        if ple_gate.len() < gate_elems {
            ple_gate.resize(gate_elems, 0.0);
        }
        let gate_buf = scratch_slice(ple_gate, gate_elems, SCRATCH_PLE_GATE)?;
        gate_proj.forward_batch(h_batch, num_tokens, gate_buf);
        let total_ple_dim = num_layers * ple_dim;
        for tok_idx in 0..num_tokens {
            let Some(gate_tok) = gate_buf.get_mut(tok_idx * ple_dim..(tok_idx + 1) * ple_dim)
            else {
                continue;
            };
            let ple_offset = tok_idx * total_ple_dim + layer_idx * ple_dim;
            let Some(ple_tok_row) = ple_proj.get(ple_offset..ple_offset + ple_dim) else {
                continue;
            };
            flm_ops::kernels::elementwise::geglu_inplace_cpu(gate_tok, ple_tok_row);
        }
        ple_layer_proj.forward_batch(gate_buf, num_tokens, h_mlp_batch);
        post_ple_norm.forward_batch_inplace(h_mlp_batch, num_tokens);
        for (h_val, &ple_val) in h_batch.iter_mut().zip(h_mlp_batch.iter()) {
            *h_val += ple_val;
        }
    }
    if let Some(scalar) = le.layer_scalar {
        for val in h_batch.iter_mut() {
            *val *= scalar;
        }
    }
    Ok(())
}

fn add_optional_bias_inplace(
    dst: &mut [f32],
    bias: Option<&[f32]>,
    label: &str,
) -> flm_common::Result<()> {
    let Some(b) = bias else {
        return Ok(());
    };
    if dst.len() != b.len() {
        return Err(flm_common::Error::InvalidShape(format!(
            "{label} bias len {} != dst len {}",
            b.len(),
            dst.len()
        )));
    }
    for (v, &bv) in dst.iter_mut().zip(b.iter()) {
        *v += bv;
    }
    Ok(())
}

fn forward_gqa_batch_custom_rope(
    gqa: &GqaAttention,
    custom_rope: &CustomLayerRope,
    h_norm_batch: &[f32],
    num_tokens: usize,
    cache: &mut GqaKvCache,
    h_attn_batch: &mut [f32],
) -> flm_common::Result<()> {
    cache.ensure_geometry(gqa.num_kv_heads, gqa.head_dim);
    let hidden = h_norm_batch.len().div_euclid(num_tokens.max(1));
    let q_dim = gqa.num_heads.saturating_mul(gqa.head_dim);
    let kv_dim = gqa.num_kv_heads.saturating_mul(gqa.head_dim);
    let q_proj_dim = if gqa.attn_output_gate {
        q_dim.saturating_mul(2)
    } else {
        q_dim
    };
    let nh_u32 = u32::try_from(gqa.num_heads)
        .map_err(|err| flm_common::Error::InvalidShape(format!("GQA num_heads overflow: {err}")))?;
    let nkv_u32 = u32::try_from(gqa.num_kv_heads).map_err(|err| {
        flm_common::Error::InvalidShape(format!("GQA num_kv_heads overflow: {err}"))
    })?;
    let hd_u32 = u32::try_from(gqa.head_dim)
        .map_err(|err| flm_common::Error::InvalidShape(format!("GQA head_dim overflow: {err}")))?;
    let sw_u32 = u32::try_from(gqa.sliding_window).map_err(|err| {
        flm_common::Error::InvalidShape(format!("GQA sliding_window overflow: {err}"))
    })?;
    let table = RopeTable {
        inv_freq: custom_rope.inv_freqs.as_slice(),
        attention_scaling: custom_rope.attention_scaling,
    };

    let mut q_raw = vec![0.0_f32; q_proj_dim];
    let mut k = vec![0.0_f32; kv_dim];
    let mut v = vec![0.0_f32; kv_dim];
    let mut attn_out = vec![0.0_f32; q_dim];

    for (x, out) in h_norm_batch
        .chunks_exact(hidden)
        .zip(h_attn_batch.chunks_exact_mut(hidden))
    {
        let pos = cache.len();
        gqa.q_proj.forward(x, &mut q_raw);
        gqa.k_proj.forward(x, &mut k);
        gqa.v_proj.forward(x, &mut v);
        add_optional_bias_inplace(&mut q_raw, gqa.q_bias.as_deref(), "q_proj")?;
        add_optional_bias_inplace(&mut k, gqa.k_bias.as_deref(), "k_proj")?;
        add_optional_bias_inplace(&mut v, gqa.v_bias.as_deref(), "v_proj")?;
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
        if gqa.rope_mode == flm_common::GqaRopeMode::Rotary && !table.inv_freq.is_empty() {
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
        let seq_u32 = u32::try_from(cache.stored_tokens()).map_err(|err| {
            flm_common::Error::InvalidShape(format!("GQA seq_len overflow: {err}"))
        })?;
        let params = GqaParams {
            seq_len: seq_u32,
            num_heads: nh_u32,
            num_kv_heads: nkv_u32,
            head_dim: hd_u32,
            scale: gqa.scale,
            softcap: gqa.softcap,
            sliding_window: sw_u32,
        };
        gqa_decode_rows_cpu_with_sinks(
            q,
            KvRows::F32(&k_all),
            KvRows::F32(&v_all),
            &params,
            gqa.attn_sinks.as_deref(),
            &mut attn_out,
        )?;
        if gqa.attn_output_gate {
            for (ov, &gv) in attn_out.iter_mut().zip(gate.iter()) {
                *ov *= 1.0_f32 / (1.0_f32 + (-gv).exp());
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
        add_optional_bias_inplace(out, gqa.o_bias.as_deref(), "o_proj")?;
    }
    Ok(())
}
