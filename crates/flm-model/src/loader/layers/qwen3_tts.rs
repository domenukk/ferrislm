//! `Qwen/Qwen3-TTS-12Hz` (`model_type = "qwen3_tts"`) 15-codebook acoustic `code_predictor`
//! checkpoint loader and autoregressive RVQ frame predictor (`Track L208.C`).

use std::sync::Arc;

use flm_common::{Error, ModelSpec, NormKind, Result, RopeStyle, spec::FULL_ROTARY_FACTOR};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use super::{
    super::tensors::{load_quant_linear_with_context, load_rmsnorm_with_kind, load_tensor_as_f32},
    maybe_repack_resident_quant_linear,
};
use crate::modules::{
    dense_mlp::DenseMlp,
    gqa::{GqaAttention, GqaConfig, GqaKvCache, GqaProjections},
    linear::QuantLinear,
    norm::RmsNorm,
};

const ZERO_F32: f32 = 0.0;
const PREFIX_CP_LAYERS: &str = "talker.code_predictor.model.layers.";
const TENSOR_CP_NORM: &str = "talker.code_predictor.model.norm.weight";
const TENSOR_CP_PROJ_W: &str = "talker.code_predictor.small_to_mtp_projection.weight";
const TENSOR_CP_PROJ_B: &str = "talker.code_predictor.small_to_mtp_projection.bias";
const TENSOR_TALKER_CODEC_EMBED: &str = "talker.model.codec_embedding.weight";
const TENSOR_TALKER_EMBED_ALT: &str = "talker.model.embed_tokens.weight";

/// Single Qwen3-style decoder block inside `talker.code_predictor`.
#[derive(Debug, Clone)]
pub struct CodePredictorLayer {
    /// Pre-attention `RMSNorm`.
    pub input_layernorm: RmsNorm,
    /// Grouped-query attention with QK `RMSNorm`.
    pub attn: GqaAttention,
    /// Pre-MLP `RMSNorm`.
    pub post_attention_layernorm: RmsNorm,
    /// `SwiGLU` dense MLP.
    pub mlp: DenseMlp,
}

/// Loaded `Qwen3-TTS` 15-codebook acoustic `code_predictor` predicting a complete RVQ frame
/// (`[semantic_code_0, acoustic_1, ..., acoustic_{G-1}]`) from `(talker_hidden, semantic_code_0)`.
#[derive(Debug, Clone)]
pub struct Qwen3TtsCodePredictor {
    /// Total RVQ codebook groups (`num_code_groups`, e.g. `16`).
    pub num_code_groups: usize,
    /// Talker hidden dimension (`talker_config.hidden_size`).
    pub talker_hidden_size: usize,
    /// Code predictor hidden dimension (`code_predictor_config.hidden_size`).
    pub hidden_size: usize,
    /// Acoustic codebook vocabulary size per head (`code_predictor_config.vocab_size`, e.g. `2048`).
    pub vocab_size: usize,
    /// Talker semantic codec embedding table (`[codec_vocab, talker_hidden]`) for step 1 conditioning.
    pub talker_codec_embed: Vec<f32>,
    /// Semantic vocabulary size (`talker_codec_embed.len() / talker_hidden_size`).
    pub talker_codec_vocab: usize,
    /// Optional projection from `talker_hidden_size` to `hidden_size` (`1.7B` tier).
    pub input_proj_weight: Option<Vec<f32>>,
    /// Optional projection bias (`[hidden_size]`).
    pub input_proj_bias: Option<Vec<f32>>,
    /// Per-codebook acoustic embedding row width (`talker_hidden_size` on `1.7B`, `hidden_size` on `0.6B`).
    pub codec_embed_dim: usize,
    /// Per-codebook acoustic embeddings (`0..num_code_groups-1`, each `[vocab_size * codec_embed_dim]`).
    pub codec_embeddings: Vec<Vec<f32>>,
    /// Transformer layers (`0..code_predictor_layers`).
    pub layers: Vec<CodePredictorLayer>,
    /// Final `RMSNorm` (`talker.code_predictor.model.norm.weight`).
    pub norm: RmsNorm,
    /// Per-codebook output heads (`talker.code_predictor.lm_head.{0..num_code_groups-1}`).
    pub lm_heads: Vec<QuantLinear>,
}

impl Qwen3TtsCodePredictor {
    fn project_talker_vec(&self, vec: &[f32]) -> Result<Vec<f32>> {
        if vec.len() != self.talker_hidden_size {
            return Err(Error::InvalidShape(format!(
                "Qwen3TtsCodePredictor expected talker_hidden len {}, got {}",
                self.talker_hidden_size,
                vec.len()
            )));
        }
        let Some(ref proj_w) = self.input_proj_weight else {
            if self.talker_hidden_size != self.hidden_size {
                return Err(Error::InvalidShape(format!(
                    "Qwen3TtsCodePredictor missing small_to_mtp_projection for talker_hidden={} -> hidden={}",
                    self.talker_hidden_size, self.hidden_size
                )));
            }
            return Ok(vec.to_vec());
        };
        let mut out = vec![ZERO_F32; self.hidden_size];
        for (row_idx, (dst, w_row)) in out
            .iter_mut()
            .zip(proj_w.chunks_exact(self.talker_hidden_size))
            .enumerate()
        {
            let mut acc = flm_simd::dot_f32(w_row, vec);
            if let Some(ref b) = self.input_proj_bias {
                let bv = *b.get(row_idx).ok_or_else(|| {
                    Error::InvalidShape("Qwen3TtsCodePredictor proj bias OOB".to_owned())
                })?;
                acc += bv;
            }
            *dst = acc;
        }
        Ok(out)
    }

    fn step_hidden(
        &self,
        input: &[f32],
        pos: usize,
        caches: &mut [GqaKvCache],
        out_normed: &mut [f32],
    ) -> Result<()> {
        let d = self.hidden_size;
        let mut h = input.to_vec();
        let mut h_norm = vec![ZERO_F32; d];
        let mut h_attn = vec![ZERO_F32; d];
        let mut h_mlp = vec![ZERO_F32; d];
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            layer.input_layernorm.forward(&h, &mut h_norm);
            layer.attn.try_forward(&h_norm, pos, cache, &mut h_attn)?;
            for (hv, &av) in h.iter_mut().zip(h_attn.iter()) {
                *hv += av;
            }
            layer.post_attention_layernorm.forward(&h, &mut h_norm);
            layer.mlp.try_forward_batch(&h_norm, 1, &mut h_mlp)?;
            for (hv, &mv) in h.iter_mut().zip(h_mlp.iter()) {
                *hv += mv;
            }
        }
        self.norm.forward(&h, out_normed);
        Ok(())
    }

    /// Predict a complete RVQ frame of length `num_code_groups` (`[semantic_code_0, c_1, ..., c_{G-1}]`)
    /// from the talker's final hidden state and semantic code 0, returning `(frame_codes, all_acoustic_logits)`.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid hidden length, out-of-range `semantic_code_0`, or projection failure.
    pub fn predict_rvq_frame(
        &self,
        talker_hidden: &[f32],
        semantic_code_0: u32,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
        let num_acoustic = self.num_code_groups.saturating_sub(1);
        if self.lm_heads.len() != num_acoustic || self.codec_embeddings.len() != num_acoustic {
            return Err(Error::Config(format!(
                "Qwen3TtsCodePredictor expects {num_acoustic} acoustic heads/embeddings, got ({}, {})",
                self.lm_heads.len(),
                self.codec_embeddings.len()
            )));
        }
        let sem_idx = usize::try_from(semantic_code_0)
            .map_err(|e| Error::InvalidArgument(format!("semantic_code_0 overflow: {e}")))?;
        if sem_idx >= self.talker_codec_vocab {
            return Err(Error::InvalidArgument(format!(
                "semantic_code_0 ({sem_idx}) >= talker_codec_vocab ({})",
                self.talker_codec_vocab
            )));
        }

        let mut caches: Vec<GqaKvCache> = self
            .layers
            .iter()
            .map(|l| GqaKvCache::new(l.attn.num_kv_heads, l.attn.head_dim))
            .collect();
        let mut normed = vec![ZERO_F32; self.hidden_size];

        // Position 0: prime KV cache with talker hidden state.
        let step0_in = self.project_talker_vec(talker_hidden)?;
        self.step_hidden(&step0_in, 0, &mut caches, &mut normed)?;

        // Position 1: embed semantic code 0 via talker codec_embedding -> predict acoustic group 1 (`lm_heads[0]`).
        let sem_start = sem_idx.saturating_mul(self.talker_hidden_size);
        let sem_row = self
            .talker_codec_embed
            .get(sem_start..sem_start + self.talker_hidden_size)
            .ok_or_else(|| Error::InvalidShape("talker_codec_embed OOB".to_owned()))?;
        let mut cur_in = self.project_talker_vec(sem_row)?;

        let mut frame = Vec::with_capacity(self.num_code_groups);
        frame.push(semantic_code_0);
        let mut logits_per_head = Vec::with_capacity(num_acoustic);

        for (group_idx, head) in self.lm_heads.iter().enumerate() {
            let pos = group_idx + 1;
            self.step_hidden(&cur_in, pos, &mut caches, &mut normed)?;
            let mut logits = vec![ZERO_F32; self.vocab_size];
            head.forward(&normed, &mut logits);
            let (best_idx, _) = logits.iter().copied().enumerate().fold(
                (0usize, f32::NEG_INFINITY),
                |(bi, bv), (i, v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                },
            );
            let code = u32::try_from(best_idx)
                .map_err(|e| Error::InvalidShape(format!("acoustic code overflow: {e}")))?;
            frame.push(code);
            logits_per_head.push(logits);

            if group_idx + 1 < num_acoustic {
                let emb_table = self.codec_embeddings.get(group_idx).ok_or_else(|| {
                    Error::InvalidShape(format!("codec_embeddings[{group_idx}] missing"))
                })?;
                let row_start = best_idx.saturating_mul(self.codec_embed_dim);
                let emb_row = emb_table
                    .get(row_start..row_start + self.codec_embed_dim)
                    .ok_or_else(|| {
                        Error::InvalidShape(format!(
                            "codec_embeddings[{group_idx}] code {best_idx} OOB"
                        ))
                    })?;
                if self.codec_embed_dim == self.talker_hidden_size
                    && self.input_proj_weight.is_some()
                {
                    cur_in = self.project_talker_vec(emb_row)?;
                } else {
                    cur_in.copy_from_slice(emb_row);
                }
            }
        }
        Ok((frame, logits_per_head))
    }
}

fn load_code_predictor_layer(
    st: &Arc<SafeTensors>,
    tts: &flm_common::spec::Qwen3TtsExtensionSpec,
    layer_idx: usize,
    (quant_gs, eps): (usize, f32),
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<CodePredictorLayer> {
    let cp_h = tts.code_predictor_hidden_size;
    let cp_inter = tts.code_predictor_intermediate_size;
    let q_dim = tts
        .code_predictor_num_heads
        .saturating_mul(tts.code_predictor_head_dim);
    let kv_dim = tts
        .code_predictor_num_kv_heads
        .saturating_mul(tts.code_predictor_head_dim);
    let lp = format!("{PREFIX_CP_LAYERS}{layer_idx}");
    let input_layernorm = load_rmsnorm_with_kind(
        st.as_ref(),
        &format!("{lp}.input_layernorm.weight"),
        cp_h,
        eps,
        NormKind::RmsNorm,
    )?;
    let post_attention_layernorm = load_rmsnorm_with_kind(
        st.as_ref(),
        &format!("{lp}.post_attention_layernorm.weight"),
        cp_h,
        eps,
        NormKind::RmsNorm,
    )?;
    let q_proj = load_quant_linear_with_context(
        st,
        &format!("{lp}.self_attn.q_proj"),
        cp_h,
        q_dim,
        quant_gs,
        context,
    )?;
    let k_proj = load_quant_linear_with_context(
        st,
        &format!("{lp}.self_attn.k_proj"),
        cp_h,
        kv_dim,
        quant_gs,
        context,
    )?;
    let v_proj = load_quant_linear_with_context(
        st,
        &format!("{lp}.self_attn.v_proj"),
        cp_h,
        kv_dim,
        quant_gs,
        context,
    )?;
    let o_proj = load_quant_linear_with_context(
        st,
        &format!("{lp}.self_attn.o_proj"),
        q_dim,
        cp_h,
        quant_gs,
        context,
    )?;
    let q_norm_key = format!("{lp}.self_attn.q_norm.weight");
    let k_norm_key = format!("{lp}.self_attn.k_norm.weight");
    let q_norm = if st.desc(&q_norm_key).is_some() {
        Some(load_rmsnorm_with_kind(
            st.as_ref(),
            &q_norm_key,
            tts.code_predictor_head_dim,
            eps,
            NormKind::RmsNorm,
        )?)
    } else {
        None
    };
    let k_norm = if st.desc(&k_norm_key).is_some() {
        Some(load_rmsnorm_with_kind(
            st.as_ref(),
            &k_norm_key,
            tts.code_predictor_head_dim,
            eps,
            NormKind::RmsNorm,
        )?)
    } else {
        None
    };
    let gqa_cfg = GqaConfig {
        num_heads: tts.code_predictor_num_heads,
        num_kv_heads: tts.code_predictor_num_kv_heads,
        head_dim: tts.code_predictor_head_dim,
        softcap: ZERO_F32,
        sliding_window: 0,
        rope_theta: tts.code_predictor_rope_theta,
        rope_style: RopeStyle::Neox,
        attn_output_gate: false,
        partial_rotary_factor: FULL_ROTARY_FACTOR,
    };
    gqa_cfg.validate()?;
    let attn = GqaAttention::new(
        gqa_cfg,
        GqaProjections {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
        },
    );
    let gate_proj = load_quant_linear_with_context(
        st,
        &format!("{lp}.mlp.gate_proj"),
        cp_h,
        cp_inter,
        quant_gs,
        context,
    )?;
    let up_proj = load_quant_linear_with_context(
        st,
        &format!("{lp}.mlp.up_proj"),
        cp_h,
        cp_inter,
        quant_gs,
        context,
    )?;
    let down_proj = load_quant_linear_with_context(
        st,
        &format!("{lp}.mlp.down_proj"),
        cp_inter,
        cp_h,
        quant_gs,
        context,
    )?;
    Ok(CodePredictorLayer {
        input_layernorm,
        attn,
        post_attention_layernorm,
        mlp: DenseMlp::new(gate_proj, up_proj, down_proj),
    })
}

/// Load `talker.code_predictor.*` when `spec.quirks.qwen3_tts()` is present and checkpoint contains
/// `talker.code_predictor.model.norm.weight`.
///
/// # Errors
/// Returns [`Error`] if `code_predictor` is present in `st` but any required sub-tensor is missing or mis-shaped.
pub(crate) fn load_qwen3_tts_code_predictor_if_present(
    st: &Arc<SafeTensors>,
    spec: &ModelSpec,
    quant_gs: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<Option<Qwen3TtsCodePredictor>> {
    let Some(tts) = spec.quirks.qwen3_tts() else {
        return Ok(None);
    };
    if st.desc(TENSOR_CP_NORM).is_none() || tts.code_predictor_layers == 0 {
        return Ok(None);
    }
    let cp_h = tts.code_predictor_hidden_size;
    let cp_vocab = tts.code_predictor_vocab_size;
    let num_acoustic = tts.num_code_groups.saturating_sub(1);
    let eps = flm_common::sampling::f64_to_f32_lossy(tts.code_predictor_rms_norm_eps, 1e-6_f32);

    let talker_embed_key = if st.desc(TENSOR_TALKER_CODEC_EMBED).is_some() {
        TENSOR_TALKER_CODEC_EMBED
    } else {
        TENSOR_TALKER_EMBED_ALT
    };
    let talker_codec_embed = load_tensor_as_f32(st.as_ref(), talker_embed_key)?;
    let talker_h = spec.dims.hidden_size;
    if talker_h == 0 || !talker_codec_embed.len().is_multiple_of(talker_h) {
        return Err(Error::InvalidShape(format!(
            "Qwen3TtsCodePredictor '{talker_embed_key}' len {} not divisible by talker_hidden {talker_h}",
            talker_codec_embed.len()
        )));
    }
    let talker_codec_vocab = talker_codec_embed.len().div_euclid(talker_h);

    let input_proj_weight = if st.desc(TENSOR_CP_PROJ_W).is_some() {
        let w = load_tensor_as_f32(st.as_ref(), TENSOR_CP_PROJ_W)?;
        let expected = cp_h.saturating_mul(talker_h);
        if w.len() != expected {
            return Err(Error::InvalidShape(format!(
                "'{TENSOR_CP_PROJ_W}' len {} != expected {expected}",
                w.len()
            )));
        }
        Some(w)
    } else if talker_h != cp_h {
        return Err(Error::MissingTensor(TENSOR_CP_PROJ_W.to_owned()));
    } else {
        None
    };
    let input_proj_bias = if st.desc(TENSOR_CP_PROJ_B).is_some() {
        let b = load_tensor_as_f32(st.as_ref(), TENSOR_CP_PROJ_B)?;
        if b.len() != cp_h {
            return Err(Error::InvalidShape(format!(
                "'{TENSOR_CP_PROJ_B}' len {} != expected {cp_h}",
                b.len()
            )));
        }
        Some(b)
    } else {
        None
    };

    let mut codec_embeddings = Vec::with_capacity(num_acoustic);
    let mut lm_heads = Vec::with_capacity(num_acoustic);
    let expected_emb_cp = cp_vocab.saturating_mul(cp_h);
    let expected_emb_talker = cp_vocab.saturating_mul(talker_h);
    let mut codec_embed_dim: Option<usize> = None;
    for g in 0..num_acoustic {
        let emb_key = format!("talker.code_predictor.model.codec_embedding.{g}.weight");
        let emb = load_tensor_as_f32(st.as_ref(), &emb_key)?;
        let detected_dim = if emb.len() == expected_emb_talker
            && (input_proj_weight.is_some() || talker_h == cp_h)
        {
            talker_h
        } else if emb.len() == expected_emb_cp {
            cp_h
        } else {
            return Err(Error::InvalidShape(format!(
                "'{emb_key}' len {} matches neither [vocab={cp_vocab}, talker_h={talker_h}] ({expected_emb_talker}) nor [vocab={cp_vocab}, cp_h={cp_h}] ({expected_emb_cp})",
                emb.len()
            )));
        };
        if let Some(prev_dim) = codec_embed_dim {
            if prev_dim != detected_dim {
                return Err(Error::InvalidShape(format!(
                    "'{emb_key}' width {detected_dim} disagrees with earlier codec_embedding width {prev_dim}"
                )));
            }
        } else {
            codec_embed_dim = Some(detected_dim);
        }
        codec_embeddings.push(emb);

        let head_pfx = format!("talker.code_predictor.lm_head.{g}");
        let head = maybe_repack_resident_quant_linear(
            load_quant_linear_with_context(st, &head_pfx, cp_h, cp_vocab, quant_gs, context)?,
            context,
        )?;
        lm_heads.push(head);
    }
    let resolved_codec_embed_dim = codec_embed_dim.unwrap_or(cp_h);

    let mut layers = Vec::with_capacity(tts.code_predictor_layers);
    for l in 0..tts.code_predictor_layers {
        layers.push(load_code_predictor_layer(
            st,
            tts,
            l,
            (quant_gs, eps),
            context,
        )?);
    }

    let norm = load_rmsnorm_with_kind(st.as_ref(), TENSOR_CP_NORM, cp_h, eps, NormKind::RmsNorm)?;
    Ok(Some(Qwen3TtsCodePredictor {
        num_code_groups: tts.num_code_groups,
        talker_hidden_size: talker_h,
        hidden_size: cp_h,
        vocab_size: cp_vocab,
        talker_codec_embed,
        talker_codec_vocab,
        input_proj_weight,
        input_proj_bias,
        codec_embed_dim: resolved_codec_embed_dim,
        codec_embeddings,
        layers,
        norm,
        lm_heads,
    }))
}
