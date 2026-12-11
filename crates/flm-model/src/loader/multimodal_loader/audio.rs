//! Audio tower, stem convolution, and speech vocoder checkpoint loading (`L127.A.1`).

use std::sync::Arc;

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;

use super::{
    load_or_dequantize_2d_matrix, register_audio_tower_arc, require_linear_weight,
    try_load_linear_weight, try_load_optional_f32,
};
use crate::{
    loader::tensors::load_tensor_as_f32,
    modules::audio::{
        AudioConv1dLayer, AudioEncoder, AudioEncoderProjector, AudioTransformerLayer,
        MultiHeadAudioLayerConfig,
    },
};

const AUDIO_N_MELS: usize = 80;
const AUDIO_CONV_KERNEL: usize = 3;
const AUDIO_CONV_PADDING: usize = 1;
const AUDIO_CONV1_STRIDE: usize = 1;
const AUDIO_CONV2_STRIDE: usize = 2;
const TENSOR_AUDIO_OUTPUT_PROJ_WEIGHT: &str = "audio_tower.output_proj.weight";
const TENSOR_AUDIO_CONV0_WEIGHT: &str = "audio_tower.subsample_conv_projection.layer0.conv.weight";
const TENSOR_EMBED_AUDIO_PROJ_WEIGHT: &str = "embed_audio.embedding_projection.weight";

/// Full-dimension Conformer/Whisper Audio Tower loaded from `audio_tower.*` + `embed_audio.*` (`L127.A.1`).
#[derive(Debug, Clone)]
pub struct AudioTower {
    /// Full checkpoint audio encoder hidden width (`d_model`, e.g. `1024`).
    pub d_model: usize,
    /// Intermediate output projection width (`audio_proj_dim`, e.g. `1536`).
    pub audio_proj_dim: usize,
    /// Target LLM hidden dimension (`hidden_size`, e.g. `2560`).
    pub hidden_size: usize,
    /// First `Conv1d` subsampling stem (`80 -> conv1_out`).
    pub conv1: AudioConv1dLayer,
    /// Second `Conv1d` subsampling stem (`conv1_out -> d_model`, `stride = 2`).
    pub conv2: AudioConv1dLayer,
    /// Multi-layer Conformer / Transformer encoder layers (`audio_tower.layers.*`).
    pub layers: Vec<AudioTransformerLayer>,
    /// Output projection weights `[audio_proj_dim, d_model]`.
    pub output_proj_weight: Vec<f32>,
    /// Output projection bias `[audio_proj_dim]`.
    pub output_proj_bias: Vec<f32>,
    /// Audio-to-LLM embedding projection weights `[hidden_size, audio_proj_dim]`.
    pub embed_audio_weight: Vec<f32>,
}

impl AudioTower {
    /// Evaluates the full Audio Tower (`Conv1d -> Conv2d -> Conformer/Transformer Layers -> OutputProj -> EmbedAudio`) on CPU (`L127.A.1`).
    ///
    /// # Errors
    /// Returns [`Error`] if convolution or transformer layer shapes mismatch.
    pub fn forward_cpu(
        &self,
        mel_frames: &[f32],
        num_mel_frames: usize,
    ) -> Result<(Vec<f32>, usize)> {
        let (h1, f1) = self
            .conv1
            .forward(mel_frames, num_mel_frames)
            .map_err(|e| Error::Config(format!("AudioTower conv1 failed: {e}")))?;
        let (mut h2, f2) = self
            .conv2
            .forward(&h1, f1)
            .map_err(|e| Error::Config(format!("AudioTower conv2 failed: {e}")))?;
        for layer in &self.layers {
            h2 = layer
                .forward(&h2, f2)
                .map_err(|e| Error::Config(format!("AudioTower layer failed: {e}")))?;
        }

        let mut mid = vec![0.0_f32; f2 * self.audio_proj_dim];
        for (h_row, mid_row) in h2
            .chunks_exact(self.d_model)
            .zip(mid.chunks_exact_mut(self.audio_proj_dim))
        {
            for (p, dst) in mid_row.iter_mut().enumerate() {
                let op_row = self
                    .output_proj_weight
                    .get(p * self.d_model..(p + 1) * self.d_model)
                    .unwrap_or(&[]);
                let mut sum = self.output_proj_bias.get(p).copied().unwrap_or(0.0);
                for (&w, &x) in op_row.iter().zip(h_row.iter()) {
                    sum += w * x;
                }
                *dst = sum;
            }
        }

        let mut out = vec![0.0_f32; f2 * self.hidden_size];
        for (mid_row, out_row) in mid
            .chunks_exact(self.audio_proj_dim)
            .zip(out.chunks_exact_mut(self.hidden_size))
        {
            for (h_idx, dst) in out_row.iter_mut().enumerate() {
                let ea_row = self
                    .embed_audio_weight
                    .get(h_idx * self.audio_proj_dim..(h_idx + 1) * self.audio_proj_dim)
                    .unwrap_or(&[]);
                let mut sum = 0.0_f32;
                for (&w, &m) in ea_row.iter().zip(mid_row.iter()) {
                    sum += w * m;
                }
                *dst = sum;
            }
        }
        Ok((out, f2))
    }
}

fn load_audio_transformer_layers_from_safetensors(
    st: &SafeTensors,
    d_model: usize,
) -> Result<Vec<AudioTransformerLayer>> {
    let block_len = d_model * d_model;
    let mut layers = Vec::new();
    for l in 0..usize::MAX {
        let prefix = format!("audio_tower.layers.{l}");
        let Some(q_proj) =
            try_load_linear_weight(st, &format!("{prefix}.self_attn.q_proj"), block_len)
        else {
            break;
        };
        let k_proj = require_linear_weight(st, &[format!("{prefix}.self_attn.k_proj")], block_len)?;
        let v_proj = require_linear_weight(st, &[format!("{prefix}.self_attn.v_proj")], block_len)?;
        let o_proj = require_linear_weight(
            st,
            &[
                format!("{prefix}.self_attn.post"),
                format!("{prefix}.self_attn.o_proj"),
            ],
            block_len,
        )?;
        let ffn_weights = require_linear_weight(
            st,
            &[
                format!("{prefix}.feed_forward1.ffw_layer_1"),
                format!("{prefix}.lconv1d.linear_end"),
            ],
            block_len,
        )?;
        let dw_conv =
            try_load_optional_f32(st, &format!("{prefix}.lconv1d.depthwise_conv1d.weight"));

        layers.push(AudioTransformerLayer::new_multi_head(
            MultiHeadAudioLayerConfig {
                d_model,
                num_heads: d_model.div_euclid(64).max(1),
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                ffn_weights,
                conformer_depthwise_conv: dw_conv,
            },
        ));
    }

    if layers.is_empty() {
        return Err(Error::MissingTensor(
            "audio_tower.layers.0.self_attn.q_proj.weight".to_owned(),
        ));
    }
    Ok(layers)
}

fn build_audio_stem_conv1(
    conv0_raw: &[f32],
    norm0_opt: Option<&[f32]>,
    c0_channels: usize,
) -> Result<AudioConv1dLayer> {
    let conv1_len = c0_channels * AUDIO_N_MELS * AUDIO_CONV_KERNEL;
    let conv1_weights = if conv0_raw.len() == conv1_len {
        conv0_raw.to_vec()
    } else if conv0_raw.len() == c0_channels * AUDIO_CONV_KERNEL * AUDIO_CONV_KERNEL {
        let mut weights = vec![0.0_f32; conv1_len];
        let denom = f32::from(u16::try_from(AUDIO_N_MELS.saturating_sub(1).max(1)).unwrap_or(79));
        for co in 0..c0_channels {
            let norm_scale = norm0_opt
                .and_then(|n| n.get(co).copied())
                .unwrap_or(1.0_f32);
            for m in 0..AUDIO_N_MELS {
                let m_f32 = f32::from(match u16::try_from(m).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                });
                let pos = (m_f32 / denom) * 2.0_f32;
                let (kf0, kf0_f32) = if m * 2 < AUDIO_N_MELS {
                    (0usize, 0.0_f32)
                } else {
                    (1usize, 1.0_f32)
                };
                let kf1 = kf0 + 1;
                let frac = (pos - kf0_f32).clamp(0.0_f32, 1.0_f32);
                for kt in 0..AUDIO_CONV_KERNEL {
                    let base = (co * AUDIO_CONV_KERNEL + kt) * AUDIO_CONV_KERNEL;
                    let w0 = conv0_raw.get(base + kf0).copied().unwrap_or(0.0);
                    let w1 = conv0_raw.get(base + kf1).copied().unwrap_or(0.0);
                    let dst_idx = (co * AUDIO_N_MELS + m) * AUDIO_CONV_KERNEL + kt;
                    if let Some(slot) = weights.get_mut(dst_idx) {
                        *slot = (w0 * (1.0_f32 - frac) + w1 * frac) * norm_scale;
                    }
                }
            }
        }
        weights
    } else {
        return Err(Error::InvalidShape(format!(
            "audio_tower.subsample_conv_projection.layer0.conv.weight has {} elements, expected {conv1_len} or {}",
            conv0_raw.len(),
            c0_channels * AUDIO_CONV_KERNEL * AUDIO_CONV_KERNEL
        )));
    };
    Ok(AudioConv1dLayer {
        in_channels: AUDIO_N_MELS,
        out_channels: c0_channels,
        kernel_size: AUDIO_CONV_KERNEL,
        stride: AUDIO_CONV1_STRIDE,
        padding: AUDIO_CONV_PADDING,
        weights: conv1_weights,
        bias: vec![0.0_f32; c0_channels],
    })
}

fn build_audio_stem_conv2(
    conv1_raw: &[f32],
    norm1_opt: Option<&[f32]>,
    input_proj_raw: &[f32],
    c0_channels: usize,
    d_model: usize,
) -> Result<AudioConv1dLayer> {
    let conv2_len = d_model * c0_channels * AUDIO_CONV_KERNEL;
    let conv2_weights = if conv1_raw.len() == conv2_len {
        conv1_raw.to_vec()
    } else {
        let tap_stride = AUDIO_CONV_KERNEL * AUDIO_CONV_KERNEL * c0_channels;
        if tap_stride == 0
            || conv1_raw.is_empty()
            || !conv1_raw.len().is_multiple_of(tap_stride)
            || input_proj_raw.is_empty()
            || !input_proj_raw.len().is_multiple_of(d_model.max(1))
        {
            return Err(Error::InvalidShape(format!(
                "invalid audio_tower subsample_conv_projection shapes: layer1={}, input_proj={}",
                conv1_raw.len(),
                input_proj_raw.len()
            )));
        }
        let c1_channels = conv1_raw.len().div_euclid(tap_stride);
        let proj_in = input_proj_raw.len().div_euclid(d_model.max(1));
        if c1_channels == 0 || !proj_in.is_multiple_of(c1_channels) {
            return Err(Error::InvalidShape(format!(
                "input_proj_linear in_features {proj_in} is not a multiple of layer1 out_channels {c1_channels}"
            )));
        }
        let freq_groups = proj_in.div_euclid(c1_channels);
        let c0_kt = c0_channels * AUDIO_CONV_KERNEL;
        let mut k1_temporal = vec![0.0_f32; c1_channels * c0_kt];
        for c1 in 0..c1_channels {
            let norm_s = norm1_opt
                .and_then(|n| n.get(c1).copied())
                .unwrap_or(1.0_f32);
            for kt in 0..AUDIO_CONV_KERNEL {
                for kf in 0..AUDIO_CONV_KERNEL {
                    let src_base =
                        ((c1 * AUDIO_CONV_KERNEL + kt) * AUDIO_CONV_KERNEL + kf) * c0_channels;
                    for c0 in 0..c0_channels {
                        let w = conv1_raw.get(src_base + c0).copied().unwrap_or(0.0);
                        let dst_idx = c1 * c0_kt + c0 * AUDIO_CONV_KERNEL + kt;
                        if let Some(slot) = k1_temporal.get_mut(dst_idx) {
                            *slot += w * norm_s;
                        }
                    }
                }
            }
        }
        let mut proj_c1 = vec![0.0_f32; d_model * c1_channels];
        for d in 0..d_model {
            let row_base = d * proj_in;
            for g in 0..freq_groups {
                let g_base = row_base + g * c1_channels;
                for c1 in 0..c1_channels {
                    let p = input_proj_raw.get(g_base + c1).copied().unwrap_or(0.0);
                    if let Some(slot) = proj_c1.get_mut(d * c1_channels + c1) {
                        *slot += p;
                    }
                }
            }
        }
        let mut weights = vec![0.0_f32; conv2_len];
        for (d, out_row) in weights.chunks_exact_mut(c0_kt).enumerate() {
            for (c1, k1_row) in k1_temporal.chunks_exact(c0_kt).enumerate() {
                let p_val = proj_c1.get(d * c1_channels + c1).copied().unwrap_or(0.0);
                if p_val == 0.0 {
                    continue;
                }
                for (dst, &kv) in out_row.iter_mut().zip(k1_row.iter()) {
                    *dst = p_val.mul_add(kv, *dst);
                }
            }
        }
        weights
    };
    Ok(AudioConv1dLayer {
        in_channels: c0_channels,
        out_channels: d_model,
        kernel_size: AUDIO_CONV_KERNEL,
        stride: AUDIO_CONV2_STRIDE,
        padding: AUDIO_CONV_PADDING,
        weights: conv2_weights,
        bias: vec![0.0_f32; d_model],
    })
}

/// Validates checkpoint `audio_tower` and `embed_audio` descriptor shapes without materializing
/// `Vec<f32>` weights, returning `Ok(true)` when a valid audio tower is present (`L127.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if partial or malformed audio tower descriptors are present.
pub fn validate_checkpoint_audio_headers(st: &SafeTensors) -> Result<bool> {
    Ok(parse_checkpoint_audio_dims(st)?.is_some())
}

fn parse_checkpoint_audio_dims(st: &SafeTensors) -> Result<Option<(usize, usize, usize)>> {
    let has_any_audio = st.desc(TENSOR_AUDIO_OUTPUT_PROJ_WEIGHT).is_some()
        || st.desc(TENSOR_AUDIO_CONV0_WEIGHT).is_some()
        || st.desc(TENSOR_EMBED_AUDIO_PROJ_WEIGHT).is_some();
    if !has_any_audio {
        return Ok(None);
    }
    let out_proj_desc = st
        .desc(TENSOR_AUDIO_OUTPUT_PROJ_WEIGHT)
        .ok_or_else(|| Error::MissingTensor(TENSOR_AUDIO_OUTPUT_PROJ_WEIGHT.to_owned()))?;
    if st.desc(TENSOR_EMBED_AUDIO_PROJ_WEIGHT).is_none() {
        return Err(Error::MissingTensor(
            TENSOR_EMBED_AUDIO_PROJ_WEIGHT.to_owned(),
        ));
    }

    let &[audio_proj_dim, d_model] = out_proj_desc.shape.as_slice() else {
        return Err(Error::InvalidShape(format!(
            "audio_tower.output_proj.weight must be 2D, got {:?}",
            out_proj_desc.shape
        )));
    };
    if audio_proj_dim == 0 || d_model == 0 {
        return Err(Error::InvalidShape(format!(
            "audio_tower.output_proj.weight dimensions must be non-zero, got {:?}",
            out_proj_desc.shape
        )));
    }
    let conv0_desc = st
        .desc(TENSOR_AUDIO_CONV0_WEIGHT)
        .ok_or_else(|| Error::MissingTensor(TENSOR_AUDIO_CONV0_WEIGHT.to_owned()))?;
    let c0_channels = *conv0_desc.shape.first().ok_or_else(|| {
        Error::InvalidShape(
            "audio_tower.subsample_conv_projection.layer0.conv.weight has empty shape".to_owned(),
        )
    })?;
    if c0_channels == 0 {
        return Err(Error::InvalidShape(
            "audio_tower.subsample_conv_projection.layer0.conv.weight c0_channels must be non-zero"
                .to_owned(),
        ));
    }
    Ok(Some((audio_proj_dim, d_model, c0_channels)))
}

fn load_checkpoint_audio_tower_arc_if_present(
    st: &SafeTensors,
    hidden_size: usize,
    quant_gs: usize,
) -> Result<Option<(AudioEncoder, Arc<AudioTower>)>> {
    let Some((audio_proj_dim, d_model, c0_channels)) = parse_checkpoint_audio_dims(st)? else {
        return Ok(None);
    };

    let conv0_raw = load_tensor_as_f32(st, TENSOR_AUDIO_CONV0_WEIGHT)?;
    let conv1_raw = load_tensor_as_f32(
        st,
        "audio_tower.subsample_conv_projection.layer1.conv.weight",
    )?;
    let input_proj_raw = load_tensor_as_f32(
        st,
        "audio_tower.subsample_conv_projection.input_proj_linear.weight",
    )?;
    let norm0_opt = try_load_optional_f32(
        st,
        "audio_tower.subsample_conv_projection.layer0.norm.weight",
    );
    let norm1_opt = try_load_optional_f32(
        st,
        "audio_tower.subsample_conv_projection.layer1.norm.weight",
    );
    let out_proj_w = load_tensor_as_f32(st, TENSOR_AUDIO_OUTPUT_PROJ_WEIGHT)?;
    let out_proj_b = if st.desc("audio_tower.output_proj.bias").is_some() {
        load_tensor_as_f32(st, "audio_tower.output_proj.bias")?
    } else {
        vec![0.0_f32; audio_proj_dim]
    };

    let w_embed_audio = load_or_dequantize_2d_matrix(
        st,
        "embed_audio.embedding_projection",
        hidden_size,
        audio_proj_dim,
        quant_gs,
    )?;

    let conv1 = build_audio_stem_conv1(&conv0_raw, norm0_opt.as_deref(), c0_channels)?;
    let conv2 = build_audio_stem_conv2(
        &conv1_raw,
        norm1_opt.as_deref(),
        &input_proj_raw,
        c0_channels,
        d_model,
    )?;
    let layers = load_audio_transformer_layers_from_safetensors(st, d_model)?;

    let mut proj_weights = vec![0.0_f32; hidden_size * d_model];
    let mut proj_bias = vec![0.0_f32; hidden_size];
    for (h, dst_bias) in proj_bias.iter_mut().enumerate() {
        let Some(ea_row) = w_embed_audio.get(h * audio_proj_dim..(h + 1) * audio_proj_dim) else {
            continue;
        };
        let Some(out_row) = proj_weights.get_mut(h * d_model..(h + 1) * d_model) else {
            continue;
        };
        let mut b_sum = 0.0_f32;
        for (p_idx, &ea_val) in ea_row.iter().enumerate() {
            b_sum += ea_val * out_proj_b.get(p_idx).copied().unwrap_or(0.0);
            if ea_val == 0.0 {
                continue;
            }
            let op_row_start = p_idx * d_model;
            for (d, out_slot) in out_row.iter_mut().enumerate() {
                let op_val = out_proj_w.get(op_row_start + d).copied().unwrap_or(0.0);
                *out_slot += ea_val * op_val;
            }
        }
        *dst_bias = b_sum;
    }

    let projector =
        AudioEncoderProjector::new(d_model, hidden_size, 1, 1, proj_weights, Some(proj_bias))
            .map_err(|e| Error::Config(format!("AudioEncoderProjector init failed: {e}")))?;

    let tower = Arc::new(AudioTower {
        d_model,
        audio_proj_dim,
        hidden_size,
        conv1: conv1.clone(),
        conv2: conv2.clone(),
        layers: layers.clone(),
        output_proj_weight: out_proj_w,
        output_proj_bias: out_proj_b,
        embed_audio_weight: w_embed_audio,
    });
    let encoder = AudioEncoder {
        conv1,
        conv2,
        layers,
        projector,
    };
    register_audio_tower_arc(&encoder, Arc::clone(&tower));
    Ok(Some((encoder, tower)))
}

/// Loads [`AudioTower`] and [`AudioEncoder`] from `audio_tower.*` and `embed_audio.embedding_projection`
/// using the full checkpoint `d_model` (`L105.C.1`, `L127.A.1`, `L168.A.8`).
///
/// # Errors
/// Returns [`flm_common::Error`] if required audio tower or projector tensors are absent or malformed.
pub fn load_checkpoint_audio_tower_if_present(
    st: &SafeTensors,
    hidden_size: usize,
    quant_gs: usize,
) -> Result<Option<(AudioEncoder, AudioTower)>> {
    Ok(
        load_checkpoint_audio_tower_arc_if_present(st, hidden_size, quant_gs)?
            .map(|(enc, tower)| (enc, (*tower).clone())),
    )
}

/// Loads [`AudioEncoder`] from `audio_tower.*` and `embed_audio.embedding_projection` when present in `st` (`L105.C.1`, `L127.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the tensors are present but malformed.
pub fn load_checkpoint_audio_encoder_if_present(
    st: &SafeTensors,
    hidden_size: usize,
    quant_gs: usize,
) -> Result<Option<AudioEncoder>> {
    Ok(load_checkpoint_audio_tower_arc_if_present(st, hidden_size, quant_gs)?.map(|(enc, _)| enc))
}

/// Loads [`crate::modules::audio::AudioSpeechDecoder`] RVQ codebooks and vocoder weights from `st` (`L166.B.3`, `L167.A.2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the vocoder tensors are present but malformed.
pub fn load_checkpoint_speech_vocoder_if_present(
    st: &SafeTensors,
) -> Result<Option<crate::modules::audio::AudioSpeechDecoder>> {
    let Some(cb0_desc) = st.desc("speech_vocoder.rvq.0.weight") else {
        return Ok(None);
    };
    let Some(conv_desc) = st.desc("speech_vocoder.upsample_conv.weight") else {
        return Ok(None);
    };
    let vocab_size = cb0_desc.shape.first().copied().unwrap_or(1024);
    let latent_dim = cb0_desc.shape.get(1).copied().unwrap_or(8);
    let upsample_stride = conv_desc.shape.first().copied().unwrap_or(480);
    let decoder = crate::modules::audio::AudioSpeechDecoder::from_safetensors_archive(
        st,
        crate::modules::audio::DEFAULT_SPEECH_DECODER_SAMPLE_RATE_HZ,
        vocab_size,
        latent_dim,
        upsample_stride,
    )?;
    Ok(Some(decoder))
}
