//! `SafeTensors` header validation and lazy weight loader for [`Gemma4AudioEncoder`].

#![forbid(unsafe_code)]

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;
use serde::Deserialize;

use super::{
    GEMMA4_AUDIO_DEFAULT_CHUNK_SIZE, GEMMA4_AUDIO_DEFAULT_CONTEXT_LEFT,
    GEMMA4_AUDIO_DEFAULT_CONTEXT_RIGHT, GEMMA4_AUDIO_DEFAULT_CONV_KERNEL,
    GEMMA4_AUDIO_DEFAULT_LOGIT_CAP, GEMMA4_AUDIO_DEFAULT_RESIDUAL_WEIGHT,
    GEMMA4_AUDIO_DEFAULT_RMS_EPS, GEMMA4_AUDIO_NUM_MEL_BINS, Gemma4AudioAttention,
    Gemma4AudioConfig, Gemma4AudioConv2dStage, Gemma4AudioEncoder, Gemma4AudioFeedForward,
    Gemma4AudioLayer, Gemma4AudioLightConv1d, Gemma4AudioWeights,
};
use crate::{
    loader::tensors::load_tensor_as_f32,
    vision::native_ops::{load_st_clipped_linear, load_st_f32_exact, load_st_linear},
};

const TENSOR_CONV0_W: &str = "audio_tower.subsample_conv_projection.layer0.conv.weight";
const TENSOR_CONV0_NORM: &str = "audio_tower.subsample_conv_projection.layer0.norm.weight";
const TENSOR_CONV1_W: &str = "audio_tower.subsample_conv_projection.layer1.conv.weight";
const TENSOR_CONV1_NORM: &str = "audio_tower.subsample_conv_projection.layer1.norm.weight";
const TENSOR_INPUT_PROJ_PREFIX: &str = "audio_tower.subsample_conv_projection.input_proj_linear";
const TENSOR_OUTPUT_PROJ_PREFIX: &str = "audio_tower.output_proj";
const TENSOR_OUTPUT_PROJ_W: &str = "audio_tower.output_proj.weight";
const TENSOR_EMBED_AUDIO_PREFIX: &str = "embed_audio.embedding_projection";
const TENSOR_EMBED_AUDIO_W: &str = "embed_audio.embedding_projection.weight";
const SUBSAMPLE_K: usize = 3;

#[derive(Debug, Deserialize)]
struct RawGemma4AudioRoot {
    #[serde(default)]
    audio_config: Option<RawGemma4AudioConfig>,
    #[serde(default)]
    text_config: Option<RawGemma4AudioTextConfig>,
}

#[derive(Debug, Deserialize)]
struct RawGemma4AudioTextConfig {
    #[serde(default)]
    hidden_size: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct RawGemma4AudioConfig {
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    num_attention_heads: Option<usize>,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    #[serde(default)]
    output_proj_dims: Option<usize>,
    #[serde(default)]
    subsampling_conv_channels: Option<Vec<usize>>,
    #[serde(default)]
    attention_chunk_size: Option<usize>,
    #[serde(default)]
    attention_context_left: Option<usize>,
    #[serde(default)]
    attention_context_right: Option<usize>,
    #[serde(default)]
    attention_logit_cap: Option<f32>,
    #[serde(default)]
    conv_kernel_size: Option<usize>,
    #[serde(default)]
    residual_weight: Option<f32>,
    #[serde(default)]
    rms_norm_eps: Option<f32>,
    #[serde(default)]
    use_clipped_linears: Option<bool>,
}

/// Detect and validate [`Gemma4AudioConfig`] from `SafeTensors` headers and optional `config.json`
/// without decoding weight bytes.
///
/// # Errors
/// Returns [`Error::Config`] if Gemma-4 audio tensors exist with malformed dimensions.
pub fn parse_gemma4_audio_config_from_safetensors(
    st: &SafeTensors,
    raw_config_json: Option<&serde_json::Value>,
    fallback_text_hidden: usize,
) -> Result<Option<Gemma4AudioConfig>> {
    let Some(conv0_desc) = st.desc(TENSOR_CONV0_W) else {
        return Ok(None);
    };
    let Some(conv1_desc) = st.desc(TENSOR_CONV1_W) else {
        return Ok(None);
    };
    let Some(out_proj_desc) = st.desc(TENSOR_OUTPUT_PROJ_W) else {
        return Ok(None);
    };
    let Some(embed_desc) = st.desc(TENSOR_EMBED_AUDIO_W) else {
        return Ok(None);
    };
    let Some(per_dim_desc) = st.desc("audio_tower.layers.0.self_attn.per_dim_scale") else {
        return Ok(None);
    };

    let parsed_root: Option<RawGemma4AudioRoot> = match raw_config_json {
        Some(val) => match serde_json::from_value(val.clone()) {
            Ok(root) => Some(root),
            Err(err) => {
                tracing::debug!(error = %err, "Gemma4Audio raw_config_json parse skipped");
                None
            }
        },
        None => None,
    };
    let ac = parsed_root.as_ref().and_then(|r| r.audio_config.as_ref());

    let output_proj_dims = ac
        .and_then(|a| a.output_proj_dims)
        .or_else(|| out_proj_desc.shape.first().copied())
        .ok_or_else(|| Error::Config("Missing Gemma4Audio output_proj_dims".to_owned()))?;
    let hidden_size = ac
        .and_then(|a| a.hidden_size)
        .or_else(|| out_proj_desc.shape.get(1).copied())
        .ok_or_else(|| Error::Config("Missing Gemma4Audio hidden_size".to_owned()))?;
    let head_dim = per_dim_desc.shape.first().copied().unwrap_or(128).max(1);
    let num_attention_heads = ac
        .and_then(|a| a.num_attention_heads)
        .unwrap_or_else(|| hidden_size.div_euclid(head_dim).max(1));

    let mut counted_layers = 0_usize;
    while st
        .desc(&format!(
            "audio_tower.layers.{counted_layers}.norm_out.weight"
        ))
        .is_some()
    {
        counted_layers = counted_layers.saturating_add(1);
    }
    let num_hidden_layers = ac
        .and_then(|a| a.num_hidden_layers)
        .unwrap_or(counted_layers);

    let c0_default = conv0_desc.shape.first().copied().unwrap_or(128);
    let c1_default = conv1_desc.shape.first().copied().unwrap_or(32);
    let subsampling_conv_channels = match ac.and_then(|a| a.subsampling_conv_channels.as_deref()) {
        Some(&[c0, c1, ..]) => [c0, c1],
        _ => [c0_default, c1_default],
    };

    let conv_kernel_size = ac
        .and_then(|a| a.conv_kernel_size)
        .or_else(|| {
            st.desc("audio_tower.layers.0.lconv1d.depthwise_conv1d.weight")
                .and_then(|d| match d.shape.as_slice() {
                    &[_, k, 1] | &[_, 1, k] => Some(k),
                    _ => None,
                })
        })
        .unwrap_or(GEMMA4_AUDIO_DEFAULT_CONV_KERNEL);

    let text_hidden_size = parsed_root
        .as_ref()
        .and_then(|r| r.text_config.as_ref().and_then(|t| t.hidden_size))
        .or_else(|| embed_desc.shape.first().copied())
        .unwrap_or(fallback_text_hidden);

    let has_clipped = st
        .desc("audio_tower.layers.0.self_attn.q_proj.input_min")
        .is_some();
    let use_clipped_linears = ac
        .and_then(|a| a.use_clipped_linears)
        .unwrap_or(has_clipped);

    let cfg = Gemma4AudioConfig {
        hidden_size,
        num_attention_heads,
        num_hidden_layers,
        output_proj_dims,
        text_hidden_size,
        subsampling_conv_channels,
        attention_chunk_size: ac
            .and_then(|a| a.attention_chunk_size)
            .unwrap_or(GEMMA4_AUDIO_DEFAULT_CHUNK_SIZE),
        attention_context_left: ac
            .and_then(|a| a.attention_context_left)
            .unwrap_or(GEMMA4_AUDIO_DEFAULT_CONTEXT_LEFT),
        attention_context_right: ac
            .and_then(|a| a.attention_context_right)
            .unwrap_or(GEMMA4_AUDIO_DEFAULT_CONTEXT_RIGHT),
        attention_logit_cap: ac
            .and_then(|a| a.attention_logit_cap)
            .unwrap_or(GEMMA4_AUDIO_DEFAULT_LOGIT_CAP),
        conv_kernel_size,
        residual_weight: ac
            .and_then(|a| a.residual_weight)
            .unwrap_or(GEMMA4_AUDIO_DEFAULT_RESIDUAL_WEIGHT),
        rms_norm_eps: ac
            .and_then(|a| a.rms_norm_eps)
            .unwrap_or(GEMMA4_AUDIO_DEFAULT_RMS_EPS),
        use_clipped_linears,
        num_mel_bins: GEMMA4_AUDIO_NUM_MEL_BINS,
    };
    cfg.validate()?;
    Ok(Some(cfg))
}

/// Load a `Conv2d` weight supporting both MLX `[out_c, 3, 3, in_c]` and `PyTorch` `[out_c, in_c, 3, 3]`,
/// canonicalizing into `[out_c, 3, 3, in_c]`.
fn load_conv2d_weight_canonical(
    st: &SafeTensors,
    name: &str,
    in_c: usize,
    out_c: usize,
) -> Result<Vec<f32>> {
    let desc = st
        .desc(name)
        .ok_or_else(|| Error::MissingTensor(name.to_owned()))?;
    let raw = load_tensor_as_f32(st, name)?;
    let expected = out_c
        .saturating_mul(SUBSAMPLE_K)
        .saturating_mul(SUBSAMPLE_K)
        .saturating_mul(in_c);
    if raw.len() != expected {
        return Err(Error::InvalidShape(format!(
            "Gemma4Audio conv2d '{name}' len {} != expected {expected}",
            raw.len()
        )));
    }
    if desc.shape.as_slice() == [out_c, SUBSAMPLE_K, SUBSAMPLE_K, in_c] {
        return Ok(raw);
    }
    if desc.shape.as_slice() == [out_c, in_c, SUBSAMPLE_K, SUBSAMPLE_K] {
        let mut out = vec![0.0_f32; expected];
        for oc in 0..out_c {
            for ic in 0..in_c {
                for kt in 0..SUBSAMPLE_K {
                    for kf in 0..SUBSAMPLE_K {
                        let src_idx = ((oc.saturating_mul(in_c).saturating_add(ic))
                            .saturating_mul(SUBSAMPLE_K)
                            .saturating_add(kt))
                        .saturating_mul(SUBSAMPLE_K)
                        .saturating_add(kf);
                        let dst_idx = ((oc.saturating_mul(SUBSAMPLE_K).saturating_add(kt))
                            .saturating_mul(SUBSAMPLE_K)
                            .saturating_add(kf))
                        .saturating_mul(in_c)
                        .saturating_add(ic);
                        let val = raw.get(src_idx).copied().ok_or_else(|| {
                            Error::InvalidShape("Gemma4Audio conv2d transpose src OOB".to_owned())
                        })?;
                        let slot = out.get_mut(dst_idx).ok_or_else(|| {
                            Error::InvalidShape("Gemma4Audio conv2d transpose dst OOB".to_owned())
                        })?;
                        *slot = val;
                    }
                }
            }
        }
        return Ok(out);
    }
    Err(Error::InvalidShape(format!(
        "Unsupported Gemma4Audio conv2d '{name}' shape {:?} (expected [{out_c}, 3, 3, {in_c}] or [{out_c}, {in_c}, 3, 3])",
        desc.shape
    )))
}

fn load_audio_ffn(
    st: &SafeTensors,
    prefix: &str,
    d: usize,
    clipped: bool,
    quant_gs: usize,
) -> Result<Gemma4AudioFeedForward> {
    let ffn_inter = d.saturating_mul(4);
    Ok(Gemma4AudioFeedForward {
        pre_layer_norm: load_st_f32_exact(st, &format!("{prefix}.pre_layer_norm.weight"), d)?,
        post_layer_norm: load_st_f32_exact(st, &format!("{prefix}.post_layer_norm.weight"), d)?,
        ffw_layer_1: load_st_clipped_linear(
            st,
            &format!("{prefix}.ffw_layer_1"),
            d,
            ffn_inter,
            clipped,
            quant_gs,
        )?,
        ffw_layer_2: load_st_clipped_linear(
            st,
            &format!("{prefix}.ffw_layer_2"),
            ffn_inter,
            d,
            clipped,
            quant_gs,
        )?,
    })
}

/// Load a complete [`Gemma4AudioEncoder`] from a `SafeTensors` archive.
///
/// # Errors
/// Returns [`Error`] if any required audio tensor is missing or has an incompatible shape.
pub fn load_gemma4_audio_from_safetensors(
    st: &SafeTensors,
    config: Gemma4AudioConfig,
    quant_gs: usize,
) -> Result<Gemma4AudioEncoder> {
    config.validate()?;
    let d = config.hidden_size;
    let head_dim = config.head_dim();
    let [c0, c1] = config.subsampling_conv_channels;

    let conv_layer0 = Gemma4AudioConv2dStage {
        in_channels: 1,
        out_channels: c0,
        weight: load_conv2d_weight_canonical(st, TENSOR_CONV0_W, 1, c0)?,
        norm_weight: load_st_f32_exact(st, TENSOR_CONV0_NORM, c0)?,
    };
    let conv_layer1 = Gemma4AudioConv2dStage {
        in_channels: c0,
        out_channels: c1,
        weight: load_conv2d_weight_canonical(st, TENSOR_CONV1_W, c0, c1)?,
        norm_weight: load_st_f32_exact(st, TENSOR_CONV1_NORM, c1)?,
    };
    let proj_in = config.num_mel_bins.div_euclid(4).saturating_mul(c1);
    let input_proj_linear =
        load_st_linear(st, TENSOR_INPUT_PROJ_PREFIX, proj_in, d, false, quant_gs)?;

    let clipped = config.use_clipped_linears;
    let k_size = config.conv_kernel_size;
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for l in 0..config.num_hidden_layers {
        let lp = format!("audio_tower.layers.{l}");
        let feed_forward1 =
            load_audio_ffn(st, &format!("{lp}.feed_forward1"), d, clipped, quant_gs)?;
        let feed_forward2 =
            load_audio_ffn(st, &format!("{lp}.feed_forward2"), d, clipped, quant_gs)?;
        let norm_pre_attn = load_st_f32_exact(st, &format!("{lp}.norm_pre_attn.weight"), d)?;
        let norm_post_attn = load_st_f32_exact(st, &format!("{lp}.norm_post_attn.weight"), d)?;
        let norm_out = load_st_f32_exact(st, &format!("{lp}.norm_out.weight"), d)?;

        let self_attn = Gemma4AudioAttention {
            q_proj: load_st_clipped_linear(
                st,
                &format!("{lp}.self_attn.q_proj"),
                d,
                d,
                clipped,
                quant_gs,
            )?,
            k_proj: load_st_clipped_linear(
                st,
                &format!("{lp}.self_attn.k_proj"),
                d,
                d,
                clipped,
                quant_gs,
            )?,
            v_proj: load_st_clipped_linear(
                st,
                &format!("{lp}.self_attn.v_proj"),
                d,
                d,
                clipped,
                quant_gs,
            )?,
            post: load_st_clipped_linear(
                st,
                &format!("{lp}.self_attn.post"),
                d,
                d,
                clipped,
                quant_gs,
            )?,
            relative_k_proj: load_st_linear(
                st,
                &format!("{lp}.self_attn.relative_k_proj"),
                d,
                d,
                false,
                quant_gs,
            )?,
            per_dim_scale: load_st_f32_exact(
                st,
                &format!("{lp}.self_attn.per_dim_scale"),
                head_dim,
            )?,
        };

        let lconv1d = Gemma4AudioLightConv1d {
            pre_layer_norm: load_st_f32_exact(
                st,
                &format!("{lp}.lconv1d.pre_layer_norm.weight"),
                d,
            )?,
            linear_start: load_st_clipped_linear(
                st,
                &format!("{lp}.lconv1d.linear_start"),
                d,
                d.saturating_mul(2),
                clipped,
                quant_gs,
            )?,
            depthwise_conv1d: load_st_f32_exact(
                st,
                &format!("{lp}.lconv1d.depthwise_conv1d.weight"),
                d.saturating_mul(k_size),
            )?,
            conv_norm: load_st_f32_exact(st, &format!("{lp}.lconv1d.conv_norm.weight"), d)?,
            linear_end: load_st_clipped_linear(
                st,
                &format!("{lp}.lconv1d.linear_end"),
                d,
                d,
                clipped,
                quant_gs,
            )?,
        };

        layers.push(Gemma4AudioLayer {
            feed_forward1,
            norm_pre_attn,
            self_attn,
            norm_post_attn,
            lconv1d,
            feed_forward2,
            norm_out,
        });
    }

    let output_proj = load_st_linear(
        st,
        TENSOR_OUTPUT_PROJ_PREFIX,
        d,
        config.output_proj_dims,
        true,
        quant_gs,
    )?;
    let embed_audio_proj = load_st_linear(
        st,
        TENSOR_EMBED_AUDIO_PREFIX,
        config.output_proj_dims,
        config.text_hidden_size,
        false,
        quant_gs,
    )?;

    Gemma4AudioEncoder::new(
        config,
        Gemma4AudioWeights {
            conv_layer0,
            conv_layer1,
            input_proj_linear,
            layers,
            output_proj,
            embed_audio_proj,
        },
    )
}
