//! `SafeTensors` header validation and lazy weight loading for [`Gemma4VisionEncoder`].

#![forbid(unsafe_code)]

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;
use serde::Deserialize;

use super::{
    GEMMA4_VISION_DEFAULT_POOLING_KERNEL, GEMMA4_VISION_DEFAULT_RMS_EPS,
    GEMMA4_VISION_DEFAULT_ROPE_THETA, GEMMA4_VISION_DEFAULT_SOFT_TOKENS, Gemma4VisionConfig,
    Gemma4VisionEncoder, Gemma4VisionLayer, Gemma4VisionWeights,
};
use crate::vision::native_ops::{load_st_clipped_linear, load_st_f32_exact, load_st_linear};

const TENSOR_INPUT_PROJ_W: &str = "vision_tower.patch_embedder.input_proj.weight";
const TENSOR_POS_TABLE: &str = "vision_tower.patch_embedder.position_embedding_table";
const TENSOR_EMBED_VISION_PREFIX: &str = "embed_vision.embedding_projection";
const TENSOR_EMBED_VISION_W: &str = "embed_vision.embedding_projection.weight";
const TENSOR_STD_BIAS: &str = "vision_tower.std_bias";
const TENSOR_STD_SCALE: &str = "vision_tower.std_scale";
const RGB_CHANNELS: usize = 3;

#[derive(Debug, Deserialize)]
struct RawGemma4RootConfig {
    #[serde(default)]
    vision_config: Option<RawGemma4VisionConfig>,
    #[serde(default)]
    text_config: Option<RawGemma4TextConfig>,
}

#[derive(Debug, Deserialize)]
struct RawGemma4TextConfig {
    #[serde(default)]
    hidden_size: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct RawGemma4RopeParams {
    #[serde(default)]
    rope_theta: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawGemma4VisionConfig {
    #[serde(default)]
    patch_size: Option<usize>,
    #[serde(default)]
    pooling_kernel_size: Option<usize>,
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    intermediate_size: Option<usize>,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    #[serde(default)]
    num_attention_heads: Option<usize>,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    position_embedding_size: Option<usize>,
    #[serde(default)]
    default_output_length: Option<usize>,
    #[serde(default)]
    rms_norm_eps: Option<f32>,
    #[serde(default)]
    rope_parameters: Option<RawGemma4RopeParams>,
    #[serde(default)]
    use_clipped_linears: Option<bool>,
    #[serde(default)]
    standardize: Option<bool>,
}

/// Detect and parse [`Gemma4VisionConfig`] from `SafeTensors` headers and optional `config.json`
/// without decoding weight bytes.
///
/// # Errors
/// Returns [`Error::Config`] if Gemma-4 vision tensors exist with malformed dimensions.
pub fn parse_gemma4_vision_config_from_safetensors(
    st: &SafeTensors,
    raw_config_json: Option<&serde_json::Value>,
    fallback_text_hidden: usize,
) -> Result<Option<Gemma4VisionConfig>> {
    let Some(input_desc) = st.desc(TENSOR_INPUT_PROJ_W) else {
        return Ok(None);
    };
    let Some(pos_desc) = st.desc(TENSOR_POS_TABLE) else {
        return Ok(None);
    };
    let Some(embed_desc) = st.desc(TENSOR_EMBED_VISION_W) else {
        return Ok(None);
    };
    // Require at least layer 0 of `vision_tower.encoder.layers.0` with Gemma-4 QK-norm.
    let Some(q_norm_desc) = st.desc("vision_tower.encoder.layers.0.self_attn.q_norm.weight") else {
        return Ok(None);
    };

    let parsed_root: Option<RawGemma4RootConfig> = match raw_config_json {
        Some(val) => match serde_json::from_value(val.clone()) {
            Ok(root) => Some(root),
            Err(err) => {
                tracing::debug!(error = %err, "Gemma4Vision raw_config_json parse skipped");
                None
            }
        },
        None => None,
    };
    let vc = parsed_root.as_ref().and_then(|r| r.vision_config.as_ref());

    let hidden_size = vc
        .and_then(|v| v.hidden_size)
        .or_else(|| input_desc.shape.first().copied())
        .ok_or_else(|| Error::Config("Missing Gemma4Vision hidden_size".to_owned()))?;
    let patch_dim = input_desc
        .shape
        .get(1)
        .copied()
        .ok_or_else(|| Error::Config("Gemma4Vision input_proj.weight must be 2D".to_owned()))?;
    let inferred_patch = patch_dim.div_euclid(RGB_CHANNELS).isqrt();
    let patch_size = vc.and_then(|v| v.patch_size).unwrap_or(inferred_patch);

    let head_dim = vc
        .and_then(|v| v.head_dim)
        .or_else(|| q_norm_desc.shape.first().copied())
        .ok_or_else(|| Error::Config("Missing Gemma4Vision head_dim".to_owned()))?;
    let inferred_heads = hidden_size.div_euclid(head_dim.max(1)).max(1);
    let num_attention_heads = vc
        .and_then(|v| v.num_attention_heads)
        .unwrap_or(inferred_heads);
    let num_key_value_heads = vc
        .and_then(|v| v.num_key_value_heads)
        .unwrap_or(num_attention_heads);

    let mut counted_layers = 0_usize;
    while st
        .desc(&format!(
            "vision_tower.encoder.layers.{counted_layers}.input_layernorm.weight"
        ))
        .is_some()
    {
        counted_layers = counted_layers.saturating_add(1);
    }
    let num_hidden_layers = vc
        .and_then(|v| v.num_hidden_layers)
        .unwrap_or(counted_layers);

    let gate_desc = st
        .desc("vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight")
        .or_else(|| st.desc("vision_tower.encoder.layers.0.mlp.gate_proj.weight"))
        .ok_or_else(|| {
            Error::MissingTensor(
                "vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight".to_owned(),
            )
        })?;
    let intermediate_size = vc
        .and_then(|v| v.intermediate_size)
        .or_else(|| gate_desc.shape.first().copied())
        .ok_or_else(|| Error::Config("Missing Gemma4Vision intermediate_size".to_owned()))?;

    let pos_size = vc
        .and_then(|v| v.position_embedding_size)
        .or_else(|| pos_desc.shape.get(1).copied())
        .ok_or_else(|| Error::Config("Missing Gemma4Vision position_embedding_size".to_owned()))?;

    let text_hidden_size = parsed_root
        .as_ref()
        .and_then(|r| r.text_config.as_ref().and_then(|t| t.hidden_size))
        .or_else(|| embed_desc.shape.first().copied())
        .unwrap_or(fallback_text_hidden);

    let has_clipped = st
        .desc("vision_tower.encoder.layers.0.self_attn.q_proj.input_min")
        .is_some();
    let use_clipped_linears = vc
        .and_then(|v| v.use_clipped_linears)
        .unwrap_or(has_clipped);
    let has_std = st.desc(TENSOR_STD_BIAS).is_some() && st.desc(TENSOR_STD_SCALE).is_some();
    let standardize = vc.and_then(|v| v.standardize).unwrap_or(has_std);

    let cfg = Gemma4VisionConfig {
        patch_size,
        pooling_kernel_size: vc
            .and_then(|v| v.pooling_kernel_size)
            .unwrap_or(GEMMA4_VISION_DEFAULT_POOLING_KERNEL),
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        position_embedding_size: pos_size,
        text_hidden_size,
        default_output_length: vc
            .and_then(|v| v.default_output_length)
            .unwrap_or(GEMMA4_VISION_DEFAULT_SOFT_TOKENS),
        rms_norm_eps: vc
            .and_then(|v| v.rms_norm_eps)
            .unwrap_or(GEMMA4_VISION_DEFAULT_RMS_EPS),
        rope_theta: vc
            .and_then(|v| v.rope_parameters.as_ref().and_then(|r| r.rope_theta))
            .unwrap_or(GEMMA4_VISION_DEFAULT_ROPE_THETA),
        use_clipped_linears,
        standardize,
    };
    cfg.validate()?;
    Ok(Some(cfg))
}

/// Load full [`Gemma4VisionEncoder`] weights from a `SafeTensors` archive.
///
/// # Errors
/// Returns [`Error`] if any required weight tensor is missing or has an invalid shape.
pub fn load_gemma4_vision_from_safetensors(
    st: &SafeTensors,
    config: Gemma4VisionConfig,
    quant_gs: usize,
) -> Result<Gemma4VisionEncoder> {
    config.validate()?;
    let d = config.hidden_size;
    let inter = config.intermediate_size;
    let q_dim = config.num_attention_heads.saturating_mul(config.head_dim);
    let kv_dim = config.num_key_value_heads.saturating_mul(config.head_dim);
    let patch_dim = config.patch_dim();

    let input_proj = load_st_linear(
        st,
        "vision_tower.patch_embedder.input_proj",
        patch_dim,
        d,
        false,
        quant_gs,
    )?;
    let position_embedding_table = load_st_f32_exact(
        st,
        TENSOR_POS_TABLE,
        2_usize
            .saturating_mul(config.position_embedding_size)
            .saturating_mul(d),
    )?;

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for l in 0..config.num_hidden_layers {
        let lp = format!("vision_tower.encoder.layers.{l}");
        let input_layernorm = load_st_f32_exact(st, &format!("{lp}.input_layernorm.weight"), d)?;
        let post_attention_layernorm =
            load_st_f32_exact(st, &format!("{lp}.post_attention_layernorm.weight"), d)?;
        let pre_feedforward_layernorm =
            load_st_f32_exact(st, &format!("{lp}.pre_feedforward_layernorm.weight"), d)?;
        let post_feedforward_layernorm =
            load_st_f32_exact(st, &format!("{lp}.post_feedforward_layernorm.weight"), d)?;

        let clipped = config.use_clipped_linears;
        let q_proj = load_st_clipped_linear(
            st,
            &format!("{lp}.self_attn.q_proj"),
            d,
            q_dim,
            clipped,
            quant_gs,
        )?;
        let k_proj = load_st_clipped_linear(
            st,
            &format!("{lp}.self_attn.k_proj"),
            d,
            kv_dim,
            clipped,
            quant_gs,
        )?;
        let v_proj = load_st_clipped_linear(
            st,
            &format!("{lp}.self_attn.v_proj"),
            d,
            kv_dim,
            clipped,
            quant_gs,
        )?;
        let o_proj = load_st_clipped_linear(
            st,
            &format!("{lp}.self_attn.o_proj"),
            q_dim,
            d,
            clipped,
            quant_gs,
        )?;
        let q_norm = load_st_f32_exact(
            st,
            &format!("{lp}.self_attn.q_norm.weight"),
            config.head_dim,
        )?;
        let k_norm = load_st_f32_exact(
            st,
            &format!("{lp}.self_attn.k_norm.weight"),
            config.head_dim,
        )?;

        let gate_proj = load_st_clipped_linear(
            st,
            &format!("{lp}.mlp.gate_proj"),
            d,
            inter,
            clipped,
            quant_gs,
        )?;
        let up_proj = load_st_clipped_linear(
            st,
            &format!("{lp}.mlp.up_proj"),
            d,
            inter,
            clipped,
            quant_gs,
        )?;
        let down_proj = load_st_clipped_linear(
            st,
            &format!("{lp}.mlp.down_proj"),
            inter,
            d,
            clipped,
            quant_gs,
        )?;

        layers.push(Gemma4VisionLayer {
            input_layernorm,
            post_attention_layernorm,
            pre_feedforward_layernorm,
            post_feedforward_layernorm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            gate_proj,
            up_proj,
            down_proj,
        });
    }

    let std_bias = if config.standardize && st.desc(TENSOR_STD_BIAS).is_some() {
        Some(load_st_f32_exact(st, TENSOR_STD_BIAS, d)?)
    } else {
        None
    };
    let std_scale = if config.standardize && st.desc(TENSOR_STD_SCALE).is_some() {
        Some(load_st_f32_exact(st, TENSOR_STD_SCALE, d)?)
    } else {
        None
    };
    let embed_vision_proj = load_st_linear(
        st,
        TENSOR_EMBED_VISION_PREFIX,
        d,
        config.text_hidden_size,
        false,
        quant_gs,
    )?;

    Gemma4VisionEncoder::new(
        config,
        Gemma4VisionWeights {
            input_proj,
            position_embedding_table,
            layers,
            std_bias,
            std_scale,
            embed_vision_proj,
        },
    )
}
