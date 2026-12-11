//! `SafeTensors` (MLX & Hugging Face) and GGUF `mmproj` (`qwen3vl_merger`) weight loaders for
//! [`Qwen3VlVisionEncoder`].

#![forbid(unsafe_code)]

use flm_common::{Error, Result};
use flm_safetensors::{GgufMappedStore, GgufMetadataValue, SafeTensors};
use serde::Deserialize;

use super::{
    QWEN3_VL_DEFAULT_IMAGE_MEAN, QWEN3_VL_DEFAULT_IMAGE_STD, QWEN3_VL_DEFAULT_LN_EPS,
    QWEN3_VL_DEFAULT_MAX_PIXELS, QWEN3_VL_DEFAULT_MIN_PIXELS, QWEN3_VL_VISION_ROPE_THETA,
    Qwen3VlDeepstackMerger, Qwen3VlLayerNorm, Qwen3VlPatchMerger, Qwen3VlVisionBlock,
    Qwen3VlVisionConfig, Qwen3VlVisionEncoder, Qwen3VlVisionWeights,
};
use crate::{
    loader::tensors::load_tensor_as_f32,
    modules::Linear,
    vision::native_ops::{
        load_gguf_linear, load_gguf_optional_f32, load_gguf_tensor_f32_exact, load_st_f32_exact,
        load_st_linear,
    },
};

const RGB_CHANNELS: usize = 3;
const PREFIX_VISION_TOWER: &str = "vision_tower";
const PREFIX_MODEL_VISUAL: &str = "model.visual";
const PREFIX_VISUAL: &str = "visual";

#[derive(Debug, Deserialize)]
struct RawQwen3VlRootConfig {
    #[serde(default)]
    vision_config: Option<RawQwen3VlVisionConfig>,
    #[serde(default)]
    text_config: Option<RawQwen3VlTextConfig>,
    #[serde(default)]
    hidden_size: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct RawQwen3VlTextConfig {
    #[serde(default)]
    hidden_size: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct RawQwen3VlVisionConfig {
    #[serde(default)]
    patch_size: Option<usize>,
    #[serde(default)]
    temporal_patch_size: Option<usize>,
    #[serde(default)]
    spatial_merge_size: Option<usize>,
    #[serde(default)]
    in_channels: Option<usize>,
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    intermediate_size: Option<usize>,
    #[serde(default)]
    depth: Option<usize>,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    #[serde(default)]
    num_heads: Option<usize>,
    #[serde(default)]
    num_attention_heads: Option<usize>,
    #[serde(default)]
    num_position_embeddings: Option<usize>,
    #[serde(default)]
    out_hidden_size: Option<usize>,
    #[serde(default)]
    deepstack_visual_indexes: Option<Vec<usize>>,
}

/// Detect the tensor prefix (`vision_tower`, `model.visual`, or `visual`) used by a Qwen3-VL /
/// Qwen3.5-VL `SafeTensors` checkpoint.
#[must_use]
pub fn detect_qwen3_vl_safetensors_prefix(st: &SafeTensors) -> Option<&'static str> {
    for prefix in [PREFIX_VISION_TOWER, PREFIX_MODEL_VISUAL, PREFIX_VISUAL] {
        let patch_w = format!("{prefix}.patch_embed.proj.weight");
        let pos_w = format!("{prefix}.pos_embed.weight");
        let merger_w = format!("{prefix}.merger.linear_fc2.weight");
        if st.desc(&patch_w).is_some() && st.desc(&pos_w).is_some() && st.desc(&merger_w).is_some()
        {
            return Some(prefix);
        }
    }
    None
}

/// Inspect `SafeTensors` headers (and optional `config.json`) without decoding any weight bytes to
/// validate and build [`Qwen3VlVisionConfig`] if a Qwen3-VL / Qwen3.5-VL vision tower is present.
///
/// # Errors
/// Returns [`Error::Config`] if partial or malformed Qwen3-VL vision headers are detected.
pub fn parse_qwen3_vl_config_from_safetensors(
    st: &SafeTensors,
    raw_config_json: Option<&serde_json::Value>,
    fallback_out_hidden: usize,
) -> Result<Option<Qwen3VlVisionConfig>> {
    let Some(prefix) = detect_qwen3_vl_safetensors_prefix(st) else {
        return Ok(None);
    };
    let parsed_root: Option<RawQwen3VlRootConfig> = match raw_config_json {
        Some(val) => match serde_json::from_value(val.clone()) {
            Ok(root) => Some(root),
            Err(err) => {
                tracing::debug!(error = %err, "Qwen3-VL raw_config_json typed parse skipped");
                None
            }
        },
        None => None,
    };
    let vc = parsed_root.as_ref().and_then(|r| r.vision_config.as_ref());

    let patch_desc = st
        .desc(&format!("{prefix}.patch_embed.proj.weight"))
        .ok_or_else(|| Error::MissingTensor(format!("{prefix}.patch_embed.proj.weight")))?;
    let pos_desc = st
        .desc(&format!("{prefix}.pos_embed.weight"))
        .ok_or_else(|| Error::MissingTensor(format!("{prefix}.pos_embed.weight")))?;
    let fc1_desc = st
        .desc(&format!("{prefix}.blocks.0.mlp.linear_fc1.weight"))
        .ok_or_else(|| Error::MissingTensor(format!("{prefix}.blocks.0.mlp.linear_fc1.weight")))?;
    let merger_fc1_desc = st
        .desc(&format!("{prefix}.merger.linear_fc1.weight"))
        .ok_or_else(|| Error::MissingTensor(format!("{prefix}.merger.linear_fc1.weight")))?;
    let merger_fc2_desc = st
        .desc(&format!("{prefix}.merger.linear_fc2.weight"))
        .ok_or_else(|| Error::MissingTensor(format!("{prefix}.merger.linear_fc2.weight")))?;

    let hidden_size = vc
        .and_then(|v| v.hidden_size)
        .or_else(|| patch_desc.shape.first().copied())
        .ok_or_else(|| Error::Config("Missing Qwen3-VL vision hidden_size".to_owned()))?;
    let intermediate_size = vc
        .and_then(|v| v.intermediate_size)
        .or_else(|| fc1_desc.shape.first().copied())
        .ok_or_else(|| Error::Config("Missing Qwen3-VL vision intermediate_size".to_owned()))?;
    let num_position_embeddings = vc
        .and_then(|v| v.num_position_embeddings)
        .or_else(|| pos_desc.shape.first().copied())
        .ok_or_else(|| Error::Config("Missing Qwen3-VL num_position_embeddings".to_owned()))?;
    let out_hidden_size = vc
        .and_then(|v| v.out_hidden_size)
        .or_else(|| merger_fc2_desc.shape.first().copied())
        .or_else(|| {
            parsed_root
                .as_ref()
                .and_then(|r| r.text_config.as_ref().and_then(|t| t.hidden_size))
        })
        .or_else(|| parsed_root.as_ref().and_then(|r| r.hidden_size))
        .unwrap_or(fallback_out_hidden);

    let (inferred_patch, inferred_temporal) = infer_patch_and_temporal(&patch_desc.shape);
    let patch_size = vc.and_then(|v| v.patch_size).unwrap_or(inferred_patch);
    let temporal_patch_size = vc
        .and_then(|v| v.temporal_patch_size)
        .unwrap_or(inferred_temporal);

    let merged_in = merger_fc1_desc
        .shape
        .get(1)
        .copied()
        .unwrap_or_else(|| hidden_size.saturating_mul(4));
    let merge_sq = merged_in.div_euclid(hidden_size.max(1)).max(1);
    let spatial_merge_size = vc
        .and_then(|v| v.spatial_merge_size)
        .unwrap_or_else(|| merge_sq.isqrt().max(1));

    let mut counted_depth = 0_usize;
    while st
        .desc(&format!("{prefix}.blocks.{counted_depth}.norm1.weight"))
        .is_some()
    {
        counted_depth = counted_depth.saturating_add(1);
    }
    let depth = vc
        .and_then(|v| v.depth.or(v.num_hidden_layers))
        .unwrap_or(counted_depth);

    let default_heads = if hidden_size.is_multiple_of(64) {
        hidden_size.div_euclid(64)
    } else if hidden_size.is_multiple_of(72) {
        hidden_size.div_euclid(72)
    } else {
        12
    };
    let num_heads = vc
        .and_then(|v| v.num_heads.or(v.num_attention_heads))
        .unwrap_or(default_heads);

    let mut deepstack_visual_indexes = Vec::new();
    if let Some(indices) = vc.and_then(|v| v.deepstack_visual_indexes.as_ref()) {
        deepstack_visual_indexes.clone_from(indices);
    }
    let cfg = Qwen3VlVisionConfig {
        patch_size,
        temporal_patch_size,
        spatial_merge_size,
        in_channels: vc.and_then(|v| v.in_channels).unwrap_or(RGB_CHANNELS),
        hidden_size,
        intermediate_size,
        depth,
        num_heads,
        num_position_embeddings,
        out_hidden_size,
        layer_norm_eps: QWEN3_VL_DEFAULT_LN_EPS,
        rope_theta: QWEN3_VL_VISION_ROPE_THETA,
        image_mean: QWEN3_VL_DEFAULT_IMAGE_MEAN,
        image_std: QWEN3_VL_DEFAULT_IMAGE_STD,
        min_pixels: QWEN3_VL_DEFAULT_MIN_PIXELS,
        max_pixels: QWEN3_VL_DEFAULT_MAX_PIXELS,
        deepstack_visual_indexes,
    };
    cfg.validate()?;
    Ok(Some(cfg))
}

const fn infer_patch_and_temporal(shape: &[usize]) -> (usize, usize) {
    match *shape {
        // MLX Conv3d: [D, T, H, W, C]
        [_, t, h, w, c] if c == RGB_CHANNELS && h == w => (h, t),
        // PyTorch Conv3d: [D, C, T, H, W]
        [_, c, t, h, w] if c == RGB_CHANNELS && h == w => (h, t),
        _ => (16, 2),
    }
}

/// Fold a Conv3d `patch_embed.proj.weight` (MLX `[D, T, P, P, C]` or `PyTorch` `[D, C, T, P, P]`)
/// into static-image HWC `[D, P * P * C]` by summing across `t in 0..T`.
fn fold_conv3d_patch_weight_to_hwc(
    raw: &[f32],
    shape: &[usize],
    d: usize,
    t: usize,
    p: usize,
) -> Result<Vec<f32>> {
    let static_dim = p.saturating_mul(p).saturating_mul(RGB_CHANNELS);
    let expected_total = d.saturating_mul(t).saturating_mul(static_dim);
    if raw.len() != expected_total {
        return Err(Error::InvalidShape(format!(
            "Qwen3Vl patch_embed.proj.weight len {} != expected {expected_total} (shape {shape:?})",
            raw.len()
        )));
    }
    let mut folded = vec![0.0_f32; d.saturating_mul(static_dim)];
    let is_mlx_layout = matches!(shape, &[d0, t0, h0, w0, c0] if d0 == d && t0 == t && h0 == p && w0 == p && c0 == RGB_CHANNELS);
    let is_pt_layout = matches!(shape, &[d0, c0, t0, h0, w0] if d0 == d && c0 == RGB_CHANNELS && t0 == t && h0 == p && w0 == p)
        || matches!(shape, &[d0, flat] if d0 == d && flat == t.saturating_mul(static_dim));

    if is_mlx_layout {
        for o in 0..d {
            let dst_base = o.saturating_mul(static_dim);
            for ti in 0..t {
                let src_base = o
                    .saturating_mul(t)
                    .saturating_add(ti)
                    .saturating_mul(static_dim);
                let (Some(dst_row), Some(src_row)) = (
                    folded.get_mut(dst_base..dst_base.saturating_add(static_dim)),
                    raw.get(src_base..src_base.saturating_add(static_dim)),
                ) else {
                    return Err(Error::InvalidShape("MLX Conv3d fold slice OOB".to_owned()));
                };
                for (acc, &val) in dst_row.iter_mut().zip(src_row.iter()) {
                    *acc += val;
                }
            }
        }
        return Ok(folded);
    }

    if is_pt_layout {
        let pp = p.saturating_mul(p);
        for o in 0..d {
            let dst_base = o.saturating_mul(static_dim);
            for c in 0..RGB_CHANNELS {
                for ti in 0..t {
                    let src_plane = ((o.saturating_mul(RGB_CHANNELS).saturating_add(c))
                        .saturating_mul(t)
                        .saturating_add(ti))
                    .saturating_mul(pp);
                    for py in 0..p {
                        for px in 0..p {
                            let src_idx = src_plane
                                .saturating_add(py.saturating_mul(p))
                                .saturating_add(px);
                            let dst_idx = dst_base
                                .saturating_add(
                                    py.saturating_mul(p)
                                        .saturating_add(px)
                                        .saturating_mul(RGB_CHANNELS),
                                )
                                .saturating_add(c);
                            let val = raw.get(src_idx).copied().ok_or_else(|| {
                                Error::InvalidShape("PyTorch Conv3d fold src OOB".to_owned())
                            })?;
                            let slot = folded.get_mut(dst_idx).ok_or_else(|| {
                                Error::InvalidShape("PyTorch Conv3d fold dst OOB".to_owned())
                            })?;
                            *slot += val;
                        }
                    }
                }
            }
        }
        return Ok(folded);
    }

    Err(Error::InvalidShape(format!(
        "Unsupported Qwen3Vl patch_embed.proj.weight shape {shape:?} (expected [{d},{t},{p},{p},3] or [{d},3,{t},{p},{p}])"
    )))
}

fn load_st_layernorm(st: &SafeTensors, prefix: &str, dim: usize) -> Result<Qwen3VlLayerNorm> {
    let weight = load_st_f32_exact(st, &format!("{prefix}.weight"), dim)?;
    let bias = load_st_f32_exact(st, &format!("{prefix}.bias"), dim)?;
    Ok(Qwen3VlLayerNorm { weight, bias })
}

/// Load a complete [`Qwen3VlVisionEncoder`] from a `SafeTensors` archive.
///
/// # Errors
/// Returns [`Error`] if any required vision tensor is missing or has an invalid shape.
pub fn load_qwen3_vl_from_safetensors(
    st: &SafeTensors,
    config: Qwen3VlVisionConfig,
    quant_gs: usize,
) -> Result<Qwen3VlVisionEncoder> {
    config.validate()?;
    let prefix = detect_qwen3_vl_safetensors_prefix(st).ok_or_else(|| {
        Error::Tensor("SafeTensors archive contains no Qwen3-VL vision tower".to_owned())
    })?;
    let d = config.hidden_size;
    let inter = config.intermediate_size;
    let merged_dim = config.merged_dim();
    let out_d = config.out_hidden_size;
    let static_dim = config
        .patch_size
        .saturating_mul(config.patch_size)
        .saturating_mul(RGB_CHANNELS);

    let patch_w_name = format!("{prefix}.patch_embed.proj.weight");
    let patch_desc = st
        .desc(&patch_w_name)
        .ok_or_else(|| Error::MissingTensor(patch_w_name.clone()))?;
    let raw_patch_w = load_tensor_as_f32(st, &patch_w_name)?;
    let folded_patch_w = fold_conv3d_patch_weight_to_hwc(
        &raw_patch_w,
        &patch_desc.shape,
        d,
        config.temporal_patch_size,
        config.patch_size,
    )?;
    let patch_bias_tensor = format!("{prefix}.patch_embed.proj.bias");
    let patch_b = if st.desc(&patch_bias_tensor).is_some() {
        Some(load_st_f32_exact(st, &patch_bias_tensor, d)?)
    } else {
        None
    };
    let patch_proj_static = Linear::new(static_dim, d, folded_patch_w, patch_b);

    let pos_embed = load_st_f32_exact(
        st,
        &format!("{prefix}.pos_embed.weight"),
        config.num_position_embeddings.saturating_mul(d),
    )?;

    let mut blocks = Vec::with_capacity(config.depth);
    for l in 0..config.depth {
        let bp = format!("{prefix}.blocks.{l}");
        let norm1 = load_st_layernorm(st, &format!("{bp}.norm1"), d)?;
        let qkv = load_st_linear(
            st,
            &format!("{bp}.attn.qkv"),
            d,
            d.saturating_mul(3),
            true,
            quant_gs,
        )?;
        let proj = load_st_linear(st, &format!("{bp}.attn.proj"), d, d, true, quant_gs)?;
        let norm2 = load_st_layernorm(st, &format!("{bp}.norm2"), d)?;
        let mlp_fc1 = load_st_linear(
            st,
            &format!("{bp}.mlp.linear_fc1"),
            d,
            inter,
            true,
            quant_gs,
        )?;
        let mlp_fc2 = load_st_linear(
            st,
            &format!("{bp}.mlp.linear_fc2"),
            inter,
            d,
            true,
            quant_gs,
        )?;
        blocks.push(Qwen3VlVisionBlock {
            norm1,
            qkv,
            proj,
            norm2,
            mlp_fc1,
            mlp_fc2,
        });
    }

    let merger = Qwen3VlPatchMerger {
        use_postshuffle_norm: false,
        norm: load_st_layernorm(st, &format!("{prefix}.merger.norm"), d)?,
        linear_fc1: load_st_linear(
            st,
            &format!("{prefix}.merger.linear_fc1"),
            merged_dim,
            merged_dim,
            true,
            quant_gs,
        )?,
        linear_fc2: load_st_linear(
            st,
            &format!("{prefix}.merger.linear_fc2"),
            merged_dim,
            out_d,
            true,
            quant_gs,
        )?,
    };

    let mut deepstack_mergers = Vec::new();
    for (ds_i, &layer_index) in config.deepstack_visual_indexes.iter().enumerate() {
        let dp = format!("{prefix}.deepstack_merger_list.{ds_i}");
        if st.desc(&format!("{dp}.norm.weight")).is_some() {
            deepstack_mergers.push(Qwen3VlDeepstackMerger {
                layer_index,
                merger: Qwen3VlPatchMerger {
                    use_postshuffle_norm: true,
                    norm: load_st_layernorm(st, &format!("{dp}.norm"), merged_dim)?,
                    linear_fc1: load_st_linear(
                        st,
                        &format!("{dp}.linear_fc1"),
                        merged_dim,
                        merged_dim,
                        true,
                        quant_gs,
                    )?,
                    linear_fc2: load_st_linear(
                        st,
                        &format!("{dp}.linear_fc2"),
                        merged_dim,
                        out_d,
                        true,
                        quant_gs,
                    )?,
                },
            });
        }
    }

    Qwen3VlVisionEncoder::new(
        config,
        Qwen3VlVisionWeights {
            patch_proj_static,
            pos_embed,
            blocks,
            merger,
            deepstack_mergers,
        },
    )
}

/// Fold GGUF Conv2d temporal-split patch weights (`[P, P, 3, D]` in GGUF ne0..ne3 = row-major
/// `[D, 3, P, P]`) into canonical HWC `[D, P * P * 3]`.
fn fold_gguf_patch_weights_to_hwc(
    w0: &[f32],
    w1: Option<&[f32]>,
    d: usize,
    p: usize,
) -> Result<Vec<f32>> {
    let pp = p.saturating_mul(p);
    let static_dim = pp.saturating_mul(RGB_CHANNELS);
    let expected = d.saturating_mul(static_dim);
    if w0.len() != expected {
        return Err(Error::InvalidShape(format!(
            "GGUF patch_embd.weight len {} != expected {expected}",
            w0.len()
        )));
    }
    if let Some(second) = w1
        && second.len() != expected
    {
        return Err(Error::InvalidShape(format!(
            "GGUF patch_embd.weight.1 len {} != expected {expected}",
            second.len()
        )));
    }
    let mut folded = vec![0.0_f32; expected];
    for o in 0..d {
        let dst_base = o.saturating_mul(static_dim);
        for c in 0..RGB_CHANNELS {
            let src_plane = o
                .saturating_mul(RGB_CHANNELS)
                .saturating_add(c)
                .saturating_mul(pp);
            for py in 0..p {
                for px in 0..p {
                    let src_idx = src_plane
                        .saturating_add(py.saturating_mul(p))
                        .saturating_add(px);
                    let dst_idx = dst_base
                        .saturating_add(
                            py.saturating_mul(p)
                                .saturating_add(px)
                                .saturating_mul(RGB_CHANNELS),
                        )
                        .saturating_add(c);
                    let v0 = w0
                        .get(src_idx)
                        .copied()
                        .ok_or_else(|| Error::InvalidShape("GGUF patch_embd w0 OOB".to_owned()))?;
                    let v1 = match w1 {
                        Some(second) => second.get(src_idx).copied().ok_or_else(|| {
                            Error::InvalidShape("GGUF patch_embd w1 OOB".to_owned())
                        })?,
                        None => 0.0_f32,
                    };
                    let slot = folded.get_mut(dst_idx).ok_or_else(|| {
                        Error::InvalidShape("GGUF patch_embd folded dst OOB".to_owned())
                    })?;
                    *slot = v0 + v1;
                }
            }
        }
    }
    Ok(folded)
}

fn load_gguf_layernorm(
    store: &GgufMappedStore,
    prefix: &str,
    dim: usize,
) -> Result<Qwen3VlLayerNorm> {
    let weight = load_gguf_tensor_f32_exact(store, &format!("{prefix}.weight"), dim)?;
    let bias = match load_gguf_optional_f32(store, &format!("{prefix}.bias"), dim)? {
        Some(b) => b,
        None => vec![0.0_f32; dim],
    };
    Ok(Qwen3VlLayerNorm { weight, bias })
}

fn parse_gguf_f32_array3(store: &GgufMappedStore, key: &str, default: [f32; 3]) -> [f32; 3] {
    let Some(GgufMetadataValue::Array(items)) = store.metadata().get(key) else {
        return default;
    };
    if items.len() != 3 {
        return default;
    }
    let mut out = default;
    for (slot, item) in out.iter_mut().zip(items.iter()) {
        if let GgufMetadataValue::F32(v) = item {
            *slot = *v;
        }
    }
    out
}

fn parse_gguf_deepstack_layers(store: &GgufMappedStore) -> Vec<usize> {
    let Some(GgufMetadataValue::Array(items)) =
        store.metadata().get("clip.vision.is_deepstack_layers")
    else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        if matches!(item, GgufMetadataValue::Bool(true)) {
            out.push(idx);
        }
    }
    out
}

/// Load a complete [`Qwen3VlVisionEncoder`] from a `qwen3vl_merger` GGUF `mmproj` store.
///
/// # Errors
/// Returns [`Error`] if metadata or any required tensor is missing or has an incompatible shape.
pub fn load_qwen3_vl_from_gguf(
    store: &GgufMappedStore,
    base_cfg: &crate::vision::VisionConfig,
    layer_norm_eps: f32,
) -> Result<Qwen3VlVisionEncoder> {
    let d = base_cfg.hidden_size;
    let inter = base_cfg.intermediate_size;
    let out_d = base_cfg.out_hidden_size;
    let p = base_cfg.patch_size;
    let merge = base_cfg.spatial_merge_size.max(2);
    let merged_dim = d.saturating_mul(merge).saturating_mul(merge);
    let static_dim = p.saturating_mul(p).saturating_mul(RGB_CHANNELS);

    let pos_desc = store
        .tensors()
        .get("v.position_embd.weight")
        .ok_or_else(|| Error::MissingTensor("v.position_embd.weight".to_owned()))?;
    let pos_elems: usize = pos_desc
        .dimensions
        .iter()
        .try_fold(1_usize, |acc, &dim_u64| {
            let du =
                usize::try_from(dim_u64).map_err(|err| Error::InvalidShape(err.to_string()))?;
            acc.checked_mul(du)
                .ok_or_else(|| Error::InvalidShape("GGUF position_embd overflow".to_owned()))
        })?;
    if !pos_elems.is_multiple_of(d) {
        return Err(Error::InvalidShape(format!(
            "GGUF v.position_embd.weight elements {pos_elems} not divisible by hidden_size {d}"
        )));
    }
    let num_position_embeddings = pos_elems.div_euclid(d);
    let deepstack_visual_indexes = parse_gguf_deepstack_layers(store);

    let config = Qwen3VlVisionConfig {
        patch_size: p,
        temporal_patch_size: base_cfg.temporal_patch_size.max(1),
        spatial_merge_size: merge,
        in_channels: RGB_CHANNELS,
        hidden_size: d,
        intermediate_size: inter,
        depth: base_cfg.num_hidden_layers,
        num_heads: base_cfg.num_attention_heads,
        num_position_embeddings,
        out_hidden_size: out_d,
        layer_norm_eps,
        rope_theta: QWEN3_VL_VISION_ROPE_THETA,
        image_mean: parse_gguf_f32_array3(
            store,
            "clip.vision.image_mean",
            QWEN3_VL_DEFAULT_IMAGE_MEAN,
        ),
        image_std: parse_gguf_f32_array3(
            store,
            "clip.vision.image_std",
            QWEN3_VL_DEFAULT_IMAGE_STD,
        ),
        min_pixels: QWEN3_VL_DEFAULT_MIN_PIXELS,
        max_pixels: QWEN3_VL_DEFAULT_MAX_PIXELS,
        deepstack_visual_indexes: deepstack_visual_indexes.clone(),
    };
    config.validate()?;

    let w0_name = if store.tensors().contains_key("v.patch_embd.weight") {
        "v.patch_embd.weight"
    } else {
        "v.patch_embd.weight.0"
    };
    let w0 = load_gguf_tensor_f32_exact(store, w0_name, d.saturating_mul(static_dim))?;
    let w1 = load_gguf_optional_f32(store, "v.patch_embd.weight.1", d.saturating_mul(static_dim))?;
    let folded_patch = fold_gguf_patch_weights_to_hwc(&w0, w1.as_deref(), d, p)?;
    let patch_b = load_gguf_optional_f32(store, "v.patch_embd.bias", d)?;
    let patch_proj_static = Linear::new(static_dim, d, folded_patch, patch_b);

    let pos_embed = load_gguf_tensor_f32_exact(store, "v.position_embd.weight", pos_elems)?;

    let mut blocks = Vec::with_capacity(config.depth);
    for l in 0..config.depth {
        let bp = format!("v.blk.{l}");
        let norm1 = load_gguf_layernorm(store, &format!("{bp}.ln1"), d)?;
        let qkv = load_gguf_linear(store, &format!("{bp}.attn_qkv"), d, d.saturating_mul(3))?;
        let proj = load_gguf_linear(store, &format!("{bp}.attn_out"), d, d)?;
        let norm2 = load_gguf_layernorm(store, &format!("{bp}.ln2"), d)?;
        let mlp_fc1 = load_gguf_linear(store, &format!("{bp}.ffn_up"), d, inter)?;
        let mlp_fc2 = load_gguf_linear(store, &format!("{bp}.ffn_down"), inter, d)?;
        blocks.push(Qwen3VlVisionBlock {
            norm1,
            qkv,
            proj,
            norm2,
            mlp_fc1,
            mlp_fc2,
        });
    }

    let merger_norm = if store.tensors().contains_key("v.post_ln.weight") {
        load_gguf_layernorm(store, "v.post_ln", d)?
    } else {
        Qwen3VlLayerNorm {
            weight: vec![1.0_f32; d],
            bias: vec![0.0_f32; d],
        }
    };
    let merger = Qwen3VlPatchMerger {
        use_postshuffle_norm: false,
        norm: merger_norm,
        linear_fc1: load_gguf_linear(store, "mm.0", merged_dim, merged_dim)?,
        linear_fc2: load_gguf_linear(store, "mm.2", merged_dim, out_d)?,
    };

    let mut deepstack_mergers = Vec::new();
    for layer_index in deepstack_visual_indexes {
        let dp = format!("v.deepstack.{layer_index}");
        if store.tensors().contains_key(&format!("{dp}.norm.weight")) {
            deepstack_mergers.push(Qwen3VlDeepstackMerger {
                layer_index,
                merger: Qwen3VlPatchMerger {
                    use_postshuffle_norm: true,
                    norm: load_gguf_layernorm(store, &format!("{dp}.norm"), merged_dim)?,
                    linear_fc1: load_gguf_linear(
                        store,
                        &format!("{dp}.fc1"),
                        merged_dim,
                        merged_dim,
                    )?,
                    linear_fc2: load_gguf_linear(store, &format!("{dp}.fc2"), merged_dim, out_d)?,
                },
            });
        }
    }

    Qwen3VlVisionEncoder::new(
        config,
        Qwen3VlVisionWeights {
            patch_proj_static,
            pos_embed,
            blocks,
            merger,
            deepstack_mergers,
        },
    )
}
