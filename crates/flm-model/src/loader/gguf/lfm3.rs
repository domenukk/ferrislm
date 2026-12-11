//! `LiquidAI/LFM3` (`lfm3` / `d1-Omni-2B`) GGUF spec synthesis, short-conv loading,
//! per-head sigmoid `attn_gate`, sandwich norms, and `rope_freqs.weight` frequency divisors.

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, Error,
    GqaRopeMode, GqaSpec, HeadCount, LayerIdx, LayerPlan, Mamba2Spec, MlpKind, MlpSpec, ModelSpec,
    NormKind, NormSpec, QuantScheme, ResidencyPolicy, Result, RopeScaling, RopeSpec, RopeStyle,
    WindowSize,
    sampling::f64_to_f32_lossy,
    spec::{FULL_ROTARY_FACTOR, Lfm3ConvSpec, Lfm3Modality, PerLayerRopeEntry, ZeroTailRopeSpec},
};
use flm_safetensors::{GgufMappedStore, GgufMetadataValue as MV};
use gpu_compute::ComputeDevice;

use super::io::{
    load_float_vec, load_quant_lin_deferred_shared, load_rmsnorm, missing_gguf_tensor,
};
use crate::{
    arch::lfm3::DEFAULT_LFM3_CONV_L_CACHE,
    model::{AttentionModule, CustomLayerRope, Lfm3ShortConvWeights},
    modules::{norm::RmsNorm, recurrent::Mamba2LayerWeights},
};

type GgufMetaMap = BTreeMap<String, MV>;

pub(super) const ARCH_LFM3: &str = "lfm3";
const DEFAULT_LFM3_ROPE_THETA: f64 = 1_000_000.0;
const DEFAULT_LFM3_SWA_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_LFM3_RMS_EPS: f64 = 1e-5;
const DEFAULT_QUANT_GS: usize = 64;
const SHORT_CONV_D_STATE: usize = 1;
const SHORT_CONV_IN_PROJ_MULT: usize = 3;
const ZERO_TAIL_FREQ_FACTOR_THRESHOLD: f32 = 1.0e20;
const ZERO_F32: f32 = 0.0;
const ONE_F32: f32 = 1.0;
const ONE_F64: f64 = 1.0;
const PAIR_WIDTH: usize = 2;

const SFX_HEAD_COUNT: &str = "attention.head_count";
const SFX_HEAD_COUNT_KV: &str = "attention.head_count_kv";
const SFX_KEY_LEN: &str = "attention.key_length";
const SFX_SLIDING_WINDOW: &str = "attention.sliding_window";
const SFX_SLIDING_WINDOW_PATTERN: &str = "attention.sliding_window_pattern";
const SFX_ROPE_FREQ: &str = "rope.freq_base";
const SFX_ROPE_FREQ_SWA: &str = "rope.freq_base_swa";
const SFX_SHORTCONV_L_CACHE: &str = "shortconv.l_cache";
const SFX_FFN_LEN: &str = "feed_forward_length";
const SFX_RMS_EPS: &str = "attention.layer_norm_rms_epsilon";
const SFX_DECISION_TYPE: &str = "decision.type";

const TENSOR_ROPE_FREQS: &str = "rope_freqs.weight";
pub(super) const SFX_GGUF_ATTN_GATE: &str = "attn_gate.weight";
pub(super) const SFX_GGUF_POST_ATTN_NORM: &str = "post_attention_norm.weight";
pub(super) const SFX_GGUF_FFN_NORM: &str = "ffn_norm.weight";
pub(super) const SFX_GGUF_POST_FFW_NORM: &str = "post_ffw_norm.weight";
const SFX_SHORTCONV_IN_PROJ: &str = "shortconv.in_proj.weight";
const SFX_SHORTCONV_CONV: &str = "shortconv.conv.weight";
const SFX_SHORTCONV_CONV_BIAS: &str = "shortconv.conv.bias";
const SFX_SHORTCONV_OUT_PROJ: &str = "shortconv.out_proj.weight";

/// Extract a per-layer `usize` vector from a GGUF scalar or integer array metadata key.
pub(super) fn meta_usize_vec(
    meta: &GgufMetaMap,
    arch: &str,
    sfx: &str,
    num_layers: usize,
) -> Result<Option<Vec<usize>>> {
    let key = format!("{arch}.{sfx}");
    let Some(val) = meta.get(&key) else {
        return Ok(None);
    };
    let parsed = match val {
        MV::U32(v) => {
            vec![usize::try_from(*v).map_err(|e| Error::Config(e.to_string()))?; num_layers]
        }
        MV::U64(v) => {
            vec![usize::try_from(*v).map_err(|e| Error::Config(e.to_string()))?; num_layers]
        }
        MV::I32(v) if *v >= 0 => {
            vec![usize::try_from(*v).map_err(|e| Error::Config(e.to_string()))?; num_layers]
        }
        MV::U32Array(arr) => arr
            .iter()
            .map(|&v| usize::try_from(v).map_err(|e| Error::Config(format!("'{key}': {e}"))))
            .collect::<Result<Vec<_>>>()?,
        MV::U64Array(arr) => arr
            .iter()
            .map(|&v| usize::try_from(v).map_err(|e| Error::Config(format!("'{key}': {e}"))))
            .collect::<Result<Vec<_>>>()?,
        MV::I32Array(arr) => arr
            .iter()
            .map(|&v| {
                if v < 0 {
                    return Err(Error::Config(format!(
                        "GGUF '{key}' contains negative value {v}"
                    )));
                }
                usize::try_from(v).map_err(|e| Error::Config(format!("'{key}': {e}")))
            })
            .collect::<Result<Vec<_>>>()?,
        MV::Array(arr) => arr
            .iter()
            .map(|elem| match elem {
                MV::U32(v) => usize::try_from(*v).map_err(|e| Error::Config(e.to_string())),
                MV::U64(v) => usize::try_from(*v).map_err(|e| Error::Config(e.to_string())),
                MV::I32(v) if *v >= 0 => {
                    usize::try_from(*v).map_err(|e| Error::Config(e.to_string()))
                }
                other => Err(Error::Config(format!(
                    "GGUF '{key}' expected integer element, got {other:?}"
                ))),
            })
            .collect::<Result<Vec<_>>>()?,
        other => {
            return Err(Error::Config(format!(
                "GGUF '{key}' expected scalar or integer array, got {other:?}"
            )));
        }
    };
    if parsed.len() != num_layers {
        return Err(Error::Config(format!(
            "GGUF '{key}' array length {} != block_count {num_layers}",
            parsed.len()
        )));
    }
    Ok(Some(parsed))
}

/// Extract a per-layer `bool` pattern vector from a GGUF bool/int array key (returns `Ok(None)`
/// if the key is a scalar period integer rather than a per-layer array).
pub(super) fn meta_bool_array(
    meta: &GgufMetaMap,
    arch: &str,
    sfx: &str,
    num_layers: usize,
) -> Result<Option<Vec<bool>>> {
    let key = format!("{arch}.{sfx}");
    let Some(val) = meta.get(&key) else {
        return Ok(None);
    };
    let parsed = match val {
        MV::BoolArray(arr) => arr.clone(),
        MV::U8Array(arr) => arr.iter().map(|&v| v != 0).collect(),
        MV::U32Array(arr) => arr.iter().map(|&v| v != 0).collect(),
        MV::I32Array(arr) => arr.iter().map(|&v| v != 0).collect(),
        MV::Array(arr) => arr
            .iter()
            .map(|elem| match elem {
                MV::Bool(b) => Ok(*b),
                MV::U8(v) => Ok(*v != 0),
                MV::U32(v) => Ok(*v != 0),
                MV::I32(v) => Ok(*v != 0),
                other => Err(Error::Config(format!(
                    "GGUF '{key}' expected bool element, got {other:?}"
                ))),
            })
            .collect::<Result<Vec<_>>>()?,
        MV::U32(_) | MV::U64(_) | MV::I32(_) => return Ok(None),
        other => {
            return Err(Error::Config(format!(
                "GGUF '{key}' expected bool array or period integer, got {other:?}"
            )));
        }
    };
    if parsed.len() != num_layers {
        return Err(Error::Config(format!(
            "GGUF '{key}' bool array length {} != block_count {num_layers}",
            parsed.len()
        )));
    }
    Ok(Some(parsed))
}

fn meta_usize_scalar(meta: &GgufMetaMap, arch: &str, sfx: &str) -> Result<Option<usize>> {
    let key = format!("{arch}.{sfx}");
    match meta.get(&key) {
        None => Ok(None),
        Some(MV::U32(v)) => usize::try_from(*v)
            .map(Some)
            .map_err(|e| Error::Config(format!("'{key}': {e}"))),
        Some(MV::U64(v)) => usize::try_from(*v)
            .map(Some)
            .map_err(|e| Error::Config(format!("'{key}': {e}"))),
        Some(MV::I32(v)) if *v >= 0 => usize::try_from(*v)
            .map(Some)
            .map_err(|e| Error::Config(format!("'{key}': {e}"))),
        Some(other) => Err(Error::Config(format!(
            "GGUF '{key}' expected scalar integer, got {other:?}"
        ))),
    }
}

fn meta_f64_scalar(meta: &GgufMetaMap, arch: &str, sfx: &str) -> Result<Option<f64>> {
    let key = format!("{arch}.{sfx}");
    match meta.get(&key) {
        None => Ok(None),
        Some(MV::F32(v)) => Ok(Some(f64::from(*v))),
        Some(MV::F64(v)) => Ok(Some(*v)),
        Some(MV::U32(v)) => Ok(Some(f64::from(*v))),
        Some(MV::I32(v)) => Ok(Some(f64::from(*v))),
        Some(other) => Err(Error::Config(format!(
            "GGUF '{key}' expected numeric scalar, got {other:?}"
        ))),
    }
}

fn detect_gguf_lfm3_modality(meta: &GgufMetaMap, arch: &str) -> Lfm3Modality {
    if let Some(MV::String(dt)) = meta.get(&format!("{arch}.{SFX_DECISION_TYPE}"))
        && dt.to_ascii_lowercase().contains("omni")
    {
        return Lfm3Modality::Omni;
    }
    if let Some(MV::StringArray(tags)) = meta.get("general.tags") {
        let has_audio = tags.iter().any(|t| t.eq_ignore_ascii_case("audio"));
        let has_mm = tags
            .iter()
            .any(|t| t.eq_ignore_ascii_case("multimodal") || t.eq_ignore_ascii_case("any-to-any"));
        if has_mm {
            return Lfm3Modality::Omni;
        }
        if has_audio {
            return Lfm3Modality::Audio;
        }
    }
    Lfm3Modality::Text
}

/// Build a canonical [`ModelSpec`] for a `LiquidAI/LFM3` GGUF checkpoint (`d1-Omni-2B-Q8_0.gguf`).
///
/// Maps `head_count_kv[l] == 0` to `LFM3` causal short-conv (`Mamba2` state slot with width
/// `shortconv.l_cache`), `sliding_window_pattern[l] == true` to sliding-window GQA using
/// `rope.freq_base_swa`, and `sliding_window_pattern[l] == false` to global full-attention GQA
/// using `rope.freq_base`.
///
/// # Errors
/// Returns [`Error::Config`] on malformed or missing `LFM3` GGUF hyperparameters.
pub(super) fn build_lfm3_gguf_spec(
    arch: &str,
    dims: &Dims,
    meta: &GgufMetaMap,
) -> Result<ModelSpec> {
    let n_layers = dims.num_hidden_layers;
    let q_heads = meta_usize_scalar(meta, arch, SFX_HEAD_COUNT)?.ok_or_else(|| {
        Error::Config(format!(
            "GGUF LFM3 missing required '{arch}.{SFX_HEAD_COUNT}'"
        ))
    })?;
    if q_heads == 0 {
        return Err(Error::Config(format!(
            "GGUF LFM3 '{arch}.{SFX_HEAD_COUNT}' must be > 0"
        )));
    }
    let kv_per_layer = meta_usize_vec(meta, arch, SFX_HEAD_COUNT_KV, n_layers)?
        .unwrap_or_else(|| vec![q_heads; n_layers]);
    let default_hd = dims
        .hidden_size
        .checked_div(q_heads)
        .filter(|&d| d > 0)
        .ok_or_else(|| {
            Error::Config(format!(
                "GGUF LFM3 hidden_size {} not divisible by head_count {q_heads}",
                dims.hidden_size
            ))
        })?;
    let hd_per_layer = meta_usize_vec(meta, arch, SFX_KEY_LEN, n_layers)?
        .unwrap_or_else(|| vec![default_hd; n_layers]);
    let swa_window = meta_usize_scalar(meta, arch, SFX_SLIDING_WINDOW)?.filter(|&w| w > 0);
    let swa_pattern = meta_bool_array(meta, arch, SFX_SLIDING_WINDOW_PATTERN, n_layers)?
        .unwrap_or_else(|| vec![false; n_layers]);
    let l_cache = meta_usize_scalar(meta, arch, SFX_SHORTCONV_L_CACHE)?
        .filter(|&k| k >= 2)
        .unwrap_or(DEFAULT_LFM3_CONV_L_CACHE);
    let ffn_len = meta_usize_scalar(meta, arch, SFX_FFN_LEN)?.ok_or_else(|| {
        Error::Config(format!("GGUF LFM3 missing required '{arch}.{SFX_FFN_LEN}'"))
    })?;
    if ffn_len == 0 {
        return Err(Error::Config(format!(
            "GGUF LFM3 '{arch}.{SFX_FFN_LEN}' must be > 0"
        )));
    }
    let eps = meta_f64_scalar(meta, arch, SFX_RMS_EPS)?.unwrap_or(DEFAULT_LFM3_RMS_EPS);
    let freq_base = meta_f64_scalar(meta, arch, SFX_ROPE_FREQ)?.unwrap_or(DEFAULT_LFM3_ROPE_THETA);
    let freq_base_swa =
        meta_f64_scalar(meta, arch, SFX_ROPE_FREQ_SWA)?.unwrap_or(DEFAULT_LFM3_SWA_ROPE_THETA);

    let mut attn_cfgs: Vec<AttentionSpec> = vec![AttentionSpec::Mamba2(Mamba2Spec {
        num_heads: HeadCount::new(1),
        head_dim: dims.hidden_size,
        d_state: SHORT_CONV_D_STATE,
        conv_kernel_size: l_cache,
    })];
    let mut layers = Vec::with_capacity(n_layers);
    let mut per_layer_rope = Vec::with_capacity(n_layers);

    for l in 0..n_layers {
        let kv_h = *kv_per_layer
            .get(l)
            .ok_or_else(|| Error::Config(format!("LFM3 kv_per_layer OOB at {l}")))?;
        let hd = *hd_per_layer
            .get(l)
            .ok_or_else(|| Error::Config(format!("LFM3 hd_per_layer OOB at {l}")))?;
        let is_swa = *swa_pattern
            .get(l)
            .ok_or_else(|| Error::Config(format!("LFM3 swa_pattern OOB at {l}")))?;

        if kv_h == 0 {
            layers.push(LayerPlan {
                layer_idx: LayerIdx::new(l),
                attention: AttentionKind::Mamba2,
                attn_cfg: CfgIdx::new(0),
                mlp: MlpKind::Dense,
                mlp_cfg: CfgIdx::new(0),
            });
            per_layer_rope.push(None);
        } else {
            if hd == 0 {
                return Err(Error::Config(format!(
                    "GGUF LFM3 layer {l} head_dim must be > 0"
                )));
            }
            let sw = if is_swa {
                swa_window.map(WindowSize::new)
            } else {
                None
            };
            let gqa_spec = AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(q_heads),
                kv_heads: HeadCount::new(kv_h),
                head_dim: hd,
                qkv_bias: false,
                qk_norm: Some(NormKind::RmsNorm),
                sliding_window: sw,
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            });
            let cfg_idx = if let Some(pos) = attn_cfgs.iter().position(|c| c == &gqa_spec) {
                pos
            } else {
                attn_cfgs.push(gqa_spec);
                attn_cfgs.len() - 1
            };
            let cfg_u16 = u16::try_from(cfg_idx)
                .map_err(|e| Error::Config(format!("LFM3 attn_cfg index overflow: {e}")))?;
            layers.push(LayerPlan {
                layer_idx: LayerIdx::new(l),
                attention: AttentionKind::Gqa,
                attn_cfg: CfgIdx::new(cfg_u16),
                mlp: MlpKind::Dense,
                mlp_cfg: CfgIdx::new(0),
            });
            per_layer_rope.push(Some(PerLayerRopeEntry {
                theta: if is_swa { freq_base_swa } else { freq_base },
                partial_rotary_factor: FULL_ROTARY_FACTOR,
                zero_tail: false,
                scaling: RopeScaling::None,
            }));
        }
    }

    let mut quirks = ArchQuirks::for_arch(ArchId::LFM3);
    let ext = quirks.extensions_mut();
    ext.lfm3 = Some(Lfm3ConvSpec {
        conv_l_cache: l_cache,
        use_sandwich_norm: true,
        modality: detect_gguf_lfm3_modality(meta, arch),
    });
    ext.zero_tail_rope = Some(ZeroTailRopeSpec {
        zero_tail_partial_rope: true,
        per_layer: per_layer_rope,
    });

    let spec = ModelSpec {
        arch: ArchId::LFM3,
        dims: *dims,
        layers,
        attn_cfgs,
        mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate: ffn_len,
            act: ActKind::Swiglu,
        })],
        rope: RopeSpec {
            theta: freq_base,
            style: RopeStyle::Neox,
            partial_rotary_factor: FULL_ROTARY_FACTOR,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::Affine8Bit {
            group_size: DEFAULT_QUANT_GS,
        },
        residency: ResidencyPolicy::Resident,
        quirks,
    };
    spec.validate_streaming()?;
    Ok(spec)
}

/// Load `blk.{layer_idx}.shortconv.{in_proj,conv,out_proj}.weight` from a GGUF store into
/// [`Lfm3ShortConvWeights`] plus a sizing-only [`AttentionModule::Mamba2`] placeholder.
///
/// # Errors
/// Returns [`Error`] if any short-conv tensor is missing or mis-shaped.
pub(super) fn load_gguf_lfm3_short_conv(
    store: &Arc<GgufMappedStore>,
    context: &Arc<dyn ComputeDevice>,
    layer_idx: usize,
    hidden: usize,
    conv_kernel: usize,
    hadamard: Option<&Arc<flm_quant::PrismHadamardMetadata>>,
) -> Result<(AttentionModule, Lfm3ShortConvWeights)> {
    let in_name = format!("blk.{layer_idx}.{SFX_SHORTCONV_IN_PROJ}");
    let conv_name = format!("blk.{layer_idx}.{SFX_SHORTCONV_CONV}");
    let bias_name = format!("blk.{layer_idx}.{SFX_SHORTCONV_CONV_BIAS}");
    let out_name = format!("blk.{layer_idx}.{SFX_SHORTCONV_OUT_PROJ}");

    let in_desc = store
        .tensors()
        .get(&in_name)
        .ok_or_else(|| missing_gguf_tensor(&in_name))?;
    let in_out_rows = match in_desc.dimensions.as_slice() {
        [in_f, out_f] => {
            let actual_in = usize::try_from(*in_f).map_err(|e| Error::Tensor(e.to_string()))?;
            if actual_in != hidden {
                return Err(Error::InvalidShape(format!(
                    "GGUF '{in_name}' in_features {actual_in} != hidden_size {hidden}"
                )));
            }
            usize::try_from(*out_f).map_err(|e| Error::Tensor(e.to_string()))?
        }
        dims => {
            return Err(Error::InvalidShape(format!(
                "GGUF '{in_name}' dims {dims:?} incompatible with hidden_size {hidden}"
            )));
        }
    };
    if in_out_rows != hidden
        && in_out_rows != hidden.saturating_mul(2)
        && in_out_rows != hidden.saturating_mul(SHORT_CONV_IN_PROJ_MULT)
    {
        return Err(Error::InvalidShape(format!(
            "GGUF '{in_name}' out_rows {in_out_rows} must be d, 2*d, or 3*d (d={hidden})"
        )));
    }
    let in_proj = load_quant_lin_deferred_shared(
        store,
        &in_name,
        (hidden, in_out_rows),
        Some(context),
        hadamard,
    )?;

    let expected_conv_len = hidden.saturating_mul(conv_kernel);
    let conv_weight = load_float_vec(
        store,
        &conv_name,
        expected_conv_len,
        hadamard.map(Arc::as_ref),
    )?;
    let conv_bias = if store.tensors().contains_key(&bias_name) {
        Some(load_float_vec(
            store,
            &bias_name,
            hidden,
            hadamard.map(Arc::as_ref),
        )?)
    } else {
        None
    };
    let out_proj = load_quant_lin_deferred_shared(
        store,
        &out_name,
        (hidden, hidden),
        Some(context),
        hadamard,
    )?;

    let placeholder = Mamba2LayerWeights {
        num_heads: 1,
        head_dim: hidden,
        d_state: SHORT_CONV_D_STATE,
        conv_kernel,
        in_proj: Vec::new(),
        conv1d: Vec::new(),
        dt_proj: Vec::new(),
        dt_bias: Vec::new(),
        a_log: Vec::new(),
        d_skip: Vec::new(),
        out_proj: Vec::new(),
    };
    let weights = Lfm3ShortConvWeights {
        in_proj,
        conv_weight,
        conv_bias,
        out_proj,
        conv_kernel,
        hidden_size: hidden,
    };
    Ok((AttentionModule::Mamba2(Box::new(placeholder)), weights))
}

/// Load optional `rope_freqs.weight` frequency divisors from GGUF and build the exact per-layer
/// [`CustomLayerRope`] for `LFM3` GQA layer `layer_idx` (`full_attention` applies `rope_freqs.weight`
/// divisors to `freq_base`, whereas `sliding_attention` uses unscaled `freq_base_swa`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Config`] if `rope_freqs.weight` has an invalid
/// length or non-positive divisor.
pub(super) fn build_gguf_lfm3_layer_rope(
    store: &GgufMappedStore,
    spec: &ModelSpec,
    layer_idx: usize,
    gqa: &GqaSpec,
    hadamard: Option<&flm_quant::PrismHadamardMetadata>,
) -> Result<Option<CustomLayerRope>> {
    let Some(zt) = spec.quirks.zero_tail_rope() else {
        return Ok(None);
    };
    let Some(entry) = zt.per_layer.get(layer_idx).and_then(Option::as_ref) else {
        return Ok(None);
    };
    let head_dim = gqa.head_dim;
    if head_dim == 0 || !head_dim.is_multiple_of(PAIR_WIDTH) {
        return Err(Error::Config(format!(
            "GGUF LFM3 layer {layer_idx} requires even positive head_dim, got {head_dim}"
        )));
    }
    let half = head_dim.div_euclid(PAIR_WIDTH);
    let hd_u32 = u32::try_from(head_dim)
        .map_err(|e| Error::Config(format!("head_dim {head_dim} overflow: {e}")))?;
    let denom = f64::from(hd_u32);
    let mut inv_freqs = Vec::with_capacity(half);
    for pair_idx in 0..half {
        let two_i = u32::try_from(pair_idx.saturating_mul(PAIR_WIDTH))
            .map_err(|e| Error::Config(format!("RoPE pair index overflow: {e}")))?;
        let base_inv = ONE_F64 / entry.theta.powf(f64::from(two_i) / denom);
        inv_freqs.push(f64_to_f32_lossy(base_inv, ZERO_F32));
    }

    // Apply GGUF `rope_freqs.weight` divisors ONLY to full-attention layers (`sliding_window.is_none()`),
    // matching `llama.cpp` (`rope_factors = is_swa ? nullptr : model.rope_freqs`) and HF `LFM3`
    // (`full_attention` partial_rotary_factor=0.5 zero-tail, `sliding_attention` full RoPE).
    if gqa.sliding_window.is_none() && store.tensors().contains_key(TENSOR_ROPE_FREQS) {
        let factors = load_float_vec(store, TENSOR_ROPE_FREQS, half, hadamard)?;
        for (idx, (inv, &factor)) in inv_freqs.iter_mut().zip(factors.iter()).enumerate() {
            if factor.is_nan() || factor <= ZERO_F32 {
                return Err(Error::Config(format!(
                    "GGUF '{TENSOR_ROPE_FREQS}'[{idx}] must be positive, got {factor}"
                )));
            }
            if !factor.is_finite() || factor >= ZERO_TAIL_FREQ_FACTOR_THRESHOLD {
                *inv = ZERO_F32;
            } else {
                *inv /= factor;
            }
        }
    }

    Ok(Some(CustomLayerRope {
        inv_freqs,
        attention_scaling: ONE_F32,
    }))
}

/// Load optional sandwich post-operator (`blk.{l}.post_attention_norm.weight`) and post-FFN
/// (`blk.{l}.post_ffw_norm.weight`) `RMSNorm`s when `blk.{l}.ffn_norm.weight` is distinct from
/// `blk.{l}.post_attention_norm.weight`.
///
/// # Errors
/// Returns [`Error`] if a present sandwich norm tensor has an invalid shape or dtype.
pub(super) fn load_gguf_sandwich_norms(
    store: &GgufMappedStore,
    layer_idx: usize,
    hidden: usize,
    eps: f32,
    norm_kind: NormKind,
) -> Result<(Option<RmsNorm>, Option<RmsNorm>)> {
    let ffn_norm_key = format!("blk.{layer_idx}.{SFX_GGUF_FFN_NORM}");
    let post_attn_key = format!("blk.{layer_idx}.{SFX_GGUF_POST_ATTN_NORM}");
    let post_ffw_key = format!("blk.{layer_idx}.{SFX_GGUF_POST_FFW_NORM}");

    let post_self_attn = if store.tensors().contains_key(&ffn_norm_key)
        && store.tensors().contains_key(&post_attn_key)
    {
        Some(load_rmsnorm(store, &post_attn_key, hidden, eps, norm_kind)?)
    } else {
        None
    };
    let post_ffn = if store.tensors().contains_key(&post_ffw_key) {
        Some(load_rmsnorm(store, &post_ffw_key, hidden, eps, norm_kind)?)
    } else {
        None
    };
    Ok((post_self_attn, post_ffn))
}
