//! GGUF front end of `Muse-Glimmer` (`general.architecture = "muse-glimmer"`).
//!
//! The converter folds the zero-centred norm offset, the query gain, and `Llama`-style rotary
//! permutation of `attn_q` / `attn_k` into the tensors. The output gate stays a separate tensor and
//! is stacked under the query projection here.

use flm_common::{
    ArchId, Dims, Error, ModelSpec, QuantScheme, Result, RopeScaling, RopeSpec, RopeStyle,
    sampling::f64_to_f32_lossy,
    spec::{FULL_ROTARY_FACTOR, MuseGlimmerSpec},
};
use flm_safetensors::GgufMetadataValue as MV;

use super::{
    GgufLayerLoadCtx, TR,
    config::{GgufMetaMap, meta_f32_opt, meta_f64_opt, meta_usize_opt},
    io::{advise_gguf_tensor_dontneed, req_bytes},
    lfm3::SFX_GGUF_ATTN_GATE,
};
use crate::{
    arch::muse_glimmer::{MuseGlimmerParams, build_spec},
    constants::RMS_NORM_EPS_DEFAULT,
    modules::linear::QuantLinear,
};

const KEY_HEAD_COUNT: &str = "attention.head_count";
const KEY_HEAD_COUNT_KV: &str = "attention.head_count_kv";
const KEY_KEY_LENGTH: &str = "attention.key_length";
const KEY_FFN_LENGTH: &str = "feed_forward_length";
const KEY_RMS_EPS: &str = "attention.layer_norm_rms_epsilon";
const KEY_ROPE_BASE: &str = "rope.freq_base";
const KEY_ROPE_BASE_SWA: &str = "rope.freq_base_swa";
const KEY_SLIDING_WINDOW: &str = "attention.sliding_window";
const KEY_SLIDING_PATTERN: &str = "attention.sliding_window_pattern";
const KEY_LOGIT_SCALE: &str = "logit_scale";
const KEY_LOGIT_SOFTCAP: &str = "final_logit_softcapping";
/// Epsilon of the sub-layer output norms, which the GGUF format does not record.
const POST_NORM_EPS: f64 = 1e-8;
/// Query gain already folded into `attn_q_norm.weight`.
const FOLDED_QUERY_GAIN: f32 = 1.0;
/// Affine group size assumed for memory planning until tensor types are inspected.
const PLANNING_GROUP_SIZE: usize = 64;
const GATED_ROW_BLOCKS: usize = 2;

fn required<T>(value: Result<Option<T>>, arch: &str, key: &str) -> Result<T> {
    value?.ok_or_else(|| Error::Config(format!("missing GGUF metadata '{arch}.{key}'")))
}

fn sliding_layers(arch: &str, meta: &GgufMetaMap, num_layers: usize) -> Result<Vec<bool>> {
    match meta.get(&format!("{arch}.{KEY_SLIDING_PATTERN}")) {
        Some(MV::BoolArray(pattern)) if pattern.len() >= num_layers => {
            Ok(pattern.iter().copied().take(num_layers).collect())
        }
        other => Err(Error::Config(format!(
            "'{arch}.{KEY_SLIDING_PATTERN}' must hold one boolean per layer ({num_layers}), got {other:?}"
        ))),
    }
}

/// Build the canonical `Muse-Glimmer` spec from GGUF metadata.
///
/// # Errors
/// Returns [`Error`] if a required key is missing or has the wrong type.
pub(super) fn build_muse_glimmer_gguf_spec(
    arch: &str,
    dims: &Dims,
    meta: &GgufMetaMap,
) -> Result<ModelSpec> {
    let size = |key| required(meta_usize_opt(meta, arch, key), arch, key);
    let float = |key| required(meta_f64_opt(meta, arch, key), arch, key);
    let single = |key| required(meta_f32_opt(meta, arch, key), arch, key);
    let rms_norm_eps = float(KEY_RMS_EPS)?;
    let theta = match meta_f64_opt(meta, arch, KEY_ROPE_BASE_SWA)? {
        Some(theta) => theta,
        None => float(KEY_ROPE_BASE)?,
    };
    let params = MuseGlimmerParams {
        dims: *dims,
        q_heads: size(KEY_HEAD_COUNT)?,
        kv_heads: size(KEY_HEAD_COUNT_KV)?,
        head_dim: size(KEY_KEY_LENGTH)?,
        intermediate: size(KEY_FFN_LENGTH)?,
        sliding_window: size(KEY_SLIDING_WINDOW)?,
        sliding_layers: sliding_layers(arch, meta, dims.num_hidden_layers)?,
        rms_norm_eps,
        logit_scale: single(KEY_LOGIT_SCALE)?,
        spec: MuseGlimmerSpec {
            embedding_norm_eps: rms_norm_eps,
            post_norm_eps: POST_NORM_EPS,
            query_gain: FOLDED_QUERY_GAIN,
            final_logit_softcapping: single(KEY_LOGIT_SOFTCAP)?,
        },
    };
    let rope = RopeSpec {
        theta,
        style: RopeStyle::Interleaved,
        partial_rotary_factor: FULL_ROTARY_FACTOR,
        scaling: RopeScaling::None,
    };
    let quant = QuantScheme::Affine8Bit {
        group_size: PLANNING_GROUP_SIZE,
    };
    Ok(build_spec(&params, rope, quant))
}

/// Stack `attn_q` and `attn_gate` into the fused `[query; gate]` projection, or `None` for other
/// architectures.
///
/// # Errors
/// Returns [`Error`] if either tensor is missing or both use different block types.
pub(super) fn load_stacked_query_gate(
    ctx: &GgufLayerLoadCtx<'_>,
    hidden: usize,
    q_dim: usize,
) -> Result<Option<QuantLinear>> {
    if ctx.spec.arch != ArchId::MUSE_GLIMMER {
        return Ok(None);
    }
    let query = ctx.req(TR::GqaQProj(ctx.layer_idx))?;
    let gate = ctx.blk(SFX_GGUF_ATTN_GATE);
    let (query_type, query_rows) = req_bytes(ctx.store, &query)?;
    let (gate_type, gate_rows) = req_bytes(ctx.store, &gate)?;
    if query_type != gate_type || query_rows.len() != gate_rows.len() {
        return Err(Error::Tensor(format!(
            "'{query}' ({query_type:?}) and '{gate}' ({gate_type:?}) must share one block type"
        )));
    }
    let stacked = ctx.defer_bytes(
        &query,
        query_type,
        &[query_rows, gate_rows].concat(),
        (hidden, q_dim.saturating_mul(GATED_ROW_BLOCKS)),
    )?;
    advise_gguf_tensor_dontneed(ctx.store, &query);
    advise_gguf_tensor_dontneed(ctx.store, &gate);
    Ok(Some(stacked))
}

/// Epsilon of the norms applied to sub-layer outputs.
pub(super) fn sandwich_norm_eps(spec: &ModelSpec, eps: f32) -> f32 {
    match spec.quirks.muse_glimmer() {
        Some(glimmer) => f64_to_f32_lossy(glimmer.post_norm_eps, RMS_NORM_EPS_DEFAULT),
        None => eps,
    }
}
