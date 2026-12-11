//! Canonical HF-to-runner tensor binding and shape/companion validation for `Inkling-2-Mini`
//! `SafeTensors` checkpoints (`Track L202`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use flm_common::{DType, Error, Result};
use flm_quant::{NVFP4_BLOCK_ELEMS, NVFP4_SUBBLOCK_ELEMS};
use flm_safetensors::{GgufTensorType, SafeTensors};

use super::{
    quant::{MXFP8_BLOCK_ELEMS, decode_float_slice_f32},
    schema::{CanonicalTensorEntry, CanonicalTensorSource, ExpertQuantScheme, F32TransformKind},
};
use crate::{
    arch::inkling::{
        InklingControllerTarget, InklingLoopConfig,
        namer::{
            GGUF_INKLING_ATTN_GATE, GGUF_INKLING_ATTN_K, GGUF_INKLING_ATTN_K_CONV,
            GGUF_INKLING_ATTN_NORM, GGUF_INKLING_ATTN_OUTPUT, GGUF_INKLING_ATTN_POST_CONV,
            GGUF_INKLING_ATTN_Q, GGUF_INKLING_ATTN_Q_CLIP, GGUF_INKLING_ATTN_REL,
            GGUF_INKLING_ATTN_REL_BIAS, GGUF_INKLING_ATTN_REL_CLIP, GGUF_INKLING_ATTN_RES_QUERY,
            GGUF_INKLING_ATTN_SINK_PROJ, GGUF_INKLING_ATTN_V, GGUF_INKLING_ATTN_V_CONV,
            GGUF_INKLING_CTRL_DOWN, GGUF_INKLING_CTRL_FORGET, GGUF_INKLING_CTRL_GAIN,
            GGUF_INKLING_EXP_PROBS_BIAS, GGUF_INKLING_FFN_DOWN_EXPS, GGUF_INKLING_FFN_GATE_INP,
            GGUF_INKLING_FFN_GATE_UP_EXPS, GGUF_INKLING_FFN_NORM, GGUF_INKLING_FFN_POST_CONV,
            GGUF_INKLING_FFN_RES_QUERY, GGUF_INKLING_LOOP_MSG_QUERY, GGUF_INKLING_OUTPUT,
            GGUF_INKLING_OUTPUT_NORM, GGUF_INKLING_OUTPUT_RES_QUERY, GGUF_INKLING_TOKEN_EMBD,
            GGUF_INKLING_TOKEN_EMBD_NORM, GGUF_SUFFIX_WEIGHT, HF_INKLING_ATTN_GATE,
            HF_INKLING_ATTN_K, HF_INKLING_ATTN_K_SCONV_PROJ, HF_INKLING_ATTN_K_SCONV_STATIC,
            HF_INKLING_ATTN_K_SCONV_WEIGHT, HF_INKLING_ATTN_NORM, HF_INKLING_ATTN_O,
            HF_INKLING_ATTN_POST_SCONV, HF_INKLING_ATTN_Q, HF_INKLING_ATTN_Q_CLIP,
            HF_INKLING_ATTN_REL_CLIP, HF_INKLING_ATTN_REL_LOGITS_PROJ, HF_INKLING_ATTN_REL_Q,
            HF_INKLING_ATTN_RES_ATTN_PREFIX, HF_INKLING_ATTN_RES_MLP_PREFIX,
            HF_INKLING_ATTN_RES_OUTPUT_QUERY, HF_INKLING_ATTN_SINK_PROJ, HF_INKLING_ATTN_V,
            HF_INKLING_ATTN_V_SCONV_PROJ, HF_INKLING_ATTN_V_SCONV_STATIC,
            HF_INKLING_ATTN_V_SCONV_WEIGHT, HF_INKLING_CONTROLLERS,
            HF_INKLING_CROSS_PASS_KV_QUERIES, HF_INKLING_CROSS_PASS_QUERIES, HF_INKLING_CTRL_DOWN,
            HF_INKLING_CTRL_FORGET, HF_INKLING_CTRL_GAIN, HF_INKLING_EMBED_NORM_WEIGHT,
            HF_INKLING_EMBED_WEIGHT, HF_INKLING_EXPERTS_W2_AMAX, HF_INKLING_EXPERTS_W2_OUTER_DENOM,
            HF_INKLING_EXPERTS_W2_SCALE, HF_INKLING_EXPERTS_W2_WEIGHT, HF_INKLING_EXPERTS_W13_AMAX,
            HF_INKLING_EXPERTS_W13_OUTER_DENOM, HF_INKLING_EXPERTS_W13_SCALE,
            HF_INKLING_EXPERTS_W13_WEIGHT, HF_INKLING_FINAL_NORM_WEIGHT, HF_INKLING_K_INPUT_NORM,
            HF_INKLING_LAYER_PREFIX, HF_INKLING_MLP_GATE, HF_INKLING_MLP_GATE_BIAS,
            HF_INKLING_MLP_NORM, HF_INKLING_MLP_POST_SCONV, HF_INKLING_Q_INPUT_NORM,
            HF_INKLING_UNEMBED_WEIGHT, HF_INKLING_V_INPUT_NORM,
        },
    },
    modules::looped_core::{
        gguf_loader::{
            GGUF_INKLING_ATTN_K_CONV_PROJ, GGUF_INKLING_ATTN_K_INP_NORM,
            GGUF_INKLING_ATTN_Q_INP_NORM, GGUF_INKLING_ATTN_V_CONV_PROJ,
            GGUF_INKLING_ATTN_V_INP_NORM, blk_ctrl_name, blk_name, blk_stem_name,
        },
        kv_f32::{ONE_F32, ONE_USIZE, ZERO_F32, ZERO_USIZE, checked_mul, shape_err},
    },
};

const WEIGHT_TRANSFORM_NVFP4: &str = "nvfp4_nearest";
const WEIGHT_TRANSFORM_MXFP8: &str = "mxfp8_nearest";
const GLOBAL_ATTN_RES_STREAMS: usize = 3;
const LOOP_MSG_QUERY_STREAMS: usize = 4;
const TWO_USIZE: usize = 2;
const F32_BYTES: usize = size_of::<f32>();

const CONTROLLER_TARGETS: [InklingControllerTarget; 4] = [
    InklingControllerTarget::Attn,
    InklingControllerTarget::Key,
    InklingControllerTarget::Value,
    InklingControllerTarget::Mlp,
];

struct ExpertBindArgs<'a> {
    canonical_name: String,
    weight_name: String,
    scale_name: String,
    amax_name: String,
    denom_name: String,
    is_w13: bool,
    num_experts: usize,
    rows: usize,
    cols: usize,
    quant_schemes: &'a BTreeMap<String, String>,
}

fn float_dtype_to_gguf(dtype: DType, name: &str) -> Result<GgufTensorType> {
    match dtype {
        DType::F32 => Ok(GgufTensorType::F32),
        DType::BF16 => Ok(GgufTensorType::BF16),
        DType::F16 => Ok(GgufTensorType::F16),
        other => Err(Error::Tensor(format!(
            "Inkling SafeTensors tensor '{name}' expected F32/BF16/F16, got {other:?}"
        ))),
    }
}

fn dims_to_u64(dims: &[usize]) -> Result<Vec<u64>> {
    let mut out = Vec::with_capacity(dims.len());
    for &d in dims {
        out.push(u64::try_from(d).map_err(|err| shape_err(format!("dim exceeds u64: {err}")))?);
    }
    Ok(out)
}

fn require_st_info<'a>(
    archive: &'a SafeTensors,
    hf_name: &str,
) -> Result<&'a flm_safetensors::TensorInfo> {
    archive.header().tensor_infos.get(hf_name).ok_or_else(|| {
        Error::MissingTensor(format!("Missing Inkling SafeTensors tensor '{hf_name}'"))
    })
}

fn validate_shape_eq(hf_name: &str, actual: &[usize], expected: &[usize]) -> Result<()> {
    if actual != expected {
        return Err(shape_err(format!(
            "Inkling SafeTensors '{hf_name}' shape mismatch: got {actual:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

fn insert_direct(
    entries: &mut BTreeMap<String, CanonicalTensorEntry>,
    archive: &SafeTensors,
    canonical_name: String,
    hf_name: &str,
    expected_hf_shape: &[usize],
    gguf_dims: &[usize],
) -> Result<()> {
    let info = require_st_info(archive, hf_name)?;
    validate_shape_eq(hf_name, info.shape.as_slice(), expected_hf_shape)?;
    let exposed_dtype = float_dtype_to_gguf(info.dtype, hf_name)?;
    let numel = info
        .shape
        .numel()
        .map_err(|err| shape_err(format!("'{hf_name}' numel overflow: {err}")))?;
    let byte_len = exposed_dtype.byte_len_for_numel(numel)?;
    entries.insert(
        canonical_name,
        CanonicalTensorEntry {
            exposed_dtype,
            dims: dims_to_u64(gguf_dims)?,
            byte_len,
            source: CanonicalTensorSource::Direct {
                hf_name: hf_name.to_owned(),
                st_dtype: info.dtype,
            },
        },
    );
    Ok(())
}

fn insert_squeezed_sconv(
    entries: &mut BTreeMap<String, CanonicalTensorEntry>,
    archive: &SafeTensors,
    canonical_name: String,
    hf_name: &str,
    channels: usize,
    sconv: usize,
) -> Result<()> {
    let info = require_st_info(archive, hf_name)?;
    let actual = info.shape.as_slice();
    if actual != [channels, ONE_USIZE, sconv] && actual != [channels, sconv] {
        return Err(shape_err(format!(
            "Inkling SafeTensors '{hf_name}' expected [{channels}, 1, {sconv}] or [{channels}, {sconv}], got {actual:?}"
        )));
    }
    let exposed_dtype = float_dtype_to_gguf(info.dtype, hf_name)?;
    let numel = checked_mul(channels, sconv, hf_name)?;
    let byte_len = exposed_dtype.byte_len_for_numel(numel)?;
    entries.insert(
        canonical_name,
        CanonicalTensorEntry {
            exposed_dtype,
            dims: dims_to_u64(&[sconv, channels])?,
            byte_len,
            source: CanonicalTensorSource::Direct {
                hf_name: hf_name.to_owned(),
                st_dtype: info.dtype,
            },
        },
    );
    Ok(())
}

fn insert_transformed_f32(
    entries: &mut BTreeMap<String, CanonicalTensorEntry>,
    archive: &SafeTensors,
    canonical_name: String,
    hf_name: &str,
    expected_hf_shape: [usize; TWO_USIZE],
    gguf_dims: &[usize],
    transform: F32TransformKind,
) -> Result<()> {
    let info = require_st_info(archive, hf_name)?;
    validate_shape_eq(hf_name, info.shape.as_slice(), &expected_hf_shape)?;
    let _check_float = float_dtype_to_gguf(info.dtype, hf_name)?;
    let numel = checked_mul(expected_hf_shape[0], expected_hf_shape[1], hf_name)?;
    let byte_len = checked_mul(numel, F32_BYTES, hf_name)?;
    entries.insert(
        canonical_name,
        CanonicalTensorEntry {
            exposed_dtype: GgufTensorType::F32,
            dims: dims_to_u64(gguf_dims)?,
            byte_len,
            source: CanonicalTensorSource::TransformedF32 {
                hf_name: hf_name.to_owned(),
                st_dtype: info.dtype,
                transform,
            },
        },
    );
    Ok(())
}

fn read_nvfp4_outer_scales(
    archive: &SafeTensors,
    weight_name: &str,
    amax_name: &str,
    denom_name: &str,
    num_experts: usize,
) -> Result<Vec<f32>> {
    let has_amax = archive.header().tensor_infos.contains_key(amax_name);
    let has_denom = archive.header().tensor_infos.contains_key(denom_name);
    if !has_amax && !has_denom {
        return Ok(vec![ONE_F32; num_experts]);
    }
    if has_amax != has_denom {
        return Err(Error::MissingTensor(format!(
            "Inkling NVFP4 '{weight_name}' requires both '{amax_name}' and '{denom_name}' when outer scaling is used"
        )));
    }
    let amax_info = require_st_info(archive, amax_name)?;
    let denom_info = require_st_info(archive, denom_name)?;
    validate_shape_eq(amax_name, amax_info.shape.as_slice(), &[num_experts])?;
    let denom_dims = denom_info.shape.as_slice();
    if denom_dims != [ONE_USIZE] && !denom_dims.is_empty() {
        return Err(shape_err(format!(
            "Inkling NVFP4 '{denom_name}' expected shape [1] or [], got {denom_dims:?}"
        )));
    }
    let mut amax_vals = vec![ZERO_F32; num_experts];
    let amax_raw = archive.tensor_bytes(amax_name)?;
    decode_float_slice_f32(amax_info.dtype, &amax_raw, &mut amax_vals, amax_name)?;
    let mut denom_vals = [ZERO_F32; ONE_USIZE];
    let denom_raw = archive.tensor_bytes(denom_name)?;
    decode_float_slice_f32(denom_info.dtype, &denom_raw, &mut denom_vals, denom_name)?;
    let denom = denom_vals[0];
    if !denom.is_finite() || denom <= ZERO_F32 {
        return Err(Error::Tensor(format!(
            "Inkling NVFP4 '{denom_name}' must be finite positive, got {denom}"
        )));
    }
    let mut outer = Vec::with_capacity(num_experts);
    for (e, &a) in amax_vals.iter().enumerate() {
        if !a.is_finite() || a < ZERO_F32 {
            return Err(Error::Tensor(format!(
                "Inkling NVFP4 '{amax_name}[{e}]' must be finite nonnegative, got {a}"
            )));
        }
        let sc = a / denom;
        if !sc.is_finite() {
            return Err(Error::Tensor(format!(
                "Inkling NVFP4 '{weight_name}' expert {e} outer_scale is non-finite ({a} / {denom})"
            )));
        }
        outer.push(sc);
    }
    Ok(outer)
}

fn resolve_nvfp4_expert_scheme(
    archive: &SafeTensors,
    info: &flm_safetensors::TensorInfo,
    args: &ExpertBindArgs<'_>,
    declared: Option<&str>,
) -> Result<(ExpertQuantScheme, GgufTensorType)> {
    if let Some(scheme_str) = declared
        && scheme_str != WEIGHT_TRANSFORM_NVFP4
    {
        return Err(Error::Config(format!(
            "hf_quant_config.json mismatch for U8 expert '{}': expected '{WEIGHT_TRANSFORM_NVFP4}', got '{scheme_str}'",
            args.weight_name
        )));
    }
    if !args.cols.is_multiple_of(NVFP4_SUBBLOCK_ELEMS) {
        return Err(shape_err(format!(
            "NVFP4 expert '{}' cols {} must be divisible by {NVFP4_SUBBLOCK_ELEMS}",
            args.weight_name, args.cols
        )));
    }
    validate_shape_eq(
        &args.weight_name,
        info.shape.as_slice(),
        &[args.num_experts, args.rows, args.cols.div_euclid(TWO_USIZE)],
    )?;
    let sc_info = require_st_info(archive, &args.scale_name)?;
    if sc_info.dtype != DType::F8E4M3 {
        return Err(Error::Tensor(format!(
            "NVFP4 scale '{}' must have F8_E4M3 dtype, got {:?}",
            args.scale_name, sc_info.dtype
        )));
    }
    validate_shape_eq(
        &args.scale_name,
        sc_info.shape.as_slice(),
        &[
            args.num_experts,
            args.rows,
            args.cols.div_euclid(NVFP4_SUBBLOCK_ELEMS),
        ],
    )?;
    let outer_scales = read_nvfp4_outer_scales(
        archive,
        &args.weight_name,
        &args.amax_name,
        &args.denom_name,
        args.num_experts,
    )?;
    let native_ggml_nvfp4 = args.cols.is_multiple_of(NVFP4_BLOCK_ELEMS);
    let exposed = if native_ggml_nvfp4 {
        GgufTensorType::Nvfp4
    } else {
        GgufTensorType::F32
    };
    Ok((
        ExpertQuantScheme::ModeloptNvfp4 {
            scale_name: args.scale_name.clone(),
            outer_scales,
            native_ggml_nvfp4,
        },
        exposed,
    ))
}

fn resolve_mxfp8_expert_scheme(
    archive: &SafeTensors,
    info: &flm_safetensors::TensorInfo,
    args: &ExpertBindArgs<'_>,
    declared: Option<&str>,
    has_amax_or_denom: bool,
) -> Result<(ExpertQuantScheme, GgufTensorType)> {
    if let Some(scheme_str) = declared
        && scheme_str != WEIGHT_TRANSFORM_MXFP8
    {
        return Err(Error::Config(format!(
            "hf_quant_config.json mismatch for F8_E4M3 expert '{}': expected '{WEIGHT_TRANSFORM_MXFP8}', got '{scheme_str}'",
            args.weight_name
        )));
    }
    if has_amax_or_denom {
        return Err(Error::Tensor(format!(
            "MXFP8 expert '{}' must not have amax or outer_scale_denominator companions",
            args.weight_name
        )));
    }
    if !args.cols.is_multiple_of(MXFP8_BLOCK_ELEMS) {
        return Err(shape_err(format!(
            "MXFP8 expert '{}' cols {} must be divisible by {MXFP8_BLOCK_ELEMS}",
            args.weight_name, args.cols
        )));
    }
    validate_shape_eq(
        &args.weight_name,
        info.shape.as_slice(),
        &[args.num_experts, args.rows, args.cols],
    )?;
    let sc_info = require_st_info(archive, &args.scale_name)?;
    if sc_info.dtype != DType::U8 {
        return Err(Error::Tensor(format!(
            "MXFP8 scale '{}' must have U8 (UE8M0) dtype, got {:?}",
            args.scale_name, sc_info.dtype
        )));
    }
    validate_shape_eq(
        &args.scale_name,
        sc_info.shape.as_slice(),
        &[
            args.num_experts,
            args.rows,
            args.cols.div_euclid(MXFP8_BLOCK_ELEMS),
        ],
    )?;
    Ok((
        ExpertQuantScheme::ModeloptMxfp8 {
            scale_name: args.scale_name.clone(),
        },
        GgufTensorType::F32,
    ))
}

fn insert_expert_entry(
    entries: &mut BTreeMap<String, CanonicalTensorEntry>,
    archive: &SafeTensors,
    args: ExpertBindArgs<'_>,
    counts: &mut (usize, usize),
) -> Result<()> {
    let info = require_st_info(archive, &args.weight_name)?;
    let has_scale = archive.header().tensor_infos.contains_key(&args.scale_name);
    let has_amax = archive.header().tensor_infos.contains_key(&args.amax_name);
    let has_denom = archive.header().tensor_infos.contains_key(&args.denom_name);
    let declared = args
        .quant_schemes
        .get(&args.weight_name)
        .map(String::as_str);

    let (scheme, exposed_dtype) = match info.dtype {
        DType::F32 | DType::BF16 | DType::F16 => {
            if has_scale || has_amax || has_denom {
                return Err(Error::Tensor(format!(
                    "Floating-point Inkling expert '{}' has unexpected quantization companion tensors",
                    args.weight_name
                )));
            }
            validate_shape_eq(
                &args.weight_name,
                info.shape.as_slice(),
                &[args.num_experts, args.rows, args.cols],
            )?;
            let gguf_dt = float_dtype_to_gguf(info.dtype, &args.weight_name)?;
            (
                ExpertQuantScheme::Unquantized { dtype: info.dtype },
                gguf_dt,
            )
        }
        DType::U8 => {
            counts.0 += ONE_USIZE;
            resolve_nvfp4_expert_scheme(archive, info, &args, declared)?
        }
        DType::F8E4M3 => {
            counts.1 += ONE_USIZE;
            resolve_mxfp8_expert_scheme(archive, info, &args, declared, has_amax || has_denom)?
        }
        other => {
            return Err(Error::Tensor(format!(
                "Unsupported Inkling SafeTensors expert dtype {other:?} on '{}'",
                args.weight_name
            )));
        }
    };

    let numel = checked_mul(
        checked_mul(args.cols, args.rows, &args.weight_name)?,
        args.num_experts,
        &args.weight_name,
    )?;
    let byte_len = exposed_dtype.byte_len_for_numel(numel)?;
    entries.insert(
        args.canonical_name,
        CanonicalTensorEntry {
            exposed_dtype,
            dims: dims_to_u64(&[args.cols, args.rows, args.num_experts])?,
            byte_len,
            source: CanonicalTensorSource::Experts {
                hf_name: args.weight_name,
                is_w13: args.is_w13,
                num_experts: args.num_experts,
                rows: args.rows,
                cols: args.cols,
                scheme,
            },
        },
    );
    Ok(())
}

fn bind_trunk_entries(
    cfg: &InklingLoopConfig,
    archive: &SafeTensors,
    entries: &mut BTreeMap<String, CanonicalTensorEntry>,
) -> Result<(DType, DType)> {
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let core_len = cfg.schedule.core_layer_count();

    insert_direct(
        entries,
        archive,
        GGUF_INKLING_TOKEN_EMBD.to_owned(),
        HF_INKLING_EMBED_WEIGHT,
        &[v, h],
        &[h, v],
    )?;
    insert_direct(
        entries,
        archive,
        GGUF_INKLING_TOKEN_EMBD_NORM.to_owned(),
        HF_INKLING_EMBED_NORM_WEIGHT,
        &[h],
        &[h],
    )?;
    insert_direct(
        entries,
        archive,
        GGUF_INKLING_OUTPUT.to_owned(),
        HF_INKLING_UNEMBED_WEIGHT,
        &[v, h],
        &[h, v],
    )?;
    insert_direct(
        entries,
        archive,
        GGUF_INKLING_OUTPUT_NORM.to_owned(),
        HF_INKLING_FINAL_NORM_WEIGHT,
        &[h],
        &[h],
    )?;
    insert_direct(
        entries,
        archive,
        GGUF_INKLING_OUTPUT_RES_QUERY.to_owned(),
        HF_INKLING_ATTN_RES_OUTPUT_QUERY,
        &[h],
        &[h],
    )?;

    let cp_q_info = require_st_info(archive, HF_INKLING_CROSS_PASS_QUERIES)?;
    let cp_kv_info = require_st_info(archive, HF_INKLING_CROSS_PASS_KV_QUERIES)?;
    let cp_rows = checked_mul(TWO_USIZE, core_len, "2 * core_len")?;
    validate_shape_eq(
        HF_INKLING_CROSS_PASS_QUERIES,
        cp_q_info.shape.as_slice(),
        &[cp_rows, h],
    )?;
    validate_shape_eq(
        HF_INKLING_CROSS_PASS_KV_QUERIES,
        cp_kv_info.shape.as_slice(),
        &[cp_rows, h],
    )?;
    let _q_flt = float_dtype_to_gguf(cp_q_info.dtype, HF_INKLING_CROSS_PASS_QUERIES)?;
    let _kv_flt = float_dtype_to_gguf(cp_kv_info.dtype, HF_INKLING_CROSS_PASS_KV_QUERIES)?;
    Ok((cp_q_info.dtype, cp_kv_info.dtype))
}

fn bind_layer_common_attention(
    cfg: &InklingLoopConfig,
    archive: &SafeTensors,
    layer: usize,
    lp: &str,
    (q_heads, kv_heads, head_dim): (usize, usize, usize),
    entries: &mut BTreeMap<String, CanonicalTensorEntry>,
) -> Result<()> {
    let h = cfg.hidden_size;
    let d_rel = cfg.d_rel;
    let rel_ext = cfg.rel_extent;
    let sconv = cfg.sconv_kernel_size;
    let q_dim = checked_mul(q_heads, head_dim, "q_dim")?;
    let kv_dim = checked_mul(kv_heads, head_dim, "kv_dim")?;
    let rel_q_dim = checked_mul(q_heads, d_rel, "rel_q_dim")?;

    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_Q),
        &format!("{lp}.{HF_INKLING_ATTN_Q}.{GGUF_SUFFIX_WEIGHT}"),
        &[q_dim, h],
        &[h, q_dim],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_K),
        &format!("{lp}.{HF_INKLING_ATTN_K}.{GGUF_SUFFIX_WEIGHT}"),
        &[kv_dim, h],
        &[h, kv_dim],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_V),
        &format!("{lp}.{HF_INKLING_ATTN_V}.{GGUF_SUFFIX_WEIGHT}"),
        &[kv_dim, h],
        &[h, kv_dim],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_OUTPUT),
        &format!("{lp}.{HF_INKLING_ATTN_O}.{GGUF_SUFFIX_WEIGHT}"),
        &[h, q_dim],
        &[q_dim, h],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_GATE),
        &format!("{lp}.{HF_INKLING_ATTN_GATE}.{GGUF_SUFFIX_WEIGHT}"),
        &[q_dim, h],
        &[h, q_dim],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_REL),
        &format!("{lp}.{HF_INKLING_ATTN_REL_Q}.{GGUF_SUFFIX_WEIGHT}"),
        &[rel_q_dim, h],
        &[h, rel_q_dim],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_SINK_PROJ),
        &format!("{lp}.{HF_INKLING_ATTN_SINK_PROJ}.{GGUF_SUFFIX_WEIGHT}"),
        &[q_heads, h],
        &[h, q_heads],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_Q_CLIP),
        &format!("{lp}.{HF_INKLING_ATTN_Q_CLIP}"),
        &[q_heads, head_dim],
        &[head_dim, q_heads],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_REL_CLIP),
        &format!("{lp}.{HF_INKLING_ATTN_REL_CLIP}"),
        &[q_heads, d_rel],
        &[d_rel, q_heads],
    )?;
    insert_transformed_f32(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_REL_BIAS),
        &format!("{lp}.{HF_INKLING_ATTN_REL_LOGITS_PROJ}"),
        [d_rel, rel_ext],
        &[d_rel, rel_ext],
        F32TransformKind::Transpose2d {
            rows: d_rel,
            cols: rel_ext,
        },
    )?;
    insert_squeezed_sconv(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_POST_CONV),
        &format!("{lp}.{HF_INKLING_ATTN_POST_SCONV}"),
        h,
        sconv,
    )
}

fn bind_layer_locality_attention(
    cfg: &InklingLoopConfig,
    archive: &SafeTensors,
    layer: usize,
    lp: &str,
    is_local: bool,
    (kv_heads, head_dim): (usize, usize),
    entries: &mut BTreeMap<String, CanonicalTensorEntry>,
) -> Result<()> {
    let h = cfg.hidden_size;
    let sconv = cfg.sconv_kernel_size;
    let kv_dim = checked_mul(kv_heads, head_dim, "kv_dim")?;

    if is_local {
        insert_direct(
            entries,
            archive,
            blk_name(layer, GGUF_INKLING_ATTN_NORM),
            &format!("{lp}.{HF_INKLING_ATTN_NORM}.{GGUF_SUFFIX_WEIGHT}"),
            &[h],
            &[h],
        )?;
        insert_squeezed_sconv(
            entries,
            archive,
            blk_name(layer, GGUF_INKLING_ATTN_K_CONV),
            &format!("{lp}.{HF_INKLING_ATTN_K_SCONV_WEIGHT}"),
            kv_dim,
            sconv,
        )?;
        insert_squeezed_sconv(
            entries,
            archive,
            blk_name(layer, GGUF_INKLING_ATTN_V_CONV),
            &format!("{lp}.{HF_INKLING_ATTN_V_SCONV_WEIGHT}"),
            kv_dim,
            sconv,
        )?;
        if layer > ZERO_USIZE {
            insert_direct(
                entries,
                archive,
                blk_name(layer, GGUF_INKLING_ATTN_RES_QUERY),
                &format!("{HF_INKLING_ATTN_RES_ATTN_PREFIX}.{}", layer - ONE_USIZE),
                &[h],
                &[h],
            )?;
        }
        return Ok(());
    }

    let dyn_conv_out = checked_mul(sconv, kv_heads, "dyn_conv_out")?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_Q_INP_NORM),
        &format!("{lp}.{HF_INKLING_Q_INPUT_NORM}.{GGUF_SUFFIX_WEIGHT}"),
        &[h],
        &[h],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_K_INP_NORM),
        &format!("{lp}.{HF_INKLING_K_INPUT_NORM}.{GGUF_SUFFIX_WEIGHT}"),
        &[h],
        &[h],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_V_INP_NORM),
        &format!("{lp}.{HF_INKLING_V_INPUT_NORM}.{GGUF_SUFFIX_WEIGHT}"),
        &[h],
        &[h],
    )?;
    insert_transformed_f32(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_K_CONV),
        &format!("{lp}.{HF_INKLING_ATTN_K_SCONV_STATIC}"),
        [sconv, kv_dim],
        &[sconv, kv_dim],
        F32TransformKind::FlipAxis0Transpose2d {
            rows: sconv,
            cols: kv_dim,
        },
    )?;
    insert_transformed_f32(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_V_CONV),
        &format!("{lp}.{HF_INKLING_ATTN_V_SCONV_STATIC}"),
        [sconv, kv_dim],
        &[sconv, kv_dim],
        F32TransformKind::FlipAxis0Transpose2d {
            rows: sconv,
            cols: kv_dim,
        },
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_K_CONV_PROJ),
        &format!("{lp}.{HF_INKLING_ATTN_K_SCONV_PROJ}"),
        &[dyn_conv_out, h],
        &[h, dyn_conv_out],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_ATTN_V_CONV_PROJ),
        &format!("{lp}.{HF_INKLING_ATTN_V_SCONV_PROJ}"),
        &[dyn_conv_out, h],
        &[h, dyn_conv_out],
    )?;
    if layer > ZERO_USIZE {
        insert_direct(
            entries,
            archive,
            blk_name(layer, GGUF_INKLING_ATTN_RES_QUERY),
            &format!("{HF_INKLING_ATTN_RES_ATTN_PREFIX}.{}", layer - ONE_USIZE),
            &[GLOBAL_ATTN_RES_STREAMS, h],
            &[h, GLOBAL_ATTN_RES_STREAMS],
        )?;
    }
    Ok(())
}

fn bind_layer_moe(
    cfg: &InklingLoopConfig,
    archive: &SafeTensors,
    quant_schemes: &BTreeMap<String, String>,
    layer: usize,
    lp: &str,
    entries: &mut BTreeMap<String, CanonicalTensorEntry>,
    counts: &mut (usize, usize),
) -> Result<()> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let inter_2x = checked_mul(TWO_USIZE, inter, "2 * intermediate_size")?;
    let n_exp = cfg.n_routed_experts;
    let sconv = cfg.sconv_kernel_size;

    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_FFN_NORM),
        &format!("{lp}.{HF_INKLING_MLP_NORM}.{GGUF_SUFFIX_WEIGHT}"),
        &[h],
        &[h],
    )?;
    insert_squeezed_sconv(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_FFN_POST_CONV),
        &format!("{lp}.{HF_INKLING_MLP_POST_SCONV}"),
        h,
        sconv,
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_FFN_RES_QUERY),
        &format!("{HF_INKLING_ATTN_RES_MLP_PREFIX}.{layer}"),
        &[h],
        &[h],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_FFN_GATE_INP),
        &format!("{lp}.{HF_INKLING_MLP_GATE}.{GGUF_SUFFIX_WEIGHT}"),
        &[n_exp, h],
        &[h, n_exp],
    )?;
    insert_direct(
        entries,
        archive,
        blk_name(layer, GGUF_INKLING_EXP_PROBS_BIAS),
        &format!("{lp}.{HF_INKLING_MLP_GATE_BIAS}"),
        &[n_exp],
        &[n_exp],
    )?;

    insert_expert_entry(
        entries,
        archive,
        ExpertBindArgs {
            canonical_name: blk_stem_name(layer, GGUF_INKLING_FFN_GATE_UP_EXPS, GGUF_SUFFIX_WEIGHT),
            weight_name: format!("{lp}.{HF_INKLING_EXPERTS_W13_WEIGHT}"),
            scale_name: format!("{lp}.{HF_INKLING_EXPERTS_W13_SCALE}"),
            amax_name: format!("{lp}.{HF_INKLING_EXPERTS_W13_AMAX}"),
            denom_name: format!("{lp}.{HF_INKLING_EXPERTS_W13_OUTER_DENOM}"),
            is_w13: true,
            num_experts: n_exp,
            rows: inter_2x,
            cols: h,
            quant_schemes,
        },
        counts,
    )?;
    insert_expert_entry(
        entries,
        archive,
        ExpertBindArgs {
            canonical_name: blk_stem_name(layer, GGUF_INKLING_FFN_DOWN_EXPS, GGUF_SUFFIX_WEIGHT),
            weight_name: format!("{lp}.{HF_INKLING_EXPERTS_W2_WEIGHT}"),
            scale_name: format!("{lp}.{HF_INKLING_EXPERTS_W2_SCALE}"),
            amax_name: format!("{lp}.{HF_INKLING_EXPERTS_W2_AMAX}"),
            denom_name: format!("{lp}.{HF_INKLING_EXPERTS_W2_OUTER_DENOM}"),
            is_w13: false,
            num_experts: n_exp,
            rows: h,
            cols: inter,
            quant_schemes,
        },
        counts,
    )
}

fn bind_layer_controllers(
    cfg: &InklingLoopConfig,
    archive: &SafeTensors,
    layer: usize,
    lp: &str,
    (q_dtype, kv_dtype): (DType, DType),
    entries: &mut BTreeMap<String, CanonicalTensorEntry>,
) -> Result<()> {
    let h = cfg.hidden_size;
    let h_2x = checked_mul(TWO_USIZE, h, "2 * hidden_size")?;
    let gate_rank = cfg.schedule.gate_rank;
    let core_offset = layer - cfg.schedule.core_start;
    let msg_bytes = checked_mul(
        checked_mul(LOOP_MSG_QUERY_STREAMS, h, "loop_msg_query elems")?,
        F32_BYTES,
        "loop_msg_query bytes",
    )?;
    entries.insert(
        blk_name(layer, GGUF_INKLING_LOOP_MSG_QUERY),
        CanonicalTensorEntry {
            exposed_dtype: GgufTensorType::F32,
            dims: dims_to_u64(&[h, LOOP_MSG_QUERY_STREAMS])?,
            byte_len: msg_bytes,
            source: CanonicalTensorSource::CrossPassMsgQuery {
                q_name: HF_INKLING_CROSS_PASS_QUERIES.to_owned(),
                q_dtype,
                kv_name: HF_INKLING_CROSS_PASS_KV_QUERIES.to_owned(),
                kv_dtype,
                core_offset,
                hidden: h,
            },
        },
    );
    for target in CONTROLLER_TARGETS {
        let hf_seg = target.hf_segment();
        let gg_seg = target.gguf_segment();
        insert_direct(
            entries,
            archive,
            blk_ctrl_name(layer, gg_seg, GGUF_INKLING_CTRL_DOWN),
            &format!("{lp}.{HF_INKLING_CONTROLLERS}.{hf_seg}.{HF_INKLING_CTRL_DOWN}"),
            &[gate_rank, h_2x],
            &[h_2x, gate_rank],
        )?;
        insert_direct(
            entries,
            archive,
            blk_ctrl_name(layer, gg_seg, GGUF_INKLING_CTRL_FORGET),
            &format!("{lp}.{HF_INKLING_CONTROLLERS}.{hf_seg}.{HF_INKLING_CTRL_FORGET}"),
            &[h, gate_rank],
            &[gate_rank, h],
        )?;
        insert_direct(
            entries,
            archive,
            blk_ctrl_name(layer, gg_seg, GGUF_INKLING_CTRL_GAIN),
            &format!("{lp}.{HF_INKLING_CONTROLLERS}.{hf_seg}.{HF_INKLING_CTRL_GAIN}"),
            &[h, gate_rank],
            &[gate_rank, h],
        )?;
    }
    Ok(())
}

/// Builds and strictly validates the complete canonical tensor map for an `inkling2_loop`
/// `SafeTensors` checkpoint, returning `(entries, nvfp4_tensor_count, mxfp8_tensor_count)`.
///
/// # Errors
/// Returns [`Error`] if any required text tensor is missing, has an unexpected shape/dtype, or
/// fails quantization companion checks.
pub fn build_canonical_entries(
    cfg: &InklingLoopConfig,
    archive: &SafeTensors,
    quant_schemes: &BTreeMap<String, String>,
) -> Result<(BTreeMap<String, CanonicalTensorEntry>, usize, usize)> {
    let mut entries = BTreeMap::new();
    let mut counts = (ZERO_USIZE, ZERO_USIZE);
    let cp_dtypes = bind_trunk_entries(cfg, archive, &mut entries)?;

    for layer in ZERO_USIZE..cfg.num_physical_layers {
        let is_local = cfg.is_physical_layer_local(layer);
        let (q_heads, kv_heads, head_dim) = if is_local {
            (
                cfg.swa_num_attention_heads,
                cfg.swa_num_key_value_heads,
                cfg.swa_head_dim,
            )
        } else {
            (
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
            )
        };
        let lp = format!("{HF_INKLING_LAYER_PREFIX}.{layer}");
        bind_layer_common_attention(
            cfg,
            archive,
            layer,
            &lp,
            (q_heads, kv_heads, head_dim),
            &mut entries,
        )?;
        bind_layer_locality_attention(
            cfg,
            archive,
            layer,
            &lp,
            is_local,
            (kv_heads, head_dim),
            &mut entries,
        )?;
        bind_layer_moe(
            cfg,
            archive,
            quant_schemes,
            layer,
            &lp,
            &mut entries,
            &mut counts,
        )?;
        if cfg.schedule.core_range().contains(&layer) {
            bind_layer_controllers(cfg, archive, layer, &lp, cp_dtypes, &mut entries)?;
        }
    }

    Ok((entries, counts.0, counts.1))
}
