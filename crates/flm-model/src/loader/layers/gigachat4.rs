//! `GigaChat-4` (`gigachat4`) checkpoint tensor loading helpers (`Track L201`):
//! low-rank `GatedNorm`, `GatedDeltaNet` (`in_proj_qkvz` + `in_proj_ba`), absorbed `MLA`
//! (`embed_q` + `unembed_out`, `alpha_q`/`alpha_kv`, `gate_proj`, `YaRN`), and `DSA` Lightning Indexer.

use std::sync::Arc;

use flm_common::{DType, Error, MlaSpec, ModelSpec, Result, RopeStyle};
use flm_quant::{Affine8QuantizedMat, BYTES_PER_U32, Estimator, quantize_affine8};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use super::{
    super::tensors::{
        bytes_to_u32_vec, load_quant_linear_with_context, load_rmsnorm, load_tensor_as_f32,
    },
    maybe_repack_resident_quant_linear, sibling_upload_ctx,
};
use crate::{
    arch::{
        gigachat4::{GIGACHAT4_NAMER, GigaChat4Config, GigaChat4NormSite},
        namer::WeightPart,
    },
    constants::NIBBLES_PER_U32,
    modules::{
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::{QuantLinear, RepackedTiles},
        mla::{DsaLightningIndexer, MlaAttention, MlaProjections},
        norm::{LowRankNormGate, RmsNorm},
    },
};

const SUPPORTED_AFFINE8_GROUPS: [usize; 5] = [64, 32, 16, 8, 4];
const DSA_K_NORM_EPS: f32 = 1e-6;

/// Load a `GigaChat-4` low-rank `GatedNorm` (`[weight, gate_up_projection.weight, gate_down_projection.weight]`).
///
/// Validates `weight.len() == dim`, `gate_up.len() == rank * dim`, `gate_down.len() == dim * rank`,
/// and `1 <= rank <= LOWRANK_GATED_NORM_MAX_RANK`.
///
/// # Errors
/// Returns [`Error::Tensor`] or [`Error::InvalidShape`] if any tensor is missing or mis-shaped.
pub fn load_gated_rmsnorm(
    st: &SafeTensors,
    names: [&str; 3],
    dim: usize,
    eps: f32,
    gating_weight: f32,
) -> Result<RmsNorm> {
    let [w_name, up_name, down_name] = names;
    let weight = load_tensor_as_f32(st, w_name)?;
    if weight.len() != dim {
        return Err(Error::InvalidShape(format!(
            "GatedNorm '{w_name}' length {} != expected dim {dim}",
            weight.len()
        )));
    }
    let gate_up = load_tensor_as_f32(st, up_name)?;
    if dim == 0 || gate_up.is_empty() || !gate_up.len().is_multiple_of(dim) {
        return Err(Error::InvalidShape(format!(
            "GatedNorm '{up_name}' length {} is not a positive multiple of dim {dim}",
            gate_up.len()
        )));
    }
    let rank = gate_up.len().div_euclid(dim);
    let gate_down = load_tensor_as_f32(st, down_name)?;
    let gate = LowRankNormGate::new(dim, rank, gating_weight, gate_up, gate_down)?;
    RmsNorm::new(dim, eps, weight).with_lowrank_gate(gate)
}

/// Convenience helper loading a [`GigaChat4NormSite`] using [`GIGACHAT4_NAMER`].
pub(crate) fn load_gigachat4_norm_site(
    st: &SafeTensors,
    site: GigaChat4NormSite,
    dim: usize,
    eps: f32,
    gating_weight: f32,
) -> Result<RmsNorm> {
    let [w_name, up_name, down_name] = GIGACHAT4_NAMER.gated_norm_names(site);
    load_gated_rmsnorm(
        st,
        [w_name.as_str(), up_name.as_str(), down_name.as_str()],
        dim,
        eps,
        gating_weight,
    )
}

/// Parse [`GigaChat4Config`] when `spec.arch == ARCH_ID_GIGACHAT4`, failing loudly if raw JSON is missing.
pub(crate) fn parse_optional_gigachat4_config(
    spec: &ModelSpec,
    raw_config_json: Option<&serde_json::Value>,
) -> Result<Option<GigaChat4Config>> {
    if spec.arch != crate::arch::gigachat4::ARCH_ID_GIGACHAT4 {
        return Ok(None);
    }
    let json = raw_config_json.ok_or_else(|| {
        Error::Config(
            "GigaChat4 loader requires raw config.json to resolve GatedNorm / GDN / MLA / DSA parameters"
                .to_owned(),
        )
    })?;
    let cfg = crate::arch::gigachat4::parse_gigachat4_config(json)
        .map_err(|err| Error::Config(err.to_string()))?;
    Ok(Some(cfg))
}

/// Load all four sandwich `GatedNorm` blocks (`input`, `post_self_attn`, `post_attention`,
/// `post_feedforward`) for `GigaChat-4` decoder layer `l`.
pub(crate) fn load_gigachat4_layer_norms(
    st: &SafeTensors,
    l: usize,
    cfg: &GigaChat4Config,
) -> Result<(RmsNorm, Option<RmsNorm>, RmsNorm, Option<RmsNorm>)> {
    use GigaChat4NormSite as Site;
    let dim = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let gw = cfg.layernorm_gating_weight;
    Ok((
        load_gigachat4_norm_site(st, Site::InputLayernorm(l), dim, eps, gw)?,
        Some(load_gigachat4_norm_site(
            st,
            Site::PostSelfAttnLayernorm(l),
            dim,
            eps,
            gw,
        )?),
        load_gigachat4_norm_site(st, Site::PostAttentionLayernorm(l), dim, eps, gw)?,
        Some(load_gigachat4_norm_site(
            st,
            Site::PostFeedforwardLayernorm(l),
            dim,
            eps,
            gw,
        )?),
    ))
}

fn slice_reordered_rows(src: &QuantLinear, row_indices: &[usize]) -> Result<QuantLinear> {
    let out_features = row_indices.len();
    let in_features = src.in_features;
    let group_size = src.group_size;

    if let Some(RepackedTiles::Affine8(mat)) = src.repacked_tile_4x8() {
        let words_per_row = mat.in_features.div_euclid(BYTES_PER_U32);
        let groups_per_row = mat.in_features.div_ceil(mat.group_size.max(1));
        let mut w_q = Vec::with_capacity(out_features.saturating_mul(words_per_row));
        let mut scales = Vec::with_capacity(out_features.saturating_mul(groups_per_row));
        let mut biases = Vec::with_capacity(out_features.saturating_mul(groups_per_row));
        for &row in row_indices {
            if row >= mat.out_features {
                return Err(Error::InvalidShape(format!(
                    "Affine8 row index {row} out of bounds for out_features {}",
                    mat.out_features
                )));
            }
            let w_start = row.saturating_mul(words_per_row);
            let g_start = row.saturating_mul(groups_per_row);
            w_q.extend_from_slice(
                mat.w_q
                    .get(w_start..w_start + words_per_row)
                    .ok_or_else(|| {
                        Error::Tensor("Affine8 w_q row slice out of bounds".to_owned())
                    })?,
            );
            scales.extend_from_slice(
                mat.scales
                    .get(g_start..g_start + groups_per_row)
                    .ok_or_else(|| {
                        Error::Tensor("Affine8 scales row slice out of bounds".to_owned())
                    })?,
            );
            biases.extend_from_slice(
                mat.biases
                    .get(g_start..g_start + groups_per_row)
                    .ok_or_else(|| {
                        Error::Tensor("Affine8 biases row slice out of bounds".to_owned())
                    })?,
            );
        }
        return Ok(QuantLinear::from_repacked_tiles(RepackedTiles::Affine8(
            Affine8QuantizedMat {
                w_q,
                scales,
                biases,
                scales_f16: Vec::new(),
                biases_f16: Vec::new(),
                out_features,
                in_features: mat.in_features,
                group_size: mat.group_size,
            },
        )));
    }

    if let Some(RepackedTiles::AffineBits(mat)) = src.repacked_tile_4x8() {
        let words_per_row = flm_quant::packed_affine_bits_row_words(mat.in_features, mat.bits)
            .ok_or_else(|| {
                Error::InvalidShape(format!(
                    "AffineBits row slicing invalid {}-bit in_features {}",
                    mat.bits.bits(),
                    mat.in_features
                ))
            })?;
        let groups_per_row = flm_quant::num_groups(mat.in_features, mat.group_size)?;
        let mut w_q = Vec::with_capacity(out_features.saturating_mul(words_per_row));
        let mut scales_f16 = Vec::with_capacity(out_features.saturating_mul(groups_per_row));
        let mut biases_f16 = Vec::with_capacity(out_features.saturating_mul(groups_per_row));
        for &row in row_indices {
            if row >= mat.out_features {
                return Err(Error::InvalidShape(format!(
                    "AffineBits row index {row} out of bounds for out_features {}",
                    mat.out_features
                )));
            }
            let w_start = row.saturating_mul(words_per_row);
            let g_start = row.saturating_mul(groups_per_row);
            w_q.extend_from_slice(mat.w_q.get(w_start..w_start + words_per_row).ok_or_else(
                || Error::Tensor("AffineBits w_q row slice out of bounds".to_owned()),
            )?);
            scales_f16.extend_from_slice(
                mat.scales_f16
                    .get(g_start..g_start + groups_per_row)
                    .ok_or_else(|| {
                        Error::Tensor("AffineBits scales row slice out of bounds".to_owned())
                    })?,
            );
            biases_f16.extend_from_slice(
                mat.biases_f16
                    .get(g_start..g_start + groups_per_row)
                    .ok_or_else(|| {
                        Error::Tensor("AffineBits biases row slice out of bounds".to_owned())
                    })?,
            );
        }
        return Ok(QuantLinear::from_repacked_tiles(RepackedTiles::AffineBits(
            flm_quant::AffineBitsQuantizedMat {
                bits: mat.bits,
                out_features,
                in_features: mat.in_features,
                group_size: mat.group_size,
                w_q,
                scales_f16,
                biases_f16,
                scales_are_bf16: mat.scales_are_bf16,
            },
        )));
    }

    if src.is_non_affine4() {
        return Err(Error::Config(
            "GigaChat4 in_proj row slicing only supports Affine4, Affine8, or float weights"
                .to_owned(),
        ));
    }

    let words_per_row = in_features.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = in_features.div_ceil(group_size.max(1));
    let mut w_q = Vec::with_capacity(out_features.saturating_mul(words_per_row));
    let mut scales = Vec::with_capacity(out_features.saturating_mul(groups_per_row));
    let mut biases = Vec::with_capacity(out_features.saturating_mul(groups_per_row));
    let mut row_w = vec![0u32; words_per_row];
    let mut row_s = vec![half::bf16::ZERO; groups_per_row];
    let mut row_b = vec![half::bf16::ZERO; groups_per_row];
    for &row in row_indices {
        if row >= src.out_features {
            return Err(Error::InvalidShape(format!(
                "Affine4 row index {row} out of bounds for out_features {}",
                src.out_features
            )));
        }
        let w_start = row.saturating_mul(words_per_row);
        let g_start = row.saturating_mul(groups_per_row);
        src.w_q
            .copy_elem_range(w_start..w_start + words_per_row, &mut row_w)?;
        src.scales
            .copy_elem_range(g_start..g_start + groups_per_row, &mut row_s)?;
        src.biases
            .copy_elem_range(g_start..g_start + groups_per_row, &mut row_b)?;
        w_q.extend_from_slice(&row_w);
        scales.extend_from_slice(&row_s);
        biases.extend_from_slice(&row_b);
    }
    Ok(QuantLinear {
        in_features,
        out_features,
        group_size,
        w_q: w_q.into(),
        scales: scales.into(),
        biases: biases.into(),
        device_weights: None,
    })
}

fn expand_gdn_conv_weights(
    raw: &[f32],
    nk: usize,
    dk: usize,
    nv: usize,
    dv: usize,
    kernel_size: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let ratio = nv
        .checked_div(nk)
        .filter(|&r| r > 0 && r * nk == nv)
        .ok_or_else(|| {
            Error::Config(format!(
                "GigaChat4 GDN linear_num_value_heads ({nv}) must be a positive multiple of linear_num_key_heads ({nk})"
            ))
        })?;
    let key_dim = nk.saturating_mul(dk);
    let val_dim = nv.saturating_mul(dv);
    let conv_dim = key_dim.saturating_mul(2).saturating_add(val_dim);
    let expected = conv_dim.saturating_mul(kernel_size);
    if raw.len() != expected {
        return Err(Error::InvalidShape(format!(
            "GigaChat4 GDN conv1d.weight length {} != expected {expected} (conv_dim={conv_dim}, k={kernel_size})",
            raw.len()
        )));
    }
    let head_elems = dk.saturating_mul(kernel_size);
    let mut q_conv = Vec::with_capacity(val_dim.saturating_mul(kernel_size));
    let mut k_conv = Vec::with_capacity(val_dim.saturating_mul(kernel_size));
    for h in 0..nk {
        let q_start = h.saturating_mul(head_elems);
        let k_start = key_dim
            .saturating_mul(kernel_size)
            .saturating_add(h.saturating_mul(head_elems));
        let q_slice = raw
            .get(q_start..q_start + head_elems)
            .ok_or_else(|| Error::Tensor("GDN q_conv head slice out of bounds".to_owned()))?;
        let k_slice = raw
            .get(k_start..k_start + head_elems)
            .ok_or_else(|| Error::Tensor("GDN k_conv head slice out of bounds".to_owned()))?;
        for _ in 0..ratio {
            q_conv.extend_from_slice(q_slice);
            k_conv.extend_from_slice(k_slice);
        }
    }
    let v_start = key_dim.saturating_mul(2).saturating_mul(kernel_size);
    let v_conv = raw
        .get(v_start..expected)
        .ok_or_else(|| Error::Tensor("GDN v_conv slice out of bounds".to_owned()))?
        .to_vec();
    Ok((q_conv, k_conv, v_conv))
}

/// Load a `GigaChat-4` `GatedDeltaNet` linear-attention layer (`in_proj_qkvz` + `in_proj_ba`,
/// `Affine8`/`Affine4`/float, `gated_rmsnorm_sigmoid` with `linear_sigmoid_gate_scale` folded).
pub(crate) fn load_gigachat4_gdn(
    st: &Arc<SafeTensors>,
    l: usize,
    cfg: &GigaChat4Config,
    quant_gs: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<KdaAttention> {
    let nk = cfg.linear_num_key_heads;
    let dk = cfg.linear_key_head_dim;
    let nv = cfg.linear_num_value_heads;
    let dv = cfg.linear_value_head_dim;
    if dk != dv {
        return Err(Error::Config(format!(
            "GigaChat4 GDN requires linear_key_head_dim ({dk}) == linear_value_head_dim ({dv})"
        )));
    }
    let ratio = nv
        .checked_div(nk)
        .filter(|&r| r > 0 && r * nk == nv)
        .ok_or_else(|| {
            Error::Config(format!(
                "GigaChat4 GDN linear_num_value_heads ({nv}) must divide evenly by linear_num_key_heads ({nk})"
            ))
        })?;
    let hidden = cfg.hidden_size;
    let val_dim = nv.saturating_mul(dv);
    let qkvz_stride = dk
        .saturating_mul(2)
        .saturating_add(ratio.saturating_mul(dv).saturating_mul(2));
    let total_qkvz_rows = nk.saturating_mul(qkvz_stride);
    let ba_stride = ratio.saturating_mul(2);
    let total_ba_rows = nk.saturating_mul(ba_stride);

    let pfx = format!("model.layers.{l}.self_attn");
    let qkvz_full = load_quant_linear_with_context(
        st,
        &format!("{pfx}.in_proj_qkvz"),
        hidden,
        total_qkvz_rows,
        quant_gs,
        None,
    )?;
    let ba_full = load_quant_linear_with_context(
        st,
        &format!("{pfx}.in_proj_ba"),
        hidden,
        total_ba_rows,
        quant_gs,
        None,
    )?;

    let mut q_rows = Vec::with_capacity(val_dim);
    let mut k_rows = Vec::with_capacity(val_dim);
    let mut v_rows = Vec::with_capacity(val_dim);
    let mut g_rows = Vec::with_capacity(val_dim);
    let mut b_rows = Vec::with_capacity(nv);
    let mut f_rows = Vec::with_capacity(nv);

    for h in 0..nk {
        let q_base = h.saturating_mul(qkvz_stride);
        let k_base = q_base.saturating_add(dk);
        let v_base = k_base.saturating_add(dk);
        let z_base = v_base.saturating_add(ratio.saturating_mul(dv));
        for _ in 0..ratio {
            for d in 0..dk {
                q_rows.push(q_base.saturating_add(d));
                k_rows.push(k_base.saturating_add(d));
            }
        }
        for d in 0..ratio.saturating_mul(dv) {
            v_rows.push(v_base.saturating_add(d));
            g_rows.push(z_base.saturating_add(d));
        }

        let b_base = h.saturating_mul(ba_stride);
        let a_base = b_base.saturating_add(ratio);
        for r in 0..ratio {
            b_rows.push(b_base.saturating_add(r));
            f_rows.push(a_base.saturating_add(r));
        }
    }

    let q_proj =
        maybe_repack_resident_quant_linear(slice_reordered_rows(&qkvz_full, &q_rows)?, context)?;
    let k_proj =
        maybe_repack_resident_quant_linear(slice_reordered_rows(&qkvz_full, &k_rows)?, context)?;
    let v_proj =
        maybe_repack_resident_quant_linear(slice_reordered_rows(&qkvz_full, &v_rows)?, context)?;
    let g_proj =
        maybe_repack_resident_quant_linear(slice_reordered_rows(&qkvz_full, &g_rows)?, context)?;
    let b_proj =
        maybe_repack_resident_quant_linear(slice_reordered_rows(&ba_full, &b_rows)?, context)?;
    let f_proj =
        maybe_repack_resident_quant_linear(slice_reordered_rows(&ba_full, &f_rows)?, context)?;
    let o_proj = maybe_repack_resident_quant_linear(
        load_quant_linear_with_context(
            st,
            &format!("{pfx}.out_proj"),
            val_dim,
            hidden,
            quant_gs,
            context,
        )?,
        context,
    )?;

    let raw_conv = load_tensor_as_f32(st, &format!("{pfx}.conv1d.weight"))?;
    let (q_conv_weight, k_conv_weight, v_conv_weight) =
        expand_gdn_conv_weights(&raw_conv, nk, dk, nv, dv, cfg.linear_conv_kernel_dim)?;

    let a_log = load_tensor_as_f32(st, &format!("{pfx}.A_log"))?;
    if a_log.len() != nv {
        return Err(Error::InvalidShape(format!(
            "GigaChat4 GDN layer {l} A_log length {} != linear_num_value_heads {nv}",
            a_log.len()
        )));
    }
    let dt_bias_heads = load_tensor_as_f32(st, &format!("{pfx}.dt_bias"))?;
    if dt_bias_heads.len() != nv {
        return Err(Error::InvalidShape(format!(
            "GigaChat4 GDN layer {l} dt_bias length {} != linear_num_value_heads {nv}",
            dt_bias_heads.len()
        )));
    }
    let mut dt_bias = Vec::with_capacity(val_dim);
    for &b_val in &dt_bias_heads {
        for _ in 0..dv {
            dt_bias.push(b_val);
        }
    }

    let mut o_norm_w = load_tensor_as_f32(st, &format!("{pfx}.norm.weight"))?;
    if o_norm_w.len() != dv {
        return Err(Error::InvalidShape(format!(
            "GigaChat4 GDN layer {l} norm.weight length {} != linear_value_head_dim {dv}",
            o_norm_w.len()
        )));
    }
    if (cfg.linear_sigmoid_gate_scale - 1.0_f32).abs() > f32::EPSILON {
        for w in &mut o_norm_w {
            *w *= cfg.linear_sigmoid_gate_scale;
        }
    }
    let o_norm = RmsNorm::new(dv, cfg.linear_attn_o_norm_eps, o_norm_w);

    Ok(KdaAttention::new(
        KdaProjections {
            q_proj,
            k_proj,
            v_proj,
            f_proj,
            b_proj,
            g_proj,
            o_proj,
        },
        KdaCpuWeights {
            q_conv_weight,
            k_conv_weight,
            v_conv_weight,
            a_log,
            dt_bias,
            o_norm,
        },
    )
    .with_qwen_mode(true)
    .with_sigmoid_gate(true))
}

fn dequant_3d_multilinear(
    st: &SafeTensors,
    base_name: &str,
    (num_heads, out_rows, in_cols): (usize, usize, usize),
) -> Result<Vec<f32>> {
    let w_name = format!("{base_name}.weight");
    let desc = st
        .desc(&w_name)
        .ok_or_else(|| Error::Tensor(format!("Missing GigaChat4 MLA tensor '{w_name}'")))?;
    let total_rows = num_heads.saturating_mul(out_rows);
    let total_elems = total_rows.saturating_mul(in_cols);

    if matches!(desc.dtype, DType::BF16 | DType::F16 | DType::F32) {
        let vals = load_tensor_as_f32(st, &w_name)?;
        if vals.len() != total_elems {
            return Err(Error::InvalidShape(format!(
                "MLA tensor '{w_name}' float len {} != expected {total_elems}",
                vals.len()
            )));
        }
        return Ok(vals);
    }

    if desc.dtype != DType::U32 {
        return Err(Error::InvalidDType(format!(
            "Unsupported dtype {:?} for GigaChat4 MultiLinear '{w_name}'",
            desc.dtype
        )));
    }

    let words = bytes_to_u32_vec(&st.tensor_bytes(&w_name)?);
    let scales = load_tensor_as_f32(st, &format!("{base_name}.scales"))?;
    let biases = load_tensor_as_f32(st, &format!("{base_name}.biases"))?;
    let words_per_row_8 = in_cols.div_euclid(BYTES_PER_U32);
    let words_per_row_4 = in_cols.div_euclid(NIBBLES_PER_U32);

    let (bits, words_per_row) = if words.len() == total_rows.saturating_mul(words_per_row_8) {
        (8usize, words_per_row_8)
    } else if words.len() == total_rows.saturating_mul(words_per_row_4) {
        (4usize, words_per_row_4)
    } else {
        return Err(Error::InvalidShape(format!(
            "MLA quantized tensor '{w_name}' word len {} matches neither Affine8 ({}) nor Affine4 ({})",
            words.len(),
            total_rows.saturating_mul(words_per_row_8),
            total_rows.saturating_mul(words_per_row_4),
        )));
    };

    if total_rows == 0 || scales.len() != biases.len() || !scales.len().is_multiple_of(total_rows) {
        return Err(Error::InvalidShape(format!(
            "MLA tensor '{base_name}' scales ({}) / biases ({}) invalid for {total_rows} rows",
            scales.len(),
            biases.len()
        )));
    }
    let groups_per_row = scales.len().div_euclid(total_rows);
    let group_size = in_cols
        .checked_div(groups_per_row)
        .filter(|&g| g > 0 && g * groups_per_row == in_cols)
        .ok_or_else(|| {
            Error::InvalidShape(format!(
                "MLA tensor '{base_name}' groups_per_row ({groups_per_row}) does not divide in_cols ({in_cols})"
            ))
        })?;

    let elems_per_word = if bits == 8 {
        BYTES_PER_U32
    } else {
        NIBBLES_PER_U32
    };
    let mask = if bits == 8 { 0xFF_u32 } else { 0x0F_u32 };
    let mut out = vec![0.0_f32; total_elems];

    for r in 0..total_rows {
        let w_row = words
            .get(r * words_per_row..(r + 1) * words_per_row)
            .ok_or_else(|| Error::Tensor("MultiLinear w_q row out of bounds".to_owned()))?;
        let s_row = scales
            .get(r * groups_per_row..(r + 1) * groups_per_row)
            .ok_or_else(|| Error::Tensor("MultiLinear scales row out of bounds".to_owned()))?;
        let b_row = biases
            .get(r * groups_per_row..(r + 1) * groups_per_row)
            .ok_or_else(|| Error::Tensor("MultiLinear biases row out of bounds".to_owned()))?;
        let dst_row = out
            .get_mut(r * in_cols..(r + 1) * in_cols)
            .ok_or_else(|| Error::Tensor("MultiLinear output row out of bounds".to_owned()))?;

        for (wi, &word) in w_row.iter().enumerate() {
            let col_base = wi.saturating_mul(elems_per_word);
            for lane in 0..elems_per_word {
                let col = col_base.saturating_add(lane);
                let g = col.div_euclid(group_size);
                let [q, _, _, _] = ((word >> (lane * bits)) & mask).to_le_bytes();
                let s = *s_row.get(g).ok_or_else(|| {
                    Error::Tensor(format!(
                        "MLA tensor '{base_name}' scale group {g} out of bounds for row len {}",
                        s_row.len()
                    ))
                })?;
                let b = *b_row.get(g).ok_or_else(|| {
                    Error::Tensor(format!(
                        "MLA tensor '{base_name}' bias group {g} out of bounds for row len {}",
                        b_row.len()
                    ))
                })?;
                if let Some(slot) = dst_row.get_mut(col) {
                    *slot = f32::from(q).mul_add(s, b);
                }
            }
        }
    }
    Ok(out)
}

fn build_kv_b_from_embed_q_unembed_out(
    st: &SafeTensors,
    l: usize,
    cfg: &GigaChat4Config,
    quant_gs: usize,
) -> Result<QuantLinear> {
    let h = cfg.num_attention_heads;
    let kv_rank = cfg.kv_lora_rank;
    let nope = cfg.qk_nope_head_dim;
    let v_dim = cfg.v_head_dim;

    let embed_q_base = format!("model.layers.{l}.self_attn.embed_q");
    let unembed_base = format!("model.layers.{l}.self_attn.unembed_out");
    let embed_q = dequant_3d_multilinear(st, &embed_q_base, (h, kv_rank, nope))?;
    let unembed = dequant_3d_multilinear(st, &unembed_base, (h, v_dim, kv_rank))?;

    let head_kv_rows = nope.saturating_add(v_dim);
    let total_rows = h.saturating_mul(head_kv_rows);
    let mut kv_b_dense = vec![0.0_f32; total_rows.saturating_mul(kv_rank)];

    for head in 0..h {
        let eq_head_base = head.saturating_mul(kv_rank).saturating_mul(nope);
        let ue_head_base = head.saturating_mul(v_dim).saturating_mul(kv_rank);
        let dst_head_row = head.saturating_mul(head_kv_rows);

        // Transpose embed_q[head] from [kv_rank, nope] -> [nope, kv_rank].
        for i in 0..nope {
            let dst_row = (dst_head_row.saturating_add(i)).saturating_mul(kv_rank);
            for k in 0..kv_rank {
                let src_idx = eq_head_base
                    .saturating_add(k.saturating_mul(nope))
                    .saturating_add(i);
                if let (Some(&val), Some(dst)) =
                    (embed_q.get(src_idx), kv_b_dense.get_mut(dst_row + k))
                {
                    *dst = val;
                }
            }
        }

        // Copy unembed_out[head] ([v_dim, kv_rank]) directly.
        let v_dst_start = dst_head_row.saturating_add(nope).saturating_mul(kv_rank);
        let v_elems = v_dim.saturating_mul(kv_rank);
        if let (Some(src), Some(dst)) = (
            unembed.get(ue_head_base..ue_head_base + v_elems),
            kv_b_dense.get_mut(v_dst_start..v_dst_start + v_elems),
        ) {
            dst.copy_from_slice(src);
        }
    }

    let gs = SUPPORTED_AFFINE8_GROUPS
        .iter()
        .copied()
        .find(|&g| g <= quant_gs.max(BYTES_PER_U32) && kv_rank.is_multiple_of(g))
        .ok_or_else(|| {
            Error::InvalidShape(format!(
                "GigaChat4 MLA layer {l} kv_lora_rank ({kv_rank}) is not divisible by any supported Affine8 group size {SUPPORTED_AFFINE8_GROUPS:?}"
            ))
        })?;
    let mat = quantize_affine8(
        &kv_b_dense,
        total_rows,
        kv_rank,
        gs,
        Estimator::RoundToNearest,
    )?;
    Ok(QuantLinear::from_repacked_tiles(RepackedTiles::Affine8(
        mat,
    )))
}

/// Load a `GigaChat-4` `MLA` attention layer (with `GatedNorm` + `alpha_q`/`alpha_kv`,
/// `embed_q`+`unembed_out` or `kv_b_proj`, elementwise `gate_proj`, `YaRN` scale & `RoPE`, and `DSA`).
pub(crate) fn load_gigachat4_mla(
    st: &Arc<SafeTensors>,
    l: usize,
    cfg: &GigaChat4Config,
    spec: &ModelSpec,
    quant_gs: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<MlaAttention> {
    let pfx = format!("model.layers.{l}.self_attn");
    let hidden = cfg.hidden_size;
    let q_rank = cfg.q_lora_rank.ok_or_else(|| {
        Error::Config(format!(
            "GigaChat4 MLA layer {l} requires positive q_lora_rank"
        ))
    })?;
    let kv_rank = cfg.kv_lora_rank;
    let nope = cfg.qk_nope_head_dim;
    let rope = cfg.qk_rope_head_dim;
    let v_dim = cfg.v_head_dim;
    let num_heads = cfg.num_attention_heads;
    let q_out = num_heads.saturating_mul(nope.saturating_add(rope));
    let kv_down = kv_rank.saturating_add(rope);
    let kv_up = num_heads.saturating_mul(nope.saturating_add(v_dim));
    let v_total = num_heads.saturating_mul(v_dim);
    let sib_ctx = sibling_upload_ctx(context);

    let q_down_proj = maybe_repack_resident_quant_linear(
        load_quant_linear_with_context(
            st,
            &format!("{pfx}.q_a_proj"),
            hidden,
            q_rank,
            quant_gs,
            sib_ctx,
        )?,
        context,
    )?;
    let q_a_layernorm = load_gigachat4_norm_site(
        st,
        GigaChat4NormSite::MlaQaLayernorm(l),
        q_rank,
        cfg.rms_norm_eps,
        cfg.layernorm_gating_weight * cfg.alpha_q(),
    )?;
    let q_up_proj = maybe_repack_resident_quant_linear(
        load_quant_linear_with_context(
            st,
            &format!("{pfx}.q_b_proj"),
            q_rank,
            q_out,
            quant_gs,
            context,
        )?,
        context,
    )?;
    let kv_a_proj_with_mqa = maybe_repack_resident_quant_linear(
        load_quant_linear_with_context(
            st,
            &format!("{pfx}.kv_a_proj_with_mqa"),
            hidden,
            kv_down,
            quant_gs,
            sib_ctx,
        )?,
        context,
    )?;
    let kv_a_layernorm = load_gigachat4_norm_site(
        st,
        GigaChat4NormSite::MlaKvALayernorm(l),
        kv_rank,
        cfg.rms_norm_eps,
        cfg.layernorm_gating_weight * cfg.alpha_kv(),
    )?;

    let kv_b_proj = if st.desc(&format!("{pfx}.kv_b_proj.weight")).is_some() {
        maybe_repack_resident_quant_linear(
            load_quant_linear_with_context(
                st,
                &format!("{pfx}.kv_b_proj"),
                kv_rank,
                kv_up,
                quant_gs,
                context,
            )?,
            context,
        )?
    } else {
        build_kv_b_from_embed_q_unembed_out(st, l, cfg, quant_gs)?
    };

    let g_proj = if cfg.gated_attention {
        Some(maybe_repack_resident_quant_linear(
            load_quant_linear_with_context(
                st,
                &format!("{pfx}.gate_proj"),
                hidden,
                v_total,
                quant_gs,
                context,
            )?,
            context,
        )?)
    } else {
        None
    };

    let dense = maybe_repack_resident_quant_linear(
        load_quant_linear_with_context(
            st,
            &format!("{pfx}.o_proj"),
            v_total,
            hidden,
            quant_gs,
            context,
        )?,
        context,
    )?;

    let mla_spec = MlaSpec {
        q_lora_rank: q_rank,
        kv_lora_rank: kv_rank,
        qk_nope_head_dim: nope,
        qk_rope_head_dim: rope,
        v_head_dim: v_dim,
        num_heads: flm_common::HeadCount::new(num_heads),
    };
    let mut mla = MlaAttention::from_spec(
        MlaProjections {
            q_a_proj: q_down_proj,
            q_a_layernorm,
            q_b_proj: q_up_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            kv_b_proj,
            g_proj,
            dense,
        },
        &mla_spec,
        cfg.rope_theta,
    )
    .with_scale(cfg.mla_softmax_scale())
    .with_rope_spec(&spec.rope);

    if cfg.is_dsa_layer(l)
        && let Some(dsa_spec) = cfg.dsa_spec()
    {
        let [wq_b_tn, wk_tn, head_w_tn] = GIGACHAT4_NAMER.dsa_indexer_names(l, WeightPart::Weight);
        let wq_b_name = wq_b_tn.as_str().trim_end_matches(".weight");
        let wk_name = wk_tn.as_str().trim_end_matches(".weight");
        let head_w_name = head_w_tn.as_str().trim_end_matches(".weight");
        let k_norm_name = GIGACHAT4_NAMER.dsa_indexer_k_norm_name(l);

        let wq_b = maybe_repack_resident_quant_linear(
            load_quant_linear_with_context(
                st,
                wq_b_name,
                q_rank,
                dsa_spec.query_total_dim(),
                quant_gs,
                None,
            )?,
            context,
        )?;
        let wk = maybe_repack_resident_quant_linear(
            load_quant_linear_with_context(
                st,
                wk_name,
                hidden,
                dsa_spec.key_dim(),
                quant_gs,
                None,
            )?,
            context,
        )?;
        let weights_proj = maybe_repack_resident_quant_linear(
            load_quant_linear_with_context(
                st,
                head_w_name,
                hidden,
                dsa_spec.index_n_heads as usize,
                quant_gs,
                None,
            )?,
            context,
        )?;
        let k_norm = load_rmsnorm(st, k_norm_name.as_str(), dsa_spec.key_dim(), DSA_K_NORM_EPS)?;
        let indexer =
            DsaLightningIndexer::new(dsa_spec, wq_b, wk, k_norm, weights_proj, cfg.rope_theta)
                .with_rope_spec(cfg.qk_rope_head_dim, &spec.rope, RopeStyle::Neox);
        mla = mla.with_dsa_indexer(indexer);
    }

    Ok(mla)
}
