//! Native compact `4.25 bpw` OCP `MXFP4` (`E2M1` + `E8M0`) device upload helpers for single and
//! stacked `MoE` matrices (with automatic SSBO-safe expert banking).

use std::sync::Arc;

use flm_ops::kernels::moe_mxfp4::mxfp4_expert_scale_stride_words;
use gpu_compute::{ComputeDevice, TypedBuffer};

use super::{
    DeviceQuantWeights, QuantScaleBiasBuffers, U32_BYTES, compute_stacked_experts_per_bank,
    device_max_ssbo_binding_bytes, upload_expert_banks_with,
};
use crate::{
    model::graph_weights::types::{
        QuantExtent, QuantSchemeTag, WeightRef, length_mismatch, unsupported, upload_failed,
    },
    modules::linear::{QuantLinear, RepackedTiles},
};

const ERR_EXPECTED_MXFP4_TILE: &str = "expected RepackedTiles::Mxfp4 for MXFP4 upload";

/// Uploads one compact `4.25 bpw` `MXFP4` matrix onto `ctx`.
///
/// # Errors
/// Returns [`flm_common::Error`] if `linear` does not hold a valid `Mxfp4` tile or upload fails.
pub(super) fn upload_single_mxfp4_matrix(
    ctx: &dyn ComputeDevice,
    linear: &QuantLinear,
    extent: QuantExtent,
    what: WeightRef,
) -> flm_common::Result<DeviceQuantWeights> {
    let Some(RepackedTiles::Mxfp4(mat)) = linear.repacked_tile_4x8() else {
        return Err(unsupported(what, ERR_EXPECTED_MXFP4_TILE));
    };
    let w_len = mat.w_q_word_len();
    if w_len != extent.words {
        return Err(length_mismatch(what, extent.words, w_len));
    }
    let scale_words_len = mat.scales_byte_len().div_ceil(U32_BYTES);
    if scale_words_len != extent.groups {
        return Err(length_mismatch(what, extent.groups, scale_words_len));
    }
    let mut scale_words = vec![0_u32; extent.groups];
    let w_q = match mat {
        crate::modules::linear::Mxfp4Tile::Owned(owned) => {
            flm_quant::pack_e8m0_scales_zero_padded_into(&owned.scales_e8m0, &mut scale_words)?;
            TypedBuffer::<u32>::storage_from(ctx, &owned.w_q)
                .map_err(|e| upload_failed(what, extent.words.saturating_mul(U32_BYTES), &e))?
        }
        crate::modules::linear::Mxfp4Tile::MappedGguf(_) => {
            let mut staged_w = vec![0_u32; extent.words];
            mat.repack_into_packed_u32(&mut staged_w, &mut scale_words)?;
            mat.advise_dontneed();
            TypedBuffer::<u32>::storage_from(ctx, &staged_w)
                .map_err(|e| upload_failed(what, extent.words.saturating_mul(U32_BYTES), &e))?
        }
    };
    let scales = TypedBuffer::<u32>::storage_from(ctx, &scale_words)
        .map_err(|e| upload_failed(what, extent.groups.saturating_mul(U32_BYTES), &e))?;
    let total_bytes = w_q.size_bytes().saturating_add(scales.size_bytes());
    flm_ops::registry::record_gpu_weight_upload_bytes(total_bytes);
    Ok(DeviceQuantWeights {
        w_q: Arc::new(w_q),
        scale_bias: QuantScaleBiasBuffers::Mxfp4ScalesE8m0(Arc::new(scales)),
        scheme: QuantSchemeTag::Mxfp4,
        extra_expert_banks: Vec::new(),
    })
}

fn upload_single_mxfp4_expert_bank(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    extent: QuantExtent,
    what: WeightRef,
) -> flm_common::Result<DeviceQuantWeights> {
    let count = experts.len();
    let total_words = extent.words.saturating_mul(count);
    let total_scale_words = extent.groups.saturating_mul(count);
    let mut staged_w = vec![0_u32; total_words];
    let mut staged_s = vec![0_u32; total_scale_words];
    for ((expert, dst_w), dst_s) in experts
        .iter()
        .zip(staged_w.chunks_exact_mut(extent.words))
        .zip(staged_s.chunks_exact_mut(extent.groups))
    {
        let Some(RepackedTiles::Mxfp4(mat)) = expert.repacked_tile_4x8() else {
            return Err(unsupported(what, ERR_EXPECTED_MXFP4_TILE));
        };
        let w_len = mat.w_q_word_len();
        if w_len != extent.words {
            return Err(length_mismatch(what, extent.words, w_len));
        }
        let s_stride = mxfp4_expert_scale_stride_words(expert.out_features, expert.in_features);
        let scale_words_len = mat.scales_byte_len().div_ceil(U32_BYTES);
        if scale_words_len != s_stride || s_stride != extent.groups {
            return Err(length_mismatch(what, extent.groups, scale_words_len));
        }
        mat.repack_into_packed_u32(dst_w, dst_s)?;
        mat.advise_dontneed();
    }
    let w_q = TypedBuffer::<u32>::storage_from(ctx, &staged_w)
        .map_err(|e| upload_failed(what, staged_w.len().saturating_mul(U32_BYTES), &e))?;
    let scales = TypedBuffer::<u32>::storage_from(ctx, &staged_s)
        .map_err(|e| upload_failed(what, staged_s.len().saturating_mul(U32_BYTES), &e))?;
    let total_bytes = w_q.size_bytes().saturating_add(scales.size_bytes());
    flm_ops::registry::record_gpu_weight_upload_bytes(total_bytes);
    Ok(DeviceQuantWeights {
        w_q: Arc::new(w_q),
        scale_bias: QuantScaleBiasBuffers::Mxfp4ScalesE8m0(Arc::new(scales)),
        scheme: QuantSchemeTag::Mxfp4,
        extra_expert_banks: Vec::new(),
    })
}

/// Uploads stacked `MXFP4` routed experts onto `ctx`, automatically banking across SSBO limits.
///
/// # Errors
/// Returns [`flm_common::Error`] on shape mismatch or device upload failure.
pub(super) fn upload_stacked_mxfp4_experts(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    extent: QuantExtent,
    what: WeightRef,
) -> flm_common::Result<DeviceQuantWeights> {
    let single_max_bytes = extent
        .words
        .saturating_mul(U32_BYTES)
        .max(extent.groups.saturating_mul(U32_BYTES));
    let experts_per_bank = compute_stacked_experts_per_bank(
        device_max_ssbo_binding_bytes(ctx),
        single_max_bytes,
        experts.len(),
        what,
    )?;
    upload_expert_banks_with(experts, experts_per_bank, what, |bank_experts| {
        upload_single_mxfp4_expert_bank(ctx, bank_experts, extent, what)
    })
}
