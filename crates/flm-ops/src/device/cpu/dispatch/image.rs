//! CPU dispatch for image preprocessing and patchification kernels.

use gpu_compute::{buffer::BufferRef, error::DeviceError};

use super::common::{
    extract_params, get_binding, read_f32_vec, read_u8_vec, read_u32_vec, write_f32_slice,
};
use crate::kernels::{
    image_patchify::{
        ImagePatchifyCpuInputs, ImagePatchifyParams, ImageResampleFilter, image_patchify_cpu,
    },
    pixel_unshuffle::{PixelUnshuffleParams, PixelUnshuffleReduce, pixel_unshuffle_cpu},
    scatter_rows::{ScatterRowsParams, scatter_rows_cpu},
};

const DEFAULT_PATCH_SIZE: usize = 14;
const DEFAULT_MERGE_SIZE: usize = 2;
const RGB_CHANNELS: usize = 3;
const ERR_IMAGE_PATCHIFY_FAIL: &str = "image_patchify CPU execution failed";
const ERR_PIXEL_UNSHUFFLE_FAIL: &str = "pixel_unshuffle CPU execution failed";
const ERR_SCATTER_ROWS_FAIL: &str = "scatter_rows CPU execution failed";

pub(super) fn dispatch_image_patchify(
    filter: ImageResampleFilter,
    temporal_size: usize,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: ImagePatchifyParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let out_ref = get_binding(bindings, 1)?;

    let in_bytes = read_u8_vec(in_ref)?;
    let src_w = p.src_w as usize;
    let src_h = p.src_h as usize;
    let dst_w = p.dst_w as usize;
    let dst_h = p.dst_h as usize;

    let patch_size = DEFAULT_PATCH_SIZE;
    let merge_size = DEFAULT_MERGE_SIZE;

    let num_patches = dst_w.div_euclid(patch_size) * dst_h.div_euclid(patch_size);
    let patch_dim = RGB_CHANNELS * temporal_size * patch_size * patch_size;
    let total_required = (p.group_idx as usize + 1) * num_patches * patch_dim;
    let mut out_patches = if out_ref.len_bytes >= 4 {
        read_f32_vec(out_ref)?
    } else {
        vec![0.0f32; total_required]
    };
    if out_patches.len() < total_required {
        out_patches.resize(total_required, 0.0f32);
    }

    let mut inputs = ImagePatchifyCpuInputs {
        in_rgb8: &in_bytes,
        src_w,
        src_h,
        dst_w,
        dst_h,
        patch_size,
        merge_size,
        temporal_size,
        temporal_idx: p.temporal_idx as usize,
        group_idx: p.group_idx as usize,
        rescale_factor: p.rescale_factor,
        image_mean: [p.mean_r, p.mean_g, p.mean_b],
        image_std: [p.std_r, p.std_g, p.std_b],
        resample: filter,
        out_patches: &mut out_patches,
    };

    image_patchify_cpu(&mut inputs).map_err(|err| DeviceError::ExecutionFailed {
        reason: format!("{ERR_IMAGE_PATCHIFY_FAIL}: {err}"),
    })?;

    write_f32_slice(out_ref, &out_patches)
}

pub(super) fn dispatch_pixel_unshuffle(
    reduce: PixelUnshuffleReduce,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: PixelUnshuffleParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let out_ref = get_binding(bindings, 1)?;

    let in_tokens = read_f32_vec(in_ref)?;
    let num_out_rows = p.num_output_rows as usize;
    let in_dim = p.in_dim as usize;
    let out_dim = p.out_dim as usize;
    let merge = p.merge as usize;
    let in_rows = num_out_rows.saturating_mul(merge).saturating_mul(merge);

    let mut out_tokens = vec![0.0f32; num_out_rows.saturating_mul(out_dim)];
    pixel_unshuffle_cpu(&in_tokens, &mut out_tokens, in_rows, in_dim, merge, reduce).map_err(
        |err| DeviceError::ExecutionFailed {
            reason: format!("{ERR_PIXEL_UNSHUFFLE_FAIL}: {err}"),
        },
    )?;

    write_f32_slice(out_ref, &out_tokens)
}

pub(super) fn dispatch_scatter_rows(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: ScatterRowsParams = extract_params(params)?;
    let src_ref = get_binding(bindings, 0)?;
    let pos_ref = get_binding(bindings, 1)?;
    let dst_ref = get_binding(bindings, 2)?;

    let src_embeddings = read_f32_vec(src_ref)?;
    let dst_positions = read_u32_vec(pos_ref)?;
    let mut dst_h = read_f32_vec(dst_ref)?;
    let num_rows = p.num_rows as usize;
    let hidden_dim = p.hidden_dim as usize;

    scatter_rows_cpu(
        &src_embeddings,
        &dst_positions,
        &mut dst_h,
        num_rows,
        hidden_dim,
    )
    .map_err(|err| DeviceError::ExecutionFailed {
        reason: format!("{ERR_SCATTER_ROWS_FAIL}: {err}"),
    })?;

    write_f32_slice(dst_ref, &dst_h)
}
