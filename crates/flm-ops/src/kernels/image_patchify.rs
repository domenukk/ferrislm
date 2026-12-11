//! Fused image preprocessing: RGB8 read + resample + normalize + patchify in merge-ordered layout.
//!
//! Evaluates image preprocessing directly on GPU in a single dispatch without intermediate
//! `pixel_values` tensors in host or device memory.

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use crate::tensor::GpuTensor;

/// Kernel identifier for fused image patchify with bicubic resampling.
pub const ID_IMAGE_PATCHIFY_BICUBIC: KernelId = KernelId::new("image_patchify_bicubic");
/// Kernel identifier for fused image patchify with bilinear resampling.
pub const ID_IMAGE_PATCHIFY_BILINEAR: KernelId = KernelId::new("image_patchify_bilinear");
/// Kernel identifier for fused video patchify with temporal pairs and bicubic resampling.
pub const ID_IMAGE_PATCHIFY_VIDEO_BICUBIC: KernelId = KernelId::new("image_patchify_video_bicubic");

/// Workgroup invocation count for `image_patchify` (256 threads).
pub const IMAGE_PATCHIFY_WORKGROUP_SIZE: u32 = 256;

/// Image resampling algorithm for spatial resize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageResampleFilter {
    /// Bicubic interpolation with PIL-compatible antialiasing window.
    Bicubic,
    /// Bilinear interpolation.
    Bilinear,
}

const ERR_RGB8_LEN_MISMATCH: &str =
    "RGB8 input byte buffer length does not match src_w * src_h * 3";
const ERR_OUT_CAPACITY_TOO_SMALL: &str =
    "output patch tensor capacity is too small for gathered patches";
const ERR_INVALID_PATCH_SIZE: &str =
    "patch_size or merge_size must be greater than zero and divide destination dimensions";
const ERR_INVALID_TEMPORAL_INDEX: &str =
    "temporal_idx must be strictly less than temporal_size and temporal_size > 0";

/// Push constant parameters for fused image patchify (`image_patchify`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct ImagePatchifyParams {
    /// Source image width in pixels.
    pub src_w: u32,
    /// Source image height in pixels.
    pub src_h: u32,
    /// Destination resized width in pixels.
    pub dst_w: u32,
    /// Destination resized height in pixels.
    pub dst_h: u32,
    /// Pixel rescale factor (typically `1.0 / 255.0`).
    pub rescale_factor: f32,
    /// Normalization mean for red channel.
    pub mean_r: f32,
    /// Normalization mean for green channel.
    pub mean_g: f32,
    /// Normalization mean for blue channel.
    pub mean_b: f32,
    /// Normalization standard deviation for red channel.
    pub std_r: f32,
    /// Normalization standard deviation for green channel.
    pub std_g: f32,
    /// Normalization standard deviation for blue channel.
    pub std_b: f32,
    /// Temporal frame index within the temporal patch (e.g. 0 or 1 when `TEMPORAL = 2`).
    pub temporal_idx: u32,
    /// Temporal group index across the video sequence (`0..grid_t`).
    pub group_idx: u32,
    /// Alignment padding to 64 bytes.
    pub pad0: u32,
    /// Alignment padding to 64 bytes.
    pub pad1: u32,
    /// Alignment padding to 64 bytes.
    pub pad2: u32,
}

impl ImagePatchifyParams {
    /// Construct parameters for still 2D image patchify (`temporal_idx: 0, group_idx: 0`).
    #[must_use]
    pub const fn new_2d(
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        rescale_factor: f32,
        mean: [f32; 3],
        std: [f32; 3],
    ) -> Self {
        Self {
            src_w,
            src_h,
            dst_w,
            dst_h,
            rescale_factor,
            mean_r: mean[0],
            mean_g: mean[1],
            mean_b: mean[2],
            std_r: std[0],
            std_g: std[1],
            std_b: std[2],
            temporal_idx: 0,
            group_idx: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        }
    }

    /// Set temporal frame index and group index for video patchification.
    #[must_use]
    pub const fn with_temporal(mut self, temporal_idx: u32, group_idx: u32) -> Self {
        self.temporal_idx = temporal_idx;
        self.group_idx = group_idx;
        self
    }
}

/// Inputs for CPU reference execution of fused image patchify.
#[derive(Debug)]
pub struct ImagePatchifyCpuInputs<'a> {
    /// Raw unpadded linear RGB8 input bytes (`src_w * src_h * 3`).
    pub in_rgb8: &'a [u8],
    /// Source image width.
    pub src_w: usize,
    /// Source image height.
    pub src_h: usize,
    /// Resized target width.
    pub dst_w: usize,
    /// Resized target height.
    pub dst_h: usize,
    /// `ViT` spatial patch size (e.g. 14).
    pub patch_size: usize,
    /// Spatial patch merge factor (e.g. 2 for 2x2 merge, 1 for identity).
    pub merge_size: usize,
    /// Temporal frames per patch (typically 1 for still images, 2 for video).
    pub temporal_size: usize,
    /// Temporal frame index within the temporal patch (`0..temporal_size`).
    pub temporal_idx: usize,
    /// Temporal group index across the video sequence (`0..grid_t`).
    pub group_idx: usize,
    /// Rescaling multiplier applied before normalization (typically `1.0 / 255.0`).
    pub rescale_factor: f32,
    /// Per-channel RGB mean `[R, G, B]`.
    pub image_mean: [f32; 3],
    /// Per-channel RGB standard deviation `[R, G, B]`.
    pub image_std: [f32; 3],
    /// Resampling interpolation filter.
    pub resample: ImageResampleFilter,
    /// Output buffer receiving patches in `[num_patches, C*T*P*P]` merge layout.
    pub out_patches: &'a mut [f32],
}

#[inline]
fn keys_bicubic(t: f32) -> f32 {
    let at = t.abs();
    if at < 1.0 {
        ((1.5 * at - 2.5) * at) * at + 1.0
    } else if at < 2.0 {
        (((-0.5 * at + 2.5) * at) - 4.0) * at + 2.0
    } else {
        0.0
    }
}

#[inline]
fn usize_to_f32(v: usize) -> f32 {
    let hi = match u16::try_from(v.div_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(v.rem_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) * 65_536.0 + f32::from(lo)
}

#[inline]
fn f32_to_usize_trunc(v: f32) -> usize {
    if v < 1.0 || v.is_nan() {
        return 0;
    }
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp < 127 {
        return 0;
    }
    let mant = ((bits & 0x7F_FFFF) | 0x80_0000) as usize;
    if exp >= 158 {
        usize::MAX
    } else if exp >= 150 {
        mant << (exp - 150)
    } else {
        mant >> (150 - exp)
    }
}

/// Exact CPU reference for fused image patchify with PIL antialiasing and merge ordering.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions do not align with `patch_size` or output buffer is too small.
pub fn image_patchify_cpu(inputs: &mut ImagePatchifyCpuInputs<'_>) -> Result<()> {
    let expected_src_len = inputs.src_w.saturating_mul(inputs.src_h).saturating_mul(3);
    if inputs.in_rgb8.len() != expected_src_len {
        return Err(Error::InvalidShape(ERR_RGB8_LEN_MISMATCH.to_owned()));
    }
    if inputs.patch_size == 0
        || inputs.merge_size == 0
        || !inputs.dst_w.is_multiple_of(inputs.patch_size)
        || !inputs.dst_h.is_multiple_of(inputs.patch_size)
    {
        return Err(Error::InvalidShape(ERR_INVALID_PATCH_SIZE.to_owned()));
    }

    let grid_h = inputs.dst_h.div_euclid(inputs.patch_size);
    let grid_w = inputs.dst_w.div_euclid(inputs.patch_size);
    let num_patches = grid_h.saturating_mul(grid_w);
    let p_area = inputs.patch_size.saturating_mul(inputs.patch_size);
    let patch_stride = 3usize
        .saturating_mul(inputs.temporal_size)
        .saturating_mul(p_area);
    let required_elements = (inputs.group_idx.saturating_add(1))
        .saturating_mul(num_patches)
        .saturating_mul(patch_stride);

    if inputs.out_patches.len() < required_elements {
        return Err(Error::InvalidShape(ERR_OUT_CAPACITY_TOO_SMALL.to_owned()));
    }
    if inputs.temporal_size == 0 || inputs.temporal_idx >= inputs.temporal_size {
        return Err(Error::InvalidShape(ERR_INVALID_TEMPORAL_INDEX.to_owned()));
    }

    let width_f32 = usize_to_f32(inputs.src_w);
    let height_f32 = usize_to_f32(inputs.src_h);
    let scale_x = usize_to_f32(inputs.dst_w) / width_f32;
    let scale_y = usize_to_f32(inputs.dst_h) / height_f32;
    let filter_scale_x = (1.0 / scale_x).max(1.0);
    let filter_scale_y = (1.0 / scale_y).max(1.0);
    let radius_x = 2.0 * filter_scale_x;
    let radius_y = 2.0 * filter_scale_y;

    let merged_w = grid_w.div_euclid(inputs.merge_size);
    let [mean_r, mean_g, mean_b] = inputs.image_mean;
    let [std_r, std_g, std_b] = inputs.image_std;

    for dst_y in 0..inputs.dst_h {
        let center_y = (usize_to_f32(dst_y) + 0.5) / scale_y - 0.5;
        let py = dst_y.div_euclid(inputs.patch_size);
        let subpatch_row = dst_y % inputs.patch_size;

        for dst_x in 0..inputs.dst_w {
            let center_x = (usize_to_f32(dst_x) + 0.5) / scale_x - 0.5;
            let px = dst_x.div_euclid(inputs.patch_size);
            let subpatch_col = dst_x % inputs.patch_size;

            let (acc_r, acc_g, acc_b) = match inputs.resample {
                ImageResampleFilter::Bicubic => {
                    let first_src_x =
                        f32_to_usize_trunc(((center_x - radius_x).floor() + 1.0).max(0.0));
                    let last_src_x = f32_to_usize_trunc(
                        ((center_x + radius_x).ceil() - 1.0).min(width_f32 - 1.0),
                    );
                    let first_src_y =
                        f32_to_usize_trunc(((center_y - radius_y).floor() + 1.0).max(0.0));
                    let last_src_y = f32_to_usize_trunc(
                        ((center_y + radius_y).ceil() - 1.0).min(height_f32 - 1.0),
                    );

                    let mut total_weight_col = 0.0f32;
                    for sx in first_src_x..=last_src_x {
                        total_weight_col +=
                            keys_bicubic((usize_to_f32(sx) - center_x) / filter_scale_x);
                    }
                    let norm_weight_col = if total_weight_col == 0.0 {
                        1.0
                    } else {
                        1.0 / total_weight_col
                    };

                    let mut total_weight_row = 0.0f32;
                    for sy in first_src_y..=last_src_y {
                        total_weight_row +=
                            keys_bicubic((usize_to_f32(sy) - center_y) / filter_scale_y);
                    }
                    let norm_weight_row = if total_weight_row == 0.0 {
                        1.0
                    } else {
                        1.0 / total_weight_row
                    };

                    let mut r = 0.0f32;
                    let mut g = 0.0f32;
                    let mut b = 0.0f32;

                    for sy in first_src_y..=last_src_y {
                        let wy = keys_bicubic((usize_to_f32(sy) - center_y) / filter_scale_y)
                            * norm_weight_row;
                        let row_offset = sy.saturating_mul(inputs.src_w).saturating_mul(3);
                        for sx in first_src_x..=last_src_x {
                            let wx = keys_bicubic((usize_to_f32(sx) - center_x) / filter_scale_x)
                                * norm_weight_col;
                            let w = wx * wy;
                            let idx = row_offset.saturating_add(sx.saturating_mul(3));
                            if let Some(&[rb, gb, bb]) = inputs.in_rgb8.get(idx..idx + 3) {
                                r += w * f32::from(rb);
                                g += w * f32::from(gb);
                                b += w * f32::from(bb);
                            }
                        }
                    }
                    (r, g, b)
                }
                ImageResampleFilter::Bilinear => {
                    let max_x = usize_to_f32(inputs.src_w.saturating_sub(1));
                    let clamped_x = center_x.clamp(0.0, max_x);
                    let x0 = f32_to_usize_trunc(clamped_x.floor()).min(inputs.src_w - 1);
                    let x1 = (x0 + 1).min(inputs.src_w - 1);
                    let fx = (clamped_x - usize_to_f32(x0)).clamp(0.0, 1.0);

                    let max_y = usize_to_f32(inputs.src_h.saturating_sub(1));
                    let clamped_y = center_y.clamp(0.0, max_y);
                    let y0 = f32_to_usize_trunc(clamped_y.floor()).min(inputs.src_h - 1);
                    let y1 = (y0 + 1).min(inputs.src_h - 1);
                    let fy = (clamped_y - usize_to_f32(y0)).clamp(0.0, 1.0);

                    let idx00 = (y0 * inputs.src_w + x0) * 3;
                    let idx10 = (y0 * inputs.src_w + x1) * 3;
                    let idx01 = (y1 * inputs.src_w + x0) * 3;
                    let idx11 = (y1 * inputs.src_w + x1) * 3;

                    let interp = |c: usize| -> f32 {
                        let v00 = inputs.in_rgb8.get(idx00 + c).map_or(0.0, |&v| f32::from(v));
                        let v10 = inputs.in_rgb8.get(idx10 + c).map_or(0.0, |&v| f32::from(v));
                        let v01 = inputs.in_rgb8.get(idx01 + c).map_or(0.0, |&v| f32::from(v));
                        let v11 = inputs.in_rgb8.get(idx11 + c).map_or(0.0, |&v| f32::from(v));
                        let top = v00 + fx * (v10 - v00);
                        let bot = v01 + fx * (v11 - v01);
                        top + fy * (bot - top)
                    };
                    (interp(0), interp(1), interp(2))
                }
            };

            let norm_r = (acc_r * inputs.rescale_factor - mean_r) / std_r;
            let norm_g = (acc_g * inputs.rescale_factor - mean_g) / std_g;
            let norm_b = (acc_b * inputs.rescale_factor - mean_b) / std_b;

            let m_row = py.div_euclid(inputs.merge_size);
            let m_col = px.div_euclid(inputs.merge_size);
            let in_m_row = py % inputs.merge_size;
            let in_m_col = px % inputs.merge_size;

            let spatial_patch_row = (m_row * merged_w + m_col)
                * (inputs.merge_size * inputs.merge_size)
                + (in_m_row * inputs.merge_size + in_m_col);
            let patch_row = inputs.group_idx * num_patches + spatial_patch_row;

            let base_col = subpatch_row * inputs.patch_size + subpatch_col;
            let row_offset = patch_row * patch_stride;
            let temporal_channel_offset = inputs.temporal_idx * 3 * p_area;
            let base_out = row_offset + temporal_channel_offset + base_col;

            if let Some(slot) = inputs.out_patches.get_mut(base_out) {
                *slot = norm_r;
            }
            if let Some(slot) = inputs.out_patches.get_mut(base_out + p_area) {
                *slot = norm_g;
            }
            if let Some(slot) = inputs.out_patches.get_mut(base_out + 2 * p_area) {
                *slot = norm_b;
            }
        }
    }

    Ok(())
}

/// Dispatches fused image patchify on the GPU.
///
/// # Errors
/// Returns [`Error::Compute`] if GPU dispatch fails.
pub fn image_patchify_gpu(
    kernel: &dyn ComputeKernel,
    in_rgb8: &GpuTensor,
    out_patches: &GpuTensor,
    params: &ImagePatchifyParams,
) -> Result<()> {
    let total_pixels = params.dst_w.saturating_mul(params.dst_h);
    let grid = Dispatch::x(total_pixels.div_ceil(IMAGE_PATCHIFY_WORKGROUP_SIZE));

    crate::kernels::dispatch_kernel_sync(
        in_rgb8.device().as_ref(),
        kernel,
        grid,
        &[in_rgb8, out_patches],
        params,
    )
}

/// Uploads `in_rgb8` to `device`, dispatches `kernel`, and reads back `out_patches`.
///
/// Supports `image_patchify_bicubic` or `image_patchify_bilinear`, producing a
/// `[num_patches, 3 * temporal_size * patch_size^2]` patch matrix.
///
/// # Errors
/// Returns [`Error`] if dimensions are invalid, allocation fails, or GPU dispatch/readback fails.
pub fn image_patchify_gpu_slice(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    kernel: &dyn ComputeKernel,
    in_rgb8: &[u8],
    params: &ImagePatchifyParams,
    patch_size: usize,
    temporal_size: usize,
    out_patches: &mut [f32],
) -> Result<()> {
    let expected_src = (params.src_w as usize)
        .saturating_mul(params.src_h as usize)
        .saturating_mul(3);
    if in_rgb8.len() != expected_src {
        return Err(Error::InvalidShape(ERR_RGB8_LEN_MISMATCH.to_owned()));
    }
    if patch_size == 0
        || !(params.dst_w as usize).is_multiple_of(patch_size)
        || !(params.dst_h as usize).is_multiple_of(patch_size)
    {
        return Err(Error::InvalidShape(ERR_INVALID_PATCH_SIZE.to_owned()));
    }
    if temporal_size == 0 || (params.temporal_idx as usize) >= temporal_size {
        return Err(Error::InvalidShape(ERR_INVALID_TEMPORAL_INDEX.to_owned()));
    }
    let num_patches = (params.dst_w as usize)
        .div_euclid(patch_size)
        .saturating_mul((params.dst_h as usize).div_euclid(patch_size));
    let patch_stride = 3usize
        .saturating_mul(temporal_size)
        .saturating_mul(patch_size)
        .saturating_mul(patch_size);
    let required = ((params.group_idx as usize).saturating_add(1))
        .saturating_mul(num_patches)
        .saturating_mul(patch_stride);
    if out_patches.len() < required {
        return Err(Error::InvalidShape(ERR_OUT_CAPACITY_TOO_SMALL.to_owned()));
    }

    let mut padded_rgb = in_rgb8.to_vec();
    while !padded_rgb.len().is_multiple_of(4) {
        padded_rgb.push(0);
    }
    let words: &[u32] = bytemuck::cast_slice(&padded_rgb);
    let in_tensor = GpuTensor::from_u32(
        std::sync::Arc::clone(device),
        flm_common::Shape::new(&[words.len()])?,
        words,
    )?;
    let out_tensor = GpuTensor::from_f32(
        std::sync::Arc::clone(device),
        flm_common::Shape::new(&[out_patches.len()])?,
        out_patches,
    )?;
    image_patchify_gpu(kernel, &in_tensor, &out_tensor, params)?;
    let readback = out_tensor.read_f32()?;
    out_patches.copy_from_slice(&readback);
    Ok(())
}
