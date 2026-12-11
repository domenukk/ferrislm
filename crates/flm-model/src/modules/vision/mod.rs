//! Multimodal Vision Input Pipeline
//!
//! Provides `VisionPatchProjector` and associated utilities to process
//! raw RGB images into embeddings for language models.

use std::{num::TryFromIntError, sync::Arc};

use thiserror::Error;

use super::vision_transformer::{
    device_cache::WeakDeviceWeightCache, tower_gpu::LinearDeviceWeights,
};

/// Number of interleaved colour channels in a decoded RGB image.
pub(super) const RGB_CHANNELS: usize = 3;

/// Largest image side length, in pixels, that the resampler accepts.
///
/// Every coordinate up to this bound is exactly representable in an `f32`, which is
/// what lets the resize arithmetic run without a precision-losing conversion.
pub(super) const MAX_IMAGE_DIM: u16 = u16::MAX;

/// Divisor used to halve the remaining span while bisecting the pixel grid.
const BISECTION_DIVISOR: u16 = 2;

/// Number of products accumulated per unrolled dot-product chunk.
const DOT_CHUNK: usize = 16;

/// Supported image formats for the vision pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageMimeType {
    /// PNG image format.
    Png,
    /// JPEG image format.
    Jpeg,
    /// WEBP image format.
    Webp,
}

/// Vision pipeline error.
#[derive(Error, Debug)]
pub enum VisionError {
    /// Invalid image dimensions for patch extraction.
    #[error("Invalid image dimensions (must be multiple of patch size): {width}x{height}")]
    InvalidDimensions {
        /// Image width
        width: usize,
        /// Image height
        height: usize,
    },
    /// Unsupported image format.
    #[error("Unsupported image format: {0:?}")]
    UnsupportedFormat(ImageMimeType),
    /// Dimension mismatch for projection weights or bias.
    #[error("Dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch {
        /// Expected dimension
        expected: usize,
        /// Actual dimension
        got: usize,
    },
    /// The patch size is zero, so the image cannot be partitioned.
    #[error("Patch size must be non-zero")]
    ZeroPatchSize,
    /// An image side length exceeds the largest exactly representable pixel grid.
    #[error("Image dimension {dim} exceeds the maximum supported dimension {max}")]
    DimensionTooLarge {
        /// The offending dimension
        dim: usize,
        /// Largest accepted dimension
        max: usize,
        /// Underlying conversion failure
        #[source]
        source: TryFromIntError,
    },
    /// A resampled coordinate fell outside the representable pixel grid.
    #[error("Resampled coordinate {value} is outside the supported range [0, {max}]")]
    CoordinateOutOfRange {
        /// The offending coordinate
        value: f32,
        /// Largest accepted coordinate
        max: usize,
    },
    /// A computed buffer offset escaped its slice (internal invariant failure).
    #[error("Buffer offset {offset} exceeds buffer length {len}")]
    BufferOutOfBounds {
        /// First element index that was requested
        offset: usize,
        /// Length of the slice that was indexed
        len: usize,
    },
    /// GPU compute kernel dispatch or device buffer transfer failure.
    #[error("Vision GPU compute error: {0}")]
    Compute(String),
}

/// Converts a pixel count into the `f32` domain used by the resampling arithmetic.
pub(super) fn dim_to_f32(dim: usize) -> Result<f32, VisionError> {
    u16::try_from(dim)
        .map(f32::from)
        .map_err(|source| VisionError::DimensionTooLarge {
            dim,
            max: usize::from(MAX_IMAGE_DIM),
            source,
        })
}

/// Returns the integral part of a pixel coordinate without a float-to-integer cast.
fn floor_to_pixel(value: f32) -> Result<usize, VisionError> {
    if value.is_nan() || value <= 0.0 {
        return Ok(0);
    }
    if value > f32::from(MAX_IMAGE_DIM) {
        return Err(VisionError::CoordinateOutOfRange {
            value,
            max: usize::from(MAX_IMAGE_DIM),
        });
    }

    let mut low: u16 = 0;
    let mut high: u16 = MAX_IMAGE_DIM;
    while low < high {
        let mid = low + (high - low).div_ceil(BISECTION_DIVISOR);
        if f32::from(mid) <= value {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    Ok(usize::from(low))
}

/// A projection bridge for vision models (e.g., SigLIP/ViT).
///
/// Ingests decoded RGB patches, flattens them, and projects them linearly
/// into a sequence of token embeddings suitable for a language model.
#[derive(Debug, Clone)]
pub struct VisionPatchProjector {
    /// The size of each square patch (e.g., 14 or 16).
    pub patch_size: usize,
    /// The target hidden dimension size of the language model embeddings.
    pub hidden_size: usize,
    /// Linear project weights of shape `[hidden_size, patch_size * patch_size * 3]`.
    pub weights: Vec<f32>,
    /// Optional linear project bias of shape `[hidden_size]`.
    pub bias: Option<Vec<f32>>,
    /// Persistent weak-device GPU weight cache (`L180.E`).
    pub(crate) device_cache: Arc<WeakDeviceWeightCache<LinearDeviceWeights>>,
}

impl VisionPatchProjector {
    /// Creates a new `VisionPatchProjector` and validates parameter shapes.
    ///
    /// # Errors
    /// Returns [`VisionError::ZeroPatchSize`] when `patch_size` is `0`, and
    /// [`VisionError::DimensionMismatch`] when `weights` is not exactly
    /// `hidden_size * patch_size * patch_size * 3` elements long or when a supplied
    /// `bias` is not exactly `hidden_size` elements long.
    pub fn new(
        patch_size: usize,
        hidden_size: usize,
        weights: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, VisionError> {
        Self::validate_patch_size(patch_size)?;
        let patch_dim = patch_size * patch_size * RGB_CHANNELS;
        if weights.len() != hidden_size * patch_dim {
            return Err(VisionError::DimensionMismatch {
                expected: hidden_size * patch_dim,
                got: weights.len(),
            });
        }
        if let Some(ref b) = bias
            && b.len() != hidden_size
        {
            return Err(VisionError::DimensionMismatch {
                expected: hidden_size,
                got: b.len(),
            });
        }
        Ok(Self {
            patch_size,
            hidden_size,
            weights,
            bias,
            device_cache: Arc::new(WeakDeviceWeightCache::new()),
        })
    }

    pub(super) const fn validate_patch_size(patch_size: usize) -> Result<(), VisionError> {
        if patch_size == 0 {
            return Err(VisionError::ZeroPatchSize);
        }
        Ok(())
    }

    /// Validates that an image format is supported by the pipeline.
    ///
    /// # Errors
    /// Returns [`VisionError::UnsupportedFormat`] for a format the pipeline cannot decode.
    pub const fn validate_format(&self, mime: ImageMimeType) -> Result<(), VisionError> {
        match mime {
            ImageMimeType::Png | ImageMimeType::Jpeg | ImageMimeType::Webp => Ok(()),
        }
    }

    /// Resizes an image preserving aspect ratio such that its largest dimension
    /// matches exactly `target_max`, then pads at bottom/right to multiples of `patch_size`.
    ///
    /// # Errors
    /// Returns [`VisionError`] if `patch_size == 0`, dimensions mismatch, or coordinates overflow.
    pub fn resize_and_pad(
        &self,
        src: &[f32],
        sw: usize,
        sh: usize,
        target_max: usize,
    ) -> Result<(Vec<f32>, usize, usize), VisionError> {
        Self::validate_patch_size(self.patch_size)?;
        if sw == 0 || sh == 0 {
            return Ok((Vec::new(), 0, 0));
        }

        let expected_src = sw * sh * RGB_CHANNELS;
        if src.len() != expected_src {
            return Err(VisionError::DimensionMismatch {
                expected: expected_src,
                got: src.len(),
            });
        }

        let width_f = dim_to_f32(sw)?;
        let height_f = dim_to_f32(sh)?;
        let target_f = dim_to_f32(target_max)?;

        let scale = if sw > sh {
            target_f / width_f
        } else {
            target_f / height_f
        };

        let nw = floor_to_pixel((width_f * scale).round())?.max(1);
        let nh = floor_to_pixel((height_f * scale).round())?.max(1);

        let pw = nw.next_multiple_of(self.patch_size);
        let ph = nh.next_multiple_of(self.patch_size);

        let mut out = vec![0.0f32; pw * ph * RGB_CHANNELS];
        let out_len = out.len();

        let mut src_cols = Vec::with_capacity(nw);
        for x in 0..nw {
            src_cols.push(floor_to_pixel(dim_to_f32(x)? / scale)?.min(sw - 1));
        }

        for y in 0..nh {
            let sy = floor_to_pixel(dim_to_f32(y)? / scale)?.min(sh - 1);
            let src_row = sy * sw;
            let dst_row = y * pw;

            for (x, &sx) in src_cols.iter().enumerate() {
                let src_offset = (src_row + sx) * RGB_CHANNELS;
                let dst_offset = (dst_row + x) * RGB_CHANNELS;
                let pixel = src.get(src_offset..src_offset + RGB_CHANNELS).ok_or(
                    VisionError::BufferOutOfBounds {
                        offset: src_offset,
                        len: expected_src,
                    },
                )?;
                let slot = out.get_mut(dst_offset..dst_offset + RGB_CHANNELS).ok_or(
                    VisionError::BufferOutOfBounds {
                        offset: dst_offset,
                        len: out_len,
                    },
                )?;
                slot.copy_from_slice(pixel);
            }
        }

        Ok((out, pw, ph))
    }

    /// Partitions a raw RGB image tensor into patches and linearly projects each patch to `hidden_size`.
    ///
    /// # Errors
    /// Returns [`VisionError`] on invalid patch size, dimensions, or mismatched buffers.
    pub fn project(
        &self,
        image: &[f32],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>, VisionError> {
        Self::validate_patch_size(self.patch_size)?;
        if !width.is_multiple_of(self.patch_size) || !height.is_multiple_of(self.patch_size) {
            return Err(VisionError::InvalidDimensions { width, height });
        }

        let expected_image = width * height * RGB_CHANNELS;
        if image.len() != expected_image {
            return Err(VisionError::DimensionMismatch {
                expected: expected_image,
                got: image.len(),
            });
        }

        let patches_x = width.div_euclid(self.patch_size);
        let patches_y = height.div_euclid(self.patch_size);
        let num_patches = patches_x * patches_y;

        let mut output = vec![0.0f32; num_patches * self.hidden_size];
        let output_len = output.len();
        let patch_dim = self.patch_size * self.patch_size * RGB_CHANNELS;
        let patch_row_len = self.patch_size * RGB_CHANNELS;
        let mut flattened_patch = vec![0.0f32; patch_dim];

        for py in 0..patches_y {
            for px in 0..patches_x {
                let patch_idx = py * patches_x + px;

                for y_in_patch in 0..self.patch_size {
                    let image_y = py * self.patch_size + y_in_patch;
                    let src_offset = (image_y * width + px * self.patch_size) * RGB_CHANNELS;
                    let dst_offset = y_in_patch * patch_row_len;
                    let row = image.get(src_offset..src_offset + patch_row_len).ok_or(
                        VisionError::BufferOutOfBounds {
                            offset: src_offset,
                            len: expected_image,
                        },
                    )?;
                    let slot = flattened_patch
                        .get_mut(dst_offset..dst_offset + patch_row_len)
                        .ok_or(VisionError::BufferOutOfBounds {
                            offset: dst_offset,
                            len: patch_dim,
                        })?;
                    slot.copy_from_slice(row);
                }

                let out_start = patch_idx * self.hidden_size;
                let out_ptr = output
                    .get_mut(out_start..out_start + self.hidden_size)
                    .ok_or(VisionError::BufferOutOfBounds {
                        offset: out_start,
                        len: output_len,
                    })?;
                self.project_patch_into(&flattened_patch, patch_dim, out_ptr)?;
            }
        }

        Ok(output)
    }

    pub(super) fn project_patch_into(
        &self,
        flattened_patch: &[f32],
        patch_dim: usize,
        out_ptr: &mut [f32],
    ) -> Result<(), VisionError> {
        for (h, dist) in out_ptr.iter_mut().enumerate() {
            let row_start = h * patch_dim;
            let w_row = self.weights.get(row_start..row_start + patch_dim).ok_or(
                VisionError::DimensionMismatch {
                    expected: self.hidden_size * patch_dim,
                    got: self.weights.len(),
                },
            )?;
            let mut sum = 0.0;
            let (w_chunks, w_rem) = w_row.as_chunks::<DOT_CHUNK>();
            let (p_chunks, p_rem) = flattened_patch.as_chunks::<DOT_CHUNK>();
            for (w_c, p_c) in w_chunks.iter().zip(p_chunks) {
                let mut chunk_sum = 0.0;
                for (w, p) in w_c.iter().zip(p_c.iter()) {
                    chunk_sum += w * p;
                }
                sum += chunk_sum;
            }
            for (w_r, p_r) in w_rem.iter().zip(p_rem.iter()) {
                sum += w_r * p_r;
            }
            if let Some(ref bias) = self.bias {
                sum += bias.get(h).ok_or(VisionError::DimensionMismatch {
                    expected: self.hidden_size,
                    got: bias.len(),
                })?;
            }
            *dist = sum;
        }
        Ok(())
    }

    /// Applies 2x2 spatial-temporal token pooling over multi-frame video patch embeddings
    /// `[num_frames, grid_h, grid_w, hidden_size]` producing `<|video_pad|>` embeddings (`L93.B.1`).
    ///
    /// # Errors
    /// Returns [`VisionError`] if dimensions are odd/zero or buffer length mismatches.
    pub fn pool_video_patches_2x2(
        &self,
        embeddings: &[f32],
        num_frames: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<(Vec<f32>, usize, usize, usize), VisionError> {
        if num_frames == 0
            || grid_h == 0
            || grid_w == 0
            || !num_frames.is_multiple_of(2)
            || !grid_h.is_multiple_of(2)
            || !grid_w.is_multiple_of(2)
        {
            return Err(VisionError::InvalidDimensions {
                width: grid_w,
                height: grid_h,
            });
        }
        let expected = num_frames * grid_h * grid_w * self.hidden_size;
        if embeddings.len() != expected {
            return Err(VisionError::DimensionMismatch {
                expected,
                got: embeddings.len(),
            });
        }

        let t_out = num_frames.div_euclid(2);
        let h_out = grid_h.div_euclid(2);
        let w_out = grid_w.div_euclid(2);
        let mut pooled = vec![0.0_f32; t_out * h_out * w_out * self.hidden_size];
        let inv_eight = 0.125_f32;

        for to in 0..t_out {
            for ho in 0..h_out {
                for wo in 0..w_out {
                    let dst_base = ((to * h_out + ho) * w_out + wo) * self.hidden_size;
                    let Some(dst_slice) = pooled.get_mut(dst_base..dst_base + self.hidden_size)
                    else {
                        continue;
                    };
                    for dt in 0..2 {
                        for dh in 0..2 {
                            for dw in 0..2 {
                                let ti = to * 2 + dt;
                                let hi = ho * 2 + dh;
                                let wi = wo * 2 + dw;
                                let src_base =
                                    ((ti * grid_h + hi) * grid_w + wi) * self.hidden_size;
                                let Some(src_slice) =
                                    embeddings.get(src_base..src_base + self.hidden_size)
                                else {
                                    continue;
                                };
                                for (d, &s) in dst_slice.iter_mut().zip(src_slice.iter()) {
                                    *d += s * inv_eight;
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok((pooled, t_out, h_out, w_out))
    }
}

/// Canonical open-weight vision encoder architectures (`L115.B.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionArchitecture {
    /// `Qwen2-VL` (`Conv3d` `temporal_patch_size=2, patch_size=14`, 2D RoPE, windowed + full attention, `2x2` `PatchMerger`).
    Qwen2Vl,
    /// `Qwen3-VL` (`Conv3d` + `DeepStack` multi-level visual residual extraction + `2x2` `PatchMerger`).
    Qwen3Vl,
    /// `SigLIP` (`Conv2d` `patch_size=14`, bicubic 2D position embeddings, `LayerNorm` + `GELU`).
    SigLip,
    /// `Gemma-3` (`SigLIP` vision tower + `4x4` average pooling + `mm_soft_emb_norm` + `mm_input_projection`).
    Gemma3,
    /// `Gemma-4v` (`SigLIP` vision tower + dynamic resolution + `PatchMerger`).
    Gemma4v,
    /// `Pixtral` (`patch_conv` + 2D RoPE + `Adapter` pixel-shuffle `2x2` merger).
    Pixtral,
    /// `Llama-4-Vision` (`patch_conv` + 2D RoPE + pixel-shuffle `2x2` adapter).
    Llama4Vision,
}

fn usize_to_f32_nonneg(val: usize) -> f32 {
    super::vision_transformer::usize_to_f32_nonneg(val)
}

pub(super) fn f32_to_usize_trunc(val: f32) -> usize {
    const F32_SIGN_BIT: u32 = 0x8000_0000;
    const F32_MANTISSA_BITS: u32 = 23;
    const F32_MANTISSA_MASK: u32 = 0x007F_FFFF;
    const F32_IMPLICIT_ONE: u64 = 1 << 23;
    const F32_EXP_BIAS: i32 = 127;
    const MAX_U64_SHIFT: i32 = 63;

    if !val.is_finite() || val <= 0.0_f32 {
        return 0;
    }
    let bits = val.to_bits();
    if (bits & F32_SIGN_BIT) != 0 {
        return 0;
    }
    let exp_u8 = (bits >> F32_MANTISSA_BITS).to_le_bytes()[0];
    let exp = i32::from(exp_u8) - F32_EXP_BIAS;
    if exp < 0 {
        return 0;
    }
    if exp > MAX_U64_SHIFT {
        return usize::MAX;
    }
    let sig = u64::from(bits & F32_MANTISSA_MASK) | F32_IMPLICIT_ONE;
    let int_u64 = if exp >= 23 {
        let shift = u32::from((exp - 23).to_le_bytes()[0]);
        if shift >= 41 { u64::MAX } else { sig << shift }
    } else {
        let rshift = u32::from((23 - exp).to_le_bytes()[0]);
        sig >> rshift
    };
    match usize::try_from(int_u64) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, int_u64, "truncated f32 overflowed usize");
            usize::MAX
        }
    }
}

/// Computes `AnyRes` dynamic resolution `(target_h, target_w)` as multiples of `factor` (`L115.B.2`).
///
/// # Errors
/// Returns [`VisionError`] if `height`, `width`, or `factor` is zero or overflows `u16`.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), VisionError> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(VisionError::InvalidDimensions { width, height });
    }
    let h_f = dim_to_f32(height)?;
    let w_f = dim_to_f32(width)?;
    let factor_f = dim_to_f32(factor)?;

    let mut h_bar = f32_to_usize_trunc((h_f / factor_f).round()).max(1) * factor;
    let mut w_bar = f32_to_usize_trunc((w_f / factor_f).round()).max(1) * factor;

    let area = h_bar.saturating_mul(w_bar);
    let hw_f32 = usize_to_f32_nonneg(height.saturating_mul(width));
    if area > max_pixels && max_pixels >= factor * factor {
        let beta = (hw_f32 / usize_to_f32_nonneg(max_pixels)).sqrt();
        h_bar = f32_to_usize_trunc((h_f / beta / factor_f).floor()).max(1) * factor;
        w_bar = f32_to_usize_trunc((w_f / beta / factor_f).floor()).max(1) * factor;
    } else if area < min_pixels {
        let beta = (usize_to_f32_nonneg(min_pixels) / hw_f32).sqrt();
        h_bar = f32_to_usize_trunc((h_f * beta / factor_f).ceil()).max(1) * factor;
        w_bar = f32_to_usize_trunc((w_f * beta / factor_f).ceil()).max(1) * factor;
    }
    Ok((h_bar, w_bar))
}

pub use super::vision_transformer::{
    VisionFrameCache, VisionTransformerBlock, compute_image_perceptual_digest,
};

mod encoder;
pub use encoder::*;
