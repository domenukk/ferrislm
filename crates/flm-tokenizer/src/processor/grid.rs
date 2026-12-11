//! Pure, alloc-free media grid token budget calculation (`docs/design/multimodal_tokenizer.md` §4.2).

use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

use super::types::{
    AudioProcessorConfig, DEFAULT_MAX_PIXELS, DEFAULT_MERGE_SIZE_VAL, DEFAULT_MIN_PIXELS,
    DEFAULT_PATCH_SIZE_VAL, DEFAULT_PIXTRAL_MAX_IMAGE_SIZE, DEFAULT_PIXTRAL_PATCH_SIZE_VAL,
    DEFAULT_TEMPORAL_PATCH_SIZE_VAL, MediaProcessorKind,
};
use crate::plan::MediaGrid;

/// Default crop side length in pixels for Gemma-3 / `SigLIP` (`896`).
pub const GEMMA3_DEFAULT_CROP_SIDE: u32 = 896;
/// Default merged grid side in tokens for Gemma-3 / `SigLIP` (`16x16 = 256`).
pub const GEMMA3_GRID_SIDE: u16 = 16;
/// Default merged grid side in tokens for `LLaVA` (`24x24 = 576`).
pub const LLAVA_GRID_SIDE: u16 = 24;
/// Default merged grid side in tokens for Idefics3 (`8x8 = 64`).
pub const IDEFICS3_GRID_SIDE: u16 = 8;
/// Minimum pixel area boundary for Pixtral (`16x16 = 256`).
pub const PIXTRAL_MIN_PIXELS: u64 = 16 * 16;
/// Error message returned when media dimensions overflow u16 grid space.
const ERROR_GRID_OVERFLOW: &str = "media dimensions exceed u16 grid capacity";

/// Input dimensions of a media attachment (width, height, frames, crops).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MediaDims {
    /// Spatial width in pixels (or PCM sample count for audio).
    pub w: u32,
    /// Spatial height in pixels (`1` for audio).
    pub h: u32,
    /// Number of video frames (`1` for still images).
    pub frames: u32,
    /// Number of high-resolution crop views (`0` for global view only).
    pub num_crops: u32,
}

impl MediaDims {
    /// Construct dimensions for a still 2D image attachment.
    #[must_use]
    pub const fn image(w: u32, h: u32) -> Self {
        Self {
            w,
            h,
            frames: 1,
            num_crops: 0,
        }
    }

    /// Construct dimensions for a still 2D image with pan-and-scan crops.
    #[must_use]
    pub const fn image_with_crops(w: u32, h: u32, num_crops: u32) -> Self {
        Self {
            w,
            h,
            frames: 1,
            num_crops,
        }
    }

    /// Construct dimensions for a video sequence attachment.
    #[must_use]
    pub const fn video(w: u32, h: u32, frames: u32) -> Self {
        Self {
            w,
            h,
            frames: if frames == 0 { 1 } else { frames },
            num_crops: 0,
        }
    }

    /// Construct dimensions for a 1D audio waveform attachment.
    #[must_use]
    pub const fn audio(pcm_samples: u32) -> Self {
        Self {
            w: pcm_samples,
            h: 1,
            frames: 1,
            num_crops: 0,
        }
    }
}

/// Exact Qwen2-VL / Qwen2.5-VL / Qwen3-VL `smart_resize` algorithm.
///
/// Computes target `(resized_height, resized_width)` such that:
/// 1. Both dimensions are exact multiples of `factor` (`patch_size * merge_size`, typically `28`).
/// 2. `resized_height * resized_width` lies within `[min_pixels, max_pixels]`.
/// 3. The original aspect ratio `height / width` is preserved as closely as possible.
#[must_use]
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> (u32, u32) {
    let factor_u64 = u64::from(factor.max(1));
    let h_u64 = u64::from(height.max(1));
    let w_u64 = u64::from(width.max(1));

    let round_by_factor = |v: u64| -> u64 {
        let half = factor_u64 >> 1;
        let blocks = v
            .saturating_add(half)
            .checked_div(factor_u64)
            .unwrap_or(1)
            .max(1);
        blocks.saturating_mul(factor_u64)
    };
    let floor_by_factor = |v: u64| -> u64 {
        let blocks = v.checked_div(factor_u64).unwrap_or(1).max(1);
        blocks.saturating_mul(factor_u64)
    };
    let ceil_by_factor = |v: u64| -> u64 {
        let blocks = v.div_ceil(factor_u64).max(1);
        blocks.saturating_mul(factor_u64)
    };

    let mut h_bar = round_by_factor(h_u64);
    let mut w_bar = round_by_factor(w_u64);

    let area = h_bar.saturating_mul(w_bar);
    let orig_area = u128::from(h_u64).saturating_mul(u128::from(w_u64)).max(1);
    if area > max_pixels && max_pixels > 0 {
        let scaled_h = (u128::from(h_u64)
            .saturating_mul(u128::from(h_u64))
            .saturating_mul(u128::from(max_pixels)))
        .checked_div(orig_area)
        .unwrap_or(1)
        .isqrt();
        let scaled_w = (u128::from(w_u64)
            .saturating_mul(u128::from(w_u64))
            .saturating_mul(u128::from(max_pixels)))
        .checked_div(orig_area)
        .unwrap_or(1)
        .isqrt();
        h_bar = floor_by_factor(saturating_u128_to_u64(scaled_h));
        w_bar = floor_by_factor(saturating_u128_to_u64(scaled_w));
    } else if area < min_pixels {
        let num_h = (u128::from(h_u64)
            .saturating_mul(u128::from(h_u64))
            .saturating_mul(u128::from(min_pixels)))
        .div_ceil(orig_area);
        let num_w = (u128::from(w_u64)
            .saturating_mul(u128::from(w_u64))
            .saturating_mul(u128::from(min_pixels)))
        .div_ceil(orig_area);
        let scaled_h = num_h.isqrt();
        let scaled_h = if scaled_h * scaled_h < num_h {
            scaled_h + 1
        } else {
            scaled_h
        };
        let scaled_w = num_w.isqrt();
        let scaled_w = if scaled_w * scaled_w < num_w {
            scaled_w + 1
        } else {
            scaled_w
        };
        h_bar = ceil_by_factor(saturating_u128_to_u64(scaled_h));
        w_bar = ceil_by_factor(saturating_u128_to_u64(scaled_w));
    }
    (saturating_u64_to_u32(h_bar), saturating_u64_to_u32(w_bar))
}

fn saturating_u128_to_u64(val: u128) -> u64 {
    match u64::try_from(val).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    }
}

fn saturating_u64_to_u32(val: u64) -> u32 {
    match u32::try_from(val).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    }
}

/// Compute the exact token budget and merged grid dimensions for a media input.
///
/// This pure, alloc-free function is the single source of truth for media token budgeting,
/// reproducing each architecture family's arithmetic exactly (`docs/design/multimodal_tokenizer.md` §4.2).
///
/// # Errors
/// Returns [`Error::Config`] if `dims` has zero width or height for visual inputs.
pub fn media_grid(kind: MediaProcessorKind, dims: MediaDims) -> Result<MediaGrid> {
    if dims.w == 0 || dims.h == 0 {
        return Err(Error::Config(format!(
            "Media dimensions must be non-zero, got width={} height={}",
            dims.w, dims.h
        )));
    }

    match kind {
        MediaProcessorKind::Qwen2Vl | MediaProcessorKind::Qwen25Vl => {
            let patch = u32::from(DEFAULT_PATCH_SIZE_VAL);
            let merge = u32::from(DEFAULT_MERGE_SIZE_VAL);
            let factor = patch.saturating_mul(merge).max(1);
            let (resized_h, resized_w) = smart_resize(
                dims.h,
                dims.w,
                factor,
                u64::from(DEFAULT_MIN_PIXELS),
                u64::from(DEFAULT_MAX_PIXELS),
            );

            let merged_h = resized_h.checked_div(factor).unwrap_or(1).max(1);
            let merged_w = resized_w.checked_div(factor).unwrap_or(1).max(1);
            let temp_patch = u32::from(DEFAULT_TEMPORAL_PATCH_SIZE_VAL).max(1);
            let grid_t = if dims.frames <= 1 {
                1
            } else {
                dims.frames.div_ceil(temp_patch)
            };

            let t = u16::try_from(grid_t)
                .map_err(|err| Error::Config(format!("{ERROR_GRID_OVERFLOW}: {err}")))?;
            let h = u16::try_from(merged_h)
                .map_err(|err| Error::Config(format!("{ERROR_GRID_OVERFLOW}: {err}")))?;
            let w = u16::try_from(merged_w)
                .map_err(|err| Error::Config(format!("{ERROR_GRID_OVERFLOW}: {err}")))?;
            Ok(MediaGrid::new(t, h, w))
        }
        MediaProcessorKind::Gemma3 => {
            let views = 1_u32.saturating_add(dims.num_crops);
            let t = u16::try_from(views)
                .map_err(|err| Error::Config(format!("{ERROR_GRID_OVERFLOW}: {err}")))?;
            Ok(MediaGrid::new(t, GEMMA3_GRID_SIDE, GEMMA3_GRID_SIDE))
        }
        MediaProcessorKind::Pixtral => {
            let step = u32::from(DEFAULT_PIXTRAL_PATCH_SIZE_VAL).max(1);
            let max_side = u64::from(DEFAULT_PIXTRAL_MAX_IMAGE_SIZE);
            let max_px = max_side.saturating_mul(max_side);
            let (resized_h, resized_w) =
                smart_resize(dims.h, dims.w, step, PIXTRAL_MIN_PIXELS, max_px);
            let rows = resized_h.checked_div(step).unwrap_or(1).max(1);
            let cols = resized_w.checked_div(step).unwrap_or(1).max(1);

            let h = u16::try_from(rows)
                .map_err(|err| Error::Config(format!("{ERROR_GRID_OVERFLOW}: {err}")))?;
            let w = u16::try_from(cols)
                .map_err(|err| Error::Config(format!("{ERROR_GRID_OVERFLOW}: {err}")))?;
            Ok(MediaGrid::new(1, h, w))
        }
        MediaProcessorKind::Llava | MediaProcessorKind::LlavaNext => {
            Ok(MediaGrid::new(1, LLAVA_GRID_SIDE, LLAVA_GRID_SIDE))
        }
        MediaProcessorKind::Idefics3 => {
            Ok(MediaGrid::new(1, IDEFICS3_GRID_SIDE, IDEFICS3_GRID_SIDE))
        }
        MediaProcessorKind::WhisperAudio => {
            let (_mel_frames, audio_tokens) =
                AudioProcessorConfig::default().compute_token_count(dims.w as usize);
            let t = u16::try_from(audio_tokens)
                .map_err(|err| Error::Config(format!("{ERROR_GRID_OVERFLOW}: {err}")))?;
            Ok(MediaGrid::new(t, 1, 1))
        }
    }
}
