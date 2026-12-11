//! Video frame sampling policy and temporal subsampling (`docs/design/multimodal_tokenizer.md` §4.2, §5.1).

use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

use super::types::{DEFAULT_TEMPORAL_PATCH_SIZE_VAL, MediaProcessorKind};

/// Default target video sampling frames per second for Qwen2.5-VL (`2.0`).
pub const DEFAULT_VIDEO_FPS: f64 = 2.0;
/// Default minimum video frame count for Qwen2.5-VL (`4`).
pub const DEFAULT_VIDEO_MIN_FRAMES: usize = 4;
/// Default maximum video frame count for Qwen2.5-VL (`768`).
pub const DEFAULT_VIDEO_MAX_FRAMES: usize = 768;

const ERR_TOTAL_FRAMES_ZERO: &str = "total_frames must be greater than zero";
const ERR_VIDEO_FPS_INVALID: &str = "video_fps must be positive, finite, and non-zero";
const ERR_TARGET_FPS_INVALID: &str = "target fps must be positive, finite, and non-zero";
const ERR_TEMPORAL_PATCH_ZERO: &str = "temporal_patch_size must be greater than zero";
const ERR_MIN_FRAMES_ZERO: &str = "min_frames must be greater than zero";
const ERR_MAX_LESS_THAN_MIN: &str = "max_frames must be greater than or equal to min_frames";
const ERR_NUM_FRAMES_ZERO: &str = "num_frames must be greater than zero";

fn round_div_nearest(numer: usize, denom: usize) -> usize {
    if denom == 0 {
        return 0;
    }
    let n = match u128::try_from(numer).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let d = match u128::try_from(denom).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 1,
    };
    let Some(q) = (2 * n + d).checked_div(2 * d) else {
        return 0;
    };
    match usize::try_from(q).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => usize::MAX,
    }
}

fn round_non_negative_f64_to_usize(val: f64) -> Result<usize> {
    if !val.is_finite() || val < 0.0 {
        return Err(Error::Config(format!("Invalid frame count value: {val}")));
    }
    let rounded = val.round();
    format!("{rounded:.0}")
        .parse::<usize>()
        .map_err(|e| Error::Config(format!("Frame count exceeds usize: {e}")))
}

/// Generates `num_frames` uniformly spaced frame indices across `0..total_frames` (PIL/numpy compatible `linspace`).
///
/// Uses standard closed-form `round` rounding equivalent to `np.linspace(0, total_frames - 1, num_frames).round`.
#[must_use]
pub fn linspace_indices(total_frames: usize, num_frames: usize) -> Vec<usize> {
    if num_frames == 0 {
        return Vec::new();
    }
    if num_frames == 1 {
        return vec![0];
    }
    let max_idx = total_frames.saturating_sub(1);
    let denom = num_frames - 1;
    let mut indices = Vec::with_capacity(num_frames);
    for i in 0..num_frames {
        let val = round_div_nearest(i.saturating_mul(max_idx), denom);
        indices.push(val.min(max_idx));
    }
    indices
}

/// Strongly typed configuration for video temporal subsampling and frame selection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VideoSamplingPolicy {
    /// Target frame rate in frames per second (fps).
    pub fps: f64,
    /// Minimum allowed frames sampled from a video sequence.
    pub min_frames: usize,
    /// Maximum allowed frames sampled from a video sequence.
    pub max_frames: usize,
    /// Temporal patch size (frames per temporal token group, typically 2).
    pub temporal_patch_size: usize,
}

impl VideoSamplingPolicy {
    /// Construct a new video sampling policy with explicit parameters.
    #[must_use]
    pub const fn new(
        fps: f64,
        min_frames: usize,
        max_frames: usize,
        temporal_patch_size: usize,
    ) -> Self {
        Self {
            fps,
            min_frames,
            max_frames,
            temporal_patch_size,
        }
    }

    /// Canonical default sampling policy for Qwen2.5-VL (`fps: 2.0`, `min: 4`, `max: 768`, `patch: 2`).
    #[must_use]
    pub const fn qwen2_5_vl() -> Self {
        Self {
            fps: DEFAULT_VIDEO_FPS,
            min_frames: DEFAULT_VIDEO_MIN_FRAMES,
            max_frames: DEFAULT_VIDEO_MAX_FRAMES,
            temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE_VAL as usize,
        }
    }

    /// Canonical default sampling policy for Qwen2-VL (`fps: 2.0`, `min: 4`, `max: 768`, `patch: 2`).
    #[must_use]
    pub const fn qwen2_vl() -> Self {
        Self::qwen2_5_vl()
    }

    /// Default sampling policy for a specific media processor architecture kind.
    #[must_use]
    pub const fn default_for(kind: MediaProcessorKind) -> Self {
        match kind {
            MediaProcessorKind::Qwen2Vl | MediaProcessorKind::Qwen25Vl => Self::qwen2_5_vl(),
            MediaProcessorKind::Gemma3
            | MediaProcessorKind::Llava
            | MediaProcessorKind::LlavaNext
            | MediaProcessorKind::Pixtral
            | MediaProcessorKind::Idefics3
            | MediaProcessorKind::WhisperAudio => Self {
                fps: 1.0,
                min_frames: 1,
                max_frames: 128,
                temporal_patch_size: 1,
            },
        }
    }

    /// Validates the policy parameter invariants.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any parameter violates structural bounds.
    pub fn validate(&self) -> Result<()> {
        if self.fps <= 0.0 || !self.fps.is_finite() {
            return Err(Error::Config(ERR_TARGET_FPS_INVALID.to_owned()));
        }
        if self.temporal_patch_size == 0 {
            return Err(Error::Config(ERR_TEMPORAL_PATCH_ZERO.to_owned()));
        }
        if self.min_frames == 0 {
            return Err(Error::Config(ERR_MIN_FRAMES_ZERO.to_owned()));
        }
        if self.max_frames < self.min_frames {
            return Err(Error::Config(ERR_MAX_LESS_THAN_MIN.to_owned()));
        }
        Ok(())
    }

    /// Compute the number of sampled frames according to policy constraints.
    ///
    /// The number of frames is:
    /// 1. Derived from duration $D = \text{total\_frames} / \text{video\_fps}$ and target `fps`.
    /// 2. Clamped to `[min_frames, max_frames]`.
    /// 3. Rounded to the nearest multiple of `temporal_patch_size` (at least one temporal patch).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if parameters are invalid.
    pub fn compute_num_frames(&self, total_frames: usize, video_fps: f64) -> Result<usize> {
        self.validate()?;
        if total_frames == 0 {
            return Err(Error::Config(ERR_TOTAL_FRAMES_ZERO.to_owned()));
        }
        if video_fps <= 0.0 || !video_fps.is_finite() {
            return Err(Error::Config(ERR_VIDEO_FPS_INVALID.to_owned()));
        }

        let total_frames_u32 = u32::try_from(total_frames)
            .map_err(|e| Error::Config(format!("total_frames exceeds u32: {e}")))?;
        let duration = f64::from(total_frames_u32) / video_fps;
        let raw_desired = round_non_negative_f64_to_usize(duration * self.fps)?;
        let clamped = raw_desired.clamp(self.min_frames, self.max_frames);

        let factor = self.temporal_patch_size;
        let rounded = round_div_nearest(clamped, factor).saturating_mul(factor);

        let bounded = if rounded > self.max_frames {
            let max_groups = match self.max_frames.checked_div(factor).as_ref() {
                Some(&val) => val,
                None => 0,
            };
            max_groups.saturating_mul(factor)
        } else if rounded < self.min_frames {
            self.min_frames.div_ceil(factor).saturating_mul(factor)
        } else {
            rounded
        };

        Ok(bounded.max(factor))
    }

    /// Sample frame indices from a video sequence with given total frames and input FPS.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `total_frames` is 0 or `video_fps` is non-positive/non-finite.
    pub fn sample_indices(&self, total_frames: usize, video_fps: f64) -> Result<Vec<usize>> {
        let count = self.compute_num_frames(total_frames, video_fps)?;
        Ok(linspace_indices(total_frames, count))
    }

    /// Sample frame indices targeting an explicit requested frame count, rounding to temporal patch size.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `total_frames` or `num_frames` is zero.
    pub fn sample_indices_for_count(
        &self,
        total_frames: usize,
        num_frames: usize,
    ) -> Result<Vec<usize>> {
        self.validate()?;
        if total_frames == 0 {
            return Err(Error::Config(ERR_TOTAL_FRAMES_ZERO.to_owned()));
        }
        if num_frames == 0 {
            return Err(Error::Config(ERR_NUM_FRAMES_ZERO.to_owned()));
        }
        let factor = self.temporal_patch_size;
        let count = round_div_nearest(num_frames, factor)
            .saturating_mul(factor)
            .max(factor);
        Ok(linspace_indices(total_frames, count))
    }
}
