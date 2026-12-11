//! Video Frame Sampler (`max_frames = 16`, `fps = 1.0`) & 2x2 Temporal-Spatial Patch Pooling
//! for bounded `<|video_pad|>` expansion in `PromptPlan` (`L93.B.1`).

use flm_common::{Error, Result};
use sha2::{Digest, Sha256};

use crate::plan::{MediaGrid, MediaKind, MediaSlot, MediaSource, PlanSegment, PromptPlan};
pub use crate::processor::video::{
    DEFAULT_VIDEO_FPS, DEFAULT_VIDEO_MAX_FRAMES, DEFAULT_VIDEO_MIN_FRAMES, VideoSamplingPolicy,
    linspace_indices,
};

/// Default bounded maximum frame extraction limit (`max_frames = 16`, `L93.B.1`).
pub const BOUNDED_VIDEO_MAX_FRAMES: usize = 16;
/// Default bounded temporal sampling rate (`fps = 1.0`, `L93.B.1`).
pub const BOUNDED_VIDEO_FPS: f64 = 1.0;
/// Default spatial-temporal pooling factor (`2` along each `(t, h, w)` axis).
pub const POOL_FACTOR_2X2: usize = 2;
/// Default `<|video_pad|>` placeholder token ID (`151656`).
pub const DEFAULT_VIDEO_PAD_TOKEN_ID: u32 = 151_656;

/// Backward compatibility aliases matching test suites (`L93.B.1`).
pub const VIDEO_DEFAULT_FPS: f64 = BOUNDED_VIDEO_FPS;
/// Default maximum frames limit alias.
pub const VIDEO_DEFAULT_MAX_FRAMES: usize = BOUNDED_VIDEO_MAX_FRAMES;
/// Default 2x2 spatial-temporal pooling factor alias.
pub const VIDEO_POOL_STRIDE_2X2: usize = POOL_FACTOR_2X2;

/// Container for video frame dimensions and RGB byte buffer (`L93.B.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoFrameData {
    /// Horizontal pixel resolution.
    pub width: u32,
    /// Vertical pixel resolution.
    pub height: u32,
    /// Raw RGB pixel bytes.
    pub rgb_bytes: Vec<u8>,
}

/// Sampled video result returned by [`VideoFrameSampler::sample_and_inject_into_prompt_plan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampledVideoResult {
    /// Sampled subset of input video frames.
    pub frames: Vec<VideoFrameData>,
    /// Number of tokens per frame after 2x2 pooling.
    pub pooled_tokens_per_frame: usize,
    /// Total number of pooled video tokens across all sampled frames.
    pub total_pooled_tokens: usize,
    /// Media grid geometry.
    pub grid: MediaGrid,
}

/// Input parameters for injecting video into prompt plan.
#[derive(Debug, Clone, Copy)]
pub struct VideoInjectionParams<'a> {
    /// Raw video bytes.
    pub raw_bytes: &'a [u8],
    /// Total frame count.
    pub total_frames: usize,
    /// Source FPS.
    pub source_fps: f64,
    /// Frame height in pixels.
    pub frame_height: usize,
    /// Frame width in pixels.
    pub frame_width: usize,
}

/// Sampled video plan with frame indices, pooled 2x2 token grid, and context window budget validation (`L93.B.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampledVideoPlan {
    /// Uniformly sampled 0-based frame indices (`len <= max_frames`).
    pub frame_indices: Vec<usize>,
    /// Merged 3D token grid `(t_pooled, h_pooled, w_pooled)` after 2x2 temporal-spatial pooling.
    pub grid: MediaGrid,
    /// Exact number of `<|video_pad|>` tokens (`t_pooled * h_pooled * w_pooled`).
    pub video_token_count: usize,
}

/// Video frame sampler enforcing `max_frames = 16`, `fps = 1.0`, and 2x2 spatial-temporal pooling (`L93.B.1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoFrameSampler {
    /// Underlying temporal sampling policy.
    pub policy: VideoSamplingPolicy,
    /// Spatial patch size in pixels (e.g., `14`).
    pub patch_size: usize,
    /// 2x2 spatial-temporal merge factor (`2`).
    pub pool_factor: usize,
    /// Maximum `<|video_pad|>` tokens allowed within the remaining context window budget.
    pub max_video_token_budget: usize,
}

impl Default for VideoFrameSampler {
    fn default() -> Self {
        Self {
            policy: VideoSamplingPolicy::new(
                BOUNDED_VIDEO_FPS,
                POOL_FACTOR_2X2,
                BOUNDED_VIDEO_MAX_FRAMES,
                POOL_FACTOR_2X2,
            ),
            patch_size: 14,
            pool_factor: POOL_FACTOR_2X2,
            max_video_token_budget: 2048,
        }
    }
}

impl VideoFrameSampler {
    /// Creates a new bounded video frame sampler with `max_frames` and `fps`.
    #[must_use]
    pub const fn new(max_frames: usize, fps: f64) -> Self {
        Self {
            policy: VideoSamplingPolicy::new(fps, POOL_FACTOR_2X2, max_frames, POOL_FACTOR_2X2),
            patch_size: 14,
            pool_factor: POOL_FACTOR_2X2,
            max_video_token_budget: 2048,
        }
    }

    /// Creates a new bounded video frame sampler with custom token budget.
    #[must_use]
    pub const fn with_budget(max_frames: usize, fps: f64, max_video_token_budget: usize) -> Self {
        Self {
            policy: VideoSamplingPolicy::new(fps, POOL_FACTOR_2X2, max_frames, POOL_FACTOR_2X2),
            patch_size: 14,
            pool_factor: POOL_FACTOR_2X2,
            max_video_token_budget,
        }
    }

    /// Uniformly samples frame indices (`<= max_frames`) and computes the 2x2 pooled `<|video_pad|>`
    /// token grid for a video of `(total_frames, source_fps, frame_height, frame_width)`.
    ///
    /// If the initial `fps = 1.0` frame count would exceed `max_video_token_budget`, the sampled
    /// frame count is automatically reduced (in steps of `temporal_patch_size = 2`) so the
    /// resulting `<|video_pad|>` sequence never overflows the context window budget.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if dimensions or frame counts are zero or if even a single
    /// temporal patch pair exceeds `max_video_token_budget`.
    pub fn sample_and_budget(
        &self,
        total_frames: usize,
        source_fps: f64,
        frame_height: usize,
        frame_width: usize,
    ) -> Result<SampledVideoPlan> {
        if frame_height == 0 || frame_width == 0 || self.patch_size == 0 || self.pool_factor == 0 {
            return Err(Error::Config(
                "Video frame dimensions and patch/pool sizes must be non-zero".to_owned(),
            ));
        }

        let patches_h = frame_height.div_ceil(self.patch_size).max(self.pool_factor);
        let patches_w = frame_width.div_ceil(self.patch_size).max(self.pool_factor);
        let h_pooled = patches_h.div_ceil(self.pool_factor).max(1);
        let w_pooled = patches_w.div_ceil(self.pool_factor).max(1);
        let tokens_per_temporal_group = h_pooled.saturating_mul(w_pooled);

        if tokens_per_temporal_group > self.max_video_token_budget {
            return Err(Error::Config(format!(
                "Single temporal patch group ({tokens_per_temporal_group} tokens) exceeds context window budget ({})",
                self.max_video_token_budget
            )));
        }

        let initial_frames = self
            .policy
            .compute_num_frames(total_frames, source_fps)?
            .min(self.policy.max_frames);
        let max_temporal_groups_by_budget = self
            .max_video_token_budget
            .checked_div(tokens_per_temporal_group)
            .unwrap_or(1)
            .max(1);
        let max_frames_by_budget = max_temporal_groups_by_budget.saturating_mul(self.pool_factor);

        let effective_frames = initial_frames
            .min(max_frames_by_budget)
            .min(self.policy.max_frames)
            .max(self.pool_factor);
        let frame_indices = linspace_indices(total_frames, effective_frames);
        let t_pooled = frame_indices.len().div_ceil(self.pool_factor).max(1);

        let grid = MediaGrid::new(
            match u16::try_from(t_pooled).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u16::MAX,
            },
            match u16::try_from(h_pooled).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u16::MAX,
            },
            match u16::try_from(w_pooled).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u16::MAX,
            },
        );
        let video_token_count = grid.token_count();

        Ok(SampledVideoPlan {
            frame_indices,
            grid,
            video_token_count,
        })
    }

    /// Samples video frames and injects the bounded `<|video_pad|>` `MediaSlot` and `PlanSegment::Media`
    /// into `plan` (`L93.B.1`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if sampling or budget validation fails.
    pub fn inject_video_into_prompt_plan(
        &self,
        params: VideoInjectionParams<'_>,
        plan: &mut PromptPlan,
        video_pad_token_id: u32,
    ) -> Result<SampledVideoPlan> {
        let sampled = self.sample_and_budget(
            params.total_frames,
            params.source_fps,
            params.frame_height,
            params.frame_width,
        )?;
        let digest: [u8; 32] = Sha256::digest(params.raw_bytes).into();
        let slot = MediaSlot::new(
            digest,
            MediaKind::Video,
            sampled.grid,
            MediaSource::Bytes(params.raw_bytes.to_vec()),
        )
        .with_placeholder_id(video_pad_token_id);

        let slot_id = plan.add_media_slot(slot);
        let mut segments = plan.segments().to_vec();
        segments.push(PlanSegment::Media {
            slot: slot_id,
            kind: MediaKind::Video,
            grid: sampled.grid,
        });
        *plan = PromptPlan::new(
            plan.ids().to_vec(),
            segments,
            plan.media().to_vec(),
            plan.positions().clone(),
        );
        Ok(sampled)
    }

    /// Uniformly samples frames, injects video `MediaSlot` into `plan`, and returns [`SampledVideoResult`] (`L93.B.1`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if sampling or injection fails.
    pub fn sample_and_inject_into_prompt_plan(
        &self,
        plan: &mut PromptPlan,
        frames: &[VideoFrameData],
        source_fps: f32,
        patch_grid_h: usize,
        patch_grid_w: usize,
        video_pad_token_id: u32,
    ) -> Result<SampledVideoResult> {
        let total_frames = frames.len();
        let frame_height = patch_grid_h.saturating_mul(self.patch_size);
        let frame_width = patch_grid_w.saturating_mul(self.patch_size);
        let sampled_plan = self.sample_and_budget(
            total_frames,
            f64::from(source_fps),
            frame_height,
            frame_width,
        )?;

        let mut sampled_frames = Vec::with_capacity(sampled_plan.frame_indices.len());
        for &idx in &sampled_plan.frame_indices {
            if let Some(frame) = frames.get(idx) {
                sampled_frames.push(frame.clone());
            }
        }

        let h_pooled = patch_grid_h.checked_div(self.pool_factor).unwrap_or(1);
        let w_pooled = patch_grid_w.checked_div(self.pool_factor).unwrap_or(1);
        let pooled_tokens_per_frame = h_pooled.saturating_mul(w_pooled);
        let total_pooled_tokens = sampled_plan.grid.token_count();

        let mut hasher = Sha256::new();
        for frame in &sampled_frames {
            hasher.update(&frame.rgb_bytes);
        }
        let digest: [u8; 32] = hasher.finalize().into();

        let slot = MediaSlot::new(
            digest,
            MediaKind::Video,
            sampled_plan.grid,
            MediaSource::Bytes(Vec::new()),
        )
        .with_placeholder_id(video_pad_token_id);

        let slot_id = plan.add_media_slot(slot);
        let mut segments = plan.segments().to_vec();
        segments.push(PlanSegment::Media {
            slot: slot_id,
            kind: MediaKind::Video,
            grid: sampled_plan.grid,
        });
        *plan = PromptPlan::new(
            plan.ids().to_vec(),
            segments,
            plan.media().to_vec(),
            plan.positions().clone(),
        );

        Ok(SampledVideoResult {
            frames: sampled_frames,
            pooled_tokens_per_frame,
            total_pooled_tokens,
            grid: sampled_plan.grid,
        })
    }

    /// Performs 2x2 spatial average pooling over flattened patch features `[frames, patch_h, patch_w, dim]`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if dimensions are zero, not divisible by pool factor, or buffer size mismatches.
    pub fn pool_video_patches(
        &self,
        features: &[f32],
        frames_len: usize,
        patch_h: usize,
        patch_w: usize,
        dim: usize,
    ) -> Result<Vec<f32>> {
        if frames_len == 0 || patch_h == 0 || patch_w == 0 || dim == 0 {
            return Err(Error::Config(
                "Video feature tensor dimensions must be non-zero".to_owned(),
            ));
        }
        if !patch_h.is_multiple_of(self.pool_factor) || !patch_w.is_multiple_of(self.pool_factor) {
            return Err(Error::Config(
                "Spatial patch dimensions must be multiples of pool_factor".to_owned(),
            ));
        }
        let expected = frames_len
            .saturating_mul(patch_h)
            .saturating_mul(patch_w)
            .saturating_mul(dim);
        if features.len() != expected {
            return Err(Error::Config(format!(
                "Video feature buffer length mismatch: expected {expected}, got {}",
                features.len()
            )));
        }
        let h_out = patch_h.checked_div(self.pool_factor).unwrap_or(1);
        let w_out = patch_w.checked_div(self.pool_factor).unwrap_or(1);
        let mut pooled = vec![
            0.0_f32;
            frames_len
                .saturating_mul(h_out)
                .saturating_mul(w_out)
                .saturating_mul(dim)
        ];
        let scale = 0.25_f32; // 1 / (2 * 2)

        for f in 0..frames_len {
            for ho in 0..h_out {
                for wo in 0..w_out {
                    let dst_base = ((f.saturating_mul(h_out).saturating_add(ho))
                        .saturating_mul(w_out)
                        .saturating_add(wo))
                    .saturating_mul(dim);
                    let Some(dst_slice) = pooled.get_mut(dst_base..dst_base + dim) else {
                        continue;
                    };
                    for dh in 0..self.pool_factor {
                        for dw in 0..self.pool_factor {
                            let hi = ho.saturating_mul(self.pool_factor).saturating_add(dh);
                            let wi = wo.saturating_mul(self.pool_factor).saturating_add(dw);
                            let src_base = ((f.saturating_mul(patch_h).saturating_add(hi))
                                .saturating_mul(patch_w)
                                .saturating_add(wi))
                            .saturating_mul(dim);
                            let Some(src_slice) = features.get(src_base..src_base + dim) else {
                                continue;
                            };
                            for (d, &s) in dst_slice.iter_mut().zip(src_slice.iter()) {
                                *d += s * scale;
                            }
                        }
                    }
                }
            }
        }
        Ok(pooled)
    }
}

/// Applies 2x2 temporal-spatial average pooling over flattened patch features `[t, h, w, dim]`
/// producing `[t / 2, h / 2, w / 2, dim]` (`L93.B.1`).
///
/// # Errors
/// Returns [`Error::Config`] if the input buffer length does not match `t * h * w * dim` or
/// if any axis is zero or not divisible by `2`.
pub fn pool_video_patches_2x2(
    features: &[f32],
    t: usize,
    h: usize,
    w: usize,
    dim: usize,
) -> Result<(Vec<f32>, MediaGrid)> {
    if t == 0 || h == 0 || w == 0 || dim == 0 {
        return Err(Error::Config(
            "Video patch dimensions (t, h, w, dim) must be non-zero".to_owned(),
        ));
    }
    if !t.is_multiple_of(2) || !h.is_multiple_of(2) || !w.is_multiple_of(2) {
        return Err(Error::Config(format!(
            "Video patch axes ({t}, {h}, {w}) must be multiples of 2 for 2x2 temporal-spatial pooling"
        )));
    }
    let expected = t * h * w * dim;
    if features.len() != expected {
        return Err(Error::Config(format!(
            "Video feature buffer length mismatch: expected {expected}, got {}",
            features.len()
        )));
    }

    let t_out = t.checked_div(2).unwrap_or(1);
    let h_out = h.checked_div(2).unwrap_or(1);
    let w_out = w.checked_div(2).unwrap_or(1);
    let mut pooled = vec![
        0.0_f32;
        t_out
            .saturating_mul(h_out)
            .saturating_mul(w_out)
            .saturating_mul(dim)
    ];
    let scale = 0.125_f32; // 1 / (2 * 2 * 2)

    for to in 0..t_out {
        for ho in 0..h_out {
            for wo in 0..w_out {
                let dst_base = ((to.saturating_mul(h_out).saturating_add(ho))
                    .saturating_mul(w_out)
                    .saturating_add(wo))
                .saturating_mul(dim);
                let Some(dst_slice) = pooled.get_mut(dst_base..dst_base + dim) else {
                    continue;
                };
                for dt in 0..2 {
                    for dh in 0..2 {
                        for dw in 0..2 {
                            let ti = to * 2 + dt;
                            let hi = ho * 2 + dh;
                            let wi = wo * 2 + dw;
                            let src_base = ((ti * h + hi) * w + wi) * dim;
                            let Some(src_slice) = features.get(src_base..src_base + dim) else {
                                continue;
                            };
                            for (d, &s) in dst_slice.iter_mut().zip(src_slice.iter()) {
                                *d += s * scale;
                            }
                        }
                    }
                }
            }
        }
    }

    let grid = MediaGrid::new(
        match u16::try_from(t_out).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u16::MAX,
        },
        match u16::try_from(h_out).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u16::MAX,
        },
        match u16::try_from(w_out).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u16::MAX,
        },
    );
    Ok((pooled, grid))
}
