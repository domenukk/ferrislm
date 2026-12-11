//! Mixture-of-Transformers (`SenseNova-U1.6-8B-MoT` / `neo_chat`) pixel velocity head and
//! rectified-flow image generator (`Track L207.D`).

#![forbid(unsafe_code)]

use fast_rands::RomuDuoJrRand;
use flm_common::{Error, Result};
use flm_ops::kernels::elementwise::silu_cpu;
use image::imageops::FilterType;

use super::{
    GeneratedImage, ImageEditRequest, ImageGenRequest, ImageGeneratorBackend,
    encode_rgb_f32_to_png,
    flow_match::{
        DEFAULT_SINUSOIDAL_FREQ_DIM, OdeSolverKind, ScalarEmbedderMlp, TimeShiftConfig,
        make_seeded_linear, rectified_flow_integrate, sample_gaussian_noise,
    },
};
use crate::modules::Linear;

/// Canonical model ID for `SenseNova-U1.6-8B-MoT` (`neo_chat`).
pub const SENSENOVA_U16_MOT_MODEL_ID: &str = "sensenova/SenseNova-U1.6-8B-MoT";
/// Default spatial patch size for `fm_head` (`8×8` pixel patches).
pub const DEFAULT_MOT_PATCH_SIZE: usize = 8;
/// Default RGB channel count (`3`).
pub const RGB_CHANNELS: usize = 3;
/// Default flow-matching ODE integration step count (`8`).
pub const DEFAULT_MOT_STEPS: usize = 8;
/// Default classifier-free guidance scale (`4.0`).
pub const DEFAULT_MOT_GUIDANCE_SCALE: f32 = 4.0;
/// Prompt hash-bucket feature width before `prompt_proj`.
pub(super) const PROMPT_FEATURE_DIM: usize = 64;
const DEFAULT_SEED: u64 = 1_337;
const DEFAULT_EDIT_STRENGTH: f32 = 0.65;
const U8_MAX_F32: f32 = 255.0;
const PIXEL_HALF_OFFSET: f32 = 0.5;
const NOISE_SCALE_UNIT: f32 = 1.0;
const NOISE_SCALE_EDIT_BASE: f32 = 0.5;
const CFG_DISABLED_THRESHOLD: f32 = 1.0001;
const MIN_NORM_EPS: f32 = 1e-6;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Configuration for [`MotFlowMatchingImageGenerator`].
#[derive(Debug, Clone, PartialEq)]
pub struct MotFlowMatchingConfig {
    /// Model identifier reported in capabilities and diagnostics.
    pub model_id: String,
    /// Spatial patch size $P$ for `fm_head` patchify/unpatchify.
    pub patch_size: usize,
    /// Number of color channels (`3` for RGB).
    pub in_channels: usize,
    /// Internal `MoT` velocity head hidden dimension.
    pub hidden_size: usize,
    /// Sinusoidal frequency embedding width (`timestep_embedder` & `noise_scale_embedder`).
    pub freq_dim: usize,
    /// Default ODE sampling steps when request omits `steps`.
    pub default_steps: usize,
    /// Default CFG guidance scale when request omits `guidance_scale`.
    pub default_guidance_scale: f32,
    /// Default ODE solver (`Euler` or `Heun`).
    pub solver: OdeSolverKind,
    /// Exponential `time_shift` parameters (`base_shift=0.5`, `max_shift=1.15`).
    pub time_shift: TimeShiftConfig,
}

impl MotFlowMatchingConfig {
    /// Compact valid configuration for fast deterministic unit and integration tests.
    #[must_use]
    pub fn test_fixture() -> Self {
        Self {
            model_id: SENSENOVA_U16_MOT_MODEL_ID.to_owned(),
            patch_size: DEFAULT_MOT_PATCH_SIZE,
            in_channels: RGB_CHANNELS,
            hidden_size: 32,
            freq_dim: 32,
            default_steps: 4,
            default_guidance_scale: DEFAULT_MOT_GUIDANCE_SCALE,
            solver: OdeSolverKind::Heun,
            time_shift: TimeShiftConfig::default(),
        }
    }

    /// Default production-shaped `SenseNova-U1.6-8B-MoT` (`neo_chat`) flow-matching config.
    #[must_use]
    pub fn sensenova_u16_mot() -> Self {
        Self {
            model_id: SENSENOVA_U16_MOT_MODEL_ID.to_owned(),
            patch_size: DEFAULT_MOT_PATCH_SIZE,
            in_channels: RGB_CHANNELS,
            hidden_size: 256,
            freq_dim: DEFAULT_SINUSOIDAL_FREQ_DIM,
            default_steps: DEFAULT_MOT_STEPS,
            default_guidance_scale: DEFAULT_MOT_GUIDANCE_SCALE,
            solver: OdeSolverKind::Heun,
            time_shift: TimeShiftConfig::default(),
        }
    }

    /// Flattened patch feature width `C * P * P`.
    #[must_use]
    pub const fn patch_dim(&self) -> usize {
        self.in_channels
            .saturating_mul(self.patch_size)
            .saturating_mul(self.patch_size)
    }

    /// Validate structural hyperparameters.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any dimension is zero or non-finite.
    pub fn validate(&self) -> Result<()> {
        if self.patch_size == 0
            || self.in_channels != RGB_CHANNELS
            || self.hidden_size == 0
            || self.freq_dim == 0
            || self.default_steps == 0
            || !self.default_guidance_scale.is_finite()
        {
            return Err(Error::Config(format!(
                "Invalid MotFlowMatchingConfig: {self:?}"
            )));
        }
        Ok(())
    }
}

/// 2-layer pixel/patch velocity head (`fm_head`: `conv1` + `AdaLN` conditioning + `SiLU` + `conv2`).
#[derive(Debug, Clone)]
pub struct MotPixelVelocityHead {
    patch_size: usize,
    channels: usize,
    hidden_size: usize,
    conv1: Linear,
    cond_proj: Linear,
    conv2: Linear,
}

impl MotPixelVelocityHead {
    /// Construct a validated [`MotPixelVelocityHead`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if linear projection shapes mismatch `patch_size`/`channels`/`hidden_size`.
    pub fn new(
        patch_size: usize,
        channels: usize,
        hidden_size: usize,
        conv1: Linear,
        cond_proj: Linear,
        conv2: Linear,
    ) -> Result<Self> {
        let patch_dim = channels
            .saturating_mul(patch_size)
            .saturating_mul(patch_size);
        if patch_size == 0
            || channels == 0
            || hidden_size == 0
            || conv1.in_features != patch_dim
            || conv1.out_features != hidden_size
            || cond_proj.in_features != hidden_size
            || cond_proj.out_features != hidden_size.saturating_mul(2)
            || conv2.in_features != hidden_size
            || conv2.out_features != patch_dim
        {
            return Err(Error::InvalidShape(format!(
                "MotPixelVelocityHead dimension mismatch for patch_dim={patch_dim}, hidden={hidden_size}"
            )));
        }
        Ok(Self {
            patch_size,
            channels,
            hidden_size,
            conv1,
            cond_proj,
            conv2,
        })
    }

    pub(super) const fn conv1(&self) -> &Linear {
        &self.conv1
    }

    pub(super) const fn cond_proj(&self) -> &Linear {
        &self.cond_proj
    }

    pub(super) const fn conv2(&self) -> &Linear {
        &self.conv2
    }

    /// Build deterministic weights for [`MotPixelVelocityHead`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions are invalid.
    pub fn from_rng(
        patch_size: usize,
        channels: usize,
        hidden_size: usize,
        rng: &mut RomuDuoJrRand,
    ) -> Result<Self> {
        let patch_dim = channels
            .saturating_mul(patch_size)
            .saturating_mul(patch_size);
        let conv1 = make_seeded_linear(patch_dim, hidden_size, rng);
        let cond_proj = make_seeded_linear(hidden_size, hidden_size.saturating_mul(2), rng);
        let conv2 = make_seeded_linear(hidden_size, patch_dim, rng);
        Self::new(patch_size, channels, hidden_size, conv1, cond_proj, conv2)
    }

    /// Evaluate pixel-space velocity field `v(x, c)` of shape `[H, W, C]` via
    /// patchify -> `conv1` -> `AdaLN(cond)` -> `SiLU` -> `conv2` -> unpatchify.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `x` dimensions are not divisible by `patch_size`.
    pub fn predict_velocity(
        &self,
        x_rgb: &[f32],
        width: usize,
        height: usize,
        cond_emb: &[f32],
    ) -> Result<Vec<f32>> {
        if width == 0
            || height == 0
            || !width.is_multiple_of(self.patch_size)
            || !height.is_multiple_of(self.patch_size)
        {
            return Err(Error::InvalidShape(format!(
                "Image dimensions ({width}x{height}) must be positive multiples of patch_size ({})",
                self.patch_size
            )));
        }
        if cond_emb.len() != self.hidden_size {
            return Err(Error::InvalidShape(format!(
                "Conditioning embedding len {} != hidden_size {}",
                cond_emb.len(),
                self.hidden_size
            )));
        }
        let patches = patchify_rgb(x_rgb, width, height, self.patch_size, self.channels)?;
        let grid_w = width.div_euclid(self.patch_size);
        let grid_h = height.div_euclid(self.patch_size);
        let num_patches = grid_w.saturating_mul(grid_h);
        let patch_dim = self.conv1.in_features;

        let mut mod_params = vec![0.0_f32; self.hidden_size.saturating_mul(2)];
        self.cond_proj.forward(cond_emb, &mut mod_params);
        let (scale_vec, shift_vec) = mod_params.split_at(self.hidden_size);

        let mut out_patches = vec![0.0_f32; num_patches.saturating_mul(patch_dim)];
        let mut h_buf = vec![0.0_f32; self.hidden_size];
        let mut norm_buf = vec![0.0_f32; self.hidden_size];

        for p_idx in 0..num_patches {
            let p_off = p_idx.saturating_mul(patch_dim);
            let (Some(src_patch), Some(dst_patch)) = (
                patches.get(p_off..p_off.saturating_add(patch_dim)),
                out_patches.get_mut(p_off..p_off.saturating_add(patch_dim)),
            ) else {
                return Err(Error::InvalidShape(
                    "MotPixelVelocityHead patch slice out of bounds".to_owned(),
                ));
            };
            self.conv1.forward(src_patch, &mut h_buf);
            // Per-patch RMSNorm + AdaLN modulation + SiLU
            let mean_sq = h_buf.iter().map(|&v| v * v).sum::<f32>()
                / u16::try_from(self.hidden_size).map_or(1.0, f32::from);
            let inv_rms = 1.0_f32 / (mean_sq + MIN_NORM_EPS).sqrt();
            for (((dst, &h_val), &sc), &sh) in norm_buf
                .iter_mut()
                .zip(h_buf.iter())
                .zip(scale_vec.iter())
                .zip(shift_vec.iter())
            {
                let modulated = (h_val * inv_rms) * (1.0 + sc) + sh;
                *dst = silu_cpu(modulated);
            }
            self.conv2.forward(&norm_buf, dst_patch);
        }

        unpatchify_rgb(&out_patches, width, height, self.patch_size, self.channels)
    }
}

/// Patchify `[H, W, C]` RGB tensor into `[grid_h * grid_w, C * P * P]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions do not match or are not divisible by `patch_size`.
pub fn patchify_rgb(
    rgb: &[f32],
    width: usize,
    height: usize,
    patch_size: usize,
    channels: usize,
) -> Result<Vec<f32>> {
    let expected = width.saturating_mul(height).saturating_mul(channels);
    if rgb.len() != expected
        || patch_size == 0
        || !width.is_multiple_of(patch_size)
        || !height.is_multiple_of(patch_size)
    {
        return Err(Error::InvalidShape(format!(
            "patchify_rgb mismatch: len={}, dims=({width}x{height}x{channels}), patch={patch_size}",
            rgb.len()
        )));
    }
    let grid_h = height.div_euclid(patch_size);
    let grid_w = width.div_euclid(patch_size);
    let mut out = Vec::with_capacity(expected);
    for gh in 0..grid_h {
        for gw in 0..grid_w {
            for py in 0..patch_size {
                let y = gh.saturating_mul(patch_size).saturating_add(py);
                for px in 0..patch_size {
                    let x = gw.saturating_mul(patch_size).saturating_add(px);
                    let base = (y.saturating_mul(width).saturating_add(x)).saturating_mul(channels);
                    let slice = rgb
                        .get(base..base.saturating_add(channels))
                        .ok_or_else(|| {
                            Error::InvalidShape("patchify_rgb pixel index out of bounds".to_owned())
                        })?;
                    out.extend_from_slice(slice);
                }
            }
        }
    }
    Ok(out)
}

/// Unpatchify `[grid_h * grid_w, C * P * P]` back to interleaved `[H, W, C]` RGB tensor.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if lengths or dimensions are incompatible.
pub fn unpatchify_rgb(
    patches: &[f32],
    width: usize,
    height: usize,
    patch_size: usize,
    channels: usize,
) -> Result<Vec<f32>> {
    let expected = width.saturating_mul(height).saturating_mul(channels);
    if patches.len() != expected
        || patch_size == 0
        || !width.is_multiple_of(patch_size)
        || !height.is_multiple_of(patch_size)
    {
        return Err(Error::InvalidShape(format!(
            "unpatchify_rgb mismatch: len={}, dims=({width}x{height}x{channels}), patch={patch_size}",
            patches.len()
        )));
    }
    let grid_h = height.div_euclid(patch_size);
    let grid_w = width.div_euclid(patch_size);
    let mut out = vec![0.0_f32; expected];
    let mut cursor = 0usize;
    for gh in 0..grid_h {
        for gw in 0..grid_w {
            for py in 0..patch_size {
                let y = gh.saturating_mul(patch_size).saturating_add(py);
                for px in 0..patch_size {
                    let x = gw.saturating_mul(patch_size).saturating_add(px);
                    let base = (y.saturating_mul(width).saturating_add(x)).saturating_mul(channels);
                    let (Some(src), Some(dst)) = (
                        patches.get(cursor..cursor.saturating_add(channels)),
                        out.get_mut(base..base.saturating_add(channels)),
                    ) else {
                        return Err(Error::InvalidShape(
                            "unpatchify_rgb destination out of bounds".to_owned(),
                        ));
                    };
                    dst.copy_from_slice(src);
                    cursor = cursor.saturating_add(channels);
                }
            }
        }
    }
    Ok(out)
}

/// Pure-Rust Mixture-of-Transformers rectified-flow image generator (`SenseNova-U1.6-8B-MoT` / `neo_chat`).
#[derive(Debug, Clone)]
pub struct MotFlowMatchingImageGenerator {
    config: MotFlowMatchingConfig,
    timestep_embedder: ScalarEmbedderMlp,
    noise_scale_embedder: ScalarEmbedderMlp,
    prompt_proj: Linear,
    fm_head: MotPixelVelocityHead,
}

fn hash_prompt_features(prompt: &str) -> Vec<f32> {
    let mut feats = vec![0.0_f32; PROMPT_FEATURE_DIM];
    if prompt.trim().is_empty() {
        return feats;
    }
    let mut rolling = FNV_OFFSET_BASIS;
    for (idx, byte) in prompt.bytes().enumerate() {
        rolling ^= u64::from(byte);
        rolling = rolling.wrapping_mul(FNV_PRIME);
        let bucket = usize::try_from(rolling % (PROMPT_FEATURE_DIM as u64)).unwrap_or_else(|err| {
            tracing::trace!(error = %err, "prompt feature bucket overflow");
            0
        });
        let sign = if (rolling >> 8) & 1 == 0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        let pos_bucket = idx.rem_euclid(PROMPT_FEATURE_DIM);
        if let Some(slot) = feats.get_mut(bucket) {
            *slot += sign;
        }
        if let Some(slot) = feats.get_mut(pos_bucket) {
            *slot += (f32::from(byte) / U8_MAX_F32) - PIXEL_HALF_OFFSET;
        }
    }
    let norm = feats
        .iter()
        .map(|&v| v * v)
        .sum::<f32>()
        .sqrt()
        .max(MIN_NORM_EPS);
    for v in &mut feats {
        *v /= norm;
    }
    feats
}

fn align_image_dim(dim: u32, patch_size: usize) -> Result<usize> {
    let raw = usize::try_from(dim)
        .map_err(|err| Error::InvalidShape(format!("Image dimension overflow: {err}")))?;
    if raw == 0 {
        return Err(Error::InvalidArgument(
            "Requested image width and height must be greater than zero".to_owned(),
        ));
    }
    Ok(raw.div_ceil(patch_size).saturating_mul(patch_size))
}

impl MotFlowMatchingImageGenerator {
    /// Construct a validated [`MotFlowMatchingImageGenerator`] from explicit weights.
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::InvalidShape`] if any layer dimension mismatches `config`.
    pub fn from_weights(
        config: MotFlowMatchingConfig,
        timestep_embedder: ScalarEmbedderMlp,
        noise_scale_embedder: ScalarEmbedderMlp,
        prompt_proj: Linear,
        fm_head: MotPixelVelocityHead,
    ) -> Result<Self> {
        config.validate()?;
        if timestep_embedder.hidden_dim() != config.hidden_size
            || noise_scale_embedder.hidden_dim() != config.hidden_size
        {
            return Err(Error::InvalidShape(format!(
                "MoT scalar embedder hidden dim mismatch (expected {})",
                config.hidden_size
            )));
        }
        if prompt_proj.in_features != PROMPT_FEATURE_DIM
            || prompt_proj.out_features != config.hidden_size
        {
            return Err(Error::InvalidShape(format!(
                "MoT prompt_proj shape ({}, {}) != expected ({}, {PROMPT_FEATURE_DIM})",
                prompt_proj.out_features, prompt_proj.in_features, config.hidden_size
            )));
        }
        Ok(Self {
            config,
            timestep_embedder,
            noise_scale_embedder,
            prompt_proj,
            fm_head,
        })
    }

    pub(super) const fn timestep_embedder(&self) -> &ScalarEmbedderMlp {
        &self.timestep_embedder
    }

    pub(super) const fn noise_scale_embedder(&self) -> &ScalarEmbedderMlp {
        &self.noise_scale_embedder
    }

    pub(super) const fn prompt_proj(&self) -> &Linear {
        &self.prompt_proj
    }

    pub(super) const fn fm_head(&self) -> &MotPixelVelocityHead {
        &self.fm_head
    }

    /// Construct a deterministic seeded [`MotFlowMatchingImageGenerator`].
    ///
    /// # Errors
    /// Returns [`Error`] if configuration or linear shapes are invalid.
    pub fn from_deterministic_seed(config: MotFlowMatchingConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let mut rng = RomuDuoJrRand::with_seed(seed.max(1));
        let timestep_embedder =
            ScalarEmbedderMlp::from_rng(config.freq_dim, config.hidden_size, &mut rng)?;
        let noise_scale_embedder =
            ScalarEmbedderMlp::from_rng(config.freq_dim, config.hidden_size, &mut rng)?;
        let prompt_proj = make_seeded_linear(PROMPT_FEATURE_DIM, config.hidden_size, &mut rng);
        let fm_head = MotPixelVelocityHead::from_rng(
            config.patch_size,
            config.in_channels,
            config.hidden_size,
            &mut rng,
        )?;
        Ok(Self {
            config,
            timestep_embedder,
            noise_scale_embedder,
            prompt_proj,
            fm_head,
        })
    }

    /// Borrow the active [`MotFlowMatchingConfig`].
    #[must_use]
    pub const fn config(&self) -> &MotFlowMatchingConfig {
        &self.config
    }

    fn encode_prompt_cond(&self, prompt: &str) -> Vec<f32> {
        let feats = hash_prompt_features(prompt);
        let mut out = vec![0.0_f32; self.config.hidden_size];
        self.prompt_proj.forward(&feats, &mut out);
        out
    }

    fn combine_conditioning(
        &self,
        t: f32,
        noise_scale: f32,
        prompt_cond: &[f32],
    ) -> Result<Vec<f32>> {
        let t_emb = self.timestep_embedder.forward(t)?;
        let ns_emb = self.noise_scale_embedder.forward(noise_scale)?;
        let mut combined = vec![0.0_f32; self.config.hidden_size];
        for (((dst, &te), &ne), &pe) in combined
            .iter_mut()
            .zip(t_emb.iter())
            .zip(ns_emb.iter())
            .zip(prompt_cond.iter())
        {
            *dst = te + ne + pe;
        }
        Ok(combined)
    }

    fn guided_velocity(
        &self,
        state: &[f32],
        t: f32,
        ctx: &GuidedVelocityContext<'_>,
    ) -> Result<Vec<f32>> {
        let cond_emb = self.combine_conditioning(t, ctx.noise_scale, ctx.cond_prompt)?;
        let v_cond = self
            .fm_head
            .predict_velocity(state, ctx.width, ctx.height, &cond_emb)?;
        if ctx.guidance_scale <= CFG_DISABLED_THRESHOLD {
            return Ok(v_cond);
        }
        let uncond_emb = self.combine_conditioning(t, ctx.noise_scale, ctx.uncond_prompt)?;
        let v_uncond = self
            .fm_head
            .predict_velocity(state, ctx.width, ctx.height, &uncond_emb)?;
        let mut guided = Vec::with_capacity(v_cond.len());
        for (&vc, &vu) in v_cond.iter().zip(v_uncond.iter()) {
            guided.push(ctx.guidance_scale.mul_add(vc - vu, vu));
        }
        Ok(guided)
    }
}

struct GuidedVelocityContext<'a> {
    noise_scale: f32,
    width: usize,
    height: usize,
    cond_prompt: &'a [f32],
    uncond_prompt: &'a [f32],
    guidance_scale: f32,
}

impl ImageGeneratorBackend for MotFlowMatchingImageGenerator {
    fn model_id(&self) -> &str {
        &self.config.model_id
    }

    fn generate_image(&self, request: &ImageGenRequest) -> Result<GeneratedImage> {
        let width = align_image_dim(request.width, self.config.patch_size)?;
        let height = align_image_dim(request.height, self.config.patch_size)?;
        let steps = request.steps.unwrap_or(self.config.default_steps).max(1);
        let guidance = request
            .guidance_scale
            .unwrap_or(self.config.default_guidance_scale);
        let seed = request.seed.unwrap_or(DEFAULT_SEED);
        let num_patches = width
            .div_euclid(self.config.patch_size)
            .saturating_mul(height.div_euclid(self.config.patch_size));
        let schedule = self.config.time_shift.build_schedule(steps, num_patches)?;
        let cond_prompt = self.encode_prompt_cond(&request.prompt);
        let uncond_prompt = self.encode_prompt_cond("");
        let vel_ctx = GuidedVelocityContext {
            noise_scale: NOISE_SCALE_UNIT,
            width,
            height,
            cond_prompt: &cond_prompt,
            uncond_prompt: &uncond_prompt,
            guidance_scale: guidance,
        };
        let mut state = sample_gaussian_noise(
            width.saturating_mul(height).saturating_mul(RGB_CHANNELS),
            seed,
        );
        rectified_flow_integrate(&mut state, &schedule, self.config.solver, |x, t| {
            self.guided_velocity(x, t, &vel_ctx)
        })?;
        let final_w = u32::try_from(width)
            .map_err(|err| Error::InvalidShape(format!("Generated width overflow: {err}")))?;
        let final_h = u32::try_from(height)
            .map_err(|err| Error::InvalidShape(format!("Generated height overflow: {err}")))?;
        let png_bytes = encode_rgb_f32_to_png(&state, final_w, final_h)?;
        Ok(GeneratedImage {
            png_bytes,
            width: final_w,
            height: final_h,
            revised_prompt: Some(request.prompt.clone()),
        })
    }

    fn edit_image(&self, request: &ImageEditRequest) -> Result<GeneratedImage> {
        if request.image_bytes.is_empty() {
            return Err(Error::InvalidArgument(
                "Image edit request requires non-empty input image bytes".to_owned(),
            ));
        }
        let rgb_img = super::decode_rgb8_bounded(&request.image_bytes)?;
        let width = align_image_dim(request.width, self.config.patch_size)?;
        let height = align_image_dim(request.height, self.config.patch_size)?;
        let target_w = u32::try_from(width)
            .map_err(|err| Error::InvalidShape(format!("Edit width overflow: {err}")))?;
        let target_h = u32::try_from(height)
            .map_err(|err| Error::InvalidShape(format!("Edit height overflow: {err}")))?;
        let resized = if rgb_img.width() == target_w && rgb_img.height() == target_h {
            rgb_img
        } else {
            image::imageops::resize(&rgb_img, target_w, target_h, FilterType::Triangle)
        };
        let source_f32: Vec<f32> = resized
            .as_raw()
            .iter()
            .map(|&b| ((f32::from(b) / U8_MAX_F32) - PIXEL_HALF_OFFSET) * 2.0)
            .collect();

        let strength = request
            .strength
            .unwrap_or(DEFAULT_EDIT_STRENGTH)
            .clamp(0.05, 1.0);
        let steps = request.steps.unwrap_or(self.config.default_steps).max(1);
        let guidance = request
            .guidance_scale
            .unwrap_or(self.config.default_guidance_scale);
        let seed = request.seed.unwrap_or(DEFAULT_SEED);
        let noise = sample_gaussian_noise(source_f32.len(), seed);

        let mut state: Vec<f32> = source_f32
            .iter()
            .zip(noise.iter())
            .map(|(&x0, &eps)| (1.0 - strength).mul_add(x0, strength * eps))
            .collect();

        let num_patches = width
            .div_euclid(self.config.patch_size)
            .saturating_mul(height.div_euclid(self.config.patch_size));
        let schedule = self
            .config
            .time_shift
            .build_schedule_from(steps, num_patches, strength)?;
        let cond_prompt = self.encode_prompt_cond(&request.prompt);
        let uncond_prompt = self.encode_prompt_cond("");
        let edit_noise_scale = NOISE_SCALE_EDIT_BASE + strength * NOISE_SCALE_EDIT_BASE;
        let vel_ctx = GuidedVelocityContext {
            noise_scale: edit_noise_scale,
            width,
            height,
            cond_prompt: &cond_prompt,
            uncond_prompt: &uncond_prompt,
            guidance_scale: guidance,
        };

        rectified_flow_integrate(&mut state, &schedule, self.config.solver, |x, t| {
            self.guided_velocity(x, t, &vel_ctx)
        })?;

        let png_bytes = encode_rgb_f32_to_png(&state, target_w, target_h)?;
        Ok(GeneratedImage {
            png_bytes,
            width: target_w,
            height: target_h,
            revised_prompt: Some(request.prompt.clone()),
        })
    }
}
