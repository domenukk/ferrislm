//! `Inkling-2-Mini` (`inkling2_vision`) multimodal vision encoder (`Track L207.D`).
//!
//! Implements the complete CPU visual encoding pipeline:
//! 1. Bounded image container decoding via [`super::image_gen::decode_rgb8_bounded`] (`PNG`/`JPEG`/
//!    `WebP`/`GIF`/`BMP`), aspect-preserving grid snapping to multiples of
//!    `native_patch_size * adapter_merge_size`, RGB normalization, and spatiotemporal patch extraction
//!    (`temporal_patch_size = 2`).
//! 2. Linear patch projection (`[C * T * P * P] -> hidden_size`).
//! 3. 2D bilinear interpolation of the learned `[posemb_grid_size, posemb_grid_size, hidden_size]`
//!    positional embedding table onto the dynamic `(grid_h, grid_w)` patch grid.
//! 4. Multi-layer Vision Transformer (`VisionBlock`) stack + post-normalization (`VisionLayerNorm`).
//! 5. `adapter_merge_size × adapter_merge_size` (`2×2`) spatial unshuffle merge followed by a
//!    2-layer `GELU` / `SiLU` MLP multimodal projector (`[merged_dim -> projection_hidden_dim -> text_hidden_size]`).

#![forbid(unsafe_code)]

pub mod safetensors;

#[cfg(test)]
mod tests;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{Error, Result};
use flm_ops::kernels::{
    elementwise::{gelu_erf_cpu, gelu_tanh_cpu, silu_cpu},
    pixel_unshuffle::PixelUnshuffleReduce,
};
use image::{RgbImage, imageops::FilterType};
use serde::Deserialize;

use super::{
    block::VisionBlock,
    config::{VisionActFn, VisionConfig},
    generic_tower::{DEFAULT_VISION_LN_EPS, VisionLayerNorm, linear_forward_rows},
    image_gen::decode_rgb8_bounded,
};
use crate::modules::Linear;

/// Canonical `Inkling-2-Mini` native spatial patch size (`20×20` pixels).
pub const INKLING2_NATIVE_PATCH_SIZE: usize = 20;
/// Canonical `Inkling-2-Mini` spatial merge factor (`2×2` patches per visual token).
pub const INKLING2_ADAPTER_MERGE_SIZE: usize = 2;
/// Canonical `Inkling-2-Mini` vision tower hidden dimension (`1024`).
pub const INKLING2_VISION_HIDDEN_SIZE: usize = 1024;
/// Canonical `Inkling-2-Mini` vision MLP intermediate dimension (`4096`).
pub const INKLING2_VISION_INTERMEDIATE_SIZE: usize = 4096;
/// Canonical `Inkling-2-Mini` multimodal MLP projector hidden dimension (`4096`).
pub const INKLING2_PROJECTION_HIDDEN_DIM: usize = 4096;
/// Canonical `Inkling-2-Mini` language model embedding dimension (`2304`).
pub const INKLING2_TEXT_HIDDEN_SIZE: usize = 2304;
/// Canonical `Inkling-2-Mini` learned 2D positional embedding grid side (`32×32`).
pub const INKLING2_POSEMB_GRID_SIZE: usize = 32;
/// Canonical `Inkling-2-Mini` temporal patch depth (`2` frames per patch).
pub const INKLING2_TEMPORAL_PATCH_SIZE: usize = 2;
/// Canonical RGB input channel count (`3`).
pub const INKLING2_VISION_IN_CHANNELS: usize = 3;
/// Canonical `Inkling-2-Mini` vision transformer layer count (`24`).
pub const INKLING2_VISION_NUM_LAYERS: usize = 24;
/// Canonical `Inkling-2-Mini` vision attention head count (`16`).
pub const INKLING2_VISION_NUM_HEADS: usize = 16;

const RGB_NORMALIZE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
const RGB_NORMALIZE_INV_STD: [f32; 3] = [2.0, 2.0, 2.0];
const U8_MAX_F32: f32 = 255.0;
const WEIGHT_INIT_SCALE: f32 = 0.04;
const BIAS_INIT_SCALE: f32 = 0.004;
const POSEMB_INIT_SCALE: f32 = 0.02;
const U16_MAX_F32: f32 = 65_535.0;
const HALF_UNIT: f32 = 0.5;
const ACT_SILU: &str = "silu";
const ACT_SWIGLU: &str = "swiglu";
const ACT_GELU_TANH: &str = "gelu_pytorch_tanh";
const ACT_GELU_NEW: &str = "gelu_new";
const ACT_GELU_FAST: &str = "gelu_fast";

/// Strongly-typed hyperparameters for [`Inkling2VisionEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct Inkling2VisionConfig {
    /// Spatial patch side length in pixels (`20` for production `Inkling-2-Mini`).
    pub native_patch_size: usize,
    /// Spatial token merge factor along each axis (`2` for `2×2` merging).
    pub adapter_merge_size: usize,
    /// Vision encoder hidden dimension (`1024`).
    pub hidden_size: usize,
    /// Vision encoder FFN intermediate dimension (`4096`).
    pub intermediate_size: usize,
    /// Multimodal projector MLP hidden dimension (`4096`).
    pub projection_hidden_dim: usize,
    /// Output language-model hidden dimension (`2304`).
    pub text_hidden_size: usize,
    /// Side length of the learned square 2D positional embedding table (`32` -> `32×32`).
    pub posemb_grid_size: usize,
    /// Temporal patch depth (`2`).
    pub temporal_patch_size: usize,
    /// Input color channel count (`3` for RGB).
    pub in_channels: usize,
    /// Number of vision transformer layers (`24`).
    pub num_hidden_layers: usize,
    /// Number of vision attention heads (`16`).
    pub num_attention_heads: usize,
    /// Activation function for `ViT` MLP and multimodal projector (`GeluErf` or `Silu`).
    pub act_fn: VisionActFn,
    /// `LayerNorm` epsilon (`1e-6`).
    pub layer_norm_eps: f32,
}

#[derive(Debug, Deserialize)]
struct RawInkling2RootConfig {
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    text_config: Option<RawInkling2TextConfig>,
    #[serde(default)]
    vision_config: Option<RawInkling2VisionConfig>,
}

#[derive(Debug, Deserialize)]
struct RawInkling2TextConfig {
    #[serde(default)]
    hidden_size: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct RawInkling2VisionConfig {
    #[serde(default)]
    native_patch_size: Option<usize>,
    #[serde(default)]
    patch_size: Option<usize>,
    #[serde(default)]
    adapter_merge_size: Option<usize>,
    #[serde(default)]
    spatial_merge_size: Option<usize>,
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    intermediate_size: Option<usize>,
    #[serde(default)]
    projection_hidden_dim: Option<usize>,
    #[serde(default)]
    text_hidden_size: Option<usize>,
    #[serde(default)]
    out_hidden_size: Option<usize>,
    #[serde(default)]
    posemb_grid_size: Option<usize>,
    #[serde(default)]
    temporal_patch_size: Option<usize>,
    #[serde(default)]
    in_channels: Option<usize>,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    #[serde(default)]
    num_attention_heads: Option<usize>,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    layer_norm_eps: Option<f32>,
}

impl Inkling2VisionConfig {
    /// Production `Inkling-2-Mini` (`inkling2_vision`) hyperparameters.
    #[must_use]
    pub const fn default_mini() -> Self {
        Self {
            native_patch_size: INKLING2_NATIVE_PATCH_SIZE,
            adapter_merge_size: INKLING2_ADAPTER_MERGE_SIZE,
            hidden_size: INKLING2_VISION_HIDDEN_SIZE,
            intermediate_size: INKLING2_VISION_INTERMEDIATE_SIZE,
            projection_hidden_dim: INKLING2_PROJECTION_HIDDEN_DIM,
            text_hidden_size: INKLING2_TEXT_HIDDEN_SIZE,
            posemb_grid_size: INKLING2_POSEMB_GRID_SIZE,
            temporal_patch_size: INKLING2_TEMPORAL_PATCH_SIZE,
            in_channels: INKLING2_VISION_IN_CHANNELS,
            num_hidden_layers: INKLING2_VISION_NUM_LAYERS,
            num_attention_heads: INKLING2_VISION_NUM_HEADS,
            act_fn: VisionActFn::GeluErf,
            layer_norm_eps: DEFAULT_VISION_LN_EPS,
        }
    }

    /// Compact valid configuration for fast deterministic unit and integration tests.
    #[must_use]
    pub const fn test_fixture() -> Self {
        Self {
            native_patch_size: 4,
            adapter_merge_size: 2,
            hidden_size: 16,
            intermediate_size: 32,
            projection_hidden_dim: 32,
            text_hidden_size: 24,
            posemb_grid_size: 4,
            temporal_patch_size: 2,
            in_channels: INKLING2_VISION_IN_CHANNELS,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            act_fn: VisionActFn::Silu,
            layer_norm_eps: DEFAULT_VISION_LN_EPS,
        }
    }

    /// Parse [`Inkling2VisionConfig`] from a Hugging Face `config.json` document using typed deserialization.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if JSON parsing fails, `vision_config` is absent, or any dimension is invalid.
    pub fn from_config_json_str(config_json: &str) -> Result<Self> {
        let root: RawInkling2RootConfig = serde_json::from_str(config_json)
            .map_err(|err| Error::Config(format!("Invalid Inkling-2 config.json: {err}")))?;
        let vc = root.vision_config.ok_or_else(|| {
            Error::Config("Inkling-2 config.json is missing required 'vision_config'".to_owned())
        })?;
        let defaults = Self::default_mini();
        let text_hidden = vc
            .text_hidden_size
            .or(vc.out_hidden_size)
            .or_else(|| root.text_config.and_then(|t| t.hidden_size))
            .or(root.hidden_size)
            .unwrap_or(defaults.text_hidden_size);
        let act_fn = match vc
            .hidden_act
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some(ACT_SILU) => VisionActFn::Silu,
            Some(ACT_SWIGLU) => VisionActFn::Swiglu,
            Some(ACT_GELU_TANH | ACT_GELU_NEW | ACT_GELU_FAST) => VisionActFn::GeluTanh,
            _ => VisionActFn::GeluErf,
        };
        let cfg = Self {
            native_patch_size: vc
                .native_patch_size
                .or(vc.patch_size)
                .unwrap_or(defaults.native_patch_size),
            adapter_merge_size: vc
                .adapter_merge_size
                .or(vc.spatial_merge_size)
                .unwrap_or(defaults.adapter_merge_size),
            hidden_size: vc.hidden_size.unwrap_or(defaults.hidden_size),
            intermediate_size: vc.intermediate_size.unwrap_or(defaults.intermediate_size),
            projection_hidden_dim: vc
                .projection_hidden_dim
                .unwrap_or(defaults.projection_hidden_dim),
            text_hidden_size: text_hidden,
            posemb_grid_size: vc.posemb_grid_size.unwrap_or(defaults.posemb_grid_size),
            temporal_patch_size: vc
                .temporal_patch_size
                .unwrap_or(defaults.temporal_patch_size),
            in_channels: vc.in_channels.unwrap_or(defaults.in_channels),
            num_hidden_layers: vc.num_hidden_layers.unwrap_or(defaults.num_hidden_layers),
            num_attention_heads: vc
                .num_attention_heads
                .unwrap_or(defaults.num_attention_heads),
            act_fn,
            layer_norm_eps: vc.layer_norm_eps.unwrap_or(defaults.layer_norm_eps),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Flattened spatiotemporal patch input dimension `C * T * P * P`.
    #[must_use]
    pub const fn patch_dim(&self) -> usize {
        self.in_channels
            .saturating_mul(self.temporal_patch_size)
            .saturating_mul(self.native_patch_size)
            .saturating_mul(self.native_patch_size)
    }

    /// Spatial merged input dimension `adapter_merge_size^2 * hidden_size`.
    #[must_use]
    pub const fn merged_dim(&self) -> usize {
        self.adapter_merge_size
            .saturating_mul(self.adapter_merge_size)
            .saturating_mul(self.hidden_size)
    }

    /// Validate all structural dimensions and numerical parameters.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any dimension is zero, non-divisible, or non-finite.
    pub fn validate(&self) -> Result<()> {
        if self.native_patch_size == 0
            || self.adapter_merge_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.projection_hidden_dim == 0
            || self.text_hidden_size == 0
            || self.posemb_grid_size == 0
            || self.temporal_patch_size == 0
            || self.in_channels == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
        {
            return Err(Error::Config(format!(
                "Inkling2VisionConfig dimensions must all be non-zero: {self:?}"
            )));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(Error::Config(format!(
                "Inkling2VisionConfig hidden_size {} must be divisible by num_attention_heads {}",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps <= 0.0 {
            return Err(Error::Config(format!(
                "Inkling2VisionConfig layer_norm_eps must be finite and positive, got {}",
                self.layer_norm_eps
            )));
        }
        Ok(())
    }

    /// Convert to [`VisionConfig`] for [`VisionBlock`] construction.
    #[must_use]
    pub const fn to_vision_config(&self) -> VisionConfig {
        let head_dim = self
            .hidden_size
            .div_euclid(if self.num_attention_heads == 0 {
                1
            } else {
                self.num_attention_heads
            });
        VisionConfig {
            patch_size: self.native_patch_size,
            spatial_merge_size: self.adapter_merge_size,
            temporal_patch_size: self.temporal_patch_size,
            in_channels: self.in_channels,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            head_dim,
            window_size: None,
            act_fn: self.act_fn,
            merger_reduce: PixelUnshuffleReduce::None,
            out_hidden_size: self.text_hidden_size,
        }
    }
}

/// Output visual token embeddings emitted by [`Inkling2VisionEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct Inkling2EncodedImage {
    /// Row-major visual token embeddings `[num_visual_tokens, text_hidden_size]`.
    pub embeddings: Vec<f32>,
    /// Number of emitted merged visual tokens `(grid_h / merge) * (grid_w / merge)`.
    pub num_visual_tokens: usize,
    /// Pre-merge patch grid height.
    pub grid_h: usize,
    /// Pre-merge patch grid width.
    pub grid_w: usize,
    /// Output embedding dimension matching `text_hidden_size`.
    pub text_hidden_size: usize,
}

/// Pure-Rust `Inkling-2-Mini` (`inkling2_vision`) encoder + `2×2` spatial merge MLP projector.
#[derive(Debug, Clone)]
pub struct Inkling2VisionEncoder {
    config: Inkling2VisionConfig,
    patch_proj: Linear,
    posemb: Vec<f32>,
    blocks: Vec<VisionBlock>,
    post_norm: VisionLayerNorm,
    proj_norm: Option<VisionLayerNorm>,
    proj_fc1: Linear,
    proj_fc2: Linear,
}

/// Parameter bundle for [`Inkling2VisionEncoder::new`] keeping argument counts clean.
#[derive(Debug, Clone)]
pub struct Inkling2VisionWeights {
    /// Patch projection `[patch_dim -> hidden_size]`.
    pub patch_proj: Linear,
    /// Learned 2D positional embedding table `[posemb_grid_size * posemb_grid_size * hidden_size]`.
    pub posemb: Vec<f32>,
    /// Multi-layer `ViT` blocks (`num_hidden_layers`).
    pub blocks: Vec<VisionBlock>,
    /// Post-ViT layer normalization (`[hidden_size]`).
    pub post_norm: VisionLayerNorm,
    /// Optional pre-projector layer normalization (`[merged_dim]`).
    pub proj_norm: Option<VisionLayerNorm>,
    /// First multimodal projector linear layer `[merged_dim -> projection_hidden_dim]`.
    pub proj_fc1: Linear,
    /// Second multimodal projector linear layer `[projection_hidden_dim -> text_hidden_size]`.
    pub proj_fc2: Linear,
}

fn next_seeded_f32(rng: &mut RomuDuoJrRand, scale: f32) -> f32 {
    let raw = rng.next() >> 48;
    let lane = u16::try_from(raw).unwrap_or_else(|err| {
        tracing::trace!(error = %err, "u16 shift conversion");
        0
    });
    ((f32::from(lane) / U16_MAX_F32) - HALF_UNIT) * 2.0 * scale
}

fn make_seeded_linear(in_dim: usize, out_dim: usize, rng: &mut RomuDuoJrRand) -> Linear {
    let w: Vec<f32> = std::iter::repeat_with(|| next_seeded_f32(rng, WEIGHT_INIT_SCALE))
        .take(out_dim.saturating_mul(in_dim))
        .collect();
    let b: Vec<f32> = std::iter::repeat_with(|| next_seeded_f32(rng, BIAS_INIT_SCALE))
        .take(out_dim)
        .collect();
    Linear::new(in_dim, out_dim, w, Some(b))
}

fn usize_to_f32_clamped(val: usize) -> f32 {
    u16::try_from(val).map_or_else(
        |err| {
            tracing::trace!(error = %err, "clamping usize to u16 for f32 interpolation");
            U16_MAX_F32
        },
        f32::from,
    )
}

fn snap_to_multiple_min(val: usize, step: usize) -> usize {
    let safe_step = step.max(1);
    let rounded = val.div_ceil(safe_step).saturating_mul(safe_step);
    rounded.max(safe_step)
}

fn apply_projector_activation(buf: &mut [f32], act_fn: VisionActFn) {
    for val in buf.iter_mut() {
        let x = *val;
        *val = match act_fn {
            VisionActFn::GeluErf => gelu_erf_cpu(x),
            VisionActFn::GeluTanh => gelu_tanh_cpu(x),
            VisionActFn::Silu | VisionActFn::Swiglu => silu_cpu(x),
        };
    }
}

fn bilinear_coord(dst_idx: usize, dst_len: usize, src_len: usize) -> (usize, usize, f32) {
    if src_len <= 1 || dst_len <= 1 {
        return (0, 0, 0.0);
    }
    let scale = usize_to_f32_clamped(src_len.saturating_sub(1))
        / usize_to_f32_clamped(dst_len.saturating_sub(1));
    let pos = usize_to_f32_clamped(dst_idx) * scale;
    let lo_f = pos.floor().max(0.0);
    let mut lo = 0usize;
    let max_idx = src_len.saturating_sub(1);
    while lo < max_idx && usize_to_f32_clamped(lo.saturating_add(1)) <= lo_f {
        lo = lo.saturating_add(1);
    }
    let hi = lo.saturating_add(1).min(max_idx);
    let frac = (pos - usize_to_f32_clamped(lo)).clamp(0.0, 1.0);
    (lo, hi, frac)
}

impl Inkling2VisionEncoder {
    /// Construct a validated [`Inkling2VisionEncoder`] from config and weights.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Config`] if any tensor shape mismatches `config`.
    pub fn new(config: Inkling2VisionConfig, weights: Inkling2VisionWeights) -> Result<Self> {
        config.validate()?;
        let patch_dim = config.patch_dim();
        let hidden = config.hidden_size;
        let merged = config.merged_dim();
        let proj_hidden = config.projection_hidden_dim;
        let text_hidden = config.text_hidden_size;
        let expected_posemb = config
            .posemb_grid_size
            .saturating_mul(config.posemb_grid_size)
            .saturating_mul(hidden);

        if weights.patch_proj.in_features != patch_dim || weights.patch_proj.out_features != hidden
        {
            return Err(Error::InvalidShape(format!(
                "Inkling2 patch_proj shape ({}, {}) != expected ({hidden}, {patch_dim})",
                weights.patch_proj.out_features, weights.patch_proj.in_features
            )));
        }
        if weights.posemb.len() != expected_posemb {
            return Err(Error::InvalidShape(format!(
                "Inkling2 posemb len {} != expected {expected_posemb}",
                weights.posemb.len()
            )));
        }
        if weights.blocks.len() != config.num_hidden_layers {
            return Err(Error::InvalidShape(format!(
                "Inkling2 blocks len {} != num_hidden_layers {}",
                weights.blocks.len(),
                config.num_hidden_layers
            )));
        }
        if weights.post_norm.dim() != hidden {
            return Err(Error::InvalidShape(format!(
                "Inkling2 post_norm dim {} != hidden_size {hidden}",
                weights.post_norm.dim()
            )));
        }
        if let Some(ref pn) = weights.proj_norm
            && pn.dim() != merged
        {
            return Err(Error::InvalidShape(format!(
                "Inkling2 proj_norm dim {} != merged_dim {merged}",
                pn.dim()
            )));
        }
        if weights.proj_fc1.in_features != merged || weights.proj_fc1.out_features != proj_hidden {
            return Err(Error::InvalidShape(format!(
                "Inkling2 proj_fc1 shape ({}, {}) != expected ({proj_hidden}, {merged})",
                weights.proj_fc1.out_features, weights.proj_fc1.in_features
            )));
        }
        if weights.proj_fc2.in_features != proj_hidden
            || weights.proj_fc2.out_features != text_hidden
        {
            return Err(Error::InvalidShape(format!(
                "Inkling2 proj_fc2 shape ({}, {}) != expected ({text_hidden}, {proj_hidden})",
                weights.proj_fc2.out_features, weights.proj_fc2.in_features
            )));
        }

        Ok(Self {
            config,
            patch_proj: weights.patch_proj,
            posemb: weights.posemb,
            blocks: weights.blocks,
            post_norm: weights.post_norm,
            proj_norm: weights.proj_norm,
            proj_fc1: weights.proj_fc1,
            proj_fc2: weights.proj_fc2,
        })
    }

    /// Build a deterministic seeded [`Inkling2VisionEncoder`] for tests and offline validation.
    ///
    /// # Errors
    /// Returns [`Error`] if configuration or layer normalization validation fails.
    pub fn from_deterministic_seed(config: Inkling2VisionConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let mut rng = RomuDuoJrRand::with_seed(seed.max(1));
        let patch_dim = config.patch_dim();
        let hidden_dim = config.hidden_size;
        let inter = config.intermediate_size;
        let merged = config.merged_dim();
        let proj_hidden = config.projection_hidden_dim;
        let text_hidden = config.text_hidden_size;
        let vis_cfg = config.to_vision_config();

        let patch_proj = make_seeded_linear(patch_dim, hidden_dim, &mut rng);
        let posemb: Vec<f32> =
            std::iter::repeat_with(|| next_seeded_f32(&mut rng, POSEMB_INIT_SCALE))
                .take(
                    config
                        .posemb_grid_size
                        .saturating_mul(config.posemb_grid_size)
                        .saturating_mul(hidden_dim),
                )
                .collect();

        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            let q_proj = make_seeded_linear(hidden_dim, hidden_dim, &mut rng);
            let k_proj = make_seeded_linear(hidden_dim, hidden_dim, &mut rng);
            let v_proj = make_seeded_linear(hidden_dim, hidden_dim, &mut rng);
            let o_proj = make_seeded_linear(hidden_dim, hidden_dim, &mut rng);
            let fc1 = make_seeded_linear(hidden_dim, inter, &mut rng);
            let up = if config.act_fn == VisionActFn::Swiglu {
                Some(make_seeded_linear(hidden_dim, inter, &mut rng))
            } else {
                None
            };
            let fc2 = make_seeded_linear(inter, hidden_dim, &mut rng);
            blocks.push(VisionBlock::new(
                vis_cfg.clone(),
                (vec![1.0_f32; hidden_dim], vec![1.0_f32; hidden_dim]),
                (q_proj, k_proj, v_proj, o_proj),
                (fc1, up, fc2),
            ));
        }

        let post_norm = VisionLayerNorm::new(
            vec![1.0_f32; hidden_dim],
            Some(vec![0.0_f32; hidden_dim]),
            config.layer_norm_eps,
        )?;
        let proj_norm = Some(VisionLayerNorm::new(
            vec![1.0_f32; merged],
            Some(vec![0.0_f32; merged]),
            config.layer_norm_eps,
        )?);
        let proj_fc1 = make_seeded_linear(merged, proj_hidden, &mut rng);
        let proj_fc2 = make_seeded_linear(proj_hidden, text_hidden, &mut rng);

        Self::new(
            config,
            Inkling2VisionWeights {
                patch_proj,
                posemb,
                blocks,
                post_norm,
                proj_norm,
                proj_fc1,
                proj_fc2,
            },
        )
    }

    /// Borrow the active [`Inkling2VisionConfig`].
    #[must_use]
    pub const fn config(&self) -> &Inkling2VisionConfig {
        &self.config
    }

    const fn patch_proj(&self) -> &Linear {
        &self.patch_proj
    }

    fn posemb(&self) -> &[f32] {
        &self.posemb
    }

    fn blocks(&self) -> &[VisionBlock] {
        &self.blocks
    }

    const fn post_norm(&self) -> &VisionLayerNorm {
        &self.post_norm
    }

    const fn proj_norm(&self) -> Option<&VisionLayerNorm> {
        self.proj_norm.as_ref()
    }

    const fn proj_fc1(&self) -> &Linear {
        &self.proj_fc1
    }

    const fn proj_fc2(&self) -> &Linear {
        &self.proj_fc2
    }

    /// Bilinearly interpolate the learned `[posemb_grid_size, posemb_grid_size, hidden_size]`
    /// 2D positional embeddings to `[grid_h, grid_w, hidden_size]`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `grid_h == 0` or `grid_w == 0`.
    pub fn interpolate_posemb_2d(&self, grid_h: usize, grid_w: usize) -> Result<Vec<f32>> {
        if grid_h == 0 || grid_w == 0 {
            return Err(Error::InvalidShape(format!(
                "Inkling2 2D posemb target grid must be non-zero, got ({grid_h}, {grid_w})"
            )));
        }
        let src_side = self.config.posemb_grid_size;
        let d = self.config.hidden_size;
        if grid_h == src_side && grid_w == src_side {
            return Ok(self.posemb.clone());
        }
        let mut out = vec![0.0_f32; grid_h.saturating_mul(grid_w).saturating_mul(d)];
        for dst_y in 0..grid_h {
            let (y0, y1, fy) = bilinear_coord(dst_y, grid_h, src_side);
            let wy0 = 1.0_f32 - fy;
            for dst_x in 0..grid_w {
                let (x0, x1, fx) = bilinear_coord(dst_x, grid_w, src_side);
                let wx0 = 1.0_f32 - fx;
                let w00 = wy0 * wx0;
                let w01 = wy0 * fx;
                let w10 = fy * wx0;
                let w11 = fy * fx;

                let r00 = (y0.saturating_mul(src_side).saturating_add(x0)).saturating_mul(d);
                let r01 = (y0.saturating_mul(src_side).saturating_add(x1)).saturating_mul(d);
                let r10 = (y1.saturating_mul(src_side).saturating_add(x0)).saturating_mul(d);
                let r11 = (y1.saturating_mul(src_side).saturating_add(x1)).saturating_mul(d);
                let dst_off =
                    (dst_y.saturating_mul(grid_w).saturating_add(dst_x)).saturating_mul(d);

                let (Some(s00), Some(s01), Some(s10), Some(s11), Some(dst_row)) = (
                    self.posemb.get(r00..r00.saturating_add(d)),
                    self.posemb.get(r01..r01.saturating_add(d)),
                    self.posemb.get(r10..r10.saturating_add(d)),
                    self.posemb.get(r11..r11.saturating_add(d)),
                    out.get_mut(dst_off..dst_off.saturating_add(d)),
                ) else {
                    return Err(Error::InvalidShape(
                        "Inkling2 2D posemb interpolation slice out of bounds".to_owned(),
                    ));
                };
                for c in 0..d {
                    if let (Some(&v00), Some(&v01), Some(&v10), Some(&v11), Some(slot)) = (
                        s00.get(c),
                        s01.get(c),
                        s10.get(c),
                        s11.get(c),
                        dst_row.get_mut(c),
                    ) {
                        *slot = w00.mul_add(v00, w01.mul_add(v01, w10.mul_add(v10, w11 * v11)));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Extract normalized spatiotemporal patches `[grid_h * grid_w, patch_dim]` from interleaved RGB8 pixels.
    ///
    /// Automatically snaps non-aligned dimensions up to the nearest valid multiple of
    /// `native_patch_size * adapter_merge_size` using bilinear resizing via the `image` crate.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `width == 0`, `height == 0`, or `rgb.len() != width * height * 3`.
    pub fn extract_patches_from_rgb_u8(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let channels = self.config.in_channels;
        if width == 0
            || height == 0
            || rgb.len() != width.saturating_mul(height).saturating_mul(channels)
        {
            return Err(Error::InvalidShape(format!(
                "RGB buffer len {} does not match {width}x{height}x{channels}",
                rgb.len()
            )));
        }
        let unit = self
            .config
            .native_patch_size
            .saturating_mul(self.config.adapter_merge_size);
        let target_w = snap_to_multiple_min(width, unit);
        let target_h = snap_to_multiple_min(height, unit);

        let snapped_buf: Vec<u8> = if target_w == width && target_h == height {
            rgb.to_vec()
        } else {
            let src_w = u32::try_from(width)
                .map_err(|err| Error::InvalidShape(format!("Image width overflow: {err}")))?;
            let src_h = u32::try_from(height)
                .map_err(|err| Error::InvalidShape(format!("Image height overflow: {err}")))?;
            let dst_w = u32::try_from(target_w)
                .map_err(|err| Error::InvalidShape(format!("Target width overflow: {err}")))?;
            let dst_h = u32::try_from(target_h)
                .map_err(|err| Error::InvalidShape(format!("Target height overflow: {err}")))?;
            let img = RgbImage::from_raw(src_w, src_h, rgb.to_vec()).ok_or_else(|| {
                Error::InvalidShape("Failed to construct RgbImage for patch extraction".to_owned())
            })?;
            image::imageops::resize(&img, dst_w, dst_h, FilterType::Triangle).into_raw()
        };

        let patch = self.config.native_patch_size;
        let temporal = self.config.temporal_patch_size;
        let grid_h = target_h.div_euclid(patch);
        let grid_w = target_w.div_euclid(patch);
        let patch_dim = self.config.patch_dim();
        let mut patches =
            Vec::with_capacity(grid_h.saturating_mul(grid_w).saturating_mul(patch_dim));

        for gh in 0..grid_h {
            for gw in 0..grid_w {
                for ch in 0..channels {
                    let mean = RGB_NORMALIZE_MEAN.get(ch).copied().unwrap_or(HALF_UNIT);
                    let inv_std = RGB_NORMALIZE_INV_STD.get(ch).copied().unwrap_or(2.0);
                    for _t in 0..temporal {
                        for py in 0..patch {
                            let y = gh.saturating_mul(patch).saturating_add(py);
                            for px in 0..patch {
                                let x = gw.saturating_mul(patch).saturating_add(px);
                                let idx = (y.saturating_mul(target_w).saturating_add(x))
                                    .saturating_mul(channels)
                                    .saturating_add(ch);
                                let byte = snapped_buf.get(idx).copied().ok_or_else(|| {
                                    Error::InvalidShape(format!(
                                        "Patch pixel index {idx} out of bounds for len {}",
                                        snapped_buf.len()
                                    ))
                                })?;
                                patches.push(((f32::from(byte) / U8_MAX_F32) - mean) * inv_std);
                            }
                        }
                    }
                }
            }
        }
        Ok((patches, grid_h, grid_w))
    }

    /// Encode pre-extracted patches `[grid_h * grid_w, patch_dim]` into visual embeddings
    /// `[num_visual_tokens, text_hidden_size]`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if grid dimensions are not positive multiples of
    /// `adapter_merge_size` or patch buffer length mismatches.
    pub fn encode_patches(
        &self,
        patches: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Inkling2EncodedImage> {
        let merge = self.config.adapter_merge_size;
        if grid_h == 0
            || grid_w == 0
            || !grid_h.is_multiple_of(merge)
            || !grid_w.is_multiple_of(merge)
        {
            return Err(Error::InvalidShape(format!(
                "Inkling2 patch grid ({grid_h}, {grid_w}) must be positive multiples of adapter_merge_size ({merge})"
            )));
        }
        let num_patches = grid_h.saturating_mul(grid_w);
        let patch_dim = self.config.patch_dim();
        if patches.len() != num_patches.saturating_mul(patch_dim) {
            return Err(Error::InvalidShape(format!(
                "Inkling2 patches len {} != expected {}",
                patches.len(),
                num_patches.saturating_mul(patch_dim)
            )));
        }

        let d = self.config.hidden_size;
        let mut hidden = vec![0.0_f32; num_patches.saturating_mul(d)];
        linear_forward_rows(&self.patch_proj, patches, &mut hidden, num_patches)?;

        let interp_posemb = self.interpolate_posemb_2d(grid_h, grid_w)?;
        for (dst, &pe) in hidden.iter_mut().zip(interp_posemb.iter()) {
            *dst += pe;
        }

        let zero_coords = vec![[0u32, 0u32]; num_patches];
        for block in &self.blocks {
            block.forward_cpu(&mut hidden, &zero_coords)?;
        }

        let mut normed = vec![0.0_f32; hidden.len()];
        self.post_norm
            .forward_cpu(&hidden, &mut normed, num_patches, d)?;

        let (merged_h, merged_w) = (grid_h.div_euclid(merge), grid_w.div_euclid(merge));
        let num_visual_tokens = merged_h.saturating_mul(merged_w);
        let merged_dim = self.config.merged_dim();
        let mut merged = vec![0.0_f32; num_visual_tokens.saturating_mul(merged_dim)];
        let mut dst_slot = 0usize;
        for bh in 0..merged_h {
            for bw in 0..merged_w {
                for sh in 0..merge {
                    for sw in 0..merge {
                        let src_patch = (bh.saturating_mul(merge).saturating_add(sh))
                            .saturating_mul(grid_w)
                            .saturating_add(bw.saturating_mul(merge).saturating_add(sw));
                        let src_off = src_patch.saturating_mul(d);
                        let dst_off = dst_slot.saturating_mul(d);
                        let (Some(src), Some(dst)) = (
                            normed.get(src_off..src_off.saturating_add(d)),
                            merged.get_mut(dst_off..dst_off.saturating_add(d)),
                        ) else {
                            return Err(Error::InvalidShape(
                                "Inkling2 spatial merge slice out of bounds".to_owned(),
                            ));
                        };
                        dst.copy_from_slice(src);
                        dst_slot = dst_slot.saturating_add(1);
                    }
                }
            }
        }

        let proj_in = if let Some(ref pn) = self.proj_norm {
            let mut pn_out = vec![0.0_f32; merged.len()];
            pn.forward_cpu(&merged, &mut pn_out, num_visual_tokens, merged_dim)?;
            pn_out
        } else {
            merged
        };

        let proj_hidden = self.config.projection_hidden_dim;
        let mut mid = vec![0.0_f32; num_visual_tokens.saturating_mul(proj_hidden)];
        linear_forward_rows(&self.proj_fc1, &proj_in, &mut mid, num_visual_tokens)?;
        apply_projector_activation(&mut mid, self.config.act_fn);

        let text_hidden = self.config.text_hidden_size;
        let mut embeddings = vec![0.0_f32; num_visual_tokens.saturating_mul(text_hidden)];
        linear_forward_rows(&self.proj_fc2, &mid, &mut embeddings, num_visual_tokens)?;

        Ok(Inkling2EncodedImage {
            embeddings,
            num_visual_tokens,
            grid_h,
            grid_w,
            text_hidden_size: text_hidden,
        })
    }

    /// Encode raw interleaved RGB8 pixel bytes into visual token embeddings.
    ///
    /// # Errors
    /// Returns [`Error`] if pixel dimensions are invalid or encoding fails.
    pub fn encode_rgb_u8(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Inkling2EncodedImage> {
        let (patches, grid_h, grid_w) = self.extract_patches_from_rgb_u8(rgb, width, height)?;
        self.encode_patches(&patches, grid_h, grid_w)
    }

    /// Decode an encoded image container (`PNG`/`JPEG`/`WebP`/`GIF`/`BMP`) with bounded decompression
    /// limits via [`decode_rgb8_bounded`] and encode into `[num_visual_tokens, text_hidden_size]`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if container decoding fails or exceeds decode limits, or
    /// [`Error::InvalidShape`] on dimension mismatch.
    pub fn encode_image_bytes(&self, image_bytes: &[u8]) -> Result<Inkling2EncodedImage> {
        let rgb_img = decode_rgb8_bounded(image_bytes)?;
        let width = usize::try_from(rgb_img.width())
            .map_err(|err| Error::InvalidShape(format!("Decoded image width overflow: {err}")))?;
        let height = usize::try_from(rgb_img.height())
            .map_err(|err| Error::InvalidShape(format!("Decoded image height overflow: {err}")))?;
        self.encode_rgb_u8(rgb_img.as_raw(), width, height)
    }
}
