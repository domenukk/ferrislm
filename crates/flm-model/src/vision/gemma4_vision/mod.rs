//! Authentic `Gemma-4` Clipped Vision Transformer encoder (`Gemma4VisionModel` +
//! `Gemma4MultimodalEmbedder` from `transformers/models/gemma4/modeling_gemma4.py`).
//!
//! Executes the exact Gemma-4 visual forward pass:
//! 1. Bounded image container decoding (`4096x4096`, `64 MiB` `image::Limits`), aspect-ratio
//!    preserving bicubic resizing to multiples of `pooling_kernel_size * patch_size`, pixel
//!    rescaling `2 * (x / 255 - 0.5)`, and HWC patch extraction.
//! 2. `Gemma4VisionPatchEmbedder` (`input_proj` + learned 2D `(x, y)` `position_embedding_table`).
//! 3. `Gemma4VisionEncoderLayer` stack with `Gemma4ClippableLinear` input/output clamping,
//!    per-head `q_norm` + `k_norm` + scale-free `v_norm`, 2D axial `RoPE` (`theta = 100.0`,
//!    `[0..head_dim/2)` rotated by `x`, `[head_dim/2..head_dim)` rotated by `y`), unit attention
//!    scaling (`scaling = 1.0`), sandwich `RMSNorm`s, and `gelu_pytorch_tanh` `GeGLU` MLP.
//! 4. `Gemma4VisionPooler` (`k x k` average pooling + `sqrt(hidden_size)` scaling + optional
//!    standardization) and `Gemma4MultimodalEmbedder` (scale-free `RMSNorm` + `embed_vision`
//!    projection directly into Gemma-4's scaled text embedding space).

#![forbid(unsafe_code)]

pub mod loader;

use flm_common::{Error, Result};
use flm_ops::kernels::elementwise::vec_dot_f32_cpu;
use image::{RgbImage, imageops::FilterType};

use super::{
    image_gen::decode_rgb8_bounded,
    native_ops::{
        ClippedLinear, apply_rope_neox_slice, gelu_pytorch_tanh_f32, linear_rows_simd,
        rescale_u8_neg1_pos1, rmsnorm_rows_f32, rmsnorm_slice_inplace, softmax_inplace_f32,
        usize_to_f32_clamped, usize_to_f64_clamped,
    },
};
use crate::modules::Linear;

/// Default `Gemma-4` vision `RMSNorm` epsilon (`1e-6`).
pub const GEMMA4_VISION_DEFAULT_RMS_EPS: f32 = 1e-6;
/// Default `Gemma-4` vision 2D axial `RoPE` base frequency (`100.0`).
pub const GEMMA4_VISION_DEFAULT_ROPE_THETA: f32 = 100.0;
/// Default `Gemma-4` vision soft-token budget (`280`).
pub const GEMMA4_VISION_DEFAULT_SOFT_TOKENS: usize = 280;
/// Default `Gemma-4` spatial pooling kernel size (`3`).
pub const GEMMA4_VISION_DEFAULT_POOLING_KERNEL: usize = 3;

const RGB_CHANNELS: usize = 3;

/// Strongly-typed configuration for [`Gemma4VisionEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4VisionConfig {
    /// Spatial patch side length in pixels (`16`).
    pub patch_size: usize,
    /// Spatial pooling kernel size (`3`).
    pub pooling_kernel_size: usize,
    /// Vision transformer hidden dimension (`768`).
    pub hidden_size: usize,
    /// Vision `GeGLU` MLP intermediate dimension (`3072`).
    pub intermediate_size: usize,
    /// Number of transformer layers (`16`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`12`).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (`12`).
    pub num_key_value_heads: usize,
    /// Dimension per attention head (`64`).
    pub head_dim: usize,
    /// Length per axis of `position_embedding_table` (`10240`).
    pub position_embedding_size: usize,
    /// Target language model hidden dimension (`1536` for E2B, `2560` for E4B).
    pub text_hidden_size: usize,
    /// Default soft-token output budget (`280`).
    pub default_output_length: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// 2D axial `RoPE` base frequency (`100.0`).
    pub rope_theta: f32,
    /// Whether `Gemma4ClippableLinear` input/output clamping is enabled (`true`).
    pub use_clipped_linears: bool,
    /// Whether post-pooler `(x - std_bias) * std_scale` standardization is enabled.
    pub standardize: bool,
}

impl Gemma4VisionConfig {
    /// Validate structural dimensions and hyperparameters.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any dimension is zero, non-divisible, or non-finite.
    pub fn validate(&self) -> Result<()> {
        if self.patch_size == 0
            || self.pooling_kernel_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.position_embedding_size == 0
            || self.text_hidden_size == 0
        {
            return Err(Error::Config(format!(
                "Invalid Gemma4VisionConfig dimensions: {self:?}"
            )));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(Error::Config(format!(
                "Gemma4VisionConfig num_attention_heads {} not divisible by num_key_value_heads {}",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if !self.head_dim.is_multiple_of(4) {
            return Err(Error::Config(format!(
                "Gemma4VisionConfig head_dim {} must be divisible by 4 for 2D axial RoPE",
                self.head_dim
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0_f32 {
            return Err(Error::Config(format!(
                "Invalid Gemma4VisionConfig rms_norm_eps: {}",
                self.rms_norm_eps
            )));
        }
        Ok(())
    }

    /// Flattened RGB patch input dimension (`3 * patch_size^2`).
    #[must_use]
    pub const fn patch_dim(&self) -> usize {
        RGB_CHANNELS
            .saturating_mul(self.patch_size)
            .saturating_mul(self.patch_size)
    }

    /// Pixel alignment unit along each spatial axis (`pooling_kernel_size * patch_size`).
    #[must_use]
    pub const fn side_mult(&self) -> usize {
        self.pooling_kernel_size.saturating_mul(self.patch_size)
    }
}

/// Single `Gemma4VisionEncoderLayer` with clipped linears, sandwich `RMSNorm`s, QK-norm, and `GeGLU`.
#[derive(Debug, Clone)]
pub struct Gemma4VisionLayer {
    /// Pre-attention `RMSNorm` weight `[hidden_size]`.
    pub input_layernorm: Vec<f32>,
    /// Post-attention `RMSNorm` weight `[hidden_size]`.
    pub post_attention_layernorm: Vec<f32>,
    /// Pre-FFN `RMSNorm` weight `[hidden_size]`.
    pub pre_feedforward_layernorm: Vec<f32>,
    /// Post-FFN `RMSNorm` weight `[hidden_size]`.
    pub post_feedforward_layernorm: Vec<f32>,
    /// Query projection `[hidden_size -> num_heads * head_dim]`.
    pub q_proj: ClippedLinear,
    /// Key projection `[hidden_size -> num_kv_heads * head_dim]`.
    pub k_proj: ClippedLinear,
    /// Value projection `[hidden_size -> num_kv_heads * head_dim]`.
    pub v_proj: ClippedLinear,
    /// Output projection `[num_heads * head_dim -> hidden_size]`.
    pub o_proj: ClippedLinear,
    /// Per-head query `RMSNorm` weight `[head_dim]`.
    pub q_norm: Vec<f32>,
    /// Per-head key `RMSNorm` weight `[head_dim]`.
    pub k_norm: Vec<f32>,
    /// `GeGLU` gate projection `[hidden_size -> intermediate_size]`.
    pub gate_proj: ClippedLinear,
    /// `GeGLU` up projection `[hidden_size -> intermediate_size]`.
    pub up_proj: ClippedLinear,
    /// `GeGLU` down projection `[intermediate_size -> hidden_size]`.
    pub down_proj: ClippedLinear,
}

/// Encoded Gemma-4 visual soft tokens and grid dimensions.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4EncodedImage {
    /// Row-major soft token embeddings `[num_tokens, text_hidden_size]`.
    pub embeddings: Vec<f32>,
    /// Number of emitted pooled soft tokens (`soft_h * soft_w`).
    pub num_tokens: usize,
    /// Pooled soft-token grid height.
    pub soft_h: usize,
    /// Pooled soft-token grid width.
    pub soft_w: usize,
    /// Pre-pool patch grid height.
    pub grid_h: usize,
    /// Pre-pool patch grid width.
    pub grid_w: usize,
    /// Language model embedding dimension (`text_hidden_size`).
    pub text_hidden_size: usize,
}

/// Weight bundle for [`Gemma4VisionEncoder::new`].
#[derive(Debug, Clone)]
pub struct Gemma4VisionWeights {
    /// Patch projection `[patch_dim -> hidden_size]` (no bias).
    pub input_proj: Linear,
    /// 2D positional embedding table `[2 * position_embedding_size * hidden_size]` (`[x_table, y_table]`).
    pub position_embedding_table: Vec<f32>,
    /// Encoder layers (`num_hidden_layers`).
    pub layers: Vec<Gemma4VisionLayer>,
    /// Optional standardization bias `[hidden_size]`.
    pub std_bias: Option<Vec<f32>>,
    /// Optional standardization scale `[hidden_size]`.
    pub std_scale: Option<Vec<f32>>,
    /// Multimodal projection `embed_vision.embedding_projection` `[hidden_size -> text_hidden_size]`.
    pub embed_vision_proj: Linear,
}

/// Authentic pure-Rust `Gemma-4` Clipped Vision Encoder + Pooler + `Gemma4MultimodalEmbedder`.
#[derive(Debug, Clone)]
pub struct Gemma4VisionEncoder {
    config: Gemma4VisionConfig,
    input_proj: Linear,
    position_embedding_table: Vec<f32>,
    layers: Vec<Gemma4VisionLayer>,
    std_bias: Option<Vec<f32>>,
    std_scale: Option<Vec<f32>>,
    embed_vision_proj: Linear,
}

impl Gemma4VisionEncoder {
    /// Construct a validated [`Gemma4VisionEncoder`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::InvalidShape`] if any tensor shape mismatches `config`.
    pub fn new(config: Gemma4VisionConfig, weights: Gemma4VisionWeights) -> Result<Self> {
        config.validate()?;
        let patch_dim = config.patch_dim();
        let d = config.hidden_size;
        if weights.input_proj.in_features != patch_dim || weights.input_proj.out_features != d {
            return Err(Error::InvalidShape(format!(
                "Gemma4Vision input_proj ({}, {}) != expected ({d}, {patch_dim})",
                weights.input_proj.out_features, weights.input_proj.in_features
            )));
        }
        let expected_pos = 2_usize
            .saturating_mul(config.position_embedding_size)
            .saturating_mul(d);
        if weights.position_embedding_table.len() != expected_pos {
            return Err(Error::InvalidShape(format!(
                "Gemma4Vision position_embedding_table len {} != expected {expected_pos}",
                weights.position_embedding_table.len()
            )));
        }
        if weights.layers.len() != config.num_hidden_layers {
            return Err(Error::InvalidShape(format!(
                "Gemma4Vision layers len {} != num_hidden_layers {}",
                weights.layers.len(),
                config.num_hidden_layers
            )));
        }
        if weights.embed_vision_proj.in_features != d
            || weights.embed_vision_proj.out_features != config.text_hidden_size
        {
            return Err(Error::InvalidShape(format!(
                "Gemma4Vision embed_vision_proj ({}, {}) != expected ({}, {d})",
                weights.embed_vision_proj.out_features,
                weights.embed_vision_proj.in_features,
                config.text_hidden_size
            )));
        }
        Ok(Self {
            config,
            input_proj: weights.input_proj,
            position_embedding_table: weights.position_embedding_table,
            layers: weights.layers,
            std_bias: weights.std_bias,
            std_scale: weights.std_scale,
            embed_vision_proj: weights.embed_vision_proj,
        })
    }

    /// Borrow the active [`Gemma4VisionConfig`].
    #[must_use]
    pub const fn config(&self) -> &Gemma4VisionConfig {
        &self.config
    }

    /// Compute aspect-ratio-preserving pixel dimensions `(target_h, target_w)` divisible by
    /// `pooling_kernel_size * patch_size` fitting within `max_soft_tokens`, matching
    /// `image_processing_gemma4.py::get_aspect_ratio_preserving_size`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `height == 0` or `width == 0`.
    pub fn aspect_preserving_size(
        &self,
        height: usize,
        width: usize,
        max_soft_tokens: usize,
    ) -> Result<(usize, usize)> {
        if height == 0 || width == 0 {
            return Err(Error::InvalidShape(format!(
                "Gemma4Vision image dimensions must be non-zero, got {width}x{height}"
            )));
        }
        let k = self.config.pooling_kernel_size;
        let p = self.config.patch_size;
        let side_mult = self.config.side_mult();
        let max_patches = max_soft_tokens.max(1).saturating_mul(k).saturating_mul(k);
        let target_px =
            usize_to_f64_clamped(max_patches) * usize_to_f64_clamped(p.saturating_mul(p));
        let total_px = usize_to_f64_clamped(height) * usize_to_f64_clamped(width);
        let factor = (target_px / total_px.max(1.0)).sqrt();
        let side_mult_f = usize_to_f64_clamped(side_mult);
        let h_steps = ((factor * usize_to_f64_clamped(height)) / side_mult_f).floor();
        let w_steps = ((factor * usize_to_f64_clamped(width)) / side_mult_f).floor();
        let mut target_h = f64_to_step_multiple(h_steps, side_mult);
        let mut target_w = f64_to_step_multiple(w_steps, side_mult);
        let max_side = max_soft_tokens.max(1).saturating_mul(side_mult);
        if target_h == 0 && target_w == 0 {
            target_h = side_mult;
            target_w = side_mult;
        } else if target_h == 0 {
            target_h = side_mult;
            let ratio_w = width.div_euclid(height.max(1)).max(1);
            target_w = ratio_w.saturating_mul(side_mult).min(max_side);
        } else if target_w == 0 {
            target_w = side_mult;
            let ratio_h = height.div_euclid(width.max(1)).max(1);
            target_h = ratio_h.saturating_mul(side_mult).min(max_side);
        }
        Ok((target_h.max(side_mult), target_w.max(side_mult)))
    }

    /// Decode raw image bytes (PNG/JPEG/WebP/GIF/BMP/PNM) enforcing bounded `image::Limits`
    /// (`4096x4096`, `64 MiB`) and encode into Gemma-4 soft visual tokens.
    ///
    /// When `hint_soft_h > 0 && hint_soft_w > 0`, resizes to `(hint_soft_h * 48, hint_soft_w * 48)`
    /// yielding exactly `hint_soft_h * hint_soft_w` soft tokens. When either hint is `0`, uses
    /// [`Self::aspect_preserving_size`] with `config.default_output_length`.
    ///
    /// # Errors
    /// Returns [`Error`] on corrupt/oversized images or shape mismatches.
    pub fn encode_image_bytes(
        &self,
        raw_bytes: &[u8],
        hint_soft_h: usize,
        hint_soft_w: usize,
    ) -> Result<Gemma4EncodedImage> {
        let img = decode_rgb8_bounded(raw_bytes)?;
        let src_w = usize::try_from(img.width())
            .map_err(|err| Error::InvalidShape(format!("Image width overflow: {err}")))?;
        let src_h = usize::try_from(img.height())
            .map_err(|err| Error::InvalidShape(format!("Image height overflow: {err}")))?;
        let side_mult = self.config.side_mult();
        let (target_h, target_w) = if hint_soft_h > 0 && hint_soft_w > 0 {
            (
                hint_soft_h.saturating_mul(side_mult),
                hint_soft_w.saturating_mul(side_mult),
            )
        } else {
            self.aspect_preserving_size(src_h, src_w, self.config.default_output_length)?
        };
        let resized: RgbImage = if src_w == target_w && src_h == target_h {
            img
        } else {
            let dst_w = u32::try_from(target_w)
                .map_err(|err| Error::InvalidShape(format!("Target width overflow: {err}")))?;
            let dst_h = u32::try_from(target_h)
                .map_err(|err| Error::InvalidShape(format!("Target height overflow: {err}")))?;
            image::imageops::resize(&img, dst_w, dst_h, FilterType::CatmullRom)
        };
        self.encode_aligned_rgb_u8(resized.as_raw(), target_w, target_h)
    }

    /// Encode an already-aligned RGB8 buffer (`width` and `height` divisible by `pooling_kernel_size * patch_size`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions are unaligned or buffer size mismatches.
    pub fn encode_aligned_rgb_u8(
        &self,
        rgb_u8: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Gemma4EncodedImage> {
        let side_mult = self.config.side_mult();
        if width == 0
            || height == 0
            || !width.is_multiple_of(side_mult)
            || !height.is_multiple_of(side_mult)
        {
            return Err(Error::InvalidShape(format!(
                "Gemma4Vision aligned image {width}x{height} must be positive multiples of {side_mult}"
            )));
        }
        let expected_bytes = width.saturating_mul(height).saturating_mul(RGB_CHANNELS);
        if rgb_u8.len() != expected_bytes {
            return Err(Error::InvalidShape(format!(
                "RGB8 buffer len {} != expected {expected_bytes}",
                rgb_u8.len()
            )));
        }

        let p = self.config.patch_size;
        let k = self.config.pooling_kernel_size;
        let grid_h = height.div_euclid(p);
        let grid_w = width.div_euclid(p);
        let soft_h = grid_h.div_euclid(k);
        let soft_w = grid_w.div_euclid(k);
        let num_patches = grid_h.saturating_mul(grid_w);
        let patch_dim = self.config.patch_dim();

        // Extract HWC patches in row-major `(gy, gx)` order with `2 * (u8/255 - 0.5)` rescaling.
        let mut patches = Vec::with_capacity(num_patches.saturating_mul(patch_dim));
        let mut positions = Vec::with_capacity(num_patches);
        for gy in 0..grid_h {
            for gx in 0..grid_w {
                positions.push((gx, gy));
                for py in 0..p {
                    let y = gy.saturating_mul(p).saturating_add(py);
                    let row_start = y
                        .saturating_mul(width)
                        .saturating_add(gx.saturating_mul(p))
                        .saturating_mul(RGB_CHANNELS);
                    let row_len = p.saturating_mul(RGB_CHANNELS);
                    let row_bytes = rgb_u8
                        .get(row_start..row_start.saturating_add(row_len))
                        .ok_or_else(|| Error::InvalidShape("RGB8 patch row OOB".to_owned()))?;
                    for &byte in row_bytes {
                        patches.push(rescale_u8_neg1_pos1(byte));
                    }
                }
            }
        }

        let d = self.config.hidden_size;
        let mut hidden = vec![0.0_f32; num_patches.saturating_mul(d)];
        linear_rows_simd(&self.input_proj, &patches, num_patches, &mut hidden)?;
        self.add_2d_position_embeddings(&mut hidden, &positions)?;

        let (rope_cos, rope_sin) = self.build_axial_rope(&positions);
        let mut scratch = Gemma4VisionScratch::new(
            num_patches,
            d,
            self.config
                .num_attention_heads
                .saturating_mul(self.config.head_dim),
            self.config
                .num_key_value_heads
                .saturating_mul(self.config.head_dim),
            self.config.intermediate_size,
        );
        for layer in &self.layers {
            self.run_layer(
                layer,
                &mut hidden,
                num_patches,
                &rope_cos,
                &rope_sin,
                &mut scratch,
            )?;
        }

        // Pooler: k x k average pooling + sqrt(hidden_size) scaling + optional standardization
        let pooled = self.pool_and_standardize(&hidden, grid_h, grid_w)?;
        let num_tokens = soft_h.saturating_mul(soft_w);

        // Gemma4MultimodalEmbedder: scale-free RMSNorm -> embed_vision.embedding_projection
        let mut normed_pooled = vec![0.0_f32; num_tokens.saturating_mul(d)];
        rmsnorm_rows_f32(
            &pooled,
            None,
            self.config.rms_norm_eps,
            num_tokens,
            d,
            &mut normed_pooled,
        )?;
        let mut embeddings = vec![0.0_f32; num_tokens.saturating_mul(self.config.text_hidden_size)];
        linear_rows_simd(
            &self.embed_vision_proj,
            &normed_pooled,
            num_tokens,
            &mut embeddings,
        )?;

        Ok(Gemma4EncodedImage {
            embeddings,
            num_tokens,
            soft_h,
            soft_w,
            grid_h,
            grid_w,
            text_hidden_size: self.config.text_hidden_size,
        })
    }

    fn add_2d_position_embeddings(
        &self,
        hidden: &mut [f32],
        positions: &[(usize, usize)],
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let pos_size = self.config.position_embedding_size;
        let y_table_off = pos_size.saturating_mul(d);
        for (p_idx, &(gx, gy)) in positions.iter().enumerate() {
            if gx >= pos_size || gy >= pos_size {
                return Err(Error::InvalidShape(format!(
                    "Gemma4Vision patch coordinate ({gx}, {gy}) >= position_embedding_size {pos_size}"
                )));
            }
            let x_off = gx.saturating_mul(d);
            let y_off = y_table_off.saturating_add(gy.saturating_mul(d));
            let dst_off = p_idx.saturating_mul(d);
            let (Some(x_emb), Some(y_emb), Some(dst)) = (
                self.position_embedding_table
                    .get(x_off..x_off.saturating_add(d)),
                self.position_embedding_table
                    .get(y_off..y_off.saturating_add(d)),
                hidden.get_mut(dst_off..dst_off.saturating_add(d)),
            ) else {
                return Err(Error::InvalidShape(
                    "Gemma4Vision pos_embed table slice OOB".to_owned(),
                ));
            };
            for ((slot, &xv), &yv) in dst.iter_mut().zip(x_emb.iter()).zip(y_emb.iter()) {
                *slot += xv + yv;
            }
        }
        Ok(())
    }

    /// Build axial 2D RoPE `[num_patches, 2, head_dim / 4]` (`x` then `y`) matching
    /// `Gemma4VisionRotaryEmbedding` + `apply_multidimensional_rope`.
    fn build_axial_rope(&self, positions: &[(usize, usize)]) -> (Vec<f32>, Vec<f32>) {
        let spatial_dim = self.config.head_dim.div_euclid(2);
        let quarter_dim = spatial_dim.div_euclid(2);
        let spatial_dim_f = usize_to_f32_clamped(spatial_dim);
        let inv_freq: Vec<f32> = (0..quarter_dim)
            .map(|i| {
                let exp = usize_to_f32_clamped(i.saturating_mul(2)) / spatial_dim_f;
                1.0_f32 / self.config.rope_theta.powf(exp)
            })
            .collect();
        let stride = quarter_dim.saturating_mul(2);
        let mut cos_tbl = Vec::with_capacity(positions.len().saturating_mul(stride));
        let mut sin_tbl = Vec::with_capacity(positions.len().saturating_mul(stride));
        for &(gx, gy) in positions {
            let x_f = usize_to_f32_clamped(gx);
            let y_f = usize_to_f32_clamped(gy);
            for &inv_f in &inv_freq {
                let ang = x_f * inv_f;
                cos_tbl.push(ang.cos());
                sin_tbl.push(ang.sin());
            }
            for &inv_f in &inv_freq {
                let ang = y_f * inv_f;
                cos_tbl.push(ang.cos());
                sin_tbl.push(ang.sin());
            }
        }
        (cos_tbl, sin_tbl)
    }

    fn run_layer(
        &self,
        layer: &Gemma4VisionLayer,
        hidden: &mut [f32],
        num_patches: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        scratch: &mut Gemma4VisionScratch,
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;

        // 1. Pre-attention RMSNorm + clipped attention + post-attention RMSNorm + residual
        rmsnorm_rows_f32(
            hidden,
            Some(&layer.input_layernorm),
            eps,
            num_patches,
            d,
            &mut scratch.norm_buf,
        )?;
        self.run_attention(layer, num_patches, rope_cos, rope_sin, scratch)?;
        layer
            .o_proj
            .forward_rows(&scratch.attn_out, num_patches, &mut scratch.proj_out)?;
        rmsnorm_rows_f32(
            &scratch.proj_out,
            Some(&layer.post_attention_layernorm),
            eps,
            num_patches,
            d,
            &mut scratch.norm_buf,
        )?;
        for (h_val, &a_val) in hidden.iter_mut().zip(scratch.norm_buf.iter()) {
            *h_val += a_val;
        }

        // 2. Pre-FFN RMSNorm + clipped GeGLU MLP + post-FFN RMSNorm + residual
        rmsnorm_rows_f32(
            hidden,
            Some(&layer.pre_feedforward_layernorm),
            eps,
            num_patches,
            d,
            &mut scratch.norm_buf,
        )?;
        layer
            .gate_proj
            .forward_rows(&scratch.norm_buf, num_patches, &mut scratch.mlp_gate)?;
        layer
            .up_proj
            .forward_rows(&scratch.norm_buf, num_patches, &mut scratch.mlp_up)?;
        for (g, &u) in scratch.mlp_gate.iter_mut().zip(scratch.mlp_up.iter()) {
            *g = gelu_pytorch_tanh_f32(*g) * u;
        }
        layer
            .down_proj
            .forward_rows(&scratch.mlp_gate, num_patches, &mut scratch.proj_out)?;
        rmsnorm_rows_f32(
            &scratch.proj_out,
            Some(&layer.post_feedforward_layernorm),
            eps,
            num_patches,
            d,
            &mut scratch.norm_buf,
        )?;
        for (h_val, &m_val) in hidden.iter_mut().zip(scratch.norm_buf.iter()) {
            *h_val += m_val;
        }
        Ok(())
    }

    fn run_attention(
        &self,
        layer: &Gemma4VisionLayer,
        num_patches: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        scratch: &mut Gemma4VisionScratch,
    ) -> Result<()> {
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let kv_group = n_heads.div_euclid(n_kv.max(1)).max(1);
        let head_dim = self.config.head_dim;
        let half_dim = head_dim.div_euclid(2);
        let quarter_dim = half_dim.div_euclid(2);
        let q_stride = n_heads.saturating_mul(head_dim);
        let kv_stride = n_kv.saturating_mul(head_dim);
        let eps = self.config.rms_norm_eps;

        layer
            .q_proj
            .forward_rows(&scratch.norm_buf, num_patches, &mut scratch.q)?;
        layer
            .k_proj
            .forward_rows(&scratch.norm_buf, num_patches, &mut scratch.k)?;
        layer
            .v_proj
            .forward_rows(&scratch.norm_buf, num_patches, &mut scratch.v)?;

        // Per-head q_norm, k_norm, scale-free v_norm, and 2D axial RoPE (x on [0..32), y on [32..64))
        for t in 0..num_patches {
            let rope_off = t.saturating_mul(half_dim);
            let (Some(cos_x), Some(sin_x), Some(cos_y), Some(sin_y)) = (
                rope_cos.get(rope_off..rope_off.saturating_add(quarter_dim)),
                rope_sin.get(rope_off..rope_off.saturating_add(quarter_dim)),
                rope_cos
                    .get(rope_off.saturating_add(quarter_dim)..rope_off.saturating_add(half_dim)),
                rope_sin
                    .get(rope_off.saturating_add(quarter_dim)..rope_off.saturating_add(half_dim)),
            ) else {
                return Err(Error::InvalidShape(
                    "Gemma4Vision RoPE slice OOB".to_owned(),
                ));
            };
            for h in 0..n_heads {
                let off = t
                    .saturating_mul(q_stride)
                    .saturating_add(h.saturating_mul(head_dim));
                if let Some(qh) = scratch.q.get_mut(off..off.saturating_add(head_dim)) {
                    rmsnorm_slice_inplace(qh, Some(&layer.q_norm), eps);
                    let (qx, qy) = qh.split_at_mut(half_dim);
                    apply_rope_neox_slice(qx, cos_x, sin_x);
                    apply_rope_neox_slice(qy, cos_y, sin_y);
                }
            }
            for kh_idx in 0..n_kv {
                let off = t
                    .saturating_mul(kv_stride)
                    .saturating_add(kh_idx.saturating_mul(head_dim));
                if let Some(kh) = scratch.k.get_mut(off..off.saturating_add(head_dim)) {
                    rmsnorm_slice_inplace(kh, Some(&layer.k_norm), eps);
                    let (kx, ky) = kh.split_at_mut(half_dim);
                    apply_rope_neox_slice(kx, cos_x, sin_x);
                    apply_rope_neox_slice(ky, cos_y, sin_y);
                }
                if let Some(vh) = scratch.v.get_mut(off..off.saturating_add(head_dim)) {
                    rmsnorm_slice_inplace(vh, None, eps);
                }
            }
        }

        // Bidirectional self-attention with scaling = 1.0 (per Gemma4VisionAttention)
        scratch.attn_out.fill(0.0_f32);
        for h in 0..n_heads {
            let kvh = h.div_euclid(kv_group);
            let qh_off = h.saturating_mul(head_dim);
            let kvh_off = kvh.saturating_mul(head_dim);
            for qi in 0..num_patches {
                let q_start = qi.saturating_mul(q_stride).saturating_add(qh_off);
                let q_vec = scratch
                    .q
                    .get(q_start..q_start.saturating_add(head_dim))
                    .ok_or_else(|| Error::InvalidShape("Gemma4Vision Q OOB".to_owned()))?;
                for (ki, score_slot) in scratch.scores.iter_mut().enumerate().take(num_patches) {
                    let k_start = ki.saturating_mul(kv_stride).saturating_add(kvh_off);
                    let k_vec = scratch
                        .k
                        .get(k_start..k_start.saturating_add(head_dim))
                        .ok_or_else(|| Error::InvalidShape("Gemma4Vision K OOB".to_owned()))?;
                    *score_slot = vec_dot_f32_cpu(q_vec, k_vec);
                }
                softmax_inplace_f32(
                    scratch
                        .scores
                        .get_mut(..num_patches)
                        .ok_or_else(|| Error::InvalidShape("Gemma4Vision scores OOB".to_owned()))?,
                );
                let out_start = qi.saturating_mul(q_stride).saturating_add(qh_off);
                let out_head = scratch
                    .attn_out
                    .get_mut(out_start..out_start.saturating_add(head_dim))
                    .ok_or_else(|| Error::InvalidShape("Gemma4Vision attn_out OOB".to_owned()))?;
                for (ki, &prob) in scratch.scores.iter().enumerate().take(num_patches) {
                    let v_start = ki.saturating_mul(kv_stride).saturating_add(kvh_off);
                    let v_vec = scratch
                        .v
                        .get(v_start..v_start.saturating_add(head_dim))
                        .ok_or_else(|| Error::InvalidShape("Gemma4Vision V OOB".to_owned()))?;
                    for (dst_elem, &v_val) in out_head.iter_mut().zip(v_vec.iter()) {
                        *dst_elem = prob.mul_add(v_val, *dst_elem);
                    }
                }
            }
        }
        Ok(())
    }

    fn pool_and_standardize(
        &self,
        hidden: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>> {
        let d = self.config.hidden_size;
        let k = self.config.pooling_kernel_size;
        let soft_h = grid_h.div_euclid(k);
        let soft_w = grid_w.div_euclid(k);
        let num_tokens = soft_h.saturating_mul(soft_w);
        let area = k.saturating_mul(k);
        let scale = usize_to_f32_clamped(d).sqrt() / usize_to_f32_clamped(area.max(1));
        let mut pooled = vec![0.0_f32; num_tokens.saturating_mul(d)];

        for sy in 0..soft_h {
            for sx in 0..soft_w {
                let dst_off = sy
                    .saturating_mul(soft_w)
                    .saturating_add(sx)
                    .saturating_mul(d);
                let dst_row = pooled
                    .get_mut(dst_off..dst_off.saturating_add(d))
                    .ok_or_else(|| Error::InvalidShape("Gemma4Vision pooled dst OOB".to_owned()))?;
                for ky in 0..k {
                    let py = sy.saturating_mul(k).saturating_add(ky);
                    for kx in 0..k {
                        let px = sx.saturating_mul(k).saturating_add(kx);
                        let src_off = py
                            .saturating_mul(grid_w)
                            .saturating_add(px)
                            .saturating_mul(d);
                        let src_row =
                            hidden
                                .get(src_off..src_off.saturating_add(d))
                                .ok_or_else(|| {
                                    Error::InvalidShape("Gemma4Vision pooled src OOB".to_owned())
                                })?;
                        for (acc, &val) in dst_row.iter_mut().zip(src_row.iter()) {
                            *acc = scale.mul_add(val, *acc);
                        }
                    }
                }
            }
        }

        if self.config.standardize
            && let (Some(bias), Some(std_s)) = (self.std_bias.as_deref(), self.std_scale.as_deref())
        {
            for row in pooled.chunks_exact_mut(d) {
                for ((val, &b), &s) in row.iter_mut().zip(bias.iter()).zip(std_s.iter()) {
                    *val = (*val - b) * s;
                }
            }
        }
        Ok(pooled)
    }
}

struct Gemma4VisionScratch {
    norm_buf: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    scores: Vec<f32>,
}

impl Gemma4VisionScratch {
    fn new(num_patches: usize, d: usize, q_stride: usize, kv_stride: usize, inter: usize) -> Self {
        Self {
            norm_buf: vec![0.0_f32; num_patches.saturating_mul(d)],
            q: vec![0.0_f32; num_patches.saturating_mul(q_stride)],
            k: vec![0.0_f32; num_patches.saturating_mul(kv_stride)],
            v: vec![0.0_f32; num_patches.saturating_mul(kv_stride)],
            attn_out: vec![0.0_f32; num_patches.saturating_mul(q_stride)],
            proj_out: vec![0.0_f32; num_patches.saturating_mul(d)],
            mlp_gate: vec![0.0_f32; num_patches.saturating_mul(inter)],
            mlp_up: vec![0.0_f32; num_patches.saturating_mul(inter)],
            scores: vec![0.0_f32; num_patches],
        }
    }
}

fn f64_to_step_multiple(steps_f: f64, step: usize) -> usize {
    if !steps_f.is_finite() || steps_f <= 0.0 {
        return 0;
    }
    let mut n = 0_usize;
    let limit = 256_usize;
    while n < limit && usize_to_f64_clamped(n.saturating_add(1)) <= steps_f {
        n = n.saturating_add(1);
    }
    n.saturating_mul(step)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use fast_rands::{Rand, RomuDuoJrRand};
    use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};

    use super::*;
    use crate::vision::native_ops::ClipBounds;

    fn seeded_vec(rng: &mut RomuDuoJrRand, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|_idx| {
                let [b0, b1, ..] = rng.next().to_le_bytes();
                let raw = u16::from_le_bytes([b0, b1]);
                ((f32::from(raw) / 65_535.0_f32) - 0.5_f32) * 2.0_f32 * scale
            })
            .collect()
    }

    fn seeded_clipped(
        rng: &mut RomuDuoJrRand,
        in_f: usize,
        out_f: usize,
        scale: f32,
        bounds: Option<ClipBounds>,
    ) -> ClippedLinear {
        let lin = Linear::new(in_f, out_f, seeded_vec(rng, in_f * out_f, scale), None);
        ClippedLinear::new(lin, bounds)
    }

    fn solid_png(rgb: [u8; 3], size: u32) -> Result<Vec<u8>> {
        let buf: Vec<u8> = std::iter::repeat_n(rgb, (size * size) as usize)
            .flatten()
            .collect();
        let mut out = Vec::new();
        PngEncoder::new(Cursor::new(&mut out))
            .write_image(&buf, size, size, ExtendedColorType::Rgb8)
            .map_err(|err| Error::Config(err.to_string()))?;
        Ok(out)
    }

    fn build_synthetic(seed: u64, lim: f32) -> Result<Gemma4VisionEncoder> {
        let mut rng = RomuDuoJrRand::with_seed(seed);
        let cfg = Gemma4VisionConfig {
            patch_size: 4,
            pooling_kernel_size: 3,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            head_dim: 4,
            position_embedding_size: 32,
            text_hidden_size: 24,
            default_output_length: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 100.0,
            use_clipped_linears: true,
            standardize: false,
        };
        let bounds = Some(ClipBounds {
            input_min: -lim,
            input_max: lim,
            output_min: -lim,
            output_max: lim,
        });
        let (d, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let layers = (0..cfg.num_hidden_layers)
            .map(|_i| Gemma4VisionLayer {
                input_layernorm: vec![1.0_f32; d],
                post_attention_layernorm: vec![1.0_f32; d],
                pre_feedforward_layernorm: vec![1.0_f32; d],
                post_feedforward_layernorm: vec![1.0_f32; d],
                q_proj: seeded_clipped(&mut rng, d, d, 0.4, bounds),
                k_proj: seeded_clipped(&mut rng, d, d, 0.4, bounds),
                v_proj: seeded_clipped(&mut rng, d, d, 0.4, bounds),
                o_proj: seeded_clipped(&mut rng, d, d, 0.4, bounds),
                q_norm: vec![1.0_f32; cfg.head_dim],
                k_norm: vec![1.0_f32; cfg.head_dim],
                gate_proj: seeded_clipped(&mut rng, d, inter, 0.4, bounds),
                up_proj: seeded_clipped(&mut rng, d, inter, 0.4, bounds),
                down_proj: seeded_clipped(&mut rng, inter, d, 0.4, bounds),
            })
            .collect();
        Gemma4VisionEncoder::new(
            cfg,
            Gemma4VisionWeights {
                input_proj: Linear::new(48, d, seeded_vec(&mut rng, 48 * d, 0.3), None),
                position_embedding_table: seeded_vec(&mut rng, 2 * 32 * d, 0.05),
                layers,
                std_bias: None,
                std_scale: None,
                embed_vision_proj: Linear::new(d, 24, seeded_vec(&mut rng, d * 24, 0.25), None),
            },
        )
    }

    #[test]
    fn test_l208_hermetic_gemma4_vision_clipped_bounds_and_color_discrimination() -> Result<()> {
        let enc_tight = build_synthetic(202, 0.05)?;
        let enc_wide = build_synthetic(202, 100.0)?;
        let red = solid_png([255, 0, 0], 24)?;
        let blue = solid_png([0, 0, 255], 24)?;
        let out_r = enc_wide.encode_image_bytes(&red, 2, 2)?;
        let out_b = enc_wide.encode_image_bytes(&blue, 2, 2)?;
        let out_t = enc_tight.encode_image_bytes(&red, 2, 2)?;
        assert_eq!((out_r.num_tokens, out_r.embeddings.len()), (4, 4 * 24));
        assert!(out_r.embeddings.iter().all(|v| v.is_finite()));
        let l2 = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y) * (x - y))
                .sum::<f32>()
                .sqrt()
        };
        assert!(l2(&out_r.embeddings, &out_b.embeddings) > 0.1);
        assert!(l2(&out_r.embeddings, &out_t.embeddings) > 1e-3);
        Ok(())
    }
}
