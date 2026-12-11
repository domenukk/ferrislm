//! Authentic `Qwen3-VL` / `Qwen3.5-VL` Vision Transformer encoder (`Qwen3_5VisionModel` &
//! `qwen3vl_merger` GGUF `mmproj`).
//!
//! Implements the exact upstream forward pass from `transformers/models/qwen3_5/modeling_qwen3_5.py`
//! and `llama.cpp/tools/mtmd/models/qwen3vl.cpp`:
//! 1. Bounded image container decoding (`4096x4096`, `64 MiB` `image::Limits`), smart dynamic
//!    aspect-preserving bicubic resizing to multiples of `patch_size * spatial_merge_size`, and
//!    channel normalization (`mean = std = [0.5, 0.5, 0.5]`).
//! 2. Spatiotemporal `Conv3d` patch projection in `2x2` spatial-merge-block patch order.
//! 3. Exact 2D `align_corners = true` bilinear interpolation of learned `[side, side, hidden_size]`
//!    positional embeddings in `2x2` merge-block order.
//! 4. Exact 2D axial Vision `RoPE` (`theta = 10_000`, `[h_freq, w_freq, h_freq, w_freq]` with
//!    `rotate_half`), `LayerNorm(eps = 1e-6)` with weight & bias, fused QKV full bidirectional
//!    multi-head attention, and `gelu_pytorch_tanh` MLP.
//! 5. Post-`LayerNorm` `2x2` spatial merge (`linear_fc1 -> GELU -> linear_fc2`) plus optional
//!    `DeepStack` intermediate visual feature mergers.

#![forbid(unsafe_code)]

pub mod loader;

use flm_common::{Error, Result};
use flm_ops::kernels::elementwise::vec_dot_f32_cpu;
use image::{RgbImage, imageops::FilterType};

use super::{
    image_gen::decode_rgb8_bounded,
    native_ops::{
        apply_rope_neox_slice, bilinear_align_corners_taps, gelu_erf_f32, gelu_pytorch_tanh_f32,
        layernorm_rows_f32, linear_rows_simd, normalize_u8_channel, softmax_inplace_f32,
        usize_to_f32_clamped,
    },
};
use crate::modules::Linear;

/// Default `Qwen3.5-VL` vision `LayerNorm` epsilon (`1e-6`).
pub const QWEN3_VL_DEFAULT_LN_EPS: f32 = 1e-6;
/// Default `Qwen3.5-VL` vision 2D `RoPE` base frequency (`10,000.0`).
pub const QWEN3_VL_VISION_ROPE_THETA: f32 = 10_000.0;
/// Default minimum dynamic pixel area (`256 x 256 = 65,536` pixels = `64` merged tokens).
pub const QWEN3_VL_DEFAULT_MIN_PIXELS: usize = 65_536;
/// Default maximum dynamic pixel area (`512 x 512 = 262,144` pixels = `256` merged tokens)
/// keeping interactive CPU/GPU latency and memory bounded.
pub const QWEN3_VL_DEFAULT_MAX_PIXELS: usize = 262_144;
/// Default RGB normalization mean (`[0.5, 0.5, 0.5]`).
pub const QWEN3_VL_DEFAULT_IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
/// Default RGB normalization std (`[0.5, 0.5, 0.5]`).
pub const QWEN3_VL_DEFAULT_IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];

const RGB_CHANNELS: usize = 3;

/// Strongly-typed configuration for [`Qwen3VlVisionEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3VlVisionConfig {
    /// Spatial patch side length in pixels (`16`).
    pub patch_size: usize,
    /// Temporal patch depth (`2`).
    pub temporal_patch_size: usize,
    /// Spatial merge factor along each axis (`2`).
    pub spatial_merge_size: usize,
    /// Input color channels (`3`).
    pub in_channels: usize,
    /// Vision transformer hidden dimension (`768`, `1024`, or `1152`).
    pub hidden_size: usize,
    /// Vision MLP intermediate dimension (`3072`, `4096`, or `4304`).
    pub intermediate_size: usize,
    /// Number of transformer blocks (`12`, `24`, or `27`).
    pub depth: usize,
    /// Number of attention heads (`12` or `16`).
    pub num_heads: usize,
    /// Number of entries in the square learned 2D `pos_embed` table (`2304 = 48^2`).
    pub num_position_embeddings: usize,
    /// Output language model hidden dimension (`1024`, `2048`, or `4096`).
    pub out_hidden_size: usize,
    /// `LayerNorm` epsilon (`1e-6`).
    pub layer_norm_eps: f32,
    /// 2D axial `RoPE` base frequency (`10,000.0`).
    pub rope_theta: f32,
    /// Per-channel RGB normalization mean.
    pub image_mean: [f32; 3],
    /// Per-channel RGB normalization std.
    pub image_std: [f32; 3],
    /// Minimum pixel budget for dynamic smart resizing.
    pub min_pixels: usize,
    /// Maximum pixel budget for dynamic smart resizing.
    pub max_pixels: usize,
    /// Optional 0-based `ViT` layer indices carrying `DeepStack` visual mergers.
    pub deepstack_visual_indexes: Vec<usize>,
}

impl Qwen3VlVisionConfig {
    /// Validate all dimensions and numerical hyperparameters.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any dimension is zero, non-divisible, or non-finite.
    pub fn validate(&self) -> Result<()> {
        if self.patch_size == 0
            || self.temporal_patch_size == 0
            || self.spatial_merge_size == 0
            || self.in_channels != RGB_CHANNELS
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.depth == 0
            || self.num_heads == 0
            || self.out_hidden_size == 0
        {
            return Err(Error::Config(format!(
                "Invalid Qwen3VlVisionConfig dimensions: {self:?}"
            )));
        }
        if !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(Error::Config(format!(
                "Qwen3VlVisionConfig hidden_size {} not divisible by num_heads {}",
                self.hidden_size, self.num_heads
            )));
        }
        let head_dim = self.hidden_size.div_euclid(self.num_heads);
        if !head_dim.is_multiple_of(4) {
            return Err(Error::Config(format!(
                "Qwen3VlVisionConfig head_dim {head_dim} must be a multiple of 4 for 2D axial RoPE"
            )));
        }
        let side = self.num_position_embeddings.isqrt();
        if side == 0 || side.saturating_mul(side) != self.num_position_embeddings {
            return Err(Error::Config(format!(
                "Qwen3VlVisionConfig num_position_embeddings {} must be a positive square",
                self.num_position_embeddings
            )));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps <= 0.0_f32 {
            return Err(Error::Config(format!(
                "Invalid Qwen3VlVisionConfig layer_norm_eps: {}",
                self.layer_norm_eps
            )));
        }
        for &std_v in &self.image_std {
            if !std_v.is_finite() || std_v <= 0.0_f32 {
                return Err(Error::Config(format!(
                    "Invalid Qwen3VlVisionConfig image_std: {:?}",
                    self.image_std
                )));
            }
        }
        Ok(())
    }

    /// Head dimension (`hidden_size / num_heads`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.hidden_size.div_euclid(if self.num_heads == 0 {
            1
        } else {
            self.num_heads
        })
    }

    /// Side length of the square learned positional embedding grid (`sqrt(num_position_embeddings)`).
    #[must_use]
    pub const fn pos_grid_side(&self) -> usize {
        self.num_position_embeddings.isqrt()
    }

    /// Pixel alignment factor (`patch_size * spatial_merge_size`).
    #[must_use]
    pub const fn pixel_align_factor(&self) -> usize {
        self.patch_size.saturating_mul(self.spatial_merge_size)
    }

    /// Merged feature dimension (`hidden_size * spatial_merge_size^2`).
    #[must_use]
    pub const fn merged_dim(&self) -> usize {
        self.hidden_size
            .saturating_mul(self.spatial_merge_size)
            .saturating_mul(self.spatial_merge_size)
    }
}

/// `LayerNorm` parameters (`weight` + `bias`) used inside `Qwen3VlVisionEncoder`.
#[derive(Debug, Clone)]
pub struct Qwen3VlLayerNorm {
    /// Scale weight `[dim]`.
    pub weight: Vec<f32>,
    /// Shift bias `[dim]`.
    pub bias: Vec<f32>,
}

/// Single transformer block in [`Qwen3VlVisionEncoder`].
#[derive(Debug, Clone)]
pub struct Qwen3VlVisionBlock {
    /// Pre-attention `LayerNorm`.
    pub norm1: Qwen3VlLayerNorm,
    /// Fused QKV linear projection `[hidden_size -> 3 * hidden_size]`.
    pub qkv: Linear,
    /// Attention output projection `[hidden_size -> hidden_size]`.
    pub proj: Linear,
    /// Pre-MLP `LayerNorm`.
    pub norm2: Qwen3VlLayerNorm,
    /// MLP up projection `[hidden_size -> intermediate_size]`.
    pub mlp_fc1: Linear,
    /// MLP down projection `[intermediate_size -> hidden_size]`.
    pub mlp_fc2: Linear,
}

/// Spatial `2x2` patch merger (`LayerNorm -> fc1 -> GELU -> fc2`).
#[derive(Debug, Clone)]
pub struct Qwen3VlPatchMerger {
    /// When `true`, `norm` has width `merged_dim` (`DeepStack`); when `false`, `hidden_size` (main merger).
    pub use_postshuffle_norm: bool,
    /// Pre-MLP `LayerNorm`.
    pub norm: Qwen3VlLayerNorm,
    /// First projection `[merged_dim -> merged_dim]`.
    pub linear_fc1: Linear,
    /// Second projection `[merged_dim -> out_hidden_size]`.
    pub linear_fc2: Linear,
}

/// Optional `DeepStack` visual feature extractor bound to a specific `ViT` block index.
#[derive(Debug, Clone)]
pub struct Qwen3VlDeepstackMerger {
    /// 0-based `ViT` layer index after which this merger executes.
    pub layer_index: usize,
    /// Post-shuffle merger producing `[num_merged_tokens, out_hidden_size]`.
    pub merger: Qwen3VlPatchMerger,
}

/// Output embeddings and spatial metadata emitted by [`Qwen3VlVisionEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3VlEncodedImage {
    /// Row-major merged visual embeddings `[num_tokens, out_hidden_size]`.
    pub embeddings: Vec<f32>,
    /// Optional `DeepStack` visual residual tensors (each `[num_tokens, out_hidden_size]`).
    pub deepstack_features: Vec<Vec<f32>>,
    /// Number of emitted merged visual tokens (`merged_h * merged_w`).
    pub num_tokens: usize,
    /// Post-merge height (`grid_h / spatial_merge_size`).
    pub merged_h: usize,
    /// Post-merge width (`grid_w / spatial_merge_size`).
    pub merged_w: usize,
    /// Pre-merge patch grid height.
    pub grid_h: usize,
    /// Pre-merge patch grid width.
    pub grid_w: usize,
    /// Output embedding dimension (`out_hidden_size`).
    pub out_hidden_size: usize,
}

/// Authentic pure-Rust `Qwen3-VL` / `Qwen3.5-VL` Vision Transformer + Merger.
#[derive(Debug, Clone)]
pub struct Qwen3VlVisionEncoder {
    config: Qwen3VlVisionConfig,
    /// Pre-folded static-image patch projection `[patch_size * patch_size * 3 -> hidden_size]`
    /// (sum of `t=0..temporal_patch_size` Conv3d weights in HWC `[py, px, c]` layout, with bias).
    patch_proj_static: Linear,
    /// Learned 2D positional embedding table `[num_position_embeddings, hidden_size]`.
    pos_embed: Vec<f32>,
    /// Transformer encoder layers (`depth`).
    blocks: Vec<Qwen3VlVisionBlock>,
    /// Final `2x2` spatial merger (`vision_tower.merger.*` or `v.post_ln` + `mm.0` + `mm.2`).
    merger: Qwen3VlPatchMerger,
    /// Optional `DeepStack` intermediate layer mergers.
    deepstack_mergers: Vec<Qwen3VlDeepstackMerger>,
}

/// Parameter bundle for [`Qwen3VlVisionEncoder::new`].
#[derive(Debug, Clone)]
pub struct Qwen3VlVisionWeights {
    /// Pre-folded static-image patch projection `[P*P*3 -> hidden_size]`.
    pub patch_proj_static: Linear,
    /// Learned 2D positional embedding table `[num_position_embeddings * hidden_size]`.
    pub pos_embed: Vec<f32>,
    /// Transformer encoder layers (`depth`).
    pub blocks: Vec<Qwen3VlVisionBlock>,
    /// Final spatial merger.
    pub merger: Qwen3VlPatchMerger,
    /// Optional `DeepStack` intermediate mergers.
    pub deepstack_mergers: Vec<Qwen3VlDeepstackMerger>,
}

impl Qwen3VlVisionEncoder {
    /// Construct a validated [`Qwen3VlVisionEncoder`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::InvalidShape`] if any tensor mismatches `config`.
    pub fn new(config: Qwen3VlVisionConfig, weights: Qwen3VlVisionWeights) -> Result<Self> {
        config.validate()?;
        let static_patch_dim = config
            .patch_size
            .saturating_mul(config.patch_size)
            .saturating_mul(config.in_channels);
        if weights.patch_proj_static.in_features != static_patch_dim
            || weights.patch_proj_static.out_features != config.hidden_size
        {
            return Err(Error::InvalidShape(format!(
                "Qwen3Vl patch_proj_static ({}, {}) != expected ({}, {static_patch_dim})",
                weights.patch_proj_static.out_features,
                weights.patch_proj_static.in_features,
                config.hidden_size
            )));
        }
        let expected_pos = config
            .num_position_embeddings
            .saturating_mul(config.hidden_size);
        if weights.pos_embed.len() != expected_pos {
            return Err(Error::InvalidShape(format!(
                "Qwen3Vl pos_embed len {} != expected {expected_pos}",
                weights.pos_embed.len()
            )));
        }
        if weights.blocks.len() != config.depth {
            return Err(Error::InvalidShape(format!(
                "Qwen3Vl blocks len {} != depth {}",
                weights.blocks.len(),
                config.depth
            )));
        }
        Ok(Self {
            config,
            patch_proj_static: weights.patch_proj_static,
            pos_embed: weights.pos_embed,
            blocks: weights.blocks,
            merger: weights.merger,
            deepstack_mergers: weights.deepstack_mergers,
        })
    }

    /// Borrow the active [`Qwen3VlVisionConfig`].
    #[must_use]
    pub const fn config(&self) -> &Qwen3VlVisionConfig {
        &self.config
    }

    /// Compute Qwen3-VL smart-resized pixel dimensions `(target_h, target_w)` divisible by
    /// `patch_size * spatial_merge_size` and bounded to `[min_pixels, max_pixels]`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `height == 0` or `width == 0`.
    pub fn smart_resize_dims(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        if height == 0 || width == 0 {
            return Err(Error::InvalidShape(format!(
                "Image dimensions must be non-zero, got {width}x{height}"
            )));
        }
        let factor = self.config.pixel_align_factor().max(1);
        let factor_f = usize_to_f32_clamped(factor);
        let mut h_bar =
            ((usize_to_f32_clamped(height) / factor_f).round() * factor_f).max(factor_f);
        let mut w_bar = ((usize_to_f32_clamped(width) / factor_f).round() * factor_f).max(factor_f);
        let min_px = usize_to_f32_clamped(self.config.min_pixels.min(usize::from(u16::MAX)))
            .max(f64_to_f32_clamp(self.config.min_pixels));
        let max_px = f64_to_f32_clamp(self.config.max_pixels.max(factor.saturating_mul(factor)));
        let orig_area = f64_to_f32_clamp(height.saturating_mul(width));
        if h_bar * w_bar > max_px {
            let beta = (orig_area / max_px).sqrt();
            h_bar =
                ((usize_to_f32_clamped(height) / beta / factor_f).floor() * factor_f).max(factor_f);
            w_bar =
                ((usize_to_f32_clamped(width) / beta / factor_f).floor() * factor_f).max(factor_f);
        } else if h_bar * w_bar < min_px {
            let beta = (min_px / orig_area.max(1.0_f32)).sqrt();
            h_bar =
                ((usize_to_f32_clamped(height) * beta / factor_f).ceil() * factor_f).max(factor_f);
            w_bar =
                ((usize_to_f32_clamped(width) * beta / factor_f).ceil() * factor_f).max(factor_f);
        }
        let th = f32_to_aligned_usize(h_bar, factor);
        let tw = f32_to_aligned_usize(w_bar, factor);
        Ok((th, tw))
    }

    /// Decode raw image bytes (PNG/JPEG/WebP/GIF/BMP/PNM) enforcing bounded `image::Limits`
    /// (`4096x4096`, `64 MiB`) and encode into Qwen3-VL visual embeddings.
    ///
    /// When `hint_merged_h > 0 && hint_merged_w > 0`, resizes to the exact pixel grid
    /// `(hint_merged_h * patch_size * merge, hint_merged_w * patch_size * merge)` so the output
    /// contains exactly `hint_merged_h * hint_merged_w` merged visual tokens. When either hint is
    /// `0`, uses [`Self::smart_resize_dims`].
    ///
    /// # Errors
    /// Returns [`Error`] on corrupt/oversized images or shape mismatches.
    pub fn encode_image_bytes(
        &self,
        raw_bytes: &[u8],
        hint_merged_h: usize,
        hint_merged_w: usize,
    ) -> Result<Qwen3VlEncodedImage> {
        let img = decode_rgb8_bounded(raw_bytes)?;
        let src_w = usize::try_from(img.width())
            .map_err(|err| Error::InvalidShape(format!("Image width overflow: {err}")))?;
        let src_h = usize::try_from(img.height())
            .map_err(|err| Error::InvalidShape(format!("Image height overflow: {err}")))?;
        let unit = self.config.pixel_align_factor();
        let (target_h, target_w) = if hint_merged_h > 0 && hint_merged_w > 0 {
            (
                hint_merged_h.saturating_mul(unit),
                hint_merged_w.saturating_mul(unit),
            )
        } else {
            self.smart_resize_dims(src_h, src_w)?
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

    /// Encode an already-aligned interleaved RGB8 buffer (`width` and `height` divisible by
    /// `patch_size * spatial_merge_size`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions are unaligned or buffer size mismatches.
    pub fn encode_aligned_rgb_u8(
        &self,
        rgb_u8: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Qwen3VlEncodedImage> {
        let unit = self.config.pixel_align_factor();
        if width == 0 || height == 0 || !width.is_multiple_of(unit) || !height.is_multiple_of(unit)
        {
            return Err(Error::InvalidShape(format!(
                "Qwen3Vl aligned image {width}x{height} must be positive multiples of {unit}"
            )));
        }
        let expected_bytes = width.saturating_mul(height).saturating_mul(RGB_CHANNELS);
        if rgb_u8.len() != expected_bytes {
            return Err(Error::InvalidShape(format!(
                "RGB8 buffer len {} != expected {expected_bytes}",
                rgb_u8.len()
            )));
        }

        let patch = self.config.patch_size;
        let merge = self.config.spatial_merge_size;
        let grid_h = height.div_euclid(patch);
        let grid_w = width.div_euclid(patch);
        let merged_h = grid_h.div_euclid(merge);
        let merged_w = grid_w.div_euclid(merge);
        let num_patches = grid_h.saturating_mul(grid_w);
        let patch_dim = patch.saturating_mul(patch).saturating_mul(RGB_CHANNELS);
        let inv_std = [
            1.0_f32 / self.config.image_std[0],
            1.0_f32 / self.config.image_std[1],
            1.0_f32 / self.config.image_std[2],
        ];

        // Extract patches directly in `2x2` spatial-merge-block order `(bh, bw, mh, mw)`.
        let mut patches = Vec::with_capacity(num_patches.saturating_mul(patch_dim));
        let mut coords = Vec::with_capacity(num_patches);
        for bh in 0..merged_h {
            for bw in 0..merged_w {
                for mh in 0..merge {
                    let row = bh.saturating_mul(merge).saturating_add(mh);
                    for mw in 0..merge {
                        let col = bw.saturating_mul(merge).saturating_add(mw);
                        coords.push((row, col));
                        for py in 0..patch {
                            let y = row.saturating_mul(patch).saturating_add(py);
                            for px in 0..patch {
                                let x = col.saturating_mul(patch).saturating_add(px);
                                let off = y
                                    .saturating_mul(width)
                                    .saturating_add(x)
                                    .saturating_mul(RGB_CHANNELS);
                                let rgb_px = rgb_u8
                                    .get(off..off.saturating_add(RGB_CHANNELS))
                                    .ok_or_else(|| {
                                        Error::InvalidShape("RGB8 pixel index OOB".to_owned())
                                    })?;
                                for (c, &byte) in rgb_px.iter().enumerate() {
                                    let mean =
                                        self.config.image_mean.get(c).copied().unwrap_or(0.5);
                                    let istd = inv_std.get(c).copied().unwrap_or(2.0);
                                    patches.push(normalize_u8_channel(byte, mean, istd));
                                }
                            }
                        }
                    }
                }
            }
        }

        let d = self.config.hidden_size;
        let mut hidden = vec![0.0_f32; num_patches.saturating_mul(d)];
        linear_rows_simd(&self.patch_proj_static, &patches, num_patches, &mut hidden)?;
        self.add_interpolated_pos_embed(&mut hidden, &coords, grid_h, grid_w)?;

        let (rope_cos, rope_sin) = self.build_vision_2d_rope(&coords);
        let mut deepstack_features = Vec::with_capacity(self.deepstack_mergers.len());
        let mut scratch = Qwen3VlBlockScratch::new(num_patches, d, self.config.intermediate_size);

        for (layer_idx, block) in self.blocks.iter().enumerate() {
            self.run_block(
                block,
                &mut hidden,
                num_patches,
                &rope_cos,
                &rope_sin,
                &mut scratch,
            )?;
            for ds in &self.deepstack_mergers {
                if ds.layer_index == layer_idx {
                    let feat = self.run_merger(&ds.merger, &hidden, num_patches)?;
                    deepstack_features.push(feat);
                }
            }
        }

        let embeddings = self.run_merger(&self.merger, &hidden, num_patches)?;
        let num_tokens = merged_h.saturating_mul(merged_w);
        Ok(Qwen3VlEncodedImage {
            embeddings,
            deepstack_features,
            num_tokens,
            merged_h,
            merged_w,
            grid_h,
            grid_w,
            out_hidden_size: self.config.out_hidden_size,
        })
    }

    fn add_interpolated_pos_embed(
        &self,
        hidden: &mut [f32],
        coords: &[(usize, usize)],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<()> {
        let side = self.config.pos_grid_side();
        let d = self.config.hidden_size;
        for (p_idx, &(row, col)) in coords.iter().enumerate() {
            let (y0, y1, fy) = bilinear_align_corners_taps(row, grid_h, side);
            let (x0, x1, fx) = bilinear_align_corners_taps(col, grid_w, side);
            let wy0 = 1.0_f32 - fy;
            let wx0 = 1.0_f32 - fx;
            let w00 = wy0 * wx0;
            let w01 = wy0 * fx;
            let w10 = fy * wx0;
            let w11 = fy * fx;

            let o00 = y0.saturating_mul(side).saturating_add(x0).saturating_mul(d);
            let o01 = y0.saturating_mul(side).saturating_add(x1).saturating_mul(d);
            let o10 = y1.saturating_mul(side).saturating_add(x0).saturating_mul(d);
            let o11 = y1.saturating_mul(side).saturating_add(x1).saturating_mul(d);
            let dst_off = p_idx.saturating_mul(d);

            let (Some(s00), Some(s01), Some(s10), Some(s11), Some(dst)) = (
                self.pos_embed.get(o00..o00.saturating_add(d)),
                self.pos_embed.get(o01..o01.saturating_add(d)),
                self.pos_embed.get(o10..o10.saturating_add(d)),
                self.pos_embed.get(o11..o11.saturating_add(d)),
                hidden.get_mut(dst_off..dst_off.saturating_add(d)),
            ) else {
                return Err(Error::InvalidShape(
                    "Qwen3Vl pos_embed interpolation slice OOB".to_owned(),
                ));
            };
            for c in 0..d {
                if let (Some(&v00), Some(&v01), Some(&v10), Some(&v11), Some(slot)) = (
                    s00.get(c),
                    s01.get(c),
                    s10.get(c),
                    s11.get(c),
                    dst.get_mut(c),
                ) {
                    *slot += w00.mul_add(v00, w01.mul_add(v01, w10.mul_add(v10, w11 * v11)));
                }
            }
        }
        Ok(())
    }

    /// Build `[num_patches, head_dim / 2]` cosine and sine tables in `[h_freqs, w_freqs]` order
    /// matching `Qwen3_5VisionRotaryEmbedding` + `apply_rotary_pos_emb_vision`.
    fn build_vision_2d_rope(&self, coords: &[(usize, usize)]) -> (Vec<f32>, Vec<f32>) {
        let head_dim = self.config.head_dim();
        let half_dim = head_dim.div_euclid(2);
        let quarter_dim = half_dim.div_euclid(2);
        let spatial_dim_f = usize_to_f32_clamped(half_dim);
        let inv_freq: Vec<f32> = (0..quarter_dim)
            .map(|i| {
                let exp = usize_to_f32_clamped(i.saturating_mul(2)) / spatial_dim_f;
                1.0_f32 / self.config.rope_theta.powf(exp)
            })
            .collect();

        let total = coords.len().saturating_mul(half_dim);
        let mut cos_tbl = Vec::with_capacity(total);
        let mut sin_tbl = Vec::with_capacity(total);
        for &(row, col) in coords {
            let h_f = usize_to_f32_clamped(row);
            let w_f = usize_to_f32_clamped(col);
            for &inv_f in &inv_freq {
                let ang = h_f * inv_f;
                cos_tbl.push(ang.cos());
                sin_tbl.push(ang.sin());
            }
            for &inv_f in &inv_freq {
                let ang = w_f * inv_f;
                cos_tbl.push(ang.cos());
                sin_tbl.push(ang.sin());
            }
        }
        (cos_tbl, sin_tbl)
    }

    fn run_block(
        &self,
        block: &Qwen3VlVisionBlock,
        hidden: &mut [f32],
        num_patches: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        scratch: &mut Qwen3VlBlockScratch,
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let num_heads = self.config.num_heads;
        let head_dim = self.config.head_dim();
        let half_dim = head_dim.div_euclid(2);
        let eps = self.config.layer_norm_eps;

        // 1. Pre-attention LayerNorm + fused QKV projection
        layernorm_rows_f32(
            hidden,
            &block.norm1.weight,
            Some(&block.norm1.bias),
            eps,
            num_patches,
            &mut scratch.norm_buf,
        )?;
        linear_rows_simd(&block.qkv, &scratch.norm_buf, num_patches, &mut scratch.qkv)?;

        // Split [num_patches, 3 * D] into [num_patches, D] Q/K/V and apply 2D Vision RoPE
        for t in 0..num_patches {
            let qkv_base = t.saturating_mul(d.saturating_mul(3));
            let dst_base = t.saturating_mul(d);
            let (Some(q_src), Some(k_src), Some(v_src)) = (
                scratch.qkv.get(qkv_base..qkv_base.saturating_add(d)),
                scratch
                    .qkv
                    .get(qkv_base.saturating_add(d)..qkv_base.saturating_add(d.saturating_mul(2))),
                scratch.qkv.get(
                    qkv_base.saturating_add(d.saturating_mul(2))
                        ..qkv_base.saturating_add(d.saturating_mul(3)),
                ),
            ) else {
                return Err(Error::InvalidShape("Qwen3Vl QKV slice OOB".to_owned()));
            };
            let (Some(q_dst), Some(k_dst), Some(v_dst)) = (
                scratch.q.get_mut(dst_base..dst_base.saturating_add(d)),
                scratch.k.get_mut(dst_base..dst_base.saturating_add(d)),
                scratch.v.get_mut(dst_base..dst_base.saturating_add(d)),
            ) else {
                return Err(Error::InvalidShape(
                    "Qwen3Vl Q/K/V dst slice OOB".to_owned(),
                ));
            };
            q_dst.copy_from_slice(q_src);
            k_dst.copy_from_slice(k_src);
            v_dst.copy_from_slice(v_src);

            let rope_off = t.saturating_mul(half_dim);
            let (Some(cos_t), Some(sin_t)) = (
                rope_cos.get(rope_off..rope_off.saturating_add(half_dim)),
                rope_sin.get(rope_off..rope_off.saturating_add(half_dim)),
            ) else {
                return Err(Error::InvalidShape("Qwen3Vl RoPE table OOB".to_owned()));
            };
            for h in 0..num_heads {
                let h_off = h.saturating_mul(head_dim);
                if let Some(qh) = q_dst.get_mut(h_off..h_off.saturating_add(head_dim)) {
                    apply_rope_neox_slice(qh, cos_t, sin_t);
                }
                if let Some(kh) = k_dst.get_mut(h_off..h_off.saturating_add(head_dim)) {
                    apply_rope_neox_slice(kh, cos_t, sin_t);
                }
            }
        }

        // 2. Full bidirectional multi-head self-attention
        let scale = 1.0_f32 / usize_to_f32_clamped(head_dim).sqrt();
        scratch.attn_out.fill(0.0_f32);
        for h in 0..num_heads {
            let h_off = h.saturating_mul(head_dim);
            for qi in 0..num_patches {
                let q_start = qi.saturating_mul(d).saturating_add(h_off);
                let q_vec = scratch
                    .q
                    .get(q_start..q_start.saturating_add(head_dim))
                    .ok_or_else(|| Error::InvalidShape("Qwen3Vl attn Q OOB".to_owned()))?;
                for (ki, score_slot) in scratch.scores.iter_mut().enumerate().take(num_patches) {
                    let k_start = ki.saturating_mul(d).saturating_add(h_off);
                    let k_vec = scratch
                        .k
                        .get(k_start..k_start.saturating_add(head_dim))
                        .ok_or_else(|| Error::InvalidShape("Qwen3Vl attn K OOB".to_owned()))?;
                    *score_slot = vec_dot_f32_cpu(q_vec, k_vec) * scale;
                }
                softmax_inplace_f32(
                    scratch
                        .scores
                        .get_mut(..num_patches)
                        .ok_or_else(|| Error::InvalidShape("Qwen3Vl scores OOB".to_owned()))?,
                );
                let out_start = qi.saturating_mul(d).saturating_add(h_off);
                let out_head = scratch
                    .attn_out
                    .get_mut(out_start..out_start.saturating_add(head_dim))
                    .ok_or_else(|| Error::InvalidShape("Qwen3Vl attn out OOB".to_owned()))?;
                for (ki, &prob) in scratch.scores.iter().enumerate().take(num_patches) {
                    let v_start = ki.saturating_mul(d).saturating_add(h_off);
                    let v_vec = scratch
                        .v
                        .get(v_start..v_start.saturating_add(head_dim))
                        .ok_or_else(|| Error::InvalidShape("Qwen3Vl attn V OOB".to_owned()))?;
                    for (dst_elem, &v_val) in out_head.iter_mut().zip(v_vec.iter()) {
                        *dst_elem = prob.mul_add(v_val, *dst_elem);
                    }
                }
            }
        }

        // 3. Output projection + residual
        linear_rows_simd(
            &block.proj,
            &scratch.attn_out,
            num_patches,
            &mut scratch.proj_out,
        )?;
        for (h_val, &p_val) in hidden.iter_mut().zip(scratch.proj_out.iter()) {
            *h_val += p_val;
        }

        // 4. Pre-MLP LayerNorm + gelu_pytorch_tanh MLP + residual
        layernorm_rows_f32(
            hidden,
            &block.norm2.weight,
            Some(&block.norm2.bias),
            eps,
            num_patches,
            &mut scratch.norm_buf,
        )?;
        linear_rows_simd(
            &block.mlp_fc1,
            &scratch.norm_buf,
            num_patches,
            &mut scratch.mlp_mid,
        )?;
        for v in &mut scratch.mlp_mid {
            *v = gelu_pytorch_tanh_f32(*v);
        }
        linear_rows_simd(
            &block.mlp_fc2,
            &scratch.mlp_mid,
            num_patches,
            &mut scratch.proj_out,
        )?;
        for (h_val, &m_val) in hidden.iter_mut().zip(scratch.proj_out.iter()) {
            *h_val += m_val;
        }
        Ok(())
    }

    fn run_merger(
        &self,
        merger: &Qwen3VlPatchMerger,
        hidden: &[f32],
        num_patches: usize,
    ) -> Result<Vec<f32>> {
        let d = self.config.hidden_size;
        let merge_unit = self
            .config
            .spatial_merge_size
            .saturating_mul(self.config.spatial_merge_size);
        let num_merged = num_patches.div_euclid(merge_unit.max(1));
        let merged_dim = self.config.merged_dim();
        let eps = self.config.layer_norm_eps;

        let mut normed = vec![0.0_f32; num_patches.saturating_mul(d)];
        if merger.use_postshuffle_norm {
            layernorm_rows_f32(
                hidden,
                &merger.norm.weight,
                Some(&merger.norm.bias),
                eps,
                num_merged,
                &mut normed,
            )?;
        } else {
            layernorm_rows_f32(
                hidden,
                &merger.norm.weight,
                Some(&merger.norm.bias),
                eps,
                num_patches,
                &mut normed,
            )?;
        }

        let mut mid = vec![0.0_f32; num_merged.saturating_mul(merger.linear_fc1.out_features)];
        linear_rows_simd(&merger.linear_fc1, &normed, num_merged, &mut mid)?;
        if merger.linear_fc1.in_features != merged_dim {
            return Err(Error::InvalidShape(format!(
                "Qwen3Vl merger fc1 in_features {} != merged_dim {merged_dim}",
                merger.linear_fc1.in_features
            )));
        }
        for v in &mut mid {
            *v = gelu_erf_f32(*v);
        }
        let mut out = vec![0.0_f32; num_merged.saturating_mul(merger.linear_fc2.out_features)];
        linear_rows_simd(&merger.linear_fc2, &mid, num_merged, &mut out)?;
        Ok(out)
    }
}

struct Qwen3VlBlockScratch {
    norm_buf: Vec<f32>,
    qkv: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    mlp_mid: Vec<f32>,
    scores: Vec<f32>,
}

impl Qwen3VlBlockScratch {
    fn new(num_patches: usize, d: usize, inter: usize) -> Self {
        let nd = num_patches.saturating_mul(d);
        Self {
            norm_buf: vec![0.0_f32; nd],
            qkv: vec![0.0_f32; nd.saturating_mul(3)],
            q: vec![0.0_f32; nd],
            k: vec![0.0_f32; nd],
            v: vec![0.0_f32; nd],
            attn_out: vec![0.0_f32; nd],
            proj_out: vec![0.0_f32; nd],
            mlp_mid: vec![0.0_f32; num_patches.saturating_mul(inter)],
            scores: vec![0.0_f32; num_patches],
        }
    }
}

fn f64_to_f32_clamp(val: usize) -> f32 {
    let f = match u32::try_from(val) {
        Ok(v) => f64::from(v),
        Err(err) => {
            tracing::trace!(value = val, error = %err, "clamping usize to u32::MAX");
            f64::from(u32::MAX)
        }
    };
    flm_common::sampling::f64_to_f32_lossy(f, f32::MAX)
}

fn f32_to_aligned_usize(val: f32, factor: usize) -> usize {
    let clamped = val.max(usize_to_f32_clamped(factor)).min(4096.0_f32);
    let max_steps = 4096_usize.div_euclid(factor.max(1));
    let mut best = factor;
    for _step in 0..max_steps {
        let next = best.saturating_add(factor);
        if usize_to_f32_clamped(next) > clamped + 0.5_f32 {
            break;
        }
        best = next;
    }
    best
}
