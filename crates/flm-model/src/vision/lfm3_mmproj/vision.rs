//! Authentic `LFM3-VL` (`lfm3vl`) hybrid `Conv2D` + 2D-RoPE GQA Vision Encoder matching
//! `llama.cpp/tools/mtmd/models/lfm3vl.cpp`.

#![forbid(unsafe_code)]

use flm_common::{Error, Result};
use flm_ops::kernels::elementwise::vec_dot_f32_cpu;
use flm_safetensors::{GgufMappedStore, GgufMetadataValue};
use image::{RgbImage, imageops::FilterType};

use super::Lfm3SwiGluMlp;
use crate::{
    modules::Linear,
    vision::{
        image_gen::decode_rgb8_bounded,
        native_ops::{
            apply_rope_neox_slice, gelu_erf_f32, layernorm_rows_f32, linear_rows_simd,
            load_gguf_linear, load_gguf_optional_f32, load_gguf_tensor_f32_exact,
            normalize_u8_channel, rmsnorm_rows_f32, rmsnorm_slice_inplace, softmax_inplace_f32,
            usize_to_f32_clamped,
        },
    },
};

/// Default `LFM3-VL` encoder `RMSNorm` epsilon (`1e-5`).
pub const LFM3_VISION_DEFAULT_EPS: f32 = 1e-5;
/// Projector input `LayerNorm` epsilon matching `lfm3vl.cpp` (`1e-6`).
pub const LFM3_VISION_PROJECTOR_LN_EPS: f32 = 1e-6;
/// Default `LFM3-VL` 2D vision `RoPE` base frequency (`1_000_000.0`).
pub const LFM3_VISION_DEFAULT_ROPE_THETA: f32 = 1_000_000.0;
/// Default `LFM3-VL` RGB normalization mean.
pub const LFM3_VISION_DEFAULT_IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
/// Default `LFM3-VL` RGB normalization std.
pub const LFM3_VISION_DEFAULT_IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];

const RGB_CHANNELS: usize = 3;
const SPATIAL_CONV_K: usize = 3;
const DEFAULT_DYNAMIC_SIDE_PX: usize = 256;

/// Strongly-typed configuration for [`Lfm3VlVisionEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct Lfm3VlVisionConfig {
    /// Patch side length in pixels (`16`).
    pub patch_size: usize,
    /// Spatial merge factor (`2`).
    pub spatial_merge_size: usize,
    /// Encoder hidden dimension (`1024`).
    pub hidden_size: usize,
    /// SwiGLU intermediate dimension (`2560`).
    pub intermediate_size: usize,
    /// Number of hybrid vision blocks (`14`).
    pub num_layers: usize,
    /// Number of query attention heads (`16`).
    pub num_heads: usize,
    /// Number of key/value attention heads (`8`).
    pub num_kv_heads: usize,
    /// Output projection dimension (`2048`).
    pub projection_dim: usize,
    /// Encoder `RMSNorm` epsilon (`1e-5`).
    pub layer_norm_eps: f32,
    /// 2D Vision `RoPE` base frequency (`1_000_000.0`).
    pub rope_theta: f32,
    /// RGB normalization mean (`[0.5, 0.5, 0.5]`).
    pub image_mean: [f32; 3],
    /// RGB normalization std (`[0.5, 0.5, 0.5]`).
    pub image_std: [f32; 3],
}

impl Lfm3VlVisionConfig {
    /// Validate dimensions and numerical parameters.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any parameter is zero, non-divisible, or non-finite.
    pub fn validate(&self) -> Result<()> {
        if self.patch_size == 0
            || self.spatial_merge_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_layers == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.projection_dim == 0
        {
            return Err(Error::Config(format!(
                "Invalid Lfm3VlVisionConfig dimensions: {self:?}"
            )));
        }
        if !self.hidden_size.is_multiple_of(self.num_heads)
            || !self.num_heads.is_multiple_of(self.num_kv_heads)
        {
            return Err(Error::Config(format!(
                "Invalid Lfm3Vl head config: hidden={}, heads={}, kv_heads={}",
                self.hidden_size, self.num_heads, self.num_kv_heads
            )));
        }
        let head_dim = self.head_dim();
        if !head_dim.is_multiple_of(4) {
            return Err(Error::Config(format!(
                "Lfm3Vl head_dim {head_dim} must be divisible by 4 for 2D RoPE"
            )));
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

    /// Pixel alignment unit (`patch_size * spatial_merge_size`).
    #[must_use]
    pub const fn pixel_unit(&self) -> usize {
        self.patch_size.saturating_mul(self.spatial_merge_size)
    }
}

/// Token-mixing operator inside a single [`Lfm3VlVisionLayer`].
#[derive(Debug, Clone)]
pub enum Lfm3VlVisionOperator {
    /// Gated 2D spatial depthwise short-convolution block (`conv2d_in_proj -> gate -> 3x3 dw -> out_proj`).
    ShortConv2d {
        /// Pointwise projection `[d -> 3 * d]` split into `(first, middle, third)`.
        in_proj: Linear,
        /// Depthwise `3x3` spatial kernel `[d, 3, 3]` (GGUF `[3, 3, 1, d]`).
        spatial_dw: Vec<f32>,
        /// Output projection `[d -> d]`.
        out_proj: Linear,
    },
    /// Full bidirectional GQA block with QK `RMSNorm` and 2D Vision `RoPE`.
    Attention {
        /// Query projection `[d -> d]`.
        q_proj: Linear,
        /// Key projection `[d -> kv_dim]`.
        k_proj: Linear,
        /// Value projection `[d -> kv_dim]`.
        v_proj: Linear,
        /// Output projection `[d -> d]`.
        o_proj: Linear,
        /// Per-head query `RMSNorm` `[head_dim]`.
        q_norm: Vec<f32>,
        /// Per-head key `RMSNorm` `[head_dim]`.
        k_norm: Vec<f32>,
    },
}

/// Single hybrid layer in [`Lfm3VlVisionEncoder`].
#[derive(Debug, Clone)]
pub struct Lfm3VlVisionLayer {
    /// Pre-operator `RMSNorm` `[hidden_size]`.
    pub ln1: Vec<f32>,
    /// Either 2D short-conv or GQA self-attention.
    pub operator: Lfm3VlVisionOperator,
    /// Pre-FFN `RMSNorm` `[hidden_size]`.
    pub ln2: Vec<f32>,
    /// SwiGLU feed-forward network.
    pub mlp: Lfm3SwiGluMlp,
}

/// Encoded output from [`Lfm3VlVisionEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct Lfm3EncodedImage {
    /// Row-major visual token embeddings `[num_tokens, projection_dim]`.
    pub embeddings: Vec<f32>,
    /// Number of emitted merged visual tokens (`merged_h * merged_w`).
    pub num_tokens: usize,
    /// Post-merge height.
    pub merged_h: usize,
    /// Post-merge width.
    pub merged_w: usize,
    /// Output projection dimension (`2048`).
    pub projection_dim: usize,
}

/// Authentic pure-Rust `LFM3-VL` (`lfm3vl`) Vision Encoder + `2x2` Merge Projector.
#[derive(Debug, Clone)]
pub struct Lfm3VlVisionEncoder {
    config: Lfm3VlVisionConfig,
    /// Folded static-image patch projection `[P * P * 3 -> hidden_size]` (sum of `w0 + w1`, no bias).
    patch_proj_static: Linear,
    /// Post-patchifier `RMSNorm` (`v.embedding_norm.weight`).
    embedding_norm: Vec<f32>,
    /// 14 hybrid `Conv2D` + Attention blocks.
    layers: Vec<Lfm3VlVisionLayer>,
    /// Projector input `LayerNorm` weight (`mm.input_norm.weight`, `[hidden_size]`).
    mm_input_norm_w: Vec<f32>,
    /// Projector input `LayerNorm` bias (`mm.input_norm.bias`, `[hidden_size]`).
    mm_input_norm_b: Vec<f32>,
    /// Projector first linear layer (`mm.0`, `[4 * hidden_size -> 4 * hidden_size]`).
    mm_fc1: Linear,
    /// Projector second linear layer (`mm.2`, `[4 * hidden_size -> projection_dim]`).
    mm_fc2: Linear,
}

impl Lfm3VlVisionEncoder {
    /// Borrow [`Lfm3VlVisionConfig`].
    #[must_use]
    pub const fn config(&self) -> &Lfm3VlVisionConfig {
        &self.config
    }

    /// Decode raw image bytes (enforcing `4096x4096` / `64 MiB` `image::Limits`) and encode into
    /// `[num_tokens, projection_dim]` visual embeddings.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid image payload or shape mismatch.
    pub fn encode_image_bytes(
        &self,
        raw_bytes: &[u8],
        hint_merged_h: usize,
        hint_merged_w: usize,
    ) -> Result<Lfm3EncodedImage> {
        let img = decode_rgb8_bounded(raw_bytes)?;
        let unit = self.config.pixel_unit().max(1);
        let (target_h, target_w) = if hint_merged_h > 0 && hint_merged_w > 0 {
            (
                hint_merged_h.saturating_mul(unit),
                hint_merged_w.saturating_mul(unit),
            )
        } else {
            let src_h = usize::try_from(img.height()).unwrap_or(DEFAULT_DYNAMIC_SIDE_PX);
            let src_w = usize::try_from(img.width()).unwrap_or(DEFAULT_DYNAMIC_SIDE_PX);
            let th = src_h.clamp(unit, 512).div_ceil(unit).saturating_mul(unit);
            let tw = src_w.clamp(unit, 512).div_ceil(unit).saturating_mul(unit);
            (th, tw)
        };
        let resized: RgbImage =
            if img.width() as usize == target_w && img.height() as usize == target_h {
                img
            } else {
                let dst_w = u32::try_from(target_w)
                    .map_err(|err| Error::InvalidShape(format!("Lfm3Vl width overflow: {err}")))?;
                let dst_h = u32::try_from(target_h)
                    .map_err(|err| Error::InvalidShape(format!("Lfm3Vl height overflow: {err}")))?;
                image::imageops::resize(&img, dst_w, dst_h, FilterType::CatmullRom)
            };
        self.encode_aligned_rgb_u8(resized.as_raw(), target_w, target_h)
    }

    /// Encode an aligned RGB8 buffer (`width` and `height` divisible by `patch_size * spatial_merge_size`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions are unaligned or buffer size mismatches.
    pub fn encode_aligned_rgb_u8(
        &self,
        rgb_u8: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Lfm3EncodedImage> {
        let unit = self.config.pixel_unit();
        if width == 0 || height == 0 || !width.is_multiple_of(unit) || !height.is_multiple_of(unit)
        {
            return Err(Error::InvalidShape(format!(
                "Lfm3Vl image {width}x{height} must be positive multiples of {unit}"
            )));
        }
        let expected_bytes = width.saturating_mul(height).saturating_mul(RGB_CHANNELS);
        if rgb_u8.len() != expected_bytes {
            return Err(Error::InvalidShape(format!(
                "Lfm3Vl RGB8 buffer len {} != expected {expected_bytes}",
                rgb_u8.len()
            )));
        }

        let p = self.config.patch_size;
        let merge = self.config.spatial_merge_size;
        let grid_h = height.div_euclid(p);
        let grid_w = width.div_euclid(p);
        let merged_h = grid_h.div_euclid(merge);
        let merged_w = grid_w.div_euclid(merge);
        let num_patches = grid_h.saturating_mul(grid_w);
        let patch_dim = p.saturating_mul(p).saturating_mul(RGB_CHANNELS);
        let inv_std = [
            1.0_f32 / self.config.image_std[0],
            1.0_f32 / self.config.image_std[1],
            1.0_f32 / self.config.image_std[2],
        ];

        // Raster-scan patch extraction (required by spatial 2D conv layers).
        let mut patches = Vec::with_capacity(num_patches.saturating_mul(patch_dim));
        for gy in 0..grid_h {
            for gx in 0..grid_w {
                for py in 0..p {
                    let y = gy.saturating_mul(p).saturating_add(py);
                    for px in 0..p {
                        let x = gx.saturating_mul(p).saturating_add(px);
                        let off = y
                            .saturating_mul(width)
                            .saturating_add(x)
                            .saturating_mul(RGB_CHANNELS);
                        let px_slice = rgb_u8
                            .get(off..off.saturating_add(RGB_CHANNELS))
                            .ok_or_else(|| Error::InvalidShape("Lfm3Vl RGB8 OOB".to_owned()))?;
                        for (c, &byte) in px_slice.iter().enumerate() {
                            let mean = self.config.image_mean.get(c).copied().unwrap_or(0.5);
                            let istd = inv_std.get(c).copied().unwrap_or(2.0);
                            patches.push(normalize_u8_channel(byte, mean, istd));
                        }
                    }
                }
            }
        }

        let d = self.config.hidden_size;
        let eps = self.config.layer_norm_eps;
        let mut patch_out = vec![0.0_f32; num_patches.saturating_mul(d)];
        linear_rows_simd(
            &self.patch_proj_static,
            &patches,
            num_patches,
            &mut patch_out,
        )?;
        let mut hidden = vec![0.0_f32; num_patches.saturating_mul(d)];
        rmsnorm_rows_f32(
            &patch_out,
            Some(&self.embedding_norm),
            eps,
            num_patches,
            d,
            &mut hidden,
        )?;

        let (rope_cos, rope_sin) = self.build_raster_2d_rope(grid_h, grid_w);
        let mut scratch = Lfm3VlScratch::new(
            num_patches,
            d,
            self.config
                .num_kv_heads
                .saturating_mul(self.config.head_dim()),
            self.config.intermediate_size,
        );
        for layer in &self.layers {
            self.run_layer(
                layer,
                &mut hidden,
                (grid_h, grid_w),
                (&rope_cos, &rope_sin),
                &mut scratch,
            )?;
        }

        // Projector input LayerNorm (eps = 1e-6) -> 2x2 interleave -> mm.0 -> GELU(erf) -> mm.2
        let mut normed = vec![0.0_f32; num_patches.saturating_mul(d)];
        layernorm_rows_f32(
            &hidden,
            &self.mm_input_norm_w,
            Some(&self.mm_input_norm_b),
            LFM3_VISION_PROJECTOR_LN_EPS,
            num_patches,
            &mut normed,
        )?;
        let num_tokens = merged_h.saturating_mul(merged_w);
        let merged_dim = d.saturating_mul(merge).saturating_mul(merge);
        let mut interleaved = vec![0.0_f32; num_tokens.saturating_mul(merged_dim)];
        let mut dst_patch = 0_usize;
        for bh in 0..merged_h {
            for bw in 0..merged_w {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let gy = bh.saturating_mul(merge).saturating_add(mh);
                        let gx = bw.saturating_mul(merge).saturating_add(mw);
                        let src_p = gy.saturating_mul(grid_w).saturating_add(gx);
                        let (Some(src), Some(dst)) = (
                            normed.get(
                                src_p.saturating_mul(d)..src_p.saturating_add(1).saturating_mul(d),
                            ),
                            interleaved.get_mut(
                                dst_patch.saturating_mul(d)
                                    ..dst_patch.saturating_add(1).saturating_mul(d),
                            ),
                        ) else {
                            return Err(Error::InvalidShape("Lfm3Vl interleave OOB".to_owned()));
                        };
                        dst.copy_from_slice(src);
                        dst_patch = dst_patch.saturating_add(1);
                    }
                }
            }
        }
        let mut mid = vec![0.0_f32; num_tokens.saturating_mul(self.mm_fc1.out_features)];
        linear_rows_simd(&self.mm_fc1, &interleaved, num_tokens, &mut mid)?;
        for v in &mut mid {
            *v = gelu_erf_f32(*v);
        }
        let mut embeddings = vec![0.0_f32; num_tokens.saturating_mul(self.config.projection_dim)];
        linear_rows_simd(&self.mm_fc2, &mid, num_tokens, &mut embeddings)?;

        Ok(Lfm3EncodedImage {
            embeddings,
            num_tokens,
            merged_h,
            merged_w,
            projection_dim: self.config.projection_dim,
        })
    }

    fn build_raster_2d_rope(&self, grid_h: usize, grid_w: usize) -> (Vec<f32>, Vec<f32>) {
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
        let n = grid_h.saturating_mul(grid_w);
        let mut cos_tbl = Vec::with_capacity(n.saturating_mul(half_dim));
        let mut sin_tbl = Vec::with_capacity(n.saturating_mul(half_dim));
        for gy in 0..grid_h {
            let yf = usize_to_f32_clamped(gy);
            for gx in 0..grid_w {
                let xf = usize_to_f32_clamped(gx);
                for &inv_f in &inv_freq {
                    let ang = yf * inv_f;
                    cos_tbl.push(ang.cos());
                    sin_tbl.push(ang.sin());
                }
                for &inv_f in &inv_freq {
                    let ang = xf * inv_f;
                    cos_tbl.push(ang.cos());
                    sin_tbl.push(ang.sin());
                }
            }
        }
        (cos_tbl, sin_tbl)
    }

    fn run_layer(
        &self,
        layer: &Lfm3VlVisionLayer,
        hidden: &mut [f32],
        (grid_h, grid_w): (usize, usize),
        (rope_cos, rope_sin): (&[f32], &[f32]),
        scratch: &mut Lfm3VlScratch,
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let eps = self.config.layer_norm_eps;
        let num_patches = grid_h.saturating_mul(grid_w);

        rmsnorm_rows_f32(
            hidden,
            Some(&layer.ln1),
            eps,
            num_patches,
            d,
            &mut scratch.norm_buf,
        )?;
        match &layer.operator {
            Lfm3VlVisionOperator::ShortConv2d {
                in_proj,
                spatial_dw,
                out_proj,
            } => {
                run_lfm3_short_conv2d(in_proj, spatial_dw, out_proj, grid_h, grid_w, d, scratch)?;
            }
            Lfm3VlVisionOperator::Attention {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
            } => {
                self.run_gqa_attention(
                    (q_proj, k_proj, v_proj, o_proj),
                    (q_norm, k_norm),
                    num_patches,
                    rope_cos,
                    rope_sin,
                    scratch,
                )?;
            }
        }
        for (h_val, &op_val) in hidden.iter_mut().zip(scratch.op_out.iter()) {
            *h_val += op_val;
        }

        rmsnorm_rows_f32(
            hidden,
            Some(&layer.ln2),
            eps,
            num_patches,
            d,
            &mut scratch.norm_buf,
        )?;
        layer.mlp.forward_rows(
            &scratch.norm_buf,
            num_patches,
            &mut scratch.mlp_gate,
            &mut scratch.mlp_up,
            &mut scratch.op_out,
        )?;
        for (h_val, &m_val) in hidden.iter_mut().zip(scratch.op_out.iter()) {
            *h_val += m_val;
        }
        Ok(())
    }

    fn run_gqa_attention(
        &self,
        projs: (&Linear, &Linear, &Linear, &Linear),
        qk_norms: (&[f32], &[f32]),
        num_patches: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        scratch: &mut Lfm3VlScratch,
    ) -> Result<()> {
        let (q_proj, k_proj, v_proj, o_proj) = projs;
        let (q_norm, k_norm) = qk_norms;
        let d = self.config.hidden_size;
        let n_heads = self.config.num_heads;
        let n_kv = self.config.num_kv_heads;
        let kv_group = n_heads.div_euclid(n_kv.max(1)).max(1);
        let head_dim = self.config.head_dim();
        let half_dim = head_dim.div_euclid(2);
        let kv_stride = n_kv.saturating_mul(head_dim);
        let eps = self.config.layer_norm_eps;

        linear_rows_simd(q_proj, &scratch.norm_buf, num_patches, &mut scratch.q)?;
        linear_rows_simd(k_proj, &scratch.norm_buf, num_patches, &mut scratch.k)?;
        linear_rows_simd(v_proj, &scratch.norm_buf, num_patches, &mut scratch.v)?;

        for t in 0..num_patches {
            let rope_off = t.saturating_mul(half_dim);
            let (Some(cos_t), Some(sin_t)) = (
                rope_cos.get(rope_off..rope_off.saturating_add(half_dim)),
                rope_sin.get(rope_off..rope_off.saturating_add(half_dim)),
            ) else {
                return Err(Error::InvalidShape("Lfm3Vl RoPE slice OOB".to_owned()));
            };
            for h in 0..n_heads {
                let off = t
                    .saturating_mul(d)
                    .saturating_add(h.saturating_mul(head_dim));
                if let Some(qh) = scratch.q.get_mut(off..off.saturating_add(head_dim)) {
                    rmsnorm_slice_inplace(qh, Some(q_norm), eps);
                    apply_rope_neox_slice(qh, cos_t, sin_t);
                }
            }
            for kh_idx in 0..n_kv {
                let off = t
                    .saturating_mul(kv_stride)
                    .saturating_add(kh_idx.saturating_mul(head_dim));
                if let Some(kh) = scratch.k.get_mut(off..off.saturating_add(head_dim)) {
                    rmsnorm_slice_inplace(kh, Some(k_norm), eps);
                    apply_rope_neox_slice(kh, cos_t, sin_t);
                }
            }
        }

        let scale = 1.0_f32 / usize_to_f32_clamped(head_dim).sqrt();
        scratch.attn_out.fill(0.0_f32);
        for h in 0..n_heads {
            let kvh = h.div_euclid(kv_group);
            let qh_off = h.saturating_mul(head_dim);
            let kvh_off = kvh.saturating_mul(head_dim);
            for qi in 0..num_patches {
                let q_start = qi.saturating_mul(d).saturating_add(qh_off);
                let q_vec = scratch
                    .q
                    .get(q_start..q_start.saturating_add(head_dim))
                    .ok_or_else(|| Error::InvalidShape("Lfm3Vl Q OOB".to_owned()))?;
                for (ki, score_slot) in scratch.scores.iter_mut().enumerate().take(num_patches) {
                    let k_start = ki.saturating_mul(kv_stride).saturating_add(kvh_off);
                    let k_vec = scratch
                        .k
                        .get(k_start..k_start.saturating_add(head_dim))
                        .ok_or_else(|| Error::InvalidShape("Lfm3Vl K OOB".to_owned()))?;
                    *score_slot = vec_dot_f32_cpu(q_vec, k_vec) * scale;
                }
                softmax_inplace_f32(
                    scratch
                        .scores
                        .get_mut(..num_patches)
                        .ok_or_else(|| Error::InvalidShape("Lfm3Vl scores OOB".to_owned()))?,
                );
                let out_start = qi.saturating_mul(d).saturating_add(qh_off);
                let out_head = scratch
                    .attn_out
                    .get_mut(out_start..out_start.saturating_add(head_dim))
                    .ok_or_else(|| Error::InvalidShape("Lfm3Vl attn_out OOB".to_owned()))?;
                for (ki, &prob) in scratch.scores.iter().enumerate().take(num_patches) {
                    let v_start = ki.saturating_mul(kv_stride).saturating_add(kvh_off);
                    let v_vec = scratch
                        .v
                        .get(v_start..v_start.saturating_add(head_dim))
                        .ok_or_else(|| Error::InvalidShape("Lfm3Vl V OOB".to_owned()))?;
                    for (dst_elem, &v_val) in out_head.iter_mut().zip(v_vec.iter()) {
                        *dst_elem = prob.mul_add(v_val, *dst_elem);
                    }
                }
            }
        }
        linear_rows_simd(o_proj, &scratch.attn_out, num_patches, &mut scratch.op_out)
    }
}

fn run_lfm3_short_conv2d(
    in_proj: &Linear,
    spatial_dw: &[f32],
    out_proj: &Linear,
    grid_h: usize,
    grid_w: usize,
    d: usize,
    scratch: &mut Lfm3VlScratch,
) -> Result<()> {
    let num_patches = grid_h.saturating_mul(grid_w);
    linear_rows_simd(
        in_proj,
        &scratch.norm_buf,
        num_patches,
        &mut scratch.conv_proj,
    )?;

    // Split [num_patches, 3*d] into first, middle, third; compute gated = first * third
    for p in 0..num_patches {
        let base = p.saturating_mul(d.saturating_mul(3));
        let dst_off = p.saturating_mul(d);
        let (Some(first), Some(third), Some(gated)) = (
            scratch.conv_proj.get(base..base.saturating_add(d)),
            scratch.conv_proj.get(
                base.saturating_add(d.saturating_mul(2))..base.saturating_add(d.saturating_mul(3)),
            ),
            scratch
                .conv_gated
                .get_mut(dst_off..dst_off.saturating_add(d)),
        ) else {
            return Err(Error::InvalidShape(
                "Lfm3Vl short_conv2d split OOB".to_owned(),
            ));
        };
        for ((g, &f), &th) in gated.iter_mut().zip(first.iter()).zip(third.iter()) {
            *g = f * th;
        }
    }

    // 3x3 depthwise Conv2d (stride=1, pad=1) over [grid_h, grid_w, d]
    scratch.conv_spatial.fill(0.0_f32);
    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let out_p = gy.saturating_mul(grid_w).saturating_add(gx);
            let dst_row = scratch
                .conv_spatial
                .get_mut(out_p.saturating_mul(d)..out_p.saturating_add(1).saturating_mul(d))
                .ok_or_else(|| Error::InvalidShape("Lfm3Vl conv_spatial dst OOB".to_owned()))?;
            for kh in 0..SPATIAL_CONV_K {
                let Some(sy) = gy.saturating_add(kh).checked_sub(1) else {
                    continue;
                };
                if sy >= grid_h {
                    continue;
                }
                for kw in 0..SPATIAL_CONV_K {
                    let Some(sx) = gx.saturating_add(kw).checked_sub(1) else {
                        continue;
                    };
                    if sx >= grid_w {
                        continue;
                    }
                    let src_p = sy.saturating_mul(grid_w).saturating_add(sx);
                    let src_row = scratch
                        .conv_gated
                        .get(src_p.saturating_mul(d)..src_p.saturating_add(1).saturating_mul(d))
                        .ok_or_else(|| {
                            Error::InvalidShape("Lfm3Vl conv_gated src OOB".to_owned())
                        })?;
                    let k_idx = kh.saturating_mul(SPATIAL_CONV_K).saturating_add(kw);
                    for (c, (dst, &sv)) in dst_row.iter_mut().zip(src_row.iter()).enumerate() {
                        let w = spatial_dw
                            .get(c.saturating_mul(9).saturating_add(k_idx))
                            .copied()
                            .ok_or_else(|| {
                                Error::InvalidShape("Lfm3Vl spatial_dw weight OOB".to_owned())
                            })?;
                        *dst = sv.mul_add(w, *dst);
                    }
                }
            }
            // Multiply by middle gate: cur = middle * conv_out
            let mid_base = out_p.saturating_mul(d.saturating_mul(3)).saturating_add(d);
            let mid_row = scratch
                .conv_proj
                .get(mid_base..mid_base.saturating_add(d))
                .ok_or_else(|| Error::InvalidShape("Lfm3Vl middle gate OOB".to_owned()))?;
            for (dst, &m) in dst_row.iter_mut().zip(mid_row.iter()) {
                *dst *= m;
            }
        }
    }

    linear_rows_simd(
        out_proj,
        &scratch.conv_spatial,
        num_patches,
        &mut scratch.op_out,
    )
}

struct Lfm3VlScratch {
    norm_buf: Vec<f32>,
    conv_proj: Vec<f32>,
    conv_gated: Vec<f32>,
    conv_spatial: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    op_out: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    scores: Vec<f32>,
}

impl Lfm3VlScratch {
    fn new(num_patches: usize, d: usize, kv_stride: usize, inter: usize) -> Self {
        let nd = num_patches.saturating_mul(d);
        Self {
            norm_buf: vec![0.0_f32; nd],
            conv_proj: vec![0.0_f32; nd.saturating_mul(3)],
            conv_gated: vec![0.0_f32; nd],
            conv_spatial: vec![0.0_f32; nd],
            q: vec![0.0_f32; nd],
            k: vec![0.0_f32; num_patches.saturating_mul(kv_stride)],
            v: vec![0.0_f32; num_patches.saturating_mul(kv_stride)],
            attn_out: vec![0.0_f32; nd],
            op_out: vec![0.0_f32; nd],
            mlp_gate: vec![0.0_f32; num_patches.saturating_mul(inter)],
            mlp_up: vec![0.0_f32; num_patches.saturating_mul(inter)],
            scores: vec![0.0_f32; num_patches],
        }
    }
}

fn meta_usize_opt(store: &GgufMappedStore, key: &str) -> Option<usize> {
    match store.metadata().get(key) {
        Some(GgufMetadataValue::U32(v)) => match usize::try_from(*v) {
            Ok(n) => Some(n),
            Err(err) => {
                tracing::debug!(key, error = %err, "Lfm3Vl U32 metadata overflow");
                None
            }
        },
        Some(GgufMetadataValue::U64(v)) => match usize::try_from(*v) {
            Ok(n) => Some(n),
            Err(err) => {
                tracing::debug!(key, error = %err, "Lfm3Vl U64 metadata overflow");
                None
            }
        },
        Some(GgufMetadataValue::I32(v)) if *v >= 0 => match usize::try_from(*v) {
            Ok(n) => Some(n),
            Err(err) => {
                tracing::debug!(key, error = %err, "Lfm3Vl I32 metadata overflow");
                None
            }
        },
        _ => None,
    }
}

fn meta_f32_opt(store: &GgufMappedStore, key: &str) -> Option<f32> {
    match store.metadata().get(key) {
        Some(GgufMetadataValue::F32(v)) => Some(*v),
        _ => None,
    }
}

fn parse_f32_array3(store: &GgufMappedStore, key: &str, default: [f32; 3]) -> [f32; 3] {
    let Some(GgufMetadataValue::Array(items)) = store.metadata().get(key) else {
        return default;
    };
    if items.len() != 3 {
        return default;
    }
    let mut out = default;
    for (slot, item) in out.iter_mut().zip(items.iter()) {
        if let GgufMetadataValue::F32(v) = item {
            *slot = *v;
        }
    }
    out
}

fn fold_gguf_conv2d_patch_to_hwc(
    w0: &[f32],
    w1: Option<&[f32]>,
    d: usize,
    p: usize,
) -> Result<Vec<f32>> {
    let pp = p.saturating_mul(p);
    let static_dim = pp.saturating_mul(RGB_CHANNELS);
    let expected = d.saturating_mul(static_dim);
    let mut folded = vec![0.0_f32; expected];
    for o in 0..d {
        let dst_base = o.saturating_mul(static_dim);
        for c in 0..RGB_CHANNELS {
            let src_plane = o
                .saturating_mul(RGB_CHANNELS)
                .saturating_add(c)
                .saturating_mul(pp);
            for py in 0..p {
                for px in 0..p {
                    let src_idx = src_plane
                        .saturating_add(py.saturating_mul(p))
                        .saturating_add(px);
                    let dst_idx = dst_base
                        .saturating_add(
                            py.saturating_mul(p)
                                .saturating_add(px)
                                .saturating_mul(RGB_CHANNELS),
                        )
                        .saturating_add(c);
                    let v0 = w0
                        .get(src_idx)
                        .copied()
                        .ok_or_else(|| Error::InvalidShape("Lfm3Vl patch w0 OOB".to_owned()))?;
                    let v1 = match w1 {
                        Some(second) => second
                            .get(src_idx)
                            .copied()
                            .ok_or_else(|| Error::InvalidShape("Lfm3Vl patch w1 OOB".to_owned()))?,
                        None => 0.0_f32,
                    };
                    let slot = folded
                        .get_mut(dst_idx)
                        .ok_or_else(|| Error::InvalidShape("Lfm3Vl patch folded OOB".to_owned()))?;
                    *slot = v0 + v1;
                }
            }
        }
    }
    Ok(folded)
}

/// Load a complete [`Lfm3VlVisionEncoder`] from an `lfm3vl` GGUF `mmproj` store.
///
/// # Errors
/// Returns [`Error`] if metadata or any required tensor is missing or mismatched.
pub fn load_lfm3_vision_from_gguf(store: &GgufMappedStore) -> Result<Lfm3VlVisionEncoder> {
    let patch_size = meta_usize_opt(store, "clip.vision.patch_size").ok_or_else(|| {
        Error::Config("Missing clip.vision.patch_size in lfm3vl mmproj".to_owned())
    })?;
    let spatial_merge_size = meta_usize_opt(store, "clip.vision.spatial_merge_size").unwrap_or(2);
    let hidden_size = meta_usize_opt(store, "clip.vision.embedding_length").ok_or_else(|| {
        Error::Config("Missing clip.vision.embedding_length in lfm3vl mmproj".to_owned())
    })?;
    let intermediate_size =
        meta_usize_opt(store, "clip.vision.feed_forward_length").ok_or_else(|| {
            Error::Config("Missing clip.vision.feed_forward_length in lfm3vl mmproj".to_owned())
        })?;
    let num_layers = meta_usize_opt(store, "clip.vision.block_count").ok_or_else(|| {
        Error::Config("Missing clip.vision.block_count in lfm3vl mmproj".to_owned())
    })?;
    let num_heads = meta_usize_opt(store, "clip.vision.attention.head_count").ok_or_else(|| {
        Error::Config("Missing clip.vision.attention.head_count in lfm3vl mmproj".to_owned())
    })?;
    let num_kv_heads =
        meta_usize_opt(store, "clip.vision.attention.head_count_kv").unwrap_or(num_heads);
    let projection_dim = meta_usize_opt(store, "clip.vision.projection_dim").ok_or_else(|| {
        Error::Config("Missing clip.vision.projection_dim in lfm3vl mmproj".to_owned())
    })?;
    let layer_norm_eps = meta_f32_opt(store, "clip.vision.attention.layer_norm_epsilon")
        .unwrap_or(LFM3_VISION_DEFAULT_EPS);

    let config = Lfm3VlVisionConfig {
        patch_size,
        spatial_merge_size,
        hidden_size,
        intermediate_size,
        num_layers,
        num_heads,
        num_kv_heads,
        projection_dim,
        layer_norm_eps,
        rope_theta: LFM3_VISION_DEFAULT_ROPE_THETA,
        image_mean: parse_f32_array3(
            store,
            "clip.vision.image_mean",
            LFM3_VISION_DEFAULT_IMAGE_MEAN,
        ),
        image_std: parse_f32_array3(
            store,
            "clip.vision.image_std",
            LFM3_VISION_DEFAULT_IMAGE_STD,
        ),
    };
    config.validate()?;

    let d = config.hidden_size;
    let inter = config.intermediate_size;
    let head_dim = config.head_dim();
    let kv_dim = config.num_kv_heads.saturating_mul(head_dim);
    let static_dim = patch_size
        .saturating_mul(patch_size)
        .saturating_mul(RGB_CHANNELS);
    let w0 =
        load_gguf_tensor_f32_exact(store, "v.patch_embd.weight", d.saturating_mul(static_dim))?;
    let w1 = load_gguf_optional_f32(store, "v.patch_embd.weight.1", d.saturating_mul(static_dim))?;
    let folded_patch = fold_gguf_conv2d_patch_to_hwc(&w0, w1.as_deref(), d, patch_size)?;
    let patch_proj_static = Linear::new(static_dim, d, folded_patch, None);
    let embedding_norm = load_gguf_tensor_f32_exact(store, "v.embedding_norm.weight", d)?;

    let mut layers = Vec::with_capacity(config.num_layers);
    for l in 0..config.num_layers {
        let bp = format!("v.blk.{l}");
        let ln1 = load_gguf_tensor_f32_exact(store, &format!("{bp}.ln1.weight"), d)?;
        let ln2 = load_gguf_tensor_f32_exact(store, &format!("{bp}.ln2.weight"), d)?;
        let operator = if store
            .tensors()
            .contains_key(&format!("{bp}.conv2d_in_proj.weight"))
        {
            let in_proj = load_gguf_linear(
                store,
                &format!("{bp}.conv2d_in_proj"),
                d,
                d.saturating_mul(3),
            )?;
            let spatial_dw = load_gguf_tensor_f32_exact(
                store,
                &format!("{bp}.conv2d_spatial.weight"),
                d.saturating_mul(9),
            )?;
            let out_proj = load_gguf_linear(store, &format!("{bp}.conv2d_out_proj"), d, d)?;
            Lfm3VlVisionOperator::ShortConv2d {
                in_proj,
                spatial_dw,
                out_proj,
            }
        } else {
            let q_proj = load_gguf_linear(store, &format!("{bp}.attn_q"), d, d)?;
            let k_proj = load_gguf_linear(store, &format!("{bp}.attn_k"), d, kv_dim)?;
            let v_proj = load_gguf_linear(store, &format!("{bp}.attn_v"), d, kv_dim)?;
            let o_proj = load_gguf_linear(store, &format!("{bp}.attn_out"), d, d)?;
            let q_norm =
                load_gguf_tensor_f32_exact(store, &format!("{bp}.attn_q_norm.weight"), head_dim)?;
            let k_norm =
                load_gguf_tensor_f32_exact(store, &format!("{bp}.attn_k_norm.weight"), head_dim)?;
            Lfm3VlVisionOperator::Attention {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
            }
        };
        let mlp = Lfm3SwiGluMlp {
            gate: load_gguf_linear(store, &format!("{bp}.ffn_gate"), d, inter)?,
            up: load_gguf_linear(store, &format!("{bp}.ffn_up"), d, inter)?,
            down: load_gguf_linear(store, &format!("{bp}.ffn_down"), inter, d)?,
        };
        layers.push(Lfm3VlVisionLayer {
            ln1,
            operator,
            ln2,
            mlp,
        });
    }

    let mm_input_norm_w = load_gguf_tensor_f32_exact(store, "mm.input_norm.weight", d)?;
    let mm_input_norm_b = load_gguf_tensor_f32_exact(store, "mm.input_norm.bias", d)?;
    let merged_dim = d
        .saturating_mul(spatial_merge_size)
        .saturating_mul(spatial_merge_size);
    let mm_fc1 = load_gguf_linear(store, "mm.0", merged_dim, merged_dim)?;
    let mm_fc2 = load_gguf_linear(store, "mm.2", merged_dim, projection_dim)?;

    Ok(Lfm3VlVisionEncoder {
        config,
        patch_proj_static,
        embedding_norm,
        layers,
        mm_input_norm_w,
        mm_input_norm_b,
        mm_fc1,
        mm_fc2,
    })
}
