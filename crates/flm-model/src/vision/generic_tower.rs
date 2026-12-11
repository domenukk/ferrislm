//! Generic composable Vision Transformer + Multimodal Projector execution (`L145.C.1`).
//!
//! Implements the runtime execution half of `docs/design/llama_cpp_parity_ecosystem.md` §5.2–§5.3:
//! - [`VisionLayerNorm`]: CPU layer normalization with scale, optional bias, and epsilon.
//! - [`GenericVisionMerger`]: executes `SpatialMerge2x2`, `PixelShuffle`, `AvgPool2d`,
//!   `PerceiverResampler` / `QFormer`, `Mlp2xGelu`, and `Linear` merger stages.
//! - [`GenericVisionTower`]: executes patch projection, optional learned position embeddings,
//!   standard / 2D-RoPE / windowed 2D-RoPE [`VisionBlock`] stacks, post-norm, and [`GenericVisionMerger`].

use flm_common::{Error, Result};

use crate::{
    modules::Linear,
    vision::{
        block::VisionBlock,
        config::{VisionActFn, VisionConfig},
        projector_registry::{ProjectorKind, VisionBlockKind, VisionTowerSpec},
        tower::generate_grid_coords,
    },
};

/// Default `LayerNorm` epsilon (`1e-6`) used across vision encoders and multimodal projectors.
pub const DEFAULT_VISION_LN_EPS: f32 = 1e-6;

/// Layer normalization (`weight` + optional `bias`, epsilon) for vision towers and mergers (`L145.C.1`).
#[derive(Debug, Clone)]
pub struct VisionLayerNorm {
    /// Per-channel scale weight `[dim]`.
    pub weight: Vec<f32>,
    /// Optional per-channel shift bias `[dim]`.
    pub bias: Option<Vec<f32>>,
    /// Numerical stability epsilon.
    pub eps: f32,
}

impl VisionLayerNorm {
    /// Construct a validated [`VisionLayerNorm`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `weight` is empty or `bias` length mismatches `weight`.
    pub fn new(weight: Vec<f32>, bias: Option<Vec<f32>>, eps: f32) -> Result<Self> {
        if weight.is_empty() {
            return Err(Error::InvalidShape(
                "VisionLayerNorm weight must not be empty".to_owned(),
            ));
        }
        if let Some(ref b) = bias
            && b.len() != weight.len()
        {
            return Err(Error::InvalidShape(format!(
                "VisionLayerNorm bias len {} != weight len {}",
                b.len(),
                weight.len()
            )));
        }
        Ok(Self { weight, bias, eps })
    }

    /// Normalized feature dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.weight.len()
    }

    /// Execute `LayerNorm` on `[rows, dim]` in CPU memory.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `dim != self.dim()` or slice lengths mismatch `rows * dim`.
    pub fn forward_cpu(
        &self,
        input: &[f32],
        output: &mut [f32],
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        if dim != self.weight.len() {
            return Err(Error::InvalidShape(format!(
                "VisionLayerNorm dim mismatch: got {dim}, expected {}",
                self.weight.len()
            )));
        }
        let expected = rows.saturating_mul(dim);
        if input.len() != expected || output.len() != expected {
            return Err(Error::InvalidShape(format!(
                "VisionLayerNorm buffer mismatch: in={}, out={}, expected={expected}",
                input.len(),
                output.len()
            )));
        }
        let inv_dim =
            1.0_f32 / u16::try_from(dim).map_or_else(|_err| f32::from(u16::MAX), f32::from);
        for (row_in, row_out) in input
            .chunks_exact(dim)
            .zip(output.chunks_exact_mut(dim))
            .take(rows)
        {
            let mean = row_in.iter().copied().sum::<f32>() * inv_dim;
            let var = row_in
                .iter()
                .map(|&x| {
                    let diff = x - mean;
                    diff * diff
                })
                .sum::<f32>()
                * inv_dim;
            let inv_std = 1.0_f32 / (var + self.eps).sqrt();
            if let Some(ref b) = self.bias {
                for ((dst, &x), (&w, &bias_v)) in row_out
                    .iter_mut()
                    .zip(row_in.iter())
                    .zip(self.weight.iter().zip(b.iter()))
                {
                    *dst = (x - mean) * inv_std * w + bias_v;
                }
            } else {
                for ((dst, &x), &w) in row_out
                    .iter_mut()
                    .zip(row_in.iter())
                    .zip(self.weight.iter())
                {
                    *dst = (x - mean) * inv_std * w;
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn linear_forward_rows(
    linear: &Linear,
    input: &[f32],
    output: &mut [f32],
    rows: usize,
) -> Result<()> {
    let in_f = linear.in_features;
    let out_f = linear.out_features;
    if input.len() != rows.saturating_mul(in_f) || output.len() != rows.saturating_mul(out_f) {
        return Err(Error::InvalidShape(format!(
            "Linear batch shape mismatch: rows={rows}, in={} (expected {}), out={} (expected {})",
            input.len(),
            rows.saturating_mul(in_f),
            output.len(),
            rows.saturating_mul(out_f)
        )));
    }
    for (src, dst) in input
        .chunks_exact(in_f)
        .zip(output.chunks_exact_mut(out_f))
        .take(rows)
    {
        linear.forward(src, dst);
    }
    Ok(())
}

/// Concrete execution weights for the [`VisionMergerKind`](crate::vision::VisionMergerKind) stage of a [`GenericVisionTower`].
#[derive(Debug, Clone)]
pub enum GenericVisionMerger {
    /// 2D spatial unshuffle followed by optional `LayerNorm` and 2-layer MLP (`SpatialMerge2x2` and `PixelShuffle`).
    SpatialMergeMlp {
        /// Spatial downsampling factor along each of height and width.
        scale_factor: usize,
        /// Optional pre-merger `LayerNorm`.
        norm: Option<VisionLayerNorm>,
        /// First linear projection.
        mlp0: Linear,
        /// Hidden activation function.
        act: VisionActFn,
        /// Second linear projection.
        mlp2: Linear,
    },
    /// 2D spatial average pooling followed by optional `LayerNorm` and `Linear` (`AvgPool2d`).
    AvgPoolLinear {
        /// Spatial pooling kernel size.
        kernel_size: usize,
        /// Optional `LayerNorm`.
        norm: Option<VisionLayerNorm>,
        /// Linear projection.
        proj: Linear,
    },
    /// Learned query cross-attention resampler (`PerceiverResampler` and `QFormer`).
    Resampler {
        /// Learned query vectors `[num_queries, D_v]`.
        queries: Vec<f32>,
        /// Number of query tokens emitted.
        num_queries: usize,
        /// Key/Value projection.
        kv_proj: Linear,
        /// Output projection.
        out_proj: Linear,
        /// Optional output `LayerNorm`.
        norm: Option<VisionLayerNorm>,
    },
    /// 2-layer MLP with no spatial reduction (`Mlp2xGelu`).
    Mlp2x {
        /// Optional pre-merger `LayerNorm`.
        norm: Option<VisionLayerNorm>,
        /// First linear layer.
        fc1: Linear,
        /// Activation function.
        act: VisionActFn,
        /// Second linear layer.
        fc2: Linear,
    },
    /// Single linear projection with no spatial reduction (`Linear`).
    LinearProj {
        /// Optional pre-merger `LayerNorm`.
        norm: Option<VisionLayerNorm>,
        /// Linear projection.
        proj: Linear,
    },
}

fn apply_opt_ln(
    norm: Option<&VisionLayerNorm>,
    x: Vec<f32>,
    rows: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    let Some(ln) = norm else { return Ok(x) };
    let mut normed = vec![0.0_f32; x.len()];
    ln.forward_cpu(&x, &mut normed, rows, dim)?;
    Ok(normed)
}

impl GenericVisionMerger {
    /// Execute the merger stage on `[grid_h * grid_w, hidden_size]` vision patch features,
    /// returning `[expected_tokens, out_hidden_size]`.
    ///
    /// # Errors
    /// Returns [`Error`] if dimensions are incompatible or linear/norm ops fail.
    pub fn forward_cpu(
        &self,
        hidden: &[f32],
        grid_h: usize,
        grid_w: usize,
        hidden_size: usize,
        out_hidden_size: usize,
    ) -> Result<Vec<f32>> {
        let num_patches = grid_h * grid_w;
        if hidden.len() != num_patches * hidden_size {
            return Err(Error::InvalidShape(format!(
                "Merger input length mismatch: expected {}, got {}",
                num_patches * hidden_size,
                hidden.len()
            )));
        }

        match self {
            Self::SpatialMergeMlp {
                scale_factor,
                norm,
                mlp0,
                act,
                mlp2,
            } => {
                let num_merged = num_patches.div_euclid((*scale_factor * *scale_factor).max(1));
                let merged_dim = hidden_size * *scale_factor * *scale_factor;
                let mut unshuffled =
                    spatial_unshuffle_2d(hidden, grid_h, grid_w, hidden_size, *scale_factor)?;
                if let Some(ln) = norm {
                    let ln_dim = ln.dim();
                    let (rows, dim) = if ln_dim == merged_dim {
                        (num_merged, merged_dim)
                    } else if ln_dim == hidden_size {
                        (num_patches, hidden_size)
                    } else {
                        return Err(Error::InvalidShape(format!(
                            "SpatialMergeMlp norm dim {ln_dim} matches neither {merged_dim} nor {hidden_size}"
                        )));
                    };
                    unshuffled = apply_opt_ln(Some(ln), unshuffled, rows, dim)?;
                }
                let inter_dim = mlp0.out_features;
                let mut mid = vec![0.0_f32; num_merged * inter_dim];
                linear_forward_rows(mlp0, &unshuffled, &mut mid, num_merged)?;
                apply_vision_act_in_place(&mut mid, *act);
                let mut out = vec![0.0_f32; num_merged * out_hidden_size];
                linear_forward_rows(mlp2, &mid, &mut out, num_merged)?;
                Ok(out)
            }
            Self::AvgPoolLinear {
                kernel_size,
                norm,
                proj,
            } => {
                if *kernel_size == 0
                    || !grid_h.is_multiple_of(*kernel_size)
                    || !grid_w.is_multiple_of(*kernel_size)
                {
                    return Err(Error::InvalidShape(format!(
                        "AvgPoolLinear(kernel_size={kernel_size}) requires grid ({grid_h}, {grid_w}) divisible by {kernel_size}"
                    )));
                }
                let (out_h, out_w) = (
                    grid_h.div_euclid(*kernel_size),
                    grid_w.div_euclid(*kernel_size),
                );
                let num_pooled = out_h * out_w;
                let area = *kernel_size * *kernel_size;
                let inv_area = 1.0_f32 / f32::from(u16::try_from(area).unwrap_or(1));
                let mut pooled = vec![0.0_f32; num_pooled * hidden_size];
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let dst_idx = (oh * out_w + ow) * hidden_size;
                        for kh in 0..*kernel_size {
                            for kw in 0..*kernel_size {
                                let src_idx = ((oh * *kernel_size + kh) * grid_w
                                    + (ow * *kernel_size + kw))
                                    * hidden_size;
                                if let (Some(dst_slice), Some(src_slice)) = (
                                    pooled.get_mut(dst_idx..dst_idx + hidden_size),
                                    hidden.get(src_idx..src_idx + hidden_size),
                                ) {
                                    for (d_val, &s_val) in
                                        dst_slice.iter_mut().zip(src_slice.iter())
                                    {
                                        *d_val += s_val * inv_area;
                                    }
                                }
                            }
                        }
                    }
                }
                let pooled = apply_opt_ln(norm.as_ref(), pooled, num_pooled, hidden_size)?;
                let mut out = vec![0.0_f32; num_pooled * out_hidden_size];
                linear_forward_rows(proj, &pooled, &mut out, num_pooled)?;
                Ok(out)
            }
            Self::Resampler {
                queries,
                num_queries,
                kv_proj,
                out_proj,
                norm,
            } => {
                if queries.len() != *num_queries * hidden_size {
                    return Err(Error::InvalidShape(format!(
                        "Resampler queries length {} != num_queries ({num_queries}) * hidden_size ({hidden_size})",
                        queries.len()
                    )));
                }
                let mut kv = vec![0.0_f32; num_patches * hidden_size];
                linear_forward_rows(kv_proj, hidden, &mut kv, num_patches)?;
                let d_f32 = f32::from(u16::try_from(hidden_size).unwrap_or(1));
                let scale = 1.0_f32 / d_f32.sqrt();
                let mut attended = vec![0.0_f32; *num_queries * hidden_size];
                let mut scores = vec![0.0_f32; num_patches];
                for (q_row, dst_row) in queries
                    .chunks_exact(hidden_size)
                    .zip(attended.chunks_exact_mut(hidden_size))
                    .take(*num_queries)
                {
                    let mut max_score = f32::NEG_INFINITY;
                    for (k_row, s_out) in kv.chunks_exact(hidden_size).zip(scores.iter_mut()) {
                        let s = q_row
                            .iter()
                            .zip(k_row.iter())
                            .fold(0.0_f32, |acc, (&q, &k)| q.mul_add(k, acc))
                            * scale;
                        *s_out = s;
                        max_score = max_score.max(s);
                    }
                    let mut sum_exp = 0.0_f32;
                    for s in &mut scores {
                        *s = (*s - max_score).exp();
                        sum_exp += *s;
                    }
                    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                    for (&weight, v_row) in scores.iter().zip(kv.chunks_exact(hidden_size)) {
                        let w = weight * inv_sum;
                        for (dst_val, &v_val) in dst_row.iter_mut().zip(v_row.iter()) {
                            *dst_val = w.mul_add(v_val, *dst_val);
                        }
                    }
                }
                let mut out = vec![0.0_f32; *num_queries * out_hidden_size];
                linear_forward_rows(out_proj, &attended, &mut out, *num_queries)?;
                apply_opt_ln(norm.as_ref(), out, *num_queries, out_hidden_size)
            }
            Self::Mlp2x {
                norm,
                fc1,
                act,
                fc2,
            } => {
                let x = apply_opt_ln(norm.as_ref(), hidden.to_vec(), num_patches, hidden_size)?;
                let inter_dim = fc1.out_features;
                let mut mid = vec![0.0_f32; num_patches * inter_dim];
                linear_forward_rows(fc1, &x, &mut mid, num_patches)?;
                apply_vision_act_in_place(&mut mid, *act);
                let mut out = vec![0.0_f32; num_patches * out_hidden_size];
                linear_forward_rows(fc2, &mid, &mut out, num_patches)?;
                Ok(out)
            }
            Self::LinearProj { norm, proj } => {
                let x = apply_opt_ln(norm.as_ref(), hidden.to_vec(), num_patches, hidden_size)?;
                let mut out = vec![0.0_f32; num_patches * out_hidden_size];
                linear_forward_rows(proj, &x, &mut out, num_patches)?;
                Ok(out)
            }
        }
    }
}

fn apply_vision_act_in_place(buf: &mut [f32], act: VisionActFn) {
    for x in buf.iter_mut() {
        let v = *x;
        *x = match act {
            VisionActFn::GeluErf | VisionActFn::GeluTanh => {
                0.5 * v * (1.0 + (0.797_884_6_f32 * (v + 0.044_715_f32 * v * v * v)).tanh())
            }
            VisionActFn::Silu | VisionActFn::Swiglu => v / (1.0 + (-v).exp()),
        };
    }
}

fn spatial_unshuffle_2d(
    input: &[f32],
    grid_h: usize,
    grid_w: usize,
    hidden_size: usize,
    scale: usize,
) -> Result<Vec<f32>> {
    if scale == 0 || !grid_h.is_multiple_of(scale) || !grid_w.is_multiple_of(scale) {
        return Err(Error::InvalidShape(format!(
            "Grid ({grid_h}, {grid_w}) is not divisible by spatial scale factor {scale}"
        )));
    }
    if scale == 1 {
        return Ok(input.to_vec());
    }
    let (merged_h, merged_w) = (grid_h.div_euclid(scale), grid_w.div_euclid(scale));
    let mut out = vec![0.0_f32; input.len()];
    let mut dst_patch = 0usize;
    for bh in 0..merged_h {
        for bw in 0..merged_w {
            for sh in 0..scale {
                for sw in 0..scale {
                    let src_patch = (bh * scale + sh) * grid_w + (bw * scale + sw);
                    if let (Some(dst_slice), Some(src_slice)) = (
                        out.get_mut(dst_patch * hidden_size..(dst_patch + 1) * hidden_size),
                        input.get(src_patch * hidden_size..(src_patch + 1) * hidden_size),
                    ) {
                        dst_slice.copy_from_slice(src_slice);
                    }
                    dst_patch += 1;
                }
            }
        }
    }
    Ok(out)
}

/// Generic composable Vision Transformer + Multimodal Projector tower (`L145.C.1`).
#[derive(Debug, Clone)]
pub struct GenericVisionTower {
    pub(crate) spec: VisionTowerSpec,
    pub(crate) patch_proj: Linear,
    pub(crate) pos_embed: Option<Vec<f32>>,
    pub(crate) blocks: Vec<VisionBlock>,
    pub(crate) post_norm: Option<VisionLayerNorm>,
    pub(crate) merger: GenericVisionMerger,
}

impl GenericVisionTower {
    /// Construct a new [`GenericVisionTower`] and validate weight shapes against [`VisionTowerSpec`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if any stage weight tensor does not match the specification.
    pub fn new(
        spec: VisionTowerSpec,
        patch_proj: Linear,
        pos_embed: Option<Vec<f32>>,
        blocks: Vec<VisionBlock>,
        post_norm: Option<VisionLayerNorm>,
        merger: GenericVisionMerger,
    ) -> Result<Self> {
        let expected_in = spec.patch_embedding.patch_dim();
        let expected_out = spec.config.hidden_size;
        if patch_proj.in_features != expected_in || patch_proj.out_features != expected_out {
            return Err(Error::InvalidShape(format!(
                "GenericVisionTower patch_proj ({}, {}) != expected ({expected_out}, {expected_in})",
                patch_proj.out_features, patch_proj.in_features
            )));
        }
        if blocks.len() != spec.config.num_hidden_layers {
            return Err(Error::InvalidShape(format!(
                "GenericVisionTower blocks len {} != num_hidden_layers {}",
                blocks.len(),
                spec.config.num_hidden_layers
            )));
        }
        if let Some(ref pe) = pos_embed
            && (pe.is_empty() || !pe.len().is_multiple_of(spec.config.hidden_size))
        {
            return Err(Error::InvalidShape(format!(
                "GenericVisionTower pos_embed len {} is not a positive multiple of hidden_size {}",
                pe.len(),
                spec.config.hidden_size
            )));
        }
        Ok(Self {
            spec,
            patch_proj,
            pos_embed,
            blocks,
            post_norm,
            merger,
        })
    }

    /// Construct a lightweight delegate placeholder when an `mmproj` package executes through a
    /// specialized native encoder (`Qwen3VlVisionEncoder` or `Lfm3VlVisionEncoder`) without
    /// duplicating hundreds of megabytes of block weights.
    #[must_use]
    pub(crate) const fn new_native_delegate(
        spec: VisionTowerSpec,
        patch_proj: Linear,
        merger: GenericVisionMerger,
    ) -> Self {
        Self {
            spec,
            patch_proj,
            pos_embed: None,
            blocks: Vec::new(),
            post_norm: None,
            merger,
        }
    }

    /// Return the [`VisionTowerSpec`] describing this tower.
    #[must_use]
    pub const fn spec(&self) -> &VisionTowerSpec {
        &self.spec
    }

    /// Return the [`ProjectorKind`] of this tower.
    #[must_use]
    pub const fn kind(&self) -> ProjectorKind {
        self.spec.kind
    }

    /// Return the [`VisionConfig`] of this tower.
    #[must_use]
    pub const fn config(&self) -> &VisionConfig {
        &self.spec.config
    }

    /// Run only the patch-embedding, transformer block stack, and post-norm stages (stopping
    /// immediately before the merger stage) to return `[grid_h * grid_w, hidden_size]`.
    ///
    /// # Errors
    /// Returns [`Error`] if patch dimensions or grid dimensions are invalid.
    pub fn forward_encoder_only_cpu(
        &self,
        patches: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>> {
        if grid_h == 0 || grid_w == 0 {
            return Err(Error::InvalidShape(format!(
                "Grid dimensions must be non-zero, got ({grid_h}, {grid_w})"
            )));
        }
        let num_patches = grid_h * grid_w;
        let patch_dim = self.spec.patch_embedding.patch_dim();
        if patches.len() != num_patches * patch_dim {
            return Err(Error::InvalidShape(format!(
                "Input patches length {} != num_patches ({num_patches}) * patch_dim ({patch_dim})",
                patches.len()
            )));
        }

        let d = self.spec.config.hidden_size;
        let mut hidden = vec![0.0_f32; num_patches * d];
        linear_forward_rows(&self.patch_proj, patches, &mut hidden, num_patches)?;

        if let Some(ref pe) = self.pos_embed {
            let max_patches = pe.len().div_euclid(d.max(1));
            for (p, dst_row) in hidden.chunks_exact_mut(d).enumerate().take(num_patches) {
                let src_p = (p * max_patches)
                    .div_euclid(num_patches.max(1))
                    .min(max_patches.saturating_sub(1));
                if let Some(src_row) = pe.get(src_p * d..(src_p + 1) * d) {
                    for (dst_val, &src_val) in dst_row.iter_mut().zip(src_row.iter()) {
                        *dst_val += src_val;
                    }
                }
            }
        }

        let merge = self.spec.merger_kind.spatial_merge_factor();
        let coord_merge =
            if merge > 1 && grid_h.is_multiple_of(merge) && grid_w.is_multiple_of(merge) {
                merge
            } else {
                1
            };
        let coords = if self.spec.block_kind.uses_2d_rope() {
            generate_grid_coords(grid_h, grid_w, coord_merge)?
        } else {
            vec![[0u32, 0u32]; num_patches]
        };

        match self.spec.block_kind {
            VisionBlockKind::WindowedRope2dVit { window_size } => {
                let win = window_size.max(1);
                let num_layers = self.blocks.len();
                for (layer_idx, block) in self.blocks.iter().enumerate() {
                    let is_global =
                        layer_idx + 1 == num_layers || (layer_idx + 1).is_multiple_of(4);
                    if is_global || (grid_h <= win && grid_w <= win) {
                        block.forward_cpu(&mut hidden, &coords)?;
                    } else {
                        let mut next_hidden = vec![0.0_f32; num_patches * d];
                        self.run_windowed_block_cpu(
                            block,
                            &hidden,
                            &mut next_hidden,
                            grid_h,
                            grid_w,
                            win,
                        )?;
                        hidden = next_hidden;
                    }
                }
            }
            VisionBlockKind::StandardVit
            | VisionBlockKind::Rope2dVit
            | VisionBlockKind::Llama4VisionVit => {
                for block in &self.blocks {
                    block.forward_cpu(&mut hidden, &coords)?;
                }
            }
        }

        if let Some(ref post_ln) = self.post_norm {
            let mut normed = vec![0.0_f32; num_patches * d];
            post_ln.forward_cpu(&hidden, &mut normed, num_patches, d)?;
            hidden = normed;
        }

        Ok(hidden)
    }

    fn run_windowed_block_cpu(
        &self,
        block: &VisionBlock,
        input: &[f32],
        output: &mut [f32],
        grid_h: usize,
        grid_w: usize,
        win: usize,
    ) -> Result<()> {
        let d = self.spec.config.hidden_size;
        for wh in 0..grid_h.div_ceil(win) {
            let h_start = wh * win;
            let cur_h = (h_start + win).min(grid_h) - h_start;
            for ww in 0..grid_w.div_ceil(win) {
                let w_start = ww * win;
                let cur_w = (w_start + win).min(grid_w) - w_start;
                let win_tokens = cur_h * cur_w;
                let mut win_buf = vec![0.0_f32; win_tokens * d];
                let mut coords = Vec::with_capacity(win_tokens);
                for lh in 0..cur_h {
                    for lw in 0..cur_w {
                        let (gh, gw) = (h_start + lh, w_start + lw);
                        let (local_idx, global_idx) = (lh * cur_w + lw, gh * grid_w + gw);
                        if let (Some(dst), Some(src)) = (
                            win_buf.get_mut(local_idx * d..(local_idx + 1) * d),
                            input.get(global_idx * d..(global_idx + 1) * d),
                        ) {
                            dst.copy_from_slice(src);
                        }
                        coords.push([
                            u32::try_from(gh).map_err(|e| Error::InvalidShape(e.to_string()))?,
                            u32::try_from(gw).map_err(|e| Error::InvalidShape(e.to_string()))?,
                        ]);
                    }
                }
                block.forward_cpu(&mut win_buf, &coords)?;
                for lh in 0..cur_h {
                    for lw in 0..cur_w {
                        let (gh, gw) = (h_start + lh, w_start + lw);
                        let (local_idx, global_idx) = (lh * cur_w + lw, gh * grid_w + gw);
                        if let (Some(dst), Some(src)) = (
                            output.get_mut(global_idx * d..(global_idx + 1) * d),
                            win_buf.get(local_idx * d..(local_idx + 1) * d),
                        ) {
                            dst.copy_from_slice(src);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Execute the full vision tower (patch embedding -> vision blocks -> post-norm -> merger)
    /// on `[grid_h * grid_w, patch_dim]`, returning `[expected_token_count, out_hidden_size]`.
    ///
    /// # Errors
    /// Returns [`Error`] if input dimensions are incompatible with the tower specification.
    pub fn forward_cpu(&self, patches: &[f32], grid_h: usize, grid_w: usize) -> Result<Vec<f32>> {
        let expected_tokens = self.spec().expected_token_count(grid_h, grid_w)?;
        let encoded = self.forward_encoder_only_cpu(patches, grid_h, grid_w)?;
        let merged = self.merger.forward_cpu(
            &encoded,
            grid_h,
            grid_w,
            self.config().hidden_size,
            self.config().out_hidden_size,
        )?;
        let expected_len = expected_tokens * self.config().out_hidden_size;
        if merged.len() != expected_len {
            return Err(Error::InvalidShape(format!(
                "GenericVisionTower '{}' merger output length {} != expected {}",
                self.kind().canonical_name(),
                merged.len(),
                expected_len
            )));
        }
        Ok(merged)
    }
}
