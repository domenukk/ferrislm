//! Vision tower orchestration, spatial merger, and device-only splice.
//!
//! Assembles `ViT` transformer blocks, positional embeddings, spatial merger (`pixel_unshuffle`),
//! and row scattering (`scatter_rows`) for multimodal language models (`docs/design/multimodal_tokenizer.md` §5.3–§5.4).

use flm_common::{Error, Result};
use flm_ops::{
    kernels::{
        elementwise::gelu_erf_cpu,
        norm::rmsnorm_cpu,
        pixel_unshuffle::{PixelUnshuffleReduce, pixel_unshuffle_cpu, pixel_unshuffle_gpu},
        scatter_rows::{scatter_rows_cpu, scatter_rows_gpu},
    },
    tensor::GpuTensor,
};
use flm_safetensors::SafeTensors;
use gpu_compute::kernel::ComputeKernel;

use super::{
    block::VisionBlock,
    config::{VisionActFn, VisionConfig},
};
use crate::{
    arch::namer::{TensorNamer, TensorRole, WeightPart},
    loader::tensors::load_tensor_as_f32,
    modules::Linear,
};

const RMSNORM_EPS: f32 = 1e-6;
const ERR_ZERO_MERGE: &str = "spatial_merge_size must be greater than zero";
const ERR_GRID_MERGE_ALIGNMENT: &str = "grid dimensions must be multiples of spatial_merge_size";
const ERR_RAW_PATCHES_LEN_MISMATCH: &str = "raw_patches length mismatch";
const ERR_MERGED_TOKENS_LEN_MISMATCH: &str = "merged_tokens length mismatch";
const ERR_OUT_TOKENS_LEN_MISMATCH: &str = "out_tokens length mismatch";
const ERR_FUSED_QKV_WEIGHT_LEN: &str = "fused QKV weight length mismatch";
const ERR_FUSED_QKV_BIAS_LEN: &str = "fused QKV bias length mismatch";
const ERR_MISSING_TENSOR: &str = "missing expected tensor in safetensors";

/// Spatial merger architecture variant.
#[derive(Debug, Clone)]
pub enum VisionMerger {
    /// 2-layer MLP with normalization (Qwen2.5-VL style: unshuffle concat -> norm -> mlp0 -> GELU -> mlp2).
    Mlp {
        /// Layer normalization weights (e.g. `visual.merger.ln_q.weight`).
        norm: Vec<f32>,
        /// First dense layer (`merger.mlp.0`).
        mlp0: Linear,
        /// Second dense layer (`merger.mlp.2`).
        mlp2: Linear,
    },
    /// Linear projection (Gemma-3 `SigLIP` style: unshuffle mean-pool -> linear proj).
    Linear {
        /// Projection to language model hidden dimension.
        proj: Linear,
    },
}

impl VisionMerger {
    /// Execute spatial merger on CPU.
    ///
    /// # Arguments
    /// * `merged_tokens`: Flat buffer of merged tokens of shape `[num_merged_tokens, in_dim]`.
    /// * `num_merged_tokens`: Number of merged tokens.
    /// * `out`: Destination buffer of shape `[num_merged_tokens, out_hidden_size]`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if input or output slice lengths mismatch.
    pub fn forward_cpu(
        &self,
        merged_tokens: &[f32],
        num_merged_tokens: usize,
        out: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::Mlp { norm, mlp0, mlp2 } => {
                let in_dim = mlp0.in_features;
                let inter_dim = mlp0.out_features;
                let out_dim = mlp2.out_features;

                let expected_in_len = num_merged_tokens.saturating_mul(in_dim);
                if merged_tokens.len() != expected_in_len {
                    return Err(Error::InvalidShape(format!(
                        "{ERR_MERGED_TOKENS_LEN_MISMATCH}: got {}, expected {expected_in_len}",
                        merged_tokens.len()
                    )));
                }
                let expected_out_len = num_merged_tokens.saturating_mul(out_dim);
                if out.len() != expected_out_len {
                    return Err(Error::InvalidShape(format!(
                        "{ERR_OUT_TOKENS_LEN_MISMATCH}: got {}, expected {expected_out_len}",
                        out.len()
                    )));
                }

                let mut norm_buf = vec![0.0f32; in_dim];
                let mut inter_buf = vec![0.0f32; inter_dim];

                for t in 0..num_merged_tokens {
                    let in_start = t.saturating_mul(in_dim);
                    let in_end = in_start.saturating_add(in_dim);
                    let out_start = t.saturating_mul(out_dim);
                    let out_end = out_start.saturating_add(out_dim);

                    if let (Some(x), Some(dst)) = (
                        merged_tokens.get(in_start..in_end),
                        out.get_mut(out_start..out_end),
                    ) {
                        rmsnorm_cpu(x, norm, RMSNORM_EPS, &mut norm_buf);
                        mlp0.forward(&norm_buf, &mut inter_buf);
                        for v in &mut inter_buf {
                            *v = gelu_erf_cpu(*v);
                        }
                        mlp2.forward(&inter_buf, dst);
                    }
                }
                Ok(())
            }
            Self::Linear { proj } => {
                let in_dim = proj.in_features;
                let out_dim = proj.out_features;

                let expected_in_len = num_merged_tokens.saturating_mul(in_dim);
                if merged_tokens.len() != expected_in_len {
                    return Err(Error::InvalidShape(format!(
                        "{ERR_MERGED_TOKENS_LEN_MISMATCH}: got {}, expected {expected_in_len}",
                        merged_tokens.len()
                    )));
                }
                let expected_out_len = num_merged_tokens.saturating_mul(out_dim);
                if out.len() != expected_out_len {
                    return Err(Error::InvalidShape(format!(
                        "{ERR_OUT_TOKENS_LEN_MISMATCH}: got {}, expected {expected_out_len}",
                        out.len()
                    )));
                }

                for t in 0..num_merged_tokens {
                    let in_start = t.saturating_mul(in_dim);
                    let in_end = in_start.saturating_add(in_dim);
                    let out_start = t.saturating_mul(out_dim);
                    let out_end = out_start.saturating_add(out_dim);

                    if let (Some(x), Some(dst)) = (
                        merged_tokens.get(in_start..in_end),
                        out.get_mut(out_start..out_end),
                    ) {
                        proj.forward(x, dst);
                    }
                }
                Ok(())
            }
        }
    }
}

/// Generate 2D spatial coordinates `[grid_h, grid_w]` for each patch token.
///
/// If `merge > 1`, patches within each `merge x merge` spatial tile are grouped contiguously
/// to align with the input layout expected by [`pixel_unshuffle_cpu`].
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `merge == 0` or if `grid_h` or `grid_w` is not a multiple of `merge`.
pub fn generate_grid_coords(grid_h: usize, grid_w: usize, merge: usize) -> Result<Vec<[u32; 2]>> {
    if merge == 0 {
        return Err(Error::InvalidShape(ERR_ZERO_MERGE.to_owned()));
    }
    if !grid_h.is_multiple_of(merge) || !grid_w.is_multiple_of(merge) {
        return Err(Error::InvalidShape(format!(
            "{ERR_GRID_MERGE_ALIGNMENT}: grid ({grid_h}, {grid_w}) with merge {merge}"
        )));
    }

    let total_patches = grid_h.saturating_mul(grid_w);
    let mut coords = Vec::with_capacity(total_patches);

    let num_blocks_h = grid_h.div_euclid(merge);
    let num_blocks_w = grid_w.div_euclid(merge);

    for bh in 0..num_blocks_h {
        for bw in 0..num_blocks_w {
            for dh in 0..merge {
                for dw in 0..merge {
                    let h = bh.saturating_mul(merge).saturating_add(dh);
                    let w = bw.saturating_mul(merge).saturating_add(dw);
                    let h_u32 = u32::try_from(h).map_err(|e| Error::InvalidShape(e.to_string()))?;
                    let w_u32 = u32::try_from(w).map_err(|e| Error::InvalidShape(e.to_string()))?;
                    coords.push([h_u32, w_u32]);
                }
            }
        }
    }

    Ok(coords)
}

/// Full multimodal vision tower encoder (`ViT` blocks + spatial merger).
#[derive(Debug, Clone)]
pub struct VisionTower {
    /// Vision configuration.
    pub config: VisionConfig,
    /// Patch embedding linear projection (`patch_dim -> hidden_size`).
    pub patch_embed: Linear,
    /// Optional learned positional embedding.
    pub pos_embed: Option<Vec<f32>>,
    /// Stack of transformer blocks.
    pub blocks: Vec<VisionBlock>,
    /// Optional final layer norm (pre-merger).
    pub post_norm: Option<Vec<f32>>,
    /// Spatial merger module.
    pub merger: VisionMerger,
}

impl VisionTower {
    /// Create a new `VisionTower`.
    #[must_use]
    pub const fn new(
        config: VisionConfig,
        patch_embed: Linear,
        pos_embed: Option<Vec<f32>>,
        blocks: Vec<VisionBlock>,
        post_norm: Option<Vec<f32>>,
        merger: VisionMerger,
    ) -> Self {
        Self {
            config,
            patch_embed,
            pos_embed,
            blocks,
            post_norm,
            merger,
        }
    }

    /// Load a `VisionTower` from an open `SafeTensors` archive using an architecture `TensorNamer`.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] or [`Error::InvalidShape`] if any required tensor is missing
    /// or has an unexpected shape or dtype.
    pub fn from_safetensors(
        st: &SafeTensors,
        config: &VisionConfig,
        namer: &dyn TensorNamer,
    ) -> Result<Self> {
        let patch_dim = config.patch_dim();
        let hidden_size = config.hidden_size;

        // 1. Patch embed
        let patch_w_name = namer
            .name(TensorRole::VisionPatchEmbed, WeightPart::Weight)
            .ok_or_else(|| Error::Tensor(format!("{ERR_MISSING_TENSOR}: patch_embed.weight")))?;
        let patch_weight = load_tensor_as_f32(st, patch_w_name.as_str())?;
        let patch_bias =
            if let Some(b_name) = namer.name(TensorRole::VisionPatchEmbed, WeightPart::Biases) {
                if st.desc(b_name.as_str()).is_some() {
                    Some(load_tensor_as_f32(st, b_name.as_str())?)
                } else {
                    None
                }
            } else {
                None
            };
        let patch_embed = Linear::new(patch_dim, hidden_size, patch_weight, patch_bias);

        // 2. Optional pos embed
        let pos_embed =
            if let Some(pos_name) = namer.name(TensorRole::VisionPosEmbed, WeightPart::Weight) {
                if st.desc(pos_name.as_str()).is_some() {
                    Some(load_tensor_as_f32(st, pos_name.as_str())?)
                } else {
                    None
                }
            } else {
                None
            };

        // 3. Blocks
        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            blocks.push(load_vision_block(st, config, namer, l)?);
        }

        // 4. Optional post norm
        let post_norm =
            if let Some(norm_name) = namer.name(TensorRole::VisionFinalNorm, WeightPart::Weight) {
                if st.desc(norm_name.as_str()).is_some() {
                    Some(load_tensor_as_f32(st, norm_name.as_str())?)
                } else {
                    None
                }
            } else {
                None
            };

        // 5. Merger
        let merger = load_vision_merger(st, config, namer)?;

        Ok(Self {
            config: config.clone(),
            patch_embed,
            pos_embed,
            blocks,
            post_norm,
            merger,
        })
    }

    /// Forward pass of the full vision tower on CPU.
    ///
    /// # Arguments
    /// * `raw_patches`: Flattened patch pixels of shape `[grid_h * grid_w, patch_dim]`.
    /// * `grid_h`: Number of patches vertically.
    /// * `grid_w`: Number of patches horizontally.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions or patch counts mismatch.
    pub fn forward_cpu(
        &self,
        raw_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>> {
        let merge = self.config.spatial_merge_size;
        let coords = generate_grid_coords(grid_h, grid_w, merge)?;
        let num_patches = grid_h.saturating_mul(grid_w);
        let patch_dim = self.config.patch_dim();
        let expected_raw_len = num_patches.saturating_mul(patch_dim);

        if raw_patches.len() != expected_raw_len {
            return Err(Error::InvalidShape(format!(
                "{ERR_RAW_PATCHES_LEN_MISMATCH}: got {}, expected {expected_raw_len}",
                raw_patches.len()
            )));
        }

        let hidden_size = self.config.hidden_size;
        let mut tokens = vec![0.0f32; num_patches.saturating_mul(hidden_size)];

        // 1. Patch embedding
        for t in 0..num_patches {
            let p_start = t.saturating_mul(patch_dim);
            let p_end = p_start.saturating_add(patch_dim);
            let t_start = t.saturating_mul(hidden_size);
            let t_end = t_start.saturating_add(hidden_size);

            if let (Some(src), Some(dst)) = (
                raw_patches.get(p_start..p_end),
                tokens.get_mut(t_start..t_end),
            ) {
                self.patch_embed.forward(src, dst);
            }
        }

        // 2. Learned positional embeddings
        if let Some(ref pos) = self.pos_embed {
            for (t_val, p_val) in tokens.iter_mut().zip(pos.iter()) {
                *t_val += *p_val;
            }
        }

        // 3. ViT transformer blocks
        for block in &self.blocks {
            block.forward_cpu(&mut tokens, &coords)?;
        }

        // 4. Final post-layernorm
        if let Some(ref post_norm) = self.post_norm {
            for t in 0..num_patches {
                let t_start = t.saturating_mul(hidden_size);
                let t_end = t_start.saturating_add(hidden_size);
                let mut normed = vec![0.0f32; hidden_size];
                if let Some(row) = tokens.get(t_start..t_end) {
                    rmsnorm_cpu(row, post_norm, RMSNORM_EPS, &mut normed);
                }
                if let Some(dst) = tokens.get_mut(t_start..t_end) {
                    dst.copy_from_slice(&normed);
                }
            }
        }

        // 5. Pixel unshuffle spatial merger
        let merge_sq = merge.saturating_mul(merge);
        let num_merged = num_patches.div_euclid(merge_sq);
        let merged_in_dim = self.config.merged_in_features();
        let mut merged_tokens = vec![0.0f32; num_merged.saturating_mul(merged_in_dim)];

        pixel_unshuffle_cpu(
            &tokens,
            &mut merged_tokens,
            num_patches,
            hidden_size,
            merge,
            self.config.merger_reduce,
        )?;

        // 6. Merger projection / MLP
        let out_dim = self.config.out_hidden_size;
        let mut out = vec![0.0f32; num_merged.saturating_mul(out_dim)];
        self.merger
            .forward_cpu(&merged_tokens, num_merged, &mut out)?;

        Ok(out)
    }

    /// Splice encoded media embeddings directly into residual buffer `dst_h` at `dst_positions`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if slice bounds or positions are invalid.
    pub fn splice_into_residual_cpu(
        &self,
        media_embeddings: &[f32],
        dst_positions: &[u32],
        dst_h: &mut [f32],
    ) -> Result<()> {
        scatter_rows_cpu(
            media_embeddings,
            dst_positions,
            dst_h,
            dst_positions.len(),
            self.config.out_hidden_size,
        )
    }

    /// Dispatches the GPU `pixel_unshuffle` kernel for the spatial merger.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Compute`] if GPU dispatch fails.
    pub fn merger_unshuffle_gpu(
        &self,
        kernel: &dyn ComputeKernel,
        in_tokens: &GpuTensor,
        out_tokens: &GpuTensor,
        in_rows: usize,
    ) -> Result<()> {
        pixel_unshuffle_gpu(
            kernel,
            in_tokens,
            out_tokens,
            in_rows,
            self.config.hidden_size,
            self.config.spatial_merge_size,
            self.config.merger_reduce,
        )
    }

    /// Dispatches the GPU `scatter_rows` kernel to splice media embeddings directly
    /// into residual buffer `dst_h` on device without copying to host memory.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Compute`] if GPU dispatch fails.
    pub fn splice_into_residual_gpu(
        &self,
        kernel: &dyn ComputeKernel,
        media_embeddings: &GpuTensor,
        dst_positions: &GpuTensor,
        dst_h: &GpuTensor,
        num_rows: usize,
    ) -> Result<()> {
        scatter_rows_gpu(
            kernel,
            media_embeddings,
            dst_positions,
            dst_h,
            num_rows,
            self.config.out_hidden_size,
        )
    }
}

fn load_vision_block(
    st: &SafeTensors,
    config: &VisionConfig,
    namer: &dyn TensorNamer,
    l: usize,
) -> Result<VisionBlock> {
    let hidden_size = config.hidden_size;
    let norm1_name = namer
        .name(TensorRole::VisionLayerInputNorm(l), WeightPart::Weight)
        .ok_or_else(|| Error::Tensor(format!("{ERR_MISSING_TENSOR}: norm1 for layer {l}")))?;
    let norm1_weight = load_tensor_as_f32(st, norm1_name.as_str())?;

    let (q_proj, k_proj, v_proj) =
        if let Some(qkv_name) = namer.name(TensorRole::VisionLayerQkvProj(l), WeightPart::Weight) {
            if st.desc(qkv_name.as_str()).is_some() {
                let qkv_weight = load_tensor_as_f32(st, qkv_name.as_str())?;
                let qkv_bias = if let Some(b_name) =
                    namer.name(TensorRole::VisionLayerQkvProj(l), WeightPart::Biases)
                {
                    if st.desc(b_name.as_str()).is_some() {
                        Some(load_tensor_as_f32(st, b_name.as_str())?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                split_fused_qkv(hidden_size, &qkv_weight, qkv_bias.as_deref())?
            } else {
                load_separate_qkv(st, l, hidden_size, namer)?
            }
        } else {
            load_separate_qkv(st, l, hidden_size, namer)?
        };

    let o_name = namer
        .name(TensorRole::VisionLayerOProj(l), WeightPart::Weight)
        .ok_or_else(|| Error::Tensor(format!("{ERR_MISSING_TENSOR}: o_proj for layer {l}")))?;
    let o_weight = load_tensor_as_f32(st, o_name.as_str())?;
    let o_bias =
        if let Some(b_name) = namer.name(TensorRole::VisionLayerOProj(l), WeightPart::Biases) {
            if st.desc(b_name.as_str()).is_some() {
                Some(load_tensor_as_f32(st, b_name.as_str())?)
            } else {
                None
            }
        } else {
            None
        };
    let o_proj = Linear::new(hidden_size, hidden_size, o_weight, o_bias);

    let norm2_name = namer
        .name(
            TensorRole::VisionLayerPostAttentionNorm(l),
            WeightPart::Weight,
        )
        .ok_or_else(|| Error::Tensor(format!("{ERR_MISSING_TENSOR}: norm2 for layer {l}")))?;
    let norm2_weight = load_tensor_as_f32(st, norm2_name.as_str())?;

    let mlp = load_vision_mlp(st, config, namer, l)?;

    Ok(VisionBlock::new(
        config.clone(),
        (norm1_weight, norm2_weight),
        (q_proj, k_proj, v_proj, o_proj),
        mlp,
    ))
}

fn load_vision_mlp(
    st: &SafeTensors,
    config: &VisionConfig,
    namer: &dyn TensorNamer,
    l: usize,
) -> Result<(Linear, Option<Linear>, Linear)> {
    let hidden_size = config.hidden_size;
    let intermediate_size = config.intermediate_size;
    match config.act_fn {
        VisionActFn::Swiglu => {
            let gate_name = namer
                .name(TensorRole::VisionLayerMlpGateProj(l), WeightPart::Weight)
                .ok_or_else(|| {
                    Error::Tensor(format!("{ERR_MISSING_TENSOR}: mlp gate for layer {l}"))
                })?;
            let gate_w = load_tensor_as_f32(st, gate_name.as_str())?;
            let gate_l = Linear::new(hidden_size, intermediate_size, gate_w, None);

            let up_name = namer
                .name(TensorRole::VisionLayerMlpUpProj(l), WeightPart::Weight)
                .ok_or_else(|| {
                    Error::Tensor(format!("{ERR_MISSING_TENSOR}: mlp up for layer {l}"))
                })?;
            let up_w = load_tensor_as_f32(st, up_name.as_str())?;
            let up_l = Linear::new(hidden_size, intermediate_size, up_w, None);

            let down_name = namer
                .name(TensorRole::VisionLayerMlpDownProj(l), WeightPart::Weight)
                .ok_or_else(|| {
                    Error::Tensor(format!("{ERR_MISSING_TENSOR}: mlp down for layer {l}"))
                })?;
            let down_w = load_tensor_as_f32(st, down_name.as_str())?;
            let down_l = Linear::new(intermediate_size, hidden_size, down_w, None);

            Ok((gate_l, Some(up_l), down_l))
        }
        VisionActFn::GeluErf | VisionActFn::GeluTanh | VisionActFn::Silu => {
            let fc1_name = namer
                .name(TensorRole::VisionLayerMlpFc1(l), WeightPart::Weight)
                .ok_or_else(|| {
                    Error::Tensor(format!("{ERR_MISSING_TENSOR}: mlp fc1 for layer {l}"))
                })?;
            let fc1_w = load_tensor_as_f32(st, fc1_name.as_str())?;
            let fc1_bias = if let Some(b_name) =
                namer.name(TensorRole::VisionLayerMlpFc1(l), WeightPart::Biases)
            {
                if st.desc(b_name.as_str()).is_some() {
                    Some(load_tensor_as_f32(st, b_name.as_str())?)
                } else {
                    None
                }
            } else {
                None
            };
            let fc1_l = Linear::new(hidden_size, intermediate_size, fc1_w, fc1_bias);

            let fc2_name = namer
                .name(TensorRole::VisionLayerMlpFc2(l), WeightPart::Weight)
                .ok_or_else(|| {
                    Error::Tensor(format!("{ERR_MISSING_TENSOR}: mlp fc2 for layer {l}"))
                })?;
            let fc2_w = load_tensor_as_f32(st, fc2_name.as_str())?;
            let fc2_bias = if let Some(b_name) =
                namer.name(TensorRole::VisionLayerMlpFc2(l), WeightPart::Biases)
            {
                if st.desc(b_name.as_str()).is_some() {
                    Some(load_tensor_as_f32(st, b_name.as_str())?)
                } else {
                    None
                }
            } else {
                None
            };
            let fc2_l = Linear::new(intermediate_size, hidden_size, fc2_w, fc2_bias);

            Ok((fc1_l, None, fc2_l))
        }
    }
}

fn load_vision_merger(
    st: &SafeTensors,
    config: &VisionConfig,
    namer: &dyn TensorNamer,
) -> Result<VisionMerger> {
    match config.merger_reduce {
        PixelUnshuffleReduce::None => {
            let m_norm_name = namer
                .name(TensorRole::VisionMergerNorm, WeightPart::Weight)
                .ok_or_else(|| {
                    Error::Tensor(format!("{ERR_MISSING_TENSOR}: merger.ln_q.weight"))
                })?;
            let m_norm = load_tensor_as_f32(st, m_norm_name.as_str())?;

            let m0_name = namer
                .name(TensorRole::VisionMergerMlp0, WeightPart::Weight)
                .ok_or_else(|| {
                    Error::Tensor(format!("{ERR_MISSING_TENSOR}: merger.mlp.0.weight"))
                })?;
            let m0_w = load_tensor_as_f32(st, m0_name.as_str())?;
            let m0_bias = if let Some(b_name) =
                namer.name(TensorRole::VisionMergerMlp0, WeightPart::Biases)
            {
                if st.desc(b_name.as_str()).is_some() {
                    Some(load_tensor_as_f32(st, b_name.as_str())?)
                } else {
                    None
                }
            } else {
                None
            };
            let in_feat = config.merged_in_features();
            let m0_out_feat = match m0_w.len().checked_div(in_feat).as_ref() {
                Some(&val) => val,
                None => 0,
            };
            let mlp0 = Linear::new(in_feat, m0_out_feat, m0_w, m0_bias);

            let m2_name = namer
                .name(TensorRole::VisionMergerMlp2, WeightPart::Weight)
                .ok_or_else(|| {
                    Error::Tensor(format!("{ERR_MISSING_TENSOR}: merger.mlp.2.weight"))
                })?;
            let m2_w = load_tensor_as_f32(st, m2_name.as_str())?;
            let m2_bias = if let Some(b_name) =
                namer.name(TensorRole::VisionMergerMlp2, WeightPart::Biases)
            {
                if st.desc(b_name.as_str()).is_some() {
                    Some(load_tensor_as_f32(st, b_name.as_str())?)
                } else {
                    None
                }
            } else {
                None
            };
            let mlp2 = Linear::new(m0_out_feat, config.out_hidden_size, m2_w, m2_bias);

            Ok(VisionMerger::Mlp {
                norm: m_norm,
                mlp0,
                mlp2,
            })
        }
        PixelUnshuffleReduce::Mean => {
            let proj_name = namer
                .name(TensorRole::VisionMergerProj, WeightPart::Weight)
                .ok_or_else(|| {
                    Error::Tensor(format!("{ERR_MISSING_TENSOR}: merger.proj.weight"))
                })?;
            let proj_w = load_tensor_as_f32(st, proj_name.as_str())?;
            let proj_bias = if let Some(b_name) =
                namer.name(TensorRole::VisionMergerProj, WeightPart::Biases)
            {
                if st.desc(b_name.as_str()).is_some() {
                    Some(load_tensor_as_f32(st, b_name.as_str())?)
                } else {
                    None
                }
            } else {
                None
            };
            let proj = Linear::new(
                config.merged_in_features(),
                config.out_hidden_size,
                proj_w,
                proj_bias,
            );
            Ok(VisionMerger::Linear { proj })
        }
    }
}

fn split_fused_qkv(
    hidden_size: usize,
    qkv_weight: &[f32],
    qkv_bias: Option<&[f32]>,
) -> Result<(Linear, Linear, Linear)> {
    let rows_per_proj = hidden_size;
    let total_elements_per_proj = rows_per_proj.saturating_mul(hidden_size);
    let (Some(q_slice), Some(k_slice), Some(v_slice)) = (
        qkv_weight.get(0..total_elements_per_proj),
        qkv_weight.get(total_elements_per_proj..2 * total_elements_per_proj),
        qkv_weight.get(2 * total_elements_per_proj..3 * total_elements_per_proj),
    ) else {
        return Err(Error::InvalidShape(format!(
            "{ERR_FUSED_QKV_WEIGHT_LEN}: got {}, expected {}",
            qkv_weight.len(),
            3 * total_elements_per_proj
        )));
    };
    if qkv_weight.len() != 3 * total_elements_per_proj {
        return Err(Error::InvalidShape(format!(
            "{ERR_FUSED_QKV_WEIGHT_LEN}: got {}, expected {}",
            qkv_weight.len(),
            3 * total_elements_per_proj
        )));
    }

    let q_w = q_slice.to_vec();
    let k_w = k_slice.to_vec();
    let v_w = v_slice.to_vec();

    let (q_b, k_b, v_b) = if let Some(b) = qkv_bias {
        let (Some(qb_s), Some(kb_s), Some(vb_s)) = (
            b.get(0..rows_per_proj),
            b.get(rows_per_proj..2 * rows_per_proj),
            b.get(2 * rows_per_proj..3 * rows_per_proj),
        ) else {
            return Err(Error::InvalidShape(format!(
                "{ERR_FUSED_QKV_BIAS_LEN}: got {}, expected {}",
                b.len(),
                3 * rows_per_proj
            )));
        };
        if b.len() != 3 * rows_per_proj {
            return Err(Error::InvalidShape(format!(
                "{ERR_FUSED_QKV_BIAS_LEN}: got {}, expected {}",
                b.len(),
                3 * rows_per_proj
            )));
        }
        (
            Some(qb_s.to_vec()),
            Some(kb_s.to_vec()),
            Some(vb_s.to_vec()),
        )
    } else {
        (None, None, None)
    };

    Ok((
        Linear::new(hidden_size, hidden_size, q_w, q_b),
        Linear::new(hidden_size, hidden_size, k_w, k_b),
        Linear::new(hidden_size, hidden_size, v_w, v_b),
    ))
}

fn load_separate_qkv(
    st: &SafeTensors,
    layer: usize,
    hidden_size: usize,
    namer: &dyn TensorNamer,
) -> Result<(Linear, Linear, Linear)> {
    let q_name = namer
        .name(TensorRole::VisionLayerQProj(layer), WeightPart::Weight)
        .ok_or_else(|| Error::Tensor(format!("{ERR_MISSING_TENSOR}: q_proj for layer {layer}")))?;
    let k_name = namer
        .name(TensorRole::VisionLayerKProj(layer), WeightPart::Weight)
        .ok_or_else(|| Error::Tensor(format!("{ERR_MISSING_TENSOR}: k_proj for layer {layer}")))?;
    let v_name = namer
        .name(TensorRole::VisionLayerVProj(layer), WeightPart::Weight)
        .ok_or_else(|| Error::Tensor(format!("{ERR_MISSING_TENSOR}: v_proj for layer {layer}")))?;

    let q_w = load_tensor_as_f32(st, q_name.as_str())?;
    let k_w = load_tensor_as_f32(st, k_name.as_str())?;
    let v_w = load_tensor_as_f32(st, v_name.as_str())?;

    let q_b =
        if let Some(b_name) = namer.name(TensorRole::VisionLayerQProj(layer), WeightPart::Biases) {
            if st.desc(b_name.as_str()).is_some() {
                Some(load_tensor_as_f32(st, b_name.as_str())?)
            } else {
                None
            }
        } else {
            None
        };
    let k_b =
        if let Some(b_name) = namer.name(TensorRole::VisionLayerKProj(layer), WeightPart::Biases) {
            if st.desc(b_name.as_str()).is_some() {
                Some(load_tensor_as_f32(st, b_name.as_str())?)
            } else {
                None
            }
        } else {
            None
        };
    let v_b =
        if let Some(b_name) = namer.name(TensorRole::VisionLayerVProj(layer), WeightPart::Biases) {
            if st.desc(b_name.as_str()).is_some() {
                Some(load_tensor_as_f32(st, b_name.as_str())?)
            } else {
                None
            }
        } else {
            None
        };

    Ok((
        Linear::new(hidden_size, hidden_size, q_w, q_b),
        Linear::new(hidden_size, hidden_size, k_w, k_b),
        Linear::new(hidden_size, hidden_size, v_w, v_b),
    ))
}
