//! Multi-layer [`VisionEncoder`], [`VisionPatchMerger`], and persistent single-submit GPU
//! execution for [`VisionPatchProjector`] / [`VisionPatchMerger`] / [`VisionEncoder`] (`L180.E`).

use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use flm_common::Shape;
use flm_ops::{
    kernels::{GemmF32Spec, GemmLayout},
    registry::{KernelRegistry, dispatch_with},
    tensor::GpuTensor,
};
use gpu_compute::{ComputeDevice, Dispatch, layout::ShaderType, recorder::CommandRecorder};

use super::{
    RGB_CHANNELS, VisionArchitecture, VisionError, VisionFrameCache, VisionPatchProjector,
    VisionTransformerBlock, compute_image_perceptual_digest,
};
use crate::modules::vision_transformer::{
    VIT_RMSNORM_EPS, VitRopeMode,
    checkpoint_tower_gpu::extract_checkpoint_rgb_patches,
    device_cache::{
        CachedDeviceTensor, WeakDeviceWeightCache, WeightDigestBuilder,
        get_or_compile_spatial_unshuffle_2d, record_vit_submission,
    },
    dot_slice,
    gpu::{
        checked_u32, is_cpu_device, record_compute_barrier, record_elementwise_unary,
        record_gemm_step, record_rmsnorm_rows, submit_and_wait_recorder, to_vision_err,
    },
    pad_or_slice_f32, rms_norm_row,
    tower_gpu::{LinearDeviceWeights, get_or_upload_ones, record_cached_linear_no_barrier},
};

const MERGER_TOKEN_CHUNK_SIZE: usize = 16;
const UNSHUFFLE_WORKGROUP_SIZE: u32 = 64;
const PROJECTOR_DIGEST_TAG: u64 = 0x5650_5052_4F4A_3031;
const PATCH_MERGER_DIGEST_TAG: u64 = 0x5650_4D52_4752_3031;
const VISION_ENCODER_POS_TAG: u64 = 0x5645_4E43_504F_5331;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct SpatialGridParams {
    grid_h: u32,
    grid_w: u32,
    hidden_size: u32,
    scale: u32,
}

#[derive(Debug)]
struct PatchMergerDeviceWeights {
    ln_q: CachedDeviceTensor,
    mlp_fc1: CachedDeviceTensor,
    mlp_fc2: CachedDeviceTensor,
}

static PATCH_MERGER_CACHE: OnceLock<WeakDeviceWeightCache<PatchMergerDeviceWeights>> =
    OnceLock::new();
static VISION_ENCODER_POS_CACHE: OnceLock<WeakDeviceWeightCache<CachedDeviceTensor>> =
    OnceLock::new();

/// `2x2` spatial `PatchMerger` (`RMSNorm -> Linear(4*d_vit -> 4*d_vit) -> GELU -> Linear(4*d_vit -> d_llm)`) (`L115.B.2`).
#[derive(Debug, Clone)]
pub struct VisionPatchMerger {
    /// Input `ViT` hidden dimension (`d_vit`).
    pub d_vit: usize,
    /// Output LLM hidden dimension (`d_llm`).
    pub d_llm: usize,
    /// Spatial merge factor (`2` for `2x2` Qwen-VL/Pixtral, `4` for `4x4` Gemma-3).
    pub merge_size: usize,
    /// Pre-merge `RMSNorm` scale `[d_vit]`.
    pub ln_q_weight: Vec<f32>,
    /// First MLP projection `[merged_dim, merged_dim]` where `merged_dim = merge_size^2 * d_vit`.
    pub mlp_fc1: Vec<f32>,
    /// Second MLP projection `[d_llm, merged_dim]`.
    pub mlp_fc2: Vec<f32>,
}

impl VisionPatchMerger {
    fn get_or_upload_weights(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        merged_dim: usize,
    ) -> flm_common::Result<Arc<PatchMergerDeviceWeights>> {
        let mut d = WeightDigestBuilder::new(PATCH_MERGER_DIGEST_TAG);
        d.push_usize(self.d_vit);
        d.push_usize(self.d_llm);
        d.push_usize(self.merge_size);
        d.push_f32_slice(&self.ln_q_weight);
        d.push_f32_slice(&self.mlp_fc1);
        d.push_f32_slice(&self.mlp_fc2);
        let cache = PATCH_MERGER_CACHE.get_or_init(WeakDeviceWeightCache::new);
        cache.get_or_try_insert_with(dev, d.finish(), || {
            let ln_q_vec = pad_or_slice_f32(&self.ln_q_weight, self.d_vit, 1.0);
            let fc1_vec = pad_or_slice_f32(&self.mlp_fc1, merged_dim * merged_dim, 0.0);
            let fc2_vec = pad_or_slice_f32(&self.mlp_fc2, self.d_llm * merged_dim, 0.0);
            Ok(PatchMergerDeviceWeights {
                ln_q: CachedDeviceTensor::upload_f32(
                    dev,
                    Shape::from([self.d_vit]),
                    &ln_q_vec,
                    false,
                )?,
                mlp_fc1: CachedDeviceTensor::upload_f32(
                    dev,
                    Shape::from([merged_dim, merged_dim]),
                    &fc1_vec,
                    false,
                )?,
                mlp_fc2: CachedDeviceTensor::upload_f32(
                    dev,
                    Shape::from([self.d_llm, merged_dim]),
                    &fc2_vec,
                    false,
                )?,
            })
        })
    }

    fn project_unshuffled_mlp(
        &self,
        unshuffled: &[f32],
        out_h: usize,
        out_w: usize,
        merged_dim: usize,
    ) -> Vec<f32> {
        let num_tokens = out_h * out_w;
        let mut out = vec![0.0_f32; num_tokens * self.d_llm];
        let tok_stride = self.d_llm.max(1);
        let chunk_elems = MERGER_TOKEN_CHUNK_SIZE * tok_stride;
        flm_common::parallel_scoped::scoped_chunks_mut(
            &mut out,
            chunk_elems,
            |chunk_idx, out_chunk| {
                let tok_start = chunk_idx * MERGER_TOKEN_CHUNK_SIZE;
                let mut mid_in = vec![0.0_f32; merged_dim];
                let mut mid = vec![0.0_f32; merged_dim];
                for (local_idx, out_tok) in out_chunk.chunks_exact_mut(tok_stride).enumerate() {
                    let tok_idx = tok_start + local_idx;
                    let src_start = tok_idx * merged_dim;
                    let Some(concat) = unshuffled.get(src_start..src_start + merged_dim) else {
                        continue;
                    };
                    for (i, mid_slot) in mid_in.iter_mut().enumerate() {
                        *mid_slot = dot_slice(concat, &self.mlp_fc1, i * merged_dim);
                    }
                    flm_ops::kernels::elementwise::gelu_slice_cpu(&mut mid, &mid_in);
                    for (d, slot) in out_tok.iter_mut().enumerate() {
                        *slot = dot_slice(&mid, &self.mlp_fc2, d * merged_dim);
                    }
                }
            },
        );
        out
    }

    pub(crate) fn validate_merge_grid(
        &self,
        features_len: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<(usize, usize, usize, usize), VisionError> {
        let m = self.merge_size.max(1);
        if !grid_h.is_multiple_of(m) || !grid_w.is_multiple_of(m) {
            return Err(VisionError::InvalidDimensions {
                width: grid_w,
                height: grid_h,
            });
        }
        let expected = grid_h * grid_w * self.d_vit;
        if features_len != expected {
            return Err(VisionError::DimensionMismatch {
                expected,
                got: features_len,
            });
        }
        Ok((
            m,
            grid_h.div_euclid(m),
            grid_w.div_euclid(m),
            m * m * self.d_vit,
        ))
    }

    fn norm_blocks_2d(
        &self,
        features: &[f32],
        grid_w: usize,
        (m, out_h, out_w, merged_dim): (usize, usize, usize, usize),
    ) -> Result<Vec<f32>, VisionError> {
        let mut normed = Vec::with_capacity(out_h * out_w * merged_dim);
        for oh in 0..out_h {
            for ow in 0..out_w {
                for dh in 0..m {
                    for dw in 0..m {
                        let patch_idx = (oh * m + dh) * grid_w + (ow * m + dw);
                        let start = patch_idx * self.d_vit;
                        let slice = features.get(start..start + self.d_vit).ok_or(
                            VisionError::BufferOutOfBounds {
                                offset: start,
                                len: features.len(),
                            },
                        )?;
                        normed.extend(rms_norm_row(slice, &self.ln_q_weight, VIT_RMSNORM_EPS));
                    }
                }
            }
        }
        Ok(normed)
    }

    /// Merges `[grid_h, grid_w, d_vit]` patch features into `[grid_h / merge_size * grid_w / merge_size, d_llm]`.
    ///
    /// # Errors
    /// Returns [`VisionError`] if `grid_h` or `grid_w` is not divisible by `merge_size`.
    pub fn forward(
        &self,
        features: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<(Vec<f32>, usize, usize), VisionError> {
        let (m, out_h, out_w, merged_dim) =
            self.validate_merge_grid(features.len(), grid_h, grid_w)?;
        let unshuffled = self.norm_blocks_2d(features, grid_w, (m, out_h, out_w, merged_dim))?;
        Ok((
            self.project_unshuffled_mlp(&unshuffled, out_h, out_w, merged_dim),
            out_h,
            out_w,
        ))
    }

    /// Merges `[grid_h, grid_w, d_vit]` patch features on GPU in a single submission (`L115.B.2`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`VisionError`] if dimensions are invalid or GPU dispatch fails.
    pub fn forward_gpu(
        &self,
        registry: &KernelRegistry,
        features: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<(Vec<f32>, usize, usize), VisionError> {
        let (_, out_h, out_w, _) = self.validate_merge_grid(features.len(), grid_h, grid_w)?;
        if out_h * out_w == 0 || self.d_llm == 0 {
            return Ok((Vec::new(), out_h, out_w));
        }
        let dev = &registry.device;
        let feat_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([grid_h * grid_w, self.d_vit]),
            features,
        )
        .map_err(|e| to_vision_err(&e, grid_w, grid_h))?;
        let out_gpu = self.forward_tensor_gpu(registry, &feat_gpu, grid_h, grid_w)?;
        let out = out_gpu
            .read_f32()
            .map_err(|e| to_vision_err(&e, grid_w, grid_h))?;
        Ok((out, out_h, out_w))
    }

    /// Merges a device-resident `[grid_h * grid_w, d_vit]` tensor on GPU in a single submission (`L180.E`).
    ///
    /// # Errors
    /// Returns [`VisionError`] if dimensions mismatch or GPU dispatch fails.
    pub fn forward_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        features_gpu: &GpuTensor,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<GpuTensor, VisionError> {
        let (_, out_h, out_w, _) =
            self.validate_merge_grid(features_gpu.numel(), grid_h, grid_w)?;
        let dev = &registry.device;
        let out_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([(out_h * out_w).max(1), self.d_llm.max(1)]),
        )
        .map_err(|e| to_vision_err(&e, grid_w, grid_h))?;
        let mut keep = Vec::new();
        let mut rec = dev
            .recorder()
            .map_err(|e| VisionError::Compute(format!("VisionPatchMerger recorder failed: {e}")))?;
        self.record_into_gpu(
            rec.as_mut(),
            registry,
            features_gpu,
            &out_gpu,
            (grid_h, grid_w),
            &mut keep,
        )
        .map_err(|e| to_vision_err(&e, grid_w, grid_h))?;
        submit_and_wait_recorder(rec).map_err(|e| to_vision_err(&e, grid_w, grid_h))?;
        record_vit_submission(1);
        drop(keep);
        Ok(out_gpu)
    }

    pub(crate) fn record_into_gpu(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        features_gpu: &GpuTensor,
        out_gpu: &GpuTensor,
        (grid_h, grid_w): (usize, usize),
        keep_alive: &mut Vec<GpuTensor>,
    ) -> flm_common::Result<()> {
        let m = self.merge_size.max(1);
        let out_h = grid_h.div_euclid(m);
        let out_w = grid_w.div_euclid(m);
        let num_patches = grid_h * grid_w;
        let num_out = out_h * out_w;
        let merged_dim = m * m * self.d_vit;
        let dev = &registry.device;

        let mw = self.get_or_upload_weights(dev, merged_dim)?;
        let ln_q_gpu = mw.ln_q.to_gpu_tensor(dev);
        let fc1_gpu = mw.mlp_fc1.to_gpu_tensor(dev);
        let fc2_gpu = mw.mlp_fc2.to_gpu_tensor(dev);

        let normed_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_patches, self.d_vit]))?;
        let unshuffled_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_out, merged_dim]))?;
        let mid_in_gpu = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_out, merged_dim]))?;
        let mid_act_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_out, merged_dim]))?;

        record_rmsnorm_rows(
            rec,
            registry,
            features_gpu,
            &ln_q_gpu,
            &normed_gpu,
            (num_patches, self.d_vit, VIT_RMSNORM_EPS),
        )?;

        if is_cpu_device(dev) {
            let normed_host = normed_gpu.read_f32()?;
            let mut reordered = vec![0.0_f32; num_out * merged_dim];
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let block_idx = oh * out_w + ow;
                    for dh in 0..m {
                        for dw in 0..m {
                            let src_patch = (oh * m + dh) * grid_w + (ow * m + dw);
                            let dst_sub = dh * m + dw;
                            let src_s = src_patch * self.d_vit;
                            let dst_s = block_idx * merged_dim + dst_sub * self.d_vit;
                            if let (Some(src_r), Some(dst_r)) = (
                                normed_host.get(src_s..src_s + self.d_vit),
                                reordered.get_mut(dst_s..dst_s + self.d_vit),
                            ) {
                                dst_r.copy_from_slice(src_r);
                            }
                        }
                    }
                }
            }
            unshuffled_gpu.write_f32(&reordered)?;
        } else {
            let unshuffle_k = get_or_compile_spatial_unshuffle_2d(dev)?;
            let params = SpatialGridParams {
                grid_h: checked_u32(grid_h, "merger grid_h")?,
                grid_w: checked_u32(grid_w, "merger grid_w")?,
                hidden_size: checked_u32(self.d_vit, "merger d_vit")?,
                scale: checked_u32(m, "merger scale")?,
            };
            let patches_u32 = checked_u32(num_patches, "merger num_patches")?;
            dispatch_with(
                rec,
                unshuffle_k.as_ref(),
                Dispatch::x(patches_u32.div_ceil(UNSHUFFLE_WORKGROUP_SIZE)),
                &[normed_gpu.as_buffer_ref(), unshuffled_gpu.as_buffer_ref()],
                &params,
            )
            .map_err(|e| {
                flm_common::Error::Compute(format!("VisionPatchMerger unshuffle_2d failed: {e}"))
            })?;
            record_compute_barrier(rec)?;
        }

        record_gemm_step(
            rec,
            registry,
            &unshuffled_gpu,
            &fc1_gpu,
            &mid_in_gpu,
            GemmF32Spec::new(num_out, merged_dim, merged_dim, GemmLayout::NT),
        )?;
        record_elementwise_unary(
            rec,
            registry.gelu_tanh.as_ref(),
            &mid_in_gpu,
            &mid_act_gpu,
            1.0,
        )?;
        record_gemm_step(
            rec,
            registry,
            &mid_act_gpu,
            &fc2_gpu,
            out_gpu,
            GemmF32Spec::new(num_out, self.d_llm, merged_dim, GemmLayout::NT),
        )?;

        keep_alive.extend([
            ln_q_gpu,
            fc1_gpu,
            fc2_gpu,
            normed_gpu,
            unshuffled_gpu,
            mid_in_gpu,
            mid_act_gpu,
        ]);
        Ok(())
    }
}

/// Output tuple from [`VisionEncoder::forward_image`]: `(merged_tokens, out_grid_h, out_grid_w, deepstack_features)`.
pub type VisionEncoderOutput = (Vec<f32>, usize, usize, Vec<Vec<f32>>);

/// Multi-layer Vision Transformer (`VisionEncoder`) (`L115.B.2`).
#[derive(Debug)]
pub struct VisionEncoder {
    /// Vision architecture family.
    pub arch: VisionArchitecture,
    /// Patch stem projector (`Conv2d` / `Conv3d` tubelet stem).
    pub patch_stem: VisionPatchProjector,
    /// Optional learned 2D position embeddings (`SigLIP` / `Gemma-3`).
    pub pos_embed: Option<Vec<f32>>,
    /// Stack of `ViT` self-attention blocks (`visual.blocks.0..N`).
    pub blocks: Vec<VisionTransformerBlock>,
    /// Spatial `PatchMerger` (`2x2` or `4x4`).
    pub merger: VisionPatchMerger,
    /// Indices of blocks whose outputs are extracted for `DeepStack` multi-level injection (`Qwen3-VL`).
    pub deepstack_layer_indices: Vec<usize>,
}

impl VisionEncoder {
    const fn uses_2d_rope(&self) -> bool {
        matches!(
            self.arch,
            VisionArchitecture::Qwen2Vl
                | VisionArchitecture::Qwen3Vl
                | VisionArchitecture::Pixtral
                | VisionArchitecture::Llama4Vision
        )
    }

    /// Runs the complete Vision Transformer tower on CPU (`Stem -> PosEmbed/2D-RoPE -> N ViT Blocks -> PatchMerger`).
    ///
    /// # Errors
    /// Returns [`VisionError`] if image dimensions or weight shapes are invalid.
    pub fn forward_image(
        &self,
        rgb_image: &[f32],
        width: usize,
        height: usize,
    ) -> Result<VisionEncoderOutput, VisionError> {
        let patch_size = self.patch_stem.patch_size;
        let mut h = self.patch_stem.project(rgb_image, width, height)?;
        let (grid_w, grid_h) = (width.div_euclid(patch_size), height.div_euclid(patch_size));
        if let Some(ref pos) = self.pos_embed {
            for (dst, &p) in h.iter_mut().zip(pos.iter().cycle()) {
                *dst += p;
            }
        }
        let use_2d_rope = self.uses_2d_rope();
        let mut deepstack_features = Vec::new();
        for (idx, block) in self.blocks.iter().enumerate() {
            h = block.forward(&h, grid_h, grid_w, use_2d_rope)?;
            if self.deepstack_layer_indices.contains(&idx) {
                let (ds_merged, _, _) = self.merger.forward(&h, grid_h, grid_w)?;
                deepstack_features.push(ds_merged);
            }
        }
        let (merged, out_h, out_w) = self.merger.forward(&h, grid_h, grid_w)?;
        Ok((merged, out_h, out_w, deepstack_features))
    }

    /// Runs the full [`VisionEncoder`] (`Stem -> PosEmbed -> N ViT Blocks -> DeepStack + Merger`)
    /// on GPU in a single command-recorder submission (`L115.B.2`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`VisionError`] if image dimensions or GPU dispatch fails.
    pub fn forward_image_gpu(
        &self,
        registry: &KernelRegistry,
        rgb_image: &[f32],
        width: usize,
        height: usize,
    ) -> Result<VisionEncoderOutput, VisionError> {
        let (merged_gpu, out_h, out_w, ds_gpus) =
            self.forward_tensor_gpu(registry, rgb_image, width, height)?;
        let merged = merged_gpu
            .read_f32()
            .map_err(|e| to_vision_err(&e, width, height))?;
        let mut deepstack_features = Vec::with_capacity(ds_gpus.len());
        for ds in ds_gpus {
            deepstack_features.push(
                ds.read_f32()
                    .map_err(|e| to_vision_err(&e, width, height))?,
            );
        }
        Ok((merged, out_h, out_w, deepstack_features))
    }

    /// Runs the full [`VisionEncoder`] on GPU in a single command submission and returns GPU-resident
    /// output tensors `(merged_gpu, out_grid_h, out_grid_w, deepstack_gpus)` (`L180.E`).
    ///
    /// # Errors
    /// Returns [`VisionError`] if image dimensions or GPU recording/submission fails.
    pub fn forward_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        rgb_image: &[f32],
        width: usize,
        height: usize,
    ) -> Result<(GpuTensor, usize, usize, Vec<GpuTensor>), VisionError> {
        let patch_size = self.patch_stem.patch_size;
        VisionPatchProjector::validate_patch_size(patch_size)?;
        if !width.is_multiple_of(patch_size) || !height.is_multiple_of(patch_size) {
            return Err(VisionError::InvalidDimensions { width, height });
        }
        let expected_image = width * height * RGB_CHANNELS;
        if rgb_image.len() != expected_image {
            return Err(VisionError::DimensionMismatch {
                expected: expected_image,
                got: rgb_image.len(),
            });
        }
        let (grid_w, grid_h) = (width.div_euclid(patch_size), height.div_euclid(patch_size));
        let num_patches = grid_h * grid_w;
        let d_vit = self.patch_stem.hidden_size;
        let (_, out_h, out_w, _) =
            self.merger
                .validate_merge_grid(num_patches * d_vit, grid_h, grid_w)?;

        let dev = &registry.device;
        let mut cur_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([num_patches.max(1), d_vit.max(1)]),
        )
        .map_err(|e| to_vision_err(&e, width, height))?;
        let mut next_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([num_patches.max(1), d_vit.max(1)]),
        )
        .map_err(|e| to_vision_err(&e, width, height))?;
        let out_tokens = (out_h * out_w).max(1);
        let d_llm = self.merger.d_llm.max(1);
        let out_gpu = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([out_tokens, d_llm]))
            .map_err(|e| to_vision_err(&e, width, height))?;

        let rope_mode = if self.uses_2d_rope() {
            VitRopeMode::Enabled
        } else {
            VitRopeMode::Disabled
        };
        let mut ds_gpus = Vec::with_capacity(self.deepstack_layer_indices.len());
        let mut keep = Vec::new();
        let mut rec = dev
            .recorder()
            .map_err(|e| VisionError::Compute(format!("VisionEncoder recorder failed: {e}")))?;

        self.patch_stem.record_project_into_gpu(
            rec.as_mut(),
            registry,
            rgb_image,
            (width, height),
            &cur_gpu,
            &mut keep,
        )?;

        if let Some(ref pos) = self.pos_embed
            && !pos.is_empty()
        {
            let total = num_patches * d_vit;
            let cycled: Vec<f32> = pos.iter().copied().cycle().take(total).collect();
            let mut pd = WeightDigestBuilder::new(VISION_ENCODER_POS_TAG);
            pd.push_usize(num_patches);
            pd.push_usize(d_vit);
            pd.push_f32_slice(pos);
            let pos_cache = VISION_ENCODER_POS_CACHE.get_or_init(WeakDeviceWeightCache::new);
            let pos_c = pos_cache
                .get_or_try_insert_with(dev, pd.finish(), || {
                    CachedDeviceTensor::upload_f32(
                        dev,
                        Shape::from([num_patches, d_vit]),
                        &cycled,
                        false,
                    )
                })
                .map_err(|e| to_vision_err(&e, width, height))?;
            let pos_gpu = pos_c.to_gpu_tensor(dev);
            record_elementwise_unary(rec.as_mut(), registry.add.as_ref(), &pos_gpu, &cur_gpu, 1.0)
                .map_err(|e| to_vision_err(&e, width, height))?;
            keep.push(pos_gpu);
        }

        for (idx, block) in self.blocks.iter().enumerate() {
            block
                .record_block_into_gpu(
                    rec.as_mut(),
                    registry,
                    &cur_gpu,
                    &next_gpu,
                    (grid_h, grid_w, rope_mode),
                    &mut keep,
                )
                .map_err(|e| to_vision_err(&e, width, height))?;
            std::mem::swap(&mut cur_gpu, &mut next_gpu);
            if self.deepstack_layer_indices.contains(&idx) {
                let ds_out =
                    GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([out_tokens, d_llm]))
                        .map_err(|e| to_vision_err(&e, width, height))?;
                self.merger
                    .record_into_gpu(
                        rec.as_mut(),
                        registry,
                        &cur_gpu,
                        &ds_out,
                        (grid_h, grid_w),
                        &mut keep,
                    )
                    .map_err(|e| to_vision_err(&e, width, height))?;
                ds_gpus.push(ds_out);
            }
        }

        self.merger
            .record_into_gpu(
                rec.as_mut(),
                registry,
                &cur_gpu,
                &out_gpu,
                (grid_h, grid_w),
                &mut keep,
            )
            .map_err(|e| to_vision_err(&e, width, height))?;

        submit_and_wait_recorder(rec).map_err(|e| to_vision_err(&e, width, height))?;
        record_vit_submission(1);
        keep.extend([cur_gpu, next_gpu]);
        drop(keep);
        Ok((out_gpu, out_h, out_w, ds_gpus))
    }

    /// Evaluates [`Self::forward_image`] with perceptual frame deduplication (`B.58`).
    ///
    /// # Errors
    /// Returns [`VisionError`] if image dimensions or weight shapes are invalid.
    pub fn forward_image_cached(
        &self,
        rgb_image: &[f32],
        width: usize,
        height: usize,
        cache: &mut VisionFrameCache,
    ) -> Result<(VisionEncoderOutput, bool), VisionError> {
        let digest = compute_image_perceptual_digest(rgb_image, width, height);
        if let Some(existing) = cache.lookup(digest, width, height).cloned() {
            cache.hits += 1;
            return Ok((existing, true));
        }
        cache.misses += 1;
        let out = self.forward_image(rgb_image, width, height)?;
        cache.insert(digest, width, height, out.clone());
        Ok((out, false))
    }
}

impl VisionPatchProjector {
    fn get_or_upload_projector_weights(
        &self,
        dev: &Arc<ComputeDeviceRef>,
        patch_dim: usize,
    ) -> Result<Arc<LinearDeviceWeights>, VisionError> {
        let expected_w = self.hidden_size * patch_dim;
        if self.weights.len() < expected_w {
            return Err(VisionError::DimensionMismatch {
                expected: expected_w,
                got: self.weights.len(),
            });
        }
        if let Some(ref b) = self.bias
            && b.len() < self.hidden_size
        {
            return Err(VisionError::DimensionMismatch {
                expected: self.hidden_size,
                got: b.len(),
            });
        }
        let mut d = WeightDigestBuilder::new(PROJECTOR_DIGEST_TAG);
        d.push_usize(self.patch_size);
        d.push_usize(self.hidden_size);
        d.push_f32_slice(&self.weights);
        d.push_opt_f32_slice(self.bias.as_deref());
        self.device_cache
            .get_or_try_insert_with(dev, d.finish(), || {
                let w_slice = self.weights.get(..expected_w).ok_or_else(|| {
                    flm_common::Error::InvalidShape("projector weights slice OOB".to_owned())
                })?;
                let weight = CachedDeviceTensor::upload_f32(
                    dev,
                    Shape::from([self.hidden_size, patch_dim]),
                    w_slice,
                    false,
                )?;
                let bias = match self.bias.as_ref() {
                    Some(b) => {
                        let b_slice = b.get(..self.hidden_size).ok_or_else(|| {
                            flm_common::Error::InvalidShape("projector bias slice OOB".to_owned())
                        })?;
                        Some(CachedDeviceTensor::upload_f32(
                            dev,
                            Shape::from([1, self.hidden_size]),
                            b_slice,
                            false,
                        )?)
                    }
                    None => None,
                };
                Ok(LinearDeviceWeights { weight, bias })
            })
            .map_err(|e| VisionError::Compute(e.to_string()))
    }

    pub(crate) fn record_project_into_gpu(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        image: &[f32],
        (width, height): (usize, usize),
        out_gpu: &GpuTensor,
        keep_alive: &mut Vec<GpuTensor>,
    ) -> Result<(), VisionError> {
        Self::validate_patch_size(self.patch_size)?;
        if !width.is_multiple_of(self.patch_size) || !height.is_multiple_of(self.patch_size) {
            return Err(VisionError::InvalidDimensions { width, height });
        }
        let expected_image = width * height * RGB_CHANNELS;
        if image.len() != expected_image {
            return Err(VisionError::DimensionMismatch {
                expected: expected_image,
                got: image.len(),
            });
        }
        let patches_x = width.div_euclid(self.patch_size);
        let patches_y = height.div_euclid(self.patch_size);
        let num_patches = patches_x * patches_y;
        let patch_dim = self.patch_size * self.patch_size * RGB_CHANNELS;

        let flat_patches =
            extract_checkpoint_rgb_patches(image, width, self.patch_size, patches_y, patches_x)
                .map_err(|e| to_vision_err(&e, width, height))?;
        let dev = &registry.device;
        let lw = self.get_or_upload_projector_weights(dev, patch_dim)?;
        let ones_t1 =
            get_or_upload_ones(dev, num_patches).map_err(|e| to_vision_err(&e, width, height))?;
        let patches_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([num_patches.max(1), patch_dim.max(1)]),
            &flat_patches,
        )
        .map_err(|e| to_vision_err(&e, width, height))?;

        record_cached_linear_no_barrier(
            rec,
            registry,
            &lw,
            (&patches_gpu, &ones_t1, out_gpu),
            (num_patches, self.hidden_size, patch_dim, 0.0),
            keep_alive,
        )
        .map_err(|e| to_vision_err(&e, width, height))?;
        if !is_cpu_device(dev) {
            record_compute_barrier(rec).map_err(|e| to_vision_err(&e, width, height))?;
        }
        keep_alive.extend([patches_gpu, ones_t1]);
        Ok(())
    }

    /// Projects `image` patches to `[num_patches, hidden_size]` on GPU in a single submission,
    /// returning a GPU-resident [`GpuTensor`] (`L180.E`).
    ///
    /// # Errors
    /// Returns [`VisionError`] if dimensions are invalid or GPU dispatch fails.
    pub fn project_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        image: &[f32],
        width: usize,
        height: usize,
    ) -> Result<GpuTensor, VisionError> {
        Self::validate_patch_size(self.patch_size)?;
        if !width.is_multiple_of(self.patch_size) || !height.is_multiple_of(self.patch_size) {
            return Err(VisionError::InvalidDimensions { width, height });
        }
        let expected_image = width * height * RGB_CHANNELS;
        if image.len() != expected_image {
            return Err(VisionError::DimensionMismatch {
                expected: expected_image,
                got: image.len(),
            });
        }
        let patches_x = width.div_euclid(self.patch_size);
        let patches_y = height.div_euclid(self.patch_size);
        let num_patches = patches_x * patches_y;
        let dev = &registry.device;
        let out_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([num_patches.max(1), self.hidden_size.max(1)]),
        )
        .map_err(|e| to_vision_err(&e, width, height))?;
        if num_patches == 0 || self.hidden_size == 0 {
            return Ok(out_gpu);
        }
        let mut keep = Vec::new();
        let mut rec = dev.recorder().map_err(|e| {
            VisionError::Compute(format!("VisionPatchProjector recorder failed: {e}"))
        })?;
        self.record_project_into_gpu(
            rec.as_mut(),
            registry,
            image,
            (width, height),
            &out_gpu,
            &mut keep,
        )?;
        submit_and_wait_recorder(rec).map_err(|e| to_vision_err(&e, width, height))?;
        record_vit_submission(1);
        drop(keep);
        Ok(out_gpu)
    }

    /// Extracts patches and projects them to `hidden_size` on GPU in a single submission with
    /// persistent cached device weights (`L115.B.2`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`VisionError`] if dimensions are invalid or GPU dispatch fails.
    pub fn project_gpu(
        &self,
        registry: &KernelRegistry,
        image: &[f32],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>, VisionError> {
        Self::validate_patch_size(self.patch_size)?;
        if !width.is_multiple_of(self.patch_size) || !height.is_multiple_of(self.patch_size) {
            return Err(VisionError::InvalidDimensions { width, height });
        }
        let expected_image = width * height * RGB_CHANNELS;
        if image.len() != expected_image {
            return Err(VisionError::DimensionMismatch {
                expected: expected_image,
                got: image.len(),
            });
        }
        let num_patches = width.div_euclid(self.patch_size) * height.div_euclid(self.patch_size);
        if num_patches == 0 || self.hidden_size == 0 {
            return Ok(Vec::new());
        }
        let out_gpu = self.project_tensor_gpu(registry, image, width, height)?;
        out_gpu
            .read_f32()
            .map_err(|e| to_vision_err(&e, width, height))
    }
}

type ComputeDeviceRef = dyn ComputeDevice;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_ops::registry::KernelRegistry;

    use super::*;

    #[test]
    fn test_vision_patch_merger_forward_gpu_matches_forward_4x4_grid() -> flm_common::Result<()> {
        let d_vit = 4;
        let d_llm = 6;
        let merge_size = 2;
        let merged_dim = merge_size * merge_size * d_vit;
        let merger = VisionPatchMerger {
            d_vit,
            d_llm,
            merge_size,
            ln_q_weight: vec![1.0_f32; d_vit],
            mlp_fc1: (0..(merged_dim * merged_dim))
                .map(|i| f32::from(u16::try_from(i + 1).expect("test idx fits u16")) * 0.03_f32)
                .collect(),
            mlp_fc2: (0..(d_llm * merged_dim))
                .map(|i| f32::from(u16::try_from(i + 1).expect("test idx fits u16")) * 0.02_f32)
                .collect(),
        };
        let grid_h = 4;
        let grid_w = 4;
        let features: Vec<f32> = (0..(grid_h * grid_w * d_vit))
            .map(|i| {
                (f32::from(u16::try_from(i).expect("test idx fits u16")) * 0.17_f32).sin() + 0.5_f32
            })
            .collect();
        let device: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let registry = KernelRegistry::new(device)?;

        let (cpu_out, cpu_h, cpu_w) = merger
            .forward(&features, grid_h, grid_w)
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        let (gpu_out, gpu_h, gpu_w) = merger
            .forward_gpu(&registry, &features, grid_h, grid_w)
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        assert_eq!((cpu_h, cpu_w), (2, 2));
        assert_eq!((gpu_h, gpu_w), (2, 2));
        assert_eq!(cpu_out.len(), gpu_out.len());
        for (a, b) in cpu_out.iter().zip(gpu_out.iter()) {
            let tol = 1e-5_f32 * a.abs().max(1.0);
            assert!((a - b).abs() <= tol, "4x4 merger mismatch: {a} vs {b}");
        }
        Ok(())
    }
}
