//! GPU compute acceleration for checkpoint [`crate::loader::multimodal_loader::VisionTower`] (`L172.D.1`, `L180.E`).
//!
//! Caches persistent device weights directly on [`crate::loader::multimodal_loader::VisionTower`]
//! (`CKPT_VISION_TOWER_CACHE`) and records patch stem, positional embeddings, all `ViT` blocks, layer
//! blending, and `embed_vision` projection into a single command-recorder submission (`1` submit).

use std::sync::Arc;

use flm_common::{Error, Result, Shape};
use flm_ops::{
    kernels::{GemmF32Spec, GemmLayout},
    registry::KernelRegistry,
    tensor::GpuTensor,
};
use gpu_compute::ComputeDevice;

use super::{
    VitRopeMode,
    device_cache::{
        CachedDeviceTensor, WeakDeviceWeightCache, WeightDigestBuilder, record_vit_submission,
    },
    gpu::{
        is_cpu_device, record_compute_barrier, record_elementwise_unary, record_gemm_step,
        submit_and_wait_recorder,
    },
    pad_or_slice_f32,
    tower_gpu::{LinearDeviceWeights, get_or_upload_ones, record_cached_linear_no_barrier},
    usize_to_f32_nonneg,
};

const RGB_CHANNELS: usize = 3;
const CKPT_VISION_DIGEST_TAG: u64 = 0x434B_5054_5654_3031;

static CKPT_VISION_TOWER_CACHE: WeakDeviceWeightCache<CheckpointVisionTowerDeviceWeights> =
    WeakDeviceWeightCache::new();

pub(crate) fn prune_ckpt_vision_tower_cache() -> usize {
    CKPT_VISION_TOWER_CACHE.prune_and_count()
}

#[derive(Debug, Clone, Copy)]
struct PatchGridDims {
    width: usize,
    patch_size: usize,
    grid_h: usize,
    grid_w: usize,
}

#[derive(Debug)]
pub(crate) struct CheckpointVisionTowerDeviceWeights {
    stem: LinearDeviceWeights,
    pos_embed: Option<CachedDeviceTensor>,
    eye: CachedDeviceTensor,
    embed_vision: CachedDeviceTensor,
}

pub(crate) fn encode_rgb_with_optional_registry(
    projector: &crate::modules::vision::VisionPatchProjector,
    registry: Option<&KernelRegistry>,
    exact_rgb: &[f32],
    target_w: usize,
    target_h: usize,
) -> Result<Vec<f32>> {
    if let Some(crate::loader::multimodal_loader::VisionTowerExecution::Checkpoint(tower)) =
        crate::loader::multimodal_loader::lookup_vision_tower_execution(projector)
        && !tower.blocks.is_empty()
    {
        return match registry {
            Some(reg) => tower.forward_gpu(reg, exact_rgb, target_w, target_h),
            None => tower.forward_cpu(exact_rgb, target_w, target_h),
        };
    }
    match registry {
        Some(reg) => projector
            .project_gpu(reg, exact_rgb, target_w, target_h)
            .map_err(|e| Error::Config(e.to_string())),
        None => projector
            .project(exact_rgb, target_w, target_h)
            .map_err(|e| Error::Config(e.to_string())),
    }
}

/// Encode pre-resampled RGB pixels `[target_h, target_w, 3]` directly into a GPU-resident
/// `[num_patches, hidden_size]` [`GpuTensor`] via checkpoint `VisionTower` or `VisionPatchProjector` (`L180.E`).
///
/// # Errors
/// Returns [`Error`] if dimensions mismatch or GPU recording/submission fails.
pub fn encode_rgb_tensor_with_registry(
    projector: &crate::modules::vision::VisionPatchProjector,
    registry: &KernelRegistry,
    exact_rgb: &[f32],
    target_w: usize,
    target_h: usize,
) -> Result<GpuTensor> {
    if let Some(crate::loader::multimodal_loader::VisionTowerExecution::Checkpoint(tower)) =
        crate::loader::multimodal_loader::lookup_vision_tower_execution(projector)
        && !tower.blocks.is_empty()
    {
        return tower.forward_tensor_gpu(registry, exact_rgb, target_w, target_h);
    }
    projector
        .project_tensor_gpu(registry, exact_rgb, target_w, target_h)
        .map_err(|e| Error::Config(e.to_string()))
}

pub(crate) fn extract_checkpoint_rgb_patches(
    rgb_image: &[f32],
    width: usize,
    patch_size: usize,
    grid_h: usize,
    grid_w: usize,
) -> Result<Vec<f32>> {
    let dims = PatchGridDims {
        width,
        patch_size,
        grid_h,
        grid_w,
    };
    let num_patches = dims.grid_h * dims.grid_w;
    let patch_dim = dims.patch_size * dims.patch_size * RGB_CHANNELS;
    let patch_row_len = dims.patch_size * RGB_CHANNELS;
    let mut flat_patches = vec![0.0_f32; num_patches * patch_dim];
    for py in 0..dims.grid_h {
        for px in 0..dims.grid_w {
            let p_idx = py * dims.grid_w + px;
            for y_in in 0..dims.patch_size {
                let img_y = py * dims.patch_size + y_in;
                let src_off = (img_y * dims.width + px * dims.patch_size) * RGB_CHANNELS;
                let dst_off = p_idx * patch_dim + y_in * patch_row_len;
                let src_r = rgb_image
                    .get(src_off..src_off + patch_row_len)
                    .ok_or_else(|| {
                        Error::InvalidShape("checkpoint RGB patch src out of bounds".to_owned())
                    })?;
                let dst_r = flat_patches
                    .get_mut(dst_off..dst_off + patch_row_len)
                    .ok_or_else(|| {
                        Error::InvalidShape("checkpoint RGB patch dst out of bounds".to_owned())
                    })?;
                dst_r.copy_from_slice(src_r);
            }
        }
    }
    Ok(flat_patches)
}

impl crate::loader::multimodal_loader::VisionTower {
    fn get_or_upload_tower_weights(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        num_patches: usize,
    ) -> Result<Arc<CheckpointVisionTowerDeviceWeights>> {
        let patch_dim = self.patch_size * self.patch_size * RGB_CHANNELS;
        let mut d = WeightDigestBuilder::new(CKPT_VISION_DIGEST_TAG);
        d.push_usize(self.patch_size);
        d.push_usize(self.d_vit);
        d.push_usize(self.hidden_size);
        d.push_usize(num_patches);
        d.push_f32_slice(&self.input_proj_weight);
        d.push_opt_f32_slice(self.std_bias.as_deref());
        d.push_opt_f32_slice(self.pos_embed.as_deref());
        d.push_f32_slice(&self.embed_vision_weight);

        CKPT_VISION_TOWER_CACHE.get_or_try_insert_with(dev, d.finish(), || {
            let stem_w = CachedDeviceTensor::upload_f32(
                dev,
                Shape::from([self.d_vit, patch_dim]),
                &self.input_proj_weight,
                false,
            )?;
            let stem_b = match self.std_bias.as_ref() {
                Some(b) => Some(CachedDeviceTensor::upload_f32(
                    dev,
                    Shape::from([1, self.d_vit]),
                    b,
                    false,
                )?),
                None => None,
            };
            let pos_embed = match self.pos_embed.as_ref() {
                Some(pos) if !pos.is_empty() => {
                    let pos_vec = pad_or_slice_f32(pos, num_patches * self.d_vit, 0.0);
                    Some(CachedDeviceTensor::upload_f32(
                        dev,
                        Shape::from([num_patches, self.d_vit]),
                        &pos_vec,
                        false,
                    )?)
                }
                _ => None,
            };
            let mut eye_vec = vec![0.0_f32; self.d_vit * self.d_vit];
            for i in 0..self.d_vit {
                *eye_vec.get_mut(i * self.d_vit + i).ok_or_else(|| {
                    Error::InvalidShape("checkpoint identity matrix index out of bounds".to_owned())
                })? = 1.0;
            }
            let eye = CachedDeviceTensor::upload_f32(
                dev,
                Shape::from([self.d_vit, self.d_vit]),
                &eye_vec,
                false,
            )?;
            let embed_vision = CachedDeviceTensor::upload_f32(
                dev,
                Shape::from([self.hidden_size, self.d_vit]),
                &self.embed_vision_weight,
                false,
            )?;
            Ok(CheckpointVisionTowerDeviceWeights {
                stem: LinearDeviceWeights {
                    weight: stem_w,
                    bias: stem_b,
                },
                pos_embed,
                eye,
                embed_vision,
            })
        })
    }

    /// Evaluates the checkpoint [`crate::loader::multimodal_loader::VisionTower`] on GPU in a
    /// single command submission (`L172.D.1`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`Error`] if image dimensions mismatch `patch_size` or GPU dispatch fails.
    pub fn forward_gpu(
        &self,
        registry: &KernelRegistry,
        rgb_image: &[f32],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>> {
        if self.patch_size == 0
            || !width.is_multiple_of(self.patch_size)
            || !height.is_multiple_of(self.patch_size)
        {
            return Err(Error::InvalidShape(format!(
                "invalid image dimensions {width}x{height} for patch_size {}",
                self.patch_size
            )));
        }
        let expected_len = width * height * RGB_CHANNELS;
        if rgb_image.len() != expected_len {
            return Err(Error::InvalidShape(format!(
                "rgb_image length {} != expected {expected_len}",
                rgb_image.len()
            )));
        }
        let grid_w = width.div_euclid(self.patch_size);
        let grid_h = height.div_euclid(self.patch_size);
        if grid_h * grid_w == 0 || self.d_vit == 0 || self.hidden_size == 0 {
            return Ok(Vec::new());
        }
        let out_gpu = self.forward_tensor_gpu(registry, rgb_image, width, height)?;
        out_gpu.read_f32()
    }

    /// Evaluates the checkpoint [`crate::loader::multimodal_loader::VisionTower`] on GPU and
    /// returns a GPU-resident [`GpuTensor`] after a single command submission (`L180.E`).
    ///
    /// # Errors
    /// Returns [`Error`] if image dimensions mismatch `patch_size` or GPU recording/submission fails.
    pub fn forward_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        rgb_image: &[f32],
        width: usize,
        height: usize,
    ) -> Result<GpuTensor> {
        if self.patch_size == 0
            || !width.is_multiple_of(self.patch_size)
            || !height.is_multiple_of(self.patch_size)
        {
            return Err(Error::InvalidShape(format!(
                "invalid image dimensions {width}x{height} for patch_size {}",
                self.patch_size
            )));
        }
        let expected_len = width * height * RGB_CHANNELS;
        if rgb_image.len() != expected_len {
            return Err(Error::InvalidShape(format!(
                "rgb_image length {} != expected {expected_len}",
                rgb_image.len()
            )));
        }
        let grid_w = width.div_euclid(self.patch_size);
        let grid_h = height.div_euclid(self.patch_size);
        let num_patches = grid_h * grid_w;
        let patch_dim = self.patch_size * self.patch_size * RGB_CHANNELS;

        let flat_patches =
            extract_checkpoint_rgb_patches(rgb_image, width, self.patch_size, grid_h, grid_w)?;
        let dev = &registry.device;
        let is_cpu = is_cpu_device(dev);
        let tw = self.get_or_upload_tower_weights(dev, num_patches)?;
        let ones_t1 = get_or_upload_ones(dev, num_patches)?;
        let patches_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([num_patches.max(1), patch_dim.max(1)]),
            &flat_patches,
        )?;
        let h_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([num_patches.max(1), self.d_vit.max(1)]),
        )?;
        let block_out = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([num_patches.max(1), self.d_vit.max(1)]),
        )?;
        let out_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([num_patches.max(1), self.hidden_size.max(1)]),
        )?;

        let inv_layers = 1.0_f32 / usize_to_f32_nonneg(self.blocks.len().max(1));
        let keep_scale = 1.0_f32 - inv_layers;
        let eye_gpu = tw.eye.to_gpu_tensor(dev);
        let embed_w_gpu = tw.embed_vision.to_gpu_tensor(dev);

        let mut keep = Vec::new();
        let mut rec = dev
            .recorder()
            .map_err(|e| Error::Compute(format!("Checkpoint VisionTower recorder failed: {e}")))?;

        record_cached_linear_no_barrier(
            rec.as_mut(),
            registry,
            &tw.stem,
            (&patches_gpu, &ones_t1, &h_gpu),
            (num_patches, self.d_vit, patch_dim, 0.0),
            &mut keep,
        )?;
        if !is_cpu {
            record_compute_barrier(rec.as_mut())?;
        }
        if let Some(ref pos_c) = tw.pos_embed {
            let pos_gpu = pos_c.to_gpu_tensor(dev);
            record_elementwise_unary(rec.as_mut(), registry.add.as_ref(), &pos_gpu, &h_gpu, 1.0)?;
            keep.push(pos_gpu);
        }

        for block in &self.blocks {
            block.record_block_into_gpu(
                rec.as_mut(),
                registry,
                &h_gpu,
                &block_out,
                (grid_h, grid_w, VitRopeMode::Enabled),
                &mut keep,
            )?;
            record_gemm_step(
                rec.as_mut(),
                registry,
                &block_out,
                &eye_gpu,
                &h_gpu,
                GemmF32Spec::new(num_patches, self.d_vit, self.d_vit, GemmLayout::NN)
                    .with_alpha_beta(inv_layers, keep_scale),
            )?;
        }

        record_gemm_step(
            rec.as_mut(),
            registry,
            &h_gpu,
            &embed_w_gpu,
            &out_gpu,
            GemmF32Spec::new(num_patches, self.hidden_size, self.d_vit, GemmLayout::NT),
        )?;

        submit_and_wait_recorder(rec)?;
        record_vit_submission(1);
        keep.extend([patches_gpu, ones_t1, h_gpu, block_out, eye_gpu, embed_w_gpu]);
        drop(keep);
        Ok(out_gpu)
    }
}
