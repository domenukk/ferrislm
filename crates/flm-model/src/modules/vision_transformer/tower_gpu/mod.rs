//! GPU compute acceleration for [`VisionTower`], [`crate::vision::block::VisionBlock`], and [`VisionMerger`] (`L172.D.1`, `L180.E`).
//!
//! Stores persistent device weights keyed by `(Weak<dyn ComputeDevice>, digest)` and records
//! patch embedding, positional embeddings, all `VisionBlock` layers, post-norm, `pixel_unshuffle`,
//! and [`VisionMerger`] into a single command-recorder submission (`1` submission per image, `0`
//! warm weight upload bytes).

mod block;

use std::sync::Arc;

use flm_common::{Error, Result, Shape};
use flm_ops::{
    kernels::{
        GemmF32Spec, GemmLayout,
        pixel_unshuffle::{
            PIXEL_UNSHUFFLE_WORKGROUP_SIZE, PixelUnshuffleParams, PixelUnshuffleReduce,
            pixel_unshuffle_cpu,
        },
    },
    registry::{KernelRegistry, dispatch_with},
    tensor::GpuTensor,
};
use gpu_compute::{ComputeDevice, Dispatch, recorder::CommandRecorder};

use super::{
    VIT_RMSNORM_EPS,
    device_cache::{
        CachedDeviceTensor, WeakDeviceWeightCache, WeightDigestBuilder, record_vit_submission,
    },
    gpu::{
        checked_u32, is_cpu_device, record_compute_barrier, record_elementwise_unary,
        record_gemm_step, record_gemm_step_no_barrier, record_rmsnorm_rows,
        submit_and_wait_recorder,
    },
    pad_or_slice_f32,
};
use crate::{
    modules::Linear,
    vision::{VisionMerger, VisionTower, generate_grid_coords},
};

const LINEAR_DIGEST_TAG: u64 = 0x5649_535F_4C49_4E31;
const ONES_DIGEST_TAG: u64 = 0x5649_535F_4F4E_4553;
const VMERGER_DIGEST_TAG: u64 = 0x5649_535F_4D52_4731;
const VMERGER_SCRATCH_TAG: u64 = 0x5649_535F_4D53_4331;
const VTOWER_AUX_DIGEST_TAG: u64 = 0x5649_535F_5457_5231;
const VTOWER_SCRATCH_TAG: u64 = 0x5649_535F_5453_4331;
const POST_NORM_DIGEST_XOR: u64 = 0x77;

#[derive(Debug)]
pub(crate) struct LinearDeviceWeights {
    pub(crate) weight: CachedDeviceTensor,
    pub(crate) bias: Option<CachedDeviceTensor>,
}

#[derive(Debug)]
struct VisionMergerMlpScratch {
    norm_out: CachedDeviceTensor,
    inter_in: CachedDeviceTensor,
    inter_act: CachedDeviceTensor,
}

#[derive(Debug)]
struct VisionTowerScratch {
    cur: CachedDeviceTensor,
    next: CachedDeviceTensor,
    merged: CachedDeviceTensor,
}

static LINEAR_CACHE: WeakDeviceWeightCache<LinearDeviceWeights> = WeakDeviceWeightCache::new();
static ONES_CACHE: WeakDeviceWeightCache<CachedDeviceTensor> =
    WeakDeviceWeightCache::new_untracked();
static VMERGER_NORM_CACHE: WeakDeviceWeightCache<CachedDeviceTensor> = WeakDeviceWeightCache::new();
static VMERGER_SCRATCH_CACHE: WeakDeviceWeightCache<VisionMergerMlpScratch> =
    WeakDeviceWeightCache::new_untracked();
static VTOWER_AUX_CACHE: WeakDeviceWeightCache<CachedDeviceTensor> = WeakDeviceWeightCache::new();
static VTOWER_SCRATCH_CACHE: WeakDeviceWeightCache<VisionTowerScratch> =
    WeakDeviceWeightCache::new_untracked();

pub(crate) fn prune_vision_tower_weight_caches() -> usize {
    ONES_CACHE.prune();
    VMERGER_SCRATCH_CACHE.prune();
    VTOWER_SCRATCH_CACHE.prune();
    LINEAR_CACHE.prune_and_count()
        + VMERGER_NORM_CACHE.prune_and_count()
        + VTOWER_AUX_CACHE.prune_and_count()
        + block::prune_vision_block_caches()
}

pub(crate) fn upload_linear_unpooled(
    dev: &Arc<dyn ComputeDevice>,
    linear: &Linear,
) -> Result<LinearDeviceWeights> {
    let weight = CachedDeviceTensor::upload_f32(
        dev,
        Shape::from([linear.out_features, linear.in_features]),
        &linear.weight,
        false,
    )?;
    let bias = match linear.bias.as_ref() {
        Some(b) => Some(CachedDeviceTensor::upload_f32(
            dev,
            Shape::from([1, linear.out_features]),
            b,
            false,
        )?),
        None => None,
    };
    Ok(LinearDeviceWeights { weight, bias })
}

pub(super) fn push_linear_digest(d: &mut WeightDigestBuilder, linear: &Linear) {
    d.push_usize(linear.in_features);
    d.push_usize(linear.out_features);
    d.push_f32_slice(&linear.weight);
    d.push_opt_f32_slice(linear.bias.as_deref());
}

pub(crate) fn get_or_upload_ones(dev: &Arc<dyn ComputeDevice>, rows: usize) -> Result<GpuTensor> {
    let mut d = WeightDigestBuilder::new(ONES_DIGEST_TAG);
    d.push_usize(rows);
    let cache = &ONES_CACHE;
    let cached = cache.get_or_try_insert_with(dev, d.finish(), || {
        CachedDeviceTensor::upload_f32_uncounted(
            dev,
            Shape::from([rows.max(1), 1]),
            &vec![1.0_f32; rows.max(1)],
        )
    })?;
    Ok(cached.to_gpu_tensor(dev))
}

pub(crate) fn get_or_upload_linear(
    dev: &Arc<dyn ComputeDevice>,
    linear: &Linear,
) -> Result<Arc<LinearDeviceWeights>> {
    let mut d = WeightDigestBuilder::new(LINEAR_DIGEST_TAG);
    push_linear_digest(&mut d, linear);
    let cache = &LINEAR_CACHE;
    cache.get_or_try_insert_with(dev, d.finish(), || upload_linear_unpooled(dev, linear))
}

pub(crate) fn record_cached_linear_no_barrier(
    recorder: &mut dyn CommandRecorder,
    registry: &KernelRegistry,
    lw: &LinearDeviceWeights,
    (in_gpu, ones_t1, out_gpu): (&GpuTensor, &GpuTensor, &GpuTensor),
    (rows, out_features, in_features, beta): (usize, usize, usize, f32),
    keep_alive: &mut Vec<GpuTensor>,
) -> Result<()> {
    let dev = &registry.device;
    let is_cpu = is_cpu_device(dev);
    let w_gpu = lw.weight.to_gpu_tensor(dev);
    if let Some(ref b_cached) = lw.bias {
        let b_gpu = b_cached.to_gpu_tensor(dev);
        record_gemm_step(
            recorder,
            registry,
            in_gpu,
            &w_gpu,
            out_gpu,
            GemmF32Spec::new(rows, out_features, in_features, GemmLayout::NT)
                .with_alpha_beta(1.0, beta),
        )?;
        record_gemm_step_no_barrier(
            recorder,
            registry,
            ones_t1,
            &b_gpu,
            out_gpu,
            GemmF32Spec::new(rows, out_features, 1, GemmLayout::NN).with_alpha_beta(1.0, 1.0),
        )?;
        if !is_cpu {
            keep_alive.push(b_gpu);
        }
    } else {
        record_gemm_step_no_barrier(
            recorder,
            registry,
            in_gpu,
            &w_gpu,
            out_gpu,
            GemmF32Spec::new(rows, out_features, in_features, GemmLayout::NT)
                .with_alpha_beta(1.0, beta),
        )?;
    }
    keep_alive.push(w_gpu);
    Ok(())
}

pub(super) fn record_cached_linear_with_barrier(
    recorder: &mut dyn CommandRecorder,
    registry: &KernelRegistry,
    lw: &LinearDeviceWeights,
    (in_gpu, ones_t1, out_gpu): (&GpuTensor, &GpuTensor, &GpuTensor),
    (rows, out_features, in_features, beta): (usize, usize, usize, f32),
    keep_alive: &mut Vec<GpuTensor>,
) -> Result<()> {
    record_cached_linear_no_barrier(
        recorder,
        registry,
        lw,
        (in_gpu, ones_t1, out_gpu),
        (rows, out_features, in_features, beta),
        keep_alive,
    )?;
    if !is_cpu_device(&registry.device) {
        record_compute_barrier(recorder)?;
    }
    Ok(())
}

pub(crate) fn record_linear_rows_gpu(
    recorder: &mut dyn CommandRecorder,
    registry: &KernelRegistry,
    linear: &Linear,
    in_gpu: &GpuTensor,
    ones_t1: &GpuTensor,
    out_gpu: &GpuTensor,
    (rows, beta): (usize, f32),
) -> Result<Vec<GpuTensor>> {
    let lw = get_or_upload_linear(&registry.device, linear)?;
    let mut held = Vec::with_capacity(2);
    record_cached_linear_with_barrier(
        recorder,
        registry,
        &lw,
        (in_gpu, ones_t1, out_gpu),
        (rows, linear.out_features, linear.in_features, beta),
        &mut held,
    )?;
    Ok(held)
}

fn record_pixel_unshuffle_into(
    recorder: &mut dyn CommandRecorder,
    registry: &KernelRegistry,
    in_gpu: &GpuTensor,
    out_gpu: &GpuTensor,
    (in_rows, in_dim, merge, reduce): (usize, usize, usize, PixelUnshuffleReduce),
) -> Result<()> {
    if is_cpu_device(&registry.device) {
        let in_host = in_gpu.read_f32()?;
        let mut out_host = vec![0.0_f32; out_gpu.numel()];
        pixel_unshuffle_cpu(&in_host, &mut out_host, in_rows, in_dim, merge, reduce)?;
        return out_gpu.write_f32(&out_host);
    }
    let merge_sq = merge.saturating_mul(merge).max(1);
    let num_output_rows = checked_u32(in_rows.div_euclid(merge_sq), "unshuffle out_rows")?;
    let in_dim_u32 = checked_u32(in_dim, "unshuffle in_dim")?;
    let out_dim = reduce.output_dim(in_dim, merge);
    let out_dim_u32 = checked_u32(out_dim, "unshuffle out_dim")?;
    let merge_u32 = checked_u32(merge, "unshuffle merge")?;
    let params = PixelUnshuffleParams {
        num_output_rows,
        in_dim: in_dim_u32,
        out_dim: out_dim_u32,
        merge: merge_u32,
    };
    let kernel = match reduce {
        PixelUnshuffleReduce::None => registry.pixel_unshuffle.as_ref(),
        PixelUnshuffleReduce::Mean => registry.pixel_unshuffle_mean.as_ref(),
    };
    let grid = Dispatch::new(
        out_dim_u32.div_ceil(PIXEL_UNSHUFFLE_WORKGROUP_SIZE),
        num_output_rows,
        1,
    );
    dispatch_with(
        recorder,
        kernel,
        grid,
        &[in_gpu.as_buffer_ref(), out_gpu.as_buffer_ref()],
        &params,
    )
    .map_err(|e| Error::Compute(format!("pixel_unshuffle GPU dispatch failed: {e}")))?;
    record_compute_barrier(recorder)
}

impl VisionMerger {
    /// Execute spatial merger on GPU (`L172.D.1`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Compute`] if slice shapes mismatch or GPU dispatch fails.
    pub fn forward_gpu(
        &self,
        registry: &KernelRegistry,
        merged_tokens: &[f32],
        num_merged_tokens: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let (in_dim, out_dim) = self.in_out_dims();
        if merged_tokens.len() != num_merged_tokens.saturating_mul(in_dim) {
            return Err(Error::InvalidShape(format!(
                "merged_tokens length mismatch: got {}, expected {}",
                merged_tokens.len(),
                num_merged_tokens.saturating_mul(in_dim)
            )));
        }
        if out.len() != num_merged_tokens.saturating_mul(out_dim) {
            return Err(Error::InvalidShape(format!(
                "out_tokens length mismatch: got {}, expected {}",
                out.len(),
                num_merged_tokens.saturating_mul(out_dim)
            )));
        }
        if num_merged_tokens == 0 {
            return Ok(());
        }
        let dev = &registry.device;
        let merged_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([num_merged_tokens, in_dim]),
            merged_tokens,
        )?;
        let out_gpu = self.forward_tensor_gpu(registry, &merged_gpu, num_merged_tokens)?;
        let out_vec = out_gpu.read_f32()?;
        out.copy_from_slice(&out_vec);
        Ok(())
    }

    pub(crate) const fn in_out_dims(&self) -> (usize, usize) {
        match self {
            Self::Mlp { mlp0, mlp2, .. } => (mlp0.in_features, mlp2.out_features),
            Self::Linear { proj } => (proj.in_features, proj.out_features),
        }
    }

    fn prepare_gpu_caches(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        num_merged_tokens: usize,
    ) -> Result<()> {
        drop(get_or_upload_ones(dev, num_merged_tokens)?);
        match self {
            Self::Mlp { norm, mlp0, mlp2 } => {
                let in_dim = mlp0.in_features;
                let inter_dim = mlp0.out_features;
                let mut d = WeightDigestBuilder::new(VMERGER_DIGEST_TAG);
                d.push_f32_slice(norm);
                let norm_cache = &VMERGER_NORM_CACHE;
                drop(norm_cache.get_or_try_insert_with(dev, d.finish(), || {
                    CachedDeviceTensor::upload_f32(dev, Shape::from([in_dim]), norm, false)
                })?);
                let mut sd = WeightDigestBuilder::new(VMERGER_SCRATCH_TAG);
                sd.push_usize(num_merged_tokens);
                sd.push_usize(in_dim);
                sd.push_usize(inter_dim);
                let sc_cache = &VMERGER_SCRATCH_CACHE;
                drop(sc_cache.get_or_try_insert_with(dev, sd.finish(), || {
                    let alloc = |r: usize, c: usize| -> Result<CachedDeviceTensor> {
                        CachedDeviceTensor::upload_f32_uncounted(
                            dev,
                            Shape::from([r.max(1), c.max(1)]),
                            &vec![0.0_f32; r.max(1) * c.max(1)],
                        )
                    };
                    Ok(VisionMergerMlpScratch {
                        norm_out: alloc(num_merged_tokens, in_dim)?,
                        inter_in: alloc(num_merged_tokens, inter_dim)?,
                        inter_act: alloc(num_merged_tokens, inter_dim)?,
                    })
                })?);
                drop(get_or_upload_linear(dev, mlp0)?);
                drop(get_or_upload_linear(dev, mlp2)?);
            }
            Self::Linear { proj } => {
                drop(get_or_upload_linear(dev, proj)?);
            }
        }
        Ok(())
    }

    /// Execute spatial merger on GPU over a device-resident tensor (`L180.E`).
    ///
    /// # Errors
    /// Returns [`Error`] if GPU recording or submission fails.
    pub fn forward_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        merged_gpu: &GpuTensor,
        num_merged_tokens: usize,
    ) -> Result<GpuTensor> {
        let (_, out_dim) = self.in_out_dims();
        let dev = &registry.device;
        self.prepare_gpu_caches(dev, num_merged_tokens)?;
        let out_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_merged_tokens, out_dim]))?;
        let mut keep = Vec::new();
        let mut rec = dev
            .recorder()
            .map_err(|e| Error::Compute(format!("VisionMerger recorder failed: {e}")))?;
        self.record_into_gpu(
            rec.as_mut(),
            registry,
            merged_gpu,
            &out_gpu,
            num_merged_tokens,
            &mut keep,
        )?;
        submit_and_wait_recorder(rec)?;
        record_vit_submission(1);
        drop(keep);
        Ok(out_gpu)
    }

    pub(crate) fn record_into_gpu(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        merged_gpu: &GpuTensor,
        out_gpu: &GpuTensor,
        num_merged_tokens: usize,
        keep_alive: &mut Vec<GpuTensor>,
    ) -> Result<()> {
        let dev = &registry.device;
        let ones_t1 = get_or_upload_ones(dev, num_merged_tokens)?;
        match self {
            Self::Mlp { norm, mlp0, mlp2 } => {
                let in_dim = mlp0.in_features;
                let inter_dim = mlp0.out_features;
                let mut d = WeightDigestBuilder::new(VMERGER_DIGEST_TAG);
                d.push_f32_slice(norm);
                let norm_cache = &VMERGER_NORM_CACHE;
                let norm_w_c = norm_cache.get_or_try_insert_with(dev, d.finish(), || {
                    CachedDeviceTensor::upload_f32(dev, Shape::from([in_dim]), norm, false)
                })?;
                let norm_w_gpu = norm_w_c.to_gpu_tensor(dev);

                let mut sd = WeightDigestBuilder::new(VMERGER_SCRATCH_TAG);
                sd.push_usize(num_merged_tokens);
                sd.push_usize(in_dim);
                sd.push_usize(inter_dim);
                let sc_cache = &VMERGER_SCRATCH_CACHE;
                let sc = sc_cache.get_or_try_insert_with(dev, sd.finish(), || {
                    let alloc = |r: usize, c: usize| -> Result<CachedDeviceTensor> {
                        CachedDeviceTensor::upload_f32_uncounted(
                            dev,
                            Shape::from([r.max(1), c.max(1)]),
                            &vec![0.0_f32; r.max(1) * c.max(1)],
                        )
                    };
                    Ok(VisionMergerMlpScratch {
                        norm_out: alloc(num_merged_tokens, in_dim)?,
                        inter_in: alloc(num_merged_tokens, inter_dim)?,
                        inter_act: alloc(num_merged_tokens, inter_dim)?,
                    })
                })?;
                let norm_out = sc.norm_out.to_gpu_tensor(dev);
                let inter_in = sc.inter_in.to_gpu_tensor(dev);
                let inter_act = sc.inter_act.to_gpu_tensor(dev);
                record_rmsnorm_rows(
                    rec,
                    registry,
                    merged_gpu,
                    &norm_w_gpu,
                    &norm_out,
                    (num_merged_tokens, in_dim, VIT_RMSNORM_EPS),
                )?;
                keep_alive.extend(record_linear_rows_gpu(
                    rec,
                    registry,
                    mlp0,
                    &norm_out,
                    &ones_t1,
                    &inter_in,
                    (num_merged_tokens, 0.0),
                )?);
                record_elementwise_unary(
                    rec,
                    registry.gelu_erf.as_ref(),
                    &inter_in,
                    &inter_act,
                    1.0,
                )?;
                keep_alive.extend(record_linear_rows_gpu(
                    rec,
                    registry,
                    mlp2,
                    &inter_act,
                    &ones_t1,
                    out_gpu,
                    (num_merged_tokens, 0.0),
                )?);
                keep_alive.extend([ones_t1, norm_w_gpu, norm_out, inter_in, inter_act]);
                Ok(())
            }
            Self::Linear { proj } => {
                keep_alive.extend(record_linear_rows_gpu(
                    rec,
                    registry,
                    proj,
                    merged_gpu,
                    &ones_t1,
                    out_gpu,
                    (num_merged_tokens, 0.0),
                )?);
                keep_alive.push(ones_t1);
                Ok(())
            }
        }
    }
}

impl VisionTower {
    /// Forward pass of the full [`VisionTower`] on GPU in a single command submission (`L172.D.1`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Compute`] if dimensions mismatch or GPU dispatch fails.
    pub fn forward_gpu(
        &self,
        registry: &KernelRegistry,
        raw_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>> {
        let num_patches = grid_h.saturating_mul(grid_w);
        let patch_dim = self.config.patch_dim();
        let expected_raw_len = num_patches.saturating_mul(patch_dim);
        if raw_patches.len() != expected_raw_len {
            return Err(Error::InvalidShape(format!(
                "raw_patches length mismatch: got {}, expected {expected_raw_len}",
                raw_patches.len()
            )));
        }
        if num_patches == 0 {
            return Ok(Vec::new());
        }
        let out_gpu = self.forward_tensor_gpu(registry, raw_patches, grid_h, grid_w)?;
        out_gpu.read_f32()
    }

    /// Forward pass of the full [`VisionTower`] returning a GPU-resident [`GpuTensor`] after a
    /// single command submission (`L180.E`).
    ///
    /// # Errors
    /// Returns [`Error`] if dimensions mismatch or GPU recording/submission fails.
    pub fn forward_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        raw_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<GpuTensor> {
        let merge = self.config.spatial_merge_size;
        let coords = generate_grid_coords(grid_h, grid_w, merge)?;
        let num_patches = grid_h.saturating_mul(grid_w);
        let patch_dim = self.config.patch_dim();
        let expected_raw_len = num_patches.saturating_mul(patch_dim);
        if raw_patches.len() != expected_raw_len {
            return Err(Error::InvalidShape(format!(
                "raw_patches length mismatch: got {}, expected {expected_raw_len}",
                raw_patches.len()
            )));
        }

        let dev = &registry.device;
        let hidden_size = self.config.hidden_size;
        let raw_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([num_patches.max(1), patch_dim.max(1)]),
            raw_patches,
        )?;
        let ones_t1 = get_or_upload_ones(dev, num_patches)?;
        let merge_sq = merge.saturating_mul(merge).max(1);
        let num_merged = num_patches.div_euclid(merge_sq);
        let merged_in_dim = self.config.merged_in_features();
        let (_, out_dim) = self.merger.in_out_dims();

        let mut tsd = WeightDigestBuilder::new(VTOWER_SCRATCH_TAG);
        tsd.push_usize(num_patches);
        tsd.push_usize(hidden_size);
        tsd.push_usize(num_merged);
        tsd.push_usize(merged_in_dim);
        let tsc_cache = &VTOWER_SCRATCH_CACHE;
        let tsc = tsc_cache.get_or_try_insert_with(dev, tsd.finish(), || {
            let alloc = |r: usize, c: usize| -> Result<CachedDeviceTensor> {
                CachedDeviceTensor::upload_f32_uncounted(
                    dev,
                    Shape::from([r.max(1), c.max(1)]),
                    &vec![0.0_f32; r.max(1) * c.max(1)],
                )
            };
            Ok(VisionTowerScratch {
                cur: alloc(num_patches, hidden_size)?,
                next: alloc(num_patches, hidden_size)?,
                merged: alloc(num_merged, merged_in_dim)?,
            })
        })?;
        let mut cur_gpu = tsc.cur.to_gpu_tensor(dev);
        let mut next_gpu = tsc.next.to_gpu_tensor(dev);
        let merged_gpu = tsc.merged.to_gpu_tensor(dev);
        let out_gpu = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_merged, out_dim]))?;

        let aux_cache = &VTOWER_AUX_CACHE;
        drop(get_or_upload_linear(dev, &self.patch_embed)?);
        let pos_cached = if let Some(ref pos) = self.pos_embed {
            let pos_padded = pad_or_slice_f32(pos, num_patches * hidden_size, 0.0);
            let mut pd = WeightDigestBuilder::new(VTOWER_AUX_DIGEST_TAG);
            pd.push_usize(num_patches);
            pd.push_usize(hidden_size);
            pd.push_f32_slice(&pos_padded);
            Some(aux_cache.get_or_try_insert_with(dev, pd.finish(), || {
                CachedDeviceTensor::upload_f32(
                    dev,
                    Shape::from([num_patches, hidden_size]),
                    &pos_padded,
                    false,
                )
            })?)
        } else {
            None
        };
        for block in &self.blocks {
            block.prepare_gpu_caches(dev, &coords)?;
        }
        let pn_cached = if let Some(ref post_norm) = self.post_norm {
            let mut pnd = WeightDigestBuilder::new(VTOWER_AUX_DIGEST_TAG ^ POST_NORM_DIGEST_XOR);
            pnd.push_usize(hidden_size);
            pnd.push_f32_slice(post_norm);
            Some(aux_cache.get_or_try_insert_with(dev, pnd.finish(), || {
                CachedDeviceTensor::upload_f32(dev, Shape::from([hidden_size]), post_norm, false)
            })?)
        } else {
            None
        };
        self.merger.prepare_gpu_caches(dev, num_merged)?;

        let mut keep = Vec::new();
        let mut rec = dev
            .recorder()
            .map_err(|e| Error::Compute(format!("VisionTower recorder failed: {e}")))?;

        keep.extend(record_linear_rows_gpu(
            rec.as_mut(),
            registry,
            &self.patch_embed,
            &raw_gpu,
            &ones_t1,
            &cur_gpu,
            (num_patches, 0.0),
        )?);
        if let Some(pos_c) = pos_cached {
            let pos_gpu = pos_c.to_gpu_tensor(dev);
            record_elementwise_unary(rec.as_mut(), registry.add.as_ref(), &pos_gpu, &cur_gpu, 1.0)?;
            keep.push(pos_gpu);
        }

        for block in &self.blocks {
            block.record_into_gpu(
                rec.as_mut(),
                registry,
                &cur_gpu,
                &next_gpu,
                &coords,
                &mut keep,
            )?;
            std::mem::swap(&mut cur_gpu, &mut next_gpu);
        }

        if let Some(pn_c) = pn_cached {
            let pn_gpu = pn_c.to_gpu_tensor(dev);
            record_rmsnorm_rows(
                rec.as_mut(),
                registry,
                &cur_gpu,
                &pn_gpu,
                &next_gpu,
                (num_patches, hidden_size, VIT_RMSNORM_EPS),
            )?;
            std::mem::swap(&mut cur_gpu, &mut next_gpu);
            keep.push(pn_gpu);
        }

        record_pixel_unshuffle_into(
            rec.as_mut(),
            registry,
            &cur_gpu,
            &merged_gpu,
            (num_patches, hidden_size, merge, self.config.merger_reduce),
        )?;
        self.merger.record_into_gpu(
            rec.as_mut(),
            registry,
            &merged_gpu,
            &out_gpu,
            num_merged,
            &mut keep,
        )?;

        submit_and_wait_recorder(rec)?;
        record_vit_submission(1);
        keep.extend([raw_gpu, ones_t1, cur_gpu, next_gpu, merged_gpu]);
        drop(keep);
        Ok(out_gpu)
    }
}
