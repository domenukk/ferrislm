//! GPU execution bridges for [`GenericVisionTower`] and GPU Mel-frame normalization (`L172.D.1`).

use std::sync::{Arc, Mutex, OnceLock, Weak};

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result, Shape};
use flm_ops::{
    kernels::{GemmF32Spec, GemmLayout},
    registry::{KernelRegistry, dispatch_with},
    tensor::GpuTensor,
};
use gpu_compute::{ComputeDevice, ComputeKernel, Dispatch, KernelId, layout::ShaderType};

use crate::{
    modules::{
        Linear,
        vision_transformer::gpu::{
            checked_u32, is_cpu_device, record_compute_barrier, record_elementwise_unary,
            record_gemm_step, submit_and_wait_recorder,
        },
    },
    vision::{
        GenericVisionMerger, GenericVisionTower,
        block::VisionBlock,
        config::VisionActFn,
        projector_registry::{VisionBlockKind, VisionLayerNorm},
        tower::{VisionMerger, VisionTower, generate_grid_coords},
    },
};

const BRIDGE_WORKGROUP_SIZE: u32 = 64;
const MEL_NORM_EPS: f32 = 1e-5;
const ACT_MODE_GELU_TANH: u32 = 0;
const ACT_MODE_SILU: u32 = 1;

const ID_MEL_FRAME_NORM: KernelId = KernelId::new("multimodal_mel_frame_norm");
const ID_GENERIC_VISION_LN: KernelId = KernelId::new("generic_vision_layernorm");
const ID_GENERIC_VISION_ACT: KernelId = KernelId::new("generic_vision_act");
const ID_GENERIC_UNSHUFFLE_2D: KernelId = KernelId::new("generic_spatial_unshuffle_2d");
const ID_GENERIC_AVG_POOL_2D: KernelId = KernelId::new("generic_avg_pool_2d");
const ID_GENERIC_RESAMPLER_ATTN: KernelId = KernelId::new("generic_resampler_cross_attn");

const ENTRY_MEL_FRAME_NORM: &str = "mel_frame_norm_main";
const ENTRY_GENERIC_VISION_LN: &str = "generic_vision_ln_main";
const ENTRY_GENERIC_VISION_ACT: &str = "generic_vision_act_main";
const ENTRY_GENERIC_UNSHUFFLE_2D: &str = "generic_unshuffle_2d_main";
const ENTRY_GENERIC_AVG_POOL_2D: &str = "generic_avg_pool_2d_main";
const ENTRY_GENERIC_RESAMPLER_ATTN: &str = "generic_resampler_attn_main";

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct MelNormParams {
    num_frames: u32,
    n_mels: u32,
    eps: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct VisionLnParams {
    rows: u32,
    dim: u32,
    has_bias: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct VisionActParams {
    len: u32,
    mode: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct SpatialGridParams {
    grid_h: u32,
    grid_w: u32,
    hidden_size: u32,
    scale: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct ResamplerParams {
    num_queries: u32,
    num_patches: u32,
    hidden_size: u32,
    scale: f32,
}

#[derive(Clone)]
struct MultimodalBridgeKernels {
    mel_norm: Arc<dyn ComputeKernel>,
    vision_ln: Arc<dyn ComputeKernel>,
    vision_act: Arc<dyn ComputeKernel>,
    unshuffle_2d: Arc<dyn ComputeKernel>,
    avg_pool_2d: Arc<dyn ComputeKernel>,
    resampler_attn: Arc<dyn ComputeKernel>,
}

struct WeakMultimodalBridgeKernels {
    mel_norm: Weak<dyn ComputeKernel>,
    vision_ln: Weak<dyn ComputeKernel>,
    vision_act: Weak<dyn ComputeKernel>,
    unshuffle_2d: Weak<dyn ComputeKernel>,
    avg_pool_2d: Weak<dyn ComputeKernel>,
    resampler_attn: Weak<dyn ComputeKernel>,
}

impl WeakMultimodalBridgeKernels {
    fn from_strong(k: &MultimodalBridgeKernels) -> Self {
        Self {
            mel_norm: Arc::downgrade(&k.mel_norm),
            vision_ln: Arc::downgrade(&k.vision_ln),
            vision_act: Arc::downgrade(&k.vision_act),
            unshuffle_2d: Arc::downgrade(&k.unshuffle_2d),
            avg_pool_2d: Arc::downgrade(&k.avg_pool_2d),
            resampler_attn: Arc::downgrade(&k.resampler_attn),
        }
    }

    fn upgrade(&self) -> Option<MultimodalBridgeKernels> {
        Some(MultimodalBridgeKernels {
            mel_norm: self.mel_norm.upgrade()?,
            vision_ln: self.vision_ln.upgrade()?,
            vision_act: self.vision_act.upgrade()?,
            unshuffle_2d: self.unshuffle_2d.upgrade()?,
            avg_pool_2d: self.avg_pool_2d.upgrade()?,
            resampler_attn: self.resampler_attn.upgrade()?,
        })
    }

    fn is_live(&self) -> bool {
        self.mel_norm.strong_count() > 0
            && self.vision_ln.strong_count() > 0
            && self.vision_act.strong_count() > 0
            && self.unshuffle_2d.strong_count() > 0
            && self.avg_pool_2d.strong_count() > 0
            && self.resampler_attn.strong_count() > 0
    }
}

fn compile_bridge_mode(
    device: &dyn ComputeDevice,
    id: KernelId,
    mode: u32,
    entry: &'static str,
) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = flm_ops::shader::multimodal_bridges::Params::builder()
        .workgroup_size(BRIDGE_WORKGROUP_SIZE)
        .mode(mode)
        .build()
        .template();
    let spec = flm_ops::embedded_spirv::resolve_kernel_spec(device, id, entry, Some(&tpl), None);
    device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile {id} failed: {e}")))
}

fn get_or_compile_bridge_kernels(
    device: &Arc<dyn ComputeDevice>,
) -> Result<MultimodalBridgeKernels> {
    type CacheEntry = (Weak<dyn ComputeDevice>, WeakMultimodalBridgeKernels);
    static CACHE: OnceLock<Mutex<Vec<CacheEntry>>> = OnceLock::new();
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = match mutex.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.retain(|(weak, wk)| weak.strong_count() > 0 && wk.is_live());
    let target = Arc::downgrade(device);
    for (weak, wk) in guard.iter() {
        if weak.ptr_eq(&target)
            && let Some(upgraded) = wk.upgrade()
        {
            return Ok(upgraded);
        }
    }
    let compiled = MultimodalBridgeKernels {
        mel_norm: compile_bridge_mode(device.as_ref(), ID_MEL_FRAME_NORM, 0, ENTRY_MEL_FRAME_NORM)?,
        vision_ln: compile_bridge_mode(
            device.as_ref(),
            ID_GENERIC_VISION_LN,
            1,
            ENTRY_GENERIC_VISION_LN,
        )?,
        vision_act: compile_bridge_mode(
            device.as_ref(),
            ID_GENERIC_VISION_ACT,
            2,
            ENTRY_GENERIC_VISION_ACT,
        )?,
        unshuffle_2d: compile_bridge_mode(
            device.as_ref(),
            ID_GENERIC_UNSHUFFLE_2D,
            3,
            ENTRY_GENERIC_UNSHUFFLE_2D,
        )?,
        avg_pool_2d: compile_bridge_mode(
            device.as_ref(),
            ID_GENERIC_AVG_POOL_2D,
            4,
            ENTRY_GENERIC_AVG_POOL_2D,
        )?,
        resampler_attn: compile_bridge_mode(
            device.as_ref(),
            ID_GENERIC_RESAMPLER_ATTN,
            5,
            ENTRY_GENERIC_RESAMPLER_ATTN,
        )?,
    };
    guard.push((target, WeakMultimodalBridgeKernels::from_strong(&compiled)));
    drop(guard);
    Ok(compiled)
}

pub(super) fn normalize_mel_frames_cpu(mel: &mut [f32], n_mels: usize) -> Result<()> {
    let bins_u16 = u16::try_from(n_mels)
        .map_err(|e| Error::Config(format!("n_mels {n_mels} exceeds u16::MAX: {e}")))?;
    let inv_mels = 1.0_f32 / f32::from(bins_u16.max(1));
    for frame in mel.chunks_exact_mut(n_mels) {
        let mean = frame.iter().sum::<f32>() * inv_mels;
        let var = frame
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            * inv_mels;
        let inv_std = 1.0_f32 / (var + MEL_NORM_EPS).sqrt();
        for v in frame.iter_mut() {
            *v = (*v - mean) * inv_std;
        }
    }
    Ok(())
}

pub(super) fn normalize_mel_frames_gpu(
    registry: &KernelRegistry,
    mel: &[f32],
    num_frames: usize,
    n_mels: usize,
) -> Result<Vec<f32>> {
    if num_frames == 0 || mel.is_empty() {
        return Ok(Vec::new());
    }
    let dev = &registry.device;
    if is_cpu_device(dev) {
        let mut host = mel.to_vec();
        normalize_mel_frames_cpu(&mut host, n_mels)?;
        return Ok(host);
    }
    let kernels = get_or_compile_bridge_kernels(dev)?;
    let in_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_frames, n_mels]), mel)?;
    let out_gpu = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_frames, n_mels]))?;
    let frames_u32 = checked_u32(num_frames, "mel num_frames")?;
    let params = MelNormParams {
        num_frames: frames_u32,
        n_mels: checked_u32(n_mels, "mel n_mels")?,
        eps: MEL_NORM_EPS,
        pad0: 0,
    };
    let mut rec = dev
        .recorder()
        .map_err(|e| Error::Compute(format!("Mel norm recorder failed: {e}")))?;
    dispatch_with(
        rec.as_mut(),
        kernels.mel_norm.as_ref(),
        Dispatch::x(frames_u32.div_ceil(BRIDGE_WORKGROUP_SIZE)),
        &[in_gpu.as_buffer_ref(), out_gpu.as_buffer_ref()],
        &params,
    )
    .map_err(|e| Error::Compute(format!("Mel norm dispatch failed: {e}")))?;
    submit_and_wait_recorder(rec)?;
    out_gpu.read_f32()
}

fn gpu_linear_tensor(
    registry: &KernelRegistry,
    linear: &Linear,
    in_gpu: &GpuTensor,
    rows: usize,
) -> Result<GpuTensor> {
    let dev = &registry.device;
    let w_gpu = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::from([linear.out_features, linear.in_features]),
        &linear.weight,
    )?;
    let out_gpu = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([rows, linear.out_features]))?;
    let mut keep = Vec::with_capacity(2);
    let mut rec = dev
        .recorder()
        .map_err(|e| Error::Compute(format!("GenericVisionTower linear recorder failed: {e}")))?;
    record_gemm_step(
        rec.as_mut(),
        registry,
        in_gpu,
        &w_gpu,
        &out_gpu,
        GemmF32Spec::new(
            rows,
            linear.out_features,
            linear.in_features,
            GemmLayout::NT,
        ),
    )?;
    if let Some(bias) = linear.bias.as_deref() {
        let ones_t1 = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([rows, 1]),
            &vec![1.0_f32; rows],
        )?;
        let bias_gpu =
            GpuTensor::from_f32(Arc::clone(dev), Shape::from([1, linear.out_features]), bias)?;
        record_gemm_step(
            rec.as_mut(),
            registry,
            &ones_t1,
            &bias_gpu,
            &out_gpu,
            GemmF32Spec::new(rows, linear.out_features, 1, GemmLayout::NN)
                .with_alpha_beta(1.0, 1.0),
        )?;
        keep.push(ones_t1);
        keep.push(bias_gpu);
    }
    submit_and_wait_recorder(rec)?;
    drop(keep);
    Ok(out_gpu)
}

fn gpu_opt_layernorm_tensor(
    dev: &Arc<dyn ComputeDevice>,
    kernels: &MultimodalBridgeKernels,
    norm: Option<&VisionLayerNorm>,
    in_gpu: GpuTensor,
    rows: usize,
    dim: usize,
) -> Result<GpuTensor> {
    let Some(ln) = norm else {
        return Ok(in_gpu);
    };
    let w_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([dim]), &ln.weight)?;
    let (b_gpu, has_bias) = match ln.bias.as_deref() {
        Some(b) => (
            GpuTensor::from_f32(Arc::clone(dev), Shape::from([dim]), b)?,
            1_u32,
        ),
        None => (
            GpuTensor::from_f32(Arc::clone(dev), Shape::from([1_usize]), &[0.0_f32])?,
            0_u32,
        ),
    };
    let out_gpu = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([rows, dim]))?;
    let rows_u32 = checked_u32(rows, "vision_ln rows")?;
    let params = VisionLnParams {
        rows: rows_u32,
        dim: checked_u32(dim, "vision_ln dim")?,
        has_bias,
        eps: ln.eps,
    };
    let mut rec = dev
        .recorder()
        .map_err(|e| Error::Compute(format!("GenericVisionTower LN recorder failed: {e}")))?;
    dispatch_with(
        rec.as_mut(),
        kernels.vision_ln.as_ref(),
        Dispatch::x(rows_u32.div_ceil(BRIDGE_WORKGROUP_SIZE)),
        &[
            in_gpu.as_buffer_ref(),
            w_gpu.as_buffer_ref(),
            b_gpu.as_buffer_ref(),
            out_gpu.as_buffer_ref(),
        ],
        &params,
    )
    .map_err(|e| Error::Compute(format!("GenericVisionTower LN dispatch failed: {e}")))?;
    submit_and_wait_recorder(rec)?;
    Ok(out_gpu)
}

fn gpu_apply_vision_act(
    dev: &Arc<dyn ComputeDevice>,
    kernels: &MultimodalBridgeKernels,
    buf_gpu: &GpuTensor,
    act: VisionActFn,
) -> Result<()> {
    let len_u32 = checked_u32(buf_gpu.numel(), "vision_act numel")?;
    let mode = match act {
        VisionActFn::GeluErf | VisionActFn::GeluTanh => ACT_MODE_GELU_TANH,
        VisionActFn::Silu | VisionActFn::Swiglu => ACT_MODE_SILU,
    };
    let params = VisionActParams {
        len: len_u32,
        mode,
        pad0: 0,
        pad1: 0,
    };
    let mut rec = dev
        .recorder()
        .map_err(|e| Error::Compute(format!("GenericVisionTower act recorder failed: {e}")))?;
    dispatch_with(
        rec.as_mut(),
        kernels.vision_act.as_ref(),
        Dispatch::x(len_u32.div_ceil(BRIDGE_WORKGROUP_SIZE)),
        &[buf_gpu.as_buffer_ref()],
        &params,
    )
    .map_err(|e| Error::Compute(format!("GenericVisionTower act dispatch failed: {e}")))?;
    submit_and_wait_recorder(rec)
}

impl GenericVisionTower {
    /// Execute the full [`GenericVisionTower`] on GPU via `registry` (`L172.D.1`).
    ///
    /// # Errors
    /// Returns [`Error`] if patch/grid dimensions mismatch or GPU dispatch fails.
    pub fn forward_gpu(
        &self,
        registry: &KernelRegistry,
        patches: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>> {
        if is_cpu_device(&registry.device) {
            return self.forward_cpu(patches, grid_h, grid_w);
        }
        if let Some(direct_vt) = self.try_as_direct_vision_tower() {
            return direct_vt.forward_gpu(registry, patches, grid_h, grid_w);
        }
        let expected_tokens = self.spec().expected_token_count(grid_h, grid_w)?;
        let kernels = get_or_compile_bridge_kernels(&registry.device)?;
        let encoded_gpu =
            self.forward_encoder_only_gpu(registry, &kernels, patches, grid_h, grid_w)?;
        let merged = self.forward_merger_gpu(registry, &kernels, encoded_gpu, grid_h, grid_w)?;
        let expected_len = expected_tokens * self.config().out_hidden_size;
        if merged.len() != expected_len {
            return Err(Error::InvalidShape(format!(
                "GenericVisionTower '{}' GPU merger output length {} != expected {expected_len}",
                self.kind().canonical_name(),
                merged.len()
            )));
        }
        Ok(merged)
    }

    fn try_as_direct_vision_tower(&self) -> Option<VisionTower> {
        if matches!(
            self.spec.block_kind,
            VisionBlockKind::WindowedRope2dVit { .. }
        ) || self.post_norm.is_some()
            || self.pos_embed.is_some()
            || self.spec.config.spatial_merge_size != 1
        {
            return None;
        }
        let GenericVisionMerger::LinearProj {
            norm: None,
            ref proj,
        } = self.merger
        else {
            return None;
        };
        Some(VisionTower::new(
            self.spec.config.clone(),
            self.patch_proj.clone(),
            None,
            self.blocks.clone(),
            None,
            VisionMerger::Linear { proj: proj.clone() },
        ))
    }

    fn forward_encoder_only_gpu(
        &self,
        registry: &KernelRegistry,
        kernels: &MultimodalBridgeKernels,
        patches: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<GpuTensor> {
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
        let dev = &registry.device;
        let d = self.spec.config.hidden_size;
        let patches_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([num_patches, patch_dim]),
            patches,
        )?;
        let mut hidden_gpu =
            gpu_linear_tensor(registry, &self.patch_proj, &patches_gpu, num_patches)?;

        if let Some(ref pe) = self.pos_embed {
            let max_patches = pe.len().div_euclid(d.max(1));
            let mut pe_expanded = vec![0.0_f32; num_patches * d];
            for (p, dst_row) in pe_expanded
                .chunks_exact_mut(d)
                .enumerate()
                .take(num_patches)
            {
                let src_p = (p * max_patches)
                    .div_euclid(num_patches.max(1))
                    .min(max_patches.saturating_sub(1));
                let src_row = pe.get(src_p * d..(src_p + 1) * d).ok_or_else(|| {
                    Error::InvalidShape("GenericVisionTower pos_embed row OOB".to_owned())
                })?;
                dst_row.copy_from_slice(src_row);
            }
            let pe_gpu =
                GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_patches, d]), &pe_expanded)?;
            let mut rec = dev.recorder().map_err(|e| {
                Error::Compute(format!("GenericVisionTower pe recorder failed: {e}"))
            })?;
            record_elementwise_unary(
                rec.as_mut(),
                registry.add.as_ref(),
                &pe_gpu,
                &hidden_gpu,
                1.0,
            )?;
            record_compute_barrier(rec.as_mut())?;
            submit_and_wait_recorder(rec)?;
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
                        hidden_gpu = block.forward_tensor_gpu(registry, &hidden_gpu, &coords)?;
                    } else {
                        let host_in = hidden_gpu.read_f32()?;
                        let mut host_out = vec![0.0_f32; num_patches * d];
                        run_windowed_block_gpu(
                            registry,
                            block,
                            &host_in,
                            &mut host_out,
                            WindowTileDims {
                                grid_h,
                                grid_w,
                                win,
                                d,
                            },
                        )?;
                        hidden_gpu = GpuTensor::from_f32(
                            Arc::clone(dev),
                            Shape::from([num_patches, d]),
                            &host_out,
                        )?;
                    }
                }
            }
            VisionBlockKind::StandardVit
            | VisionBlockKind::Rope2dVit
            | VisionBlockKind::Llama4VisionVit => {
                for block in &self.blocks {
                    hidden_gpu = block.forward_tensor_gpu(registry, &hidden_gpu, &coords)?;
                }
            }
        }

        gpu_opt_layernorm_tensor(
            dev,
            kernels,
            self.post_norm.as_ref(),
            hidden_gpu,
            num_patches,
            d,
        )
    }

    fn forward_merger_gpu(
        &self,
        registry: &KernelRegistry,
        kernels: &MultimodalBridgeKernels,
        hidden_gpu: GpuTensor,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>> {
        let dev = &registry.device;
        let num_patches = grid_h * grid_w;
        let d = self.config().hidden_size;
        match &self.merger {
            GenericVisionMerger::SpatialMergeMlp {
                scale_factor,
                norm,
                mlp0,
                act,
                mlp2,
            } => {
                if *scale_factor == 0
                    || !grid_h.is_multiple_of(*scale_factor)
                    || !grid_w.is_multiple_of(*scale_factor)
                {
                    return Err(Error::InvalidShape(format!(
                        "Grid ({grid_h}, {grid_w}) not divisible by scale_factor {scale_factor}"
                    )));
                }
                let num_merged = num_patches.div_euclid((*scale_factor * *scale_factor).max(1));
                let merged_dim = d * *scale_factor * *scale_factor;
                let unshuffled_gpu = if *scale_factor == 1 {
                    hidden_gpu
                } else {
                    let out_u = GpuTensor::alloc_f32(
                        Arc::clone(dev),
                        Shape::from([num_merged, merged_dim]),
                    )?;
                    let p_u32 = checked_u32(num_patches, "unshuffle num_patches")?;
                    let params = SpatialGridParams {
                        grid_h: checked_u32(grid_h, "unshuffle grid_h")?,
                        grid_w: checked_u32(grid_w, "unshuffle grid_w")?,
                        hidden_size: checked_u32(d, "unshuffle hidden_size")?,
                        scale: checked_u32(*scale_factor, "unshuffle scale")?,
                    };
                    let mut rec = dev.recorder().map_err(|e| {
                        Error::Compute(format!("unshuffle_2d recorder failed: {e}"))
                    })?;
                    dispatch_with(
                        rec.as_mut(),
                        kernels.unshuffle_2d.as_ref(),
                        Dispatch::x(p_u32.div_ceil(BRIDGE_WORKGROUP_SIZE)),
                        &[hidden_gpu.as_buffer_ref(), out_u.as_buffer_ref()],
                        &params,
                    )
                    .map_err(|e| Error::Compute(format!("unshuffle_2d dispatch failed: {e}")))?;
                    submit_and_wait_recorder(rec)?;
                    out_u
                };
                let normed_gpu = if let Some(ln) = norm {
                    let (rows, ln_d) = if ln.dim() == merged_dim {
                        (num_merged, merged_dim)
                    } else if ln.dim() == d {
                        (num_patches, d)
                    } else {
                        return Err(Error::InvalidShape(format!(
                            "SpatialMergeMlp norm dim {} matches neither {merged_dim} nor {d}",
                            ln.dim()
                        )));
                    };
                    gpu_opt_layernorm_tensor(dev, kernels, Some(ln), unshuffled_gpu, rows, ln_d)?
                } else {
                    unshuffled_gpu
                };
                let mid_gpu = gpu_linear_tensor(registry, mlp0, &normed_gpu, num_merged)?;
                gpu_apply_vision_act(dev, kernels, &mid_gpu, *act)?;
                let out_gpu = gpu_linear_tensor(registry, mlp2, &mid_gpu, num_merged)?;
                out_gpu.read_f32()
            }
            GenericVisionMerger::AvgPoolLinear {
                kernel_size,
                norm,
                proj,
            } => {
                if *kernel_size == 0
                    || !grid_h.is_multiple_of(*kernel_size)
                    || !grid_w.is_multiple_of(*kernel_size)
                {
                    return Err(Error::InvalidShape(format!(
                        "AvgPoolLinear(kernel_size={kernel_size}) requires grid ({grid_h}, {grid_w}) divisible"
                    )));
                }
                let num_pooled = grid_h.div_euclid(*kernel_size) * grid_w.div_euclid(*kernel_size);
                let pooled_gpu =
                    GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_pooled, d]))?;
                let total_u32 = checked_u32(num_pooled * d, "avg_pool elems")?;
                let params = SpatialGridParams {
                    grid_h: checked_u32(grid_h, "avg_pool grid_h")?,
                    grid_w: checked_u32(grid_w, "avg_pool grid_w")?,
                    hidden_size: checked_u32(d, "avg_pool hidden_size")?,
                    scale: checked_u32(*kernel_size, "avg_pool kernel_size")?,
                };
                let mut rec = dev
                    .recorder()
                    .map_err(|e| Error::Compute(format!("avg_pool recorder failed: {e}")))?;
                dispatch_with(
                    rec.as_mut(),
                    kernels.avg_pool_2d.as_ref(),
                    Dispatch::x(total_u32.div_ceil(BRIDGE_WORKGROUP_SIZE)),
                    &[hidden_gpu.as_buffer_ref(), pooled_gpu.as_buffer_ref()],
                    &params,
                )
                .map_err(|e| Error::Compute(format!("avg_pool dispatch failed: {e}")))?;
                submit_and_wait_recorder(rec)?;
                let normed_gpu = gpu_opt_layernorm_tensor(
                    dev,
                    kernels,
                    norm.as_ref(),
                    pooled_gpu,
                    num_pooled,
                    d,
                )?;
                let out_gpu = gpu_linear_tensor(registry, proj, &normed_gpu, num_pooled)?;
                out_gpu.read_f32()
            }
            GenericVisionMerger::Resampler {
                queries,
                num_queries,
                kv_proj,
                out_proj,
                norm,
            } => {
                if queries.len() != *num_queries * d {
                    return Err(Error::InvalidShape(
                        "Resampler queries len mismatch".to_owned(),
                    ));
                }
                let kv_gpu = gpu_linear_tensor(registry, kv_proj, &hidden_gpu, num_patches)?;
                let q_gpu =
                    GpuTensor::from_f32(Arc::clone(dev), Shape::from([*num_queries, d]), queries)?;
                let att_gpu =
                    GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([*num_queries, d]))?;
                let d_u16 = u16::try_from(d)
                    .map_err(|e| Error::InvalidShape(format!("hidden_size exceeds u16: {e}")))?;
                let nq_u32 = checked_u32(*num_queries, "resampler num_queries")?;
                let params = ResamplerParams {
                    num_queries: nq_u32,
                    num_patches: checked_u32(num_patches, "resampler num_patches")?,
                    hidden_size: checked_u32(d, "resampler hidden_size")?,
                    scale: 1.0_f32 / f32::from(d_u16.max(1)).sqrt(),
                };
                let mut rec = dev
                    .recorder()
                    .map_err(|e| Error::Compute(format!("resampler recorder failed: {e}")))?;
                dispatch_with(
                    rec.as_mut(),
                    kernels.resampler_attn.as_ref(),
                    Dispatch::x(nq_u32.div_ceil(BRIDGE_WORKGROUP_SIZE)),
                    &[
                        q_gpu.as_buffer_ref(),
                        kv_gpu.as_buffer_ref(),
                        att_gpu.as_buffer_ref(),
                    ],
                    &params,
                )
                .map_err(|e| Error::Compute(format!("resampler dispatch failed: {e}")))?;
                submit_and_wait_recorder(rec)?;
                let out_gpu = gpu_linear_tensor(registry, out_proj, &att_gpu, *num_queries)?;
                let normed_gpu = gpu_opt_layernorm_tensor(
                    dev,
                    kernels,
                    norm.as_ref(),
                    out_gpu,
                    *num_queries,
                    self.config().out_hidden_size,
                )?;
                normed_gpu.read_f32()
            }
            GenericVisionMerger::Mlp2x {
                norm,
                fc1,
                act,
                fc2,
            } => {
                let x_gpu = gpu_opt_layernorm_tensor(
                    dev,
                    kernels,
                    norm.as_ref(),
                    hidden_gpu,
                    num_patches,
                    d,
                )?;
                let mid_gpu = gpu_linear_tensor(registry, fc1, &x_gpu, num_patches)?;
                gpu_apply_vision_act(dev, kernels, &mid_gpu, *act)?;
                let out_gpu = gpu_linear_tensor(registry, fc2, &mid_gpu, num_patches)?;
                out_gpu.read_f32()
            }
            GenericVisionMerger::LinearProj { norm, proj } => {
                let x_gpu = gpu_opt_layernorm_tensor(
                    dev,
                    kernels,
                    norm.as_ref(),
                    hidden_gpu,
                    num_patches,
                    d,
                )?;
                let out_gpu = gpu_linear_tensor(registry, proj, &x_gpu, num_patches)?;
                out_gpu.read_f32()
            }
        }
    }
}

#[derive(Clone, Copy)]
struct WindowTileDims {
    grid_h: usize,
    grid_w: usize,
    win: usize,
    d: usize,
}

fn run_windowed_block_gpu(
    registry: &KernelRegistry,
    block: &VisionBlock,
    input: &[f32],
    output: &mut [f32],
    dims: WindowTileDims,
) -> Result<()> {
    let WindowTileDims {
        grid_h,
        grid_w,
        win,
        d,
    } = dims;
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
                    let dst = win_buf
                        .get_mut(local_idx * d..(local_idx + 1) * d)
                        .ok_or_else(|| Error::InvalidShape("window win_buf OOB".to_owned()))?;
                    let src = input
                        .get(global_idx * d..(global_idx + 1) * d)
                        .ok_or_else(|| Error::InvalidShape("window input OOB".to_owned()))?;
                    dst.copy_from_slice(src);
                    coords.push([
                        u32::try_from(gh).map_err(|e| Error::InvalidShape(e.to_string()))?,
                        u32::try_from(gw).map_err(|e| Error::InvalidShape(e.to_string()))?,
                    ]);
                }
            }
            block.forward_gpu(registry, &mut win_buf, &coords)?;
            for lh in 0..cur_h {
                for lw in 0..cur_w {
                    let (gh, gw) = (h_start + lh, w_start + lw);
                    let (local_idx, global_idx) = (lh * cur_w + lw, gh * grid_w + gw);
                    let dst = output
                        .get_mut(global_idx * d..(global_idx + 1) * d)
                        .ok_or_else(|| Error::InvalidShape("window output OOB".to_owned()))?;
                    let src = win_buf
                        .get(local_idx * d..(local_idx + 1) * d)
                        .ok_or_else(|| Error::InvalidShape("window result OOB".to_owned()))?;
                    dst.copy_from_slice(src);
                }
            }
        }
    }
    Ok(())
}
