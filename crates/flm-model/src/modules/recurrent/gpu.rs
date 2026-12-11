//! Pure-GPU compute execution (`step_token_gpu`) for [`Mamba2SsdState`] and [`KdaRecurrentState`] (`L172.D.1`).

use std::sync::{Arc, Mutex, Weak};

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result, Shape};
use flm_ops::{
    kernels::{GemmF32Spec, GemmLayout},
    registry::{KernelRegistry, dispatch_with},
    tensor::GpuTensor,
};
use gpu_compute::{
    ComputeDevice, ComputeKernel, Dispatch, KernelId, PerDevice, layout::ShaderType,
};

use super::{
    Mamba2LayerWeights, Mamba2SsdState, RECURRENT_NORM_EPS, RecurrentLayerState,
    SOFTPLUS_LINEAR_THRESHOLD, dim_to_f32_checked,
};
use crate::modules::{
    device_kernel_cache::{CachedKernel, WeakKernelBundle, get_or_compile_per_device},
    kda::KdaRecurrentState,
    vision_transformer::gpu::{
        checked_u32, is_cpu_device, record_compute_barrier, record_gemm_step,
        submit_and_wait_recorder,
    },
};

const RECURRENT_WORKGROUP_SIZE: u32 = 64;
const DT_MODE_MEAN: u32 = 0;
const DT_MODE_FULL_DINNER: u32 = 1;
const DT_MODE_HEAD_PDIM: u32 = 2;
const DT_MODE_SCALAR_HEAD: u32 = 3;

const ID_MAMBA2_CONV_SILU: KernelId = KernelId::new("mamba2_conv_silu_step");
const ID_MAMBA2_DT_SOFTPLUS: KernelId = KernelId::new("mamba2_dt_softplus_step");
const ID_MAMBA2_SSD_STEP: KernelId = KernelId::new("mamba2_ssd_single_step");
const ID_KDA_TRAIT_GATING: KernelId = KernelId::new("kda_trait_gating_step");
const ID_KDA_TRAIT_RECURRENT: KernelId = KernelId::new("kda_trait_recurrent_step");

const ENTRY_MAMBA2_CONV_SILU: &str = "mamba2_conv_silu_main";
const ENTRY_MAMBA2_DT_SOFTPLUS: &str = "mamba2_dt_softplus_main";
const ENTRY_MAMBA2_SSD_STEP: &str = "mamba2_ssd_step_main";
const ENTRY_KDA_TRAIT_GATING: &str = "kda_trait_gating_main";
const ENTRY_KDA_TRAIT_RECURRENT: &str = "kda_trait_recurrent_main";

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct Mamba2ConvParams {
    d_inner: u32,
    conv_kernel: u32,
    x_conv_offset: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct Mamba2DtParams {
    num_heads: u32,
    head_dim: u32,
    dt_mode: u32,
    dt_in_offset: u32,
    has_dt_in: u32,
    softplus_threshold: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct Mamba2SsdParams {
    num_heads: u32,
    head_dim: u32,
    d_state: u32,
    has_bc_proj: u32,
    has_z_gate: u32,
    b_offset: u32,
    c_offset: u32,
    inv_sqrt_n: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct KdaTraitParams {
    num_heads: u32,
    head_dim: u32,
    triple_qkv: u32,
    norm_eps: f32,
}

#[derive(Clone)]
struct RecurrentGpuKernels {
    mamba2_conv_silu: Arc<dyn ComputeKernel>,
    mamba2_dt_softplus: Arc<dyn ComputeKernel>,
    mamba2_ssd_step: Arc<dyn ComputeKernel>,
    kda_gating: Arc<dyn ComputeKernel>,
    kda_recurrent: Arc<dyn ComputeKernel>,
}

#[derive(Clone)]
struct WeakRecurrentGpuKernels {
    mamba2_conv_silu: CachedKernel,
    mamba2_dt_softplus: CachedKernel,
    mamba2_ssd_step: CachedKernel,
    kda_gating: CachedKernel,
    kda_recurrent: CachedKernel,
}

impl WeakKernelBundle for WeakRecurrentGpuKernels {
    type Strong = RecurrentGpuKernels;

    fn downgrade_from(strong: &Self::Strong) -> Self {
        Self {
            mamba2_conv_silu: CachedKernel::from_arc(&strong.mamba2_conv_silu),
            mamba2_dt_softplus: CachedKernel::from_arc(&strong.mamba2_dt_softplus),
            mamba2_ssd_step: CachedKernel::from_arc(&strong.mamba2_ssd_step),
            kda_gating: CachedKernel::from_arc(&strong.kda_gating),
            kda_recurrent: CachedKernel::from_arc(&strong.kda_recurrent),
        }
    }

    fn upgrade(&self) -> Option<Self::Strong> {
        Some(RecurrentGpuKernels {
            mamba2_conv_silu: self.mamba2_conv_silu.upgrade()?,
            mamba2_dt_softplus: self.mamba2_dt_softplus.upgrade()?,
            mamba2_ssd_step: self.mamba2_ssd_step.upgrade()?,
            kda_gating: self.kda_gating.upgrade()?,
            kda_recurrent: self.kda_recurrent.upgrade()?,
        })
    }
}

#[derive(Clone, Copy)]
struct Mamba2ProjLayout {
    in_rows: usize,
    x_conv_offset: u32,
    has_z_gate: u32,
    has_bc_proj: u32,
    has_dt_in: u32,
    b_offset: u32,
    c_offset: u32,
    dt_in_offset: u32,
    dt_mode: u32,
}

struct Mamba2DeviceLayerWeights {
    layout: Mamba2ProjLayout,
    in_proj_gpu: GpuTensor,
    projected_gpu: GpuTensor,
    dt_proj_gpu: GpuTensor,
    out_proj_gpu: GpuTensor,
    y_inner_gpu: GpuTensor,
}

struct Mamba2DeviceBuffers {
    device: Weak<dyn ComputeDevice>,
    dirty_on_gpu: bool,
    conv_state_gpu: GpuTensor,
    ssm_state_gpu: GpuTensor,
    conv_weights_gpu: GpuTensor,
    dt_bias_gpu: GpuTensor,
    a_log_gpu: GpuTensor,
    d_skip_gpu: GpuTensor,
    dummy_dt_proj_gpu: GpuTensor,
    x_gpu: GpuTensor,
    u_silu_gpu: GpuTensor,
    dt_gpu: GpuTensor,
    out_gpu: GpuTensor,
    layer_weights: Option<Mamba2DeviceLayerWeights>,
}

struct Mamba2StepScalars {
    d_inner_u32: u32,
    heads_u32: u32,
    p_u32: u32,
    n_u32: u32,
    k_u32: u32,
    inv_sqrt_n: f32,
}

/// Persistent GPU recurrent state slot for [`Mamba2SsdState`] (`L172.D.1`).
pub(crate) struct Mamba2GpuSlot {
    inner: Mutex<Option<Mamba2DeviceBuffers>>,
    requested: std::sync::atomic::AtomicBool,
}

impl std::fmt::Debug for Mamba2GpuSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mamba2GpuSlot").finish_non_exhaustive()
    }
}

impl Clone for Mamba2GpuSlot {
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl Mamba2GpuSlot {
    pub(crate) const fn new() -> Self {
        Self {
            inner: Mutex::new(None),
            requested: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub(crate) fn mark_requested(&self) {
        self.requested
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn is_requested_or_allocated(&self) -> bool {
        self.requested.load(std::sync::atomic::Ordering::Relaxed) || self.is_allocated()
    }

    pub(crate) fn invalidate(&self) {
        self.requested
            .store(false, std::sync::atomic::Ordering::Relaxed);
        match self.inner.lock() {
            Ok(mut guard) => *guard = None,
            Err(poisoned) => *poisoned.into_inner() = None,
        }
    }

    pub(crate) fn is_allocated(&self) -> bool {
        match self.inner.lock() {
            Ok(guard) => guard.is_some(),
            Err(poisoned) => poisoned.into_inner().is_some(),
        }
    }

    pub(crate) fn take_dirty_host_state(
        &self,
        conv_len: usize,
        ssm_len: usize,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        let (conv_gpu, ssm_gpu) = {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let Some(ref mut bufs) = *guard else {
                return Ok(None);
            };
            if !bufs.dirty_on_gpu {
                return Ok(None);
            }
            bufs.dirty_on_gpu = false;
            let pair = (bufs.conv_state_gpu.clone(), bufs.ssm_state_gpu.clone());
            drop(guard);
            pair
        };
        let conv = conv_gpu.read_f32()?;
        let ssm = ssm_gpu.read_f32()?;
        if conv.len() != conv_len || ssm.len() != ssm_len {
            return Err(Error::InvalidShape(
                "Mamba2GpuSlot state buffer dimension mismatch".to_owned(),
            ));
        }
        Ok(Some((conv, ssm)))
    }

    pub(crate) fn peek_dirty_host_state(
        &self,
        conv_len: usize,
        ssm_len: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let (conv_gpu, ssm_gpu) = {
            let guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let bufs = guard.as_ref()?;
            if !bufs.dirty_on_gpu {
                return None;
            }
            let pair = (bufs.conv_state_gpu.clone(), bufs.ssm_state_gpu.clone());
            drop(guard);
            pair
        };
        let conv = match conv_gpu.read_f32() {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, "Mamba2GpuSlot snapshot conv_state readback failed");
                return None;
            }
        };
        let ssm = match ssm_gpu.read_f32() {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, "Mamba2GpuSlot snapshot ssm_state readback failed");
                return None;
            }
        };
        if conv.len() != conv_len || ssm.len() != ssm_len {
            return None;
        }
        Some((conv, ssm))
    }
}

fn compile_recurrent_mode(
    device: &dyn ComputeDevice,
    id: KernelId,
    mode: u32,
    entry: &'static str,
) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = flm_ops::shader::recurrent_mamba2_kda::Params::builder()
        .workgroup_size(RECURRENT_WORKGROUP_SIZE)
        .mode(mode)
        .build()
        .template();
    let spec = flm_ops::embedded_spirv::resolve_kernel_spec(device, id, entry, Some(&tpl), None);
    device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile {id} failed: {e}")))
}

fn get_or_compile_recurrent_kernels(
    device: &Arc<dyn ComputeDevice>,
) -> Result<RecurrentGpuKernels> {
    static CACHE: PerDevice<WeakRecurrentGpuKernels> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        Ok(RecurrentGpuKernels {
            mamba2_conv_silu: compile_recurrent_mode(
                device.as_ref(),
                ID_MAMBA2_CONV_SILU,
                0,
                ENTRY_MAMBA2_CONV_SILU,
            )?,
            mamba2_dt_softplus: compile_recurrent_mode(
                device.as_ref(),
                ID_MAMBA2_DT_SOFTPLUS,
                1,
                ENTRY_MAMBA2_DT_SOFTPLUS,
            )?,
            mamba2_ssd_step: compile_recurrent_mode(
                device.as_ref(),
                ID_MAMBA2_SSD_STEP,
                2,
                ENTRY_MAMBA2_SSD_STEP,
            )?,
            kda_gating: compile_recurrent_mode(
                device.as_ref(),
                ID_KDA_TRAIT_GATING,
                3,
                ENTRY_KDA_TRAIT_GATING,
            )?,
            kda_recurrent: compile_recurrent_mode(
                device.as_ref(),
                ID_KDA_TRAIT_RECURRENT,
                4,
                ENTRY_KDA_TRAIT_RECURRENT,
            )?,
        })
    })
}

impl Mamba2SsdState {
    /// Advance [`Mamba2SsdState`] by a single token `x` (`[d_inner]`) on GPU (`L172.D.1`).
    ///
    /// Executes `in_proj` (`gemm_f32`), causal `conv1d + SiLU`, `dt` projection + `softplus`,
    /// per-head SSD state-space update and readout, optional `SwiGLU` `z`-gating, and `out_proj`
    /// (`gemm_f32`) in a single GPU submission with persistent device weights and recurrent state.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Compute`] if dimensions mismatch or GPU dispatch fails.
    pub fn step_token_gpu(
        &mut self,
        registry: &KernelRegistry,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let d_inner = self.inner_dim();
        if x.len() != d_inner || out.len() != d_inner {
            return Err(Error::InvalidShape(format!(
                "Mamba2SsdState::step_token_gpu expected dim {d_inner}, got x={} out={}",
                x.len(),
                out.len()
            )));
        }
        if d_inner == 0 {
            return Ok(());
        }

        let dev = &registry.device;
        if is_cpu_device(dev) {
            return RecurrentLayerState::step_token(self, x, out);
        }

        let kernels = get_or_compile_recurrent_kernels(dev)?;
        let scalars = Mamba2StepScalars {
            d_inner_u32: checked_u32(d_inner, "mamba2 d_inner")?,
            heads_u32: checked_u32(self.num_heads, "mamba2 num_heads")?,
            p_u32: checked_u32(self.head_dim, "mamba2 head_dim")?,
            n_u32: checked_u32(self.d_state, "mamba2 d_state")?,
            k_u32: checked_u32(self.conv_kernel, "mamba2 conv_kernel")?,
            inv_sqrt_n: 1.0_f32 / dim_to_f32_checked(self.d_state).sqrt(),
        };

        let mut guard = match self.gpu_slot.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let needs_init = match *guard {
            Some(ref existing) => !existing.device.ptr_eq(&Arc::downgrade(dev)),
            None => true,
        };
        if needs_init {
            *guard = Some(self.allocate_device_buffers(dev)?);
        }
        let bufs = guard
            .as_mut()
            .ok_or_else(|| Error::Compute("Mamba2GpuSlot missing after init".to_owned()))?;

        bufs.x_gpu.write_f32(x)?;
        Self::record_and_submit_mamba2_step_gpu(registry, &kernels, bufs, d_inner, &scalars)?;
        bufs.dirty_on_gpu = true;
        gpu_compute::Binding::buffer(&bufs.out_gpu)
            .read_bytes(
                gpu_compute::Binding::offset_bytes(&bufs.out_gpu),
                bytemuck::cast_slice_mut(out),
            )
            .map_err(|e| Error::Compute(format!("Mamba2 out_gpu readback failed: {e}")))?;
        drop(guard);
        Ok(())
    }

    fn allocate_device_buffers(&self, dev: &Arc<dyn ComputeDevice>) -> Result<Mamba2DeviceBuffers> {
        let d_inner = self.inner_dim();
        let row_shape = Shape::from([1, d_inner]);
        let heads_shape = Shape::from([self.num_heads]);
        let conv_len = self.conv_state.len().max(1);

        let layer_weights = match self.layer_weights {
            Some(ref lw) => Some(self.upload_mamba2_layer_weights(dev, lw)?),
            None => None,
        };

        Ok(Mamba2DeviceBuffers {
            device: Arc::downgrade(dev),
            dirty_on_gpu: false,
            conv_state_gpu: GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([conv_len]),
                &self.conv_state,
            )?,
            ssm_state_gpu: GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([self.ssm_state.len()]),
                &self.ssm_state,
            )?,
            conv_weights_gpu: GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([self.conv_weights.len()]),
                &self.conv_weights,
            )?,
            dt_bias_gpu: GpuTensor::from_f32(Arc::clone(dev), heads_shape, &self.dt_bias)?,
            a_log_gpu: GpuTensor::from_f32(Arc::clone(dev), heads_shape, &self.a_log)?,
            d_skip_gpu: GpuTensor::from_f32(Arc::clone(dev), heads_shape, &self.d_skip)?,
            dummy_dt_proj_gpu: GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([1_usize]),
                &[1.0_f32],
            )?,
            x_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            u_silu_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            dt_gpu: GpuTensor::alloc_f32(Arc::clone(dev), heads_shape)?,
            out_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            layer_weights,
        })
    }

    fn upload_mamba2_layer_weights(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        lw: &Mamba2LayerWeights,
    ) -> Result<Mamba2DeviceLayerWeights> {
        let d_inner = self.inner_dim();
        let n_dim = self.d_state;
        let in_rows = lw.in_proj.len().div_euclid(d_inner);
        let full_rows = 2 * d_inner + 2 * self.num_heads * n_dim + self.num_heads;

        let (x_conv_offset, has_z_gate, has_bc_proj, has_dt_in, b_offset, c_offset, dt_in_offset) =
            if in_rows == full_rows {
                let b_start = 2 * d_inner;
                let c_start = b_start + self.num_heads * n_dim;
                let dt_start = c_start + self.num_heads * n_dim;
                (
                    checked_u32(d_inner, "mamba2 x_conv_offset")?,
                    1_u32,
                    1_u32,
                    1_u32,
                    checked_u32(b_start, "mamba2 b_offset")?,
                    checked_u32(c_start, "mamba2 c_offset")?,
                    checked_u32(dt_start, "mamba2 dt_in_offset")?,
                )
            } else if in_rows == 2 * d_inner {
                (
                    checked_u32(d_inner, "mamba2 x_conv_offset")?,
                    1_u32,
                    0_u32,
                    0_u32,
                    0_u32,
                    0_u32,
                    0_u32,
                )
            } else {
                (0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32)
            };

        let dt_mode = if lw.dt_proj.len() == self.num_heads * d_inner {
            DT_MODE_FULL_DINNER
        } else if lw.dt_proj.len() == self.num_heads * self.head_dim {
            DT_MODE_HEAD_PDIM
        } else {
            DT_MODE_SCALAR_HEAD
        };

        Ok(Mamba2DeviceLayerWeights {
            layout: Mamba2ProjLayout {
                in_rows,
                x_conv_offset,
                has_z_gate,
                has_bc_proj,
                has_dt_in,
                b_offset,
                c_offset,
                dt_in_offset,
                dt_mode,
            },
            in_proj_gpu: GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([in_rows, d_inner]),
                &lw.in_proj,
            )?,
            projected_gpu: GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([1, in_rows]))?,
            dt_proj_gpu: GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([lw.dt_proj.len()]),
                &lw.dt_proj,
            )?,
            out_proj_gpu: GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([d_inner, d_inner]),
                &lw.out_proj,
            )?,
            y_inner_gpu: GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([1, d_inner]))?,
        })
    }

    fn record_and_submit_mamba2_step_gpu(
        registry: &KernelRegistry,
        kernels: &RecurrentGpuKernels,
        bufs: &Mamba2DeviceBuffers,
        d_inner: usize,
        scalars: &Mamba2StepScalars,
    ) -> Result<()> {
        let dev = &registry.device;
        let ch_grid = Dispatch::x(scalars.d_inner_u32.div_ceil(RECURRENT_WORKGROUP_SIZE));
        let heads_grid = Dispatch::x(scalars.heads_u32.div_ceil(RECURRENT_WORKGROUP_SIZE));

        let mut rec = dev
            .recorder()
            .map_err(|e| Error::Compute(format!("Mamba2 step recorder failed: {e}")))?;

        let (proj_buf, layout, dt_proj_buf, ssd_target) = if let Some(ref lw) = bufs.layer_weights {
            record_gemm_step(
                rec.as_mut(),
                registry,
                &bufs.x_gpu,
                &lw.in_proj_gpu,
                &lw.projected_gpu,
                GemmF32Spec::new(1, lw.layout.in_rows, d_inner, GemmLayout::NT),
            )?;
            record_compute_barrier(rec.as_mut())?;
            (
                &lw.projected_gpu,
                lw.layout,
                &lw.dt_proj_gpu,
                &lw.y_inner_gpu,
            )
        } else {
            let unweighted = Mamba2ProjLayout {
                in_rows: d_inner,
                x_conv_offset: 0,
                has_z_gate: 0,
                has_bc_proj: 0,
                has_dt_in: 0,
                b_offset: 0,
                c_offset: 0,
                dt_in_offset: 0,
                dt_mode: DT_MODE_MEAN,
            };
            (
                &bufs.x_gpu,
                unweighted,
                &bufs.dummy_dt_proj_gpu,
                &bufs.out_gpu,
            )
        };

        let conv_params = Mamba2ConvParams {
            d_inner: scalars.d_inner_u32,
            conv_kernel: scalars.k_u32,
            x_conv_offset: layout.x_conv_offset,
            pad0: 0,
        };
        dispatch_with(
            rec.as_mut(),
            kernels.mamba2_conv_silu.as_ref(),
            ch_grid,
            &[
                proj_buf.as_buffer_ref(),
                bufs.conv_weights_gpu.as_buffer_ref(),
                bufs.conv_state_gpu.as_buffer_ref(),
                bufs.u_silu_gpu.as_buffer_ref(),
            ],
            &conv_params,
        )
        .map_err(|e| Error::Compute(format!("Mamba2 conv_silu dispatch failed: {e}")))?;
        record_compute_barrier(rec.as_mut())?;

        let dt_params = Mamba2DtParams {
            num_heads: scalars.heads_u32,
            head_dim: scalars.p_u32,
            dt_mode: layout.dt_mode,
            dt_in_offset: layout.dt_in_offset,
            has_dt_in: layout.has_dt_in,
            softplus_threshold: SOFTPLUS_LINEAR_THRESHOLD,
            pad0: 0,
            pad1: 0,
        };
        dispatch_with(
            rec.as_mut(),
            kernels.mamba2_dt_softplus.as_ref(),
            heads_grid,
            &[
                bufs.u_silu_gpu.as_buffer_ref(),
                dt_proj_buf.as_buffer_ref(),
                bufs.dt_bias_gpu.as_buffer_ref(),
                proj_buf.as_buffer_ref(),
                bufs.dt_gpu.as_buffer_ref(),
            ],
            &dt_params,
        )
        .map_err(|e| Error::Compute(format!("Mamba2 dt_softplus dispatch failed: {e}")))?;
        record_compute_barrier(rec.as_mut())?;

        let ssd_params = Mamba2SsdParams {
            num_heads: scalars.heads_u32,
            head_dim: scalars.p_u32,
            d_state: scalars.n_u32,
            has_bc_proj: layout.has_bc_proj,
            has_z_gate: layout.has_z_gate,
            b_offset: layout.b_offset,
            c_offset: layout.c_offset,
            inv_sqrt_n: scalars.inv_sqrt_n,
        };
        dispatch_with(
            rec.as_mut(),
            kernels.mamba2_ssd_step.as_ref(),
            ch_grid,
            &[
                bufs.u_silu_gpu.as_buffer_ref(),
                bufs.dt_gpu.as_buffer_ref(),
                bufs.a_log_gpu.as_buffer_ref(),
                bufs.d_skip_gpu.as_buffer_ref(),
                proj_buf.as_buffer_ref(),
                bufs.ssm_state_gpu.as_buffer_ref(),
                ssd_target.as_buffer_ref(),
            ],
            &ssd_params,
        )
        .map_err(|e| Error::Compute(format!("Mamba2 ssd_step dispatch failed: {e}")))?;

        if let Some(ref lw) = bufs.layer_weights {
            record_compute_barrier(rec.as_mut())?;
            record_gemm_step(
                rec.as_mut(),
                registry,
                &lw.y_inner_gpu,
                &lw.out_proj_gpu,
                &bufs.out_gpu,
                GemmF32Spec::new(1, d_inner, d_inner, GemmLayout::NT),
            )?;
        }

        submit_and_wait_recorder(rec)
    }
}

pub(crate) fn step_kda_token_gpu(
    kda: &mut KdaRecurrentState,
    registry: &KernelRegistry,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let d_proj = out.len();
    if d_proj == 0 || kda.state.is_empty() || !kda.state.len().is_multiple_of(d_proj) {
        return Err(Error::InvalidShape(format!(
            "KdaRecurrentState::step_token_gpu incompatible out.len() ({d_proj}) for state.len() ({})",
            kda.state.len()
        )));
    }
    let head_dim = kda.state.len().div_euclid(d_proj);
    if head_dim == 0 || !d_proj.is_multiple_of(head_dim) {
        return Err(Error::InvalidShape(format!(
            "KdaRecurrentState::step_token_gpu invalid head_dim ({head_dim}) for d_proj ({d_proj})"
        )));
    }
    let num_heads = d_proj.div_euclid(head_dim);
    if x.len() != d_proj && x.len() != d_proj.saturating_mul(3) {
        return Err(Error::InvalidShape(format!(
            "KdaRecurrentState::step_token_gpu x.len() ({}) must equal d_proj ({d_proj}) or 3 * d_proj",
            x.len()
        )));
    }

    let dev = &registry.device;
    if is_cpu_device(dev) {
        return RecurrentLayerState::step_token(kda, x, out);
    }

    let kernels = get_or_compile_recurrent_kernels(dev)?;
    let state_gpu = ensure_kda_device_state(kda, dev)?;
    let x_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([x.len()]), x)?;
    let q_gpu = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([d_proj]))?;
    let k_gpu = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([d_proj]))?;
    let v_gpu = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([d_proj]))?;
    let decay_gpu = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_heads]))?;
    let beta_gpu = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_heads]))?;
    let out_gpu = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([d_proj]))?;

    let heads_u32 = checked_u32(num_heads, "kda num_heads")?;
    let d_u32 = checked_u32(head_dim, "kda head_dim")?;
    let proj_u32 = checked_u32(d_proj, "kda d_proj")?;
    let params = KdaTraitParams {
        num_heads: heads_u32,
        head_dim: d_u32,
        triple_qkv: u32::from(x.len() == d_proj.saturating_mul(3)),
        norm_eps: RECURRENT_NORM_EPS,
    };

    let mut rec = dev
        .recorder()
        .map_err(|e| Error::Compute(format!("KDA recurrent recorder failed: {e}")))?;
    dispatch_with(
        rec.as_mut(),
        kernels.kda_gating.as_ref(),
        Dispatch::x(heads_u32.div_ceil(RECURRENT_WORKGROUP_SIZE)),
        &[
            x_gpu.as_buffer_ref(),
            q_gpu.as_buffer_ref(),
            k_gpu.as_buffer_ref(),
            v_gpu.as_buffer_ref(),
            decay_gpu.as_buffer_ref(),
            beta_gpu.as_buffer_ref(),
        ],
        &params,
    )
    .map_err(|e| Error::Compute(format!("KDA gating dispatch failed: {e}")))?;
    record_compute_barrier(rec.as_mut())?;

    dispatch_with(
        rec.as_mut(),
        kernels.kda_recurrent.as_ref(),
        Dispatch::x(proj_u32.div_ceil(RECURRENT_WORKGROUP_SIZE)),
        &[
            q_gpu.as_buffer_ref(),
            k_gpu.as_buffer_ref(),
            v_gpu.as_buffer_ref(),
            decay_gpu.as_buffer_ref(),
            beta_gpu.as_buffer_ref(),
            state_gpu.as_buffer_ref(),
            out_gpu.as_buffer_ref(),
        ],
        &params,
    )
    .map_err(|e| Error::Compute(format!("KDA recurrent dispatch failed: {e}")))?;
    submit_and_wait_recorder(rec)?;

    let out_vec = out_gpu.read_f32()?;
    out.copy_from_slice(&out_vec);
    Ok(())
}

fn ensure_kda_device_state(
    kda: &mut KdaRecurrentState,
    dev: &Arc<dyn ComputeDevice>,
) -> Result<Arc<GpuTensor>> {
    if let Some(ref existing) = kda.device_tensor
        && Arc::ptr_eq(&existing.context, dev)
        && existing.numel() == kda.state.len()
    {
        return Ok(Arc::clone(existing));
    }
    let uploaded = Arc::new(GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::from([kda.state.len()]),
        &kda.state,
    )?);
    kda.device_tensor = Some(Arc::clone(&uploaded));
    Ok(uploaded)
}
