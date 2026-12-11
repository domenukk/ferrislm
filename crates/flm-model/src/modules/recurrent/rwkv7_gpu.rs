//! Pure-GPU compute execution (`step_token_gpu`) for [`Rwkv7State`] (`L172.D.1`).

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

use super::{RecurrentLayerState, Rwkv7LayerWeights, Rwkv7State, dim_to_f32_checked};
use crate::modules::{
    device_kernel_cache::{CachedKernel, WeakKernelBundle, get_or_compile_per_device},
    vision_transformer::gpu::{
        checked_u32, is_cpu_device, record_compute_barrier, record_gemm_step, record_tensor_copy,
        submit_and_wait_recorder,
    },
};

const RWKV7_WORKGROUP_SIZE: u32 = 64;
const SA_DOT_ALPHA: f32 = -0.15;
const FALLBACK_CM_CUR_WEIGHT: f32 = 0.85;
const RWKV7_KEY_ROTATION_OFFSET: usize = 2;

const ID_RWKV7_TOKEN_SHIFT: KernelId = KernelId::new("rwkv7_token_shift_step");
const ID_RWKV7_WKV_STEP: KernelId = KernelId::new("rwkv7_wkv_single_step");
const ID_RWKV7_RELU_SQ: KernelId = KernelId::new("rwkv7_relu_sq_step");
const ID_RWKV7_CM_FINALIZE: KernelId = KernelId::new("rwkv7_cm_finalize_step");

const ENTRY_RWKV7_TOKEN_SHIFT: &str = "rwkv7_token_shift_main";
const ENTRY_RWKV7_WKV_STEP: &str = "rwkv7_wkv_step_main";
const ENTRY_RWKV7_RELU_SQ: &str = "rwkv7_relu_sq_main";
const ENTRY_RWKV7_CM_FINALIZE: &str = "rwkv7_cm_finalize_main";

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct Rwkv7ShiftParams {
    channels: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct Rwkv7WkvStepParams {
    num_heads: u32,
    head_dim: u32,
    inv_sqrt_d: f32,
    sa_alpha: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct Rwkv7LenParams {
    len: u32,
    has_receptance: u32,
    pad0: u32,
    pad1: u32,
}

#[derive(Clone)]
struct Rwkv7CompiledKernels {
    token_shift: Arc<dyn ComputeKernel>,
    wkv_step: Arc<dyn ComputeKernel>,
    relu_sq: Arc<dyn ComputeKernel>,
    cm_finalize: Arc<dyn ComputeKernel>,
}

#[derive(Clone)]
struct WeakRwkv7CompiledKernels {
    token_shift: CachedKernel,
    wkv_step: CachedKernel,
    relu_sq: CachedKernel,
    cm_finalize: CachedKernel,
}

impl WeakKernelBundle for WeakRwkv7CompiledKernels {
    type Strong = Rwkv7CompiledKernels;

    fn downgrade_from(strong: &Self::Strong) -> Self {
        Self {
            token_shift: CachedKernel::from_arc(&strong.token_shift),
            wkv_step: CachedKernel::from_arc(&strong.wkv_step),
            relu_sq: CachedKernel::from_arc(&strong.relu_sq),
            cm_finalize: CachedKernel::from_arc(&strong.cm_finalize),
        }
    }

    fn upgrade(&self) -> Option<Self::Strong> {
        Some(Rwkv7CompiledKernels {
            token_shift: self.token_shift.upgrade()?,
            wkv_step: self.wkv_step.upgrade()?,
            relu_sq: self.relu_sq.upgrade()?,
            cm_finalize: self.cm_finalize.upgrade()?,
        })
    }
}

struct Rwkv7DeviceLayerWeights {
    cm_intermediate: usize,
    o_proj: GpuTensor,
    channel_mix_k: GpuTensor,
    cm_key_proj: GpuTensor,
    cm_value_proj: GpuTensor,
    cm_receptance_proj: Option<GpuTensor>,
    cm_in_gpu: GpuTensor,
    k_pre_gpu: GpuTensor,
    k_sq_gpu: GpuTensor,
    cm_val_gpu: GpuTensor,
    rec_vec_gpu: GpuTensor,
}

struct Rwkv7DeviceBuffers {
    device: Weak<dyn ComputeDevice>,
    dirty_on_gpu: bool,
    tm_shift: GpuTensor,
    cm_shift: GpuTensor,
    wkv_state: GpuTensor,
    time_mix: GpuTensor,
    time_decay: GpuTensor,
    time_first: GpuTensor,
    r_proj: GpuTensor,
    k_proj: GpuTensor,
    v_proj: GpuTensor,
    fallback_cm_mu: GpuTensor,
    x_gpu: GpuTensor,
    x_mixed_gpu: GpuTensor,
    r_gpu: GpuTensor,
    k_gpu: GpuTensor,
    v_gpu: GpuTensor,
    wkv_out_gpu: GpuTensor,
    tm_out_gpu: GpuTensor,
    out_gpu: GpuTensor,
    layer_weights: Option<Rwkv7DeviceLayerWeights>,
}

type DirtyHostState = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Persistent GPU recurrent state slot for [`Rwkv7State`] (`L172.D.1`).
pub(crate) struct Rwkv7GpuSlot {
    inner: Mutex<Option<Rwkv7DeviceBuffers>>,
    requested: std::sync::atomic::AtomicBool,
}

impl std::fmt::Debug for Rwkv7GpuSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rwkv7GpuSlot").finish_non_exhaustive()
    }
}

impl Clone for Rwkv7GpuSlot {
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl Rwkv7GpuSlot {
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
        channels: usize,
        wkv_len: usize,
    ) -> Result<Option<DirtyHostState>> {
        let (tm_gpu, cm_gpu, wkv_gpu) = {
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
            let triple = (
                bufs.tm_shift.clone(),
                bufs.cm_shift.clone(),
                bufs.wkv_state.clone(),
            );
            drop(guard);
            triple
        };
        let tm = tm_gpu.read_f32()?;
        let cm = cm_gpu.read_f32()?;
        let wkv = wkv_gpu.read_f32()?;
        if tm.len() != channels || cm.len() != channels || wkv.len() != wkv_len {
            return Err(Error::InvalidShape(
                "Rwkv7GpuSlot state buffer dimension mismatch".to_owned(),
            ));
        }
        Ok(Some((tm, cm, wkv)))
    }

    pub(crate) fn peek_dirty_host_state(
        &self,
        channels: usize,
        wkv_len: usize,
    ) -> Option<DirtyHostState> {
        let (tm_gpu, cm_gpu, wkv_gpu) = {
            let guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let bufs = guard.as_ref()?;
            if !bufs.dirty_on_gpu {
                return None;
            }
            let triple = (
                bufs.tm_shift.clone(),
                bufs.cm_shift.clone(),
                bufs.wkv_state.clone(),
            );
            drop(guard);
            triple
        };
        let tm = match tm_gpu.read_f32() {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, "Rwkv7GpuSlot snapshot tm_shift readback failed");
                return None;
            }
        };
        let cm = match cm_gpu.read_f32() {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, "Rwkv7GpuSlot snapshot cm_shift readback failed");
                return None;
            }
        };
        let wkv = match wkv_gpu.read_f32() {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, "Rwkv7GpuSlot snapshot wkv_state readback failed");
                return None;
            }
        };
        if tm.len() != channels || cm.len() != channels || wkv.len() != wkv_len {
            return None;
        }
        Some((tm, cm, wkv))
    }
}

fn compile_rwkv7_mode(
    device: &dyn ComputeDevice,
    id: KernelId,
    mode: u32,
    entry: &'static str,
) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = flm_ops::shader::recurrent_rwkv7::Params::builder()
        .workgroup_size(RWKV7_WORKGROUP_SIZE)
        .mode(mode)
        .build()
        .template();
    let spec = flm_ops::embedded_spirv::resolve_kernel_spec(device, id, entry, Some(&tpl), None);
    device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile {id} failed: {e}")))
}

fn get_or_compile_rwkv7_kernels(device: &Arc<dyn ComputeDevice>) -> Result<Rwkv7CompiledKernels> {
    static CACHE: PerDevice<WeakRwkv7CompiledKernels> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        Ok(Rwkv7CompiledKernels {
            token_shift: compile_rwkv7_mode(
                device.as_ref(),
                ID_RWKV7_TOKEN_SHIFT,
                0,
                ENTRY_RWKV7_TOKEN_SHIFT,
            )?,
            wkv_step: compile_rwkv7_mode(
                device.as_ref(),
                ID_RWKV7_WKV_STEP,
                1,
                ENTRY_RWKV7_WKV_STEP,
            )?,
            relu_sq: compile_rwkv7_mode(device.as_ref(), ID_RWKV7_RELU_SQ, 2, ENTRY_RWKV7_RELU_SQ)?,
            cm_finalize: compile_rwkv7_mode(
                device.as_ref(),
                ID_RWKV7_CM_FINALIZE,
                3,
                ENTRY_RWKV7_CM_FINALIZE,
            )?,
        })
    })
}

fn build_fallback_rkv_matrices(
    num_heads: usize,
    head_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let channels = num_heads * head_dim;
    let inv_d = 1.0_f32 / dim_to_f32_checked(head_dim).sqrt();
    let mut r_mat = vec![0.0_f32; channels * channels];
    let mut k_mat = vec![0.0_f32; channels * channels];
    let mut v_mat = vec![0.0_f32; channels * channels];
    for h in 0..num_heads {
        for j in 0..head_dim {
            let dst = h * head_dim + j;
            let src_k = h * head_dim + (j + RWKV7_KEY_ROTATION_OFFSET) % head_dim;
            let diag_idx = dst * channels + dst;
            let rot_idx = dst * channels + src_k;
            let r_slot = r_mat
                .get_mut(diag_idx)
                .ok_or_else(|| Error::InvalidShape("RWKV7 fallback r_mat OOB".to_owned()))?;
            *r_slot = inv_d;
            let k_slot = k_mat
                .get_mut(rot_idx)
                .ok_or_else(|| Error::InvalidShape("RWKV7 fallback k_mat OOB".to_owned()))?;
            *k_slot = inv_d;
            let v_slot = v_mat
                .get_mut(diag_idx)
                .ok_or_else(|| Error::InvalidShape("RWKV7 fallback v_mat OOB".to_owned()))?;
            *v_slot = 1.0;
        }
    }
    Ok((r_mat, k_mat, v_mat))
}

impl Rwkv7State {
    /// Advance [`Rwkv7State`] by a single token `x` (`[channels]`) on GPU (`L172.D.1`).
    ///
    /// Executes time-mix token-shift, `r`/`k`/`v`/`o` projections (`gemm_f32`), generalized
    /// delta-rule WKV-7 state update + in-context bonus readout, and channel-mix token-shift +
    /// `ReLU^2` FFN + optional sigmoid receptance gate in a single GPU submission with persistent
    /// on-device recurrent state and weights (reading back only `out`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Compute`] if dimensions mismatch or GPU dispatch fails.
    pub fn step_token_gpu(
        &mut self,
        registry: &KernelRegistry,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let channels = self.channels();
        if x.len() != channels || out.len() != channels {
            return Err(Error::InvalidShape(format!(
                "Rwkv7State::step_token_gpu expected dim {channels}, got x={} out={}",
                x.len(),
                out.len()
            )));
        }
        if channels == 0 {
            return Ok(());
        }

        let dev = &registry.device;
        if is_cpu_device(dev) {
            return RecurrentLayerState::step_token(self, x, out);
        }

        let kernels = get_or_compile_rwkv7_kernels(dev)?;
        let ch_u32 = checked_u32(channels, "rwkv7 channels")?;
        let h_u32 = checked_u32(self.num_heads, "rwkv7 num_heads")?;
        let d_u32 = checked_u32(self.head_dim, "rwkv7 head_dim")?;
        let inv_sqrt_d = 1.0_f32 / dim_to_f32_checked(self.head_dim).sqrt();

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
            .ok_or_else(|| Error::Compute("Rwkv7GpuSlot missing after init".to_owned()))?;

        bufs.x_gpu.write_f32(x)?;
        Self::record_and_submit_step_gpu(
            registry,
            &kernels,
            bufs,
            channels,
            (ch_u32, h_u32, d_u32, inv_sqrt_d),
        )?;
        bufs.dirty_on_gpu = true;
        gpu_compute::Binding::buffer(&bufs.out_gpu)
            .read_bytes(
                gpu_compute::Binding::offset_bytes(&bufs.out_gpu),
                bytemuck::cast_slice_mut(out),
            )
            .map_err(|e| Error::Compute(format!("Rwkv7 out_gpu readback failed: {e}")))?;
        drop(guard);
        Ok(())
    }

    fn allocate_device_buffers(&self, dev: &Arc<dyn ComputeDevice>) -> Result<Rwkv7DeviceBuffers> {
        let channels = self.channels();
        let tm_slice = self.token_shift_state.get(0..channels).ok_or_else(|| {
            Error::InvalidShape("Rwkv7State token_shift_state tm slice OOB".to_owned())
        })?;
        let cm_slice = self
            .token_shift_state
            .get(channels..2 * channels)
            .ok_or_else(|| {
                Error::InvalidShape("Rwkv7State token_shift_state cm slice OOB".to_owned())
            })?;

        let row_shape = Shape::from([1, channels]);
        let vec_shape = Shape::from([channels]);
        let sq_shape = Shape::from([channels, channels]);

        let (r_w, k_w, v_w) = if let Some(ref lw) = self.layer_weights {
            (lw.r_proj.clone(), lw.k_proj.clone(), lw.v_proj.clone())
        } else {
            build_fallback_rkv_matrices(self.num_heads, self.head_dim)?
        };

        let layer_weights = match self.layer_weights {
            Some(ref lw) => Some(Self::upload_layer_weights(dev, channels, lw)?),
            None => None,
        };

        Ok(Rwkv7DeviceBuffers {
            device: Arc::downgrade(dev),
            dirty_on_gpu: false,
            tm_shift: GpuTensor::from_f32(Arc::clone(dev), vec_shape, tm_slice)?,
            cm_shift: GpuTensor::from_f32(Arc::clone(dev), vec_shape, cm_slice)?,
            wkv_state: GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([self.wkv_state.len()]),
                &self.wkv_state,
            )?,
            time_mix: GpuTensor::from_f32(Arc::clone(dev), vec_shape, &self.time_mix)?,
            time_decay: GpuTensor::from_f32(Arc::clone(dev), vec_shape, &self.time_decay)?,
            time_first: GpuTensor::from_f32(Arc::clone(dev), vec_shape, &self.time_first)?,
            r_proj: GpuTensor::from_f32(Arc::clone(dev), sq_shape, &r_w)?,
            k_proj: GpuTensor::from_f32(Arc::clone(dev), sq_shape, &k_w)?,
            v_proj: GpuTensor::from_f32(Arc::clone(dev), sq_shape, &v_w)?,
            fallback_cm_mu: GpuTensor::from_f32(
                Arc::clone(dev),
                vec_shape,
                &vec![FALLBACK_CM_CUR_WEIGHT; channels],
            )?,
            x_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            x_mixed_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            r_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            k_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            v_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            wkv_out_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            tm_out_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            out_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            layer_weights,
        })
    }

    fn upload_layer_weights(
        dev: &Arc<dyn ComputeDevice>,
        channels: usize,
        lw: &Rwkv7LayerWeights,
    ) -> Result<Rwkv7DeviceLayerWeights> {
        let inter = lw.cm_intermediate;
        let sq_shape = Shape::from([channels, channels]);
        let row_shape = Shape::from([1, channels]);
        let inter_row_shape = Shape::from([1, inter]);
        let cm_receptance_proj = match lw.cm_receptance_proj {
            Some(ref rec_w) => Some(GpuTensor::from_f32(Arc::clone(dev), sq_shape, rec_w)?),
            None => None,
        };
        Ok(Rwkv7DeviceLayerWeights {
            cm_intermediate: inter,
            o_proj: GpuTensor::from_f32(Arc::clone(dev), sq_shape, &lw.o_proj)?,
            channel_mix_k: GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([channels]),
                &lw.channel_mix_k,
            )?,
            cm_key_proj: GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([inter, channels]),
                &lw.cm_key_proj,
            )?,
            cm_value_proj: GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([channels, inter]),
                &lw.cm_value_proj,
            )?,
            cm_receptance_proj,
            cm_in_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            k_pre_gpu: GpuTensor::alloc_f32(Arc::clone(dev), inter_row_shape)?,
            k_sq_gpu: GpuTensor::alloc_f32(Arc::clone(dev), inter_row_shape)?,
            cm_val_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
            rec_vec_gpu: GpuTensor::alloc_f32(Arc::clone(dev), row_shape)?,
        })
    }

    fn record_and_submit_step_gpu(
        registry: &KernelRegistry,
        kernels: &Rwkv7CompiledKernels,
        bufs: &Rwkv7DeviceBuffers,
        channels: usize,
        (ch_u32, h_u32, d_u32, inv_sqrt_d): (u32, u32, u32, f32),
    ) -> Result<()> {
        let dev = &registry.device;
        let shift_params = Rwkv7ShiftParams {
            channels: ch_u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let wkv_params = Rwkv7WkvStepParams {
            num_heads: h_u32,
            head_dim: d_u32,
            inv_sqrt_d,
            sa_alpha: SA_DOT_ALPHA,
        };
        let ch_grid = Dispatch::x(ch_u32.div_ceil(RWKV7_WORKGROUP_SIZE));
        let rkv_spec = GemmF32Spec::new(1, channels, channels, GemmLayout::NT);

        let mut rec = dev
            .recorder()
            .map_err(|e| Error::Compute(format!("RWKV7 step recorder failed: {e}")))?;

        dispatch_with(
            rec.as_mut(),
            kernels.token_shift.as_ref(),
            ch_grid,
            &[
                bufs.x_gpu.as_buffer_ref(),
                bufs.time_mix.as_buffer_ref(),
                bufs.tm_shift.as_buffer_ref(),
                bufs.x_mixed_gpu.as_buffer_ref(),
            ],
            &shift_params,
        )
        .map_err(|e| Error::Compute(format!("RWKV7 tm_shift dispatch failed: {e}")))?;
        record_compute_barrier(rec.as_mut())?;

        record_gemm_step(
            rec.as_mut(),
            registry,
            &bufs.x_mixed_gpu,
            &bufs.r_proj,
            &bufs.r_gpu,
            rkv_spec,
        )?;
        record_gemm_step(
            rec.as_mut(),
            registry,
            &bufs.x_mixed_gpu,
            &bufs.k_proj,
            &bufs.k_gpu,
            rkv_spec,
        )?;
        record_gemm_step(
            rec.as_mut(),
            registry,
            &bufs.x_mixed_gpu,
            &bufs.v_proj,
            &bufs.v_gpu,
            rkv_spec,
        )?;
        record_compute_barrier(rec.as_mut())?;

        dispatch_with(
            rec.as_mut(),
            kernels.wkv_step.as_ref(),
            ch_grid,
            &[
                bufs.x_mixed_gpu.as_buffer_ref(),
                bufs.r_gpu.as_buffer_ref(),
                bufs.k_gpu.as_buffer_ref(),
                bufs.v_gpu.as_buffer_ref(),
                bufs.time_decay.as_buffer_ref(),
                bufs.time_first.as_buffer_ref(),
                bufs.wkv_state.as_buffer_ref(),
                bufs.wkv_out_gpu.as_buffer_ref(),
            ],
            &wkv_params,
        )
        .map_err(|e| Error::Compute(format!("RWKV7 wkv_step dispatch failed: {e}")))?;
        record_compute_barrier(rec.as_mut())?;

        if let Some(ref lw) = bufs.layer_weights {
            Self::record_weighted_channel_mix_gpu(
                rec.as_mut(),
                registry,
                kernels,
                bufs,
                lw,
                channels,
                ch_u32,
            )?;
        } else {
            dispatch_with(
                rec.as_mut(),
                kernels.token_shift.as_ref(),
                ch_grid,
                &[
                    bufs.wkv_out_gpu.as_buffer_ref(),
                    bufs.fallback_cm_mu.as_buffer_ref(),
                    bufs.cm_shift.as_buffer_ref(),
                    bufs.out_gpu.as_buffer_ref(),
                ],
                &shift_params,
            )
            .map_err(|e| Error::Compute(format!("RWKV7 fallback cm_shift failed: {e}")))?;
        }

        submit_and_wait_recorder(rec)
    }

    fn record_weighted_channel_mix_gpu(
        rec: &mut dyn gpu_compute::CommandRecorder,
        registry: &KernelRegistry,
        kernels: &Rwkv7CompiledKernels,
        bufs: &Rwkv7DeviceBuffers,
        lw: &Rwkv7DeviceLayerWeights,
        channels: usize,
        ch_u32: u32,
    ) -> Result<()> {
        let ch_grid = Dispatch::x(ch_u32.div_ceil(RWKV7_WORKGROUP_SIZE));
        let shift_params = Rwkv7ShiftParams {
            channels: ch_u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        record_tensor_copy(rec, &bufs.x_gpu, &bufs.tm_out_gpu)?;
        record_gemm_step(
            rec,
            registry,
            &bufs.wkv_out_gpu,
            &lw.o_proj,
            &bufs.tm_out_gpu,
            GemmF32Spec::new(1, channels, channels, GemmLayout::NT).with_alpha_beta(1.0, 1.0),
        )?;
        record_compute_barrier(rec)?;

        dispatch_with(
            rec,
            kernels.token_shift.as_ref(),
            ch_grid,
            &[
                bufs.tm_out_gpu.as_buffer_ref(),
                lw.channel_mix_k.as_buffer_ref(),
                bufs.cm_shift.as_buffer_ref(),
                lw.cm_in_gpu.as_buffer_ref(),
            ],
            &shift_params,
        )
        .map_err(|e| Error::Compute(format!("RWKV7 cm_shift dispatch failed: {e}")))?;
        record_compute_barrier(rec)?;

        let inter = lw.cm_intermediate;
        let inter_u32 = checked_u32(inter, "rwkv7 cm_intermediate")?;
        record_gemm_step(
            rec,
            registry,
            &lw.cm_in_gpu,
            &lw.cm_key_proj,
            &lw.k_pre_gpu,
            GemmF32Spec::new(1, inter, channels, GemmLayout::NT),
        )?;
        record_compute_barrier(rec)?;

        let relu_params = Rwkv7LenParams {
            len: inter_u32,
            has_receptance: 0,
            pad0: 0,
            pad1: 0,
        };
        dispatch_with(
            rec,
            kernels.relu_sq.as_ref(),
            Dispatch::x(inter_u32.div_ceil(RWKV7_WORKGROUP_SIZE)),
            &[lw.k_pre_gpu.as_buffer_ref(), lw.k_sq_gpu.as_buffer_ref()],
            &relu_params,
        )
        .map_err(|e| Error::Compute(format!("RWKV7 relu_sq dispatch failed: {e}")))?;
        record_compute_barrier(rec)?;

        record_gemm_step(
            rec,
            registry,
            &lw.k_sq_gpu,
            &lw.cm_value_proj,
            &lw.cm_val_gpu,
            GemmF32Spec::new(1, channels, inter, GemmLayout::NT),
        )?;

        let has_receptance = if let Some(ref rec_w) = lw.cm_receptance_proj {
            record_gemm_step(
                rec,
                registry,
                &lw.cm_in_gpu,
                rec_w,
                &lw.rec_vec_gpu,
                GemmF32Spec::new(1, channels, channels, GemmLayout::NT),
            )?;
            1_u32
        } else {
            0_u32
        };
        record_compute_barrier(rec)?;

        let fin_params = Rwkv7LenParams {
            len: ch_u32,
            has_receptance,
            pad0: 0,
            pad1: 0,
        };
        dispatch_with(
            rec,
            kernels.cm_finalize.as_ref(),
            ch_grid,
            &[
                bufs.tm_out_gpu.as_buffer_ref(),
                lw.cm_val_gpu.as_buffer_ref(),
                lw.rec_vec_gpu.as_buffer_ref(),
                bufs.out_gpu.as_buffer_ref(),
            ],
            &fin_params,
        )
        .map_err(|e| Error::Compute(format!("RWKV7 cm_finalize dispatch failed: {e}")))?;
        Ok(())
    }
}
