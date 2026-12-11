//! GPU and multi-target `QLoRA` trainer (`GpuLoraTrainer`, `LoraStepParams`, `GpuLoraStepReport`)
//! and non-blocking async device scalar readback helpers (`L82.D`, `L172.D.2`, `Wave 3D`).

use core::mem::size_of;
use std::sync::{Arc, Mutex};

use super::{
    BackwardBackend, FrozenLinear4Bit, LoraAdapterGradients, LoraOptimizerMoments,
    LoraProjectionTarget, MultiTargetLayerWeights, MultiTargetLoraConfig, TinyCpuTrainer,
    TrainableLoraAdapter, gpu_resident::GpuLoraDeviceState,
};
use crate::{
    backward::{
        gpu_lora_forward_and_backward_masked_with, gpu_lora_forward_hidden_with_tape_masked,
        gpu_lora_init_seeded, tiny_trainer_forward_and_backward_gpu, u32_targets_to_i32_labels,
    },
    forward::SequenceMaskPlan,
    optim::{AdamWConfig, DEFAULT_MAX_GRAD_NORM},
    tape::{BackwardExecutionReport, Tape},
};

const F32_BYTE_WIDTH: usize = size_of::<f32>();
const MIN_AFFINE4_GROUP_SIZE: usize = 8;
const PACKED_U4_PER_U32: usize = 8;
const CANONICAL_REDUCE_LANES: usize = 8;
const NIBBLE_SHIFT_BITS: usize = 4;
const NIBBLE_MASK_U32: u32 = 0xF;
const ERR_LORA_PARAM_OOB: &str = "adapter_idx or param_idx out of bounds";
const ERR_EMPTY_SCALAR_READBACK: &str = "async scalar readback returned zero f32 elements";

#[inline(never)]
fn ieee_f32_mul(lhs: f32, rhs: f32) -> f32 {
    core::hint::black_box(lhs * rhs)
}

fn reduce_eight_lanes([l0, l1, l2, l3, l4, l5, l6, l7]: [f32; CANONICAL_REDUCE_LANES]) -> f32 {
    ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))
}

fn ieee_f32_group_dot_and_sum(x_group: &[f32], w_group: &[u32]) -> (f32, f32) {
    let mut dot_lanes = [0.0_f32; CANONICAL_REDUCE_LANES];
    let mut sum_lanes = [0.0_f32; CANONICAL_REDUCE_LANES];
    for (x_chunk, &word) in x_group.chunks(PACKED_U4_PER_U32).zip(w_group) {
        let lanes = x_chunk.iter().zip(&mut dot_lanes).zip(&mut sum_lanes);
        for (nib, ((&xv, d_lane), s_lane)) in lanes.enumerate() {
            let q = ((word >> (nib * NIBBLE_SHIFT_BITS)) & NIBBLE_MASK_U32) as u8;
            *d_lane += ieee_f32_mul(xv, f32::from(q));
            *s_lane += xv;
        }
    }
    (reduce_eight_lanes(dot_lanes), reduce_eight_lanes(sum_lanes))
}

impl FrozenLinear4Bit {
    pub(crate) fn forward_token_ieee_f32(&self, x: &[f32], out: &mut [f32]) {
        let gs = self.quantized.group_size.max(MIN_AFFINE4_GROUP_SIZE);
        let (wpg, wpr, gpr) = (
            gs.div_euclid(PACKED_U4_PER_U32),
            self.in_features.div_ceil(PACKED_U4_PER_U32),
            self.in_features.div_ceil(gs),
        );
        let x_in = match x.get(..self.in_features) {
            Some(s) => s,
            None => x,
        };
        for (row, out_slot) in out.iter_mut().take(self.out_features).enumerate() {
            let (Some(wr), Some(sr), Some(br)) = (
                self.quantized.w_q.get(row * wpr..(row + 1) * wpr),
                self.quantized.scales.get(row * gpr..(row + 1) * gpr),
                self.quantized.biases.get(row * gpr..(row + 1) * gpr),
            ) else {
                *out_slot = 0.0;
                continue;
            };
            let mut acc = 0.0_f32;
            for ((xg, wg), (&s, &b)) in x_in.chunks(gs).zip(wr.chunks(wpg)).zip(sr.iter().zip(br)) {
                let (dot, x_sum) = ieee_f32_group_dot_and_sum(xg, wg);
                acc += ieee_f32_mul(s, dot) + ieee_f32_mul(b, x_sum);
            }
            *out_slot = acc;
        }
    }
}

impl TinyCpuTrainer {
    /// Compute central finite-difference gradient $\frac{\mathcal{L}(\theta + \varepsilon) - \mathcal{L}(\theta - \varepsilon)}{2\varepsilon}$ for `adapters[adapter_idx].lora_a[param_idx]`.
    ///
    /// # Errors
    /// Returns an error if `forward_with_tape` fails.
    pub fn central_finite_diff_lora_a(
        &mut self,
        tape: &mut Tape,
        adapter_idx: usize,
        param_idx: usize,
        tokens: &[u32],
        targets: &[u32],
        eps: f32,
    ) -> Result<f32, &'static str> {
        let orig = self
            .adapters
            .get(adapter_idx)
            .and_then(|a| a.lora_a.get(param_idx))
            .copied()
            .ok_or(ERR_LORA_PARAM_OOB)?;
        let set_p = |adapters: &mut [TrainableLoraAdapter], val: f32| {
            if let Some(p) = adapters
                .get_mut(adapter_idx)
                .and_then(|a| a.lora_a.get_mut(param_idx))
            {
                *p = val;
            }
        };
        set_p(&mut self.adapters, orig + eps);
        let loss_plus = self.forward_with_tape(tape, tokens, targets)?;
        set_p(&mut self.adapters, orig - eps);
        let loss_minus = self.forward_with_tape(tape, tokens, targets)?;
        set_p(&mut self.adapters, orig);
        Ok((loss_plus - loss_minus) / (2.0 * eps))
    }

    /// Execute forward + GPU-accelerated segment-recomputing backward pass on `device` (`L172.D.2`).
    ///
    /// # Errors
    /// Returns an error if `forward_with_tape` or any GPU backward kernel fails.
    pub fn forward_and_backward_gpu(
        &self,
        device: &Arc<dyn gpu_compute::ComputeDevice>,
        tape: &mut Tape,
        tokens: &[u32],
        targets: &[u32],
    ) -> Result<(f32, Vec<LoraAdapterGradients>, BackwardExecutionReport), String> {
        tiny_trainer_forward_and_backward_gpu(self, device, tape, tokens, targets)
    }

    /// Execute one complete GPU `LoRA` training step (`forward_and_backward_gpu` + `global_norm_gpu` + `adamw_step_gpu`).
    ///
    /// # Errors
    /// Returns an error if forward/backward or `adamw_step_gpu` fails.
    pub fn step_gpu(
        &mut self,
        device: &Arc<dyn gpu_compute::ComputeDevice>,
        tape: &mut Tape,
        tokens: &[u32],
        targets: &[u32],
        moments: &mut LoraOptimizerMoments,
        step_params: LoraStepParams,
    ) -> Result<GpuLoraStepReport, String> {
        let (loss, grads, backward_report) =
            self.forward_and_backward_gpu(device, tape, tokens, targets)?;
        let bk = BackwardBackend::Gpu(device);
        let grad_norm = moments.step_adamw(bk, &mut self.adapters, &grads, step_params)?;
        Ok(GpuLoraStepReport {
            loss,
            grad_norm,
            grads,
            backward_report,
        })
    }
}

/// Learning rate, `AdamW` hyperparameters, and global-norm clip ceiling for a `LoRA` step.
#[derive(Debug, Clone, Copy)]
pub struct LoraStepParams {
    /// Step learning rate.
    pub lr: f32,
    /// `AdamW` hyperparameters.
    pub adamw: AdamWConfig,
    /// Global gradient norm clipping ceiling (`0.0` disables clipping).
    pub max_grad_norm: f32,
}

impl LoraStepParams {
    /// Construct [`LoraStepParams`] with default [`AdamWConfig`] and [`DEFAULT_MAX_GRAD_NORM`].
    #[must_use]
    pub fn with_lr(lr: f32) -> Self {
        Self {
            lr,
            adamw: AdamWConfig::default(),
            max_grad_norm: DEFAULT_MAX_GRAD_NORM,
        }
    }
}

/// Per-step scalar loss, global gradient norm, and per-adapter gradients returned by `step_gpu` / `step_cpu`.
#[derive(Debug, Clone)]
pub struct GpuLoraStepReport {
    /// Mean token cross-entropy loss.
    pub loss: f32,
    /// Unclipped global `L2` gradient norm across all trainable `LoRA` parameters.
    pub grad_norm: f32,
    /// Per-adapter gradients `(d_lora_a, d_lora_b)`.
    pub grads: Vec<LoraAdapterGradients>,
    /// Segment-recompute traversal report from [`Tape`].
    pub backward_report: BackwardExecutionReport,
}

/// Multi-target GQA + `SwiGLU` `QLoRA` trainer dispatching Wave 1 & Wave 2 GPU backward kernels
/// with persistent device-resident weights, adapters, and `AdamW` moments (`L172.D.2`, `Wave 3D`).
#[derive(Debug)]
pub struct GpuLoraTrainer {
    /// Multi-target model and `LoRA` configuration.
    pub config: MultiTargetLoraConfig,
    /// Token embedding lookup table (`[vocab_size, hidden_size]`).
    pub embeddings: Vec<f32>,
    /// Per-layer frozen 4-bit GQA + `SwiGLU` weights and adapter slot indices.
    pub layers: Vec<MultiTargetLayerWeights>,
    /// Final `RMSNorm` scale (`[hidden_size]`).
    pub final_norm: Vec<f32>,
    /// Frozen 4-bit `lm_head` (`[vocab_size, hidden_size]`).
    pub lm_head: FrozenLinear4Bit,
    /// Trainable `LoRA` adapters across all layers and active target projections.
    pub adapters: Vec<TrainableLoraAdapter>,
    /// Target projection identifier corresponding 1:1 with `adapters`.
    pub adapter_targets: Vec<LoraProjectionTarget>,
    /// Cached device-resident weights and optimizer state uploaded once per device.
    device_state: Mutex<Option<GpuLoraDeviceState>>,
}

impl Clone for GpuLoraTrainer {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            embeddings: self.embeddings.clone(),
            layers: self.layers.clone(),
            final_norm: self.final_norm.clone(),
            lm_head: self.lm_head.clone(),
            adapters: self.adapters.clone(),
            adapter_targets: self.adapter_targets.clone(),
            device_state: Mutex::new(None),
        }
    }
}

impl GpuLoraTrainer {
    pub(crate) const fn from_parts(
        config: MultiTargetLoraConfig,
        embeddings: Vec<f32>,
        layers: Vec<MultiTargetLayerWeights>,
        final_norm: Vec<f32>,
        lm_head: FrozenLinear4Bit,
        adapters: Vec<TrainableLoraAdapter>,
        adapter_targets: Vec<LoraProjectionTarget>,
    ) -> Self {
        Self {
            config,
            embeddings,
            layers,
            final_norm,
            lm_head,
            adapters,
            adapter_targets,
            device_state: Mutex::new(None),
        }
    }

    /// Deterministically initialize a multi-target [`GpuLoraTrainer`] from `config` and `seed`.
    ///
    /// # Errors
    /// Returns an error if `config.validate()` fails.
    pub fn new_seeded(config: MultiTargetLoraConfig, seed: u64) -> Result<Self, String> {
        gpu_lora_init_seeded(config, seed)
    }

    /// Invalidate cached GPU-resident weights after host checkpoint loading or `--resume` restoration.
    pub fn invalidate_device_state(&self) {
        let mut guard = match self.device_state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = None;
    }

    /// Return the total number of host-to-GPU full weight uploads executed on this trainer (`1` across multi-step runs).
    #[must_use]
    pub fn gpu_weight_upload_count(&self) -> usize {
        let guard = match self.device_state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.as_ref().map_or(0, |s| s.weight_upload_count)
    }

    /// Return live device VRAM bytes currently allocated by resident weights, adapters, and moments (`0` on CPU).
    #[must_use]
    pub fn live_device_bytes(&self) -> u64 {
        let guard = match self.device_state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .as_ref()
            .map_or(0, GpuLoraDeviceState::live_device_bytes)
    }

    /// Return live host RAM capacity bytes held by this [`GpuLoraTrainer`].
    #[must_use]
    pub fn live_host_bytes(&self) -> u64 {
        let f_lin = |lin: &FrozenLinear4Bit| -> u64 {
            let w = (lin.quantized.w_q.capacity() * size_of::<u32>()) as u64;
            let s = (lin.quantized.scales.capacity() * size_of::<f32>()) as u64;
            let b = (lin.quantized.biases.capacity() * size_of::<f32>()) as u64;
            w + s + b
        };
        let mut bytes = ((self.embeddings.capacity() + self.final_norm.capacity()) * F32_BYTE_WIDTH)
            as u64
            + f_lin(&self.lm_head);
        for l in &self.layers {
            bytes += ((l.input_layernorm.capacity() + l.post_attention_layernorm.capacity())
                * F32_BYTE_WIDTH) as u64;
            for p in &l.projections {
                bytes += f_lin(p);
            }
            if let Some(ref kp) = l.kda_params {
                bytes += kp.host_capacity_bytes(f_lin);
            }
            if let Some(ref mp) = l.moe_params {
                bytes += mp.host_capacity_bytes(f_lin);
            }
        }
        for a in &self.adapters {
            bytes += ((a.lora_a.capacity() + a.lora_b.capacity()) * F32_BYTE_WIDTH) as u64;
        }
        bytes
    }

    pub(crate) fn warm_resident_device(
        &self,
        dev: &Arc<dyn gpu_compute::ComputeDevice>,
        moments: Option<&LoraOptimizerMoments>,
    ) -> Result<(), String> {
        self.with_resident_device(dev, moments, |state| {
            tracing::trace!(
                uploads = state.weight_upload_count,
                "warmed resident GPU LoRA state"
            );
            Ok(())
        })
    }

    fn with_resident_device<T, F>(
        &self,
        dev: &Arc<dyn gpu_compute::ComputeDevice>,
        moments: Option<&LoraOptimizerMoments>,
        run: F,
    ) -> Result<T, String>
    where
        F: FnOnce(&GpuLoraDeviceState) -> Result<T, String>,
    {
        let mut guard = match self.device_state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let target_ptr = Arc::as_ptr(dev).cast::<()>() as usize;
        let prev_uploads = guard.as_ref().map_or(0, |s| s.weight_upload_count);
        let needs_init = guard
            .as_ref()
            .is_none_or(|s| s.device_ptr != target_ptr || s.adapters.len() != self.adapters.len());
        if needs_init {
            let initialized = GpuLoraDeviceState::initialize(
                dev,
                &self.layers,
                &self.lm_head,
                &self.adapters,
                moments,
                prev_uploads,
            )?;
            *guard = Some(initialized);
        }
        let res = {
            let state = guard.as_ref().ok_or_else(|| {
                "resident GPU trainer state missing after initialization".to_owned()
            })?;
            run(state)
        };
        drop(guard);
        res
    }

    /// Run forward pass while recording `Op`s and layer-boundary checkpoints onto `tape`.
    ///
    /// # Errors
    /// Returns an error if `tokens` / `targets` are invalid or `SavedTensors` checkpointing fails.
    pub fn forward_with_tape(
        &self,
        tape: &mut Tape,
        tok: &[u32],
        tgt: &[u32],
    ) -> Result<f32, String> {
        let labels = u32_targets_to_i32_labels(tgt)?;
        let mask_plan = SequenceMaskPlan::single_sequence(tok.len()).map_err(str::to_owned)?;
        gpu_lora_forward_hidden_with_tape_masked(
            self,
            BackwardBackend::Cpu,
            None,
            tape,
            tok,
            &labels,
            &mask_plan,
        )
        .map(|(loss, _)| loss)
    }

    /// Execute forward and CPU reference backward across all active multi-target `LoRA` modules.
    ///
    /// # Errors
    /// Returns an error if forward or CPU backward fails.
    pub fn forward_and_backward_cpu(
        &self,
        tape: &mut Tape,
        tok: &[u32],
        tgt: &[u32],
    ) -> Result<(f32, Vec<LoraAdapterGradients>, BackwardExecutionReport), String> {
        let labels = u32_targets_to_i32_labels(tgt)?;
        let mask_plan = SequenceMaskPlan::single_sequence(tok.len()).map_err(str::to_owned)?;
        self.forward_and_backward_masked_cpu(tape, tok, &labels, &mask_plan)
    }

    /// Execute masked CPU forward + backward honoring `SFT_IGNORE_INDEX` (`-100`) and [`SequenceMaskPlan`].
    ///
    /// # Errors
    /// Returns an error if forward, backward, or token/label validation fails.
    pub fn forward_and_backward_masked_cpu(
        &self,
        tape: &mut Tape,
        tok: &[u32],
        labels: &[i32],
        mask_plan: &SequenceMaskPlan,
    ) -> Result<(f32, Vec<LoraAdapterGradients>, BackwardExecutionReport), String> {
        gpu_lora_forward_and_backward_masked_with(
            self,
            BackwardBackend::Cpu,
            None,
            tape,
            tok,
            labels,
            mask_plan,
        )
    }

    /// Execute forward and GPU backward using device-resident base weights and `LoRA` adapters.
    ///
    /// # Errors
    /// Returns an error if forward or GPU backward execution fails.
    pub fn forward_and_backward_gpu(
        &self,
        dev: &Arc<dyn gpu_compute::ComputeDevice>,
        tape: &mut Tape,
        tok: &[u32],
        tgt: &[u32],
    ) -> Result<(f32, Vec<LoraAdapterGradients>, BackwardExecutionReport), String> {
        let labels = u32_targets_to_i32_labels(tgt)?;
        let mask_plan = SequenceMaskPlan::single_sequence(tok.len()).map_err(str::to_owned)?;
        self.forward_and_backward_masked_gpu(dev, tape, tok, &labels, &mask_plan)
    }

    /// Execute masked GPU forward + backward using device-resident base weights and `LoRA` adapters.
    ///
    /// # Errors
    /// Returns an error if forward, GPU backward, or token/label validation fails.
    pub fn forward_and_backward_masked_gpu(
        &self,
        dev: &Arc<dyn gpu_compute::ComputeDevice>,
        tape: &mut Tape,
        tok: &[u32],
        labels: &[i32],
        mask_plan: &SequenceMaskPlan,
    ) -> Result<(f32, Vec<LoraAdapterGradients>, BackwardExecutionReport), String> {
        self.with_resident_device(dev, None, |resident| {
            gpu_lora_forward_and_backward_masked_with(
                self,
                BackwardBackend::Gpu(dev),
                Some(resident),
                tape,
                tok,
                labels,
                mask_plan,
            )
        })
    }

    /// Execute one masked CPU training step honoring `SFT_IGNORE_INDEX` and [`SequenceMaskPlan`].
    ///
    /// # Errors
    /// Returns an error if forward, backward, or `AdamW` fails.
    pub fn step_masked_cpu(
        &mut self,
        tape: &mut Tape,
        (tok, labels, mask_plan): (&[u32], &[i32], &SequenceMaskPlan),
        mom: &mut LoraOptimizerMoments,
        sp: LoraStepParams,
    ) -> Result<GpuLoraStepReport, String> {
        let (loss, grads, backward_report) =
            self.forward_and_backward_masked_cpu(tape, tok, labels, mask_plan)?;
        let grad_norm = mom.step_adamw(BackwardBackend::Cpu, &mut self.adapters, &grads, sp)?;
        Ok(GpuLoraStepReport {
            loss,
            grad_norm,
            grads,
            backward_report,
        })
    }

    /// Execute one masked GPU training step keeping base weights, `LoRA` adapters, and `AdamW` moments resident on `dev`.
    ///
    /// # Errors
    /// Returns an error if forward, GPU backward, or resident `AdamW` fails.
    pub fn step_masked_gpu(
        &mut self,
        dev: &Arc<dyn gpu_compute::ComputeDevice>,
        tape: &mut Tape,
        (tok, labels, mask_plan): (&[u32], &[i32], &SequenceMaskPlan),
        mom: &mut LoraOptimizerMoments,
        sp: LoraStepParams,
    ) -> Result<GpuLoraStepReport, String> {
        let (loss, grads, backward_report) = self.with_resident_device(dev, Some(mom), |res| {
            gpu_lora_forward_and_backward_masked_with(
                self,
                BackwardBackend::Gpu(dev),
                Some(res),
                tape,
                tok,
                labels,
                mask_plan,
            )
        })?;
        let grad_norm = self.apply_adamw_gpu_resident(dev, mom, &grads, sp)?;
        Ok(GpuLoraStepReport {
            loss,
            grad_norm,
            grads,
            backward_report,
        })
    }

    pub(crate) fn apply_adamw_gpu_resident(
        &mut self,
        dev: &Arc<dyn gpu_compute::ComputeDevice>,
        mom: &mut LoraOptimizerMoments,
        grads: &[LoraAdapterGradients],
        sp: LoraStepParams,
    ) -> Result<f32, String> {
        let target_ptr = Arc::as_ptr(dev).cast::<()>() as usize;
        let prev_uploads = self.gpu_weight_upload_count();
        let mut guard = match self.device_state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let needs_init = guard
            .as_ref()
            .is_none_or(|s| s.device_ptr != target_ptr || s.adapters.len() != self.adapters.len());
        if needs_init {
            let initialized = GpuLoraDeviceState::initialize(
                dev,
                &self.layers,
                &self.lm_head,
                &self.adapters,
                Some(mom),
                prev_uploads,
            )?;
            *guard = Some(initialized);
        }
        let res = {
            let resident = guard.as_ref().ok_or_else(|| {
                "resident GPU trainer state missing in apply_adamw_gpu_resident".to_owned()
            })?;
            resident.step_adamw_resident(dev, &mut self.adapters, mom, grads, sp)
        };
        drop(guard);
        res
    }

    /// Execute one CPU training step (`forward_and_backward_cpu` + `global_norm_cpu` + `adamw_step_cpu`).
    ///
    /// # Errors
    /// Returns an error if forward, backward, or `AdamW` fails.
    pub fn step_cpu(
        &mut self,
        tape: &mut Tape,
        tok: &[u32],
        tgt: &[u32],
        mom: &mut LoraOptimizerMoments,
        sp: LoraStepParams,
    ) -> Result<GpuLoraStepReport, String> {
        let labels = u32_targets_to_i32_labels(tgt)?;
        let mask_plan = SequenceMaskPlan::single_sequence(tok.len()).map_err(str::to_owned)?;
        self.step_masked_cpu(tape, (tok, &labels, &mask_plan), mom, sp)
    }

    /// Execute one GPU training step keeping base weights, `LoRA` adapters, and `AdamW` moments resident on `dev`.
    ///
    /// # Errors
    /// Returns an error if forward, GPU backward, or resident `AdamW` fails.
    pub fn step_gpu(
        &mut self,
        dev: &Arc<dyn gpu_compute::ComputeDevice>,
        tape: &mut Tape,
        tok: &[u32],
        tgt: &[u32],
        mom: &mut LoraOptimizerMoments,
        sp: LoraStepParams,
    ) -> Result<GpuLoraStepReport, String> {
        let labels = u32_targets_to_i32_labels(tgt)?;
        let mask_plan = SequenceMaskPlan::single_sequence(tok.len()).map_err(str::to_owned)?;
        self.step_masked_gpu(dev, tape, (tok, &labels, &mask_plan), mom, sp)
    }
}

/// Read `f32` scalars from a [`gpu_compute::DeviceBuffer`] exclusively via [`gpu_compute::ComputeDevice::enqueue_read`] and [`gpu_compute::ComputeDevice::poll_read`] (`L82.D`, design §8.2).
///
/// # Errors
/// Returns [`gpu_compute::DeviceError`] if scheduling or polling the transfer fails.
pub async fn readback_f32_slice_via_async_seam(
    device: &dyn gpu_compute::ComputeDevice,
    buffer: &dyn gpu_compute::DeviceBuffer,
    offset_bytes: usize,
    count_f32: usize,
) -> Result<Vec<f32>, gpu_compute::DeviceError> {
    let byte_len = count_f32.saturating_mul(F32_BYTE_WIDTH);
    let ticket = device.enqueue_read(buffer, offset_bytes, byte_len)?;
    loop {
        if let Some(raw_bytes) = device.poll_read(ticket)? {
            return Ok(raw_bytes
                .as_chunks::<F32_BYTE_WIDTH>()
                .0
                .iter()
                .map(|&chunk| f32::from_ne_bytes(chunk))
                .collect());
        }
        flm_common::yield_to_event_loop().await;
    }
}

/// Read back the per-step `(loss, global_grad_norm)` scalar pair via [`readback_f32_slice_via_async_seam`] (`L82.D`, design §8.2).
///
/// # Errors
/// Returns [`gpu_compute::DeviceError`] if the transfer fails or fewer than 2 scalars are returned.
pub async fn readback_step_loss_and_grad_norm(
    device: &dyn gpu_compute::ComputeDevice,
    loss_buffer: &dyn gpu_compute::DeviceBuffer,
    grad_norm_buffer: &dyn gpu_compute::DeviceBuffer,
) -> Result<(f32, f32), gpu_compute::DeviceError> {
    let lv = readback_f32_slice_via_async_seam(device, loss_buffer, 0, 1).await?;
    let nv = readback_f32_slice_via_async_seam(device, grad_norm_buffer, 0, 1).await?;
    let loss = lv
        .first()
        .copied()
        .ok_or_else(|| gpu_compute::DeviceError::ExecutionFailed {
            reason: ERR_EMPTY_SCALAR_READBACK.to_owned(),
        })?;
    let grad_norm =
        nv.first()
            .copied()
            .ok_or_else(|| gpu_compute::DeviceError::ExecutionFailed {
                reason: ERR_EMPTY_SCALAR_READBACK.to_owned(),
            })?;
    Ok((loss, grad_norm))
}

#[cfg(test)]
mod tests {
    use flm_common::LayerIdx;

    use super::*;
    use crate::{backward::LoraModelDimensions, saved::SavedTensors, trainer::TinyTrainConfig};

    const RETAINED_BYTES_CAP: u64 = 1024 * 1024;

    #[test]
    fn test_tiny_cpu_trainer_rope_forward_backward_consistency_when_hidden_size_not_64() {
        const FD_EPS: f32 = 1.0e-3;
        const FD_TOL: f32 = 2.0e-3;
        let (tokens, targets) = ([1_u32, 3, 5, 7], [2_u32, 4, 6, 1]);
        for hidden_size in [32_usize, 128_usize] {
            let cfg = TinyTrainConfig::new(1, hidden_size, hidden_size, 32, 4, 0.5);
            let mut trainer = TinyCpuTrainer::new_seeded(cfg, 42);
            let saved = SavedTensors::from_policy(flm_model::ArenaPolicy::TrainingRetained {
                num_layers: 1,
                seq_len: tokens.len(),
                micro_batch_size: 1,
                hidden_size,
                retained_bytes_cap: RETAINED_BYTES_CAP,
            })
            .expect("retained");
            let mut tape = Tape::new(saved, LayerIdx::new(0));
            let (_, grads, _) = trainer
                .forward_and_backward(&mut tape, &tokens, &targets)
                .expect("forward_and_backward succeeds");

            for param_idx in [0_usize, 1, 2, 3, hidden_size.saturating_sub(1)] {
                let analytic = grads[0].d_lora_a[param_idx];
                let numeric = trainer
                    .central_finite_diff_lora_a(&mut tape, 0, param_idx, &tokens, &targets, FD_EPS)
                    .expect("central_finite_diff_lora_a");
                assert!((analytic - numeric).abs() < FD_TOL);
            }
        }
    }

    fn make_retained_tape() -> Tape {
        let p = flm_model::ArenaPolicy::TrainingRetained {
            num_layers: 2,
            seq_len: 4,
            micro_batch_size: 1,
            hidden_size: 64,
            retained_bytes_cap: RETAINED_BYTES_CAP,
        };
        Tape::new(
            SavedTensors::from_policy(p).expect("retained"),
            LayerIdx::new(0),
        )
    }

    #[test]
    fn test_gpu_lora_and_tiny_step_gpu_monotonic_loss_and_cpu_gpu_step_parity() {
        const ONE_GIB: u64 = 1024 * 1024 * 1024;
        const STEP_LR: f32 = 0.008;
        const NUM_STEPS: usize = 6;
        const MT_DIMS: LoraModelDimensions = LoraModelDimensions::new(2, 64, 128, 64);
        const MT_RANK: usize = 4;
        const MT_SCALE: f32 = 2.0;
        const MT_Q_HEADS: usize = 4;
        const MT_KV_HEADS: usize = 2;
        const MT_SEED: u64 = 77;
        let (toks, tgts) = ([3_u32, 7, 11, 15], [7_u32, 11, 15, 19]);
        let sp = LoraStepParams::with_lr(STEP_LR);
        let mt_cfg = MultiTargetLoraConfig::new(MT_DIMS, MT_RANK, MT_SCALE)
            .with_heads(MT_Q_HEADS, MT_KV_HEADS);
        let mut cpu_tr = GpuLoraTrainer::new_seeded(mt_cfg, MT_SEED).expect("cpu trainer");
        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        let mut gpu_tr = cpu_tr.clone();
        let mut c_mom = LoraOptimizerMoments::new(&cpu_tr.adapters);
        let mut cpu_losses = Vec::with_capacity(NUM_STEPS);
        for _ in 0..NUM_STEPS {
            let mut tp = make_retained_tape();
            let rep = cpu_tr
                .step_cpu(&mut tp, &toks, &tgts, &mut c_mom, sp)
                .expect("cpu");
            assert!(rep.grad_norm > 0.0);
            cpu_losses.push(rep.loss);
        }
        assert!(cpu_losses.windows(2).all(|w| w[1] < w[0]));
        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        {
            const STEP_TOL: f32 = 5.0e-4;
            let mut g_mom = LoraOptimizerMoments::new(&gpu_tr.adapters);
            let serial_guard = flm_testkit::gpu::serial_guard();
            let raw = match gpu_compute::vulkan::Context::new() {
                Ok(c) => c,
                Err(err) => {
                    drop(serial_guard);
                    return assert_ne!(err.to_string(), "");
                }
            };
            let ctx: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(raw);
            let mut gpu_losses = Vec::with_capacity(NUM_STEPS);
            for (step_idx, &c_loss) in cpu_losses.iter().enumerate() {
                let mut tp = make_retained_tape();
                let r = gpu_tr
                    .step_gpu(&ctx, &mut tp, &toks, &tgts, &mut g_mom, sp)
                    .expect("gpu");
                assert!((r.loss - c_loss).abs() < STEP_TOL);
                assert_eq!(
                    gpu_tr.gpu_weight_upload_count(),
                    1,
                    "step {}: GPU weights must stay resident across steps without re-uploading!",
                    step_idx + 1
                );
                gpu_losses.push(r.loss);
            }
            assert!(gpu_losses.windows(2).all(|w| w[1] < w[0]));
            for (ac, ag) in cpu_tr.adapters.iter().zip(&gpu_tr.adapters) {
                assert!(crate::backward::max_abs_diff(&ac.lora_a, &ag.lora_a) < STEP_TOL);
                assert!(crate::backward::max_abs_diff(&ac.lora_b, &ag.lora_b) < STEP_TOL);
            }
            let tc = TinyTrainConfig::new(2, 64, 64, 64, 4, 2.0);
            let mut tiny = TinyCpuTrainer::new_seeded(tc, 42);
            let (mut tm, mut tp) = (
                LoraOptimizerMoments::new(&tiny.adapters),
                make_retained_tape(),
            );
            let r0 = tiny
                .step_gpu(&ctx, &mut tp, &toks, &tgts, &mut tm, sp)
                .expect("t0");
            let r1 = tiny
                .step_gpu(&ctx, &mut tp, &toks, &tgts, &mut tm, sp)
                .expect("t1");
            assert!(r1.loss < r0.loss);
            drop(ctx);
            drop(serial_guard);
        }
        assert!(flm_model::current_peak_rss_bytes() < ONE_GIB);
    }
}
