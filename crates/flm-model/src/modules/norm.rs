//! Root-Mean-Square Layer Normalization (`RMSNorm`) with optional low-rank `GatedNorm` (`GigaChat-4`).

use std::sync::Arc;

use flm_ops::kernels::{
    norm::{rmsnorm_cpu, rmsnorm_inplace_cpu},
    norm_lowrank_gated::{
        LOWRANK_GATED_NORM_MAX_RANK, LowRankGateWeightLayout, LowRankGatedNormBindings,
        LowRankGatedNormParams, compile_clamp_gate_up_kernel, compile_clamped_swiglu_kernel,
        compile_mul_sigmoid_kernel, compile_norm_lowrank_gated_with_layout,
        pack_lowrank_gate_bf16x2, record_norm_lowrank_gated_with_layout,
        rmsnorm_lowrank_gated_batch_cpu, rmsnorm_lowrank_gated_cpu, transpose_lowrank_gate_down,
    },
};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, PerDevice, TypedBuffer,
};

use crate::{
    constants::RMS_NORM_EPS_DEFAULT,
    modules::{
        ComputeResultExt,
        device_kernel_cache::{CachedKernel, get_or_compile_per_device},
    },
};

const MAX_LOWRANK_NORM_STACK_DIM: usize = 4_096;
const ERR_LOWRANK_GATE_MISSING_GPU: &str =
    "RmsNorm has lowrank_gate on host but GpuLowRankNormGate was not uploaded";

/// Host-side low-rank bottleneck gate for `GigaChat-4` `GatedNorm`:
/// `out = h * gating_weight * sigmoid(gate_down @ silu(gate_up @ h))` where `h = rmsnorm(x, weight, eps)`.
#[derive(Debug, Clone)]
pub struct LowRankNormGate {
    /// Bottleneck projection rank (`1..=64`, typically `16`).
    pub rank: usize,
    /// Scalar multiplier applied to the gated normalized output (typically `2.0`, optionally folded with `alpha_q`/`alpha_kv`).
    pub gating_weight: f32,
    /// Up-projection weights `[rank, dim]` in row-major order.
    pub gate_up: Vec<f32>,
    /// Down-projection weights `[dim, rank]` in row-major order.
    pub gate_down: Vec<f32>,
}

impl LowRankNormGate {
    /// Construct and validate a [`LowRankNormGate`] for a norm of width `dim`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if `dim == 0`, `rank` is out of `1..=64`,
    /// `gating_weight` is non-finite, or `gate_up`/`gate_down` lengths disagree with `rank * dim`.
    pub fn new(
        dim: usize,
        rank: usize,
        gating_weight: f32,
        gate_up: Vec<f32>,
        gate_down: Vec<f32>,
    ) -> flm_common::Result<Self> {
        if dim == 0 {
            return Err(flm_common::Error::InvalidShape(
                "LowRankNormGate requires dim > 0".to_owned(),
            ));
        }
        if rank == 0 || rank > LOWRANK_GATED_NORM_MAX_RANK {
            return Err(flm_common::Error::InvalidShape(format!(
                "LowRankNormGate rank ({rank}) must be in 1..={LOWRANK_GATED_NORM_MAX_RANK}"
            )));
        }
        if !gating_weight.is_finite() {
            return Err(flm_common::Error::InvalidShape(format!(
                "LowRankNormGate gating_weight ({gating_weight}) must be finite"
            )));
        }
        let expected = rank.checked_mul(dim).ok_or_else(|| {
            flm_common::Error::InvalidShape("LowRankNormGate rank * dim overflow".to_owned())
        })?;
        if gate_up.len() != expected || gate_down.len() != expected {
            return Err(flm_common::Error::InvalidShape(format!(
                "LowRankNormGate length mismatch for dim={dim}, rank={rank}: expected {expected}, got up={}, down={}",
                gate_up.len(),
                gate_down.len()
            )));
        }
        Ok(Self {
            rank,
            gating_weight,
            gate_up,
            gate_down,
        })
    }

    /// Resident host weight footprint in bytes.
    #[must_use]
    pub const fn resident_weight_bytes(&self) -> usize {
        self.gate_up
            .len()
            .saturating_add(self.gate_down.len())
            .saturating_mul(size_of::<f32>())
    }
}

/// Device-resident low-rank bottleneck gate buffers for [`RmsNorm`] (`GigaChat-4` `GatedNorm`).
///
/// Stores `gate_down` transposed into unit-stride `[rank, dim]` order for coalesced GPU loads, and
/// packs both matrices into `bf16x2` (`[rank, dim / 2]`) whenever `dim` is even (halving VRAM and
/// DRAM traffic while remaining bit-exact for `BF16` checkpoints).
#[derive(Debug, Clone)]
pub struct GpuLowRankNormGate {
    /// Up-projection weights (`[rank, dim / 2]` packed `bf16x2` or `[rank, dim]` `f32`).
    pub gate_up: TypedBuffer<f32>,
    /// Transposed down-projection weights (`[rank, dim / 2]` `bf16x2` or `[rank, dim]` `f32`).
    pub gate_down: TypedBuffer<f32>,
    /// Storage layout of [`Self::gate_up`] and [`Self::gate_down`].
    pub layout: LowRankGateWeightLayout,
    /// Bottleneck rank (`1..=64`).
    pub rank: u32,
    /// Scalar gate output multiplier (`gating_weight`).
    pub gating_weight: f32,
}

impl GpuLowRankNormGate {
    /// Upload a host [`LowRankNormGate`] to `device` with coalesced transposed `gate_down` and
    /// automatic `bf16x2` packing when `dim` is even.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `rank` overflows `u32`, geometry is invalid, or upload fails.
    pub fn upload(device: &dyn ComputeDevice, gate: &LowRankNormGate) -> flm_common::Result<Self> {
        if gate.rank == 0 || !gate.gate_up.len().is_multiple_of(gate.rank) {
            return Err(flm_common::Error::InvalidShape(format!(
                "LowRankNormGate invalid rank={} for gate_up len={}",
                gate.rank,
                gate.gate_up.len()
            )));
        }
        let dim = gate.gate_up.len().div_euclid(gate.rank);
        let rank = u32::try_from(gate.rank).map_err(|err| {
            flm_common::Error::InvalidShape(format!("low-rank gate rank overflow: {err}"))
        })?;
        let gate_down_t = transpose_lowrank_gate_down(&gate.gate_down, dim, gate.rank)?;
        let (gate_up, gate_down, layout) = if dim.is_multiple_of(2) {
            let up_packed = pack_lowrank_gate_bf16x2(&gate.gate_up)?;
            let down_packed = pack_lowrank_gate_bf16x2(&gate_down_t)?;
            let up_buf =
                TypedBuffer::<f32>::storage_from_bytes(device, bytemuck::cast_slice(&up_packed))
                    .compute()?;
            let down_buf =
                TypedBuffer::<f32>::storage_from_bytes(device, bytemuck::cast_slice(&down_packed))
                    .compute()?;
            (up_buf, down_buf, LowRankGateWeightLayout::TransposedBf16x2)
        } else {
            let up_buf = TypedBuffer::<f32>::storage_from(device, &gate.gate_up).compute()?;
            let down_buf = TypedBuffer::<f32>::storage_from(device, &gate_down_t).compute()?;
            (up_buf, down_buf, LowRankGateWeightLayout::TransposedF32)
        };
        Ok(Self {
            gate_up,
            gate_down,
            layout,
            rank,
            gating_weight: gate.gating_weight,
        })
    }

    /// Total device memory held by these low-rank gate weights.
    #[must_use]
    pub const fn device_bytes(&self) -> u64 {
        self.gate_up
            .size_bytes()
            .saturating_add(self.gate_down.size_bytes())
    }
}

/// Returns a per-device cached `norm_lowrank_gated` compute kernel (`TransposedBf16x2` fast path, `L201`).
///
/// # Errors
/// Returns [`flm_common::Error`] if shader compilation fails.
pub fn get_or_compile_norm_lowrank_gated_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_norm_lowrank_gated_for_layout(device, LowRankGateWeightLayout::TransposedBf16x2)
}

/// Returns a per-device cached `norm_lowrank_gated` kernel specialized to `layout` (`Track L201`).
///
/// # Errors
/// Returns [`flm_common::Error`] if shader compilation fails.
pub fn get_or_compile_norm_lowrank_gated_for_layout(
    device: &Arc<dyn ComputeDevice>,
    layout: LowRankGateWeightLayout,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE_BF16: PerDevice<CachedKernel> = PerDevice::new();
    static CACHE_F32_T: PerDevice<CachedKernel> = PerDevice::new();
    static CACHE_F32_ROW: PerDevice<CachedKernel> = PerDevice::new();
    let cache = match layout {
        LowRankGateWeightLayout::TransposedBf16x2 => &CACHE_BF16,
        LowRankGateWeightLayout::TransposedF32 => &CACHE_F32_T,
        LowRankGateWeightLayout::RowMajorF32 => &CACHE_F32_ROW,
    };
    get_or_compile_per_device(cache, device, || {
        compile_norm_lowrank_gated_with_layout(device.as_ref(), layout, None)
    })
}

/// Returns a per-device cached `clamped_swiglu` compute kernel (`Track L201`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if shader compilation fails.
pub fn get_or_compile_clamped_swiglu_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE: PerDevice<CachedKernel> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        compile_clamped_swiglu_kernel(device.as_ref())
    })
}

/// Returns a per-device cached `clamp_gate_up` compute kernel (`Track L201`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if shader compilation fails.
pub fn get_or_compile_clamp_gate_up_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE: PerDevice<CachedKernel> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        compile_clamp_gate_up_kernel(device.as_ref())
    })
}

/// Returns a per-device cached `mul_sigmoid` compute kernel (`Track L201`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if shader compilation fails.
pub fn get_or_compile_mul_sigmoid_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE: PerDevice<CachedKernel> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        compile_mul_sigmoid_kernel(device.as_ref())
    })
}

/// `RMSNorm` module holding normalization dimension, stability epsilon, weights, and optional low-rank gate.
#[derive(Debug, Clone)]
pub struct RmsNorm {
    /// Hidden dimension size.
    pub dim: usize,
    /// Epsilon value for numerical stability.
    pub eps: f32,
    /// Learned scale weights.
    pub weight: Vec<f32>,
    /// Optional `GigaChat-4` low-rank `GatedNorm` bottleneck gate (`None` on standard `RMSNorm`).
    pub lowrank_gate: Option<Box<LowRankNormGate>>,
}

impl RmsNorm {
    /// Create a new `RMSNorm` module with weights.
    ///
    /// # Panics
    /// Panics if `weight.len != dim`.
    #[must_use]
    pub fn new(dim: usize, eps: f32, weight: Vec<f32>) -> Self {
        assert_eq!(weight.len(), dim, "Weight length must match norm dimension");
        Self {
            dim,
            eps,
            weight,
            lowrank_gate: None,
        }
    }

    /// Attach a validated low-rank `GatedNorm` bottleneck gate to this `RMSNorm`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if `gate` dimensions disagree with `self.dim`.
    pub fn with_lowrank_gate(mut self, gate: LowRankNormGate) -> flm_common::Result<Self> {
        let validated = LowRankNormGate::new(
            self.dim,
            gate.rank,
            gate.gating_weight,
            gate.gate_up,
            gate.gate_down,
        )?;
        self.lowrank_gate = Some(Box::new(validated));
        Ok(self)
    }

    /// Returns `true` when this norm carries a low-rank `GatedNorm` bottleneck gate.
    #[must_use]
    pub const fn has_lowrank_gate(&self) -> bool {
        self.lowrank_gate.is_some()
    }

    /// Total host weight footprint in bytes (gamma weights plus optional low-rank gate matrices).
    #[must_use]
    pub const fn resident_weight_bytes(&self) -> usize {
        let gate_bytes = match &self.lowrank_gate {
            Some(gate) => gate.resident_weight_bytes(),
            None => 0,
        };
        self.weight
            .len()
            .saturating_mul(size_of::<f32>())
            .saturating_add(gate_bytes)
    }

    /// Create a new `RMSNorm` module honoring [`flm_common::NormKind::GemmaRmsNorm`] `(1.0 + weight)` offset.
    ///
    /// # Panics
    /// Panics if `weight.len != dim`.
    #[must_use]
    pub fn new_with_kind(
        dim: usize,
        eps: f32,
        mut weight: Vec<f32>,
        kind: flm_common::NormKind,
    ) -> Self {
        if kind == flm_common::NormKind::GemmaRmsNorm {
            for w in &mut weight {
                *w += 1.0;
            }
        }
        Self::new(dim, eps, weight)
    }

    /// Create an `RMSNorm` module with default epsilon ($10^{-6}$) and unity weights.
    #[must_use]
    pub fn unity(dim: usize) -> Self {
        Self {
            dim,
            eps: RMS_NORM_EPS_DEFAULT,
            weight: vec![1.0f32; dim],
            lowrank_gate: None,
        }
    }

    /// Create a zero-dimension inactive placeholder `RMSNorm`.
    #[must_use]
    pub const fn empty_placeholder(eps: f32) -> Self {
        Self {
            dim: 0,
            eps,
            weight: Vec::new(),
            lowrank_gate: None,
        }
    }

    fn lowrank_params(&self, gate: &LowRankNormGate) -> flm_common::Result<LowRankGatedNormParams> {
        let rank = u32::try_from(gate.rank).map_err(|err| {
            flm_common::Error::Config(format!("low-rank gate rank overflow: {err}"))
        })?;
        Ok(LowRankGatedNormParams {
            hidden_dim: self.dim_u32()?,
            rank,
            eps: self.eps,
            gating_weight: gate.gating_weight,
        })
    }

    /// Execute `RMSNorm` (or low-rank `GatedNorm` when attached) on CPU for a single activation vector.
    ///
    /// # Panics
    /// Panics if `x.len != self.dim` or `out.len != self.dim`, or if low-rank gate metadata is corrupt.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.dim, "Input slice length mismatch");
        assert_eq!(out.len(), self.dim, "Output slice length mismatch");
        if let Some(ref gate) = self.lowrank_gate {
            let res = self.lowrank_params(gate).and_then(|params| {
                rmsnorm_lowrank_gated_cpu(
                    x,
                    &self.weight,
                    &gate.gate_up,
                    &gate.gate_down,
                    params,
                    out,
                )
            });
            if let Err(ref err) = res {
                tracing::error!(error = %err, dim = self.dim, rank = gate.rank, "LowRankNormGate forward failed");
            }
            assert!(
                res.is_ok(),
                "validated LowRankNormGate forward failed: {res:?}"
            );
            return;
        }
        rmsnorm_cpu(x, &self.weight, self.eps, out);
    }

    /// Execute `RMSNorm` (or low-rank `GatedNorm` when attached) in-place on CPU.
    ///
    /// # Panics
    /// Panics if `x.len != self.dim`, or if low-rank gate metadata is corrupt.
    pub fn forward_inplace(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.dim, "Input slice length mismatch");
        if let Some(ref gate) = self.lowrank_gate {
            let mut stack_in = [0.0_f32; MAX_LOWRANK_NORM_STACK_DIM];
            let heap_in: Vec<f32>;
            let src: &[f32] = if let Some(dst) = stack_in.get_mut(..self.dim) {
                dst.copy_from_slice(x);
                dst
            } else {
                heap_in = x.to_vec();
                &heap_in
            };
            let res = self.lowrank_params(gate).and_then(|params| {
                rmsnorm_lowrank_gated_cpu(
                    src,
                    &self.weight,
                    &gate.gate_up,
                    &gate.gate_down,
                    params,
                    x,
                )
            });
            if let Err(ref err) = res {
                tracing::error!(error = %err, dim = self.dim, rank = gate.rank, "LowRankNormGate forward_inplace failed");
            }
            assert!(
                res.is_ok(),
                "validated LowRankNormGate forward_inplace failed: {res:?}"
            );
            return;
        }
        rmsnorm_inplace_cpu(x, &self.weight, self.eps);
    }

    /// Execute `RMSNorm` (or low-rank `GatedNorm` when attached) across a batch of `num_tokens` contiguous vectors (`[num_tokens, dim]`).
    ///
    /// # Panics
    /// Panics if `x_batch.len != num_tokens * self.dim` or `out_batch.len != num_tokens * self.dim`.
    pub fn forward_batch(&self, x_batch: &[f32], num_tokens: usize, out_batch: &mut [f32]) {
        let expected = num_tokens.saturating_mul(self.dim);
        assert_eq!(x_batch.len(), expected, "Input batch slice length mismatch");
        assert_eq!(
            out_batch.len(),
            expected,
            "Output batch slice length mismatch"
        );
        if let Some(ref gate) = self.lowrank_gate {
            if num_tokens == 0 {
                return;
            }
            let res = self.lowrank_params(gate).and_then(|params| {
                rmsnorm_lowrank_gated_batch_cpu(
                    x_batch,
                    &self.weight,
                    &gate.gate_up,
                    &gate.gate_down,
                    params,
                    out_batch,
                )
            });
            if let Err(ref err) = res {
                tracing::error!(error = %err, dim = self.dim, rank = gate.rank, "LowRankNormGate forward_batch failed");
            }
            assert!(
                res.is_ok(),
                "validated LowRankNormGate forward_batch failed: {res:?}"
            );
            return;
        }
        flm_ops::kernels::attention_gqa_decode::parallel_rmsnorm_batch_cpu(
            x_batch,
            &self.weight,
            self.eps,
            out_batch,
        );
    }

    /// Execute `RMSNorm` (or low-rank `GatedNorm` when attached) in-place across a batch of `num_tokens` contiguous vectors (`[num_tokens, dim]`).
    ///
    /// # Panics
    /// Panics if `x_batch.len != num_tokens * self.dim`.
    pub fn forward_batch_inplace(&self, x_batch: &mut [f32], num_tokens: usize) {
        let expected = num_tokens.saturating_mul(self.dim);
        assert_eq!(x_batch.len(), expected, "Input batch slice length mismatch");
        if let Some(ref gate) = self.lowrank_gate {
            if num_tokens == 0 {
                return;
            }
            let src = x_batch.to_vec();
            let res = self.lowrank_params(gate).and_then(|params| {
                rmsnorm_lowrank_gated_batch_cpu(
                    &src,
                    &self.weight,
                    &gate.gate_up,
                    &gate.gate_down,
                    params,
                    x_batch,
                )
            });
            if let Err(ref err) = res {
                tracing::error!(error = %err, dim = self.dim, rank = gate.rank, "LowRankNormGate forward_batch_inplace failed");
            }
            assert!(
                res.is_ok(),
                "validated LowRankNormGate forward_batch_inplace failed: {res:?}"
            );
            return;
        }
        flm_ops::kernels::attention_gqa_decode::parallel_rmsnorm_inplace_batch_cpu(
            x_batch,
            &self.weight,
            self.eps,
        );
    }

    /// Record GPU `RMSNorm` or low-rank `GatedNorm` (`in_x` and `out_y` MUST be distinct buffers).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `self.lowrank_gate` disagrees with `gate` or dispatch fails.
    pub fn record_maybe_gated(
        &self,
        cmd: &mut CommandStream,
        rmsnorm_kernel: &dyn ComputeKernel,
        in_x: &dyn Binding,
        weight_buf: &dyn Binding,
        gate: Option<&GpuLowRankNormGate>,
        out_y: &dyn Binding,
    ) -> flm_common::Result<()> {
        if let Some(gpu_gate) = gate {
            let kernel =
                get_or_compile_norm_lowrank_gated_for_layout(cmd.device(), gpu_gate.layout)?;
            let params = LowRankGatedNormParams {
                hidden_dim: self.dim_u32()?,
                rank: gpu_gate.rank,
                eps: self.eps,
                gating_weight: gpu_gate.gating_weight,
            };
            return record_norm_lowrank_gated_with_layout(
                cmd,
                kernel.as_ref(),
                &LowRankGatedNormBindings {
                    in_x,
                    in_weight: weight_buf,
                    in_gate_up: &gpu_gate.gate_up,
                    in_gate_down: &gpu_gate.gate_down,
                    out_y,
                },
                1,
                params,
                gpu_gate.layout,
            );
        }
        if self.lowrank_gate.is_some() {
            return Err(flm_common::Error::Config(
                ERR_LOWRANK_GATE_MISSING_GPU.to_owned(),
            ));
        }
        self.record(cmd, rmsnorm_kernel, in_x, weight_buf, out_y)
    }

    /// Record GPU `RMSNorm` dispatch into a `CommandStream`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording fails.
    pub fn record(
        &self,
        cmd: &mut CommandStream,
        kernel: &dyn ComputeKernel,
        in_x: &dyn Binding,
        weight_buf: &dyn Binding,
        out_y: &dyn Binding,
    ) -> flm_common::Result<()> {
        self.record_rows(cmd, kernel, in_x, weight_buf, out_y, 1)
    }

    /// Record GPU `RMSNorm` over `rows` contiguous rows of `self.dim` elements (one workgroup
    /// per row), as used by batched prefill.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `rows` or the norm dimension overflow `u32` or dispatch
    /// recording fails.
    pub fn record_rows(
        &self,
        cmd: &mut CommandStream,
        kernel: &dyn ComputeKernel,
        in_x: &dyn Binding,
        weight_buf: &dyn Binding,
        out_y: &dyn Binding,
        rows: usize,
    ) -> flm_common::Result<()> {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct NormParams {
            hidden_dim: u32,
            eps: f32,
        }
        let params = NormParams {
            hidden_dim: self.dim_u32()?,
            eps: self.eps,
        };
        let push_bytes = bytemuck::bytes_of(&params);
        let dispatch = Dispatch::new(rows_u32(rows)?, 1, 1);
        cmd.dispatch_with(kernel, dispatch, &[in_x, weight_buf, out_y], push_bytes)
            .compute()
    }

    /// Record fused residual `Add + RMSNorm` (`residual_inout += in_delta`; `norm_out = rmsnorm(residual_inout, weight)`)
    /// into a `CommandStream` (`L110.G.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording fails.
    pub fn record_fused_add_rms_norm(
        &self,
        cmd: &mut CommandStream,
        fused_add_rms_norm_kernel: &dyn ComputeKernel,
        residual_inout: &dyn Binding,
        in_delta: &dyn Binding,
        weight_buf: &dyn Binding,
        norm_out: &dyn Binding,
    ) -> flm_common::Result<()> {
        self.record_fused_add_rms_norm_rows(
            cmd,
            fused_add_rms_norm_kernel,
            &FusedAddRmsNormBindings {
                residual_inout,
                in_delta,
                weight: weight_buf,
                norm_out,
            },
            1,
        )
    }

    /// Record fused residual `Add + RMSNorm` over `rows` contiguous rows (one workgroup per row),
    /// as used by batched prefill.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `rows` or the norm dimension overflow `u32` or dispatch
    /// recording fails.
    pub fn record_fused_add_rms_norm_rows(
        &self,
        cmd: &mut CommandStream,
        fused_add_rms_norm_kernel: &dyn ComputeKernel,
        bindings: &FusedAddRmsNormBindings<'_>,
        rows: usize,
    ) -> flm_common::Result<()> {
        let params = flm_ops::kernels::elementwise::FusedAddRmsNormParams {
            hidden_dim: self.dim_u32()?,
            eps: self.eps,
        };
        let push_bytes = bytemuck::bytes_of(&params);
        cmd.dispatch_with(
            fused_add_rms_norm_kernel,
            Dispatch::new(rows_u32(rows)?, 1, 1),
            &[
                bindings.residual_inout,
                bindings.in_delta,
                bindings.weight,
                bindings.norm_out,
            ],
            push_bytes,
        )
        .compute()
    }

    fn dim_u32(&self) -> flm_common::Result<u32> {
        u32::try_from(self.dim)
            .map_err(|e| flm_common::Error::Config(format!("norm dim overflow: {e}")))
    }
}

/// Buffers of a fused residual `Add + RMSNorm`: `residual_inout += in_delta`, then
/// `norm_out = rmsnorm(residual_inout) * weight`.
#[derive(Debug, Clone, Copy)]
pub struct FusedAddRmsNormBindings<'a> {
    /// Residual stream rows, updated in place.
    pub residual_inout: &'a dyn Binding,
    /// Rows added to the residual stream.
    pub in_delta: &'a dyn Binding,
    /// Norm scale (`dim` elements).
    pub weight: &'a dyn Binding,
    /// Normalised output rows.
    pub norm_out: &'a dyn Binding,
}

fn rows_u32(rows: usize) -> flm_common::Result<u32> {
    u32::try_from(rows.max(1))
        .map_err(|e| flm_common::Error::Config(format!("norm row count overflow: {e}")))
}
