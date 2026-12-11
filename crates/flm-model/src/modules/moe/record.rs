//! GPU command recording and buffer bindings for `MoE` layer execution.

use flm_ops::{
    kernels::{MOE_COMBINE_WORKGROUP_SIZE, SwigluDownProjParams},
    registry::KernelRegistry,
};
use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch};

use super::MoeBlock;
use crate::{
    constants::{ROUTING_EPS_DENOMINATOR, ROUTING_TOPK_GROUPS},
    modules::{ComputeResultExt, QuantProjBindings},
};

#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct QmvParams {
    pub(crate) out_features: u32,
    pub(crate) in_features: u32,
}

/// Records `quantize_q8_1` activation quantization for the MoE hidden input vector `in_x` once
/// before `gather_qmm` / shared-expert projections (`L110.A.2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if dispatch recording fails.
pub fn record_moe_quantize_q8_1_input(
    cmd: &mut CommandStream,
    quantize_kernel: &dyn ComputeKernel,
    in_x: &gpu_compute::TypedBuffer<f32>,
    out_q8: &gpu_compute::TypedBuffer<u32>,
    hidden_dim: usize,
) -> flm_common::Result<()> {
    flm_ops::kernels::record_quantize_q8_1(cmd, quantize_kernel, in_x, out_q8, hidden_dim)
}

/// Builds [`flm_ops::kernels::qgemm::GatherQmvParams`] for gate and up projections across flat and slot-pool layouts.
#[must_use]
pub const fn gather_qmv_gate_up_params(
    slot_pool: Option<crate::model::record::SlotPoolBinding<'_>>,
    hidden_dim: u32,
    inter_dim: u32,
    num_experts: u32,
    slots: u32,
) -> (
    flm_ops::kernels::qgemm::GatherQmvParams,
    flm_ops::kernels::qgemm::GatherQmvParams,
) {
    if let Some(sp) = slot_pool {
        let b = sp.bundle;
        (
            flm_ops::kernels::qgemm::GatherQmvParams {
                out_features: inter_dim,
                in_features: hidden_dim,
                top_k: slots,
                num_experts: sp.total_slots,
                slot_stride_words: sp.slot_stride_words,
                proj_w_offset_words: b.gate_w_offset_words,
                proj_s_offset_bytes: b.gate_s_offset_bytes,
                proj_b_offset_bytes: b.gate_b_offset_bytes,
                window_base_slot: sp.window_base_slot,
                window_slot_count: sp.window_slot_count,
                overflow_slot_idx: sp.total_slots.saturating_sub(1),
            },
            flm_ops::kernels::qgemm::GatherQmvParams {
                out_features: inter_dim,
                in_features: hidden_dim,
                top_k: slots,
                num_experts: sp.total_slots,
                slot_stride_words: sp.slot_stride_words,
                proj_w_offset_words: b.up_w_offset_words,
                proj_s_offset_bytes: b.up_s_offset_bytes,
                proj_b_offset_bytes: b.up_b_offset_bytes,
                window_base_slot: sp.window_base_slot,
                window_slot_count: sp.window_slot_count,
                overflow_slot_idx: sp.total_slots.saturating_sub(1),
            },
        )
    } else {
        let p = flm_ops::kernels::qgemm::GatherQmvParams {
            out_features: inter_dim,
            in_features: hidden_dim,
            top_k: slots,
            num_experts,
            slot_stride_words: 0,
            proj_w_offset_words: 0,
            proj_s_offset_bytes: 0,
            proj_b_offset_bytes: 0,
            window_base_slot: flm_ops::kernels::qgemm::FLAT_LAYOUT_WINDOW_BASE_SLOT,
            window_slot_count: flm_ops::kernels::qgemm::FLAT_LAYOUT_WINDOW_SLOT_COUNT,
            overflow_slot_idx: num_experts,
        };
        (p, p)
    }
}

/// Builds [`SwigluDownProjParams`] for routed expert down projections across flat and slot-pool layouts.
#[must_use]
pub const fn swiglu_down_proj_params(
    slot_pool: Option<crate::model::record::SlotPoolBinding<'_>>,
    hidden_dim: u32,
    inter_dim: u32,
    num_experts: u32,
) -> SwigluDownProjParams {
    if let Some(sp) = slot_pool {
        SwigluDownProjParams {
            out_features: hidden_dim,
            in_features: inter_dim,
            num_experts: sp.total_slots,
            slot_stride_words: sp.slot_stride_words,
            proj_w_offset_words: sp.bundle.down_w_offset_words,
            proj_s_offset_bytes: sp.bundle.down_s_offset_bytes,
            proj_b_offset_bytes: sp.bundle.down_b_offset_bytes,
            window_base_slot: sp.window_base_slot,
            window_slot_count: sp.window_slot_count,
            overflow_slot_idx: sp.total_slots.saturating_sub(1),
            swiglu_limit: 0.0,
            reserved_align: 0,
        }
    } else {
        SwigluDownProjParams {
            out_features: hidden_dim,
            in_features: inter_dim,
            num_experts,
            slot_stride_words: 0,
            proj_w_offset_words: 0,
            proj_s_offset_bytes: 0,
            proj_b_offset_bytes: 0,
            window_base_slot: flm_ops::kernels::qgemm::FLAT_LAYOUT_WINDOW_BASE_SLOT,
            window_slot_count: flm_ops::kernels::qgemm::FLAT_LAYOUT_WINDOW_SLOT_COUNT,
            overflow_slot_idx: num_experts,
            swiglu_limit: 0.0,
            reserved_align: 0,
        }
    }
}

/// Builds [`SwigluDownProjParams`] for ungated shared expert down projection.
#[must_use]
pub const fn shared_expert_down_proj_params(
    hidden_dim: u32,
    inter_dim: u32,
) -> SwigluDownProjParams {
    SwigluDownProjParams {
        out_features: hidden_dim,
        in_features: inter_dim,
        num_experts: flm_ops::kernels::qgemm::SINGLE_MATRIX_STACK_COUNT,
        slot_stride_words: 0,
        proj_w_offset_words: 0,
        proj_s_offset_bytes: 0,
        proj_b_offset_bytes: 0,
        window_base_slot: flm_ops::kernels::qgemm::FLAT_LAYOUT_WINDOW_BASE_SLOT,
        window_slot_count: flm_ops::kernels::qgemm::FLAT_LAYOUT_WINDOW_SLOT_COUNT,
        overflow_slot_idx: flm_ops::kernels::qgemm::SINGLE_MATRIX_STACK_COUNT,
        swiglu_limit: 0.0,
        reserved_align: 0,
    }
}

/// Builds [`flm_ops::kernels::moe::MoeCombineParams`] for MoE output combination.
#[must_use]
pub fn moe_combine_params(
    top_k: u32,
    hidden_dim: u32,
    add_to_output: bool,
    use_shared_gate: bool,
) -> flm_ops::kernels::moe::MoeCombineParams {
    flm_ops::kernels::moe::MoeCombineParams {
        total_tokens: 1,
        top_k,
        hidden_dim,
        add_to_output: u32::from(add_to_output),
        use_shared_gate: u32::from(use_shared_gate),
        pad0: 0,
        pad1: 0,
        pad2: 0,
    }
}

/// Builds [`flm_ops::kernels::moe::MoeCombineParams`] with a nibble-packed `0..top_k` row
/// permutation.
///
/// Maps each `k` via `row = (row_perm_nibbles >> (4 * k)) & 0xF` so split resident + missing
/// expert outputs sum in the exact same `0..top_k` floating-point order as unsplit MoE combine.
#[must_use]
pub fn moe_combine_params_permuted(
    top_k: u32,
    hidden_dim: u32,
    add_to_output: bool,
    use_shared_gate: bool,
    row_perm_nibbles: u64,
) -> flm_ops::kernels::moe::MoeCombineParams {
    let bytes = row_perm_nibbles.to_le_bytes();
    let perm_lo = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let perm_hi = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    flm_ops::kernels::moe::MoeCombineParams {
        total_tokens: 1,
        top_k,
        hidden_dim,
        add_to_output: u32::from(add_to_output),
        use_shared_gate: u32::from(use_shared_gate),
        pad0: perm_lo,
        pad1: perm_hi,
        pad2: 1,
    }
}

/// Builds [`QmvParams`] for shared expert gate and up projections.
pub(crate) const fn shared_expert_gate_up_qmv_params(hidden_dim: u32, inter_dim: u32) -> QmvParams {
    QmvParams {
        out_features: inter_dim,
        in_features: hidden_dim,
    }
}

/// Kernel handles required to record an [`MoeBlock`] execution into a [`gpu_compute::CommandRecorder`].
#[derive(Debug, Clone, Copy)]
pub struct MoeKernels<'a> {
    /// 4-bit GEMV decode kernel (`qmv_4bit`) for shared expert.
    pub qmv: &'a dyn ComputeKernel,
    /// Router sigmoid group kernel (`moe_router` or `fused_moe_router`).
    pub router: &'a dyn ComputeKernel,
    /// Expert gather 4-bit GEMV decode kernel (`gather_qmv_4bit`).
    pub gather_qmv: &'a dyn ComputeKernel,
    /// Fused `SwiGLU` + down projection kernel (`swiglu_down_proj`).
    pub swiglu_down_proj: &'a dyn ComputeKernel,
    /// `MoE` weighted combine scatter-add kernel (`moe_combine`).
    pub moe_combine: &'a dyn ComputeKernel,
}

impl<'a> From<&'a KernelRegistry> for MoeKernels<'a> {
    fn from(registry: &'a KernelRegistry) -> Self {
        Self {
            qmv: registry.qmv_4bit.as_ref(),
            router: registry.moe_router.as_ref(),
            gather_qmv: registry.gather_qmv_4bit.as_ref(),
            swiglu_down_proj: registry.swiglu_down_proj.as_ref(),
            moe_combine: registry.moe_combine.as_ref(),
        }
    }
}

impl<'a> MoeKernels<'a> {
    /// Picks the shared-expert `QMV` kernel from `plan`, recording [`flm_ops::registry::MatmulProjectionKind::Mlp`] (`L140.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if `plan` is incompatible with `ID_QMV_4BIT`.
    pub fn select_shared_qmv_kernel(
        &self,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<&'a dyn ComputeKernel> {
        flm_ops::registry::select_single_token_kernel_from_plan(
            plan,
            self.qmv,
            flm_ops::kernels::qgemm::ID_QMV_4BIT,
            flm_ops::registry::MatmulProjectionKind::Mlp,
        )
    }

    /// Picks the shared-expert `SwiGLU + down_proj` kernel from `plan`, recording [`flm_ops::registry::MatmulProjectionKind::Mlp`] (`L140.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if `plan` is incompatible with `ID_SWIGLU_DOWN_PROJ`.
    pub fn select_shared_down_kernel(
        &self,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<&'a dyn ComputeKernel> {
        flm_ops::registry::select_single_token_kernel_from_plan(
            plan,
            self.swiglu_down_proj,
            flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ,
            flm_ops::registry::MatmulProjectionKind::Mlp,
        )
    }

    /// Picks the routed-expert `gather_qmv_4bit` kernel from `plan`, recording [`flm_ops::registry::MatmulProjectionKind::Expert`] (`L140.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if `plan` is incompatible with `ID_GATHER_QMV_4BIT`.
    pub fn select_expert_gather_kernel(
        &self,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<&'a dyn ComputeKernel> {
        flm_ops::registry::select_single_token_kernel_from_plan(
            plan,
            self.gather_qmv,
            flm_ops::kernels::qgemm::ID_GATHER_QMV_4BIT,
            flm_ops::registry::MatmulProjectionKind::Expert,
        )
    }

    /// Picks the routed-expert `SwiGLU + down_proj` kernel from `plan`, recording [`flm_ops::registry::MatmulProjectionKind::Expert`] (`L140.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if `plan` is incompatible with `ID_SWIGLU_DOWN_PROJ`.
    pub fn select_expert_down_kernel(
        &self,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<&'a dyn ComputeKernel> {
        flm_ops::registry::select_single_token_kernel_from_plan(
            plan,
            self.swiglu_down_proj,
            flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ,
            flm_ops::registry::MatmulProjectionKind::Expert,
        )
    }
}

/// Router inputs and the expert selection it produces.
#[derive(Debug, Clone, Copy)]
pub struct MoeRouterBindings<'a> {
    /// Router logits buffer ($num\_experts$).
    pub in_logits: &'a dyn Binding,
    /// Router expert bias buffer ($num\_experts$).
    pub expert_bias: &'a dyn Binding,
    /// Output buffer for selected expert indices ($top\_k$ u32).
    pub selected_indices: &'a dyn Binding,
    /// Output buffer for selected expert routing weights ($top\_k$ f32).
    pub selected_weights: &'a dyn Binding,
}

/// The stacked routed-expert projections, addressed by `selected_indices`.
#[derive(Debug, Clone, Copy)]
pub struct MoeExpertBindings<'a> {
    /// Stacked expert gate projections.
    pub gate: QuantProjBindings<'a>,
    /// Stacked expert up projections.
    pub up: QuantProjBindings<'a>,
    /// Stacked or selected expert down projections.
    pub down: QuantProjBindings<'a>,
}

/// The ungated shared expert (Trap T3).
#[derive(Debug, Clone, Copy)]
pub struct MoeSharedExpertBindings<'a> {
    /// Shared expert gate projection.
    pub gate: QuantProjBindings<'a>,
    /// Shared expert up projection.
    pub up: QuantProjBindings<'a>,
    /// Shared expert down projection.
    pub down: QuantProjBindings<'a>,
    /// Expert index buffer (1 element containing 0) addressing the single shared expert.
    pub expert_indices: &'a dyn Binding,
}

/// Intermediate buffers an [`MoeBlock`] writes while recording.
#[derive(Debug, Clone, Copy)]
pub struct MoeScratchBindings<'a> {
    /// Gathered expert gate activations ($top\_k \times intermediate$).
    pub expert_gate_buf: &'a dyn Binding,
    /// Gathered expert up activations ($top\_k \times intermediate$).
    pub expert_up_buf: &'a dyn Binding,
    /// Expert down outputs ($top\_k \times hidden\_size$).
    pub expert_out_buf: &'a dyn Binding,
    /// Shared expert gate activations ($shared\_intermediate$).
    pub shared_gate_buf: &'a dyn Binding,
    /// Shared expert up activations ($shared\_intermediate$).
    pub shared_up_buf: &'a dyn Binding,
}

/// Buffer bindings required to record an [`MoeBlock`] execution into a [`gpu_compute::CommandRecorder`].
#[derive(Debug)]
pub struct MoeRecordBindings<'a> {
    /// Input activation vector $x$ ($hidden\_size$).
    pub in_x: &'a dyn Binding,
    /// Final combined `MoE` output buffer ($hidden\_size$).
    pub out_y: &'a dyn Binding,
    /// Router inputs and expert selection outputs.
    pub router: MoeRouterBindings<'a>,
    /// Stacked routed-expert projections.
    pub experts: MoeExpertBindings<'a>,
    /// Shared expert projections.
    pub shared: MoeSharedExpertBindings<'a>,
    /// Intermediate activations.
    pub scratch: MoeScratchBindings<'a>,
}

fn read_cpu_binding_f32(b: &dyn Binding) -> flm_common::Result<Vec<f32>> {
    let cpu = b
        .buffer()
        .as_any()
        .downcast_ref::<flm_ops::device::cpu::CpuBuffer>()
        .ok_or_else(|| flm_common::Error::Compute("expected CpuBuffer".to_owned()))?;
    let guard = cpu
        .read_lock()
        .map_err(|e| flm_common::Error::Compute(format!("CpuBuffer read: {e}")))?;
    let off = usize::try_from(b.offset_bytes())
        .map_err(|e| flm_common::Error::Compute(format!("CpuBuffer offset: {e}")))?;
    let len = usize::try_from(b.size_bytes())
        .map_err(|e| flm_common::Error::Compute(format!("CpuBuffer size: {e}")))?;
    let bytes = guard
        .get(off..off.saturating_add(len))
        .ok_or_else(|| flm_common::Error::Compute("CpuBuffer slice OOB".to_owned()))?;
    let out: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| {
            let mut arr = [0u8; 4];
            arr.copy_from_slice(c);
            f32::from_le_bytes(arr)
        })
        .collect();
    drop(guard);
    Ok(out)
}

fn write_cpu_binding_pod<T: bytemuck::Pod>(b: &dyn Binding, src: &[T]) -> flm_common::Result<()> {
    let cpu = b
        .buffer()
        .as_any()
        .downcast_ref::<flm_ops::device::cpu::CpuBuffer>()
        .ok_or_else(|| flm_common::Error::Compute("expected CpuBuffer".to_owned()))?;
    let mut guard = cpu
        .write_lock()
        .map_err(|e| flm_common::Error::Compute(format!("CpuBuffer write: {e}")))?;
    let off = usize::try_from(b.offset_bytes())
        .map_err(|e| flm_common::Error::Compute(format!("CpuBuffer offset: {e}")))?;
    let raw = bytemuck::cast_slice(src);
    let dst = guard
        .get_mut(off..off.saturating_add(raw.len()))
        .ok_or_else(|| flm_common::Error::Compute("CpuBuffer write OOB".to_owned()))?;
    dst.copy_from_slice(raw);
    drop(guard);
    Ok(())
}

impl MoeBlock {
    /// Record GPU execution for `MoE` block:
    /// 1. Router dispatch (`router_sigmoid_group` or `fused_moe_router`) -> compute barrier
    /// 2. Fused shared expert + routed expert gate/up projections -> compute barrier
    /// 3. Fused shared expert + routed expert `SwiGLU` down projections -> compute barrier
    /// 4. Weighted `moe_combine` scatter-accumulate onto `out_y` -> compute barrier.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record(
        &self,
        cmd: &mut CommandStream,
        kernels: &MoeKernels<'_>,
        bindings: &MoeRecordBindings<'_>,
    ) -> flm_common::Result<()> {
        self.record_router(cmd, kernels.router, bindings)?;
        self.record_experts(cmd, kernels, bindings)
    }

    pub(crate) fn exec_cpu_binding_router(
        &self,
        in_logits: &dyn Binding,
        expert_bias: &dyn Binding,
        selected_indices: &dyn Binding,
        selected_weights: &dyn Binding,
        slot_base: u32,
    ) -> flm_common::Result<()> {
        let logits_full = read_cpu_binding_f32(in_logits)?;
        let bias_full = read_cpu_binding_f32(expert_bias)?;
        let logits = logits_full.get(..self.num_experts).unwrap_or(&logits_full);
        let bias = bias_full.get(..self.num_experts).unwrap_or(&bias_full);
        let mut idx_usize = vec![0usize; self.top_k];
        let mut weights = vec![0.0f32; self.top_k];
        let mut scratch =
            super::RouterScratch::for_dims(self.num_experts, self.n_group.max(1), self.top_k);
        if self.is_softmax_routing {
            Self::select_experts_softmax_with_norm_topk_scratch(
                logits,
                self.top_k,
                self.norm_topk,
                self.routed_scaling,
                &mut idx_usize,
                &mut weights,
                &mut scratch,
            );
        } else {
            let n_group = if self.n_group > 0 {
                self.n_group
            } else {
                super::ROUTING_NUM_GROUPS
            };
            let topk_group = if self.topk_group > 0 {
                self.topk_group
            } else {
                ROUTING_TOPK_GROUPS
            };
            Self::select_experts_with_norm_topk_scratch(
                logits,
                Some(bias),
                super::RouterParams {
                    top_k: self.top_k,
                    n_group,
                    topk_group,
                    routed_scaling: self.routed_scaling,
                },
                self.norm_topk,
                &mut idx_usize,
                &mut weights,
                &mut scratch,
            );
        }
        let idx_u32: Vec<u32> = idx_usize
            .into_iter()
            .map(|i| {
                let expert_u32 = Self::dim_u32(i, "routed_expert_idx")?;
                Ok(slot_base.saturating_add(expert_u32))
            })
            .collect::<flm_common::Result<Vec<u32>>>()?;
        write_cpu_binding_pod(selected_indices, &idx_u32)?;
        write_cpu_binding_pod(selected_weights, &weights)
    }

    /// Record routing dispatch stage, producing `selected_indices` and `selected_weights`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record_router(
        &self,
        cmd: &mut CommandStream,
        router_kernel: &dyn ComputeKernel,
        bindings: &MoeRecordBindings<'_>,
    ) -> flm_common::Result<()> {
        const UNNORMALIZED_ROUTER_SCALE_FACTOR: f32 = 65_536.0_f32;
        let router = bindings.router;
        if !self.norm_topk
            && cmd
                .device()
                .as_any()
                .downcast_ref::<flm_ops::CpuDevice>()
                .is_some()
        {
            self.exec_cpu_binding_router(
                router.in_logits,
                router.expert_bias,
                router.selected_indices,
                router.selected_weights,
                0,
            )?;
            return cmd.barrier_compute().compute();
        }
        let topk_group = if self.topk_group > 0 {
            self.topk_group
        } else {
            ROUTING_TOPK_GROUPS
        };
        let (routed_scaling, router_denom_eps) = if self.norm_topk {
            (self.routed_scaling, ROUTING_EPS_DENOMINATOR)
        } else {
            (
                self.routed_scaling * UNNORMALIZED_ROUTER_SCALE_FACTOR,
                UNNORMALIZED_ROUTER_SCALE_FACTOR,
            )
        };
        let router_params = flm_ops::kernels::moe::RouterParams {
            routed_scaling,
            topk_group: u32::try_from(topk_group)
                .map_err(|e| flm_common::Error::Config(format!("topk_group overflow: {e}")))?,
            router_denom_eps,
            pad: 0,
        };
        cmd.dispatch_with(
            router_kernel,
            Dispatch::new(1, 1, 1),
            &[
                router.in_logits,
                router.expert_bias,
                router.selected_indices,
                router.selected_weights,
            ],
            bytemuck::bytes_of(&router_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()
    }

    fn dim_u32(val: usize, name: &str) -> flm_common::Result<u32> {
        u32::try_from(val).map_err(|e| flm_common::Error::Config(format!("{name} overflow: {e}")))
    }

    fn dispatch_shared_gate_up(
        &self,
        cmd: &mut CommandStream,
        kernels: &MoeKernels<'_>,
        bindings: &MoeRecordBindings<'_>,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        let shared_inter = Self::dim_u32(self.shared_gate_proj.out_features, "shared_inter")?;
        let hidden_u32 = Self::dim_u32(self.hidden_size, "hidden_size")?;
        let qmv_params = shared_expert_gate_up_qmv_params(hidden_u32, shared_inter);
        let raw_params = flm_ops::kernels::qgemm::QmvParams {
            out_features: qmv_params.out_features,
            in_features: qmv_params.in_features,
        };
        for (proj, out) in [
            (bindings.shared.gate, bindings.scratch.shared_gate_buf),
            (bindings.shared.up, bindings.scratch.shared_up_buf),
        ] {
            let qmv_kernel = kernels.select_shared_qmv_kernel(plan)?;
            proj.dispatch_qmv_raw(cmd, qmv_kernel, (bindings.in_x, out), &raw_params)?;
        }
        Ok(())
    }

    fn dispatch_shared_down(
        &self,
        cmd: &mut CommandStream,
        kernels: &MoeKernels<'_>,
        bindings: &MoeRecordBindings<'_>,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        let shared_inter = Self::dim_u32(self.shared_gate_proj.out_features, "shared_inter")?;
        let hidden_u32 = Self::dim_u32(self.hidden_size, "hidden_size")?;
        let down_params = shared_expert_down_proj_params(hidden_u32, shared_inter);
        let down_kernel = kernels.select_shared_down_kernel(plan)?;
        let is_cpu = cmd
            .device()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_some();
        let ops = bindings.shared.down.swiglu_down_proj_operands_for_device(
            is_cpu,
            bindings.scratch.shared_gate_buf,
            bindings.scratch.shared_up_buf,
            bindings.shared.expert_indices,
            bindings.out_y,
        );
        let fb_arc;
        let eff_kernel: &dyn ComputeKernel = if !is_cpu && ops.as_slice().len() == 6 {
            let dtype = crate::modules::bindings::kernel_activation_dtype(down_kernel);
            let gs = Self::dim_u32(
                self.shared_down_proj.group_size.max(1),
                "shared_down_group_size",
            )?;
            fb_arc = flm_ops::kernels::qgemm::get_or_compile_packed_qgemv_fallback(
                cmd.device(),
                dtype,
                gs,
                flm_ops::kernels::qgemm::PackedFallbackKind::SwigluDownProj,
            )?;
            fb_arc.as_ref()
        } else {
            down_kernel
        };
        let wgs_x = flm_ops::kernels::qgemm::swiglu_down_proj_workgroups_x(
            eff_kernel.workgroup_size()[0],
            hidden_u32,
            shared_inter,
        );
        cmd.dispatch_with(
            eff_kernel,
            Dispatch::new(wgs_x, 1, 1),
            ops.as_slice(),
            bytemuck::bytes_of(&down_params),
        )
        .compute()
    }

    /// Record the expert execution stage (both ungated shared expert and routed experts),
    /// fusing shared and routed gate/up projections before a single barrier and shared and routed
    /// down projections before a single barrier (`docs/design/numerics_and_quant.md` §6.7.3).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record_experts(
        &self,
        cmd: &mut CommandStream,
        kernels: &MoeKernels<'_>,
        bindings: &MoeRecordBindings<'_>,
    ) -> flm_common::Result<()> {
        self.record_experts_with_slot_pool(cmd, kernels, bindings, None)
    }

    /// Record the expert execution stage using optional GPU slot-pool layout (`SlotPoolBinding`),
    /// enabling zero-stall GPU-resident MoE dispatch without CPU intervention.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record_experts_with_slot_pool(
        &self,
        cmd: &mut CommandStream,
        kernels: &MoeKernels<'_>,
        bindings: &MoeRecordBindings<'_>,
        slot_pool: Option<crate::model::record::SlotPoolBinding<'_>>,
    ) -> flm_common::Result<()> {
        let plan = flm_ops::registry::active_matmul_plan_or_resolve(cmd.device().caps(), 1);
        let has_shared = self.shared_gate_proj.out_features > 0;
        if has_shared {
            self.dispatch_shared_gate_up(cmd, kernels, bindings, plan)?;
        }
        self.dispatch_routed_gate_up(cmd, kernels, bindings, slot_pool, plan)?;
        cmd.barrier_compute().compute()?;

        if has_shared {
            self.dispatch_shared_down(cmd, kernels, bindings, plan)?;
        }
        self.dispatch_routed_down(cmd, kernels, bindings, slot_pool, plan)?;
        cmd.barrier_compute().compute()?;

        self.record_combine(cmd, kernels.moe_combine, bindings, has_shared)
    }

    /// Record execution of the ungated shared expert (Trap T3) into `out_y`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record_shared_expert(
        &self,
        cmd: &mut CommandStream,
        kernels: &MoeKernels<'_>,
        bindings: &MoeRecordBindings<'_>,
    ) -> flm_common::Result<()> {
        let plan = flm_ops::registry::active_matmul_plan_or_resolve(cmd.device().caps(), 1);
        self.record_shared_expert_with_plan(cmd, kernels, bindings, plan)
    }

    /// Record execution of the ungated shared expert (Trap T3) into `out_y` using an explicit [`flm_ops::registry::MatmulPlan`] (`L140.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record_shared_expert_with_plan(
        &self,
        cmd: &mut CommandStream,
        kernels: &MoeKernels<'_>,
        bindings: &MoeRecordBindings<'_>,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        if self.shared_gate_proj.out_features == 0 {
            return Ok(());
        }
        self.dispatch_shared_gate_up(cmd, kernels, bindings, plan)?;
        cmd.barrier_compute().compute()?;
        self.dispatch_shared_down(cmd, kernels, bindings, plan)?;
        cmd.barrier_compute().compute()
    }

    fn dispatch_routed_gate_up(
        &self,
        cmd: &mut CommandStream,
        kernels: &MoeKernels<'_>,
        bindings: &MoeRecordBindings<'_>,
        slot_pool: Option<crate::model::record::SlotPoolBinding<'_>>,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        let out_feat = Self::dim_u32(self.moe_intermediate_size, "moe_intermediate_size")?;
        let in_feat = Self::dim_u32(self.hidden_size, "hidden_size")?;
        let top_k_u32 = Self::dim_u32(self.top_k, "top_k")?;
        let num_experts_u32 = Self::dim_u32(self.num_experts, "num_experts")?;

        let (gate_params, up_params) =
            gather_qmv_gate_up_params(slot_pool, in_feat, out_feat, num_experts_u32, top_k_u32);

        let gather_dispatch = Dispatch::new(out_feat, top_k_u32, 1);
        let experts = bindings.experts;
        let scratch = bindings.scratch;
        let selected_indices = bindings.router.selected_indices;

        let is_cpu = cmd
            .device()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_some();
        let ssbo_limits = super::banked::device_ssbo_range_and_alignment(cmd.device().as_ref());
        let base_window = super::banked::MoeExpertWindow {
            start_expert: 0,
            expert_count: num_experts_u32,
        };
        for (proj, out, params) in [
            (experts.gate, scratch.expert_gate_buf, gate_params),
            (experts.up, scratch.expert_up_buf, up_params),
        ] {
            let gather_kernel = kernels.select_expert_gather_kernel(plan)?;
            let mut dispatch_one = |win_proj: QuantProjBindings<'_>,
                                    win_params: flm_ops::kernels::qgemm::GatherQmvParams|
             -> flm_common::Result<()> {
                let ops = win_proj.gather_qmv_operands_for_device(
                    is_cpu,
                    bindings.in_x,
                    selected_indices,
                    out,
                );
                let fb_arc;
                let eff_kernel: &dyn ComputeKernel = if !is_cpu && ops.as_slice().len() == 5 {
                    let dtype = crate::modules::bindings::kernel_activation_dtype(gather_kernel);
                    let gs = if win_params.slot_stride_words > 0 {
                        crate::modules::bindings::infer_slot_pool_group_size_u32(
                            win_params.out_features,
                            win_params.in_features,
                            win_params.proj_s_offset_bytes,
                            win_params.proj_b_offset_bytes,
                        )
                    } else {
                        Self::dim_u32(
                            self.shared_gate_proj.group_size.max(1),
                            "expert_gate_group_size",
                        )?
                    };
                    fb_arc = flm_ops::kernels::qgemm::get_or_compile_packed_qgemv_fallback(
                        cmd.device(),
                        dtype,
                        gs,
                        flm_ops::kernels::qgemm::PackedFallbackKind::GatherQmv,
                    )?;
                    fb_arc.as_ref()
                } else {
                    gather_kernel
                };
                cmd.dispatch_with(
                    eff_kernel,
                    gather_dispatch,
                    ops.as_slice(),
                    bytemuck::bytes_of(&win_params),
                )
                .compute()
            };
            if slot_pool.is_some() || is_cpu {
                dispatch_one(proj, params)?;
            } else {
                super::banked::for_each_ssbo_safe_proj_window(
                    proj,
                    base_window,
                    false,
                    ssbo_limits,
                    |win_proj, win| {
                        let win_params = match win {
                            None => params,
                            Some(w) => super::banked::gather_qmv_flat_bank_params(params, w),
                        };
                        dispatch_one(win_proj, win_params)
                    },
                )?;
            }
        }
        Ok(())
    }

    fn dispatch_routed_down(
        &self,
        cmd: &mut CommandStream,
        kernels: &MoeKernels<'_>,
        bindings: &MoeRecordBindings<'_>,
        slot_pool: Option<crate::model::record::SlotPoolBinding<'_>>,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        let out_feat = Self::dim_u32(self.moe_intermediate_size, "moe_intermediate_size")?;
        let in_feat = Self::dim_u32(self.hidden_size, "hidden_size")?;
        let top_k_u32 = Self::dim_u32(self.top_k, "top_k")?;
        let num_experts_u32 = Self::dim_u32(self.num_experts, "num_experts")?;

        let down_params = swiglu_down_proj_params(slot_pool, in_feat, out_feat, num_experts_u32);
        let down_kernel = kernels.select_expert_down_kernel(plan)?;
        let is_cpu = cmd
            .device()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_some();
        let scratch = bindings.scratch;
        let ssbo_limits = super::banked::device_ssbo_range_and_alignment(cmd.device().as_ref());
        let mut dispatch_one = |win_proj: QuantProjBindings<'_>,
                                win_params: SwigluDownProjParams|
         -> flm_common::Result<()> {
            let ops = win_proj.swiglu_down_proj_operands_for_device(
                is_cpu,
                scratch.expert_gate_buf,
                scratch.expert_up_buf,
                bindings.router.selected_indices,
                scratch.expert_out_buf,
            );
            let fb_arc;
            let eff_kernel: &dyn ComputeKernel = if !is_cpu && ops.as_slice().len() == 6 {
                let dtype = crate::modules::bindings::kernel_activation_dtype(down_kernel);
                let gs = if win_params.slot_stride_words > 0 {
                    crate::modules::bindings::infer_slot_pool_group_size_u32(
                        win_params.out_features,
                        win_params.in_features,
                        win_params.proj_s_offset_bytes,
                        win_params.proj_b_offset_bytes,
                    )
                } else {
                    Self::dim_u32(
                        self.shared_down_proj.group_size.max(1),
                        "expert_down_group_size",
                    )?
                };
                fb_arc = flm_ops::kernels::qgemm::get_or_compile_packed_qgemv_fallback(
                    cmd.device(),
                    dtype,
                    gs,
                    flm_ops::kernels::qgemm::PackedFallbackKind::SwigluDownProj,
                )?;
                fb_arc.as_ref()
            } else {
                down_kernel
            };
            let wgs_x = flm_ops::kernels::qgemm::swiglu_down_proj_workgroups_x(
                eff_kernel.workgroup_size()[0],
                in_feat,
                out_feat,
            );
            cmd.dispatch_with(
                eff_kernel,
                Dispatch::new(wgs_x, top_k_u32, 1),
                ops.as_slice(),
                bytemuck::bytes_of(&win_params),
            )
            .compute()
        };
        if slot_pool.is_some() || is_cpu {
            return dispatch_one(bindings.experts.down, down_params);
        }
        super::banked::for_each_ssbo_safe_proj_window(
            bindings.experts.down,
            super::banked::MoeExpertWindow {
                start_expert: 0,
                expert_count: num_experts_u32,
            },
            false,
            ssbo_limits,
            |win_proj, win| {
                let win_params = match win {
                    None => down_params,
                    Some(w) => super::banked::swiglu_down_flat_bank_params(down_params, w),
                };
                dispatch_one(win_proj, win_params)
            },
        )
    }

    /// Record expert gate, up, and down projections for all top-k routed experts using the
    /// resolved [`flm_ops::registry::MatmulPlan`] (`L140.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `plan` is incompatible or dispatch recording / barrier submission fails.
    pub fn record_expert_projections(
        &self,
        cmd: &mut CommandStream,
        kernels: &MoeKernels<'_>,
        bindings: &MoeRecordBindings<'_>,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        self.record_expert_projections_with_slot_pool(cmd, kernels, bindings, None, plan)
    }

    /// Record expert gate, up, and down projections using optional GPU slot-pool layout (`SlotPoolBinding`)
    /// and a resolved [`flm_ops::registry::MatmulPlan`] (`L140.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `plan` is incompatible or dispatch recording / barrier submission fails.
    pub fn record_expert_projections_with_slot_pool(
        &self,
        cmd: &mut CommandStream,
        kernels: &MoeKernels<'_>,
        bindings: &MoeRecordBindings<'_>,
        slot_pool: Option<crate::model::record::SlotPoolBinding<'_>>,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        self.dispatch_routed_gate_up(cmd, kernels, bindings, slot_pool, plan)?;
        cmd.barrier_compute().compute()?;
        self.dispatch_routed_down(cmd, kernels, bindings, slot_pool, plan)?;
        cmd.barrier_compute().compute()
    }

    /// Record weighted combination of expert outputs.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record_combine(
        &self,
        cmd: &mut CommandStream,
        combine_kernel: &dyn ComputeKernel,
        bindings: &MoeRecordBindings<'_>,
        add_to_output: bool,
    ) -> flm_common::Result<()> {
        let in_feat = Self::dim_u32(self.hidden_size, "hidden_size")?;
        let top_k_u32 = Self::dim_u32(self.top_k, "top_k")?;
        let combine_params = moe_combine_params(top_k_u32, in_feat, add_to_output, false);
        cmd.dispatch_with(
            combine_kernel,
            Dispatch::new(in_feat.div_ceil(MOE_COMBINE_WORKGROUP_SIZE), 1, 1),
            &[
                bindings.scratch.expert_out_buf,
                bindings.router.selected_weights,
                bindings.out_y,
                bindings.in_x,
                bindings.in_x,
            ],
            bytemuck::bytes_of(&combine_params),
        )
        .compute()?;

        cmd.barrier_compute().compute()
    }

    /// Record GPU batch expert token-bucket compaction (`moe_build_expert_buckets_kernel`) and
    /// fused `Gate+Up+SwiGLU` (`gather_qmm_swiglu_kernel`) across `num_tokens` tokens and
    /// `num_unique_experts` active buckets (`L110.B.2`).
    ///
    /// Launches `1` workgroup per `(col_tile, unique_expert_idx)` (`U * out_features` total
    /// workgroups) and `0` `silu_and_mul` (`swiglu`) dispatches.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimension conversion, dispatch recording, or barrier
    /// submission fails.
    pub fn record_dedup_fused_swiglu(
        &self,
        cmd: &mut CommandStream,
        dedup_kernels: &MoeDedupRecordKernels<'_>,
        inputs: &MoeDedupInputs<'_>,
        gate_up_proj: QuantProjBindings<'_>,
        buckets: &MoeDedupBucketBindings<'_>,
    ) -> flm_common::Result<()> {
        let out_feat = Self::dim_u32(self.moe_intermediate_size, "moe_intermediate_size")?;
        let in_feat = Self::dim_u32(self.hidden_size, "hidden_size")?;
        let top_k_u32 = Self::dim_u32(self.top_k, "top_k")?;
        let num_experts_u32 = Self::dim_u32(self.num_experts, "num_experts")?;
        let num_tokens_u32 = Self::dim_u32(inputs.num_tokens, "num_tokens")?;
        let num_unique_u32 = Self::dim_u32(inputs.num_unique_experts, "num_unique_experts")?;

        let params = flm_ops::kernels::moe::GatherQmmSwigluParams {
            num_tokens: num_tokens_u32,
            top_k: top_k_u32,
            num_experts: num_experts_u32,
            num_unique_experts: num_unique_u32,
            out_features: out_feat,
            in_features: in_feat,
            pad0: 0,
            pad1: 0,
        };

        let bucket_operands: [&dyn Binding; 4] = [
            inputs.selected_indices,
            buckets.unique_experts,
            buckets.bucket_offsets,
            buckets.token_slot_indices,
        ];

        cmd.dispatch_with(
            dedup_kernels.build_buckets,
            Dispatch::new(1, 1, 1),
            &bucket_operands,
            bytemuck::bytes_of(&params),
        )
        .compute()?;
        cmd.barrier_compute().compute()?;

        match gate_up_proj.sb {
            crate::modules::QuantScaleBiasBindings::PackedBf16x2(packed_sb) => {
                let swiglu_operands: [&dyn Binding; 7] = [
                    inputs.in_x,
                    buckets.unique_experts,
                    buckets.bucket_offsets,
                    buckets.token_slot_indices,
                    gate_up_proj.w_q,
                    packed_sb,
                    buckets.out_inter,
                ];
                cmd.dispatch_with(
                    dedup_kernels.gather_qmm_swiglu,
                    Dispatch::new(out_feat, num_unique_u32, 1),
                    &swiglu_operands,
                    bytemuck::bytes_of(&params),
                )
                .compute()?;
            }
            crate::modules::QuantScaleBiasBindings::SeparateF32 { scales, biases } => {
                let swiglu_operands: [&dyn Binding; 8] = [
                    inputs.in_x,
                    buckets.unique_experts,
                    buckets.bucket_offsets,
                    buckets.token_slot_indices,
                    gate_up_proj.w_q,
                    scales,
                    biases,
                    buckets.out_inter,
                ];
                cmd.dispatch_with(
                    dedup_kernels.gather_qmm_swiglu,
                    Dispatch::new(out_feat, num_unique_u32, 1),
                    &swiglu_operands,
                    bytemuck::bytes_of(&params),
                )
                .compute()?;
            }
            crate::modules::QuantScaleBiasBindings::SlotPool { .. }
            | crate::modules::QuantScaleBiasBindings::Mxfp4ScalesE8m0(_) => {
                return Err(flm_common::Error::Config(
                    "gather_qmm_swiglu does not accept SlotPool or MXFP4 bindings".to_owned(),
                ));
            }
        }
        cmd.barrier_compute().compute()
    }
}

/// Kernel handles for MoE batch expert deduplication and fused `Gate+Up+SwiGLU` (`L110.B.2`).
#[derive(Debug, Clone, Copy)]
pub struct MoeDedupRecordKernels<'a> {
    /// Token-bucket compaction pass (`moe_build_expert_buckets_kernel`).
    pub build_buckets: &'a dyn ComputeKernel,
    /// Fused `Gate+Up+SwiGLU` pass (`gather_qmm_swiglu_kernel`).
    pub gather_qmm_swiglu: &'a dyn ComputeKernel,
}

/// Execution inputs and configuration for MoE batch expert deduplication (`L110.B.2`).
#[derive(Debug, Clone, Copy)]
pub struct MoeDedupInputs<'a> {
    /// Token hidden state activations (`[num_tokens, hidden_size]`).
    pub in_x: &'a dyn Binding,
    /// Selected expert routing indices (`[num_tokens * top_k]`).
    pub selected_indices: &'a dyn Binding,
    /// Number of tokens in current batch.
    pub num_tokens: usize,
    /// Number of unique experts selected across the batch.
    pub num_unique_experts: usize,
}

/// Buffer bindings for MoE batch expert deduplication and fused `Gate+Up+SwiGLU` (`L110.B.2`).
#[derive(Debug, Clone, Copy)]
pub struct MoeDedupBucketBindings<'a> {
    /// Compacted unique expert IDs (`[U]`).
    pub unique_experts: &'a dyn Binding,
    /// Prefix-sum bucket offsets (`[U + 1]`).
    pub bucket_offsets: &'a dyn Binding,
    /// Grouped `(token_idx * top_k + slot_idx)` indices (`[T * top_k]`).
    pub token_slot_indices: &'a dyn Binding,
    /// Fused `SwiGLU` output buffer (`[T * top_k, moe_intermediate_size]`).
    pub out_inter: &'a dyn Binding,
}

pub use super::csr::{
    GatherQmmCsrParams, GatherQmmCsrSwigluParams, MOE_CSR_MAX_EXPERTS, MOE_CSR_TILE_M,
    MOE_CSR_TILE_N, MoeCsrProjection, build_gather_qmm_csr_params,
    build_gather_qmm_csr_swiglu_params,
};
