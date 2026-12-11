use flm_common::{Error, Result};
use gpu_compute::kernel::{ComputeKernel, KernelId};

use super::{GpuMatmulTraceEvent, MatmulProjectionKind};
pub use crate::coop_matrix_qmm::{
    GpuFamilyFastPath, HotKernelOp, KdaChunkFastStrategy, MlaPrefillFastStrategy,
    resolve_hot_kernel_fast_path, select_kda_chunk_fast_strategy, select_mla_prefill_fast_strategy,
};

/// Maximum token count `M` routed to the small-batch `SmallMMmq` (`2..=8`) path (`L137.A.1`).
pub const SMALL_M_MAX: usize = 8;

/// Minimum token count `M` routed to `VK_KHR_cooperative_matrix` (`CoopMat16`, `M >= 16`, `L137.A.1`).
pub const COOPMAT_MIN_M: usize = 16;

/// Kernel id of the `VK_NV_cooperative_matrix2` direct-dequant GEMM (`L148.E.1`).
///
/// Dispatched by [`MatmulPlan::CoopMat2Direct`]; [`super::KernelRegistry::matmul_plan`]
/// downgrades to [`MatmulPlan::CoopMat16`] while no provider registers it.
pub const KERNEL_ID_QMM_COOPMAT2_DIRECT: &str = "qmm_coopmat2_direct";

pub(super) const KNOWN_IDS: &[&str] = &[
    "qmv_4bit",
    "qmv_4bit_bias",
    "rmsnorm_qmv",
    "swiglu_down_proj",
    "dequant_4bit",
    "quantize_affine4",
    "quantize_affine8",
    "dequant_affine8",
    "qmv_affine8",
    "qmv_affine8_bias",
    "dequant_mxfp4",
    "qmv_mxfp4",
    "dequant_fp8_e4m3",
    "qmv_fp8_e4m3",
    "mla_decode",
    "mla_decode_absorbed_bf16",
    "mla_decode_absorbed_fp8_e4m3",
    "gqa_decode",
    "gqa_decode_bf16",
    "gqa_decode_fp8_e4m3",
    "qmm_small_m",
    "gather_qmm_small_m",
    "mmq_4bit",
    "mmq_4bit_bias",
    "mmq_4bit_packed",
    "mmq_4bit_packed_bias",
    "qmm_4bit",
    "quantize_q8_1",
    "lora_down_batch",
    "sample_reduce",
    "mla_decode_splitk",
    "mla_decode_reduce",
    "kda_chunkwise_wy",
    "kda_recurrent_step_kernel",
    "mla_prefill_absorbed",
    "kv_b_proj",
    "mla_prefill_expanded",
];

/// Hardware-aware matrix multiplication dispatch plan resolved deterministically from
/// `(m, weight_scheme, DeviceCaps)` (`docs/design/llama_cpp_parity.md` §2.1, `L137.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulPlan {
    /// Single-token (`M == 1`) subgroup-collaborative `QMV` / `MMV` (`qmv_4bit`).
    Mmv,
    /// Small-batch (`M in 2..=8`) register-accumulated `MMQ` (`qmm_small_m`).
    SmallMMmq,
    /// Large-batch (`M > 8`) workgroup-tiled integer dot-product `MMQ` (`mmq_4bit` via `dot4I8Packed` over `BlockQ8_1`).
    IntegerMmq,
    /// Large-batch (`M >= 16`) `VK_KHR_cooperative_matrix` `16x16x16` `f16 -> f32` MMA (`CoopMatrixQmmProvider` / `CoopMatKernelProvider`).
    CoopMat16,
    /// Large-batch (`M >= 16`) `VK_NV_cooperative_matrix2` MMA that dequantises inside the
    /// `coopMatLoadTensorNV` decode callback and needs no `Q8_1` quantize dispatch
    /// (`docs/design/llama_cpp_parity.md` §2.2, `L148.E.1`); selected only when
    /// `DeviceCaps::supports_cooperative_matrix2` is set.
    CoopMat2Direct,
    /// Large-batch (`M > 8`) Apple Metal `simdgroup_matrix<float, 8, 8>` MMA (`MetalSimdgroupGemmProvider`).
    SimdgroupMatrix8,
    /// Fallback 2D workgroup-tiled WGSL GEMM (`gemm_4bit`).
    HandTiledWgsl,
}

impl MatmulPlan {
    /// Deterministically resolves the [`MatmulPlan`] for token count `m`, `weight_scheme`, and `caps` (`L137.A.1`).
    #[must_use]
    pub const fn resolve(
        m: usize,
        weight_scheme: flm_common::WeightScheme,
        caps: &gpu_compute::DeviceCaps,
    ) -> Self {
        let is_4bit_mmq = matches!(
            weight_scheme,
            flm_common::WeightScheme::Affine4 { .. }
                | flm_common::WeightScheme::Q4K
                | flm_common::WeightScheme::Iq4Nl
                | flm_common::WeightScheme::Q6K
                | flm_common::WeightScheme::Q5K
                | flm_common::WeightScheme::Q3K
                | flm_common::WeightScheme::Q2K
                | flm_common::WeightScheme::Iq4Xs
        );
        match m {
            0 | 1 => Self::Mmv,
            2..=SMALL_M_MAX => Self::SmallMMmq,
            _ => {
                let valid_coop_sg = crate::coop_matrix_qmm::is_supported_coop_matrix_subgroup_size(
                    caps.subgroup.subgroup_size,
                );
                if caps.supports_cooperative_matrix2 && valid_coop_sg && m >= COOPMAT_MIN_M {
                    Self::CoopMat2Direct
                } else if caps.supports_cooperative_matrix && valid_coop_sg && m >= COOPMAT_MIN_M {
                    Self::CoopMat16
                } else if caps.supports_metal_objects {
                    Self::SimdgroupMatrix8
                } else if caps.has_integer_dot_product && is_4bit_mmq {
                    Self::IntegerMmq
                } else {
                    Self::HandTiledWgsl
                }
            }
        }
    }

    /// Returns a stable string identifier for telemetry and trace events.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mmv => "mmv",
            Self::SmallMMmq => "small_m_mmq",
            Self::IntegerMmq => "integer_mmq",
            Self::CoopMat16 => "coop_mat_16",
            Self::CoopMat2Direct => "coop_mat_2_direct",
            Self::SimdgroupMatrix8 => "simdgroup_matrix_8",
            Self::HandTiledWgsl => "hand_tiled_wgsl",
        }
    }
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static GPU_MATMUL_TRACE: std::cell::RefCell<Vec<GpuMatmulTraceEvent>> = const { std::cell::RefCell::new(Vec::new()) };
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static GPU_MATMUL_TRACE_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static GPU_WEIGHT_UPLOAD_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static ACTIVE_MATMUL_SCOPE: std::cell::Cell<(MatmulProjectionKind, Option<MatmulPlan>)> =
        const { std::cell::Cell::new((MatmulProjectionKind::Attention, None)) };
}

/// Clears the thread-local GPU matmul trace, resets weight upload bytes, and enables trace recording (`L140.A.1`).
pub fn clear_gpu_matmul_trace() {
    GPU_MATMUL_TRACE_ENABLED.with(|cell| cell.set(true));
    GPU_MATMUL_TRACE.with(|slot| slot.borrow_mut().clear());
    GPU_WEIGHT_UPLOAD_BYTES.with(|cell| cell.set(0));
}

/// Disables thread-local GPU matmul trace recording and clears trace buffers (`L140.A.1`).
pub fn disable_gpu_matmul_trace() {
    GPU_MATMUL_TRACE_ENABLED.with(|cell| cell.set(false));
    GPU_MATMUL_TRACE.with(|slot| slot.borrow_mut().clear());
}

/// Sets whether thread-local GPU matmul trace recording is active (`L140.A.1`).
pub fn enable_gpu_matmul_trace(enabled: bool) {
    GPU_MATMUL_TRACE_ENABLED.with(|cell| cell.set(enabled));
}

/// Returns a snapshot of the thread-local [`GpuMatmulTraceEvent`] log (`L140.A.1`).
#[must_use]
pub fn gpu_matmul_trace() -> Vec<GpuMatmulTraceEvent> {
    GPU_MATMUL_TRACE.with(|slot| slot.borrow().clone())
}

/// Returns the cumulative host-to-device weight upload bytes recorded since [`clear_gpu_matmul_trace`] (`L140.A.1`).
#[must_use]
pub fn gpu_weight_upload_bytes() -> u64 {
    GPU_WEIGHT_UPLOAD_BYTES.with(std::cell::Cell::get)
}

/// Appends a [`GpuMatmulTraceEvent::MatmulPlanSelected`] event to the GPU matmul trace (`L140.A.1`).
pub fn record_gpu_matmul_plan_selected(
    kind: MatmulProjectionKind,
    m_tokens: usize,
    plan: MatmulPlan,
) {
    if !GPU_MATMUL_TRACE_ENABLED.with(std::cell::Cell::get) {
        return;
    }
    GPU_MATMUL_TRACE.with(|slot| {
        slot.borrow_mut()
            .push(GpuMatmulTraceEvent::MatmulPlanSelected {
                kind,
                m_tokens,
                plan,
            });
    });
}

/// Records host-to-device weight upload bytes in the GPU matmul trace (`L140.A.1`).
pub fn record_gpu_weight_upload_bytes(bytes: u64) {
    if bytes == 0 {
        return;
    }
    GPU_WEIGHT_UPLOAD_BYTES.with(|cell| cell.set(cell.get().saturating_add(bytes)));
    if !GPU_MATMUL_TRACE_ENABLED.with(std::cell::Cell::get) {
        return;
    }
    GPU_MATMUL_TRACE.with(|slot| {
        slot.borrow_mut()
            .push(GpuMatmulTraceEvent::WeightBytesUploaded { bytes });
    });
}

/// Executes `f` within a scoped `(MatmulProjectionKind, MatmulPlan)` context (`L140.A.1`).
pub fn with_matmul_projection_scope<R>(
    kind: MatmulProjectionKind,
    plan: MatmulPlan,
    f: impl FnOnce() -> R,
) -> R {
    struct ScopeGuard(MatmulProjectionKind, Option<MatmulPlan>);
    impl Drop for ScopeGuard {
        fn drop(&mut self) {
            ACTIVE_MATMUL_SCOPE.with(|cell| cell.set((self.0, self.1)));
        }
    }
    let prev = ACTIVE_MATMUL_SCOPE.with(|cell| {
        let old = cell.get();
        cell.set((kind, Some(plan)));
        old
    });
    let _guard = ScopeGuard(prev.0, prev.1);
    f()
}

/// Returns the active [`MatmulProjectionKind`] for the current recording scope (`L140.A.1`).
#[must_use]
pub fn active_matmul_projection_kind() -> MatmulProjectionKind {
    ACTIVE_MATMUL_SCOPE.with(|cell| cell.get().0)
}

/// Returns the active scoped [`MatmulPlan`] or resolves one from `caps` and `m_tokens` (`L140.A.1`).
#[must_use]
pub fn active_matmul_plan_or_resolve(
    caps: &gpu_compute::DeviceCaps,
    m_tokens: usize,
) -> MatmulPlan {
    ACTIVE_MATMUL_SCOPE.with(|cell| {
        cell.get().1.unwrap_or_else(|| {
            MatmulPlan::resolve(
                m_tokens,
                flm_common::WeightScheme::Affine4 {
                    group: crate::kernels::qgemm::QUANT_GROUP_SIZE,
                },
                caps,
            )
        })
    })
}

/// Validates and selects a single-token kernel from a resolved [`MatmulPlan`], recording [`GpuMatmulTraceEvent::MatmulPlanSelected`] (`L140.A.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if `plan` is not [`MatmulPlan::Mmv`] or `kernel.id()` differs from `expected_id`.
pub fn select_single_token_kernel_from_plan(
    plan: MatmulPlan,
    kernel: &dyn ComputeKernel,
    expected_id: KernelId,
    kind: MatmulProjectionKind,
) -> Result<&dyn ComputeKernel> {
    if plan != MatmulPlan::Mmv || kernel.id() != expected_id {
        return Err(Error::Compute(format!(
            "single-token kernel {expected_id} mismatch for {kind:?} (plan={plan:?}, got={})",
            kernel.id()
        )));
    }
    record_gpu_matmul_plan_selected(kind, 1, plan);
    Ok(kernel)
}

/// Maps a dispatched `kernel_id` to the true [`MatmulPlan`] it executes, ensuring scalar FMA WGSL
/// kernels are never mislabeled as hardware `SimdgroupMatrix8`, `CoopMat16`, or `CoopMat2Direct` (`L188.D`).
#[must_use]
pub fn actual_plan_for_kernel(
    requested: MatmulPlan,
    kernel_id: KernelId,
    m_tokens: usize,
) -> MatmulPlan {
    match kernel_id.as_str() {
        "qmv_4bit" | "qmv_4bit_bias" | "rmsnorm_qmv" | "gather_qmv_4bit" | "swiglu_down_proj" => {
            MatmulPlan::Mmv
        }
        "qmm_small_m" | "gather_qmm_small_m" => {
            if m_tokens <= SMALL_M_MAX {
                MatmulPlan::SmallMMmq
            } else {
                MatmulPlan::HandTiledWgsl
            }
        }
        "gemm_4bit"
        | "gemm_4bit_packed"
        | "gemm_4bit_bias"
        | "gemm_4bit_tiled"
        | "gemm_4bit_tiled_m16"
        | "gemm_4bit_tiled_m24"
        | "gemm_4bit_tiled_m48"
        | "gather_qmm_csr_4bit" => MatmulPlan::HandTiledWgsl,
        "mmq_4bit"
        | "mmq_4bit_bias"
        | "mmq_4bit_packed"
        | "mmq_4bit_packed_bias"
        | "mmq_q6_k"
        | "mmq_q5_k"
        | "mmq_q4_k"
        | "mmq_q3_k"
        | "mmq_q2_k"
        | "mmq_iq4_xs"
        | "mmq_iq4_nl"
        | "mmq_q4_0"
        | "mmq_q8_0" => MatmulPlan::IntegerMmq,
        id if id == KERNEL_ID_QMM_COOPMAT2_DIRECT => MatmulPlan::CoopMat16,
        "qmm_4bit_bf16_packed" => MatmulPlan::CoopMat16,
        "qmm_metal_32x32"
        | "qmm_metal_64x64"
        | "qmm_metal_32x32_packed"
        | "qmm_metal_64x64_packed" => MatmulPlan::SimdgroupMatrix8,
        "qmm_4bit" | "qmm_4bit_packed" => match requested {
            MatmulPlan::CoopMat16 | MatmulPlan::SimdgroupMatrix8 => requested,
            MatmulPlan::CoopMat2Direct => MatmulPlan::CoopMat16,
            MatmulPlan::Mmv
            | MatmulPlan::SmallMMmq
            | MatmulPlan::IntegerMmq
            | MatmulPlan::HandTiledWgsl => MatmulPlan::HandTiledWgsl,
        },
        _ => match requested {
            MatmulPlan::SimdgroupMatrix8 | MatmulPlan::CoopMat16 | MatmulPlan::CoopMat2Direct => {
                MatmulPlan::HandTiledWgsl
            }
            MatmulPlan::Mmv
            | MatmulPlan::SmallMMmq
            | MatmulPlan::IntegerMmq
            | MatmulPlan::HandTiledWgsl => requested,
        },
    }
}

/// Validates and selects a batched `SmallM` kernel from a resolved [`MatmulPlan`], recording
/// [`GpuMatmulTraceEvent::MatmulPlanSelected`] for the **actual** dispatched kernel (`L140.A.1`, `L188.D`).
///
/// # Errors
/// Returns [`Error::Compute`] if `m_tokens == 0` or `kernel.id()` differs from `expected_id`.
pub fn select_batched_kernel_from_plan(
    plan: MatmulPlan,
    kernel: &dyn ComputeKernel,
    expected_id: KernelId,
    kind: MatmulProjectionKind,
    m_tokens: usize,
) -> Result<&dyn ComputeKernel> {
    if m_tokens == 0 || kernel.id() != expected_id {
        return Err(Error::Compute(format!(
            "batched kernel {expected_id} mismatch for {kind:?} (m={m_tokens}, got={})",
            kernel.id()
        )));
    }
    let actual_plan = actual_plan_for_kernel(plan, kernel.id(), m_tokens);
    record_gpu_matmul_plan_selected(kind, m_tokens, actual_plan);
    Ok(kernel)
}
