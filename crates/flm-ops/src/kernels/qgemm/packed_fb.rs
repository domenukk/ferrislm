//! Per-device cached `PACKED_SB = true` fallback kernels for non-`qmv_fast` / non-`moe_mr16`
//! `Affine4` GPU dispatches (`L180.A`).
//!
//! When a model projection uses a non-64 quantization group size, unaligned feature dimensions,
//! `F16` activations, or a backend without `SG16`/`SG32` subgroup arithmetic, these kernels execute
//! `qmv`, `rmsnorm_qmv`, `qmv_lora_epilogue`, `gather_qmv`, and `swiglu_down_proj` directly from
//! `bf16x2` `packed_sb` without allocating widened `f32` scale/bias buffers.

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{DType, Error, Result};
use gpu_compute::{
    device::ComputeDevice,
    kernel::{ComputeKernel, KernelId},
};

use crate::{
    embedded_spirv::resolve_kernel_spec,
    kernels::{
        gemv_lora::{DEFAULT_FUSED_LORA_RANK, ID_QMV_LORA_EPILOGUE},
        qgemm::{ID_GATHER_QMV_4BIT, ID_QMV_4BIT, ID_RMSNORM_QMV, ID_SWIGLU_DOWN_PROJ},
    },
};

/// Canonical `qmv_4bit` kernel ID used by `PACKED_SB = true` fallback kernels.
pub const ID_QMV_4BIT_PACKED_FB: KernelId = ID_QMV_4BIT;
/// Canonical `rmsnorm_qmv` kernel ID used by `PACKED_SB = true` fallback kernels.
pub const ID_RMSNORM_QMV_PACKED_FB: KernelId = ID_RMSNORM_QMV;
/// Canonical `qmv_lora_epilogue` kernel ID used by `PACKED_SB = true` fallback kernels.
pub const ID_QMV_LORA_EPILOGUE_PACKED_FB: KernelId = ID_QMV_LORA_EPILOGUE;
/// Canonical `gather_qmv_4bit` kernel ID used by `PACKED_SB = true` fallback kernels.
pub const ID_GATHER_QMV_4BIT_PACKED_FB: KernelId = ID_GATHER_QMV_4BIT;
/// Canonical `swiglu_down_proj` kernel ID used by `PACKED_SB = true` fallback kernels.
pub const ID_SWIGLU_DOWN_PROJ_PACKED_FB: KernelId = ID_SWIGLU_DOWN_PROJ;

const FB_WORKGROUP_SIZE: u32 = 64;
const NIBBLES_PER_WORD: u32 = 8;
const DEFAULT_GROUP_SIZE: u32 = 64;
const QMV_ENTRY: &str = "qmv_4bit_kernel";
const RMSNORM_QMV_ENTRY: &str = "rmsnorm_qmv_kernel";
const GATHER_QMV_ENTRY: &str = "gather_qmv_4bit_kernel";
const SWIGLU_DOWN_ENTRY: &str = "swiglu_down_proj_kernel";

/// Which `PACKED_SB = true` fallback kernel to compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackedFallbackKind {
    /// Dense `qmv_4bit_kernel` with `PACKED_SB = true`.
    Qmv,
    /// Fused `rmsnorm_qmv_kernel` with `PACKED_SB = true`.
    RmsnormQmv,
    /// Fused `qmv_4bit_kernel` (`ENABLE_LORA_EPILOGUE = true`, `PACKED_SB = true`).
    QmvLora,
    /// Expert-gathered `gather_qmv_4bit_kernel` with `PACKED_SB = true`.
    GatherQmv,
    /// Fused `SwiGLU` `swiglu_down_proj_kernel` with `PACKED_SB = true`.
    SwigluDownProj,
    /// Fused clamped-`SwiGLU` `swiglu_down_proj_kernel` (`PACKED_SB = true`, `CLAMP_SWIGLU = true`).
    SwigluDownProjClamped,
    /// Fused clamped-`SwiGLU` `swiglu_down_proj_kernel` (`PACKED_SB = false`, `CLAMP_SWIGLU = true`).
    SwigluDownProjSeparateClamped,
}

struct CachedPackedFb {
    device: Weak<dyn ComputeDevice>,
    dtype: DType,
    group_size: u32,
    kind: PackedFallbackKind,
    kernel: Arc<dyn ComputeKernel>,
}

static PACKED_FB_CACHE: OnceLock<Mutex<Vec<CachedPackedFb>>> = OnceLock::new();

/// Return all cached `PACKED_SB = true` fallback kernels compiled on `device` with canonical ID `name`.
#[must_use]
pub fn lookup_cached_packed_qgemv_fallbacks(
    device: &Arc<dyn ComputeDevice>,
    name: &str,
) -> Vec<Arc<dyn ComputeKernel>> {
    let Some(mutex) = PACKED_FB_CACHE.get() else {
        return Vec::new();
    };
    let guard = match mutex.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let dev_weak = Arc::downgrade(device);
    guard
        .iter()
        .filter(|e| Weak::ptr_eq(&e.device, &dev_weak) && e.kernel.id().as_str() == name)
        .map(|e| Arc::clone(&e.kernel))
        .collect()
}

/// Compile (or fetch from the per-device cache) a `PACKED_SB = true` fallback kernel (`L180.A`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] if `dtype` is not `F32`/`F16`, or [`Error::Compute`] if compilation fails.
pub fn get_or_compile_packed_qgemv_fallback(
    device: &Arc<dyn ComputeDevice>,
    dtype: DType,
    group_size: u32,
    kind: PackedFallbackKind,
) -> Result<Arc<dyn ComputeKernel>> {
    let scalar = match dtype {
        DType::F32 => crate::shader::Scalar::F32,
        DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::InvalidDType(format!(
                "packed qgemv fallback supports f32/f16, got {other}"
            )));
        }
    };
    let gs = if group_size == 0 {
        DEFAULT_GROUP_SIZE
    } else {
        group_size
    };
    let words_per_group = gs.div_euclid(NIBBLES_PER_WORD).max(1);
    let mut guard = PACKED_FB_CACHE
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .map_err(|e| Error::Compute(format!("packed qgemv fallback cache lock: {e}")))?;
    guard.retain(|e| e.device.strong_count() > 0);
    let dev_weak = Arc::downgrade(device);
    if let Some(hit) = guard.iter().find(|e| {
        Weak::ptr_eq(&e.device, &dev_weak)
            && e.dtype == dtype
            && e.group_size == gs
            && e.kind == kind
    }) {
        return Ok(Arc::clone(&hit.kernel));
    }

    let lora_rank = u32::try_from(DEFAULT_FUSED_LORA_RANK)
        .map_err(|e| Error::Compute(format!("DEFAULT_FUSED_LORA_RANK overflow: {e}")))?;
    let (id, entry, tpl) = match kind {
        PackedFallbackKind::Qmv => (
            ID_QMV_4BIT_PACKED_FB,
            QMV_ENTRY,
            crate::shader::qmv::Params::builder()
                .scalar(scalar)
                .workgroup_size(FB_WORKGROUP_SIZE)
                .nibbles_per_word(NIBBLES_PER_WORD)
                .quant_group_size(gs)
                .words_per_group(words_per_group)
                .subgroup(false)
                .with_bias(false)
                .enable_lora_epilogue(false)
                .lora_rank(lora_rank)
                .use_q8_1_activation(false)
                .has_packed_dot4(false)
                .use_texel_buffer(false)
                .packed_sb(true)
                .build()
                .template(),
        ),
        PackedFallbackKind::QmvLora => (
            ID_QMV_LORA_EPILOGUE_PACKED_FB,
            QMV_ENTRY,
            crate::shader::qmv::Params::builder()
                .scalar(scalar)
                .workgroup_size(FB_WORKGROUP_SIZE)
                .nibbles_per_word(NIBBLES_PER_WORD)
                .quant_group_size(gs)
                .words_per_group(words_per_group)
                .subgroup(false)
                .with_bias(false)
                .enable_lora_epilogue(true)
                .lora_rank(lora_rank)
                .use_q8_1_activation(false)
                .has_packed_dot4(false)
                .use_texel_buffer(false)
                .packed_sb(true)
                .build()
                .template(),
        ),
        PackedFallbackKind::RmsnormQmv => (
            ID_RMSNORM_QMV_PACKED_FB,
            RMSNORM_QMV_ENTRY,
            crate::shader::rmsnorm_qmv::Params::builder()
                .scalar(scalar)
                .workgroup_size(FB_WORKGROUP_SIZE)
                .nibbles_per_word(NIBBLES_PER_WORD)
                .quant_group_size(gs)
                .words_per_group(words_per_group)
                .subgroup(false)
                .enable_lora_epilogue(false)
                .lora_rank(lora_rank)
                .packed_sb(true)
                .build()
                .template(),
        ),
        PackedFallbackKind::GatherQmv => (
            ID_GATHER_QMV_4BIT_PACKED_FB,
            GATHER_QMV_ENTRY,
            crate::shader::gather_qmv::Params::builder()
                .scalar(scalar)
                .nibbles_per_word(NIBBLES_PER_WORD)
                .workgroup_size(FB_WORKGROUP_SIZE)
                .quant_group_size(gs)
                .words_per_group(words_per_group)
                .subgroup(false)
                .packed_sb(true)
                .build()
                .template(),
        ),
        PackedFallbackKind::SwigluDownProj
        | PackedFallbackKind::SwigluDownProjClamped
        | PackedFallbackKind::SwigluDownProjSeparateClamped => {
            let packed_sb = !matches!(kind, PackedFallbackKind::SwigluDownProjSeparateClamped);
            let clamp_swiglu = !matches!(kind, PackedFallbackKind::SwigluDownProj);
            (
                ID_SWIGLU_DOWN_PROJ_PACKED_FB,
                SWIGLU_DOWN_ENTRY,
                crate::shader::swiglu_down_proj::Params::builder()
                    .scalar(scalar)
                    .quant_group_size(gs)
                    .nibbles_per_word(NIBBLES_PER_WORD)
                    .workgroup_size(FB_WORKGROUP_SIZE)
                    .subgroup(false)
                    .words_per_group(words_per_group)
                    .packed_sb(packed_sb)
                    .clamp_swiglu(clamp_swiglu)
                    .build()
                    .template(),
            )
        }
    };

    let spec = resolve_kernel_spec(device.as_ref(), id, entry, Some(&tpl), None);
    let compiled = device
        .compile(&spec)
        .map_err(|e| match crate::kernels::device_error(&e) {
            Error::Compute(reason) => Error::Compute(format!("compile {}: {reason}", id.as_str())),
            other => other,
        })?;
    guard.push(CachedPackedFb {
        device: dev_weak,
        dtype,
        group_size: gs,
        kind,
        kernel: Arc::clone(&compiled),
    });
    drop(guard);
    Ok(compiled)
}
