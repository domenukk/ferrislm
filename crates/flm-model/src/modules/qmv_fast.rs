//! Fast-path 4-bit GEMV (`qmv_4bit`) and fused `RMSNorm + QMV` (`rmsnorm_qmv`) GPU kernels.
//!
//! Specialised for single-token `DType::F32` decode with `QUANT_GROUP_SIZE == 64` and 32-wide or
//! 16-wide subgroups (`qmv_packed.tmpl.wgsl` and `rmsnorm_qmv_packed.tmpl.wgsl`).
//!
//! Combines two memory-hierarchy wins without altering `0`-ULP `bf16` group scale/bias math:
//! 1. Lossless `bf16x2` packed `(scale, bias)` `u32` loads (`-50%` scale/bias DRAM traffic).
//! 2. Direct `vec4<f32>` activation loads (the activation vector stays L1-resident, so no
//!    shared-memory staging or extra barriers) with pure subgroup reductions over `1`, `2`, or `4`
//!    rows per warp/cluster (`4`, `8`, or `16` rows per workgroup) to keep register pressure low
//!    and occupancy high.

use std::sync::Arc;

use flm_ops::{
    embedded_spirv::resolve_kernel_spec,
    kernels::{
        gemv_lora::{DEFAULT_FUSED_LORA_RANK, ID_QMV_LORA_EPILOGUE, QmvLoraEpilogueParams},
        qgemm::{
            ID_QMV_4BIT, ID_RMSNORM_QMV, PackedFallbackKind, QMV_OUT_FEATURES_MASK, QmvParams,
            RmsnormQmvParams, get_or_compile_packed_qgemv_fallback,
        },
    },
    shader::{qmv_packed, qmv_packed_lora, rmsnorm_qmv_packed},
};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, PerDevice,
};

use crate::modules::{
    ComputeResultExt, QuantProjBindings,
    device_kernel_cache::{CachedKernel, WeakKernelBundle, get_or_compile_per_device},
};

const QMV_FAST_WG_SIZE: u32 = 128;
const QMV_FALLBACK_GROUP_SIZE: u32 = 64;
const QMV_PACKED_BINDINGS: u32 = 4;
const RMSNORM_QMV_PACKED_BINDINGS: u32 = 5;
const QMV_PACKED_LORA_BINDINGS: u32 = 6;
const MAX_WGS_PER_AXIS: u32 = 65_535;
const QMV_PACKED_ENTRY: &str = "qmv_packed_kernel";
const QMV_PACKED_LORA_ENTRY: &str = "qmv_packed_lora_kernel";
const RMSNORM_QMV_PACKED_ENTRY: &str = "rmsnorm_qmv_packed_kernel";
/// Largest `in_features` whose per-lane activation words (at most four) fit the register cache.
const REG_CACHE_MAX_IN_FEATURES: u32 = 1024;
/// Output rows at or above which each warp/cluster computes two rows instead of one.
const TWO_ROWS_PER_WARP_MIN_OUT: u32 = 896;
/// Output rows at or above which each warp/cluster computes four rows (`16` rows per workgroup).
const FOUR_ROWS_PER_WARP_MIN_OUT: u32 = 4096;

#[derive(Clone)]
struct FastQmvKernels {
    qmv_reg1024: Arc<dyn ComputeKernel>,
    qmv_direct: Arc<dyn ComputeKernel>,
    qmv_lora_reg1024: Arc<dyn ComputeKernel>,
    qmv_lora_direct: Arc<dyn ComputeKernel>,
    rmsnorm_qmv_reg1024: Arc<dyn ComputeKernel>,
    rmsnorm_qmv_direct: Arc<dyn ComputeKernel>,
}

#[derive(Clone)]
struct WeakFastQmvKernels {
    qmv_reg1024: CachedKernel,
    qmv_direct: CachedKernel,
    qmv_lora_reg1024: CachedKernel,
    qmv_lora_direct: CachedKernel,
    rmsnorm_qmv_reg1024: CachedKernel,
    rmsnorm_qmv_direct: CachedKernel,
}

impl WeakKernelBundle for WeakFastQmvKernels {
    type Strong = FastQmvKernels;

    fn downgrade_from(strong: &Self::Strong) -> Self {
        Self {
            qmv_reg1024: CachedKernel::from_arc(&strong.qmv_reg1024),
            qmv_direct: CachedKernel::from_arc(&strong.qmv_direct),
            qmv_lora_reg1024: CachedKernel::from_arc(&strong.qmv_lora_reg1024),
            qmv_lora_direct: CachedKernel::from_arc(&strong.qmv_lora_direct),
            rmsnorm_qmv_reg1024: CachedKernel::from_arc(&strong.rmsnorm_qmv_reg1024),
            rmsnorm_qmv_direct: CachedKernel::from_arc(&strong.rmsnorm_qmv_direct),
        }
    }

    fn upgrade(&self) -> Option<Self::Strong> {
        Some(FastQmvKernels {
            qmv_reg1024: self.qmv_reg1024.upgrade()?,
            qmv_direct: self.qmv_direct.upgrade()?,
            qmv_lora_reg1024: self.qmv_lora_reg1024.upgrade()?,
            qmv_lora_direct: self.qmv_lora_direct.upgrade()?,
            rmsnorm_qmv_reg1024: self.rmsnorm_qmv_reg1024.upgrade()?,
            rmsnorm_qmv_direct: self.rmsnorm_qmv_direct.upgrade()?,
        })
    }
}

const fn rows_per_wg(out_feat: u32) -> u32 {
    if out_feat >= FOUR_ROWS_PER_WARP_MIN_OUT {
        16
    } else if out_feat >= TWO_ROWS_PER_WARP_MIN_OUT {
        8
    } else {
        4
    }
}

pub(crate) const fn fast_qmv_grid(out_feat: u32) -> Dispatch {
    let total_wgs = out_feat.div_ceil(rows_per_wg(out_feat));
    if total_wgs <= MAX_WGS_PER_AXIS {
        Dispatch::xy(total_wgs, 1)
    } else {
        Dispatch::xy(MAX_WGS_PER_AXIS, total_wgs.div_ceil(MAX_WGS_PER_AXIS))
    }
}

pub(crate) fn compile_qmv_packed_variant(
    device: &Arc<dyn ComputeDevice>,
    workgroup_size: u32,
    sg16: bool,
    reg_cache: bool,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let tpl = qmv_packed::Params::builder()
        .scalar(qmv_packed::Scalar::F32)
        .workgroup_size(workgroup_size)
        .sg16(sg16)
        .reg_cache(reg_cache)
        .build()
        .template();
    let spec = resolve_kernel_spec(
        device.as_ref(),
        ID_QMV_4BIT,
        QMV_PACKED_ENTRY,
        Some(&tpl),
        None,
    );
    device
        .compile(&spec)
        .map_err(|e| flm_common::Error::Compute(format!("compile qmv_packed: {e}")))
}

pub(crate) fn compile_qmv_packed_lora_variant(
    device: &Arc<dyn ComputeDevice>,
    workgroup_size: u32,
    sg16: bool,
    reg_cache: bool,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let lora_rank = u32::try_from(DEFAULT_FUSED_LORA_RANK)
        .map_err(|e| flm_common::Error::Config(format!("DEFAULT_FUSED_LORA_RANK overflow: {e}")))?;
    let tpl = qmv_packed_lora::Params::builder()
        .scalar(qmv_packed_lora::Scalar::F32)
        .workgroup_size(workgroup_size)
        .sg16(sg16)
        .reg_cache(reg_cache)
        .lora_rank(lora_rank)
        .build()
        .template();
    let spec = resolve_kernel_spec(
        device.as_ref(),
        ID_QMV_LORA_EPILOGUE,
        QMV_PACKED_LORA_ENTRY,
        Some(&tpl),
        None,
    );
    device
        .compile(&spec)
        .map_err(|e| flm_common::Error::Compute(format!("compile qmv_packed_lora: {e}")))
}

pub(crate) fn compile_rmsnorm_qmv_packed_variant(
    device: &Arc<dyn ComputeDevice>,
    workgroup_size: u32,
    sg16: bool,
    reg_cache: bool,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let tpl = rmsnorm_qmv_packed::Params::builder()
        .scalar(rmsnorm_qmv_packed::Scalar::F32)
        .workgroup_size(workgroup_size)
        .sg16(sg16)
        .reg_cache(reg_cache)
        .build()
        .template();
    let spec = resolve_kernel_spec(
        device.as_ref(),
        ID_RMSNORM_QMV,
        RMSNORM_QMV_PACKED_ENTRY,
        Some(&tpl),
        None,
    );
    device
        .compile(&spec)
        .map_err(|e| flm_common::Error::Compute(format!("compile rmsnorm_qmv_packed: {e}")))
}

const KNOWN_SUBGROUP_SIZE_16: u32 = 16;
const KNOWN_SUBGROUP_SIZE_32: u32 = 32;
const KNOWN_SUBGROUP_SIZE_64: u32 = 64;

/// Resolves the guaranteed minimum subgroup width for `caps` by delegating to
/// [`gpu_compute::DeviceCaps::effective_subgroup_size`] (`L188.E`, `L195.A`, `L196.A`).
#[must_use]
pub const fn effective_known_subgroup_size(caps: &gpu_compute::DeviceCaps) -> u32 {
    caps.effective_subgroup_size()
}

/// Whether `caps` guarantees every runtime subgroup is at least 32 lanes wide (Wave32 or Wave64),
/// matching `qmv_packed_core.tmpl.wgsl`'s 32-lane butterfly reduction (`L188.E`, `L195.A`).
const fn device_supports_sg32_fast_qmv(caps: &gpu_compute::DeviceCaps) -> bool {
    let sg = effective_known_subgroup_size(caps);
    let width_ok = sg == KNOWN_SUBGROUP_SIZE_32 || sg == KNOWN_SUBGROUP_SIZE_64;
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && width_ok
        && caps.max_workgroup_invocations >= QMV_FAST_WG_SIZE
}

/// Pre-compiles the vectorized `qmv_4bit` and `rmsnorm_qmv` `f32` fast-path kernels on `device`.
pub fn prewarm_qmv_fast_kernels(device: &Arc<dyn ComputeDevice>) {
    let caps = device.caps();
    if caps.max_bindings_per_dispatch < RMSNORM_QMV_PACKED_BINDINGS
        || super::linear::is_cpu_reference_device(device.as_ref())
    {
        return;
    }
    if flm_ops::metal_decode::supports_metal_decode_msl(device.as_ref()) {
        for kind in [
            flm_ops::metal_decode::MetalQmvKind::Qmv {
                shape: flm_ops::metal_decode::MetalQmvShape::Narrow,
            },
            flm_ops::metal_decode::MetalQmvKind::Qmv {
                shape: flm_ops::metal_decode::MetalQmvShape::MidWide,
            },
            flm_ops::metal_decode::MetalQmvKind::Qmv {
                shape: flm_ops::metal_decode::MetalQmvShape::VocabWide,
            },
            flm_ops::metal_decode::MetalQmvKind::RmsnormQmv {
                shape: flm_ops::metal_decode::MetalQmvShape::Narrow,
            },
            flm_ops::metal_decode::MetalQmvKind::RmsnormQmv {
                shape: flm_ops::metal_decode::MetalQmvShape::MidWide,
            },
            flm_ops::metal_decode::MetalQmvKind::QmvLora {
                shape: flm_ops::metal_decode::MetalQmvShape::Narrow,
            },
            flm_ops::metal_decode::MetalQmvKind::QmvLora {
                shape: flm_ops::metal_decode::MetalQmvShape::MidWide,
            },
        ] {
            if let Err(err) = flm_ops::metal_decode::get_or_compile_metal_qmv_kernel(device, kind) {
                tracing::warn!(error = %err, ?kind, "failed to prewarm Metal MSL QMV kernel");
            }
        }
    }
    let sg = effective_known_subgroup_size(caps);
    if super::qmv_fast_sg16::device_supports_sg16_rows(caps)
        && (sg == KNOWN_SUBGROUP_SIZE_16 || super::qmv_fast_sg16::force_sg16_rows())
    {
        if let Err(err) = super::qmv_fast_sg16::get_or_compile_sg16_kernels(device) {
            tracing::warn!(error = %err, "failed to prewarm sg16 fast QMV kernels");
        }
    } else if device_supports_sg32_fast_qmv(caps) {
        if let Err(err) = get_or_compile_fast_qmv_kernels(device) {
            tracing::warn!(error = %err, "failed to prewarm fast QMV kernels");
        }
    } else {
        for kind in [PackedFallbackKind::Qmv, PackedFallbackKind::RmsnormQmv] {
            if let Err(err) = get_or_compile_packed_qgemv_fallback(
                device,
                flm_common::DType::F32,
                QMV_FALLBACK_GROUP_SIZE,
                kind,
            ) {
                tracing::warn!(error = %err, ?kind, "failed to prewarm packed QMV fallback kernel");
            }
        }
    }
}

fn get_or_compile_fast_qmv_kernels(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<FastQmvKernels> {
    static CACHE: PerDevice<WeakFastQmvKernels> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        let qmv_direct = compile_qmv_packed_variant(device, QMV_FAST_WG_SIZE, false, false)?;
        let qmv_lora_direct =
            compile_qmv_packed_lora_variant(device, QMV_FAST_WG_SIZE, false, false)?;
        let rmsnorm_qmv_direct =
            compile_rmsnorm_qmv_packed_variant(device, QMV_FAST_WG_SIZE, false, false)?;
        let qmv_reg1024 = compile_qmv_packed_variant(device, QMV_FAST_WG_SIZE, false, true)?;
        let qmv_lora_reg1024 =
            compile_qmv_packed_lora_variant(device, QMV_FAST_WG_SIZE, false, true)?;
        let rmsnorm_qmv_reg1024 =
            compile_rmsnorm_qmv_packed_variant(device, QMV_FAST_WG_SIZE, false, true)?;
        Ok(FastQmvKernels {
            qmv_reg1024,
            qmv_direct,
            qmv_lora_reg1024,
            qmv_lora_direct,
            rmsnorm_qmv_reg1024,
            rmsnorm_qmv_direct,
        })
    })
}

/// Which vectorized fast-path kernel family fits the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FastPath {
    /// One 32-lane subgroup per row cluster, 128-invocation workgroups.
    Sg32,
    /// One 16-lane cluster per row, 64-invocation workgroups ([`super::qmv_fast_sg16`]).
    Sg16,
}

fn kernel_f32_compatible(selected: &dyn ComputeKernel) -> bool {
    match selected.bindings().first().map(|b| b.ty.as_ref()) {
        Some(Some(ty)) => matches!(
            ty,
            gpu_compute::reflect::ReflectedType::Array { stride: 4, .. }
        ),
        // `ID_QMV_LORA_EPILOGUE` is compiled exclusively for `Scalar::F32` in `gemv_lora.rs`,
        // and `resolve_packed_sb` additionally verifies 4-byte `f32` input/output buffer sizes.
        Some(None) => {
            selected.id() == ID_QMV_LORA_EPILOGUE
                || !flm_ops::registry::KernelRegistry::f16_registry_available()
        }
        None => false,
    }
}

fn select_fast_path(
    cmd: &CommandStream,
    selected: &dyn ComputeKernel,
    expected_id: KernelId,
    min_bindings: u32,
) -> Option<FastPath> {
    let caps = cmd.device().caps();
    if selected.id() != expected_id
        || caps.max_bindings_per_dispatch < min_bindings
        || selected.as_any().is::<flm_ops::device::cpu::CpuKernel>()
        || super::linear::is_cpu_reference_device(cmd.device().as_ref())
    {
        return None;
    }
    if super::qmv_fast_sg16::sg16_rows_replace(cmd.device().as_ref(), selected) {
        return Some(FastPath::Sg16);
    }
    let [wg_x, ..] = selected.workgroup_size();
    let f32_match = wg_x == QMV_FAST_WG_SIZE || kernel_f32_compatible(selected);
    if f32_match && device_supports_sg32_fast_qmv(caps) {
        return Some(FastPath::Sg32);
    }
    None
}

fn resolve_packed_sb<'a>(
    cmd: &CommandStream,
    selected: &dyn ComputeKernel,
    expected_id: KernelId,
    min_bindings: u32,
    (out_feat, in_features): (u32, u32),
    (input, output): (&dyn Binding, &dyn Binding),
    quant: QuantProjBindings<'a>,
) -> Option<(&'a dyn Binding, FastPath)> {
    let packed_sb = quant.packed_sb()?;
    if crate::model::graph_weights::is_non_affine4_weight_buffer(quant.w_q) {
        return None;
    }
    if out_feat == 0 || in_features < 64 || !in_features.is_multiple_of(64) {
        return None;
    }
    let path = select_fast_path(cmd, selected, expected_id, min_bindings)?;
    let in_u64 = u64::from(in_features);
    let out_u64 = u64::from(out_feat);
    let groups_u64 = in_u64 >> 6;
    let expected_wq = out_u64.saturating_mul(in_u64) >> 1;
    let expected_sb = out_u64.saturating_mul(groups_u64).saturating_mul(4);
    if input.size_bytes() >= in_u64.saturating_mul(4)
        && output.size_bytes() >= out_u64.saturating_mul(4)
        && quant.w_q.size_bytes() == expected_wq
        && packed_sb.size_bytes() == expected_sb
    {
        Some((packed_sb, path))
    } else {
        None
    }
}

/// Which packed fast-path GEMV a single-token decode dispatch runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FastQmvOp {
    /// `qmv_4bit` (`qmv_packed.tmpl.wgsl`).
    Qmv,
    /// Fused `qmv_4bit` + `LoRA` epilogue (`qmv_packed_lora.tmpl.wgsl`).
    QmvLora,
    /// Fused `RMSNorm + QMV` (`rmsnorm_qmv_packed.tmpl.wgsl`).
    RmsnormQmv,
}

/// The single source of truth for which compiled variant serves (`op`, `in_features`).
fn pick_fast_kernel(
    device: &Arc<dyn ComputeDevice>,
    path: FastPath,
    op: FastQmvOp,
    in_features: u32,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    Ok(match path {
        FastPath::Sg16 => {
            let k = super::qmv_fast_sg16::get_or_compile_sg16_kernels(device)?;
            match op {
                FastQmvOp::Qmv => k.qmv,
                FastQmvOp::QmvLora => k.qmv_lora,
                FastQmvOp::RmsnormQmv => k.rmsnorm_qmv,
            }
        }
        FastPath::Sg32 => {
            let k = get_or_compile_fast_qmv_kernels(device)?;
            let reg_cache = in_features <= REG_CACHE_MAX_IN_FEATURES;
            match (op, reg_cache) {
                (FastQmvOp::Qmv, true) => k.qmv_reg1024,
                (FastQmvOp::Qmv, false) => k.qmv_direct,
                (FastQmvOp::QmvLora, true) => k.qmv_lora_reg1024,
                (FastQmvOp::QmvLora, false) => k.qmv_lora_direct,
                (FastQmvOp::RmsnormQmv, true) => k.rmsnorm_qmv_reg1024,
                (FastQmvOp::RmsnormQmv, false) => k.rmsnorm_qmv_direct,
            }
        }
    })
}

/// Resolves the exact fast-path kernel the decode recorder binds for a recorded `op` dispatch with
/// `in_features` on `device`.
///
/// Vulkan decode replay re-binds recorded dispatches through this so it can never pick a
/// different variant (register-cached vs direct, 16- vs 32-lane rows) than the recorder did.
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if the kernels fail to compile.
pub fn resolve_fast_qmv_kernel(
    device: &Arc<dyn ComputeDevice>,
    op: FastQmvOp,
    in_features: u32,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let caps = device.caps();
    let sg = effective_known_subgroup_size(caps);
    let path = if super::qmv_fast_sg16::device_supports_sg16_rows(caps)
        && (sg == KNOWN_SUBGROUP_SIZE_16 || super::qmv_fast_sg16::force_sg16_rows())
    {
        FastPath::Sg16
    } else {
        FastPath::Sg32
    };
    pick_fast_kernel(device, path, op, in_features)
}

/// Attempts to dispatch the vectorized `f32` `qmv_4bit` fast-path kernel.
pub(crate) fn try_record_qmv_fast(
    cmd: &mut CommandStream,
    selected: &dyn ComputeKernel,
    quant: QuantProjBindings<'_>,
    (input, output): (&dyn Binding, &dyn Binding),
    (out_features_raw, in_features): (u32, u32),
) -> flm_common::Result<bool> {
    let out_feat = out_features_raw & QMV_OUT_FEATURES_MASK;
    let Some((packed_sb, path)) = resolve_packed_sb(
        cmd,
        selected,
        ID_QMV_4BIT,
        QMV_PACKED_BINDINGS,
        (out_feat, in_features),
        (input, output),
        quant,
    ) else {
        return Ok(false);
    };

    let params = QmvParams {
        out_features: out_features_raw,
        in_features,
    };
    if path == FastPath::Sg32
        && flm_ops::metal_decode::supports_metal_decode_msl(cmd.device().as_ref())
    {
        let shape = flm_ops::metal_decode::metal_qmv_shape(out_feat);
        let kernel = flm_ops::metal_decode::get_or_compile_metal_qmv_kernel(
            cmd.device(),
            flm_ops::metal_decode::MetalQmvKind::Qmv { shape },
        )?;
        cmd.dispatch_with(
            kernel.as_ref(),
            flm_ops::metal_decode::metal_qmv_grid(out_feat, shape),
            &[input, quant.w_q, packed_sb, output],
            bytemuck::bytes_of(&params),
        )
        .compute()?;
        return Ok(true);
    }
    let kernel = pick_fast_kernel(cmd.device(), path, FastQmvOp::Qmv, in_features)?;
    cmd.dispatch_with(
        kernel.as_ref(),
        fast_qmv_grid(out_feat),
        &[input, quant.w_q, packed_sb, output],
        bytemuck::bytes_of(&params),
    )
    .compute()?;
    Ok(true)
}

/// Attempts to dispatch the vectorized `f32` `qmv_4bit` + `LoRA` epilogue fast-path kernel.
pub(crate) fn try_record_qmv_lora_fast(
    cmd: &mut CommandStream,
    selected: &dyn ComputeKernel,
    quant: QuantProjBindings<'_>,
    (input, output): (&dyn Binding, &dyn Binding),
    (lora_z, lora_b): (&dyn Binding, &dyn Binding),
    params: &QmvLoraEpilogueParams,
) -> flm_common::Result<bool> {
    let out_feat = params.out_features & QMV_OUT_FEATURES_MASK;
    let in_features = params.in_features;
    let rank_u64 = DEFAULT_FUSED_LORA_RANK as u64;
    let required_scratch_bytes = u64::from(params.lora_offset)
        .saturating_add(rank_u64)
        .saturating_mul(4);
    let required_up_bytes = u64::from(out_feat)
        .saturating_mul(rank_u64)
        .saturating_mul(4);
    if lora_z.size_bytes() < required_scratch_bytes || lora_b.size_bytes() < required_up_bytes {
        return Ok(false);
    }
    let Some((packed_sb, path)) = resolve_packed_sb(
        cmd,
        selected,
        ID_QMV_LORA_EPILOGUE,
        QMV_PACKED_LORA_BINDINGS,
        (out_feat, in_features),
        (input, output),
        quant,
    ) else {
        return Ok(false);
    };

    if path == FastPath::Sg32
        && flm_ops::metal_decode::supports_metal_decode_msl(cmd.device().as_ref())
    {
        let shape = flm_ops::metal_decode::metal_qmv_shape(out_feat);
        let kernel = flm_ops::metal_decode::get_or_compile_metal_qmv_kernel(
            cmd.device(),
            flm_ops::metal_decode::MetalQmvKind::QmvLora { shape },
        )?;
        cmd.dispatch_with(
            kernel.as_ref(),
            flm_ops::metal_decode::metal_qmv_grid(out_feat, shape),
            &[input, quant.w_q, packed_sb, output, lora_z, lora_b],
            bytemuck::bytes_of(params),
        )
        .compute()?;
        return Ok(true);
    }

    let kernel = pick_fast_kernel(cmd.device(), path, FastQmvOp::QmvLora, in_features)?;
    cmd.dispatch_with(
        kernel.as_ref(),
        fast_qmv_grid(out_feat),
        &[input, quant.w_q, packed_sb, output, lora_z, lora_b],
        bytemuck::bytes_of(params),
    )
    .compute()?;
    Ok(true)
}

/// Attempts to dispatch the vectorized `f32` fused `rmsnorm_qmv` fast-path kernel (without barrier).
pub(crate) fn try_record_rmsnorm_qmv_fast(
    cmd: &mut CommandStream,
    selected: &dyn ComputeKernel,
    quant: QuantProjBindings<'_>,
    (input, norm_weight, output): (&dyn Binding, &dyn Binding, &dyn Binding),
    (out_features_raw, in_features): (u32, u32),
    eps: f32,
) -> flm_common::Result<bool> {
    let out_feat = out_features_raw & QMV_OUT_FEATURES_MASK;
    if norm_weight.size_bytes() < u64::from(in_features).saturating_mul(4) {
        return Ok(false);
    }
    let Some((packed_sb, path)) = resolve_packed_sb(
        cmd,
        selected,
        ID_RMSNORM_QMV,
        RMSNORM_QMV_PACKED_BINDINGS,
        (out_feat, in_features),
        (input, output),
        quant,
    ) else {
        return Ok(false);
    };

    let params = RmsnormQmvParams {
        out_features: out_features_raw,
        in_features,
        eps,
    };
    if path == FastPath::Sg32
        && flm_ops::metal_decode::supports_metal_decode_msl(cmd.device().as_ref())
    {
        let shape = flm_ops::metal_decode::metal_qmv_shape(out_feat);
        let kernel = flm_ops::metal_decode::get_or_compile_metal_qmv_kernel(
            cmd.device(),
            flm_ops::metal_decode::MetalQmvKind::RmsnormQmv { shape },
        )?;
        cmd.dispatch_with(
            kernel.as_ref(),
            flm_ops::metal_decode::metal_qmv_grid(out_feat, shape),
            &[input, norm_weight, quant.w_q, packed_sb, output],
            bytemuck::bytes_of(&params),
        )
        .compute()?;
        return Ok(true);
    }
    let kernel = pick_fast_kernel(cmd.device(), path, FastQmvOp::RmsnormQmv, in_features)?;
    cmd.dispatch_with(
        kernel.as_ref(),
        fast_qmv_grid(out_feat),
        &[input, norm_weight, quant.w_q, packed_sb, output],
        bytemuck::bytes_of(&params),
    )
    .compute()?;
    Ok(true)
}
