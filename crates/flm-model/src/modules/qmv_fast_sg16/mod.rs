//! Multi-row cluster (`16`-lane and `32`-lane) variants of single-token 4-bit GEMV (`qmv_4bit`),
//! fused `RMSNorm + QMV` (`rmsnorm_qmv`), expert-gathered `gather_qmv_4bit`, fused `SwiGLU` expert
//! down-projection (`swiglu_down_proj`), and zero-ULP fused `moe_combine_residual` (`L172.D.1`),
//! compiled from `qmv_packed.tmpl.wgsl`, `rmsnorm_qmv_packed.tmpl.wgsl`, `gather_qmv_mr16.tmpl.wgsl`,
//! `swiglu_down_proj_mr16.tmpl.wgsl`, and `moe_combine_residual.tmpl.wgsl`.

use std::sync::{Arc, OnceLock};

use flm_ops::{
    embedded_spirv::resolve_kernel_spec,
    kernels::{
        moe::{ID_MOE_COMBINE_RESIDUAL, MOE_COMBINE_RESIDUAL_ENTRY, MOE_COMBINE_WORKGROUP_SIZE},
        qgemm::{ID_GATHER_QMV_4BIT_MR16, ID_SWIGLU_DOWN_PROJ_MR16},
    },
};
use gpu_compute::{ComputeDevice, ComputeKernel, Dispatch, PerDevice};

use super::{
    device_kernel_cache::{CachedKernel, WeakKernelBundle, get_or_compile_per_device},
    qmv_fast::{
        compile_qmv_packed_lora_variant, compile_qmv_packed_variant,
        compile_rmsnorm_qmv_packed_variant, effective_known_subgroup_size,
    },
};

/// Invocations per workgroup for 16-lane clusters: four 16-lane row clusters (`64`).
pub(crate) const QMV_SG16_WG_SIZE: u32 = 64;
/// Invocations per workgroup for 32-lane clusters: four 32-lane row clusters (`128`).
const QMV_SG32_MR_WG_SIZE: u32 = 128;
/// Lanes that cooperate on one output row on `SG16`.
const ROW_LANES: u32 = 16;
/// Lanes that cooperate on one output row on `SG32`.
const ROW_LANES_SG32: u32 = 32;
/// Lanes in a Wave64 subgroup (`64`), isolated into two 32-lane row clusters by butterfly reduction.
const ROW_LANES_SG64: u32 = 64;
/// Entry point of `gather_qmv_mr16.tmpl.wgsl`.
const GATHER_QMV_MR16_ENTRY: &str = "gather_qmv_4bit_mr16_kernel";
/// Entry point of `swiglu_down_proj_mr16.tmpl.wgsl`.
const SWIGLU_DOWN_PROJ_MR16_ENTRY: &str = "swiglu_down_proj_mr16_kernel";
/// Row clusters per `gather_qmv_mr16` / `swiglu_down_proj_mr16` workgroup.
pub(crate) const GATHER_MR16_ROWS_PER_WORKGROUP: u32 = 4;
/// 4-bit codes per packed `u32` word.
const GATHER_NIBBLES_PER_WORD: u32 = 8;
/// Affine quantisation group size the kernel is compiled for (`64`).
pub(crate) const GATHER_QUANT_GROUP_SIZE: u32 = 64;
/// Packed words per quantisation group (`GATHER_QUANT_GROUP_SIZE` codes, eight per word).
const GATHER_WORDS_PER_GROUP: u32 = 8;
/// Bits of `GatherQmvParams::top_k` above the slot count, set only for the plane-split
/// soft-miss encoding, which `gather_qmv_mr16` does not implement.
const GATHER_TOP_K_PLANE_SPLIT_MASK: u32 = !0xFF;

/// Environment variable that also routes 32-wide-subgroup devices through the 16-lane-row kernels,
/// so the Mali decode path can be checked end to end against the default path on a desktop GPU.
pub(crate) const ENV_FORCE_SG16_ROWS: &str = "FLM_FORCE_SG16_ROWS";

#[must_use]
pub(crate) fn force_sg16_rows() -> bool {
    static FORCED: OnceLock<bool> = OnceLock::new();
    *FORCED.get_or_init(|| std::env::var_os(ENV_FORCE_SG16_ROWS).is_some_and(|v| v == "1"))
}

/// Dispatch grid of `gather_qmv_mr16` / `swiglu_down_proj_mr16` for `rows` output rows over `slots` expert slots.
#[must_use]
pub(crate) const fn gather_mr16_grid(rows: u32, slots: u32) -> Dispatch {
    let r = rows & 0x7FFF_FFFF;
    let rows_per_wg = if r >= 512 {
        GATHER_MR16_ROWS_PER_WORKGROUP * 4
    } else {
        GATHER_MR16_ROWS_PER_WORKGROUP * 2
    };
    Dispatch::new(r.div_ceil(rows_per_wg), slots, 1)
}

/// Whether the 16-lane-row kernels should replace the registry kernel `selected` on `device`.
#[must_use]
pub(crate) fn sg16_rows_replace(device: &dyn ComputeDevice, selected: &dyn ComputeKernel) -> bool {
    let caps = device.caps();
    let sg = effective_known_subgroup_size(caps);
    (sg == ROW_LANES || force_sg16_rows())
        && device_supports_sg16_rows(caps)
        && is_gpu_f32_kernel(device, selected)
}

/// Whether either the 16-lane-row (`SG16`) or 32-lane-row (`SG32`) multi-row MoE cluster kernels
/// should replace `selected` (`gather_qmv_4bit` / `swiglu_down_proj`) on `device`.
#[must_use]
pub(crate) fn moe_row_cluster_replace(
    device: &dyn ComputeDevice,
    selected: &dyn ComputeKernel,
) -> bool {
    let caps = device.caps();
    let sg = effective_known_subgroup_size(caps);
    let supports_cluster = if (sg == ROW_LANES_SG32 || sg == ROW_LANES_SG64) && !force_sg16_rows() {
        device_supports_sg32_mr_rows(caps)
    } else if sg == ROW_LANES || force_sg16_rows() {
        device_supports_sg16_rows(caps)
    } else {
        false
    };
    supports_cluster && is_gpu_f32_kernel(device, selected)
}

fn is_gpu_f32_kernel(device: &dyn ComputeDevice, selected: &dyn ComputeKernel) -> bool {
    device
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_none()
        && !selected.as_any().is::<flm_ops::device::cpu::CpuKernel>()
        && kernel_reads_f32_input(selected)
}

fn kernel_reads_f32_input(selected: &dyn ComputeKernel) -> bool {
    match selected.bindings().first().map(|b| b.ty.as_ref()) {
        Some(Some(ty)) => matches!(
            ty,
            gpu_compute::reflect::ReflectedType::Array { stride: 4, .. }
        ),
        Some(None) => {
            selected.id() == flm_ops::kernels::gemv_lora::ID_QMV_LORA_EPILOGUE
                || !flm_ops::registry::KernelRegistry::f16_registry_available()
        }
        None => false,
    }
}

/// Whether a `gather_qmv` push-constant `top_k` word can use `gather_qmv_mr16`.
#[must_use]
pub(crate) const fn gather_top_k_supported(top_k: u32) -> bool {
    top_k & GATHER_TOP_K_PLANE_SPLIT_MASK == 0
}

/// Compiled 16-lane-row fast-path kernels for one device.
#[derive(Debug, Clone)]
pub(crate) struct FastQmvSg16Kernels {
    /// `qmv_4bit` with one 16-lane cluster per output row group (`qmv_packed.tmpl.wgsl`).
    pub(crate) qmv: Arc<dyn ComputeKernel>,
    /// `qmv_lora_epilogue` with one 16-lane cluster per output row group (`qmv_packed_lora.tmpl.wgsl`).
    pub(crate) qmv_lora: Arc<dyn ComputeKernel>,
    /// Fused `rmsnorm_qmv` with one 16-lane cluster per output row group (`rmsnorm_qmv_packed.tmpl.wgsl`).
    pub(crate) rmsnorm_qmv: Arc<dyn ComputeKernel>,
    /// Expert-gathered `gather_qmv_4bit` (`gather_qmv_mr16.tmpl.wgsl`, `ROW_LANES = 16`).
    pub(crate) gather_qmv: Arc<dyn ComputeKernel>,
    /// Fused SwiGLU + expert down-projection (`swiglu_down_proj_mr16.tmpl.wgsl`, `ROW_LANES = 16`).
    pub(crate) swiglu_down_proj: Arc<dyn ComputeKernel>,
}

/// Compiled multi-row MoE (`gather_qmv_mr16`, `swiglu_down_proj_mr16`) pair for either `ROW_LANES = 16` or `32`.
#[derive(Debug, Clone)]
pub struct FastMoeRowClusterKernels {
    /// Expert-gathered `gather_qmv_mr16` kernel.
    pub gather_qmv: Arc<dyn ComputeKernel>,
    /// Fused SwiGLU + expert `swiglu_down_proj_mr16` kernel.
    pub swiglu_down_proj: Arc<dyn ComputeKernel>,
}

/// Whether a device's subgroups can host the 16-lane row clusters.
#[must_use]
pub(crate) const fn device_supports_sg16_rows(caps: &gpu_compute::DeviceCaps) -> bool {
    let sg = effective_known_subgroup_size(caps);
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && sg >= ROW_LANES
        && sg.is_multiple_of(ROW_LANES)
        && caps.max_workgroup_invocations >= QMV_SG16_WG_SIZE
}

#[must_use]
const fn device_supports_sg32_mr_rows(caps: &gpu_compute::DeviceCaps) -> bool {
    let sg = effective_known_subgroup_size(caps);
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && (sg == ROW_LANES_SG32 || sg == ROW_LANES_SG64)
        && caps.max_workgroup_invocations >= QMV_SG32_MR_WG_SIZE
}

#[derive(Clone)]
struct WeakFastQmvSg16Kernels {
    qmv: CachedKernel,
    qmv_lora: CachedKernel,
    rmsnorm_qmv: CachedKernel,
    gather_qmv: CachedKernel,
    swiglu_down_proj: CachedKernel,
}

impl WeakKernelBundle for WeakFastQmvSg16Kernels {
    type Strong = FastQmvSg16Kernels;

    fn downgrade_from(strong: &Self::Strong) -> Self {
        Self {
            qmv: CachedKernel::from_arc(&strong.qmv),
            qmv_lora: CachedKernel::from_arc(&strong.qmv_lora),
            rmsnorm_qmv: CachedKernel::from_arc(&strong.rmsnorm_qmv),
            gather_qmv: CachedKernel::from_arc(&strong.gather_qmv),
            swiglu_down_proj: CachedKernel::from_arc(&strong.swiglu_down_proj),
        }
    }

    fn upgrade(&self) -> Option<Self::Strong> {
        Some(FastQmvSg16Kernels {
            qmv: self.qmv.upgrade()?,
            qmv_lora: self.qmv_lora.upgrade()?,
            rmsnorm_qmv: self.rmsnorm_qmv.upgrade()?,
            gather_qmv: self.gather_qmv.upgrade()?,
            swiglu_down_proj: self.swiglu_down_proj.upgrade()?,
        })
    }
}

#[derive(Clone)]
struct WeakFastMoeRowClusterKernels {
    gather_qmv: CachedKernel,
    swiglu_down_proj: CachedKernel,
}

impl WeakKernelBundle for WeakFastMoeRowClusterKernels {
    type Strong = FastMoeRowClusterKernels;

    fn downgrade_from(strong: &Self::Strong) -> Self {
        Self {
            gather_qmv: CachedKernel::from_arc(&strong.gather_qmv),
            swiglu_down_proj: CachedKernel::from_arc(&strong.swiglu_down_proj),
        }
    }

    fn upgrade(&self) -> Option<Self::Strong> {
        Some(FastMoeRowClusterKernels {
            gather_qmv: self.gather_qmv.upgrade()?,
            swiglu_down_proj: self.swiglu_down_proj.upgrade()?,
        })
    }
}

/// Compiles (once per device) the 16-lane-row `qmv_4bit`, `rmsnorm_qmv`, `gather_qmv_4bit` and
/// `swiglu_down_proj` decode kernels.
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if a kernel fails to compile.
pub(crate) fn get_or_compile_sg16_kernels(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<FastQmvSg16Kernels> {
    static CACHE: PerDevice<WeakFastQmvSg16Kernels> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || compile_sg16_kernels(device))
}

/// Compiles (once per `(device, row_lanes)`) the multi-row MoE `gather_qmv_mr16` and
/// `swiglu_down_proj_mr16` decode kernels (`ROW_LANES = 16` on `SG16`, `ROW_LANES = 32` on `SG32`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if a kernel fails to compile.
pub fn get_or_compile_moe_row_cluster_kernels(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<FastMoeRowClusterKernels> {
    static SG32_CACHE: PerDevice<WeakFastMoeRowClusterKernels> = PerDevice::new();

    let caps = device.caps();
    let sg = effective_known_subgroup_size(caps);
    let use_sg16 = sg == ROW_LANES || force_sg16_rows();
    if use_sg16 {
        let sg16 = get_or_compile_sg16_kernels(device)?;
        return Ok(FastMoeRowClusterKernels {
            gather_qmv: sg16.gather_qmv,
            swiglu_down_proj: sg16.swiglu_down_proj,
        });
    }

    get_or_compile_per_device(&SG32_CACHE, device, || {
        compile_moe_mr_pair(device.as_ref(), ROW_LANES_SG32)
    })
}

/// Compiles (once per `(device, row_lanes)`) the fused clamped-`SwiGLU` `swiglu_down_proj_mr16`
/// kernel (`CLAMP_SWIGLU = true`, `L201`).
///
/// # Errors
/// Returns [`flm_common::Error`] if compilation fails.
pub(crate) fn get_or_compile_clamped_swiglu_down_mr_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CLAMP_SG16: PerDevice<CachedKernel> = PerDevice::new();
    static CLAMP_SG32: PerDevice<CachedKernel> = PerDevice::new();
    let sg = effective_known_subgroup_size(device.caps());
    let use_sg16 = sg == ROW_LANES || force_sg16_rows();
    let (cache, row_lanes) = if use_sg16 {
        (&CLAMP_SG16, ROW_LANES)
    } else {
        (&CLAMP_SG32, ROW_LANES_SG32)
    };
    get_or_compile_per_device(cache, device, || {
        compile_swiglu_down_mr_kernel(device.as_ref(), row_lanes, true)
    })
}

/// Compiles (once per `(device, dtype)`) the zero-ULP fused `moe_combine_residual` epilogue kernel.
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if compilation fails.
pub fn get_or_compile_moe_combine_residual_kernel(
    device: &Arc<dyn ComputeDevice>,
    dtype: flm_common::DType,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE_F32: PerDevice<CachedKernel> = PerDevice::new();
    static CACHE_F16: PerDevice<CachedKernel> = PerDevice::new();
    let is_f16 = dtype == flm_common::DType::F16 && device.caps().supports_f16;
    let cache = if is_f16 { &CACHE_F16 } else { &CACHE_F32 };
    get_or_compile_per_device(cache, device, || {
        let scalar = if is_f16 {
            flm_ops::shader::moe_combine_residual::Scalar::F16
        } else {
            flm_ops::shader::moe_combine_residual::Scalar::F32
        };
        let tpl = flm_ops::shader::moe_combine_residual::Params::builder()
            .scalar(scalar)
            .workgroup_size(MOE_COMBINE_WORKGROUP_SIZE)
            .build()
            .template();
        let spec = resolve_kernel_spec(
            device.as_ref(),
            ID_MOE_COMBINE_RESIDUAL,
            MOE_COMBINE_RESIDUAL_ENTRY,
            Some(&tpl),
            None,
        );
        device
            .compile(&spec)
            .map_err(|e| flm_common::Error::Compute(format!("compile moe_combine_residual: {e}")))
    })
}

fn compile_moe_mr_pair(
    device: &dyn ComputeDevice,
    row_lanes: u32,
) -> flm_common::Result<FastMoeRowClusterKernels> {
    let gather_tpl = flm_ops::shader::gather_qmv_mr16::Params::builder()
        .scalar(flm_ops::shader::gather_qmv_mr16::Scalar::F32)
        .nibbles_per_word(GATHER_NIBBLES_PER_WORD)
        .quant_group_size(GATHER_QUANT_GROUP_SIZE)
        .words_per_group(GATHER_WORDS_PER_GROUP)
        .row_lanes(row_lanes)
        .build()
        .template();
    let gather_spec = resolve_kernel_spec(
        device,
        ID_GATHER_QMV_4BIT_MR16,
        GATHER_QMV_MR16_ENTRY,
        Some(&gather_tpl),
        None,
    );
    let gather_qmv = device
        .compile(&gather_spec)
        .map_err(|e| flm_common::Error::Compute(format!("compile gather_qmv_mr16: {e}")))?;

    let swiglu_down_proj = compile_swiglu_down_mr_kernel(device, row_lanes, false)?;

    Ok(FastMoeRowClusterKernels {
        gather_qmv,
        swiglu_down_proj,
    })
}

fn compile_swiglu_down_mr_kernel(
    device: &dyn ComputeDevice,
    row_lanes: u32,
    clamp_swiglu: bool,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let swiglu_tpl = flm_ops::shader::swiglu_down_proj_mr16::Params::builder()
        .scalar(flm_ops::shader::swiglu_down_proj_mr16::Scalar::F32)
        .quant_group_size(GATHER_QUANT_GROUP_SIZE)
        .nibbles_per_word(GATHER_NIBBLES_PER_WORD)
        .words_per_group(GATHER_WORDS_PER_GROUP)
        .row_lanes(row_lanes)
        .clamp_swiglu(clamp_swiglu)
        .build()
        .template();
    let swiglu_spec = resolve_kernel_spec(
        device,
        ID_SWIGLU_DOWN_PROJ_MR16,
        SWIGLU_DOWN_PROJ_MR16_ENTRY,
        Some(&swiglu_tpl),
        None,
    );
    device.compile(&swiglu_spec).map_err(|e| {
        if matches!(e, gpu_compute::error::DeviceError::DeviceLost { .. }) {
            flm_common::Error::DeviceLost(e.to_string())
        } else {
            flm_common::Error::Compute(format!("compile swiglu_down_proj_mr16: {e}"))
        }
    })
}

fn compile_sg16_kernels(device: &Arc<dyn ComputeDevice>) -> flm_common::Result<FastQmvSg16Kernels> {
    let qmv = compile_qmv_packed_variant(device, QMV_SG16_WG_SIZE, true, false)?;
    let qmv_lora = compile_qmv_packed_lora_variant(device, QMV_SG16_WG_SIZE, true, false)?;
    let rmsnorm_qmv = compile_rmsnorm_qmv_packed_variant(device, QMV_SG16_WG_SIZE, true, false)?;
    let mr = compile_moe_mr_pair(device.as_ref(), ROW_LANES)?;
    let compiled = FastQmvSg16Kernels {
        qmv,
        qmv_lora,
        rmsnorm_qmv,
        gather_qmv: mr.gather_qmv,
        swiglu_down_proj: mr.swiglu_down_proj,
    };
    tracing::info!(
        subgroup_size = device.caps().subgroup.subgroup_size,
        "Compiled 16-lane-row qmv / rmsnorm_qmv / gather_qmv / swiglu_down_proj decode kernels"
    );
    Ok(compiled)
}

#[cfg(test)]
mod tests;
