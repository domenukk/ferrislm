//! Cached `Affine8` GPU kernel compilation (`qmv_affine8`, `dequant_affine8`,
//! `gather_qmv_affine8`, `swiglu_down_proj_affine8`) and ABA-safe buffer scheme registry (`L172.C.1`).

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::DType;
use flm_ops::{
    kernels::{
        affine8::{
            AFFINE8_DEQUANT_WORKGROUP_SIZE, DEQUANT_AFFINE8_ENTRY, GEMM_AFFINE8_TILED_ENTRY,
            GEMM_AFFINE8_TILED_M16_ENTRY, ID_DEQUANT_AFFINE8, ID_GEMM_AFFINE8_TILED,
            ID_GEMM_AFFINE8_TILED_M16, ID_QMV_AFFINE8, ID_QMV_AFFINE8_FAST, QMV_AFFINE8_ENTRY,
            QMV_AFFINE8_FAST_ENTRY, qmv_affine8_fast_dispatch, qmv_affine8_workgroups_x,
        },
        gemm::{GEMM_TILE_M, GEMM_TILE_N},
    },
    shader,
};
use gpu_compute::{
    Binding, ComputeDevice, ComputeKernel, DeviceBuffer, Dispatch, KernelId, TypedBuffer,
};

const MIN_QMV_WORKGROUP_SIZE: u32 = 16;
const MAX_QMV_WORKGROUP_SIZE: u32 = 64;
const FAST_SG16_WG_X: u32 = 64;
const FAST_SG32_WG_X: u32 = 128;
const SG_WIDTH_16: u32 = 16;
const SG_WIDTH_32: u32 = 32;
const SG_WIDTH_64: u32 = 64;
const MOE_AFFINE8_ROWS_PER_WG: u32 = 8;
const MAX_GRID_DIM_X: u32 = 65_535;
const BYTES_PER_WORD_U32: u32 = 4;
const AFFINE8_GEMM_TEMPLATE_TILE_K: u32 = 64;
const ID_GATHER_QMV_AFFINE8: KernelId = KernelId::new("gather_qmv_affine8");
const ID_SWIGLU_DOWN_AFFINE8: KernelId = KernelId::new("swiglu_down_proj_affine8");
const ENTRY_GATHER_QMV_AFFINE8: &str = "gather_qmv_affine8_kernel";
const ENTRY_SWIGLU_DOWN_AFFINE8: &str = "swiglu_down_proj_affine8_kernel";
const ERR_UNSUPPORTED_DTYPE: &str = "Affine8 GPU kernels support only F32 and F16 dtypes, got";
const ERR_GROUP_SIZE_U32: &str = "Affine8 group_size exceeds u32::MAX";
const ERR_COMPILE_FAILED: &str = "Affine8 GPU kernel compilation failed";

fn map_compile_err(err: &gpu_compute::error::DeviceError) -> flm_common::Error {
    if matches!(*err, gpu_compute::error::DeviceError::DeviceLost { .. }) {
        flm_common::Error::DeviceLost(err.to_string())
    } else {
        flm_common::Error::Compute(format!("{ERR_COMPILE_FAILED}: {err}"))
    }
}

/// Selects `Some(sg16)` when `device` supports the zero-barrier multi-row subgroup `Affine8` fast
/// path (`sg_size` in `{16, 32, 64}` with subgroup shuffle and arithmetic).
#[must_use]
pub fn affine8_fast_subgroup_mode(device: &dyn ComputeDevice) -> Option<bool> {
    if device
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_some()
    {
        return None;
    }
    let caps = device.caps();
    if !caps.subgroup.supports_basic || !caps.subgroup.supports_arithmetic {
        return None;
    }
    let sg = crate::modules::qmv_fast::effective_known_subgroup_size(caps);
    if (sg == SG_WIDTH_16
        || (crate::modules::qmv_fast_sg16::force_sg16_rows()
            && (sg == SG_WIDTH_32 || sg == SG_WIDTH_64)))
        && caps.max_workgroup_invocations >= FAST_SG16_WG_X
    {
        Some(true)
    } else if (sg == SG_WIDTH_32 || sg == SG_WIDTH_64)
        && caps.max_workgroup_invocations >= FAST_SG32_WG_X
    {
        Some(false)
    } else {
        None
    }
}

struct Affine8BindingRecord {
    offset_bytes: u64,
    size_bytes: u64,
    dev_buf: Weak<dyn DeviceBuffer>,
    group_size: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Affine8PipelineKind {
    Qmv(DType),
    QmvFast { sg16: bool },
    Dequant(DType),
    GemmTiled { dtype: DType, m16: bool },
    GatherQmv,
    SwigluDown { clamp_swiglu: bool },
}

struct CachedAffine8Kernel {
    device: Weak<dyn ComputeDevice>,
    group_size: usize,
    kind: Affine8PipelineKind,
    kernel: Weak<dyn ComputeKernel>,
}

fn lock_binding_registry() -> std::sync::MutexGuard<'static, Vec<Affine8BindingRecord>> {
    static REGISTRY: OnceLock<Mutex<Vec<Affine8BindingRecord>>> = OnceLock::new();
    match REGISTRY.get_or_init(|| Mutex::new(Vec::new())).lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn lock_device_registry() -> std::sync::MutexGuard<'static, Vec<Weak<dyn ComputeDevice>>> {
    static DEVICES: OnceLock<Mutex<Vec<Weak<dyn ComputeDevice>>>> = OnceLock::new();
    match DEVICES.get_or_init(|| Mutex::new(Vec::new())).lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn lock_kernel_cache() -> std::sync::MutexGuard<'static, Vec<CachedAffine8Kernel>> {
    static KERNELS: OnceLock<Mutex<Vec<CachedAffine8Kernel>>> = OnceLock::new();
    match KERNELS.get_or_init(|| Mutex::new(Vec::new())).lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Registers an [`Arc<dyn ComputeDevice>`] as a Weak handle so [`CachedAffine8Kernel`] and
/// [`super::DeviceQuantWeights::upload`] identify live devices via [`Weak::ptr_eq`] with zero
/// raw-pointer ABA risk and automatic dead-entry pruning (`L172.C.1`).
pub(crate) fn register_affine8_compute_device(dev: &Arc<dyn ComputeDevice>) {
    let weak = Arc::downgrade(dev);
    let mut guard = lock_device_registry();
    guard.retain(|entry| entry.strong_count() > 0);
    if !guard.iter().any(|entry| Weak::ptr_eq(entry, &weak)) {
        guard.push(weak);
    }
}

/// Resolves a live `&dyn ComputeDevice` borrow to its registered [`Weak<dyn ComputeDevice>`] by
/// upgrading live candidates (`ABA`-impossible because both `live` and `device` coexist live).
#[must_use]
pub(crate) fn resolve_live_device_weak(
    device: &dyn ComputeDevice,
) -> Option<Weak<dyn ComputeDevice>> {
    let mut guard = lock_device_registry();
    guard.retain(|entry| entry.strong_count() > 0);
    guard
        .iter()
        .find(|entry| {
            entry
                .upgrade()
                .is_some_and(|live| core::ptr::addr_eq(Arc::as_ptr(&live), device))
        })
        .cloned()
}

/// Registers a `TypedBuffer<u32>` holding 8-bit `Affine8` weights with its `group_size`.
///
/// Keyed by [`Weak<dyn DeviceBuffer>`] alongside `(offset_bytes, size_bytes)` via [`Weak::ptr_eq`]
/// so recycled heap addresses after drop can never alias (`L172.C.1`).
pub(crate) fn register_affine8_typed_buffer(buf: &TypedBuffer<u32>, group_size: usize) {
    let weak_buf = Arc::downgrade(buf.device_buffer());
    let offset_bytes = buf.offset_bytes();
    let size_bytes = buf.size_bytes();
    let mut guard = lock_binding_registry();
    guard.retain(|rec| {
        rec.dev_buf.strong_count() > 0
            && !(Weak::ptr_eq(&rec.dev_buf, &weak_buf)
                && rec.offset_bytes == offset_bytes
                && rec.size_bytes == size_bytes)
    });
    guard.push(Affine8BindingRecord {
        offset_bytes,
        size_bytes,
        dev_buf: weak_buf,
        group_size,
    });
}

/// Looks up `Some(group_size)` if `binding` refers to a registered `Affine8` weight buffer (or sub-slice).
#[must_use]
pub fn lookup_affine8_buffer_group_size(binding: &dyn Binding) -> Option<usize> {
    let offset_bytes = binding.offset_bytes();
    let size_bytes = binding.size_bytes();
    let mut guard = lock_binding_registry();
    guard.retain(|rec| rec.dev_buf.strong_count() > 0);
    guard
        .iter()
        .find(|rec| {
            rec.dev_buf
                .upgrade()
                .is_some_and(|live| core::ptr::addr_eq(Arc::as_ptr(&live), binding.buffer()))
                && offset_bytes >= rec.offset_bytes
                && offset_bytes.saturating_add(size_bytes)
                    <= rec.offset_bytes.saturating_add(rec.size_bytes)
        })
        .map(|rec| rec.group_size)
}

fn scalar_for_dtype(dtype: DType) -> flm_common::Result<shader::Scalar> {
    match dtype {
        DType::F32 => Ok(shader::Scalar::F32),
        DType::F16 => Ok(shader::Scalar::F16),
        other => Err(flm_common::Error::InvalidDType(format!(
            "{ERR_UNSUPPORTED_DTYPE} {other}"
        ))),
    }
}

fn group_and_words_u32(group_size: usize) -> flm_common::Result<(u32, u32)> {
    let gs_u32 = u32::try_from(group_size)
        .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_GROUP_SIZE_U32}: {e}")))?;
    let wpg_u32 = gs_u32.div_euclid(BYTES_PER_WORD_U32).max(1);
    Ok((gs_u32, wpg_u32))
}

fn get_or_compile_cached(
    device: &dyn ComputeDevice,
    group_size: usize,
    kind: Affine8PipelineKind,
    compile_fn: impl FnOnce() -> flm_common::Result<Arc<dyn ComputeKernel>>,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let Some(dev_weak) = resolve_live_device_weak(device) else {
        return compile_fn();
    };
    {
        let mut guard = lock_kernel_cache();
        guard.retain(|c| c.device.strong_count() > 0 && c.kernel.strong_count() > 0);
        if let Some(hit) = guard
            .iter()
            .find(|c| {
                Weak::ptr_eq(&c.device, &dev_weak) && c.group_size == group_size && c.kind == kind
            })
            .and_then(|c| c.kernel.upgrade())
        {
            return Ok(hit);
        }
    }
    let compiled = compile_fn()?;
    let mut guard = lock_kernel_cache();
    guard.retain(|c| c.device.strong_count() > 0 && c.kernel.strong_count() > 0);
    if let Some(hit) = guard
        .iter()
        .find(|c| {
            Weak::ptr_eq(&c.device, &dev_weak) && c.group_size == group_size && c.kind == kind
        })
        .and_then(|c| c.kernel.upgrade())
    {
        return Ok(hit);
    }
    guard.push(CachedAffine8Kernel {
        device: dev_weak,
        group_size,
        kind,
        kernel: Arc::downgrade(&compiled),
    });
    drop(guard);
    Ok(compiled)
}

/// Retrieves or compiles a `qmv_affine8` kernel specialized to `group_size` (`{4, 8, 16, 32, 64}`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `dtype` is unsupported or shader compilation fails.
pub fn get_or_compile_qmv_affine8_kernel(
    device: &dyn ComputeDevice,
    dtype: DType,
    group_size: usize,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_cached(device, group_size, Affine8PipelineKind::Qmv(dtype), || {
        let scalar = scalar_for_dtype(dtype)?;
        let (gs_u32, wpg_u32) = group_and_words_u32(group_size)?;
        let eff_sg = device.caps().effective_subgroup_size();
        let sg_size = if eff_sg >= MIN_QMV_WORKGROUP_SIZE {
            eff_sg.clamp(MIN_QMV_WORKGROUP_SIZE, MAX_QMV_WORKGROUP_SIZE)
        } else {
            MAX_QMV_WORKGROUP_SIZE
        };
        let subgroup =
            device.caps().subgroup.supports_basic && device.caps().subgroup.supports_arithmetic;
        let tpl = shader::qmv_affine8::Params::builder()
            .scalar(scalar)
            .workgroup_size(sg_size)
            .bytes_per_word(BYTES_PER_WORD_U32)
            .quant_group_size(gs_u32)
            .words_per_group(wpg_u32)
            .subgroup(subgroup)
            .with_bias(false)
            .quantize(false)
            .dequant(false)
            .build()
            .template();
        let spec = flm_ops::embedded_spirv::resolve_kernel_spec(
            device,
            ID_QMV_AFFINE8,
            QMV_AFFINE8_ENTRY,
            Some(&tpl),
            None,
        );
        device.compile(&spec).map_err(|e| map_compile_err(&e))
    })
}

/// Retrieves or compiles the fastest supported 8-bit affine QMV kernel and its [`Dispatch`] grid.
///
/// Uses multi-row subgroup-tiled `qmv_affine8_fast` when supported for `DType::F32` and falls back
/// to [`get_or_compile_qmv_affine8_kernel`] otherwise.
///
/// # Errors
/// Returns [`flm_common::Error`] if `dtype` is unsupported or shader compilation fails.
pub fn get_or_compile_qmv_affine8_best(
    device: &dyn ComputeDevice,
    dtype: DType,
    group_size: usize,
    (out_features, in_features): (u32, u32),
) -> flm_common::Result<(Arc<dyn ComputeKernel>, Dispatch)> {
    if dtype == DType::F32
        && let Some(sg16) = affine8_fast_subgroup_mode(device)
    {
        let wg = if sg16 { FAST_SG16_WG_X } else { FAST_SG32_WG_X };
        let fast = get_or_compile_cached(
            device,
            group_size,
            Affine8PipelineKind::QmvFast { sg16 },
            || {
                let (gs_u32, wpg_u32) = group_and_words_u32(group_size)?;
                let tpl = shader::qmv_affine8_fast::Params::builder()
                    .workgroup_size(wg)
                    .sg16(sg16)
                    .quant_group_size(gs_u32)
                    .words_per_group(wpg_u32)
                    .build()
                    .template();
                let spec = flm_ops::embedded_spirv::resolve_kernel_spec(
                    device,
                    ID_QMV_AFFINE8_FAST,
                    QMV_AFFINE8_FAST_ENTRY,
                    Some(&tpl),
                    None,
                );
                device.compile(&spec).map_err(|e| map_compile_err(&e))
            },
        )?;
        let grid = qmv_affine8_fast_dispatch(fast.workgroup_size()[0], out_features);
        return Ok((fast, grid));
    }
    let fb = get_or_compile_qmv_affine8_kernel(device, dtype, group_size)?;
    let clean_out = out_features & 0x7FFF_FFFF;
    let wgs_x = qmv_affine8_workgroups_x(fb.workgroup_size()[0], clean_out, in_features);
    let grid = if wgs_x <= MAX_GRID_DIM_X {
        Dispatch::new(wgs_x, 1, 1)
    } else {
        Dispatch::new(MAX_GRID_DIM_X, wgs_x.div_ceil(MAX_GRID_DIM_X), 1)
    };
    Ok((fb, grid))
}

/// Computes the [`Dispatch`] grid for a kernel returned by [`get_or_compile_qmv_affine8_best`] or
/// [`get_or_compile_qmv_affine8_kernel`].
#[must_use]
pub fn affine8_qmv_dispatch_for_kernel(
    kernel: &dyn ComputeKernel,
    out_features: u32,
    in_features: u32,
) -> Dispatch {
    if kernel.id() == ID_QMV_AFFINE8_FAST {
        return qmv_affine8_fast_dispatch(kernel.workgroup_size()[0], out_features);
    }
    let clean_out = out_features & 0x7FFF_FFFF;
    let wgs_x = qmv_affine8_workgroups_x(kernel.workgroup_size()[0], clean_out, in_features);
    if wgs_x <= MAX_GRID_DIM_X {
        Dispatch::new(wgs_x, 1, 1)
    } else {
        Dispatch::new(MAX_GRID_DIM_X, wgs_x.div_ceil(MAX_GRID_DIM_X), 1)
    }
}

/// Retrieves or compiles a `dequant_affine8` kernel specialized to `group_size` (`{4, 8, 16, 32, 64}`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `dtype` is unsupported or shader compilation fails.
pub fn get_or_compile_dequant_affine8_kernel(
    device: &dyn ComputeDevice,
    dtype: DType,
    group_size: usize,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_cached(
        device,
        group_size,
        Affine8PipelineKind::Dequant(dtype),
        || {
            let scalar = scalar_for_dtype(dtype)?;
            let (gs_u32, wpg_u32) = group_and_words_u32(group_size)?;
            let tpl = shader::qmv_affine8::Params::builder()
                .scalar(scalar)
                .workgroup_size(AFFINE8_DEQUANT_WORKGROUP_SIZE)
                .bytes_per_word(BYTES_PER_WORD_U32)
                .quant_group_size(gs_u32)
                .words_per_group(wpg_u32)
                .subgroup(false)
                .with_bias(false)
                .quantize(false)
                .dequant(true)
                .build()
                .template();
            let spec = flm_ops::embedded_spirv::resolve_kernel_spec(
                device,
                ID_DEQUANT_AFFINE8,
                DEQUANT_AFFINE8_ENTRY,
                Some(&tpl),
                None,
            );
            device.compile(&spec).map_err(|e| map_compile_err(&e))
        },
    )
}

/// Retrieves or compiles a zero-scratch register-blocked `Affine8` GEMM kernel (`16 x 64` when
/// `m16` is `true`, `32 x 64` otherwise) specialized to `group_size` (`{4, 8, 16, 32, 64}`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `dtype` is unsupported or shader compilation fails.
pub fn get_or_compile_gemm_affine8_tiled_kernel(
    device: &dyn ComputeDevice,
    dtype: DType,
    group_size: usize,
    m16: bool,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_cached(
        device,
        group_size,
        Affine8PipelineKind::GemmTiled { dtype, m16 },
        || {
            let scalar = scalar_for_dtype(dtype)?;
            let (gs_u32, _wpg_u32) = group_and_words_u32(group_size)?;
            let tpl = shader::gemm::Params::builder()
                .scalar(scalar)
                .tile_m(GEMM_TILE_M)
                .tile_n(GEMM_TILE_N)
                .tile_k(AFFINE8_GEMM_TEMPLATE_TILE_K)
                .quant_group_size(gs_u32)
                .nibbles_per_word(BYTES_PER_WORD_U32)
                .with_bias(false)
                .packed_sb(false)
                .build()
                .template();
            let (id, entry) = if m16 {
                (ID_GEMM_AFFINE8_TILED_M16, GEMM_AFFINE8_TILED_M16_ENTRY)
            } else {
                (ID_GEMM_AFFINE8_TILED, GEMM_AFFINE8_TILED_ENTRY)
            };
            let spec =
                flm_ops::embedded_spirv::resolve_kernel_spec(device, id, entry, Some(&tpl), None);
            device.compile(&spec).map_err(|e| map_compile_err(&e))
        },
    )
}

fn compile_moe_affine8_variant(
    device: &dyn ComputeDevice,
    group_size: usize,
    is_swiglu_down: bool,
    clamp_swiglu: bool,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let (gs_u32, wpg_u32) = group_and_words_u32(group_size)?;
    let (wg_x, subgroup, sg16) = match affine8_fast_subgroup_mode(device) {
        Some(true) => (FAST_SG16_WG_X, true, true),
        Some(false) => (FAST_SG32_WG_X, true, false),
        None => (FAST_SG32_WG_X, false, false),
    };
    let tpl = shader::moe_affine8::Params::builder()
        .scalar(shader::moe_affine8::Scalar::F32)
        .workgroup_size(wg_x)
        .quant_group_size(gs_u32)
        .words_per_group(wpg_u32)
        .is_swiglu_down(is_swiglu_down)
        .subgroup(subgroup)
        .sg16(sg16)
        .clamp_swiglu(clamp_swiglu)
        .build()
        .template();
    let (id, entry) = if is_swiglu_down {
        (ID_SWIGLU_DOWN_AFFINE8, ENTRY_SWIGLU_DOWN_AFFINE8)
    } else {
        (ID_GATHER_QMV_AFFINE8, ENTRY_GATHER_QMV_AFFINE8)
    };
    let spec = flm_ops::embedded_spirv::resolve_kernel_spec(device, id, entry, Some(&tpl), None);
    device.compile(&spec).map_err(|e| map_compile_err(&e))
}

/// Retrieves or compiles a coalesced subgroup-parallel `gather_qmv_affine8` kernel (`L172.C.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `group_size` is invalid or shader compilation fails.
pub fn get_or_compile_gather_qmv_affine8_kernel(
    device: &dyn ComputeDevice,
    group_size: usize,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_cached(device, group_size, Affine8PipelineKind::GatherQmv, || {
        compile_moe_affine8_variant(device, group_size, false, false)
    })
}

/// Retrieves or compiles a coalesced subgroup-parallel `swiglu_down_proj_affine8` kernel (`L172.C.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `group_size` is invalid or shader compilation fails.
pub fn get_or_compile_swiglu_down_affine8_kernel(
    device: &dyn ComputeDevice,
    group_size: usize,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_swiglu_down_affine8_maybe_clamped(device, group_size, false)
}

/// Retrieves or compiles a coalesced subgroup-parallel `swiglu_down_proj_affine8` kernel with
/// optional fused NaN-preserving clamped `SwiGLU` (`CLAMP_SWIGLU = clamp_swiglu`, `L201`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `group_size` is invalid or shader compilation fails.
pub fn get_or_compile_swiglu_down_affine8_maybe_clamped(
    device: &dyn ComputeDevice,
    group_size: usize,
    clamp_swiglu: bool,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_cached(
        device,
        group_size,
        Affine8PipelineKind::SwigluDown { clamp_swiglu },
        || compile_moe_affine8_variant(device, group_size, true, clamp_swiglu),
    )
}

/// Workgroup count `X` for [`get_or_compile_gather_qmv_affine8_kernel`] and
/// [`get_or_compile_swiglu_down_affine8_kernel`] (`8` output rows per workgroup).
#[must_use]
pub const fn affine8_row_workgroups_x(out_features: u32) -> u32 {
    (out_features & 0x7FFF_FFFF).div_ceil(MOE_AFFINE8_ROWS_PER_WG)
}

struct KquantBindingRecord {
    offset_bytes: u64,
    size_bytes: u64,
    dev_buf: Weak<dyn DeviceBuffer>,
    scheme: flm_common::WeightScheme,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum KquantPipelineKind {
    Qmv,
    GatherQmv,
    SwigluDown,
}

struct CachedKquantKernel {
    device: Weak<dyn ComputeDevice>,
    scheme: flm_common::WeightScheme,
    dtype: DType,
    kind: KquantPipelineKind,
    kernel: Weak<dyn ComputeKernel>,
}

fn lock_kquant_binding_registry() -> std::sync::MutexGuard<'static, Vec<KquantBindingRecord>> {
    static KQ_REGISTRY: OnceLock<Mutex<Vec<KquantBindingRecord>>> = OnceLock::new();
    match KQ_REGISTRY.get_or_init(|| Mutex::new(Vec::new())).lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn lock_kquant_kernel_cache() -> std::sync::MutexGuard<'static, Vec<CachedKquantKernel>> {
    static KQ_KERNELS: OnceLock<Mutex<Vec<CachedKquantKernel>>> = OnceLock::new();
    match KQ_KERNELS.get_or_init(|| Mutex::new(Vec::new())).lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Registers a `TypedBuffer<u32>` holding native GGUF K-quant super-block weights with its `scheme`.
pub(crate) fn register_kquant_typed_buffer(
    buf: &TypedBuffer<u32>,
    scheme: flm_common::WeightScheme,
) {
    let weak_buf = Arc::downgrade(buf.device_buffer());
    let offset_bytes = buf.offset_bytes();
    let size_bytes = buf.size_bytes();
    let mut guard = lock_kquant_binding_registry();
    guard.retain(|rec| {
        rec.dev_buf.strong_count() > 0
            && !(Weak::ptr_eq(&rec.dev_buf, &weak_buf)
                && rec.offset_bytes == offset_bytes
                && rec.size_bytes == size_bytes)
    });
    guard.push(KquantBindingRecord {
        offset_bytes,
        size_bytes,
        dev_buf: weak_buf,
        scheme,
    });
}

/// Looks up `Some(scheme)` if `binding` refers to a registered native K-quant weight buffer (or sub-slice).
#[must_use]
pub fn lookup_kquant_buffer_scheme(binding: &dyn Binding) -> Option<flm_common::WeightScheme> {
    let offset_bytes = binding.offset_bytes();
    let size_bytes = binding.size_bytes();
    let mut guard = lock_kquant_binding_registry();
    guard.retain(|rec| rec.dev_buf.strong_count() > 0);
    guard
        .iter()
        .find(|rec| {
            rec.dev_buf
                .upgrade()
                .is_some_and(|live| core::ptr::addr_eq(Arc::as_ptr(&live), binding.buffer()))
                && offset_bytes >= rec.offset_bytes
                && offset_bytes.saturating_add(size_bytes)
                    <= rec.offset_bytes.saturating_add(rec.size_bytes)
        })
        .map(|rec| rec.scheme)
}

fn get_or_compile_kquant_cached(
    device: &dyn ComputeDevice,
    dtype: DType,
    scheme: flm_common::WeightScheme,
    kind: KquantPipelineKind,
    compile_fn: impl FnOnce() -> flm_common::Result<Arc<dyn ComputeKernel>>,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let Some(dev_weak) = resolve_live_device_weak(device) else {
        return compile_fn();
    };
    {
        let mut guard = lock_kquant_kernel_cache();
        guard.retain(|c| c.device.strong_count() > 0 && c.kernel.strong_count() > 0);
        if let Some(hit) = guard
            .iter()
            .find(|c| {
                Weak::ptr_eq(&c.device, &dev_weak)
                    && c.scheme == scheme
                    && c.dtype == dtype
                    && c.kind == kind
            })
            .and_then(|c| c.kernel.upgrade())
        {
            return Ok(hit);
        }
    }
    let compiled = compile_fn()?;
    let mut guard = lock_kquant_kernel_cache();
    guard.retain(|c| c.device.strong_count() > 0 && c.kernel.strong_count() > 0);
    if let Some(hit) = guard
        .iter()
        .find(|c| {
            Weak::ptr_eq(&c.device, &dev_weak)
                && c.scheme == scheme
                && c.dtype == dtype
                && c.kind == kind
        })
        .and_then(|c| c.kernel.upgrade())
    {
        return Ok(hit);
    }
    guard.push(CachedKquantKernel {
        device: dev_weak,
        scheme,
        dtype,
        kind,
        kernel: Arc::downgrade(&compiled),
    });
    drop(guard);
    Ok(compiled)
}

/// Retrieves or compiles a cached `qmv_kquant_kernel` specialized to `scheme` and `dtype`.
///
/// # Errors
/// Returns [`flm_common::Error`] if `scheme`/`dtype` is invalid or shader compilation fails.
pub fn get_or_compile_qmv_kquant_kernel(
    device: &dyn ComputeDevice,
    dtype: DType,
    scheme: flm_common::WeightScheme,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_kquant_cached(device, dtype, scheme, KquantPipelineKind::Qmv, || {
        flm_ops::kernels::qmv_kquant::compile_qmv_kquant_kernel(device, scheme, dtype, false)
    })
}

/// Retrieves or compiles a cached `gather_qmv_kquant_kernel` for stacked MoE routed `gate`/`up` (`L190.C`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `scheme`/`dtype` is invalid or shader compilation fails.
pub fn get_or_compile_gather_qmv_kquant_kernel(
    device: &dyn ComputeDevice,
    dtype: DType,
    scheme: flm_common::WeightScheme,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_kquant_cached(device, dtype, scheme, KquantPipelineKind::GatherQmv, || {
        flm_ops::kernels::moe_kquant::compile_gather_qmv_kquant_kernel(device, scheme, dtype)
    })
}

/// Retrieves or compiles a cached `swiglu_down_proj_kquant_kernel` for stacked/shared MoE `down` (`L190.C`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `scheme`/`dtype` is invalid or shader compilation fails.
pub fn get_or_compile_swiglu_down_kquant_kernel(
    device: &dyn ComputeDevice,
    dtype: DType,
    scheme: flm_common::WeightScheme,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_kquant_cached(
        device,
        dtype,
        scheme,
        KquantPipelineKind::SwigluDown,
        || flm_ops::kernels::moe_kquant::compile_swiglu_down_kquant_kernel(device, scheme, dtype),
    )
}
