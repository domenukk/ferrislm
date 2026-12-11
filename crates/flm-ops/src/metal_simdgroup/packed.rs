//! Packed `bf16x2` (`PackedBf16x2`) + `accumulate` Apple Metal `simdgroup_matrix` 4-bit GEMM
//! template validation and zero-stall `&dyn Binding` recorder (`L188.D`).

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{Error, Result};
use gpu_compute::{
    Binding, BindingType, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelSpec,
};

use super::{
    METAL_GEMM_ENTRY_POINT, METAL_GEMM_PUSH_CONSTANT_BYTES, METAL_SIMDGROUP_QMM_MSL_SOURCE,
    METAL_SIMDGROUP_SIZE, MetalSimdgroupGemmProvider, REQUIRED_MSL_INTRINSICS, SIMDGROUP_TILE_DIM,
    SIMDGROUP_TILE_DIM_U32,
};
use crate::coop_matrix_qmm::ID_QMM_PACKED;

/// Bit 31 flag in push constant `params.n` enabling `C += A * W^T` accumulation (`L188.D`).
pub const METAL_SIMDGROUP_ACCUM_FLAG_BIT: u32 = 0x8000_0000;

const METAL_PACKED_BINDINGS: [BindingType; 4] = [
    BindingType::Storage,
    BindingType::Storage,
    BindingType::Storage,
    BindingType::Storage,
];

const REQUIRED_PACKED_MSL_BUFFERS: [&str; 5] = [
    "[[buffer(0)]]",
    "[[buffer(1)]]",
    "[[buffer(2)]]",
    "[[buffer(3)]]",
    "[[buffer(4)]]",
];

const REQUIRED_FP32_ACCUM_GUARD: &str = "simdgroup_matrix<float,";
const REQUIRED_PACKED_UNPACK_TOKEN: &str = "as_type<float>(sb << 16u)";
const REQUIRED_ACCUM_FLAG_TOKEN: &str = "0x80000000u";

const ERR_PACKED_METAL_CACHE_POISONED: &str = "metal_simdgroup packed kernel cache poisoned";
const ERR_PACKED_METAL_UNSUPPORTED: &str =
    "VK_EXT_metal_objects / Metal simdgroup_matrix packed QMM not supported on compute device";
const ERR_PACKED_METAL_BAD_DIMS: &str = "invalid dimensions for Metal simdgroup packed QMM";

/// Builds the [`wgsl_tmpl::Template`] for `PACKED_SB = true` (`bf16x2`) Metal `simdgroup_matrix` QMM (`L188.D`).
#[must_use]
pub fn metal_simdgroup_qmm_packed_template() -> wgsl_tmpl::Template {
    wgsl_tmpl::Template::new(METAL_SIMDGROUP_QMM_MSL_SOURCE)
        .define_type("Scalar", wgsl_tmpl::WgslType::F32)
        .define_u32("SIMDGROUP_TILE_DIM", SIMDGROUP_TILE_DIM_U32)
        .define_bool("PACKED_SB", true)
}

/// Validates expanded `PACKED_SB = true` MSL source, enforcing:
/// - `simdgroup_matrix` intrinsics and `[[buffer(0)]]`..`[[buffer(4)]]` bindings,
/// - FP32 `simdgroup_matrix<float, ...>` accumulator (Apple A18 `g17` NAX overflow guard),
/// - `bf16x2` `packed_sb` unpack and bit-31 `accumulate` support (`L188.D`).
///
/// # Errors
/// Returns a descriptive error string if any required construct or safety invariant is missing.
pub fn validate_metal_simdgroup_packed_msl_source(
    msl_source: &str,
    entry_point: &str,
    workgroup_size: [u32; 3],
) -> std::result::Result<(), String> {
    if workgroup_size[0] == 0 || !workgroup_size[0].is_multiple_of(METAL_SIMDGROUP_SIZE) {
        return Err(format!(
            "Metal packed workgroup_size[0] ({}) must be a non-zero multiple of {METAL_SIMDGROUP_SIZE}",
            workgroup_size[0]
        ));
    }
    if entry_point.is_empty() || !msl_source.contains(entry_point) {
        return Err(format!(
            "packed MSL source missing entry point '{entry_point}'"
        ));
    }
    for intrinsic in REQUIRED_MSL_INTRINSICS {
        if !msl_source.contains(intrinsic) {
            return Err(format!(
                "packed MSL source missing simdgroup intrinsic '{intrinsic}'"
            ));
        }
    }
    for binding_attr in REQUIRED_PACKED_MSL_BUFFERS {
        if !msl_source.contains(binding_attr) {
            return Err(format!(
                "packed MSL source missing buffer binding '{binding_attr}'"
            ));
        }
    }
    if !msl_source.contains(REQUIRED_FP32_ACCUM_GUARD) {
        return Err(
            "packed MSL source must accumulate in FP32 (`simdgroup_matrix<float, ...>`) for Apple A18 g17 overflow safety"
                .to_owned(),
        );
    }
    if !msl_source.contains(REQUIRED_PACKED_UNPACK_TOKEN) {
        return Err("packed MSL source missing bf16x2 packed_sb unpack".to_owned());
    }
    if !msl_source.contains(REQUIRED_ACCUM_FLAG_TOKEN) {
        return Err("packed MSL source missing bit-31 accumulate flag support".to_owned());
    }
    Ok(())
}

struct CachedPackedMetalKernel {
    device: Weak<dyn ComputeDevice>,
    kernel: Arc<dyn ComputeKernel>,
}

fn get_or_compile_metal_simdgroup_packed_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedPackedMetalKernel>>> = OnceLock::new();
    if !MetalSimdgroupGemmProvider::is_hardware_supported(device.as_ref()) {
        return Err(Error::Compute(ERR_PACKED_METAL_UNSUPPORTED.to_owned()));
    }
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let mut entries = mutex
            .lock()
            .map_err(|e| Error::Compute(format!("{ERR_PACKED_METAL_CACHE_POISONED}: {e}")))?;
        entries.retain(|e| e.device.strong_count() > 0);
        if let Some(hit) = entries.iter().find_map(|e| {
            e.device
                .upgrade()
                .is_some_and(|d| Arc::ptr_eq(&d, device))
                .then(|| Arc::clone(&e.kernel))
        }) {
            return Ok(hit);
        }
    }

    let tmpl = metal_simdgroup_qmm_packed_template();
    let expanded = tmpl
        .expand_for(wgsl_tmpl::TargetDialect::Msl)
        .map_err(|e| Error::Compute(format!("expand packed Metal MSL: {e}")))?
        .into_string();
    let wg = [METAL_SIMDGROUP_SIZE, 1, 1];
    validate_metal_simdgroup_packed_msl_source(&expanded, METAL_GEMM_ENTRY_POINT, wg)
        .map_err(Error::Compute)?;
    let spec = KernelSpec::from_msl(ID_QMM_PACKED, &expanded, &METAL_PACKED_BINDINGS, wg)
        .with_entry_point(METAL_GEMM_ENTRY_POINT)
        .with_push_constant_size(METAL_GEMM_PUSH_CONSTANT_BYTES);
    let compiled = device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile Metal simdgroup packed QMM: {e}")))?;

    let mut entries = mutex
        .lock()
        .map_err(|e| Error::Compute(format!("{ERR_PACKED_METAL_CACHE_POISONED}: {e}")))?;
    entries.retain(|e| e.device.strong_count() > 0);
    if let Some(hit) = entries.iter().find_map(|e| {
        e.device
            .upgrade()
            .is_some_and(|d| Arc::ptr_eq(&d, device))
            .then(|| Arc::clone(&e.kernel))
    }) {
        return Ok(hit);
    }
    entries.push(CachedPackedMetalKernel {
        device: Arc::downgrade(device),
        kernel: Arc::clone(&compiled),
    });
    drop(entries);
    Ok(compiled)
}

/// Checks whether `(m, n, k, group_size)` satisfies Metal `simdgroup_matrix` alignment on `device` (`L188.D`).
#[must_use]
pub fn can_record_metal_simdgroup_packed(
    device: &dyn ComputeDevice,
    (m, n, k, group_size): (usize, usize, usize, usize),
) -> bool {
    MetalSimdgroupGemmProvider::is_hardware_supported(device)
        && m > 0
        && n > 0
        && k > 0
        && group_size > 0
        && k.is_multiple_of(SIMDGROUP_TILE_DIM)
        && k.is_multiple_of(group_size)
}

/// Records Metal `simdgroup_matrix` 4-bit QMM over `PackedBf16x2` `&dyn Binding`s (`BindingSlice`
/// + `accumulate` compatible) directly onto `stream` (`L188.D`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if hardware/alignment requirements fail or recording errors.
pub fn record_metal_simdgroup_packed_bindings(
    stream: &mut CommandStream,
    device: &Arc<dyn ComputeDevice>,
    bindings: [&dyn Binding; 4],
    (m, n, k, group_size): (usize, usize, usize, usize),
    accumulate: bool,
) -> Result<()> {
    if !can_record_metal_simdgroup_packed(device.as_ref(), (m, n, k, group_size)) {
        return Err(Error::InvalidShape(format!(
            "{ERR_PACKED_METAL_BAD_DIMS}: ({m}, {n}, {k}, {group_size})"
        )));
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|e| Error::InvalidShape(e.to_string()));
    let m_u32 = to_u32(m)?;
    let n_u32 = to_u32(n)?;
    let k_u32 = to_u32(k)?;
    let gs_u32 = to_u32(group_size)?;
    let n_encoded = if accumulate {
        n_u32 | METAL_SIMDGROUP_ACCUM_FLAG_BIT
    } else {
        n_u32
    };
    let params = [m_u32, n_encoded, k_u32, gs_u32];
    let grid = Dispatch::xy(
        gpu_compute::workgroups_for(n_u32, SIMDGROUP_TILE_DIM_U32),
        gpu_compute::workgroups_for(m_u32, SIMDGROUP_TILE_DIM_U32),
    );
    let kernel = get_or_compile_metal_simdgroup_packed_kernel(device)?;
    stream
        .dispatch_with(
            kernel.as_ref(),
            grid,
            &bindings,
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| crate::kernels::device_error(&e))
}

/// Records Metal `simdgroup_matrix` 4-bit QMM over `SeparateF32` `&dyn Binding`s (`accumulate`
/// compatible) directly onto `stream` (`L188.D`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if hardware/alignment requirements fail or recording errors.
pub fn record_metal_simdgroup_separate_bindings(
    stream: &mut CommandStream,
    device: &Arc<dyn ComputeDevice>,
    bindings: [&dyn Binding; 5],
    (m, n, k, group_size): (usize, usize, usize, usize),
    accumulate: bool,
) -> Result<()> {
    if !can_record_metal_simdgroup_packed(device.as_ref(), (m, n, k, group_size)) {
        return Err(Error::InvalidShape(format!(
            "{ERR_PACKED_METAL_BAD_DIMS}: ({m}, {n}, {k}, {group_size})"
        )));
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|e| Error::InvalidShape(e.to_string()));
    let m_u32 = to_u32(m)?;
    let n_u32 = to_u32(n)?;
    let k_u32 = to_u32(k)?;
    let gs_u32 = to_u32(group_size)?;
    let n_encoded = if accumulate {
        n_u32 | METAL_SIMDGROUP_ACCUM_FLAG_BIT
    } else {
        n_u32
    };
    let params = [m_u32, n_encoded, k_u32, gs_u32];
    let grid = Dispatch::xy(
        gpu_compute::workgroups_for(n_u32, SIMDGROUP_TILE_DIM_U32),
        gpu_compute::workgroups_for(m_u32, SIMDGROUP_TILE_DIM_U32),
    );
    let kernel = super::get_or_compile_metal_simdgroup_kernel(device)?;
    stream
        .dispatch_with(
            kernel.as_ref(),
            grid,
            &bindings,
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| crate::kernels::device_error(&e))
}
