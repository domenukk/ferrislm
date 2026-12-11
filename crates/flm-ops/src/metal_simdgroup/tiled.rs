//! Upgraded `32x32` and `64x64` Apple Metal `simdgroup_matrix<half/bfloat/float>` tiled 4-bit
//! GEMM with offline `.metallib` pre-bake (`OUT_DIR/prebaked_metallib.rs`) and Apple A18 (`g17`)
//! NAX overflow parity guard (`L188.K`, upstream `origin/main` PR `#98`).

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{Error, Result};
use gpu_compute::{
    Binding, BindingType, CommandStream, ComputeDevice, ComputeKernel, DeviceCaps, Dispatch,
    KernelId, KernelSpec,
};

use super::{
    METAL_GEMM_PUSH_CONSTANT_BYTES, METAL_SIMDGROUP_ACCUM_FLAG_BIT, MetalSimdgroupGemmProvider,
    REQUIRED_MSL_INTRINSICS,
};

include!(concat!(env!("OUT_DIR"), "/prebaked_metallib.rs"));

/// Threadgroup invocation count for the 4-simdgroup (`2x2`) tiled Metal GEMM kernels (`128`).
pub const METAL_TILED_WORKGROUP_SIZE: u32 = 128;
/// Entry point name for `metal_simdgroup_qmm.tmpl.metal`.
pub const METAL_TILED_ENTRY_POINT: &str = "gemm_4bit_simdgroup_tiled_kernel";
/// Reduction depth (`TILE_K`) staged per threadgroup iteration in `metal_simdgroup_qmm.tmpl.metal`.
pub const METAL_TILED_K: u32 = 32;

/// Minimum `(m, n)` tile threshold for promoting `8x8` single-simdgroup Metal GEMM to `32x32`/`64x64`.
pub const METAL_TILED_MIN_DIM: usize = 16;
/// Minimum `(m, n)` threshold for selecting `64x64` over `32x32` tiled Metal `simdgroup_matrix`.
pub const METAL_TILE_64_MIN_DIM: usize = 64;

/// Maximum finite IEEE-754 binary16 magnitude (`65504.0f`) enforced by the Apple A18 (`g17`) NAX guard.
pub const METAL_NAX_HALF_MAX_FINITE: f32 = 65_504.0;

/// Kernel identifier for `32x32` tiled Metal `simdgroup_matrix` (`SeparateF32` scales/biases).
pub const ID_QMM_METAL_32X32: KernelId = KernelId::new("qmm_metal_32x32");
/// Kernel identifier for `64x64` tiled Metal `simdgroup_matrix` (`SeparateF32` scales/biases).
pub const ID_QMM_METAL_64X64: KernelId = KernelId::new("qmm_metal_64x64");
/// Kernel identifier for `32x32` tiled Metal `simdgroup_matrix` (`PackedBf16x2` scales/biases).
pub const ID_QMM_METAL_32X32_PACKED: KernelId = KernelId::new("qmm_metal_32x32_packed");
/// Kernel identifier for `64x64` tiled Metal `simdgroup_matrix` (`PackedBf16x2` scales/biases).
pub const ID_QMM_METAL_64X64_PACKED: KernelId = KernelId::new("qmm_metal_64x64_packed");

const METAL_PACKED_BINDINGS: [BindingType; 4] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];
const METAL_SEPARATE_BINDINGS: [BindingType; 5] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];

const ERR_TILED_METAL_CACHE_POISONED: &str = "metal_simdgroup tiled kernel cache poisoned";
const ERR_TILED_METAL_UNSUPPORTED: &str =
    "VK_EXT_metal_objects / Apple Metal tiled simdgroup_matrix unavailable on device";
const ERR_TILED_METAL_BAD_DIMS: &str = "invalid dimensions for tiled Metal simdgroup QMM";

/// Output tile geometry for the multi-simdgroup Apple Metal GEMM fast path (`L188.K`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalSimdgroupTile {
    /// `32x32` output tile (`2x2` simdgroups, each computing `2x2` `8x8` FP32 accumulators).
    Tile32x32,
    /// `64x64` output tile (`2x2` simdgroups, each computing `4x4` `8x8` FP32 accumulators).
    Tile64x64,
}

impl MetalSimdgroupTile {
    /// Output tile height along `M` in rows.
    #[must_use]
    pub const fn tile_m(self) -> u32 {
        match self {
            Self::Tile32x32 => 32,
            Self::Tile64x64 => 64,
        }
    }

    /// Output tile width along `N` in columns.
    #[must_use]
    pub const fn tile_n(self) -> u32 {
        match self {
            Self::Tile32x32 => 32,
            Self::Tile64x64 => 64,
        }
    }

    /// Canonical [`KernelId`] for this tile geometry and scale/bias packing.
    #[must_use]
    pub const fn kernel_id(self, packed_sb: bool) -> KernelId {
        match (self, packed_sb) {
            (Self::Tile32x32, true) => ID_QMM_METAL_32X32_PACKED,
            (Self::Tile64x64, true) => ID_QMM_METAL_64X64_PACKED,
            (Self::Tile32x32, false) => ID_QMM_METAL_32X32,
            (Self::Tile64x64, false) => ID_QMM_METAL_64X64,
        }
    }
}

/// Input matrix operand scalar type for `simdgroup_matrix<InputScalar, 8, 8>` (`L188.K`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalSimdgroupInputScalar {
    /// IEEE-754 `float` (`simdgroup_matrix<float, 8, 8>`).
    F32,
    /// IEEE-754 `half` (`simdgroup_matrix<half, 8, 8>`) with Apple A18 `g17` NAX clamping.
    F16,
    /// Brain floating point `bfloat` (`simdgroup_matrix<bfloat, 8, 8>` on Metal 3.1+ / Apple M2+/A17+).
    Bf16,
}

impl MetalSimdgroupInputScalar {
    /// Lowered MSL type name expected inside expanded `metal_simdgroup_qmm.tmpl.metal`.
    #[must_use]
    pub const fn msl_type_name(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F16 => "half",
            Self::Bf16 => "bfloat",
        }
    }

    const fn to_shader_scalar(self) -> crate::shader::metal_simdgroup_qmm::InputScalar {
        match self {
            Self::F32 => crate::shader::metal_simdgroup_qmm::InputScalar::F32,
            Self::F16 => crate::shader::metal_simdgroup_qmm::InputScalar::F16,
            Self::Bf16 => crate::shader::metal_simdgroup_qmm::InputScalar::Bf16,
        }
    }
}

/// Complete specialization plan for the tiled Apple Metal `simdgroup_matrix` fast path (`L188.K`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MetalSimdgroupTiledPlan {
    /// Cooperative threadgroup tile size (`32x32` or `64x64`).
    pub tile: MetalSimdgroupTile,
    /// Operand precision (`bfloat` > `half` > `float`), always accumulating into FP32.
    pub scalar: MetalSimdgroupInputScalar,
    /// Whether scale/bias factors are packed `bf16x2` (`4` bindings) or separate `f32` (`5` bindings).
    pub packed_sb: bool,
    /// Whether Apple A18 (`g17`) NAX NaN/half-overflow clamping is enabled.
    pub nax_clamp_guard: bool,
}

/// Deterministically selects the optimal `32x32`/`64x64` `simdgroup_matrix<half/bfloat/float>` plan
/// from `(caps, m, n, packed_sb)` (`L188.K`).
#[must_use]
pub const fn select_metal_simdgroup_tiled_plan(
    caps: &DeviceCaps,
    m: usize,
    n: usize,
    packed_sb: bool,
) -> MetalSimdgroupTiledPlan {
    let tile = if m >= METAL_TILE_64_MIN_DIM && n >= METAL_TILE_64_MIN_DIM {
        MetalSimdgroupTile::Tile64x64
    } else {
        MetalSimdgroupTile::Tile32x32
    };
    let scalar = if caps.supports_shader_bfloat16 {
        MetalSimdgroupInputScalar::Bf16
    } else if caps.supports_f16 {
        MetalSimdgroupInputScalar::F16
    } else {
        MetalSimdgroupInputScalar::F32
    };
    MetalSimdgroupTiledPlan {
        tile,
        scalar,
        packed_sb,
        nax_clamp_guard: true,
    }
}

/// Expands `crates/flm-ops/shaders/metal_simdgroup_qmm.tmpl.metal` for `plan` via `wgsl-tmpl`
/// (`TargetDialect::Msl`) (`L188.K`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion fails.
pub fn expand_metal_simdgroup_tiled_msl(plan: MetalSimdgroupTiledPlan) -> Result<String> {
    let tile_m = match plan.tile {
        MetalSimdgroupTile::Tile32x32 => crate::shader::metal_simdgroup_qmm::TileM::V32,
        MetalSimdgroupTile::Tile64x64 => crate::shader::metal_simdgroup_qmm::TileM::V64,
    };
    let tile_n = match plan.tile {
        MetalSimdgroupTile::Tile32x32 => crate::shader::metal_simdgroup_qmm::TileN::V32,
        MetalSimdgroupTile::Tile64x64 => crate::shader::metal_simdgroup_qmm::TileN::V64,
    };
    let tpl = crate::shader::metal_simdgroup_qmm::Params::builder()
        .input_scalar(plan.scalar.to_shader_scalar())
        .tile_m(tile_m)
        .tile_n(tile_n)
        .tile_k(METAL_TILED_K)
        .packed_sb(plan.packed_sb)
        .nax_clamp_guard(plan.nax_clamp_guard)
        .build()
        .template();
    tpl.expand_for(wgsl_tmpl::TargetDialect::Msl)
        .map(wgsl_tmpl::ExpandedShader::into_string)
        .map_err(|err| Error::Compute(format!("expand metal_simdgroup_qmm.tmpl.metal: {err}")))
}

/// Looks up a build-time pre-baked `.metallib` / fallback MSL record matching `expanded_msl` by
/// normalized [`wgsl_tmpl::source_fingerprint`] (`L188.K`).
#[must_use]
pub fn lookup_prebaked_metallib_for_msl(
    expanded_msl: &str,
) -> Option<&'static prebaked_metallib::PrebakedMetallib> {
    let fp = wgsl_tmpl::source_fingerprint(expanded_msl);
    prebaked_metallib::PREBAKED_METALLIBS
        .iter()
        .find(|entry| entry.source_fingerprint == fp)
}

/// Validates an expanded tiled `metal_simdgroup_qmm.tmpl.metal` source string against `plan` (`L188.K`).
///
/// Asserts tile constants, operand scalar type, FP32 `simdgroup_matrix<float, 8, 8>` accumulator,
/// Apple A18 `g17` NAX clamping guard, and buffer bindings.
///
/// # Errors
/// Returns a descriptive diagnostic if any required Metal construct or safety guard is missing.
pub fn validate_metal_simdgroup_tiled_msl(
    msl_source: &str,
    plan: MetalSimdgroupTiledPlan,
) -> std::result::Result<(), String> {
    if !msl_source.contains(METAL_TILED_ENTRY_POINT) {
        return Err(format!(
            "tiled MSL source missing entry point `{METAL_TILED_ENTRY_POINT}`"
        ));
    }
    for intrinsic in REQUIRED_MSL_INTRINSICS {
        if !msl_source.contains(intrinsic) {
            return Err(format!(
                "tiled MSL source missing required intrinsic `{intrinsic}`"
            ));
        }
    }
    let expected_alias = format!("using InputScalar = {};", plan.scalar.msl_type_name());
    if !msl_source.contains(&expected_alias) {
        return Err(format!(
            "tiled MSL source missing expected scalar alias `{expected_alias}`"
        ));
    }
    let expected_tile_m = format!("constant uint TILE_M = {}u;", plan.tile.tile_m());
    let expected_tile_n = format!("constant uint TILE_N = {}u;", plan.tile.tile_n());
    if !msl_source.contains(&expected_tile_m) || !msl_source.contains(&expected_tile_n) {
        return Err(format!(
            "tiled MSL source missing expected tile constants `{expected_tile_m}` / `{expected_tile_n}`"
        ));
    }
    if !msl_source.contains("simdgroup_matrix<float, 8, 8>") {
        return Err(
            "tiled MSL source must accumulate into FP32 `simdgroup_matrix<float, 8, 8>` for Apple A18 g17 overflow safety"
                .to_owned(),
        );
    }
    if plan.nax_clamp_guard && !msl_source.contains("isnan(val)") {
        return Err("tiled MSL source missing Apple A18 NAX NaN/clamp guard".to_owned());
    }
    let expected_nax_const =
        format!("METAL_NAX_HALF_MAX_FINITE = {METAL_NAX_HALF_MAX_FINITE:.1}f;");
    if plan.nax_clamp_guard
        && plan.scalar == MetalSimdgroupInputScalar::F16
        && !msl_source.contains(&expected_nax_const)
    {
        return Err(format!(
            "tiled f16 MSL source missing Apple A18 NAX clamp constant `{expected_nax_const}`"
        ));
    }
    let expected_buffers: &[&str] = if plan.packed_sb {
        &[
            "[[buffer(0)]]",
            "[[buffer(1)]]",
            "[[buffer(2)]]",
            "[[buffer(3)]]",
            "[[buffer(4)]]",
        ]
    } else {
        &[
            "[[buffer(0)]]",
            "[[buffer(1)]]",
            "[[buffer(2)]]",
            "[[buffer(3)]]",
            "[[buffer(4)]]",
            "[[buffer(5)]]",
        ]
    };
    for attr in expected_buffers {
        if !msl_source.contains(attr) {
            return Err(format!("tiled MSL source missing buffer binding `{attr}`"));
        }
    }
    Ok(())
}

/// Builds a [`KernelSpec`] preferring build-time pre-baked `KernelSource::Metallib` (when built on
/// macOS with `xcrun`) and gracefully falling back to `KernelSource::Msl` cross-OS (`L188.K`).
#[must_use]
pub fn build_metal_simdgroup_tiled_spec(
    plan: MetalSimdgroupTiledPlan,
    expanded_msl: &str,
) -> KernelSpec<'_> {
    let kid = plan.tile.kernel_id(plan.packed_sb);
    let bindings: &[BindingType] = if plan.packed_sb {
        &METAL_PACKED_BINDINGS
    } else {
        &METAL_SEPARATE_BINDINGS
    };
    let wg = [METAL_TILED_WORKGROUP_SIZE, 1, 1];
    if let Some(prebaked) = lookup_prebaked_metallib_for_msl(expanded_msl)
        && let Some(bytes) = prebaked.metallib_bytes
    {
        return KernelSpec::from_metallib(kid, bytes, bindings, wg)
            .with_entry_point(METAL_TILED_ENTRY_POINT)
            .with_push_constant_size(METAL_GEMM_PUSH_CONSTANT_BYTES);
    }
    KernelSpec::from_msl(kid, expanded_msl, bindings, wg)
        .with_entry_point(METAL_TILED_ENTRY_POINT)
        .with_push_constant_size(METAL_GEMM_PUSH_CONSTANT_BYTES)
}

struct CachedTiledMetalKernel {
    device: Weak<dyn ComputeDevice>,
    plan: MetalSimdgroupTiledPlan,
    kernel: Arc<dyn ComputeKernel>,
}

/// Compiles (or fetches from the per-device weak cache) the `32x32`/`64x64` tiled Metal
/// `simdgroup_matrix` pipeline on `device`, preferring pre-baked `.metallib` over MSL (`L188.K`).
///
/// # Errors
/// Returns [`Error::Compute`] if `device` lacks Metal support or compilation fails.
pub fn get_or_compile_metal_simdgroup_tiled_kernel(
    device: &Arc<dyn ComputeDevice>,
    plan: MetalSimdgroupTiledPlan,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedTiledMetalKernel>>> = OnceLock::new();
    if !MetalSimdgroupGemmProvider::is_hardware_supported(device.as_ref()) {
        return Err(Error::Compute(ERR_TILED_METAL_UNSUPPORTED.to_owned()));
    }
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let mut entries = mutex
            .lock()
            .map_err(|err| Error::Compute(format!("{ERR_TILED_METAL_CACHE_POISONED}: {err}")))?;
        entries.retain(|entry| entry.device.strong_count() > 0);
        if let Some(hit) = entries.iter().find_map(|entry| {
            (entry.plan == plan
                && entry
                    .device
                    .upgrade()
                    .is_some_and(|live| Arc::ptr_eq(&live, device)))
            .then(|| Arc::clone(&entry.kernel))
        }) {
            return Ok(hit);
        }
    }

    let expanded = expand_metal_simdgroup_tiled_msl(plan)?;
    validate_metal_simdgroup_tiled_msl(&expanded, plan).map_err(Error::Compute)?;
    let spec = build_metal_simdgroup_tiled_spec(plan, &expanded);
    let compiled = device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile tiled Metal simdgroup QMM: {err}")))?;

    let mut entries = mutex
        .lock()
        .map_err(|err| Error::Compute(format!("{ERR_TILED_METAL_CACHE_POISONED}: {err}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0);
    if let Some(hit) = entries.iter().find_map(|entry| {
        (entry.plan == plan
            && entry
                .device
                .upgrade()
                .is_some_and(|live| Arc::ptr_eq(&live, device)))
        .then(|| Arc::clone(&entry.kernel))
    }) {
        return Ok(hit);
    }
    entries.push(CachedTiledMetalKernel {
        device: Arc::downgrade(device),
        plan,
        kernel: Arc::clone(&compiled),
    });
    drop(entries);
    Ok(compiled)
}

/// Records the `32x32` or `64x64` tiled Metal `simdgroup_matrix` 4-bit GEMM kernel onto `stream`
/// (`PackedBf16x2` or `SeparateF32` bindings) (`L188.K`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if alignment fails or recording errors.
pub fn record_metal_simdgroup_tiled_bindings(
    stream: &mut CommandStream,
    device: &Arc<dyn ComputeDevice>,
    bindings: &[&dyn Binding],
    (m, n, k, group_size): (usize, usize, usize, usize),
    packed_sb: bool,
    accumulate: bool,
) -> Result<MetalSimdgroupTiledPlan> {
    let expected_bindings = if packed_sb { 4 } else { 5 };
    if bindings.len() != expected_bindings
        || !super::can_record_metal_simdgroup_packed(device.as_ref(), (m, n, k, group_size))
    {
        return Err(Error::InvalidShape(format!(
            "{ERR_TILED_METAL_BAD_DIMS}: ({m}, {n}, {k}, {group_size}, bindings={})",
            bindings.len()
        )));
    }
    let plan = select_metal_simdgroup_tiled_plan(device.caps(), m, n, packed_sb);
    let to_u32 = |v: usize| u32::try_from(v).map_err(|err| Error::InvalidShape(err.to_string()));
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
        gpu_compute::workgroups_for(n_u32, plan.tile.tile_n()),
        gpu_compute::workgroups_for(m_u32, plan.tile.tile_m()),
    );
    let kernel = get_or_compile_metal_simdgroup_tiled_kernel(device, plan)?;
    stream
        .dispatch_with(kernel.as_ref(), grid, bindings, bytemuck::bytes_of(&params))
        .map_err(|err| crate::kernels::device_error(&err))?;
    Ok(plan)
}

/// Automatically routes Apple Metal `simdgroup_matrix` GEMM to the `32x32`/`64x64` tiled
/// `.metallib`/MSL path when `m >= 16 && n >= 16` or the `8x8` single-simdgroup path for tiny tiles (`L188.K`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if bindings/dimensions are invalid or recording fails.
pub fn record_metal_simdgroup_auto_bindings(
    stream: &mut CommandStream,
    device: &Arc<dyn ComputeDevice>,
    bindings: &[&dyn Binding],
    dims: (usize, usize, usize, usize),
    packed_sb: bool,
    accumulate: bool,
) -> Result<()> {
    if dims.0 >= METAL_TILED_MIN_DIM && dims.1 >= METAL_TILED_MIN_DIM {
        record_metal_simdgroup_tiled_bindings(
            stream, device, bindings, dims, packed_sb, accumulate,
        )?;
        return Ok(());
    }
    match bindings {
        [a, w, sb, out] if packed_sb => super::record_metal_simdgroup_packed_bindings(
            stream,
            device,
            [*a, *w, *sb, *out],
            dims,
            accumulate,
        ),
        [a, w, s, b, out] if !packed_sb => super::record_metal_simdgroup_separate_bindings(
            stream,
            device,
            [*a, *w, *s, *b, *out],
            dims,
            accumulate,
        ),
        _ => Err(Error::InvalidShape(format!(
            "{ERR_TILED_METAL_BAD_DIMS}: unexpected binding count {}",
            bindings.len()
        ))),
    }
}

#[cfg(test)]
mod nax_parity_tests {
    use fast_rands::{Rand, RomuDuoJrRand};
    use flm_common::{Error, Result};

    use super::{
        ERR_TILED_METAL_BAD_DIMS, METAL_NAX_HALF_MAX_FINITE, MetalSimdgroupInputScalar,
        MetalSimdgroupTile, MetalSimdgroupTiledPlan, expand_metal_simdgroup_tiled_msl,
        validate_metal_simdgroup_tiled_msl,
    };
    use crate::metal_simdgroup::{
        BITS_PER_NIBBLE, NIBBLE_MASK, NIBBLES_PER_U32, SIMDGROUP_TILE_DIM,
    };

    const NAX_TEST_SEED: u64 = 0x188B_CAFE;
    const NAX_TEST_K: usize = 256;
    const NAX_TEST_GS: usize = 64;
    const LARGE_HIDDEN_MAGNITUDE: f32 = 420.0;
    const EXTREME_OVERFLOW_MAGNITUDE: f32 = 90_000.0;
    const REL_L2_TOL_F32: f64 = 1e-4;
    const REL_L2_TOL_F16: f64 = 1e-3;
    const REL_L2_TOL_BF16: f64 = 5e-3;

    fn sanitize_nax_half_operand(val: f32) -> f32 {
        if val.is_nan() {
            0.0
        } else {
            val.clamp(-METAL_NAX_HALF_MAX_FINITE, METAL_NAX_HALF_MAX_FINITE)
        }
    }

    fn round_metal_operand(val: f32, scalar: MetalSimdgroupInputScalar, nax_guard: bool) -> f32 {
        let guarded = if nax_guard && val.is_nan() { 0.0 } else { val };
        match scalar {
            MetalSimdgroupInputScalar::F32 => guarded,
            MetalSimdgroupInputScalar::F16 => {
                let narrowed = if nax_guard {
                    sanitize_nax_half_operand(guarded)
                } else {
                    guarded
                };
                f32::from(half::f16::from_f32(narrowed))
            }
            MetalSimdgroupInputScalar::Bf16 => f32::from(half::bf16::from_f32(guarded)),
        }
    }

    fn execute_simdgroup_tiled_qmm_4bit_nax_guarded(
        activations: &[f32],
        (w_q, scales, biases): (&[u32], &[f32], &[f32]),
        dims: (usize, usize, usize, usize),
        scalar: MetalSimdgroupInputScalar,
        nax_guard: bool,
        out_c: &mut [f32],
    ) -> Result<()> {
        let (rows_m, cols_n, depth_k, group_size) = dims;
        if rows_m == 0
            || cols_n == 0
            || depth_k == 0
            || group_size == 0
            || !depth_k.is_multiple_of(SIMDGROUP_TILE_DIM)
            || !depth_k.is_multiple_of(group_size)
        {
            return Err(Error::InvalidShape(format!(
                "{ERR_TILED_METAL_BAD_DIMS}: ({rows_m}, {cols_n}, {depth_k}, {group_size})"
            )));
        }
        let u32_per_row = depth_k.div_euclid(NIBBLES_PER_U32);
        let groups_per_row = depth_k.div_euclid(group_size);
        if activations.len() != rows_m.saturating_mul(depth_k)
            || w_q.len() != cols_n.saturating_mul(u32_per_row)
            || scales.len() != cols_n.saturating_mul(groups_per_row)
            || biases.len() != cols_n.saturating_mul(groups_per_row)
            || out_c.len() != rows_m.saturating_mul(cols_n)
        {
            return Err(Error::InvalidShape(ERR_TILED_METAL_BAD_DIMS.to_owned()));
        }

        out_c.fill(0.0);
        for row in 0..rows_m {
            for col in 0..cols_n {
                let mut acc_f32 = 0.0_f32;
                for gk in 0..depth_k {
                    let g_idx = gk.div_euclid(group_size);
                    let w_idx = gk.div_euclid(NIBBLES_PER_U32);
                    let shift = (gk % NIBBLES_PER_U32) * BITS_PER_NIBBLE;
                    let (Some(&a_raw), Some(&word), Some(&sc), Some(&bi)) = (
                        activations.get(row * depth_k + gk),
                        w_q.get(col * u32_per_row + w_idx),
                        scales.get(col * groups_per_row + g_idx),
                        biases.get(col * groups_per_row + g_idx),
                    ) else {
                        continue;
                    };
                    let nib = u8::try_from((word >> shift) & NIBBLE_MASK)
                        .map_err(|err| Error::InvalidShape(err.to_string()))?;
                    let w_raw = f32::from(nib) * sc + bi;
                    let a_op = round_metal_operand(a_raw, scalar, nax_guard);
                    let w_op = round_metal_operand(w_raw, scalar, nax_guard);
                    acc_f32 += a_op * w_op;
                }
                if let Some(dst) = out_c.get_mut(row * cols_n + col) {
                    *dst = acc_f32;
                }
            }
        }
        Ok(())
    }

    fn execute_naive_fp16_accum_nax_qmm(
        activations: &[f32],
        (w_q, scales, biases): (&[u32], &[f32], &[f32]),
        dims: (usize, usize, usize, usize),
        out_c: &mut [f32],
    ) -> Result<()> {
        let (rows_m, cols_n, depth_k, group_size) = dims;
        if rows_m == 0
            || cols_n == 0
            || depth_k == 0
            || group_size == 0
            || !depth_k.is_multiple_of(NIBBLES_PER_U32)
            || !depth_k.is_multiple_of(group_size)
        {
            return Err(Error::InvalidShape(ERR_TILED_METAL_BAD_DIMS.to_owned()));
        }
        let u32_per_row = depth_k.div_euclid(NIBBLES_PER_U32);
        let groups_per_row = depth_k.div_euclid(group_size);
        out_c.fill(0.0);
        for row in 0..rows_m {
            for col in 0..cols_n {
                let mut acc_f16 = half::f16::from_f32(0.0);
                for gk in 0..depth_k {
                    let g_idx = gk.div_euclid(group_size);
                    let w_idx = gk.div_euclid(NIBBLES_PER_U32);
                    let shift = (gk % NIBBLES_PER_U32) * BITS_PER_NIBBLE;
                    let (Some(&a_raw), Some(&word), Some(&sc), Some(&bi)) = (
                        activations.get(row * depth_k + gk),
                        w_q.get(col * u32_per_row + w_idx),
                        scales.get(col * groups_per_row + g_idx),
                        biases.get(col * groups_per_row + g_idx),
                    ) else {
                        continue;
                    };
                    let nib = u8::try_from((word >> shift) & NIBBLE_MASK)
                        .map_err(|err| Error::InvalidShape(err.to_string()))?;
                    let a_h = half::f16::from_f32(a_raw);
                    let w_h = half::f16::from_f32(f32::from(nib) * sc + bi);
                    acc_f16 =
                        half::f16::from_f32(f32::from(acc_f16) + f32::from(a_h) * f32::from(w_h));
                }
                if let Some(dst) = out_c.get_mut(row * cols_n + col) {
                    *dst = f32::from(acc_f16);
                }
            }
        }
        Ok(())
    }

    fn rel_l2_vs_f64(reference: &[f64], actual: &[f32]) -> f64 {
        assert_eq!(reference.len(), actual.len());
        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for (&r, &a) in reference.iter().zip(actual.iter()) {
            let diff = r - f64::from(a);
            err_sq += diff * diff;
            ref_sq += r * r;
        }
        if ref_sq == 0.0 {
            err_sq.sqrt()
        } else {
            (err_sq / ref_sq).sqrt()
        }
    }

    #[test]
    fn apple_a18_g17_nax_overflow_guard_parity_matches_msl_contract() -> Result<()> {
        let f16_plan = MetalSimdgroupTiledPlan {
            tile: MetalSimdgroupTile::Tile32x32,
            scalar: MetalSimdgroupInputScalar::F16,
            packed_sb: true,
            nax_clamp_guard: true,
        };
        let f16_msl = expand_metal_simdgroup_tiled_msl(f16_plan)?;
        validate_metal_simdgroup_tiled_msl(&f16_msl, f16_plan).map_err(Error::Compute)?;

        assert_eq!(
            sanitize_nax_half_operand(f32::NAN).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            sanitize_nax_half_operand(EXTREME_OVERFLOW_MAGNITUDE).to_bits(),
            METAL_NAX_HALF_MAX_FINITE.to_bits()
        );
        assert_eq!(
            sanitize_nax_half_operand(-EXTREME_OVERFLOW_MAGNITUDE).to_bits(),
            (-METAL_NAX_HALF_MAX_FINITE).to_bits()
        );

        let (m, n, k, gs) = (16usize, 16usize, NAX_TEST_K, NAX_TEST_GS);
        let words_per_row = k.div_euclid(NIBBLES_PER_U32);
        let groups_per_row = k.div_euclid(gs);
        let mut rng = RomuDuoJrRand::with_seed(NAX_TEST_SEED);
        let mut acts = vec![0.0_f32; m * k];
        for val in &mut acts {
            let [b0, b1, ..] = rng.next().to_le_bytes();
            let unit = f32::from(u16::from_le_bytes([b0, b1])) / f32::from(u16::MAX);
            *val = LARGE_HIDDEN_MAGNITUDE * (0.5 + unit);
        }
        let w_q = vec![0x7777_7777_u32; n * words_per_row];
        let scales = vec![0.25_f32; n * groups_per_row];
        let biases = vec![0.125_f32; n * groups_per_row];

        let mut naive_out = vec![0.0_f32; m * n];
        execute_naive_fp16_accum_nax_qmm(
            &acts,
            (&w_q, &scales, &biases),
            (m, n, k, gs),
            &mut naive_out,
        )?;
        assert!(
            naive_out.iter().all(|v| v.is_infinite()),
            "naive FP16 NAX accumulator must overflow to Inf on large hidden states"
        );

        let mut ref_out_f64 = vec![0.0_f64; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut sum_f64 = 0.0_f64;
                for gk in 0..k {
                    let g_idx = gk.div_euclid(gs);
                    let w_idx = gk.div_euclid(NIBBLES_PER_U32);
                    let shift = (gk % NIBBLES_PER_U32) * BITS_PER_NIBBLE;
                    let av = acts
                        .get(row * k + gk)
                        .copied()
                        .ok_or_else(|| Error::InvalidShape("acts oob".to_owned()))?;
                    let word = w_q
                        .get(col * words_per_row + w_idx)
                        .copied()
                        .ok_or_else(|| Error::InvalidShape("w_q oob".to_owned()))?;
                    let sc = scales
                        .get(col * groups_per_row + g_idx)
                        .copied()
                        .ok_or_else(|| Error::InvalidShape("scales oob".to_owned()))?;
                    let bi = biases
                        .get(col * groups_per_row + g_idx)
                        .copied()
                        .ok_or_else(|| Error::InvalidShape("biases oob".to_owned()))?;
                    let nib = u8::try_from((word >> shift) & NIBBLE_MASK)
                        .map_err(|e| Error::InvalidShape(e.to_string()))?;
                    sum_f64 += f64::from(av) * (f64::from(nib) * f64::from(sc) + f64::from(bi));
                }
                if let Some(dst) = ref_out_f64.get_mut(row * n + col) {
                    *dst = sum_f64;
                }
            }
        }

        for (scalar, tol) in [
            (MetalSimdgroupInputScalar::F16, REL_L2_TOL_F16),
            (MetalSimdgroupInputScalar::Bf16, REL_L2_TOL_BF16),
            (MetalSimdgroupInputScalar::F32, REL_L2_TOL_F32),
        ] {
            let mut guarded_out = vec![0.0_f32; m * n];
            execute_simdgroup_tiled_qmm_4bit_nax_guarded(
                &acts,
                (&w_q, &scales, &biases),
                (m, n, k, gs),
                scalar,
                true,
                &mut guarded_out,
            )?;
            assert!(
                guarded_out.iter().all(|v| v.is_finite()),
                "guarded {scalar:?} Metal simdgroup output must stay finite"
            );
            let err = rel_l2_vs_f64(&ref_out_f64, &guarded_out);
            assert!(
                err <= tol,
                "guarded {scalar:?} parity rel_l2={err:.6e} exceeded tol={tol:.1e}"
            );
        }

        let mut extreme_acts = acts;
        if let Some(slot) = extreme_acts.get_mut(0) {
            *slot = EXTREME_OVERFLOW_MAGNITUDE;
        }
        if let Some(slot) = extreme_acts.get_mut(1) {
            *slot = f32::NAN;
        }
        let mut extreme_out = vec![0.0_f32; m * n];
        execute_simdgroup_tiled_qmm_4bit_nax_guarded(
            &extreme_acts,
            (&w_q, &scales, &biases),
            (m, n, k, gs),
            MetalSimdgroupInputScalar::F16,
            true,
            &mut extreme_out,
        )?;
        assert!(
            extreme_out.iter().all(|v| v.is_finite()),
            "Apple A18 NAX guard must sanitize extreme >65504 and NaN activations without Inf/NaN"
        );
        Ok(())
    }
}
