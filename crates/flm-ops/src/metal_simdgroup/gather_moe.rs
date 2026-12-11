//! Apple Silicon `simdgroup_matrix<half/bfloat/float>` compacted CSR MoE 4-bit gather GEMM and
//! fused `Gate + Up + SwiGLU` kernel expansion, validation, pre-baked `.metallib` resolution,
//! and per-device pipeline caching (`L196.B`).
//!
//! Shares [`MetalSimdgroupInputScalar`], [`METAL_NAX_HALF_MAX_FINITE`], [`METAL_TILED_WORKGROUP_SIZE`],
//! and [`lookup_prebaked_metallib_for_msl`] with [`super::tiled`] and binds the exact same
//! compacted CSR buffers (`active_tiles`, `token_slot_indices`, stacked/SlotPool 4-bit expert
//! weights, and `indirect_args`) built by `moe_csr_build_buckets_kernel`.

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{Error, Result};
use gpu_compute::{
    BackendKind, BindingType, ComputeDevice, ComputeKernel, DeviceCaps, KernelId, KernelSpec,
};

use super::{
    METAL_NAX_HALF_MAX_FINITE, METAL_TILED_WORKGROUP_SIZE, MetalSimdgroupInputScalar,
    REQUIRED_MSL_INTRINSICS, lookup_prebaked_metallib_for_msl,
};
use crate::kernels::moe_csr::{
    GatherQmmCsrParams, GatherQmmCsrSwigluParams, MOE_CSR_TILE_K, MOE_CSR_TILE_M, MOE_CSR_TILE_N,
};

/// Entry point name for fused `Gate + Up + SwiGLU` CSR MoE in `metal_simdgroup_gather_qmm.tmpl.metal`.
pub const METAL_CSR_SWIGLU_ENTRY_POINT: &str = "gather_qmm_csr_swiglu_4bit_simdgroup_kernel";
/// Entry point name for single-projection CSR MoE in `metal_simdgroup_gather_qmm.tmpl.metal`.
pub const METAL_CSR_QMM_ENTRY_POINT: &str = "gather_qmm_csr_4bit_simdgroup_kernel";

/// Kernel ID for Apple Metal `simdgroup_matrix` single-projection CSR MoE (`down_proj` / unpacked).
pub const ID_GATHER_QMM_CSR_METAL: KernelId = KernelId::new("gather_qmm_csr_4bit_metal");
/// Kernel ID for Apple Metal `simdgroup_matrix` fused `Gate + Up + SwiGLU` CSR MoE.
pub const ID_GATHER_QMM_CSR_SWIGLU_METAL: KernelId =
    KernelId::new("gather_qmm_csr_swiglu_4bit_metal");

/// Inline constant struct size (`sizeof(GatherQmmCsrParams)` = `64` B).
pub const METAL_CSR_QMM_PARAMS_BYTES: u32 = 64;
/// Inline constant struct size (`sizeof(GatherQmmCsrSwigluParams)` = `72` B).
pub const METAL_CSR_SWIGLU_PARAMS_BYTES: u32 = 72;

const _: () = assert!(size_of::<GatherQmmCsrParams>() == METAL_CSR_QMM_PARAMS_BYTES as usize);
const _: () =
    assert!(size_of::<GatherQmmCsrSwigluParams>() == METAL_CSR_SWIGLU_PARAMS_BYTES as usize);

/// Bank-conflict-padded weight tile row stride (`32 + 8 = 40` elements) in threadgroup memory.
pub const METAL_CSR_TILE_W_STRIDE: u32 = MOE_CSR_TILE_N + 8;

const SUPPORTED_GROUP_SIZE_32: u32 = 32;
const SUPPORTED_GROUP_SIZE_64: u32 = 64;

/// `[in_x, active_tiles, token_slot_indices, gate_w_q, gate_sb, up_w_q, up_sb, out_act]`.
pub const METAL_CSR_SWIGLU_FLAT_BINDINGS: [BindingType; 8] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];

/// `[in_x, active_tiles, token_slot_indices, w_q(arena), out_act, expert_to_slot_buf]`.
pub const METAL_CSR_SWIGLU_SLOT_POOL_BINDINGS: [BindingType; 6] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
    BindingType::StorageReadOnly,
];

/// `[in_x, active_tiles, token_slot_indices, w_q, packed_sb, out_y]`.
pub const METAL_CSR_QMM_FLAT_PACKED_BINDINGS: [BindingType; 6] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];

/// `[in_x, active_tiles, token_slot_indices, w_q, packed_sb, out_y, expert_to_slot_buf]`.
pub const METAL_CSR_QMM_SLOT_PACKED_BINDINGS: [BindingType; 7] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
    BindingType::StorageReadOnly,
];

/// `[in_x, active_tiles, token_slot_indices, w_q, scales, biases, out_y]`.
pub const METAL_CSR_QMM_FLAT_SEPARATE_BINDINGS: [BindingType; 7] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];

/// `[in_x, active_tiles, token_slot_indices, w_q, scales, biases, out_y, expert_to_slot_buf]`.
pub const METAL_CSR_QMM_SLOT_SEPARATE_BINDINGS: [BindingType; 8] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
    BindingType::StorageReadOnly,
];

const ERR_CSR_METAL_CACHE_POISONED: &str = "metal_simdgroup CSR MoE kernel cache poisoned";
const ERR_CSR_METAL_UNSUPPORTED: &str =
    "Apple Metal indirect simdgroup_matrix CSR MoE unavailable on compute device";
const ERR_CSR_METAL_GROUP_SIZE: &str = "Metal CSR MoE requires quant group_size in {32, 64}";

/// Kernel mode inside `metal_simdgroup_gather_qmm.tmpl.metal` (`L196.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalCsrMoeMode {
    /// Single-projection gathered 4-bit CSR GEMM (`down_proj`, or unpacked `gate_proj`/`up_proj`).
    SingleProjection,
    /// Fused `SiLU(x @ W_gate^T) * (x @ W_up^T)` gathered 4-bit CSR GEMM.
    FusedGateUpSwiglu,
}

impl MetalCsrMoeMode {
    /// Entry-point function name in `metal_simdgroup_gather_qmm.tmpl.metal`.
    #[must_use]
    pub const fn entry_point(self) -> &'static str {
        match self {
            Self::SingleProjection => METAL_CSR_QMM_ENTRY_POINT,
            Self::FusedGateUpSwiglu => METAL_CSR_SWIGLU_ENTRY_POINT,
        }
    }

    /// Canonical [`KernelId`] for this CSR MoE kernel mode.
    #[must_use]
    pub const fn kernel_id(self) -> KernelId {
        match self {
            Self::SingleProjection => ID_GATHER_QMM_CSR_METAL,
            Self::FusedGateUpSwiglu => ID_GATHER_QMM_CSR_SWIGLU_METAL,
        }
    }

    /// Inline constant (`constant Params&`) byte length for this kernel mode.
    #[must_use]
    pub const fn params_size_bytes(self) -> u32 {
        match self {
            Self::SingleProjection => METAL_CSR_QMM_PARAMS_BYTES,
            Self::FusedGateUpSwiglu => METAL_CSR_SWIGLU_PARAMS_BYTES,
        }
    }
}

/// Complete specialization descriptor for `metal_simdgroup_gather_qmm.tmpl.metal` (`L196.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MetalCsrMoePlan {
    /// Single-projection vs. fused `Gate + Up + SwiGLU`.
    pub mode: MetalCsrMoeMode,
    /// `simdgroup_matrix` input operand precision (`half`, `bfloat`, or `float`; FP32 accumulator).
    pub scalar: MetalSimdgroupInputScalar,
    /// Affine 4-bit quantization group size (`32` or `64`).
    pub group_size: u32,
    /// True when weights live in a windowed streaming `SlotPool` arena.
    pub with_slot_pool: bool,
    /// True when flat scales/biases are packed `bf16x2` (`u32`), false for separate `f32` buffers.
    pub packed_sb: bool,
    /// True when Apple A18 (`g17`) NAX `isnan` + `[-65504.0, 65504.0]` clamping is active.
    pub nax_clamp_guard: bool,
}

impl MetalCsrMoePlan {
    /// Exact ordered group-0 storage [`BindingType`] slice matching `[[buffer(0..K)]]`.
    ///
    /// The uniform parameter struct is always bound at `[[buffer(K)]]` (`K = self.bindings().len()`).
    #[must_use]
    pub const fn bindings(self) -> &'static [BindingType] {
        match (self.mode, self.with_slot_pool, self.packed_sb) {
            (MetalCsrMoeMode::FusedGateUpSwiglu, false, _) => &METAL_CSR_SWIGLU_FLAT_BINDINGS,
            (MetalCsrMoeMode::FusedGateUpSwiglu, true, _) => &METAL_CSR_SWIGLU_SLOT_POOL_BINDINGS,
            (MetalCsrMoeMode::SingleProjection, false, true) => &METAL_CSR_QMM_FLAT_PACKED_BINDINGS,
            (MetalCsrMoeMode::SingleProjection, true, true) => &METAL_CSR_QMM_SLOT_PACKED_BINDINGS,
            (MetalCsrMoeMode::SingleProjection, false, false) => {
                &METAL_CSR_QMM_FLAT_SEPARATE_BINDINGS
            }
            (MetalCsrMoeMode::SingleProjection, true, false) => {
                &METAL_CSR_QMM_SLOT_SEPARATE_BINDINGS
            }
        }
    }

    /// Exact static threadgroup memory byte footprint of this specialization (`L196.B`).
    ///
    /// Stays `<= 10,320 B` for `half`/`bfloat` and `<= 16,464 B` for `float`, well inside Apple's
    /// `32 KiB` threadgroup memory budget so multiple threadgroups run concurrently per GPU core.
    #[must_use]
    pub const fn threadgroup_memory_bytes(self) -> usize {
        let scalar_bytes = match self.scalar {
            MetalSimdgroupInputScalar::F16 | MetalSimdgroupInputScalar::Bf16 => 2,
            MetalSimdgroupInputScalar::F32 => 4,
        };
        let meta_and_slots = 16 + (MOE_CSR_TILE_M as usize) * 4;
        let tile_a = (MOE_CSR_TILE_M as usize) * (MOE_CSR_TILE_K as usize) * scalar_bytes;
        let tile_w = (MOE_CSR_TILE_K as usize) * (METAL_CSR_TILE_W_STRIDE as usize) * scalar_bytes;
        let tile_c = (MOE_CSR_TILE_M as usize) * (MOE_CSR_TILE_N as usize) * 4;
        match self.mode {
            MetalCsrMoeMode::SingleProjection => meta_and_slots + tile_a + tile_w + tile_c,
            MetalCsrMoeMode::FusedGateUpSwiglu => meta_and_slots + tile_a + 2 * tile_w + 2 * tile_c,
        }
    }
}

/// Selects the optimal [`MetalCsrMoePlan`] for `(caps, mode, group_size, with_slot_pool, packed_sb)`.
#[must_use]
pub const fn select_metal_csr_moe_plan(
    caps: &DeviceCaps,
    mode: MetalCsrMoeMode,
    group_size: u32,
    with_slot_pool: bool,
    packed_sb: bool,
) -> MetalCsrMoePlan {
    let scalar = if caps.supports_shader_bfloat16 {
        MetalSimdgroupInputScalar::Bf16
    } else if caps.supports_f16 {
        MetalSimdgroupInputScalar::F16
    } else {
        MetalSimdgroupInputScalar::F32
    };
    let effective_packed = match mode {
        MetalCsrMoeMode::FusedGateUpSwiglu => true,
        MetalCsrMoeMode::SingleProjection => packed_sb,
    };
    MetalCsrMoePlan {
        mode,
        scalar,
        group_size,
        with_slot_pool,
        packed_sb: effective_packed,
        nax_clamp_guard: true,
    }
}

/// Returns `true` when `device` supports zero-copy indirect-dispatched Apple Metal
/// `simdgroup_matrix` CSR MoE kernels for `group_size` (`L196.B`).
#[must_use]
pub fn can_use_metal_csr_moe(device: &dyn ComputeDevice, group_size: u32) -> bool {
    let valid_gs = group_size == SUPPORTED_GROUP_SIZE_32 || group_size == SUPPORTED_GROUP_SIZE_64;
    let max_bindings = device.caps().max_bindings_per_dispatch as usize;
    valid_gs
        && device.backend_kind() == BackendKind::Wgpu
        && device.caps().has_metal_objects()
        && device.supports_msl()
        && max_bindings >= METAL_CSR_SWIGLU_FLAT_BINDINGS.len()
}

/// Expands `crates/flm-ops/shaders/metal_simdgroup_gather_qmm.tmpl.metal` for `plan` (`L196.B`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on unsupported `group_size` or [`Error::Compute`] if expansion fails.
pub fn expand_metal_csr_moe_msl(plan: MetalCsrMoePlan) -> Result<String> {
    use crate::shader::metal_simdgroup_gather_qmm as sh;
    let gs_enum = match plan.group_size {
        SUPPORTED_GROUP_SIZE_32 => sh::QuantGroupSize::V32,
        SUPPORTED_GROUP_SIZE_64 => sh::QuantGroupSize::V64,
        other => {
            return Err(Error::InvalidShape(format!(
                "{ERR_CSR_METAL_GROUP_SIZE}: got {other}"
            )));
        }
    };
    let scalar_enum = match plan.scalar {
        MetalSimdgroupInputScalar::F32 => sh::InputScalar::F32,
        MetalSimdgroupInputScalar::F16 => sh::InputScalar::F16,
        MetalSimdgroupInputScalar::Bf16 => sh::InputScalar::Bf16,
    };
    let tpl = sh::Params::builder()
        .input_scalar(scalar_enum)
        .fused_swiglu(plan.mode == MetalCsrMoeMode::FusedGateUpSwiglu)
        .quant_group_size(gs_enum)
        .with_slot_pool(plan.with_slot_pool)
        .packed_sb(plan.packed_sb)
        .nax_clamp_guard(plan.nax_clamp_guard)
        .build()
        .template();
    tpl.expand_for(wgsl_tmpl::TargetDialect::Msl)
        .map(wgsl_tmpl::ExpandedShader::into_string)
        .map_err(|err| {
            Error::Compute(format!(
                "expand metal_simdgroup_gather_qmm.tmpl.metal: {err}"
            ))
        })
}

/// Validates an expanded `metal_simdgroup_gather_qmm.tmpl.metal` source string (`L196.B`).
///
/// Checks balanced braces, required `simdgroup_matrix` intrinsics, FP32 accumulation, Apple A18
/// (`g17`) NAX clamp constants, and exact contiguous `[[buffer(0..=K)]]` bindings.
///
/// # Errors
/// Returns a descriptive diagnostic string if any structural or binding invariant fails.
pub fn validate_metal_csr_moe_msl(
    msl_source: &str,
    plan: MetalCsrMoePlan,
) -> std::result::Result<(), String> {
    let ep = plan.mode.entry_point();
    if !msl_source.contains(ep) {
        return Err(format!("CSR MoE MSL missing entry point `{ep}`"));
    }
    check_balanced_braces(msl_source)?;
    for intrinsic in REQUIRED_MSL_INTRINSICS {
        if !msl_source.contains(intrinsic) {
            return Err(format!(
                "CSR MoE MSL missing required intrinsic `{intrinsic}`"
            ));
        }
    }
    let expected_alias = format!("using InputScalar = {};", plan.scalar.msl_type_name());
    if !msl_source.contains(&expected_alias) {
        return Err(format!(
            "CSR MoE MSL missing expected scalar alias `{expected_alias}`"
        ));
    }
    let expected_gs = format!("constant uint QUANT_GROUP_SIZE = {}u;", plan.group_size);
    if !msl_source.contains(&expected_gs) {
        return Err(format!(
            "CSR MoE MSL missing group-size constant `{expected_gs}`"
        ));
    }
    if !msl_source.contains("simdgroup_matrix<float, 8, 8>") {
        return Err(
            "CSR MoE MSL must accumulate in FP32 `simdgroup_matrix<float, 8, 8>`".to_owned(),
        );
    }
    if plan.nax_clamp_guard && !msl_source.contains("isnan(val)") {
        return Err("CSR MoE MSL missing Apple A18 NAX NaN guard".to_owned());
    }
    let expected_nax = format!("METAL_NAX_HALF_MAX_FINITE = {METAL_NAX_HALF_MAX_FINITE:.1}f;");
    if plan.nax_clamp_guard
        && plan.scalar == MetalSimdgroupInputScalar::F16
        && !msl_source.contains(&expected_nax)
    {
        return Err(format!(
            "CSR MoE f16 MSL missing Apple A18 NAX clamp constant `{expected_nax}`"
        ));
    }
    let storage_count = plan.bindings().len();
    for idx in 0..=storage_count {
        let attr = format!("[[buffer({idx})]]");
        if !msl_source.contains(&attr) {
            return Err(format!("CSR MoE MSL missing expected binding `{attr}`"));
        }
    }
    let unexpected = format!("[[buffer({})]]", storage_count + 1);
    if msl_source.contains(&unexpected) {
        return Err(format!(
            "CSR MoE MSL contains out-of-range binding `{unexpected}` (expected 0..={storage_count})"
        ));
    }
    let params_attr = format!("params [[buffer({storage_count})]]");
    if !msl_source.contains(&params_attr) {
        return Err(format!(
            "CSR MoE MSL must bind constant params at `{params_attr}`"
        ));
    }
    Ok(())
}

fn check_balanced_braces(source: &str) -> std::result::Result<(), String> {
    let mut depth = 0i32;
    for ch in source.chars() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth < 0 {
                    return Err("unmatched closing brace `}` in expanded MSL".to_owned());
                }
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(format!(
            "unbalanced braces in expanded MSL (residual depth {depth})"
        ));
    }
    Ok(())
}

/// Builds a [`KernelSpec`] for `plan`, preferring a build-time pre-baked `KernelSource::Metallib`
/// when available and falling back to `KernelSource::Msl` cross-OS (`L196.B`).
#[must_use]
pub fn build_metal_csr_moe_spec(plan: MetalCsrMoePlan, expanded_msl: &str) -> KernelSpec<'_> {
    let kid = plan.mode.kernel_id();
    let ep = plan.mode.entry_point();
    let bindings = plan.bindings();
    let wg = [METAL_TILED_WORKGROUP_SIZE, 1, 1];
    let push_bytes = plan.mode.params_size_bytes();
    if let Some(prebaked) = lookup_prebaked_metallib_for_msl(expanded_msl)
        && let Some(bytes) = prebaked.metallib_bytes
    {
        return KernelSpec::from_metallib(kid, bytes, bindings, wg)
            .with_entry_point(ep)
            .with_push_constant_size(push_bytes);
    }
    KernelSpec::from_msl(kid, expanded_msl, bindings, wg)
        .with_entry_point(ep)
        .with_push_constant_size(push_bytes)
}

struct CachedMetalCsrMoeKernel {
    device: Weak<dyn ComputeDevice>,
    plan: MetalCsrMoePlan,
    kernel: Arc<dyn ComputeKernel>,
}

fn get_or_compile_metal_csr_moe_plan(
    device: &Arc<dyn ComputeDevice>,
    plan: MetalCsrMoePlan,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedMetalCsrMoeKernel>>> = OnceLock::new();
    if !can_use_metal_csr_moe(device.as_ref(), plan.group_size) {
        return Err(Error::Compute(ERR_CSR_METAL_UNSUPPORTED.to_owned()));
    }
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let mut entries = mutex
            .lock()
            .map_err(|err| Error::Compute(format!("{ERR_CSR_METAL_CACHE_POISONED}: {err}")))?;
        entries.retain(|e| e.device.strong_count() > 0);
        if let Some(hit) = entries.iter().find_map(|e| {
            (e.plan == plan && e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device)))
                .then(|| Arc::clone(&e.kernel))
        }) {
            return Ok(hit);
        }
    }

    let expanded = expand_metal_csr_moe_msl(plan)?;
    validate_metal_csr_moe_msl(&expanded, plan).map_err(Error::Compute)?;
    let spec = build_metal_csr_moe_spec(plan, &expanded);
    let compiled = device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile Metal CSR MoE kernel: {err}")))?;

    let mut entries = mutex
        .lock()
        .map_err(|err| Error::Compute(format!("{ERR_CSR_METAL_CACHE_POISONED}: {err}")))?;
    entries.retain(|e| e.device.strong_count() > 0);
    if let Some(hit) = entries.iter().find_map(|e| {
        (e.plan == plan && e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device)))
            .then(|| Arc::clone(&e.kernel))
    }) {
        return Ok(hit);
    }
    entries.push(CachedMetalCsrMoeKernel {
        device: Arc::downgrade(device),
        plan,
        kernel: Arc::clone(&compiled),
    });
    drop(entries);
    Ok(compiled)
}

/// Compiles (or fetches from cache) the Apple Metal `simdgroup_matrix` fused `Gate + Up + SwiGLU`
/// compacted CSR MoE kernel on `device` (`L196.B`).
///
/// # Errors
/// Returns [`Error`] if `device` lacks Apple Metal support, `group_size` is invalid, or compilation fails.
pub fn compile_metal_csr_swiglu_kernel(
    device: &Arc<dyn ComputeDevice>,
    group_size: u32,
    with_slot_pool: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    let plan = select_metal_csr_moe_plan(
        device.caps(),
        MetalCsrMoeMode::FusedGateUpSwiglu,
        group_size,
        with_slot_pool,
        true,
    );
    get_or_compile_metal_csr_moe_plan(device, plan)
}

/// Compiles (or fetches from cache) the Apple Metal `simdgroup_matrix` single-projection compacted
/// CSR MoE kernel (`down_proj` or unpacked `gate`/`up`) on `device` (`L196.B`).
///
/// # Errors
/// Returns [`Error`] if `device` lacks Apple Metal support, `group_size` is invalid, or compilation fails.
pub fn compile_metal_csr_qmm_kernel(
    device: &Arc<dyn ComputeDevice>,
    group_size: u32,
    with_slot_pool: bool,
    packed_sb: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    let plan = select_metal_csr_moe_plan(
        device.caps(),
        MetalCsrMoeMode::SingleProjection,
        group_size,
        with_slot_pool,
        packed_sb,
    );
    get_or_compile_metal_csr_moe_plan(device, plan)
}
