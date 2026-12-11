//! Cross-family hot-kernel fast-path routing, BF16 `SPV_KHR_bfloat16` + `SPV_KHR_cooperative_matrix`
//! SPIR-V 1.6 generation (`CoopMat16`), and `mla_prefill`/`kda_chunk` fast-path strategy routing (`L188.K`).

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{Error, Result};
use gpu_compute::{
    Binding, BindingType, CommandStream, ComputeDevice, ComputeKernel, DeviceCaps, Dispatch,
    KernelId, KernelSpec, MailboxSupport, StorageBindingPolicy,
};

use super::{
    COOP_MATRIX_ACCUM_FLAG_BIT, COOP_MATRIX_ENTRY_POINT, COOP_MATRIX_PUSH_CONSTANT_BYTES,
    COOP_MATRIX_TILE_M, COOP_MATRIX_TILE_N, CoopMatrixQmmProvider,
    build_coop_matrix_qmm_packed_spirv_words, can_record_coop_matrix_packed,
    is_supported_coop_matrix_subgroup_size, push_spv, record_coop_matrix_packed_bindings,
    record_coop_matrix_separate_bindings, validate_coop_matrix_packed_spirv_words,
};
use crate::{
    metal_simdgroup::{
        METAL_TILED_MIN_DIM, MetalSimdgroupInputScalar, MetalSimdgroupTile,
        select_metal_simdgroup_tiled_plan,
    },
    registry::{COOPMAT_MIN_M, MatmulPlan},
};

/// Kernel identifier for BF16 `SPV_KHR_bfloat16` + `SPV_KHR_cooperative_matrix` packed QMM (`L188.K`).
pub const ID_QMM_BF16_PACKED: KernelId = KernelId::new("qmm_4bit_bf16_packed");

/// SPIR-V capability `BFloat16TypeKHR` (`SPV_KHR_bfloat16`, `5116`).
pub const SPIRV_CAP_BFLOAT16_TYPE_KHR: u32 = 5116;
/// SPIR-V capability `BFloat16CooperativeMatrixKHR` (`SPV_KHR_bfloat16`, `5118`).
pub const SPIRV_CAP_BFLOAT16_COOPMAT_KHR: u32 = 5118;
/// SPIR-V `FPEncoding` literal for `BFloat16KHR` (`0`) in `OpTypeFloat 16 0`.
pub const SPIRV_FP_ENCODING_BFLOAT16_KHR: u32 = 0;

const OP_EXTENSION: u32 = 10;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_FLOAT: u32 = 22;
const SPIRV_CAP_FLOAT16: u32 = 9;

const COOP_MATRIX_TILE_M_U32: u32 = 16;
const COOP_MATRIX_TILE_N_U32: u32 = 16;
const MLA_COOPMAT_MIN_SEQ: usize = 16;
const KDA_COOPMAT_MIN_CHUNK: usize = 16;
const QMV_REG_CACHE_MAX_IN_FEATURES: usize = 1024;
const MLA_DEFAULT_TILE_Q: u32 = 4;

const COOP_MATRIX_PACKED_BINDINGS: [BindingType; 4] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];

const ERR_BF16_CACHE_POISONED: &str = "coop_matrix_qmm bf16 kernel cache poisoned";
const ERR_BF16_UNSUPPORTED: &str =
    "VK_KHR_cooperative_matrix + VK_KHR_shader_bfloat16 not supported on compute device";
const ERR_FAST_COOP_BAD_DIMS: &str = "invalid dimensions for cooperative matrix fast-path QMM";

/// Matrix operand precision selected for Vulkan cooperative-matrix MMA (`L188.K`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoopMatrixPrecision {
    /// IEEE-754 `float16_t` operands with FP32 accumulator (`VK_KHR_cooperative_matrix`).
    F16,
    /// Brain floating point `bfloat16_t` operands with FP32 accumulator (`SPV_KHR_bfloat16`).
    Bf16,
}

/// Selects BF16 cooperative matrix when `VK_KHR_shader_bfloat16` is advertised, else FP16 (`L188.K`).
#[must_use]
pub const fn select_coop_matrix_precision(caps: &DeviceCaps) -> CoopMatrixPrecision {
    if caps.supports_shader_bfloat16 {
        CoopMatrixPrecision::Bf16
    } else {
        CoopMatrixPrecision::F16
    }
}

/// Expands `crates/flm-ops/shaders/coop_matrix_qmm.tmpl.glsl` via `wgsl-tmpl` (`TargetDialect::Glsl`)
/// for `(precision, sg_size, packed_sb)` (`L188.K`).
///
/// # Errors
/// Returns [`Error::Compute`] if `sg_size` is not in `{16, 32, 64}` or expansion fails.
pub fn expand_coop_matrix_glsl(
    precision: CoopMatrixPrecision,
    sg_size: u32,
    packed_sb: bool,
) -> Result<String> {
    let sg_enum = match sg_size {
        16 => crate::shader::coop_matrix_qmm::SubgroupSize::V16,
        32 => crate::shader::coop_matrix_qmm::SubgroupSize::V32,
        64 => crate::shader::coop_matrix_qmm::SubgroupSize::V64,
        other => {
            return Err(Error::Compute(format!(
                "unsupported coop_matrix_qmm subgroup size {other} (expected 16, 32, or 64)"
            )));
        }
    };
    let scalar = match precision {
        CoopMatrixPrecision::F16 => crate::shader::coop_matrix_qmm::CoopScalar::F16,
        CoopMatrixPrecision::Bf16 => crate::shader::coop_matrix_qmm::CoopScalar::Bf16,
    };
    let tpl = crate::shader::coop_matrix_qmm::Params::builder()
        .coop_scalar(scalar)
        .subgroup_size(sg_enum)
        .packed_sb(packed_sb)
        .build()
        .template();
    tpl.expand_for(wgsl_tmpl::TargetDialect::Glsl)
        .map(wgsl_tmpl::ExpandedShader::into_string)
        .map_err(|err| Error::Compute(format!("expand coop_matrix_qmm.tmpl.glsl: {err}")))
}

/// Builds a SPIR-V 1.6 `SPV_KHR_cooperative_matrix` + `SPV_KHR_bfloat16` packed 4-bit QMM
/// binary for `sg_size` in `{16, 32, 64}` (`L188.K`).
///
/// Upgrades `OpCapability Float16` -> `BFloat16TypeKHR` + `BFloat16CooperativeMatrixKHR`,
/// declares `OpExtension "SPV_KHR_bfloat16"`, and encodes `OpTypeFloat %5 16 BFloat16KHR` while
/// preserving the FP32 accumulator (`%6`), `PackedBf16x2` bitcast unpack, and bit-31 `accumulate`.
#[must_use]
pub fn build_coop_matrix_qmm_bf16_packed_spirv_words(sg_size: u32) -> Vec<u32> {
    let base = build_coop_matrix_qmm_packed_spirv_words(sg_size);
    let mut out = Vec::with_capacity(base.len().saturating_add(16));
    if let Some(hdr) = base.get(..5) {
        out.extend_from_slice(hdr);
    }
    let mut idx = 5_usize;
    let mut inserted_ext = false;
    while let Some(&word) = base.get(idx) {
        let wc = match usize::try_from(word >> 16) {
            Ok(val) if val > 0 => val,
            Ok(_) => break,
            Err(err) => {
                tracing::trace!(error = %err, idx, "bf16 SPIR-V word count overflow");
                break;
            }
        };
        let op = word & 0xFFFF;
        let Some(inst) = base
            .get(idx..idx.saturating_add(wc))
            .filter(|s| !s.is_empty())
        else {
            break;
        };
        if op == OP_CAPABILITY && inst.get(1) == Some(&SPIRV_CAP_FLOAT16) {
            push_spv(&mut out, OP_CAPABILITY, &[SPIRV_CAP_BFLOAT16_TYPE_KHR]);
            push_spv(&mut out, OP_CAPABILITY, &[SPIRV_CAP_BFLOAT16_COOPMAT_KHR]);
        } else if op == OP_EXTENSION && !inserted_ext {
            out.extend_from_slice(inst);
            push_spv(
                &mut out,
                OP_EXTENSION,
                &[
                    u32::from_le_bytes(*b"SPV_"),
                    u32::from_le_bytes(*b"KHR_"),
                    u32::from_le_bytes(*b"bflo"),
                    u32::from_le_bytes(*b"at16"),
                    0,
                ],
            );
            inserted_ext = true;
        } else if op == OP_TYPE_FLOAT && inst.get(1) == Some(&5) && inst.get(2) == Some(&16) {
            push_spv(
                &mut out,
                OP_TYPE_FLOAT,
                &[5, 16, SPIRV_FP_ENCODING_BFLOAT16_KHR],
            );
        } else {
            out.extend_from_slice(inst);
        }
        idx = idx.saturating_add(wc);
    }
    out
}

/// Validates a `SPV_KHR_bfloat16` + `SPV_KHR_cooperative_matrix` packed SPIR-V 1.6 module (`L188.K`).
///
/// # Errors
/// Returns a diagnostic if any BF16 capability, extension, `OpTypeFloat 16 BFloat16KHR`, or
/// structural cooperative-matrix section is missing.
pub fn validate_coop_matrix_bf16_packed_spirv_words(
    words: &[u32],
    expected_sg_size: u32,
) -> std::result::Result<(), String> {
    validate_coop_matrix_packed_spirv_words(words, expected_sg_size)?;
    let mut saw_bf16_type_cap = false;
    let mut saw_bf16_coop_cap = false;
    let mut saw_bf16_ext = false;
    let mut saw_bf16_float_encoding = false;
    let mut idx = 5_usize;
    while let Some(&word) = words.get(idx) {
        let wc = usize::try_from(word >> 16)
            .map_err(|err| format!("bf16 SPIR-V wc overflow at {idx}: {err}"))?;
        let op = word & 0xFFFF;
        let Some(inst) = words
            .get(idx..idx.saturating_add(wc))
            .filter(|s| !s.is_empty())
        else {
            return Err(format!("malformed bf16 SPIR-V instruction at {idx}"));
        };
        match (op, inst) {
            (OP_CAPABILITY, &[_, SPIRV_CAP_BFLOAT16_TYPE_KHR, ..]) => saw_bf16_type_cap = true,
            (OP_CAPABILITY, &[_, SPIRV_CAP_BFLOAT16_COOPMAT_KHR, ..]) => saw_bf16_coop_cap = true,
            (OP_EXTENSION, &[_, w0, w1, w2, w3, ..])
                if w0 == u32::from_le_bytes(*b"SPV_")
                    && w1 == u32::from_le_bytes(*b"KHR_")
                    && w2 == u32::from_le_bytes(*b"bflo")
                    && w3 == u32::from_le_bytes(*b"at16") =>
            {
                saw_bf16_ext = true;
            }
            (OP_TYPE_FLOAT, &[_, 5, 16, SPIRV_FP_ENCODING_BFLOAT16_KHR]) => {
                saw_bf16_float_encoding = true;
            }
            _ => {}
        }
        idx = idx.saturating_add(wc);
    }
    if !saw_bf16_type_cap || !saw_bf16_coop_cap || !saw_bf16_ext || !saw_bf16_float_encoding {
        return Err(format!(
            "incomplete SPV_KHR_bfloat16 coopmat SPIR-V (type_cap={saw_bf16_type_cap}, coop_cap={saw_bf16_coop_cap}, ext={saw_bf16_ext}, fp_enc={saw_bf16_float_encoding})"
        ));
    }
    Ok(())
}

struct CachedBf16CoopKernel {
    device: Weak<dyn ComputeDevice>,
    sg_size: u32,
    kernel: Arc<dyn ComputeKernel>,
}

fn get_or_compile_bf16_coop_packed_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedBf16CoopKernel>>> = OnceLock::new();
    let caps = device.caps();
    let sg_size = caps.subgroup.subgroup_size;
    if !is_supported_coop_matrix_subgroup_size(sg_size) {
        return Err(Error::Compute(format!(
            "unsupported cooperative matrix subgroup size {sg_size}"
        )));
    }
    if !caps.supports_shader_bfloat16 || !caps.has_cooperative_matrix() {
        return Err(Error::Compute(ERR_BF16_UNSUPPORTED.to_owned()));
    }
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let mut entries = mutex
            .lock()
            .map_err(|err| Error::Compute(format!("{ERR_BF16_CACHE_POISONED}: {err}")))?;
        entries.retain(|entry| entry.device.strong_count() > 0);
        if let Some(hit) = entries.iter().find_map(|entry| {
            (entry.sg_size == sg_size
                && entry
                    .device
                    .upgrade()
                    .is_some_and(|live| Arc::ptr_eq(&live, device)))
            .then(|| Arc::clone(&entry.kernel))
        }) {
            return Ok(hit);
        }
    }

    let glsl_ref = expand_coop_matrix_glsl(CoopMatrixPrecision::Bf16, sg_size, true)?;
    let glsl_fp = wgsl_tmpl::source_fingerprint(&glsl_ref);
    let words = build_coop_matrix_qmm_bf16_packed_spirv_words(sg_size);
    validate_coop_matrix_bf16_packed_spirv_words(&words, sg_size).map_err(Error::Compute)?;
    let spec = KernelSpec::from_spirv(
        ID_QMM_BF16_PACKED,
        &words,
        &COOP_MATRIX_PACKED_BINDINGS,
        [sg_size, 1, 1],
    )
    .with_entry_point(COOP_MATRIX_ENTRY_POINT)
    .with_push_constant_size(COOP_MATRIX_PUSH_CONSTANT_BYTES);
    let compiled = device.compile(&spec).map_err(|err| {
        Error::Compute(format!(
            "compile {} (glsl_fp=0x{glsl_fp:016x}): {err}",
            ID_QMM_BF16_PACKED.as_str()
        ))
    })?;
    tracing::debug!(
        kernel = ID_QMM_BF16_PACKED.as_str(),
        sg_size,
        glsl_fingerprint = glsl_fp,
        "compiled SPV_KHR_bfloat16 cooperative-matrix packed QMM kernel"
    );

    let mut entries = mutex
        .lock()
        .map_err(|err| Error::Compute(format!("{ERR_BF16_CACHE_POISONED}: {err}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0);
    if let Some(hit) = entries.iter().find_map(|entry| {
        (entry.sg_size == sg_size
            && entry
                .device
                .upgrade()
                .is_some_and(|live| Arc::ptr_eq(&live, device)))
        .then(|| Arc::clone(&entry.kernel))
    }) {
        return Ok(hit);
    }
    entries.push(CachedBf16CoopKernel {
        device: Arc::downgrade(device),
        sg_size,
        kernel: Arc::clone(&compiled),
    });
    drop(entries);
    Ok(compiled)
}

/// Records the optimal `VK_KHR_cooperative_matrix` 4-bit packed QMM kernel onto `stream`, routing:
/// - `SPV_KHR_bfloat16` + `SPV_KHR_cooperative_matrix` (`CoopMat16`) when `caps.supports_shader_bfloat16`,
/// - `SPV_KHR_cooperative_matrix` FP16 (`CoopMat16`) otherwise (`L188.K`).
///
/// Always reports honest [`MatmulPlan::CoopMat16`] until a real `SPV_NV_cooperative_matrix2`
/// (`OpCooperativeMatrixLoadTensorNV`) SPIR-V kernel exists.
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if hardware/alignment checks or recording fail.
pub fn record_coop_matrix_fast_packed_bindings(
    stream: &mut CommandStream,
    device: &Arc<dyn ComputeDevice>,
    bindings: [&dyn Binding; 4],
    dims: (usize, usize, usize, usize),
    accumulate: bool,
) -> Result<MatmulPlan> {
    let caps = device.caps();
    let sg_size = caps.subgroup.subgroup_size;
    let (m, n, k, group_size) = dims;
    let shape_aligned = m > 0
        && n > 0
        && k > 0
        && group_size > 0
        && m.is_multiple_of(COOP_MATRIX_TILE_M)
        && n.is_multiple_of(COOP_MATRIX_TILE_N)
        && k.is_multiple_of(super::COOP_MATRIX_TILE_K)
        && k.is_multiple_of(group_size);
    if !shape_aligned || !is_supported_coop_matrix_subgroup_size(sg_size) {
        return Err(Error::InvalidShape(format!(
            "{ERR_FAST_COOP_BAD_DIMS}: ({m}, {n}, {k}, {group_size}, sg={sg_size})"
        )));
    }
    let precision = select_coop_matrix_precision(caps);
    if precision == CoopMatrixPrecision::Bf16
        && caps.has_cooperative_matrix()
        && caps.supports_shader_bfloat16
    {
        let to_u32 = |v: usize| u32::try_from(v).map_err(|e| Error::InvalidShape(e.to_string()));
        let m_u32 = to_u32(m)?;
        let n_u32 = to_u32(n)?;
        let k_u32 = to_u32(k)?;
        let gs_u32 = to_u32(group_size)?;
        let n_encoded = if accumulate {
            n_u32 | COOP_MATRIX_ACCUM_FLAG_BIT
        } else {
            n_u32
        };
        let params = [m_u32, n_encoded, k_u32, gs_u32];
        let grid = Dispatch::xy(
            gpu_compute::workgroups_for(n_u32, COOP_MATRIX_TILE_N_U32),
            gpu_compute::workgroups_for(m_u32, COOP_MATRIX_TILE_M_U32),
        );
        let kernel = get_or_compile_bf16_coop_packed_kernel(device)?;
        stream
            .dispatch_with(
                kernel.as_ref(),
                grid,
                &bindings,
                bytemuck::bytes_of(&params),
            )
            .map_err(|err| crate::kernels::device_error(&err))?;
        return Ok(MatmulPlan::CoopMat16);
    }
    if !can_record_coop_matrix_packed(device.as_ref(), dims) {
        return Err(Error::InvalidShape(format!(
            "{ERR_FAST_COOP_BAD_DIMS}: ({m}, {n}, {k}, {group_size})"
        )));
    }
    record_coop_matrix_packed_bindings(stream, device, bindings, dims, accumulate)?;
    Ok(MatmulPlan::CoopMat16)
}

/// Records the `VK_KHR_cooperative_matrix` 4-bit `SeparateF32` QMM kernel onto `stream`
/// (`MatmulPlan::CoopMat16`) (`L188.K`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if hardware/alignment checks or recording fail.
pub fn record_coop_matrix_fast_separate_bindings(
    stream: &mut CommandStream,
    device: &Arc<dyn ComputeDevice>,
    bindings: [&dyn Binding; 5],
    dims: (usize, usize, usize, usize),
) -> Result<MatmulPlan> {
    if !can_record_coop_matrix_packed(device.as_ref(), dims) {
        return Err(Error::InvalidShape(format!(
            "{ERR_FAST_COOP_BAD_DIMS}: {dims:?}"
        )));
    }
    record_coop_matrix_separate_bindings(stream, device, bindings, dims)?;
    Ok(MatmulPlan::CoopMat16)
}

/// The 4 runtime-dominating hot operations routed across all GPU families (`L188.K`).
///
/// All remaining ~170 kernels stay strictly single-source portable WGSL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HotKernelOp {
    /// MoE `gather_qmm` / tiled 4-bit prefill GEMM (`gemm_4bit_tiled*` / `mmq_4bit` / `coopmat` / `simdgroup_matrix`).
    GatherQmmTiledGemm,
    /// Multi-token `FlashAttention` `Br x Bc` MLA prefill (`mla_prefill_absorbed` / `attention_gqa_coopmat`).
    MlaPrefillFlashAttn,
    /// Single-token 4-bit packed GEMV & `lm_head` (`qmv_packed` / `rmsnorm_qmv_packed`).
    QmvPackedLmHead,
    /// Parallel chunkwise WY Kimi Delta Attention prefill (`kda_chunkwise_wy` / `kda_chunk_rows`).
    KdaChunkParallelWy,
}

impl HotKernelOp {
    /// All four hot operations governed by `L188.K`.
    pub const ALL: [Self; 4] = [
        Self::GatherQmmTiledGemm,
        Self::MlaPrefillFlashAttn,
        Self::QmvPackedLmHead,
        Self::KdaChunkParallelWy,
    ];
}

/// Deterministic fast-path selection across all 4 GPU families (`L188.K`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuFamilyFastPath {
    /// Vulkan `VK_NV_cooperative_matrix2` capability tier (runtime dispatch downgrades honestly to
    /// [`MatmulPlan::CoopMat16`] until an `OpCooperativeMatrixLoadTensorNV` SPIR-V kernel exists).
    VulkanCoopMat2Direct {
        /// Hardware subgroup size (`16`, `32`, or `64`).
        sg_size: u32,
        /// MMA operand precision (`Bf16` or `F16`), always FP32 accumulation.
        precision: CoopMatrixPrecision,
    },
    /// Vulkan `VK_KHR_cooperative_matrix` `16x16x16` `SPIR-V` (`KernelSource::Spirv`).
    VulkanCoopMat16 {
        /// Hardware subgroup size (`16`, `32`, or `64`).
        sg_size: u32,
        /// MMA operand precision (`Bf16` or `F16`), always FP32 accumulation.
        precision: CoopMatrixPrecision,
    },
    /// Older Vulkan & Mobile GPUs (`RDNA2 W6400`, `Mali-G710` `SG16`, older `Adreno`) when
    /// `!caps.supports_cooperative_matrix`: packed `f16` dual-rate + `dot4I8Packed` + `vec4<u32>`
    /// subgroup fast paths (zero scalar `f32` fallback).
    VulkanPackedIntDotF16 {
        /// Hardware subgroup width (`16`, `32`, or `64`).
        sg_size: u32,
        /// Whether `VK_KHR_shader_integer_dot_product` (`dot4I8Packed`) is active.
        use_dot4_i8: bool,
        /// Whether dual-rate `f16` ALU/storage is active.
        use_f16: bool,
        /// Whether 128-bit `vec4<u32>` weight loads are active.
        use_vec4_u32: bool,
        /// Whether register-cached `lm_head` / `in_features <= 1024` fast path applies.
        use_reg_cache: bool,
    },
    /// Apple Silicon (`macOS` MoltenVK + `macOS`/`iOS` `wgpu` Metal HAL): `32x32`/`64x64`
    /// `simdgroup_matrix<half/bfloat/float>` pre-baked `.metallib`/MSL with Apple A18 `g17` NAX guard.
    AppleMetalSimdgroup {
        /// Selected threadgroup tile (`Tile32x32` or `Tile64x64`).
        tile: MetalSimdgroupTile,
        /// Selected operand scalar (`Bf16`, `F16`, or `F32`) with FP32 accumulator.
        scalar: MetalSimdgroupInputScalar,
        /// Whether Apple A18 `g17` NAX clamping/NaN guard is enabled.
        nax_guard: bool,
    },
    /// Browser `WebGPU` (`wasm32` / Chrome Dawn / Firefox / Safari WebKit): pure W3C WGSL
    /// `shader-f16` + `subgroups` + `vec4<u32>` with zero native escape hatches.
    WebGpuPortableWgsl {
        /// Advertised subgroup size (`16`, `32`, or `64`, or `0` when subgroups unavailable).
        sg_size: u32,
        /// Whether W3C `shader-f16` is enabled.
        use_f16: bool,
        /// Whether W3C `subgroups` is enabled.
        use_subgroups: bool,
        /// Whether 128-bit `vec4<u32>` coalesced weight loads are active.
        use_vec4_u32: bool,
    },
}

impl GpuFamilyFastPath {
    /// Returns `true` when this selection uses a native SPIR-V or Metal escape hatch rather than
    /// portable WGSL.
    #[must_use]
    pub const fn uses_native_escape_hatch(self) -> bool {
        matches!(
            self,
            Self::VulkanCoopMat2Direct { .. }
                | Self::VulkanCoopMat16 { .. }
                | Self::AppleMetalSimdgroup { .. }
        )
    }
}

/// Concrete execution strategy for `mla_prefill` `FlashAttention` `Br x Bc` (`L188.K`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MlaPrefillFastStrategy {
    /// Selected GPU family fast path.
    pub fast_path: GpuFamilyFastPath,
    /// Query tile height `Br` (`4` for tiled `FlashAttention`).
    pub tile_q: u32,
    /// Whether subgroup butterfly reductions are active (`SG16`/`SG32`/`SG64`).
    pub use_subgroup: bool,
    /// Whether cooperative-matrix `16x16` tile hook applies (`supports_cooperative_matrix && seq >= 16`).
    pub use_coop_matrix_hook: bool,
}

/// Concrete execution strategy for parallel WY `kda_chunk` (`L188.K`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KdaChunkFastStrategy {
    /// Selected GPU family fast path.
    pub fast_path: GpuFamilyFastPath,
    /// Whether subgroup Gram reduction is active inside `kda_chunkwise_wy.tmpl.wgsl`.
    pub use_subgroup_wy: bool,
    /// Whether cooperative-matrix `16x16` intra-chunk Gram hook applies (`supports_cooperative_matrix && chunk >= 16`).
    pub use_coop_matrix_hook: bool,
}

const fn is_webgpu_browser_caps(caps: &DeviceCaps) -> bool {
    matches!(
        caps.storage_binding_policy(),
        StorageBindingPolicy::DistinctBuffersOnly
    ) && matches!(caps.mailbox_support, MailboxSupport::FenceFallback)
        && !caps.supports_metal_objects
        && !caps.supports_cooperative_matrix
        && !caps.supports_cooperative_matrix2
}

const MIN_SUBGROUP_FAST_WIDTH: u32 = 16;

/// Deterministically resolves the optimal [`GpuFamilyFastPath`] for a hot op (`L188.K`, `L196.A`).
///
/// Covers Vulkan `coopmat`, older Vulkan/mobile (`W6400`/`Mali-G710`/`Adreno`), Apple Silicon
/// (`Metal`), and Browser `WebGPU`.
#[must_use]
pub const fn resolve_hot_kernel_fast_path(
    op: HotKernelOp,
    caps: &DeviceCaps,
    m_or_seq: usize,
    n_or_dim: usize,
) -> GpuFamilyFastPath {
    let raw_sg = caps.subgroup.subgroup_size;
    let eff_sg = caps.effective_subgroup_size();
    let has_subgroups = caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && eff_sg >= MIN_SUBGROUP_FAST_WIDTH;
    // Vulkan cooperative-matrix SPIR-V pipelines require an exact fixed subgroup width.
    let valid_coop_sg = is_supported_coop_matrix_subgroup_size(raw_sg);

    // 1. Browser WebGPU (wasm32 / wgpu without native Metal/CoopMat): strict pure W3C WGSL.
    if is_webgpu_browser_caps(caps) {
        return GpuFamilyFastPath::WebGpuPortableWgsl {
            sg_size: if has_subgroups { eff_sg } else { 0 },
            use_f16: caps.supports_f16,
            use_subgroups: has_subgroups,
            use_vec4_u32: true,
        };
    }

    // 2. Vulkan cooperative-matrix GPUs (NVIDIA tensor cores, AMD RDNA3/4 WMMA, Intel Xe2 DPAS,
    //    Adreno 8xx, Mali-G9xx).
    let coop_ready = (caps.supports_f16 || caps.supports_shader_bfloat16) && valid_coop_sg;
    let precision = select_coop_matrix_precision(caps);
    match op {
        HotKernelOp::GatherQmmTiledGemm => {
            if caps.supports_cooperative_matrix2
                && caps.has_cooperative_matrix()
                && coop_ready
                && m_or_seq >= COOPMAT_MIN_M
            {
                return GpuFamilyFastPath::VulkanCoopMat2Direct {
                    sg_size: raw_sg,
                    precision,
                };
            }
            if caps.supports_cooperative_matrix && coop_ready && m_or_seq >= COOPMAT_MIN_M {
                return GpuFamilyFastPath::VulkanCoopMat16 {
                    sg_size: raw_sg,
                    precision,
                };
            }
            if caps.supports_metal_objects && m_or_seq >= METAL_TILED_MIN_DIM {
                let metal_plan = select_metal_simdgroup_tiled_plan(caps, m_or_seq, n_or_dim, true);
                return GpuFamilyFastPath::AppleMetalSimdgroup {
                    tile: metal_plan.tile,
                    scalar: metal_plan.scalar,
                    nax_guard: metal_plan.nax_clamp_guard,
                };
            }
            GpuFamilyFastPath::VulkanPackedIntDotF16 {
                sg_size: eff_sg,
                use_dot4_i8: caps.has_integer_dot_product,
                use_f16: caps.supports_f16,
                use_vec4_u32: true,
                use_reg_cache: false,
            }
        }
        HotKernelOp::MlaPrefillFlashAttn => {
            if caps.supports_cooperative_matrix && coop_ready && m_or_seq >= MLA_COOPMAT_MIN_SEQ {
                return GpuFamilyFastPath::VulkanCoopMat16 {
                    sg_size: raw_sg,
                    precision,
                };
            }
            if caps.supports_metal_objects && m_or_seq >= METAL_TILED_MIN_DIM {
                let metal_plan = select_metal_simdgroup_tiled_plan(caps, m_or_seq, n_or_dim, true);
                return GpuFamilyFastPath::AppleMetalSimdgroup {
                    tile: metal_plan.tile,
                    scalar: metal_plan.scalar,
                    nax_guard: metal_plan.nax_clamp_guard,
                };
            }
            GpuFamilyFastPath::VulkanPackedIntDotF16 {
                sg_size: eff_sg,
                use_dot4_i8: false,
                use_f16: caps.supports_f16,
                use_vec4_u32: true,
                use_reg_cache: false,
            }
        }
        HotKernelOp::QmvPackedLmHead => GpuFamilyFastPath::VulkanPackedIntDotF16 {
            sg_size: eff_sg,
            use_dot4_i8: caps.has_integer_dot_product,
            use_f16: caps.supports_f16,
            use_vec4_u32: true,
            use_reg_cache: n_or_dim > 0 && n_or_dim <= QMV_REG_CACHE_MAX_IN_FEATURES,
        },
        HotKernelOp::KdaChunkParallelWy => {
            if caps.supports_cooperative_matrix && coop_ready && m_or_seq >= KDA_COOPMAT_MIN_CHUNK {
                return GpuFamilyFastPath::VulkanCoopMat16 {
                    sg_size: raw_sg,
                    precision,
                };
            }
            if caps.supports_metal_objects && m_or_seq >= METAL_TILED_MIN_DIM {
                let metal_plan = select_metal_simdgroup_tiled_plan(caps, m_or_seq, n_or_dim, true);
                return GpuFamilyFastPath::AppleMetalSimdgroup {
                    tile: metal_plan.tile,
                    scalar: metal_plan.scalar,
                    nax_guard: metal_plan.nax_clamp_guard,
                };
            }
            GpuFamilyFastPath::VulkanPackedIntDotF16 {
                sg_size: eff_sg,
                use_dot4_i8: false,
                use_f16: caps.supports_f16,
                use_vec4_u32: true,
                use_reg_cache: false,
            }
        }
    }
}

/// Resolves the concrete `mla_prefill` `FlashAttention` `Br x Bc` execution strategy (`L188.K`, `L196.A`).
#[must_use]
pub const fn select_mla_prefill_fast_strategy(
    caps: &DeviceCaps,
    seq_len: usize,
    head_dim: usize,
) -> MlaPrefillFastStrategy {
    let fast_path =
        resolve_hot_kernel_fast_path(HotKernelOp::MlaPrefillFlashAttn, caps, seq_len, head_dim);
    let use_subgroup = caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.effective_subgroup_size() >= MIN_SUBGROUP_FAST_WIDTH;
    let use_coop_matrix_hook = matches!(
        fast_path,
        GpuFamilyFastPath::VulkanCoopMat16 { .. } | GpuFamilyFastPath::VulkanCoopMat2Direct { .. }
    );
    MlaPrefillFastStrategy {
        fast_path,
        tile_q: MLA_DEFAULT_TILE_Q,
        use_subgroup,
        use_coop_matrix_hook,
    }
}

/// Resolves the concrete parallel WY `kda_chunk` execution strategy (`L188.K`, `L196.A`).
#[must_use]
pub const fn select_kda_chunk_fast_strategy(
    caps: &DeviceCaps,
    chunk_len: usize,
    head_dim: usize,
) -> KdaChunkFastStrategy {
    let fast_path =
        resolve_hot_kernel_fast_path(HotKernelOp::KdaChunkParallelWy, caps, chunk_len, head_dim);
    let use_subgroup_wy = caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.effective_subgroup_size() >= MIN_SUBGROUP_FAST_WIDTH;
    let use_coop_matrix_hook = matches!(
        fast_path,
        GpuFamilyFastPath::VulkanCoopMat16 { .. } | GpuFamilyFastPath::VulkanCoopMat2Direct { .. }
    );
    KdaChunkFastStrategy {
        fast_path,
        use_subgroup_wy,
        use_coop_matrix_hook,
    }
}

/// Returns `true` when `device` supports either FP16 or BF16 Vulkan cooperative-matrix dispatch.
#[must_use]
pub fn supports_any_coop_matrix_fast_path(device: &dyn ComputeDevice) -> bool {
    let caps = device.caps();
    CoopMatrixQmmProvider::is_hardware_supported(device)
        || (caps.has_cooperative_matrix()
            && caps.supports_shader_bfloat16
            && is_supported_coop_matrix_subgroup_size(caps.subgroup.subgroup_size))
}
