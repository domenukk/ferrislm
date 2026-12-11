//! Native Apple Metal MSL single-token decode kernels (`wgpu` Metal passthrough).
//!
//! Covers:
//! - 128B-coalesced `uint` 4-bit `qmv_packed` (`MODE=0`), fused `rmsnorm_qmv_packed` (`MODE=1`),
//!   and fused `swiglu_down_packed` (`MODE=2`, including `GeGLU` and NaN-preserving
//!   `ClampedSwiGLU` + Trap T1 clip guard) via `metal_qmv_packed.tmpl.metal`.
//! - 128B-coalesced `uint` 4-bit MoE `gather_qmv` and fused `swiglu_down_proj` (supporting both
//!   flat/banked stacked `packed_sb` and streamed `SlotPool`) via `metal_moe_qmv.tmpl.metal`.
//! - Vectorized 128-bit `float4` fused single-token KDA decode and standalone recurrent
//!   `rmsnorm_gated` via `metal_kda_decode_fused.tmpl.metal`.

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{Error, Result};
use gpu_compute::{
    BackendKind, BindingType, ComputeDevice, ComputeKernel, Dispatch, KernelId, KernelSpec,
};

use crate::metal_simdgroup::lookup_prebaked_metallib_for_msl;

/// Threadgroup invocation count for narrow `metal_qmv_packed` and `metal_moe_qmv` (`2` simdgroups).
pub const METAL_QMV_TG_THREADS: u32 = 64;
/// Threadgroup invocation count for mid-wide `metal_qmv_packed` (`4` simdgroups).
pub const METAL_QMV_WIDE_TG_THREADS: u32 = 128;
/// Minimum `out_features` that selects the `4`-simdgroup (`128`-thread) mid-wide QMV specialization.
pub const METAL_QMV_MID_WIDE_MIN_OUT: u32 = 4096;
/// Minimum `out_features` (e.g. large vocabulary `lm_head`) that selects `ROWS_PER_SG = 8`.
pub const METAL_QMV_VOCAB_WIDE_MIN_OUT: u32 = 65_536;
/// Output rows computed per threadgroup for `MetalQmvShape::Narrow` (`2` simdgroups x `4` rows).
pub const METAL_QMV_NARROW_ROWS_PER_TG: u32 = 8;
/// Output rows computed per threadgroup for `MidWide` (`4x4`) and `VocabWide` (`2x8`).
pub const METAL_QMV_WIDE_ROWS_PER_TG: u32 = 16;
/// Output rows computed per threadgroup for `metal_moe_qmv` (`2` simdgroups x `4` rows).
pub const METAL_MOE_QMV_ROWS_PER_TG: u32 = 8;
/// Default threadgroup invocation count for `metal_kda_decode_fused` (`16` simdgroups = `512`).
pub const METAL_KDA_DEFAULT_TG_THREADS: u32 = 512;
/// Threadgroup invocation count for `metal_mla_kv_b_lora` and `metal_f32_gemv` (`4` simdgroups).
pub const METAL_F32_GEMV_TG_THREADS: u32 = 128;
/// Output rows computed per threadgroup for `metal_f32_gemv` (`4` simdgroups x `2` rows).
pub const METAL_F32_GEMV_ROWS_PER_TG: u32 = 8;
/// Maximum `LoRA` rank supported by `metal_mla_kv_b_lora`.
pub const METAL_MLA_KV_B_LORA_MAX_RANK: u32 = 64;
/// High bit on `QmvLoraEpilogueParams::lora_offset` enabling strided multi-slot `LoRA` indexing
/// (`slot = row0 / (lora_offset & 0x7FFF_FFFF)`, reading `lora_z[slot * 16 .. slot * 16 + 16]`).
pub const METAL_QMV_LORA_STRIDED_FLAG: u32 = 0x8000_0000;

const MAX_WGS_PER_AXIS: u32 = 65_535;
const METAL_QMV_ENTRY: &str = "metal_qmv_packed_kernel";
const METAL_MOE_QMV_ENTRY: &str = "metal_moe_qmv_kernel";
const METAL_KDA_DECODE_ENTRY: &str = "metal_kda_decode_fused_kernel";
const METAL_MLA_KV_B_LORA_ENTRY: &str = "metal_mla_kv_b_lora_kernel";
const METAL_F32_GEMV_ENTRY: &str = "metal_f32_gemv_kernel";

const ID_METAL_QMV_NARROW: KernelId = KernelId::new("metal_qmv_packed_tg64_r4");
const ID_METAL_QMV_MID_WIDE: KernelId = KernelId::new("metal_qmv_packed_tg128_r4");
const ID_METAL_QMV_VOCAB_WIDE: KernelId = KernelId::new("metal_qmv_packed_tg64_r8");
const ID_METAL_RMSNORM_QMV_NARROW: KernelId = KernelId::new("metal_rmsnorm_qmv_packed_tg64_r4");
const ID_METAL_RMSNORM_QMV_MID_WIDE: KernelId = KernelId::new("metal_rmsnorm_qmv_packed_tg128_r4");
const ID_METAL_RMSNORM_QMV_VOCAB_WIDE: KernelId = KernelId::new("metal_rmsnorm_qmv_packed_tg64_r8");
const ID_METAL_QMV_LORA_NARROW: KernelId = KernelId::new("metal_qmv_lora_packed_tg64_r4");
const ID_METAL_QMV_LORA_MID_WIDE: KernelId = KernelId::new("metal_qmv_lora_packed_tg128_r4");
const ID_METAL_QMV_LORA_VOCAB_WIDE: KernelId = KernelId::new("metal_qmv_lora_packed_tg64_r8");
const ID_METAL_SWIGLU_DOWN_NARROW: KernelId = KernelId::new("metal_swiglu_down_packed_tg64_r4");
const ID_METAL_SWIGLU_DOWN_MID_WIDE: KernelId = KernelId::new("metal_swiglu_down_packed_tg128_r4");
const ID_METAL_GEGLU_DOWN_NARROW: KernelId = KernelId::new("metal_geglu_down_packed_tg64_r4");
const ID_METAL_CLAMPED_SWIGLU_DOWN_NARROW: KernelId =
    KernelId::new("metal_clamped_swiglu_down_packed_tg64_r4");
const ID_METAL_MOE_GATHER_QMV: KernelId = KernelId::new("metal_moe_gather_qmv_r4");
const ID_METAL_MOE_SWIGLU_DOWN: KernelId = KernelId::new("metal_moe_swiglu_down_r4");
const ID_METAL_MOE_CLAMPED_SWIGLU_DOWN: KernelId =
    KernelId::new("metal_moe_clamped_swiglu_down_r4");
const ID_METAL_KDA_DECODE_FUSED_256: KernelId = KernelId::new("metal_kda_decode_fused_256");
const ID_METAL_KDA_DECODE_FUSED_512: KernelId = KernelId::new("metal_kda_decode_fused_512");
const ID_METAL_KDA_RECURRENT_256: KernelId = KernelId::new("metal_kda_recurrent_256");
const ID_METAL_KDA_RECURRENT_512: KernelId = KernelId::new("metal_kda_recurrent_512");
const ID_METAL_MLA_KV_B_LORA_ABSORB: KernelId = KernelId::new("metal_mla_kv_b_lora_absorb_q");
const ID_METAL_MLA_KV_B_LORA_VALUE: KernelId = KernelId::new("metal_mla_kv_b_lora_value_out");
const ID_METAL_F32_GEMV_ROUTER: KernelId = KernelId::new("metal_f32_gemv_moe_router");
const ID_METAL_F32_GEMV_LORA_DOWN: KernelId = KernelId::new("metal_f32_gemv_lora_down");

const QMV_BINDINGS: [BindingType; 4] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];
const RMSNORM_QMV_BINDINGS: [BindingType; 5] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];
const SWIGLU_DOWN_BINDINGS: [BindingType; 6] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
    BindingType::Storage,
];
const QMV_LORA_BINDINGS: [BindingType; 6] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
];
const MLA_KV_B_LORA_BINDINGS: [BindingType; 4] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];
const F32_GEMV_BINDINGS: [BindingType; 3] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];
const MOE_GATHER_BINDINGS: [BindingType; 5] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];
const MOE_SWIGLU_DOWN_BINDINGS: [BindingType; 6] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];
const KDA_FUSED_BINDINGS: [BindingType; 12] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
    BindingType::StorageReadOnly,
    BindingType::Storage,
    BindingType::StorageReadOnly,
    BindingType::Storage,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];
const KDA_RECURRENT_BINDINGS: [BindingType; 9] = [
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
    BindingType::StorageReadOnly,
    BindingType::StorageReadOnly,
    BindingType::Storage,
];

const QMV_PUSH_BYTES: u32 = 8;
const RMSNORM_QMV_PUSH_BYTES: u32 = 12;
const QMV_LORA_PUSH_BYTES: u32 = 16;
const SWIGLU_DOWN_PUSH_BYTES: u32 = 16;
const CLAMPED_SWIGLU_DOWN_PUSH_BYTES: u32 = 32;
const MOE_GATHER_PUSH_BYTES: u32 = 44;
const MOE_SWIGLU_DOWN_PUSH_BYTES: u32 = 48;
const KDA_FUSED_PUSH_BYTES: u32 = 28;
const KDA_RECURRENT_PUSH_BYTES: u32 = 16;
const MLA_KV_B_LORA_PUSH_BYTES: u32 = 32;
const F32_GEMV_ROUTER_PUSH_BYTES: u32 = 32;
const F32_GEMV_LORA_DOWN_PUSH_BYTES: u32 = 16;

const ERR_METAL_DECODE_CACHE_POISONED: &str = "metal_decode kernel cache poisoned";

/// Returns `true` when `device` supports native Apple Metal MSL decode passthrough on `wgpu`.
#[must_use]
pub fn supports_metal_decode_msl(device: &dyn ComputeDevice) -> bool {
    device.backend_kind() == BackendKind::Wgpu
        && device.supports_msl()
        && device.caps().max_workgroup_invocations >= METAL_QMV_WIDE_TG_THREADS
}

/// Output-dimension specialization tier for `metal_qmv_packed.tmpl.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalQmvShape {
    /// `out_features < 4096`: `64` threads (`2` simdgroups x `4` rows = `8` rows/TG).
    Narrow,
    /// `4096 <= out_features < 65536`: `128` threads (`4` simdgroups x `4` rows = `16` rows/TG).
    MidWide,
    /// `out_features >= 65536` (`lm_head`): `64` threads (`2` simdgroups x `8` rows = `16` rows/TG).
    VocabWide,
}

impl MetalQmvShape {
    /// Output rows covered per threadgroup.
    #[must_use]
    pub const fn rows_per_tg(self) -> u32 {
        match self {
            Self::Narrow => METAL_QMV_NARROW_ROWS_PER_TG,
            Self::MidWide | Self::VocabWide => METAL_QMV_WIDE_ROWS_PER_TG,
        }
    }

    /// Threadgroup size along X.
    #[must_use]
    pub const fn tg_threads(self) -> u32 {
        match self {
            Self::Narrow | Self::VocabWide => METAL_QMV_TG_THREADS,
            Self::MidWide => METAL_QMV_WIDE_TG_THREADS,
        }
    }
}

/// Picks the measured optimal [`MetalQmvShape`] for `out_feat` on Apple Silicon GPUs.
#[must_use]
pub const fn metal_qmv_shape(out_feat: u32) -> MetalQmvShape {
    if out_feat >= METAL_QMV_VOCAB_WIDE_MIN_OUT {
        MetalQmvShape::VocabWide
    } else if out_feat >= METAL_QMV_MID_WIDE_MIN_OUT {
        MetalQmvShape::MidWide
    } else {
        MetalQmvShape::Narrow
    }
}

/// Returns the dispatch grid for `metal_qmv_packed` covering `out_feat` rows.
#[must_use]
pub const fn metal_qmv_grid(out_feat: u32, shape: MetalQmvShape) -> Dispatch {
    let total_tgs = out_feat.div_ceil(shape.rows_per_tg());
    if total_tgs <= MAX_WGS_PER_AXIS {
        Dispatch::xy(total_tgs, 1)
    } else {
        Dispatch::xy(MAX_WGS_PER_AXIS, total_tgs.div_ceil(MAX_WGS_PER_AXIS))
    }
}

/// Returns the dispatch grid for `metal_moe_qmv` covering `rows` output rows across `slots` experts.
#[must_use]
pub const fn metal_moe_qmv_grid(rows: u32, slots: u32) -> Dispatch {
    Dispatch::new(rows.div_ceil(METAL_MOE_QMV_ROWS_PER_TG), slots, 1)
}

/// Returns the dispatch grid for `metal_f32_gemv` covering `rows` output rows (`8` rows/TG).
#[must_use]
pub const fn metal_f32_gemv_grid(rows: u32) -> Dispatch {
    Dispatch::linear(rows.div_ceil(METAL_F32_GEMV_ROWS_PER_TG))
}

/// Specialization key for `metal_qmv_packed.tmpl.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalQmvKind {
    /// Standalone 4-bit GEMV (`MODE = 0`).
    Qmv {
        /// Output-dimension specialization tier.
        shape: MetalQmvShape,
    },
    /// Fused `RMSNorm + QMV` (`MODE = 1`).
    RmsnormQmv {
        /// Output-dimension specialization tier.
        shape: MetalQmvShape,
    },
    /// Fused `SwiGLU` / `GeGLU` / `ClampedSwiGLU` + `down_proj` + Trap T1 clip (`MODE = 2`).
    SwigluDown {
        /// `true` selects `128` threads (`4` simdgroups x `4` rows) for `out_features >= 4096`.
        mid_wide: bool,
        /// Uses tanh-approximated `GeGLU` instead of `SwiGLU`.
        use_geglu: bool,
        /// Uses NaN-preserving clamped `SwiGLU` (`32 B` push constants).
        clamp_swiglu: bool,
    },
    /// Fused rank-16 `QMV + LoRA` epilogue (`MODE = 3`).
    QmvLora {
        /// Output-dimension specialization tier.
        shape: MetalQmvShape,
    },
}

/// Specialization key for `metal_mla_kv_b_lora.tmpl.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalMlaKvBLoraKind {
    /// Multi-head query absorption delta (`MODE = 0`): `q_absorbed += scale * (q_nope @ B_K) @ A`.
    AbsorbQ,
    /// Multi-head value output delta (`MODE = 1`): `attn_out += scale * B_V @ (A @ c_weighted)`.
    ValueOut,
}

/// Push constants for `metal_mla_kv_b_lora.tmpl.metal` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MetalMlaKvBLoraParams {
    /// Number of attention heads (`16`).
    pub num_heads: u32,
    /// Total query head dimension (`qk_nope_dim + qk_rope_dim`, `192`).
    pub qk_head_dim: u32,
    /// `qk_nope_dim` (`128`) for `AbsorbQ`, or `v_head_dim` (`128`) for `ValueOut`.
    pub inner_dim: u32,
    /// MLA latent rank (`kv_lora_rank`, `512`).
    pub kv_lora_rank: u32,
    /// MLA cache row width (`latent_cache_dim`, `576`).
    pub latent_cache_dim: u32,
    /// `LoRA` rank (must be a non-zero multiple of `4` and `<= 64`).
    pub rank: u32,
    /// Per-head alignment-padded stride in elements for `b_k_t` or `b_v` (multiple of `4`).
    pub b_stride_elems: u32,
    /// `LoRA` scaling factor (`alpha / rank`).
    pub scale: f32,
}

/// Specialization key for `metal_f32_gemv.tmpl.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalF32GemvKind {
    /// `MoE` router logits GEMV (`MODE = 0`, matches `FusedRouterParams` layout).
    MoeRouterLogits,
    /// Batched `LoRA` down-projection (`MODE = 1`, matches `LoraDownBatchParams` + `max_out_elems`).
    LoraDownBatch,
}

/// Specialization key for `metal_moe_qmv.tmpl.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalMoeQmvKind {
    /// Routed expert `gate` / `up` 4-bit gather GEMV (`IS_SWIGLU_DOWN = false`).
    GatherQmv,
    /// Routed expert fused `SwiGLU` / `ClampedSwiGLU` + `down_proj` (`IS_SWIGLU_DOWN = true`).
    SwigluDown {
        /// Enables NaN-preserving clamped `SwiGLU`.
        clamp_swiglu: bool,
    },
}

/// Specialization key for `metal_kda_decode_fused.tmpl.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MetalKdaDecodePlan {
    /// Threadgroup size (`256` = 8 simdgroups or `512` = 16 simdgroups).
    pub tg_threads: u32,
    /// `true` runs fused `short_conv1d + norm + gating + recurrent + rmsnorm_gated`.
    pub fused_prologue: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum MetalDecodeCacheKey {
    Qmv(MetalQmvKind),
    Moe(MetalMoeQmvKind),
    Kda(MetalKdaDecodePlan),
    MlaKvBLora(MetalMlaKvBLoraKind),
    F32Gemv(MetalF32GemvKind),
}

struct CachedMetalDecodeKernel {
    device: Weak<dyn ComputeDevice>,
    key: MetalDecodeCacheKey,
    kernel: Arc<dyn ComputeKernel>,
}

fn build_spec_from_msl<'a>(
    id: KernelId,
    expanded_msl: &'a str,
    entry_point: &'static str,
    bindings: &'static [BindingType],
    wg_x: u32,
    push_constant_size: u32,
) -> KernelSpec<'a> {
    let wg = [wg_x, 1, 1];
    if let Some(prebaked) = lookup_prebaked_metallib_for_msl(expanded_msl)
        && let Some(bytes) = prebaked.metallib_bytes
    {
        return KernelSpec::from_metallib(id, bytes, bindings, wg)
            .with_entry_point(entry_point)
            .with_push_constant_size(push_constant_size);
    }
    KernelSpec::from_msl(id, expanded_msl, bindings, wg)
        .with_entry_point(entry_point)
        .with_push_constant_size(push_constant_size)
}

fn compile_metal_decode_key(
    device: &Arc<dyn ComputeDevice>,
    key: MetalDecodeCacheKey,
) -> Result<Arc<dyn ComputeKernel>> {
    match key {
        MetalDecodeCacheKey::Qmv(kind) => compile_metal_qmv_kernel(device, kind),
        MetalDecodeCacheKey::Moe(kind) => compile_metal_moe_qmv_kernel(device, kind),
        MetalDecodeCacheKey::Kda(plan) => compile_metal_kda_decode_kernel(device, plan),
        MetalDecodeCacheKey::MlaKvBLora(kind) => compile_metal_mla_kv_b_lora_kernel(device, kind),
        MetalDecodeCacheKey::F32Gemv(kind) => compile_metal_f32_gemv_kernel(device, kind),
    }
}

fn get_or_compile_cached(
    device: &Arc<dyn ComputeDevice>,
    key: MetalDecodeCacheKey,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedMetalDecodeKernel>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let dev_ptr = Arc::as_ptr(device);
    {
        let mut entries = cache
            .lock()
            .map_err(|err| Error::Compute(format!("{ERR_METAL_DECODE_CACHE_POISONED}: {err}")))?;
        entries.retain(|e| e.device.strong_count() > 0);
        if let Some(hit) = entries
            .iter()
            .find(|e| e.key == key && std::ptr::addr_eq(e.device.as_ptr(), dev_ptr))
        {
            return Ok(Arc::clone(&hit.kernel));
        }
    }
    let compiled = compile_metal_decode_key(device, key)?;
    let mut entries = cache
        .lock()
        .map_err(|err| Error::Compute(format!("{ERR_METAL_DECODE_CACHE_POISONED}: {err}")))?;
    entries.retain(|e| e.device.strong_count() > 0);
    if let Some(hit) = entries
        .iter()
        .find(|e| e.key == key && std::ptr::addr_eq(e.device.as_ptr(), dev_ptr))
    {
        return Ok(Arc::clone(&hit.kernel));
    }
    entries.push(CachedMetalDecodeKernel {
        device: Arc::downgrade(device),
        key,
        kernel: Arc::clone(&compiled),
    });
    drop(entries);
    Ok(compiled)
}

const fn shape_to_template_params(
    shape: MetalQmvShape,
) -> (
    crate::shader::metal_qmv_packed::TgThreads,
    crate::shader::metal_qmv_packed::RowsPerSg,
    u32,
) {
    use crate::shader::metal_qmv_packed as sh;
    match shape {
        MetalQmvShape::Narrow => (sh::TgThreads::V64, sh::RowsPerSg::V4, METAL_QMV_TG_THREADS),
        MetalQmvShape::MidWide => (
            sh::TgThreads::V128,
            sh::RowsPerSg::V4,
            METAL_QMV_WIDE_TG_THREADS,
        ),
        MetalQmvShape::VocabWide => (sh::TgThreads::V64, sh::RowsPerSg::V8, METAL_QMV_TG_THREADS),
    }
}

fn compile_metal_qmv_kernel(
    device: &Arc<dyn ComputeDevice>,
    kind: MetalQmvKind,
) -> Result<Arc<dyn ComputeKernel>> {
    use crate::shader::metal_qmv_packed as sh;
    let (id, mode, shape, use_geglu, clamp_swiglu, bindings, push_bytes): (
        KernelId,
        sh::Mode,
        MetalQmvShape,
        bool,
        bool,
        &'static [BindingType],
        u32,
    ) = match kind {
        MetalQmvKind::Qmv { shape } => (
            match shape {
                MetalQmvShape::Narrow => ID_METAL_QMV_NARROW,
                MetalQmvShape::MidWide => ID_METAL_QMV_MID_WIDE,
                MetalQmvShape::VocabWide => ID_METAL_QMV_VOCAB_WIDE,
            },
            sh::Mode::V0,
            shape,
            false,
            false,
            &QMV_BINDINGS,
            QMV_PUSH_BYTES,
        ),
        MetalQmvKind::RmsnormQmv { shape } => (
            match shape {
                MetalQmvShape::Narrow => ID_METAL_RMSNORM_QMV_NARROW,
                MetalQmvShape::MidWide => ID_METAL_RMSNORM_QMV_MID_WIDE,
                MetalQmvShape::VocabWide => ID_METAL_RMSNORM_QMV_VOCAB_WIDE,
            },
            sh::Mode::V1,
            shape,
            false,
            false,
            &RMSNORM_QMV_BINDINGS,
            RMSNORM_QMV_PUSH_BYTES,
        ),
        MetalQmvKind::QmvLora { shape } => (
            match shape {
                MetalQmvShape::Narrow => ID_METAL_QMV_LORA_NARROW,
                MetalQmvShape::MidWide => ID_METAL_QMV_LORA_MID_WIDE,
                MetalQmvShape::VocabWide => ID_METAL_QMV_LORA_VOCAB_WIDE,
            },
            sh::Mode::V3,
            shape,
            false,
            false,
            &QMV_LORA_BINDINGS,
            QMV_LORA_PUSH_BYTES,
        ),
        MetalQmvKind::SwigluDown {
            mid_wide,
            use_geglu,
            clamp_swiglu,
        } => {
            let eff_wide = mid_wide && !use_geglu && !clamp_swiglu;
            let id = if clamp_swiglu {
                ID_METAL_CLAMPED_SWIGLU_DOWN_NARROW
            } else if use_geglu {
                ID_METAL_GEGLU_DOWN_NARROW
            } else if eff_wide {
                ID_METAL_SWIGLU_DOWN_MID_WIDE
            } else {
                ID_METAL_SWIGLU_DOWN_NARROW
            };
            let push_bytes = if clamp_swiglu {
                CLAMPED_SWIGLU_DOWN_PUSH_BYTES
            } else {
                SWIGLU_DOWN_PUSH_BYTES
            };
            let shape = if eff_wide {
                MetalQmvShape::MidWide
            } else {
                MetalQmvShape::Narrow
            };
            (
                id,
                sh::Mode::V2,
                shape,
                use_geglu,
                clamp_swiglu,
                &SWIGLU_DOWN_BINDINGS,
                push_bytes,
            )
        }
    };
    let (tg_enum, rows_per_sg, wg_x) = shape_to_template_params(shape);
    let expanded = sh::Params::builder()
        .mode(mode)
        .tg_threads(tg_enum)
        .rows_per_sg(rows_per_sg)
        .use_geglu(use_geglu)
        .clamp_swiglu(clamp_swiglu)
        .build()
        .template()
        .expand_for(wgsl_tmpl::TargetDialect::Msl)
        .map(wgsl_tmpl::ExpandedShader::into_string)
        .map_err(|err| Error::Compute(format!("expand metal_qmv_packed.tmpl.metal: {err}")))?;
    let spec = build_spec_from_msl(id, &expanded, METAL_QMV_ENTRY, bindings, wg_x, push_bytes);
    device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile {}: {err}", id.as_str())))
}

fn compile_metal_moe_qmv_kernel(
    device: &Arc<dyn ComputeDevice>,
    kind: MetalMoeQmvKind,
) -> Result<Arc<dyn ComputeKernel>> {
    use crate::shader::metal_moe_qmv as sh;
    let (id, is_swiglu_down, clamp_swiglu, bindings, push_bytes): (
        KernelId,
        bool,
        bool,
        &'static [BindingType],
        u32,
    ) = match kind {
        MetalMoeQmvKind::GatherQmv => (
            ID_METAL_MOE_GATHER_QMV,
            false,
            false,
            &MOE_GATHER_BINDINGS,
            MOE_GATHER_PUSH_BYTES,
        ),
        MetalMoeQmvKind::SwigluDown { clamp_swiglu } => (
            if clamp_swiglu {
                ID_METAL_MOE_CLAMPED_SWIGLU_DOWN
            } else {
                ID_METAL_MOE_SWIGLU_DOWN
            },
            true,
            clamp_swiglu,
            &MOE_SWIGLU_DOWN_BINDINGS,
            MOE_SWIGLU_DOWN_PUSH_BYTES,
        ),
    };
    let expanded = sh::Params::builder()
        .is_swiglu_down(is_swiglu_down)
        .clamp_swiglu(clamp_swiglu)
        .rows_per_sg(sh::RowsPerSg::V4)
        .build()
        .template()
        .expand_for(wgsl_tmpl::TargetDialect::Msl)
        .map(wgsl_tmpl::ExpandedShader::into_string)
        .map_err(|err| Error::Compute(format!("expand metal_moe_qmv.tmpl.metal: {err}")))?;
    let spec = build_spec_from_msl(
        id,
        &expanded,
        METAL_MOE_QMV_ENTRY,
        bindings,
        METAL_QMV_TG_THREADS,
        push_bytes,
    );
    device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile {}: {err}", id.as_str())))
}

fn compile_metal_kda_decode_kernel(
    device: &Arc<dyn ComputeDevice>,
    plan: MetalKdaDecodePlan,
) -> Result<Arc<dyn ComputeKernel>> {
    use crate::shader::metal_kda_decode_fused as sh;
    let tg_enum = match plan.tg_threads {
        256 => sh::TgThreads::V256,
        512 => sh::TgThreads::V512,
        other => {
            return Err(Error::Config(format!(
                "unsupported Metal KDA threadgroup size {other}; expected 256 or 512"
            )));
        }
    };
    let (id, bindings, push_bytes): (KernelId, &'static [BindingType], u32) =
        match (plan.fused_prologue, plan.tg_threads) {
            (true, 256) => (
                ID_METAL_KDA_DECODE_FUSED_256,
                &KDA_FUSED_BINDINGS,
                KDA_FUSED_PUSH_BYTES,
            ),
            (true, _) => (
                ID_METAL_KDA_DECODE_FUSED_512,
                &KDA_FUSED_BINDINGS,
                KDA_FUSED_PUSH_BYTES,
            ),
            (false, 256) => (
                ID_METAL_KDA_RECURRENT_256,
                &KDA_RECURRENT_BINDINGS,
                KDA_RECURRENT_PUSH_BYTES,
            ),
            (false, _) => (
                ID_METAL_KDA_RECURRENT_512,
                &KDA_RECURRENT_BINDINGS,
                KDA_RECURRENT_PUSH_BYTES,
            ),
        };
    let expanded = sh::Params::builder()
        .tg_threads(tg_enum)
        .fused_prologue(plan.fused_prologue)
        .build()
        .template()
        .expand_for(wgsl_tmpl::TargetDialect::Msl)
        .map(wgsl_tmpl::ExpandedShader::into_string)
        .map_err(|err| {
            Error::Compute(format!("expand metal_kda_decode_fused.tmpl.metal: {err}"))
        })?;
    let spec = build_spec_from_msl(
        id,
        &expanded,
        METAL_KDA_DECODE_ENTRY,
        bindings,
        plan.tg_threads,
        push_bytes,
    );
    device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile {}: {err}", id.as_str())))
}

fn compile_metal_mla_kv_b_lora_kernel(
    device: &Arc<dyn ComputeDevice>,
    kind: MetalMlaKvBLoraKind,
) -> Result<Arc<dyn ComputeKernel>> {
    use crate::shader::metal_mla_kv_b_lora as sh;
    let (id, mode) = match kind {
        MetalMlaKvBLoraKind::AbsorbQ => (ID_METAL_MLA_KV_B_LORA_ABSORB, sh::Mode::V0),
        MetalMlaKvBLoraKind::ValueOut => (ID_METAL_MLA_KV_B_LORA_VALUE, sh::Mode::V1),
    };
    let expanded = sh::Params::builder()
        .mode(mode)
        .build()
        .template()
        .expand_for(wgsl_tmpl::TargetDialect::Msl)
        .map(wgsl_tmpl::ExpandedShader::into_string)
        .map_err(|err| Error::Compute(format!("expand metal_mla_kv_b_lora.tmpl.metal: {err}")))?;
    let spec = build_spec_from_msl(
        id,
        &expanded,
        METAL_MLA_KV_B_LORA_ENTRY,
        &MLA_KV_B_LORA_BINDINGS,
        METAL_F32_GEMV_TG_THREADS,
        MLA_KV_B_LORA_PUSH_BYTES,
    );
    device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile {}: {err}", id.as_str())))
}

fn compile_metal_f32_gemv_kernel(
    device: &Arc<dyn ComputeDevice>,
    kind: MetalF32GemvKind,
) -> Result<Arc<dyn ComputeKernel>> {
    use crate::shader::metal_f32_gemv as sh;
    let (id, mode, push_bytes) = match kind {
        MetalF32GemvKind::MoeRouterLogits => (
            ID_METAL_F32_GEMV_ROUTER,
            sh::Mode::V0,
            F32_GEMV_ROUTER_PUSH_BYTES,
        ),
        MetalF32GemvKind::LoraDownBatch => (
            ID_METAL_F32_GEMV_LORA_DOWN,
            sh::Mode::V1,
            F32_GEMV_LORA_DOWN_PUSH_BYTES,
        ),
    };
    let expanded = sh::Params::builder()
        .mode(mode)
        .build()
        .template()
        .expand_for(wgsl_tmpl::TargetDialect::Msl)
        .map(wgsl_tmpl::ExpandedShader::into_string)
        .map_err(|err| Error::Compute(format!("expand metal_f32_gemv.tmpl.metal: {err}")))?;
    let spec = build_spec_from_msl(
        id,
        &expanded,
        METAL_F32_GEMV_ENTRY,
        &F32_GEMV_BINDINGS,
        METAL_F32_GEMV_TG_THREADS,
        push_bytes,
    );
    device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile {}: {err}", id.as_str())))
}

/// Fetches or compiles a cached native Apple Metal MSL dense decode QMV kernel on `device`.
///
/// # Errors
/// Returns [`Error::Compute`] if MSL template expansion or pipeline compilation fails.
pub fn get_or_compile_metal_qmv_kernel(
    device: &Arc<dyn ComputeDevice>,
    kind: MetalQmvKind,
) -> Result<Arc<dyn ComputeKernel>> {
    get_or_compile_cached(device, MetalDecodeCacheKey::Qmv(kind))
}

/// Fetches or compiles a cached native Apple Metal MSL MoE decode kernel on `device`.
///
/// # Errors
/// Returns [`Error::Compute`] if MSL template expansion or pipeline compilation fails.
pub fn get_or_compile_metal_moe_qmv_kernel(
    device: &Arc<dyn ComputeDevice>,
    kind: MetalMoeQmvKind,
) -> Result<Arc<dyn ComputeKernel>> {
    get_or_compile_cached(device, MetalDecodeCacheKey::Moe(kind))
}

/// Fetches or compiles a cached native Apple Metal MSL fused KDA decode kernel on `device`.
///
/// # Errors
/// Returns [`Error::Compute`] or [`Error::Config`] if the plan is invalid or compilation fails.
pub fn get_or_compile_metal_kda_decode_kernel(
    device: &Arc<dyn ComputeDevice>,
    plan: MetalKdaDecodePlan,
) -> Result<Arc<dyn ComputeKernel>> {
    get_or_compile_cached(device, MetalDecodeCacheKey::Kda(plan))
}

/// Fetches or compiles a cached native Apple Metal MSL multi-head MLA `kv_b` `LoRA` kernel on `device`.
///
/// # Errors
/// Returns [`Error::Compute`] if MSL template expansion or pipeline compilation fails.
pub fn get_or_compile_metal_mla_kv_b_lora_kernel(
    device: &Arc<dyn ComputeDevice>,
    kind: MetalMlaKvBLoraKind,
) -> Result<Arc<dyn ComputeKernel>> {
    get_or_compile_cached(device, MetalDecodeCacheKey::MlaKvBLora(kind))
}

/// Fetches or compiles a cached native Apple Metal MSL FP32 GEMV kernel (router logits / `LoRA` down) on `device`.
///
/// # Errors
/// Returns [`Error::Compute`] if MSL template expansion or pipeline compilation fails.
pub fn get_or_compile_metal_f32_gemv_kernel(
    device: &Arc<dyn ComputeDevice>,
    kind: MetalF32GemvKind,
) -> Result<Arc<dyn ComputeKernel>> {
    get_or_compile_cached(device, MetalDecodeCacheKey::F32Gemv(kind))
}

#[cfg(test)]
mod lora_tests;
#[cfg(test)]
mod tests;
