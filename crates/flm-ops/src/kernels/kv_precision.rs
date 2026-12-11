//! `KvPrecision::Bf16` and `KvPrecision::Fp8E4m3` cache variants of `mla_decode_absorbed` and `attention_gqa`.
//!
//! Provides host packing helpers, CPU reference implementations, and GPU compute dispatchers
//! for reduced-precision KV / latent caches (`docs/design/training_and_quant.md` §3.2).

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, KvPrecision, Result};
use flm_quant::{
    FP8_E4M3_MAX_FINITE, bf16_bits_to_f32, f32_to_bf16_bits, f32_to_fp8_e4m3, fp8_e4m3_to_f32,
};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use crate::{
    kernels::{
        attention_gqa::{GqaParams, gqa_decode_cpu},
        mla::{
            MLA_INITIAL_MAX_SCORE, MLA_KV_LORA_RANK, MLA_NUM_HEADS, MLA_QK_NOPE_DIM,
            MLA_QK_ROPE_DIM, MLA_SOFTMAX_EPSILON, MLA_V_HEAD_DIM,
        },
    },
    tensor::GpuTensor,
};

/// Kernel identifier for `MLA` absorbed decode with `KvPrecision::Bf16` cache.
pub const ID_MLA_DECODE_BF16: KernelId = KernelId::new("mla_decode_absorbed_bf16");
/// Kernel identifier for `MLA` absorbed decode with `KvPrecision::Fp8E4m3` cache.
pub const ID_MLA_DECODE_FP8_E4M3: KernelId = KernelId::new("mla_decode_absorbed_fp8_e4m3");
/// Kernel identifier for `GQA` decode with `KvPrecision::Bf16` cache.
pub const ID_GQA_DECODE_BF16: KernelId = KernelId::new("gqa_decode_bf16");
/// Kernel identifier for `GQA` decode with `KvPrecision::Fp8E4m3` cache.
pub const ID_GQA_DECODE_FP8_E4M3: KernelId = KernelId::new("gqa_decode_fp8_e4m3");
/// Kernel identifier for zero-blit `f32` KV cache row copy/scatter (`L169.C.2`).
pub const ID_KV_CACHE_WRITE_F32: KernelId = KernelId::new("kv_cache_write_f32");
/// Kernel identifier for chunked `GQA` prefill over a `KvPrecision::Bf16` cache (`L170.B.2`).
pub const ID_GQA_PREFILL_CHUNK_BF16: KernelId = KernelId::new("gqa_prefill_chunk_bf16");
/// Kernel identifier for chunked `GQA` prefill over a `KvPrecision::Fp8E4m3` cache (`L170.B.2`).
pub const ID_GQA_PREFILL_CHUNK_FP8_E4M3: KernelId = KernelId::new("gqa_prefill_chunk_fp8_e4m3");

/// One compiled packed-cache chunked-prefill kernel, keyed by its device and cache format.
struct CachedGqaPrefillChunkPacked {
    device: std::sync::Weak<dyn gpu_compute::ComputeDevice>,
    is_fp8: bool,
    kernel: std::sync::Weak<dyn ComputeKernel>,
}

/// Compile (or fetch from the per-device cache) the chunked `GQA` prefill kernel over a packed
/// `Bf16` (`is_fp8 == false`) or `Fp8E4m3` cache.
///
/// It takes the [`GqaKvQuantParams`] and bindings of the matching `gqa_decode_*` kernel, with
/// `seq_len` the history length after the chunk and a `num_heads x rows` grid: workgroup
/// `(h, r)` attends query head `h` of chunk row `r` (chunk-row-major queries and outputs) over
/// the cached keys up to and including that token.
///
/// # Errors
/// Returns [`Error::Compute`] if the cache lock is poisoned or compilation fails.
pub fn get_or_compile_gqa_prefill_chunk_packed_kernel(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    is_fp8: bool,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<CachedGqaPrefillChunkPacked>>> =
        std::sync::OnceLock::new();
    let mut entries = CACHE
        .get_or_init(|| std::sync::Mutex::new(Vec::new()))
        .lock()
        .map_err(|err| Error::Compute(format!("gqa_prefill_chunk packed cache lock: {err}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0 && entry.kernel.strong_count() > 0);
    let key = std::sync::Arc::downgrade(device);
    if let Some(existing) = entries
        .iter()
        .find(|entry| std::sync::Weak::ptr_eq(&entry.device, &key) && entry.is_fp8 == is_fp8)
        .and_then(|entry| entry.kernel.upgrade())
    {
        return Ok(existing);
    }
    let (id, entry_point) = if is_fp8 {
        (
            ID_GQA_PREFILL_CHUNK_FP8_E4M3,
            "gqa_prefill_chunk_fp8_e4m3_kernel",
        )
    } else {
        (ID_GQA_PREFILL_CHUNK_BF16, "gqa_prefill_chunk_bf16_kernel")
    };
    let sg = &device.caps().subgroup;
    let subgroup = sg.supports_basic && sg.supports_arithmetic;
    let tmpl = crate::shader::kv_precision_attn::Params::builder()
        .workgroup_size(KV_PRECISION_WORKGROUP_SIZE)
        .is_gqa(true)
        .is_fp8(is_fp8)
        .subgroup(subgroup)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device.as_ref(),
        id,
        entry_point,
        Some(&tmpl),
        None,
    );
    let kernel = device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile {id} failed: {err}")))?;
    entries.push(CachedGqaPrefillChunkPacked {
        device: key,
        is_fp8,
        kernel: std::sync::Arc::downgrade(&kernel),
    });
    drop(entries);
    Ok(kernel)
}

/// `@workgroup_size` for `kv_pack.tmpl.wgsl`.
pub const KV_PACK_WORKGROUP_SIZE: u32 = 64;

/// Kernel identifier for indirect `Bf16` KV-cache row packing in `DecodeReplayCache` (`L180.C`).
pub const ID_PACK_KV_BF16: KernelId = KernelId::new("pack_kv_bf16_kernel");

/// Push constants for `kv_pack.tmpl.wgsl` (`L180.C`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct PackKvReplayParams {
    /// Number of `f32` scalar elements packed into `out_words`.
    pub num_elements: u32,
    /// Word offset of plane start (`0` for K, `capacity * words_per_token` for V) when `INDIRECT_POS = true`.
    pub out_word_offset: u32,
}

/// Indirect-position `Bf16` KV decode and pack kernels for `DecodeReplayCache` (`L180.C`).
#[derive(Debug, Clone)]
pub struct Bf16KvIndirectKernels {
    /// Indirect-position `Bf16` GQA decode kernel.
    pub gqa_decode: std::sync::Arc<dyn ComputeKernel>,
    /// Indirect-position `Bf16` absorbed MLA decode kernel.
    pub mla_decode: std::sync::Arc<dyn ComputeKernel>,
    /// Indirect-position `Bf16` KV-cache row packing kernel.
    pub pack_kv: std::sync::Arc<dyn ComputeKernel>,
}

/// Compile indirect-position `Bf16` KV kernels for `DecodeReplayCache` (`L180.C`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader compilation fails on `device`.
pub fn compile_bf16_kv_indirect_kernels(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<Bf16KvIndirectKernels> {
    let caps = device.caps();
    let subgroup = caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.effective_subgroup_size() > 0;
    let gqa_tpl = crate::shader::kv_precision_attn::Params::builder()
        .workgroup_size(KV_PRECISION_WORKGROUP_SIZE)
        .is_gqa(true)
        .is_fp8(false)
        .subgroup(subgroup)
        .indirect_pos(true)
        .build()
        .template();
    let mla_tpl = crate::shader::kv_precision_attn::Params::builder()
        .workgroup_size(KV_PRECISION_WORKGROUP_SIZE)
        .is_gqa(false)
        .is_fp8(false)
        .subgroup(false)
        .indirect_pos(true)
        .build()
        .template();
    let pack_tpl = crate::shader::kv_pack::Params::builder()
        .workgroup_size(KV_PACK_WORKGROUP_SIZE)
        .is_fp8(false)
        .indirect_pos(true)
        .build()
        .template();
    let compile_one = |id: KernelId, ep: &'static str, tpl: &wgsl_tmpl::Template| {
        let spec = crate::embedded_spirv::resolve_kernel_spec(device, id, ep, Some(tpl), None);
        device
            .compile(&spec)
            .map_err(|err| Error::Compute(format!("compile indirect {id} failed: {err}")))
    };
    Ok(Bf16KvIndirectKernels {
        gqa_decode: compile_one(ID_GQA_DECODE_BF16, "gqa_decode_bf16_kernel", &gqa_tpl)?,
        mla_decode: compile_one(
            ID_MLA_DECODE_BF16,
            "mla_decode_absorbed_bf16_kernel",
            &mla_tpl,
        )?,
        pack_kv: compile_one(ID_PACK_KV_BF16, "main", &pack_tpl)?,
    })
}

/// `@workgroup_size` for `kv_cache_write.tmpl.wgsl`.
pub const KV_CACHE_WRITE_WORKGROUP_SIZE: u32 = 64;

/// `@workgroup_size` for `kv_precision_attn.tmpl.wgsl`.
///
/// Must equal `GQA_GROUP_STRIDE_DIM` (128): `include/gqa_core.tmpl.wgsl` only takes its
/// grouped fast path when `WORKGROUP_SIZE == GQA_GROUP_STRIDE_DIM`, and 64 silently fell back to
/// the per-head path (measured 2× slower attention on bf16 KV caches). It also matches
/// `GQA_ATTENTION_WORKGROUP_SIZE` used for f32 caches and the shader's `test-matrix`.
pub const KV_PRECISION_WORKGROUP_SIZE: u32 = 128;

/// Geometry specification for `MLA` absorbed decode attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaKvGeom {
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Compressed KV `LoRA` rank ($d_{c,kv}$).
    pub kv_lora_rank: usize,
    /// Non-rotary Q/K head dimension ($d_{h,nope}$).
    pub qk_nope_dim: usize,
    /// Rotary Q/K head dimension ($d_{h,rope}$).
    pub qk_rope_dim: usize,
    /// Value head dimension ($d_{h,v}$).
    pub v_head_dim: usize,
}

impl MlaKvGeom {
    /// Standard full-scale `MLA` geometry (`16` heads, `512` KV rank, `128` nope, `64` rope, `128` v).
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            num_heads: MLA_NUM_HEADS,
            kv_lora_rank: MLA_KV_LORA_RANK,
            qk_nope_dim: MLA_QK_NOPE_DIM,
            qk_rope_dim: MLA_QK_ROPE_DIM,
            v_head_dim: MLA_V_HEAD_DIM,
        }
    }

    /// Total Q/K head dimension (`qk_nope_dim + qk_rope_dim`).
    #[must_use]
    pub const fn qk_head_dim(self) -> usize {
        self.qk_nope_dim.saturating_add(self.qk_rope_dim)
    }

    /// Total cached elements per token (`kv_lora_rank + qk_rope_dim`).
    #[must_use]
    pub const fn latent_cache_dim(self) -> usize {
        self.kv_lora_rank.saturating_add(self.qk_rope_dim)
    }

    /// Softmax scaling factor `1.0 / sqrt(qk_head_dim)`.
    #[must_use]
    pub fn softmax_scale(self) -> f32 {
        let d = f32::from(match u16::try_from(self.qk_head_dim()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 192,
        });
        d.powf(-0.5)
    }
}

impl Default for MlaKvGeom {
    fn default() -> Self {
        Self::standard()
    }
}

/// Push constant parameters for `mla_decode_absorbed_bf16_kernel` and `mla_decode_absorbed_fp8_e4m3_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct MlaKvQuantParams {
    /// Number of cached tokens in sequence history.
    pub seq_len: u32,
    /// Number of query heads.
    pub num_heads: u32,
    /// Compressed KV `LoRA` rank.
    pub kv_lora_rank: u32,
    /// Non-rotary Q/K head dimension.
    pub qk_nope_dim: u32,
    /// Rotary Q/K head dimension.
    pub qk_rope_dim: u32,
    /// Value head dimension.
    pub v_head_dim: u32,
    /// Softmax attention scale `1.0 / sqrt(qk_head_dim)`.
    pub scale: f32,
    /// Per-tensor scale for `Fp8E4m3` cache (`1.0` for `Bf16`).
    pub kv_scale: f32,
}

/// Push constant parameters for `gqa_decode_bf16_kernel` and `gqa_decode_fp8_e4m3_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct GqaKvQuantParams {
    /// Number of cached tokens in sequence history.
    pub seq_len: u32,
    /// Number of query attention heads.
    pub num_heads: u32,
    /// Number of key/value attention heads.
    pub num_kv_heads: u32,
    /// Dimension per head.
    pub head_dim: u32,
    /// Softmax attention scale.
    pub scale: f32,
    /// Attention logit softcapping value (`0.0` if disabled).
    pub softcap: f32,
    /// Sliding window size (`0` if full context).
    pub sliding_window: u32,
    /// Per-tensor scale for `Fp8E4m3` K cache (`1.0` for `Bf16`).
    pub k_scale: f32,
    /// Per-tensor scale for `Fp8E4m3` V cache (`1.0` for `Bf16`).
    pub v_scale: f32,
    /// Padding words for 16-byte alignment.
    pub pad0: u32,
    /// Padding words for 16-byte alignment.
    pub pad1: u32,
    /// Physical KV ring/linear token capacity for `INDIRECT_POS = true` (`params.cap_tokens`; `0` in direct mode).
    pub pad2: u32,
}

/// Push constant parameters for `kv_cache_write_f32` (`kv_cache_write.tmpl.wgsl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct KvCacheWriteF32Params {
    /// Number of `f32` elements per slice (`kv_dim` for GQA, `latent_dim` for MLA).
    pub num_elements: u32,
    /// Destination element offset for `src_a` (`k` in GQA, `kv_a` in MLA).
    pub dst_offset_a: u32,
    /// Destination element offset for `src_b` (`v` in GQA).
    pub dst_offset_b: u32,
    /// Non-zero when `src_b` should also be written (`1` for GQA K+V, `0` for single-tensor MLA).
    pub write_second: u32,
}

/// Kernel identifier for GPU `Fp8E4m3` KV row packing (`pack_kv_fp8_kernel`).
pub const ID_PACK_KV_FP8: KernelId = KernelId::new("pack_kv_fp8_kernel");
/// Kernel identifier for GPU `Q4_0` KV row packing (`pack_kv_q4_0_kernel`, `L180.C`).
pub const ID_PACK_KV_Q4_0: KernelId = KernelId::new("pack_kv_q4_0_kernel");

const KV_PACK_ENTRY: &str = "main";
const GQA_DECODE_BF16_ENTRY: &str = "gqa_decode_bf16_kernel";
const GQA_DECODE_FP8_ENTRY: &str = "gqa_decode_fp8_e4m3_kernel";

/// Packed GQA KV cache storage format supported by `kv_pack.tmpl.wgsl` (`L180.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvPackMode {
    /// Two `bf16` elements packed per `u32` word.
    Bf16,
    /// Four `fp8_e4m3` elements packed per `u32` word (unit scale).
    Fp8E4m3,
    /// Two 32-element `Q4_0` subblocks (`9` `u32` words per `64` elements).
    Q4_0,
}

impl KvPackMode {
    /// Returns the number of packed `u32` words emitted for one token of length `kv_dim`.
    #[must_use]
    pub const fn words_per_token(self, kv_dim: usize) -> usize {
        match self {
            Self::Bf16 => kv_dim.div_ceil(2),
            Self::Fp8E4m3 => kv_dim.div_ceil(4),
            Self::Q4_0 => kv_dim.div_ceil(Q4_0_SUPERBLOCK_ELEMS) * Q4_0_WORDS_PER_SUPERBLOCK,
        }
    }

    /// Returns the [`KernelId`] of this `kv_pack` variant.
    #[must_use]
    pub const fn kernel_id(self) -> KernelId {
        match self {
            Self::Bf16 => ID_PACK_KV_BF16,
            Self::Fp8E4m3 => ID_PACK_KV_FP8,
            Self::Q4_0 => ID_PACK_KV_Q4_0,
        }
    }
}

/// Push constant parameters for indirect-position `kv_pack.tmpl.wgsl` (`INDIRECT_POS = true`, `L180.C`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct PackKvIndirectParams {
    /// Number of `f32` elements in the source K or V vector (`kv_dim`).
    pub num_elements: u32,
    /// Base destination `u32` word offset for slot `0` of this K or V tensor.
    pub base_word_offset: u32,
    /// Physical ring/linear token capacity (`0` disables modulo wrap).
    pub cap_tokens: u32,
    /// Stride in `u32` words between adjacent token slots.
    pub words_per_token: u32,
}

/// Compile a direct (`INDIRECT_POS = false`) or indirect (`INDIRECT_POS = true`) `kv_pack` kernel (`L180.C`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader expansion or pipeline compilation fails.
pub fn compile_kv_pack_kernel(
    device: &dyn gpu_compute::ComputeDevice,
    mode: KvPackMode,
    indirect_pos: bool,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let (is_fp8, is_q4_0) = match mode {
        KvPackMode::Bf16 => (false, false),
        KvPackMode::Fp8E4m3 => (true, false),
        KvPackMode::Q4_0 => (false, true),
    };
    let tpl = crate::shader::kv_pack::Params::builder()
        .workgroup_size(KV_PACK_WORKGROUP_SIZE)
        .is_fp8(is_fp8)
        .is_q4_0(is_q4_0)
        .indirect_pos(indirect_pos)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        mode.kernel_id(),
        KV_PACK_ENTRY,
        Some(&tpl),
        None,
    );
    device.compile(&spec).map_err(|e| {
        Error::Compute(format!(
            "compile kv_pack ({mode:?}, indirect={indirect_pos}): {e}"
        ))
    })
}

/// Compile an indirect-position `kv_pack` kernel reading `pos` from `step_words[0]` (`L180.C`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader expansion or pipeline compilation fails.
pub fn compile_kv_pack_indirect_kernel(
    device: &dyn gpu_compute::ComputeDevice,
    mode: KvPackMode,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    compile_kv_pack_kernel(device, mode, true)
}

/// Compile an indirect-position compressed GQA decode kernel (`Bf16` when `!is_fp8`,
/// `Fp8E4m3`/`Q8_0`/`Q4_0` when `is_fp8`) reading `seq_len` from `step_words[1]` (`L180.C`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader expansion or pipeline compilation fails.
pub fn compile_gqa_decode_kv_quant_indirect_kernel(
    device: &dyn gpu_compute::ComputeDevice,
    is_fp8: bool,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let sg = &device.caps().subgroup;
    let subgroup = sg.supports_basic && sg.supports_arithmetic;
    let tpl = crate::shader::kv_precision_attn::Params::builder()
        .workgroup_size(KV_PRECISION_WORKGROUP_SIZE)
        .is_gqa(true)
        .is_fp8(is_fp8)
        .subgroup(subgroup)
        .indirect_pos(true)
        .build()
        .template();
    let (id, entry) = if is_fp8 {
        (ID_GQA_DECODE_FP8_E4M3, GQA_DECODE_FP8_ENTRY)
    } else {
        (ID_GQA_DECODE_BF16, GQA_DECODE_BF16_ENTRY)
    };
    let spec = crate::embedded_spirv::resolve_kernel_spec(device, id, entry, Some(&tpl), None);
    device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile indirect {}: {e}", id.as_str())))
}

/// Compile the `kv_cache_write_f32` compute kernel on `device` without static strong ownership (`L169.C.2`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader expansion or device compilation fails.
pub fn compile_kv_cache_write_f32_kernel(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    static TEMPLATE: std::sync::OnceLock<gpu_compute::Template> = std::sync::OnceLock::new();
    let tmpl = TEMPLATE.get_or_init(|| {
        crate::shader::kv_cache_write::Params::builder()
            .workgroup_size(KV_CACHE_WRITE_WORKGROUP_SIZE)
            .build()
            .template()
    });
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_KV_CACHE_WRITE_F32,
        "main",
        Some(tmpl),
        None,
    );
    device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile kv_cache_write_f32 kernel: {e}")))
}

/// Compile (or retrieve via weak non-owning lookup) the `kv_cache_write_f32` compute kernel (`L169.C.2`).
///
/// Holds only a [`std::sync::Weak`] reference so a dropped `VkDevice` / `wgpu::Device` is never kept alive.
///
/// # Errors
/// Returns [`Error::Compute`] if shader expansion or device compilation fails.
pub fn get_or_compile_kv_cache_write_f32_kernel(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    static WEAK_CACHE: gpu_compute::PerDevice<std::sync::Weak<dyn ComputeKernel>> =
        gpu_compute::PerDevice::new();
    if let Some(weak) = WEAK_CACHE.get(device)
        && let Some(strong) = weak.upgrade()
    {
        return Ok(strong);
    }
    WEAK_CACHE.forget(device);
    let compiled = compile_kv_cache_write_f32_kernel(device.as_ref())?;
    let _weak = WEAK_CACHE.get_or_init(device, || std::sync::Arc::downgrade(&compiled));
    Ok(compiled)
}

/// `f32` bits with the sign cleared.
const F32_MAGNITUDE_MASK: u32 = 0x7FFF_FFFF;
/// `f32` bit pattern of `+inf`; larger magnitudes are NaN.
const F32_INFINITY_BITS: u32 = 0x7F80_0000;
/// Highest `f32` bit dropped by the `bf16` truncation (the rounding bit).
const BF16_ROUND_BIT: u32 = 0x0000_8000;
/// Rounding bit, sticky bits and the lowest kept bit: any of them besides the rounding bit makes a
/// set rounding bit round up (round half to even).
const BF16_ROUND_UP_MASK: u32 = 3 * BF16_ROUND_BIT - 1;
/// Quiet-NaN mantissa bit of a `bf16`.
const BF16_QUIET_NAN_BIT: u32 = 0x0040;
/// Bits dropped when narrowing `f32` to `bf16`.
const BF16_SHIFT: u32 = 16;

/// Branch-free `f32 -> bf16` narrowing (round half to even, NaN kept quiet), bit-identical to
/// `half::bf16::from_f32`, written so the packing loops vectorize. Returns the `bf16` bits in the
/// low 16 bits.
#[inline]
const fn f32_to_bf16_rne(value: f32) -> u32 {
    let bits = value.to_bits();
    let high = bits >> BF16_SHIFT;
    if bits & F32_MAGNITUDE_MASK > F32_INFINITY_BITS {
        high | BF16_QUIET_NAN_BIT
    } else if bits & BF16_ROUND_BIT != 0 && bits & BF16_ROUND_UP_MASK != 0 {
        high + 1
    } else {
        high
    }
}

/// Packs one pair (`lo`, `hi`) into a storage word, low half first.
#[inline]
const fn pack_bf16_pair(lo: f32, hi: f32) -> u32 {
    f32_to_bf16_rne(lo) | (f32_to_bf16_rne(hi) << BF16_SHIFT)
}

/// Pack an `f32` KV cache slice into 32-bit words containing 2 `bf16` values per `u32` word.
#[must_use]
pub fn pack_kv_bf16_words(values: &[f32]) -> Vec<u32> {
    let (pairs, tail) = values.as_chunks::<2>();
    let mut words: Vec<u32> = pairs
        .iter()
        .map(|&[lo, hi]| pack_bf16_pair(lo, hi))
        .collect();
    words.extend(tail.iter().map(|&lo| pack_bf16_pair(lo, 0.0)));
    words
}

/// Appends `values` packed as `bf16` pairs (storage words as `f32` bit patterns, the layout of a
/// `bf16` KV cache) to `out` without an intermediate allocation.
pub fn extend_packed_bf16_words(values: &[f32], out: &mut Vec<f32>) {
    let (pairs, tail) = values.as_chunks::<2>();
    out.reserve(pairs.len() + tail.len());
    out.extend(
        pairs
            .iter()
            .map(|&[lo, hi]| f32::from_bits(pack_bf16_pair(lo, hi))),
    );
    out.extend(
        tail.iter()
            .map(|&lo| f32::from_bits(pack_bf16_pair(lo, 0.0))),
    );
}

/// Round an `f32` KV cache slice through `bf16` precision (`f32 -> bf16 -> f32`).
#[must_use]
pub fn quantize_kv_bf16_f32(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|&v| bf16_bits_to_f32(f32_to_bf16_bits(v)))
        .collect()
}

/// Pack an `f32` KV cache slice into 32-bit words containing 4 `Fp8E4m3` bytes per `u32` word, returning `(words, scale)`.
#[must_use]
pub fn pack_kv_fp8_e4m3_words(values: &[f32]) -> (Vec<u32>, f32) {
    let mut max_abs = 0.0f32;
    for &v in values {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let scale = if max_abs > 0.0 {
        max_abs * (1.0 / FP8_E4M3_MAX_FINITE)
    } else {
        1.0
    };
    let inv_scale = 1.0 / scale;
    let words_len = values.len().div_ceil(4);
    let mut words = vec![0u32; words_len];
    for (w_idx, slot) in words.iter_mut().enumerate() {
        let base = w_idx * 4;
        let mut word = 0u32;
        for byte_idx in 0..4 {
            let v = values.get(base + byte_idx).copied().unwrap_or(0.0);
            let code = u32::from(f32_to_fp8_e4m3(v * inv_scale));
            word |= (code & 0xFF) << (byte_idx * 8);
        }
        *slot = word;
    }
    (words, scale)
}

/// Quantize-and-dequantize an `f32` KV cache slice through `Fp8E4m3` precision, returning `(dequantized_f32, scale)`.
#[must_use]
pub fn quantize_kv_fp8_e4m3_f32(values: &[f32]) -> (Vec<f32>, f32) {
    let mut max_abs = 0.0f32;
    for &v in values {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let scale = if max_abs > 0.0 {
        max_abs * (1.0 / FP8_E4M3_MAX_FINITE)
    } else {
        1.0
    };
    let inv_scale = 1.0 / scale;
    let dequant = values
        .iter()
        .map(|&v| scale * fp8_e4m3_to_f32(f32_to_fp8_e4m3(v * inv_scale)))
        .collect();
    (dequant, scale)
}

/// Canonical CPU reference for `MLA` absorbed decode (`mla_decode_absorbed`) across `KvPrecision::{F32, Bf16, Fp8E4m3}`.
pub fn mla_decode_absorbed_kv_cpu(
    q: &[f32],
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    seq_len: usize,
    geom: MlaKvGeom,
    precision: KvPrecision,
    out: &mut [f32],
) {
    let effective_cache: std::borrow::Cow<'_, [f32]> = match precision {
        KvPrecision::F32 => std::borrow::Cow::Borrowed(kv_cache),
        KvPrecision::Bf16 => std::borrow::Cow::Owned(quantize_kv_bf16_f32(kv_cache)),
        KvPrecision::Fp8E4m3 => std::borrow::Cow::Owned(quantize_kv_fp8_e4m3_f32(kv_cache).0),
        KvPrecision::WhtKv4 => {
            std::borrow::Cow::Owned(crate::kernels::wht_kv::roundtrip_mla_cache_wht_kv4_f32(
                kv_cache,
                geom.kv_lora_rank,
                geom.qk_rope_dim,
            ))
        }
    };

    let qk_head_dim = geom.qk_head_dim();
    let latent_cache_dim = geom.latent_cache_dim();
    let head_proj_stride = geom.qk_nope_dim + geom.v_head_dim;
    let scale = geom.softmax_scale();

    let mut qc = vec![0.0f32; geom.kv_lora_rank];
    let mut scores = vec![0.0f32; seq_len];
    let mut c_weighted = vec![0.0f32; geom.kv_lora_rank];

    for h in 0..geom.num_heads {
        let q_base = h * qk_head_dim;
        let unrotated_q = q.get(q_base..q_base + geom.qk_nope_dim).unwrap_or(&[]);
        let pe_q = q
            .get(q_base + geom.qk_nope_dim..q_base + qk_head_dim)
            .unwrap_or(&[]);

        let k_proj_base = h * head_proj_stride;
        let v_proj_base = k_proj_base + geom.qk_nope_dim;

        qc.fill(0.0);
        for (i, &uq) in unrotated_q.iter().enumerate() {
            let row_start = (k_proj_base + i) * geom.kv_lora_rank;
            let row = kv_b_proj
                .get(row_start..row_start + geom.kv_lora_rank)
                .unwrap_or(&[]);
            for (qc_val, &w) in qc.iter_mut().zip(row.iter()) {
                *qc_val += uq * w;
            }
        }

        let mut max_score = MLA_INITIAL_MAX_SCORE;
        for (t, s_slot) in scores.iter_mut().enumerate() {
            let cache_row = effective_cache
                .get(t * latent_cache_dim..(t + 1) * latent_cache_dim)
                .unwrap_or(&[]);
            let c_t = cache_row.get(..geom.kv_lora_rank).unwrap_or(&[]);
            let k_pe_t = cache_row
                .get(geom.kv_lora_rank..latent_cache_dim)
                .unwrap_or(&[]);
            let mut dot = 0.0f32;
            for (&qc_k, &c_k) in qc.iter().zip(c_t.iter()) {
                dot += qc_k * c_k;
            }
            for (&pe_j, &k_pe_j) in pe_q.iter().zip(k_pe_t.iter()) {
                dot += pe_j * k_pe_j;
            }
            let s = dot * scale;
            *s_slot = s;
            if s > max_score {
                max_score = s;
            }
        }

        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            let exp_s = (*s - max_score).exp();
            *s = exp_s;
            sum_exp += exp_s;
        }
        let inv_sum_exp = 1.0 / (sum_exp + MLA_SOFTMAX_EPSILON);

        c_weighted.fill(0.0);
        for (t, &exp_s) in scores.iter().enumerate() {
            let w = exp_s * inv_sum_exp;
            let c_t = effective_cache
                .get(t * latent_cache_dim..t * latent_cache_dim + geom.kv_lora_rank)
                .unwrap_or(&[]);
            for (cw, &ct) in c_weighted.iter_mut().zip(c_t.iter()) {
                *cw += w * ct;
            }
        }

        for i in 0..geom.v_head_dim {
            let v_row = (v_proj_base + i) * geom.kv_lora_rank;
            let mut val = 0.0f32;
            for (k, &cw) in c_weighted.iter().enumerate() {
                val += kv_b_proj.get(v_row + k).copied().unwrap_or(0.0) * cw;
            }
            if let Some(target) = out.get_mut(h * geom.v_head_dim + i) {
                *target = val;
            }
        }
    }
}

/// Dispatch `mla_decode_absorbed_bf16_kernel` or `mla_decode_absorbed_fp8_e4m3_kernel` on GPU.
///
/// # Errors
/// Returns [`Error::Compute`] if dimensions overflow `u32` or kernel dispatch fails.
pub fn mla_decode_absorbed_kv_gpu(
    kernel: &dyn ComputeKernel,
    q: &GpuTensor,
    kv_cache_words: &GpuTensor,
    kv_b_proj: &GpuTensor,
    out: &GpuTensor,
    (seq_len, geom, kv_scale): (usize, MlaKvGeom, f32),
) -> Result<()> {
    let params = MlaKvQuantParams {
        seq_len: u32::try_from(seq_len)
            .map_err(|e| Error::Compute(format!("seq_len overflow: {e}")))?,
        num_heads: u32::try_from(geom.num_heads)
            .map_err(|e| Error::Compute(format!("num_heads overflow: {e}")))?,
        kv_lora_rank: u32::try_from(geom.kv_lora_rank)
            .map_err(|e| Error::Compute(format!("kv_lora_rank overflow: {e}")))?,
        qk_nope_dim: u32::try_from(geom.qk_nope_dim)
            .map_err(|e| Error::Compute(format!("qk_nope_dim overflow: {e}")))?,
        qk_rope_dim: u32::try_from(geom.qk_rope_dim)
            .map_err(|e| Error::Compute(format!("qk_rope_dim overflow: {e}")))?,
        v_head_dim: u32::try_from(geom.v_head_dim)
            .map_err(|e| Error::Compute(format!("v_head_dim overflow: {e}")))?,
        scale: geom.softmax_scale(),
        kv_scale,
    };
    let grid = Dispatch::linear(params.num_heads);
    crate::kernels::dispatch_kernel_sync(
        q.device().as_ref(),
        kernel,
        grid,
        &[q, kv_cache_words, kv_b_proj, out],
        &params,
    )
}

/// Canonical CPU reference for Grouped-Query Attention decode (`attention_gqa`) across `KvPrecision::{F32, Bf16, Fp8E4m3}`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `params.head_dim` exceeds `MAX_GQA_HEAD_DIM`.
pub fn gqa_decode_kv_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    params: &GqaParams,
    precision: KvPrecision,
    out: &mut [f32],
) -> Result<()> {
    match precision {
        KvPrecision::F32 => gqa_decode_cpu(q, k, v, params, out),
        KvPrecision::Bf16 => {
            let k_q = quantize_kv_bf16_f32(k);
            let v_q = quantize_kv_bf16_f32(v);
            gqa_decode_cpu(q, &k_q, &v_q, params, out)
        }
        KvPrecision::Fp8E4m3 => {
            let (k_q, _) = quantize_kv_fp8_e4m3_f32(k);
            let (v_q, _) = quantize_kv_fp8_e4m3_f32(v);
            gqa_decode_cpu(q, &k_q, &v_q, params, out)
        }
        KvPrecision::WhtKv4 => {
            crate::kernels::wht_kv::gqa_decode_wht_kv4_unpacked_cpu(q, k, v, params, out)
        }
    }
}

/// Dispatch `gqa_decode_bf16_kernel` or `gqa_decode_fp8_e4m3_kernel` on GPU.
///
/// # Errors
/// Returns [`Error::Compute`] if kernel dispatch fails.
pub fn gqa_decode_kv_gpu(
    kernel: &dyn ComputeKernel,
    q: &GpuTensor,
    k_words: &GpuTensor,
    v_words: &GpuTensor,
    out: &GpuTensor,
    params: GqaParams,
    (k_scale, v_scale): (f32, f32),
) -> Result<()> {
    crate::kernels::attention_gqa::validate_gqa_qkv_prep_head_dim(params.head_dim as usize)?;
    let kv_params = GqaKvQuantParams {
        seq_len: params.seq_len,
        num_heads: params.num_heads,
        num_kv_heads: params.num_kv_heads,
        head_dim: params.head_dim,
        scale: params.scale,
        softcap: params.softcap,
        sliding_window: params.sliding_window,
        k_scale,
        v_scale,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let grid = Dispatch::x(params.num_heads);
    crate::kernels::dispatch_kernel_sync(
        q.device().as_ref(),
        kernel,
        grid,
        &[q, k_words, v_words, out],
        &kv_params,
    )
}

/// Group size for `IQ4_NL` block-quantized KV cache (`32` elements per `f16` scale).
pub const KV_IQ4_NL_GROUP_SIZE: usize = 32;
/// Number of `u32` words per pair of `IQ4_NL` 32-element blocks (`1` scale word + `8` nibble words = `9` words = `36 B` per `64` elements).
pub const KV_IQ4_NL_WORDS_PER_PAIR: usize = 9;
/// Canonical 16-entry non-linear 4-bit reconstruction lookup table (`ggml-common.h` `kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// `bf16` bit mask with the sign cleared.
const BF16_MAGNITUDE_MASK: u32 = 0x7FFF;
/// `bf16` magnitude of `+inf`; any larger magnitude is a NaN.
const BF16_INFINITY_MAGNITUDE: u32 = 0x7F80;
/// Bit offset of the high `bf16` half of a packed storage word.
const BF16_HIGH_SHIFT: u32 = 16;

/// Whether any `bf16` value packed two per word (stored as `f32` bit patterns) is NaN, decided on
/// the raw bits without unpacking.
#[must_use]
pub fn bf16_pairs_have_nan(words: &[f32]) -> bool {
    words.iter().any(|w| {
        let bits = w.to_bits();
        (bits & BF16_MAGNITUDE_MASK) > BF16_INFINITY_MAGNITUDE
            || ((bits >> BF16_HIGH_SHIFT) & BF16_MAGNITUDE_MASK) > BF16_INFINITY_MAGNITUDE
    })
}

/// Unpack `u32` words containing 2 `bf16` values per word into `num_elements` `f32` values.
#[must_use]
pub fn unpack_kv_bf16_words(words: &[u32], num_elements: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_elements);
    for &w in words {
        if out.len() >= num_elements {
            break;
        }
        let lo = (w & 0xFFFF) as u16;
        out.push(bf16_bits_to_f32(lo));
        if out.len() >= num_elements {
            break;
        }
        let hi = (w >> 16) as u16;
        out.push(bf16_bits_to_f32(hi));
    }
    out.resize(num_elements, 0.0);
    out
}

/// Unpack `u32` words containing 4 `Fp8E4m3` bytes per word into `num_elements` `f32` values scaled by `scale`.
#[must_use]
pub fn unpack_kv_fp8_e4m3_words(words: &[u32], scale: f32, num_elements: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_elements);
    for &w in words {
        for byte_idx in 0..4 {
            if out.len() >= num_elements {
                break;
            }
            let code = ((w >> (byte_idx * 8)) & 0xFF) as u8;
            out.push(fp8_e4m3_to_f32(code) * scale);
        }
    }
    out.resize(num_elements, 0.0);
    out
}

fn iq4_nl_group_scale_and_indices(group: &[f32]) -> (u16, [u8; KV_IQ4_NL_GROUP_SIZE]) {
    let mut min_val = 0.0_f32;
    let mut max_val = 0.0_f32;
    for &x in group {
        if x.is_finite() {
            min_val = min_val.min(x);
            max_val = max_val.max(x);
        }
    }
    let raw_scale = (-min_val / 127.0_f32).max(max_val / 113.0_f32);
    let scale_f16 = half::f16::from_f32(raw_scale);
    let scale_bits = scale_f16.to_bits();
    let d = scale_f16.to_f32();
    let mut indices = [8u8; KV_IQ4_NL_GROUP_SIZE];
    if d <= f32::EPSILON {
        return (0u16, [0u8; KV_IQ4_NL_GROUP_SIZE]);
    }
    let inv_d = 1.0_f32 / d;
    for (slot, &x) in indices.iter_mut().zip(group.iter()) {
        if !x.is_finite() {
            *slot = 8;
            continue;
        }
        let target = x * inv_d;
        let mut best_idx = 0u8;
        let mut best_err = f32::INFINITY;
        for (idx, &code) in KVALUES_IQ4NL.iter().enumerate() {
            let err = (target - f32::from(code)).abs();
            if err < best_err {
                best_err = err;
                best_idx = match u8::try_from(idx).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
            }
        }
        *slot = best_idx;
    }
    (scale_bits, indices)
}

/// Pack an `f32` KV cache slice into `u32` words using `IQ4_NL` non-linear 4-bit blocks (`9` `u32` words = `36 B` per `64` elements).
#[must_use]
pub fn pack_kv_iq4_nl_words(values: &[f32]) -> Vec<u32> {
    let pairs = values.len().div_ceil(KV_IQ4_NL_GROUP_SIZE * 2);
    let mut out = Vec::with_capacity(pairs * KV_IQ4_NL_WORDS_PER_PAIR);
    for pair_idx in 0..pairs {
        let base0 = pair_idx * KV_IQ4_NL_GROUP_SIZE * 2;
        let end0 = (base0 + KV_IQ4_NL_GROUP_SIZE).min(values.len());
        let grp0 = values.get(base0..end0).unwrap_or(&[]);
        let base1 = base0 + KV_IQ4_NL_GROUP_SIZE;
        let end1 = (base1 + KV_IQ4_NL_GROUP_SIZE).min(values.len());
        let grp1 = if base1 < values.len() {
            values.get(base1..end1).unwrap_or(&[])
        } else {
            &[]
        };
        let (s0, q0) = iq4_nl_group_scale_and_indices(grp0);
        let (s1, q1) = iq4_nl_group_scale_and_indices(grp1);
        out.push(u32::from(s0) | (u32::from(s1) << 16));
        for grp_quants in [&q0, &q1] {
            for w in 0..4 {
                let mut packed = 0u32;
                for sub in 0..8 {
                    let nib = match grp_quants.get(w * 8 + sub) {
                        Some(&q) => u32::from(q & 0x0F),
                        None => 0,
                    };
                    packed |= nib << (sub * 4);
                }
                out.push(packed);
            }
        }
    }
    out
}

/// Unpack `IQ4_NL` `u32` words (`9` words per `64` elements) back into `num_elements` `f32` values.
#[must_use]
pub fn unpack_kv_iq4_nl_words(words: &[u32], num_elements: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_elements);
    let pairs = num_elements.div_ceil(KV_IQ4_NL_GROUP_SIZE * 2);
    for pair_idx in 0..pairs {
        let w_base = pair_idx * KV_IQ4_NL_WORDS_PER_PAIR;
        let scale_word = if let Some(&w) = words.get(w_base) {
            w
        } else {
            0
        };
        let s0_bits = (scale_word & 0xFFFF) as u16;
        let s1_bits = (scale_word >> 16) as u16;
        let d0 = if s0_bits == 0 {
            0.0_f32
        } else {
            half::f16::from_bits(s0_bits).to_f32()
        };
        let d1 = if s1_bits == 0 {
            0.0_f32
        } else {
            half::f16::from_bits(s1_bits).to_f32()
        };
        for (grp_sub, scale) in [(0usize, d0), (1usize, d1)] {
            let q_base = w_base + 1 + grp_sub * 4;
            for w in 0..4 {
                let q_word = if let Some(&qw) = words.get(q_base + w) {
                    qw
                } else {
                    0
                };
                for sub in 0..8 {
                    if out.len() >= num_elements {
                        return out;
                    }
                    let nib = ((q_word >> (sub * 4)) & 0x0F) as usize;
                    let code = if scale == 0.0 {
                        0.0_f32
                    } else {
                        f32::from(match KVALUES_IQ4NL.get(nib) {
                            Some(&k) => k,
                            None => 0,
                        }) * scale
                    };
                    out.push(code);
                }
            }
        }
    }
    out.resize(num_elements, 0.0);
    out
}

/// Round an `f32` KV cache slice through `IQ4_NL` non-linear 4-bit block quantization.
#[must_use]
pub fn quantize_kv_iq4_nl_f32(values: &[f32]) -> Vec<f32> {
    let packed = pack_kv_iq4_nl_words(values);
    unpack_kv_iq4_nl_words(&packed, values.len())
}

const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_WORDS_PER_BLOCK: usize = 9;
/// Number of `f32` elements packed into one `Q4_0` KV superblock (`2` subblocks of `32`).
pub const Q4_0_SUPERBLOCK_ELEMS: usize = 64;
/// Number of `u32` words storing one `Q4_0` KV superblock (`1` `bf16x2` scale word + `8` nibble words).
pub const Q4_0_WORDS_PER_SUPERBLOCK: usize = 9;
const Q8_MAX_INT: f32 = 120.0;
const Q4_MAX_INT: f32 = 7.0;
const Q4_BIAS: i32 = 8;

/// Pack an `f32` KV cache slice into `f32`-word-typed `Q8_0` blocks (`9` words per `32` elements).
#[must_use]
pub fn pack_kv_q8_0_words(values: &[f32]) -> Vec<f32> {
    let mut out =
        Vec::with_capacity(values.len().div_ceil(Q8_0_BLOCK_ELEMS) * Q8_0_WORDS_PER_BLOCK);
    for block in values.chunks(Q8_0_BLOCK_ELEMS) {
        let max_abs = block.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let d_scale = if max_abs > 0.0 {
            max_abs / Q8_MAX_INT
        } else {
            0.0
        };
        let inv_scale = if d_scale > 0.0 { 1.0 / d_scale } else { 0.0 };
        out.push(d_scale);
        for w_idx in 0..8 {
            let base = w_idx * 4;
            let mut bytes = [0u8; 4];
            for (lane, dst_b) in bytes.iter_mut().enumerate() {
                let v = block.get(base + lane).copied().unwrap_or(0.0);
                // NOLINT: clamped to [-120.0, 120.0] before i8 cast
                #[expect(clippy::cast_possible_truncation, reason = "clamped to i8 range")]
                let q = (v * inv_scale).round().clamp(-Q8_MAX_INT, Q8_MAX_INT) as i8;
                *dst_b = q.to_le_bytes()[0];
            }
            out.push(f32::from_bits(u32::from_le_bytes(bytes)));
        }
    }
    out
}

/// Unpack `Q8_0` words (`9` words per `32` elements) into `num_elements` `f32` values.
#[must_use]
pub fn unpack_kv_q8_0_words(words: &[f32], num_elements: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_elements);
    for block_words in words.chunks(Q8_0_WORDS_PER_BLOCK) {
        let d_scale = block_words.first().copied().unwrap_or(0.0);
        for &w_f32 in block_words.get(1..).unwrap_or(&[]) {
            for b in w_f32.to_bits().to_le_bytes() {
                if out.len() >= num_elements {
                    break;
                }
                out.push(f32::from(i8::from_le_bytes([b])) * d_scale);
            }
        }
    }
    out.resize(num_elements, 0.0);
    out
}

/// Pack an `f32` KV cache slice into `f32`-word-typed `Q4_0` superblocks (`9` words per `64` elements).
#[must_use]
pub fn pack_kv_q4_0_words(values: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(
        values.len().div_ceil(Q4_0_SUPERBLOCK_ELEMS) * Q4_0_WORDS_PER_SUPERBLOCK,
    );
    for superblock in values.chunks(Q4_0_SUPERBLOCK_ELEMS) {
        let b0 = superblock
            .get(..Q8_0_BLOCK_ELEMS.min(superblock.len()))
            .unwrap_or(&[]);
        let b1 = superblock.get(Q8_0_BLOCK_ELEMS..).unwrap_or(&[]);
        let max0 = b0.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let max1 = b1.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let d0_bits = f32_to_bf16_bits(if max0 > 0.0 { max0 / Q4_MAX_INT } else { 0.0 });
        let d1_bits = f32_to_bf16_bits(if max1 > 0.0 { max1 / Q4_MAX_INT } else { 0.0 });
        let (d0, d1) = (bf16_bits_to_f32(d0_bits), bf16_bits_to_f32(d1_bits));
        out.push(f32::from_bits(
            u32::from(d0_bits) | (u32::from(d1_bits) << 16),
        ));
        for (sub_block, d_val) in [(b0, d0), (b1, d1)] {
            let inv = if d_val > 0.0 { 1.0 / d_val } else { 0.0 };
            for w_idx in 0..4 {
                let base = w_idx * 8;
                let mut word_u32 = 0u32;
                for lane in 0..8 {
                    let v = sub_block.get(base + lane).copied().unwrap_or(0.0);
                    // NOLINT: clamped to [-8.0, 7.0] before i32 cast
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "quantized nibble shifted into [0, 15]"
                    )]
                    let nibble = (((v * inv).round().clamp(-8.0, Q4_MAX_INT) as i32) + Q4_BIAS)
                        as u32
                        & 0x0F;
                    word_u32 |= nibble << (lane * 4);
                }
                out.push(f32::from_bits(word_u32));
            }
        }
    }
    out
}

/// Unpack `Q4_0` words (`9` words per `64` elements) into `num_elements` `f32` values.
#[must_use]
pub fn unpack_kv_q4_0_words(words: &[f32], num_elements: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_elements);
    for sb_words in words.chunks(Q4_0_WORDS_PER_SUPERBLOCK) {
        let [s0, s1, s2, s3] = sb_words
            .first()
            .copied()
            .unwrap_or(0.0)
            .to_bits()
            .to_le_bytes();
        let (d0, d1) = (
            bf16_bits_to_f32(u16::from_le_bytes([s0, s1])),
            bf16_bits_to_f32(u16::from_le_bytes([s2, s3])),
        );
        for (sub_words, d_val) in [
            (sb_words.get(1..5).unwrap_or(&[]), d0),
            (sb_words.get(5..9).unwrap_or(&[]), d1),
        ] {
            for &w_f32 in sub_words {
                let bits = w_f32.to_bits();
                for lane in 0..8 {
                    if out.len() >= num_elements {
                        break;
                    }
                    let nibble = ((bits >> (lane * 4)) & 0x0F) as u8;
                    let q = f32::from(nibble) - 8.0_f32;
                    out.push(q * d_val);
                }
            }
        }
    }
    out.resize(num_elements, 0.0);
    out
}
