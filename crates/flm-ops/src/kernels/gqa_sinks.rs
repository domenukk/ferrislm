//! Per-head learned attention-sink (`HAS_SINKS = true`) GQA kernel compilation helpers.
//!
//! Covers both dense `f32` KV caches (`attention_gqa.tmpl.wgsl`) and packed `Bf16` / `Fp8E4m3` /
//! `Q8_0` / `Q4_0` KV caches (`kv_precision_attn.tmpl.wgsl`), for direct decode, indirect-position
//! replay decode, and chunked prefill.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{Error, Result};
use gpu_compute::{
    ComputeDevice,
    kernel::{ComputeKernel, KernelId},
};

use super::{
    attention_gqa::GQA_ATTENTION_WORKGROUP_SIZE, kv_precision::KV_PRECISION_WORKGROUP_SIZE,
};
use crate::{embedded_spirv::resolve_kernel_spec, shader};

/// Kernel identifier for dense `f32` GQA decode with per-head attention sinks (`HAS_SINKS = true`).
pub const ID_GQA_DECODE_SINKS: KernelId = KernelId::new("gqa_decode_sinks");
/// Kernel identifier for dense `f32` GQA prefill with per-head attention sinks (`HAS_SINKS = true`).
pub const ID_GQA_PREFILL_SINKS: KernelId = KernelId::new("gqa_prefill_sinks");
/// Kernel identifier for dense `f32` chunked GQA prefill with per-head attention sinks (`HAS_SINKS = true`).
pub const ID_GQA_PREFILL_CHUNK_SINKS: KernelId = KernelId::new("gqa_prefill_chunk_sinks");
/// Kernel identifier for packed `Bf16` GQA decode with per-head attention sinks (`HAS_SINKS = true`).
pub const ID_GQA_DECODE_BF16_SINKS: KernelId = KernelId::new("gqa_decode_bf16_sinks");
/// Kernel identifier for packed `Fp8E4m3` / `Q8_0` / `Q4_0` GQA decode with per-head attention sinks.
pub const ID_GQA_DECODE_FP8_E4M3_SINKS: KernelId = KernelId::new("gqa_decode_fp8_e4m3_sinks");
/// Kernel identifier for packed `Bf16` chunked GQA prefill with per-head attention sinks.
pub const ID_GQA_PREFILL_CHUNK_BF16_SINKS: KernelId = KernelId::new("gqa_prefill_chunk_bf16_sinks");
/// Kernel identifier for packed `Fp8E4m3` / `Q8_0` / `Q4_0` chunked GQA prefill with per-head attention sinks.
pub const ID_GQA_PREFILL_CHUNK_FP8_E4M3_SINKS: KernelId =
    KernelId::new("gqa_prefill_chunk_fp8_e4m3_sinks");

const GQA_DECODE_ENTRY: &str = "gqa_decode_kernel";
const GQA_PREFILL_CHUNK_ENTRY: &str = "gqa_prefill_chunk_kernel";
const GQA_DECODE_BF16_ENTRY: &str = "gqa_decode_bf16_kernel";
const GQA_DECODE_FP8_ENTRY: &str = "gqa_decode_fp8_e4m3_kernel";
const GQA_PREFILL_CHUNK_BF16_ENTRY: &str = "gqa_prefill_chunk_bf16_kernel";
const GQA_PREFILL_CHUNK_FP8_ENTRY: &str = "gqa_prefill_chunk_fp8_e4m3_kernel";

/// Selects which GQA attention-sink kernel variant to compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GqaSinkKernelVariant {
    /// Dense `f32` decode (`attention_gqa.tmpl.wgsl`, `gqa_decode_kernel`).
    DenseDecode {
        /// Whether `step_words` provides `seq_len` (`INDIRECT_POS = true`).
        indirect_pos: bool,
    },
    /// Dense `f32` chunked prefill (`attention_gqa.tmpl.wgsl`, `gqa_prefill_chunk_kernel`).
    DensePrefillChunk,
    /// Packed `Bf16` or `Fp8E4m3`/`Q8_0`/`Q4_0` decode (`kv_precision_attn.tmpl.wgsl`).
    PackedDecode {
        /// `false` for `Bf16`, `true` for `Fp8E4m3` / `Q8_0` / `Q4_0`.
        is_fp8: bool,
        /// Whether `step_words` provides `seq_len` (`INDIRECT_POS = true`).
        indirect_pos: bool,
    },
    /// Packed `Bf16` or `Fp8E4m3`/`Q8_0`/`Q4_0` chunked prefill (`kv_precision_attn.tmpl.wgsl`).
    PackedPrefillChunk {
        /// `false` for `Bf16`, `true` for `Fp8E4m3` / `Q8_0` / `Q4_0`.
        is_fp8: bool,
    },
}

struct CachedSinkKernel {
    device: Weak<dyn ComputeDevice>,
    variant: GqaSinkKernelVariant,
    kernel: Weak<dyn ComputeKernel>,
}

fn device_supports_gqa_subgroups(device: &dyn ComputeDevice) -> bool {
    let caps = device.caps();
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.effective_subgroup_size() > 0
}

fn compile_sink_kernel_uncached(
    device: &dyn ComputeDevice,
    variant: GqaSinkKernelVariant,
) -> Result<Arc<dyn ComputeKernel>> {
    let subgroup = device_supports_gqa_subgroups(device);
    let (id, entry_point, tpl) = match variant {
        GqaSinkKernelVariant::DenseDecode { indirect_pos } => (
            ID_GQA_DECODE_SINKS,
            GQA_DECODE_ENTRY,
            shader::attention_gqa::Params::builder()
                .scalar(shader::attention_gqa::Scalar::F32)
                .workgroup_size(GQA_ATTENTION_WORKGROUP_SIZE)
                .subgroup(subgroup)
                .indirect_pos(indirect_pos)
                .has_sinks(true)
                .build()
                .template(),
        ),
        GqaSinkKernelVariant::DensePrefillChunk => (
            ID_GQA_PREFILL_CHUNK_SINKS,
            GQA_PREFILL_CHUNK_ENTRY,
            shader::attention_gqa::Params::builder()
                .scalar(shader::attention_gqa::Scalar::F32)
                .workgroup_size(GQA_ATTENTION_WORKGROUP_SIZE)
                .subgroup(subgroup)
                .indirect_pos(false)
                .has_sinks(true)
                .build()
                .template(),
        ),
        GqaSinkKernelVariant::PackedDecode {
            is_fp8,
            indirect_pos,
        } => {
            let (id, entry) = if is_fp8 {
                (ID_GQA_DECODE_FP8_E4M3_SINKS, GQA_DECODE_FP8_ENTRY)
            } else {
                (ID_GQA_DECODE_BF16_SINKS, GQA_DECODE_BF16_ENTRY)
            };
            let tpl = shader::kv_precision_attn::Params::builder()
                .workgroup_size(KV_PRECISION_WORKGROUP_SIZE)
                .is_gqa(true)
                .is_fp8(is_fp8)
                .subgroup(subgroup)
                .indirect_pos(indirect_pos)
                .has_sinks(true)
                .build()
                .template();
            (id, entry, tpl)
        }
        GqaSinkKernelVariant::PackedPrefillChunk { is_fp8 } => {
            let (id, entry) = if is_fp8 {
                (
                    ID_GQA_PREFILL_CHUNK_FP8_E4M3_SINKS,
                    GQA_PREFILL_CHUNK_FP8_ENTRY,
                )
            } else {
                (
                    ID_GQA_PREFILL_CHUNK_BF16_SINKS,
                    GQA_PREFILL_CHUNK_BF16_ENTRY,
                )
            };
            let tpl = shader::kv_precision_attn::Params::builder()
                .workgroup_size(KV_PRECISION_WORKGROUP_SIZE)
                .is_gqa(true)
                .is_fp8(is_fp8)
                .subgroup(subgroup)
                .indirect_pos(false)
                .has_sinks(true)
                .build()
                .template();
            (id, entry, tpl)
        }
    };
    let spec = resolve_kernel_spec(device, id, entry_point, Some(&tpl), None);
    device
        .compile(&spec)
        .map_err(|err| match super::device_error(&err) {
            Error::Compute(reason) => Error::Compute(format!("compile {id} failed: {reason}")),
            other => other,
        })
}

/// Compiles (or fetches from the per-device cache) the requested GQA attention-sink kernel.
///
/// # Errors
/// Returns [`Error::DeviceLost`] or [`Error::Compute`] if compilation or cache locking fails.
pub fn get_or_compile_gqa_sink_kernel(
    device: &Arc<dyn ComputeDevice>,
    variant: GqaSinkKernelVariant,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedSinkKernel>>> = OnceLock::new();
    let mut entries = CACHE
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .map_err(|err| Error::Compute(format!("gqa_sink kernel cache lock poisoned: {err}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0 && entry.kernel.strong_count() > 0);
    let key = Arc::downgrade(device);
    if let Some(existing) = entries
        .iter()
        .find(|entry| Weak::ptr_eq(&entry.device, &key) && entry.variant == variant)
        .and_then(|entry| entry.kernel.upgrade())
    {
        return Ok(existing);
    }
    let kernel = compile_sink_kernel_uncached(device.as_ref(), variant)?;
    entries.push(CachedSinkKernel {
        device: key,
        variant,
        kernel: Arc::downgrade(&kernel),
    });
    drop(entries);
    Ok(kernel)
}

/// Compiles an indirect-position GQA attention-sink kernel directly on `device` (without `Arc`).
///
/// # Errors
/// Returns [`Error::DeviceLost`] or [`Error::Compute`] if compilation fails.
pub fn compile_gqa_sink_indirect_kernel(
    device: &dyn ComputeDevice,
    variant: GqaSinkKernelVariant,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_sink_kernel_uncached(device, variant)
}
