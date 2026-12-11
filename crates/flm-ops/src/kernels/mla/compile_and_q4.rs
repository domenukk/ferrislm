//! Custom-dimension, indirect-position, DSA sparse, and 4-bit quantized MLA kernel compilation.

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use flm_common::{Error, Result};
use gpu_compute::{
    ComputeDevice,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
};

use super::{
    ID_MLA_ABSORB_Q_Q4, ID_MLA_DECODE, ID_MLA_DECODE_DSA, ID_MLA_DECODE_DSA_Q4, ID_MLA_DECODE_Q4,
    ID_MLA_DECODE_REDUCE_Q4, ID_MLA_PREFILL, ID_MLA_PREFILL_ABSORBED, LABEL_NUM_HEADS,
    MLA_DECODE_DSA_ENTRY, MLA_DECODE_ENTRY, MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS,
    MLA_QK_HEAD_DIM, MLA_QK_NOPE_DIM, MLA_QK_ROPE_DIM, MLA_V_HEAD_DIM, MLA_WORKGROUP_SIZE,
    compile_resolved_tpl, compile_wgsl_direct, compile_wgsl_entry, device_supports_subgroup,
    mla_decode_cpu, mla_dim_u32, mla_params_for_seq,
    splitk::{ID_MLA_DECODE_SPLITK, MLA_DECODE_SPLITK_ENTRY, build_splitk_params},
};
use crate::tensor::GpuTensor;

const MLA_DECODE_Q4_ENTRY: &str = "mla_decode_q4_kernel";
const MLA_DECODE_DSA_Q4_ENTRY: &str = "mla_decode_dsa_q4_kernel";
const MLA_ABSORB_Q_Q4_ENTRY: &str = "mla_absorb_q_q4_kernel";
const MLA_DECODE_REDUCE_Q4_ENTRY: &str = "mla_decode_reduce_q4_kernel";
const MLA_PREFILL_ENTRY: &str = "mla_prefill_kernel";
const MLA_PREFILL_ABSORBED_ENTRY: &str = "mla_prefill_absorbed_kernel";

const LABEL_MLA: &str = "mla";
const LABEL_MLA_INDIRECT: &str = "mla_indirect";
const LABEL_MLA_DECODE_DSA: &str = "mla_decode_dsa";
const LABEL_QK_HEAD_DIM: &str = "qk_head_dim";
const LABEL_QK_NOPE_DIM: &str = "qk_nope_dim";
const LABEL_QK_ROPE_DIM: &str = "qk_rope_dim";
const LABEL_V_HEAD_DIM: &str = "v_head_dim";
const LABEL_KV_LORA_RANK: &str = "kv_lora_rank";

const SUBGROUP_SIZE_16: u32 = 16;
const SUBGROUP_SIZE_32: u32 = 32;
const SUBGROUP_SIZE_64: u32 = 64;
const PREFILL_ABSORBED_LORA_MULTIPLIER: u32 = 4;

const Q4_STD_KV_LORA_RANK: u32 = 512;
const Q4_STD_LATENT_CACHE_DIM: u32 = 576;
const Q4_STD_NUM_HEADS: u32 = 16;
const Q4_STD_QK_HEAD_DIM: u32 = 192;
const Q4_STD_QK_NOPE_DIM: u32 = 128;
const Q4_STD_QK_ROPE_DIM: u32 = 64;
const Q4_STD_V_HEAD_DIM: u32 = 128;
const Q4_STD_TOKENS_PER_SPLIT: u32 = 256;

/// 4-bit quantized-`kv_b_proj` MLA decode kernels (`mla_decode_q4`, `mla_decode_dsa_q4`, `mla_absorb_q_q4`, `mla_decode_reduce_q4`).
#[derive(Debug, Clone)]
pub struct MlaQ4Kernels {
    /// Single-split 4-bit MLA decode (`ID_MLA_DECODE_Q4`).
    pub decode: Arc<dyn ComputeKernel>,
    /// Indirect-position 4-bit MLA decode reading `seq_len` from `step_words[1]` (`INDIRECT_POS = true`).
    pub decode_indirect: Arc<dyn ComputeKernel>,
    /// Indexed DSA sparse 4-bit MLA decode (`ID_MLA_DECODE_DSA_Q4`).
    pub decode_dsa: Arc<dyn ComputeKernel>,
    /// Indirect-position indexed DSA sparse 4-bit MLA decode clamping `selected` via `step_words[1]` (`L180.C`).
    pub decode_dsa_indirect: Arc<dyn ComputeKernel>,
    /// Stage 0 4-bit query absorption (`ID_MLA_ABSORB_Q_Q4`).
    pub absorb_q: Arc<dyn ComputeKernel>,
    /// Stage 2 4-bit Split-K reduction + `W_UV` lowering (`ID_MLA_DECODE_REDUCE_Q4`).
    pub reduce: Arc<dyn ComputeKernel>,
    /// Indirect-position stage 2 4-bit Split-K reduction deriving `num_splits` from `step_words[1]` (`L180.C`).
    pub reduce_indirect: Arc<dyn ComputeKernel>,
}

/// Returns `true` when `device` supports the lane-isolated 16-lane `subgroupShuffleXor` butterfly
/// required by `mla_decode_q4` and `mla_decode_reduce_q4` (`L196.A`).
#[must_use]
pub const fn device_supports_mla_q4(caps: &gpu_compute::DeviceCaps) -> bool {
    let eff_sg = caps.effective_subgroup_size();
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && (eff_sg == SUBGROUP_SIZE_16 || eff_sg == SUBGROUP_SIZE_32 || eff_sg == SUBGROUP_SIZE_64)
}

/// Compile the 4-bit quantized-`kv_b_proj` MLA decode kernel suite.
///
/// # Errors
/// Returns [`Error::Compute`] if shader expansion or pipeline compilation fails.
pub fn compile_mla_q4_kernels(device: &dyn ComputeDevice) -> Result<MlaQ4Kernels> {
    let subgroup = device_supports_mla_q4(device.caps());
    let base = crate::shader::mla_decode_q4::Params::builder()
        .scalar(crate::shader::mla_decode_q4::Scalar::F32)
        .workgroup_size(MLA_WORKGROUP_SIZE)
        .kv_lora_rank(Q4_STD_KV_LORA_RANK)
        .latent_cache_dim(Q4_STD_LATENT_CACHE_DIM)
        .num_heads(Q4_STD_NUM_HEADS)
        .qk_head_dim(Q4_STD_QK_HEAD_DIM)
        .qk_nope_dim(Q4_STD_QK_NOPE_DIM)
        .qk_rope_dim(Q4_STD_QK_ROPE_DIM)
        .v_head_dim(Q4_STD_V_HEAD_DIM)
        .subgroup(subgroup)
        .dsa_indexed(false)
        .indirect_pos(false)
        .build();
    let base_tpl = base.template();
    let indirect_tpl = crate::shader::mla_decode_q4::Params {
        indirect_pos: true,
        ..base
    }
    .template();
    let dsa_tpl = crate::shader::mla_decode_q4::Params {
        dsa_indexed: true,
        ..base
    }
    .template();
    let dsa_indirect_tpl = crate::shader::mla_decode_q4::Params {
        dsa_indexed: true,
        indirect_pos: true,
        ..base
    }
    .template();
    let reduce_base = crate::shader::mla_decode_reduce_q4::Params::builder()
        .scalar(crate::shader::mla_decode_reduce_q4::Scalar::F32)
        .workgroup_size(MLA_WORKGROUP_SIZE)
        .kv_lora_rank(Q4_STD_KV_LORA_RANK)
        .qk_nope_dim(Q4_STD_QK_NOPE_DIM)
        .v_head_dim(Q4_STD_V_HEAD_DIM)
        .subgroup(subgroup)
        .tokens_per_split(Q4_STD_TOKENS_PER_SPLIT)
        .build();
    let reduce_tpl = reduce_base.template();
    let reduce_indirect_tpl = crate::shader::mla_decode_reduce_q4::Params {
        indirect_pos: true,
        ..reduce_base
    }
    .template();
    let compile_q4 =
        |id: KernelId, ep: &'static str, tpl| compile_resolved_tpl(device, id, ep, tpl);
    Ok(MlaQ4Kernels {
        decode: compile_q4(ID_MLA_DECODE_Q4, MLA_DECODE_Q4_ENTRY, &base_tpl)?,
        decode_indirect: compile_q4(ID_MLA_DECODE_Q4, MLA_DECODE_Q4_ENTRY, &indirect_tpl)?,
        decode_dsa: compile_q4(ID_MLA_DECODE_DSA_Q4, MLA_DECODE_DSA_Q4_ENTRY, &dsa_tpl)?,
        decode_dsa_indirect: compile_q4(
            ID_MLA_DECODE_DSA_Q4,
            MLA_DECODE_DSA_Q4_ENTRY,
            &dsa_indirect_tpl,
        )?,
        absorb_q: compile_q4(ID_MLA_ABSORB_Q_Q4, MLA_ABSORB_Q_Q4_ENTRY, &base_tpl)?,
        reduce: compile_q4(
            ID_MLA_DECODE_REDUCE_Q4,
            MLA_DECODE_REDUCE_Q4_ENTRY,
            &reduce_tpl,
        )?,
        reduce_indirect: compile_q4(
            ID_MLA_DECODE_REDUCE_Q4,
            MLA_DECODE_REDUCE_Q4_ENTRY,
            &reduce_indirect_tpl,
        )?,
    })
}

type WeakMlaQ4Tuple = [std::sync::Weak<dyn ComputeKernel>; 7];

static MLA_Q4_CACHE: gpu_compute::PerDevice<WeakMlaQ4Tuple> = gpu_compute::PerDevice::new();
static MLA_Q4_DECODE_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static MLA_Q4_DSA_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static MLA_Q4_SPLITK_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// Number of single-split `ID_MLA_DECODE_Q4` dispatches recorded (`L173.D.1`).
#[must_use]
pub fn mla_q4_decode_dispatches() -> u64 {
    MLA_Q4_DECODE_DISPATCHES.load(Ordering::Acquire)
}

/// Number of sparse `ID_MLA_DECODE_DSA_Q4` dispatches recorded (`L173.D.1`).
#[must_use]
pub fn mla_q4_dsa_dispatches() -> u64 {
    MLA_Q4_DSA_DISPATCHES.load(Ordering::Acquire)
}

/// Number of Split-K (`ID_MLA_ABSORB_Q_Q4` + `ID_MLA_DECODE_REDUCE_Q4`) dispatches recorded (`L173.D.1`).
#[must_use]
pub fn mla_q4_splitk_dispatches() -> u64 {
    MLA_Q4_SPLITK_DISPATCHES.load(Ordering::Acquire)
}

/// Total number of 4-bit MLA Q4 decode executions recorded (`L173.D.1`).
#[must_use]
pub fn mla_q4_total_dispatches() -> u64 {
    mla_q4_decode_dispatches() + mla_q4_dsa_dispatches() + mla_q4_splitk_dispatches()
}

/// Reset all 4-bit MLA Q4 dispatch telemetry counters to zero (`L173.D.1`).
pub fn reset_mla_q4_telemetry() {
    for ctr in [
        &MLA_Q4_DECODE_DISPATCHES,
        &MLA_Q4_DSA_DISPATCHES,
        &MLA_Q4_SPLITK_DISPATCHES,
    ] {
        ctr.store(0, Ordering::Release);
    }
}

/// Increment single-split `ID_MLA_DECODE_Q4` dispatch telemetry (`L173.D.1`).
pub fn record_mla_q4_decode_dispatch() {
    MLA_Q4_DECODE_DISPATCHES.fetch_add(1, Ordering::Relaxed);
}

/// Increment sparse `ID_MLA_DECODE_DSA_Q4` dispatch telemetry (`L173.D.1`).
pub fn record_mla_q4_dsa_dispatch() {
    MLA_Q4_DSA_DISPATCHES.fetch_add(1, Ordering::Relaxed);
}

/// Increment Split-K (`ID_MLA_ABSORB_Q_Q4` + `ID_MLA_DECODE_REDUCE_Q4`) dispatch telemetry (`L173.D.1`).
pub fn record_mla_q4_splitk_dispatch() {
    MLA_Q4_SPLITK_DISPATCHES.fetch_add(1, Ordering::Relaxed);
}

/// Retrieve or compile the [`MlaQ4Kernels`] for `device` via weak non-owning lookup.
///
/// Prefer [`crate::registry::KernelRegistry::mla_q4_kernels`] when a [`crate::registry::KernelRegistry`] is available.
///
/// # Errors
/// Returns [`Error::Compute`] if compilation fails.
pub fn get_or_compile_mla_q4_kernels(device: &Arc<dyn ComputeDevice>) -> Result<MlaQ4Kernels> {
    if let Some([w0, w1, w2, w3, w4, w5, w6]) = MLA_Q4_CACHE.get(device)
        && let (
            Some(decode),
            Some(decode_indirect),
            Some(decode_dsa),
            Some(decode_dsa_indirect),
            Some(absorb_q),
            Some(reduce),
            Some(reduce_indirect),
        ) = (
            w0.upgrade(),
            w1.upgrade(),
            w2.upgrade(),
            w3.upgrade(),
            w4.upgrade(),
            w5.upgrade(),
            w6.upgrade(),
        )
    {
        return Ok(MlaQ4Kernels {
            decode,
            decode_indirect,
            decode_dsa,
            decode_dsa_indirect,
            absorb_q,
            reduce,
            reduce_indirect,
        });
    }
    MLA_Q4_CACHE.forget(device);
    let c = compile_mla_q4_kernels(device.as_ref())?;
    let _weak_entry = MLA_Q4_CACHE.get_or_init(device, || {
        [
            Arc::downgrade(&c.decode),
            Arc::downgrade(&c.decode_indirect),
            Arc::downgrade(&c.decode_dsa),
            Arc::downgrade(&c.decode_dsa_indirect),
            Arc::downgrade(&c.absorb_q),
            Arc::downgrade(&c.reduce),
            Arc::downgrade(&c.reduce_indirect),
        ]
    });
    Ok(c)
}

/// Specialized MLA decode and prefill GPU kernels compiled for explicit MLA dimensions.
#[derive(Debug, Clone)]
pub struct MlaCustomKernels {
    /// Decode kernel (`ID_MLA_DECODE`).
    pub decode: Arc<dyn ComputeKernel>,
    /// Indirect-position decode kernel (`ID_MLA_DECODE`, `INDIRECT_POS = true`, `L172.A.1`).
    pub decode_indirect: Arc<dyn ComputeKernel>,
    /// Indexed DSA sparse decode kernel (`ID_MLA_DECODE_DSA`, `L158.C.2`).
    pub decode_dsa: Arc<dyn ComputeKernel>,
    /// Prefill kernel (`ID_MLA_PREFILL`).
    pub prefill: Arc<dyn ComputeKernel>,
    /// Absorbed multi-token prefill kernel (`ID_MLA_PREFILL_ABSORBED`) when dimensions fit workgroup scratch.
    pub prefill_absorbed: Option<Arc<dyn ComputeKernel>>,
}

const fn build_mla_params(
    scalar: crate::shader::Scalar,
    dims: [u32; 6],
    subgroup: bool,
    indirect_pos: bool,
) -> crate::shader::mla::Params {
    let [
        num_heads,
        qk_head_dim,
        nope_dim,
        rope_dim,
        v_head_dim,
        kv_lora_rank,
    ] = dims;
    crate::shader::mla::Params::builder()
        .scalar(scalar)
        .workgroup_size(MLA_WORKGROUP_SIZE)
        .num_heads(num_heads)
        .qk_head_dim(qk_head_dim)
        .qk_nope_dim(nope_dim)
        .qk_rope_dim(rope_dim)
        .v_head_dim(v_head_dim)
        .kv_lora_rank(kv_lora_rank)
        .latent_cache_dim(kv_lora_rank.saturating_add(rope_dim))
        .subgroup(subgroup)
        .indirect_pos(indirect_pos)
        .build()
}

/// Compile specialized `mla_decode`, `mla_decode_dsa`, and `mla_prefill` GPU kernels for explicit MLA dimensions.
///
/// # Errors
/// Returns [`Error::Compute`] if shader template expansion or pipeline compilation fails.
pub fn compile_mla_kernels_for_dims(
    device: &dyn ComputeDevice,
    num_heads: u32,
    qk_head_dim: u32,
    nope_dim: u32,
    rope_dim: u32,
    v_head_dim: u32,
    kv_lora_rank: u32,
) -> Result<MlaCustomKernels> {
    let dims = [
        num_heads,
        qk_head_dim,
        nope_dim,
        rope_dim,
        v_head_dim,
        kv_lora_rank,
    ];
    let base_params = build_mla_params(
        crate::shader::mla::Scalar::F32,
        dims,
        device_supports_subgroup(device),
        false,
    );
    let expand_mla = |p: crate::shader::mla::Params, label: &str| {
        p.expand()
            .map_err(|e| Error::Compute(format!("expand {label} failed: {e}")))
    };
    let wgsl = expand_mla(base_params, LABEL_MLA)?;
    let indirect_wgsl = expand_mla(
        crate::shader::mla::Params {
            indirect_pos: true,
            ..base_params
        },
        LABEL_MLA_INDIRECT,
    )?;
    let dsa_wgsl = expand_mla(
        crate::shader::mla::Params {
            dsa_indexed: true,
            ..base_params
        },
        LABEL_MLA_DECODE_DSA,
    )?;
    let is_default = dims.map(|d| d as usize)
        == [
            MLA_NUM_HEADS,
            MLA_QK_HEAD_DIM,
            MLA_QK_NOPE_DIM,
            MLA_QK_ROPE_DIM,
            MLA_V_HEAD_DIM,
            MLA_KV_LORA_RANK,
        ];
    let compile_fn = if is_default {
        compile_wgsl_entry
    } else {
        compile_wgsl_direct
    };
    let prefill_absorbed = if kv_lora_rank <= PREFILL_ABSORBED_LORA_MULTIPLIER * MLA_WORKGROUP_SIZE
        && nope_dim <= MLA_WORKGROUP_SIZE
        && rope_dim <= MLA_WORKGROUP_SIZE
        && v_head_dim <= MLA_WORKGROUP_SIZE
    {
        let abs_wgsl = crate::shader::mla_prefill_absorbed::Params::builder()
            .scalar(crate::shader::mla_prefill_absorbed::Scalar::F32)
            .workgroup_size(MLA_WORKGROUP_SIZE)
            .kv_lora_rank(kv_lora_rank)
            .latent_cache_dim(kv_lora_rank.saturating_add(rope_dim))
            .num_heads(num_heads)
            .qk_head_dim(qk_head_dim)
            .qk_nope_dim(nope_dim)
            .qk_rope_dim(rope_dim)
            .v_head_dim(v_head_dim)
            .build()
            .expand()
            .map_err(|e| Error::Compute(format!("expand mla_prefill_absorbed failed: {e}")))?;
        Some(compile_fn(
            device,
            ID_MLA_PREFILL_ABSORBED,
            MLA_PREFILL_ABSORBED_ENTRY,
            &abs_wgsl,
        )?)
    } else {
        None
    };
    Ok(MlaCustomKernels {
        decode: compile_fn(device, ID_MLA_DECODE, MLA_DECODE_ENTRY, &wgsl)?,
        decode_indirect: compile_fn(device, ID_MLA_DECODE, MLA_DECODE_ENTRY, &indirect_wgsl)?,
        decode_dsa: compile_fn(device, ID_MLA_DECODE_DSA, MLA_DECODE_DSA_ENTRY, &dsa_wgsl)?,
        prefill: compile_fn(device, ID_MLA_PREFILL, MLA_PREFILL_ENTRY, &wgsl)?,
        prefill_absorbed,
    })
}

fn standard_mla_dims_u32() -> Result<[u32; 6]> {
    Ok([
        mla_dim_u32(MLA_NUM_HEADS, LABEL_NUM_HEADS)?,
        mla_dim_u32(MLA_QK_HEAD_DIM, LABEL_QK_HEAD_DIM)?,
        mla_dim_u32(MLA_QK_NOPE_DIM, LABEL_QK_NOPE_DIM)?,
        mla_dim_u32(MLA_QK_ROPE_DIM, LABEL_QK_ROPE_DIM)?,
        mla_dim_u32(MLA_V_HEAD_DIM, LABEL_V_HEAD_DIM)?,
        mla_dim_u32(MLA_KV_LORA_RANK, LABEL_KV_LORA_RANK)?,
    ])
}

fn compile_standard_mla_kernels(device: &dyn ComputeDevice) -> Result<MlaCustomKernels> {
    let [h, qk, nope, rope, v, rank] = standard_mla_dims_u32()?;
    compile_mla_kernels_for_dims(device, h, qk, nope, rope, v, rank)
}

/// Compile standard-dimension indirect-position `(mla_decode, mla_decode_splitk)` kernels reading
/// `seq_len` from `step_words[1]` (`L172.A.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if `dtype` is unsupported or pipeline compilation fails.
pub fn compile_mla_decode_indirect_kernels(
    device: &dyn ComputeDevice,
    dtype: flm_common::DType,
) -> Result<(Arc<dyn ComputeKernel>, Arc<dyn ComputeKernel>)> {
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::Scalar::F32,
        flm_common::DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::Compute(format!(
                "MLA indirect decode supports F32 / F16 activations, not {other:?}"
            )));
        }
    };
    let subgroup = device_supports_subgroup(device);
    let mla_tpl = build_mla_params(scalar, standard_mla_dims_u32()?, subgroup, true).template();
    let splitk_tpl = build_splitk_params(subgroup, true).template();
    Ok((
        compile_resolved_tpl(device, ID_MLA_DECODE, MLA_DECODE_ENTRY, &mla_tpl)?,
        compile_resolved_tpl(
            device,
            ID_MLA_DECODE_SPLITK,
            MLA_DECODE_SPLITK_ENTRY,
            &splitk_tpl,
        )?,
    ))
}

/// Compile an indirect-position indexed DSA MLA decode kernel for explicit `dims` (`L180.C`).
///
/// `dims` orders `[num_heads, qk_head_dim, nope_dim, rope_dim, v_head_dim, kv_lora_rank]`.
///
/// # Errors
/// Returns [`Error::Compute`] if `dtype` is unsupported or pipeline compilation fails.
pub fn compile_mla_decode_dsa_indirect_for_dims(
    device: &dyn ComputeDevice,
    dtype: flm_common::DType,
    dims: [u32; 6],
) -> Result<Arc<dyn ComputeKernel>> {
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::Scalar::F32,
        flm_common::DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::Compute(format!(
                "MLA DSA indirect decode supports F32 / F16 activations, not {other:?}"
            )));
        }
    };
    let subgroup = device_supports_subgroup(device);
    let base = build_mla_params(scalar, dims, subgroup, true);
    let dsa_indirect = crate::shader::mla::Params {
        dsa_indexed: true,
        ..base
    };
    let is_default = dims.map(|d| d as usize)
        == [
            MLA_NUM_HEADS,
            MLA_QK_HEAD_DIM,
            MLA_QK_NOPE_DIM,
            MLA_QK_ROPE_DIM,
            MLA_V_HEAD_DIM,
            MLA_KV_LORA_RANK,
        ];
    if is_default {
        compile_resolved_tpl(
            device,
            ID_MLA_DECODE_DSA,
            MLA_DECODE_DSA_ENTRY,
            &dsa_indirect.template(),
        )
    } else {
        let wgsl = dsa_indirect
            .expand()
            .map_err(|e| Error::Compute(format!("expand mla_decode_dsa_indirect failed: {e}")))?;
        compile_wgsl_direct(device, ID_MLA_DECODE_DSA, MLA_DECODE_DSA_ENTRY, &wgsl)
    }
}

/// Compile the baseline single-split `mla.tmpl.wgsl` (`ID_MLA_DECODE`) GPU kernel.
///
/// # Errors
/// Returns [`Error::Compute`] if shader template expansion or pipeline compilation fails.
pub fn compile_mla_decode_kernel(device: &dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>> {
    Ok(compile_standard_mla_kernels(device)?.decode)
}

/// Compile the indexed DSA sparse `mla_decode_dsa_kernel` (`ID_MLA_DECODE_DSA`, `L158.C.2`) GPU kernel.
///
/// # Errors
/// Returns [`Error::Compute`] if shader template expansion or pipeline compilation fails.
pub fn compile_mla_decode_dsa_kernel(device: &dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>> {
    Ok(compile_standard_mla_kernels(device)?.decode_dsa)
}

/// Exact CPU reference for indexed DSA sparse MLA decode over `selected_positions` (`L158.C.2`).
pub fn mla_decode_dsa_cpu(
    q: &[f32],
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    selected_positions: &[u32],
    out: &mut [f32],
) {
    let active_k = selected_positions.len();
    let mut gathered_kv = vec![0.0f32; active_k * MLA_LATENT_CACHE_DIM];
    for (idx, &pos_u32) in selected_positions.iter().enumerate() {
        let pos = pos_u32 as usize;
        if let (Some(src), Some(dst)) = (
            kv_cache.get(pos * MLA_LATENT_CACHE_DIM..(pos + 1) * MLA_LATENT_CACHE_DIM),
            gathered_kv.get_mut(idx * MLA_LATENT_CACHE_DIM..(idx + 1) * MLA_LATENT_CACHE_DIM),
        ) {
            dst.copy_from_slice(src);
        }
    }
    mla_decode_cpu(q, &gathered_kv, kv_b_proj, active_k, out);
}

/// Arguments for indexed DSA sparse MLA decode execution (`L158.C.2`).
#[derive(Clone, Copy, Debug)]
pub struct MlaDecodeDsaArgs<'a> {
    /// Query tensor (Q).
    pub q: &'a GpuTensor,
    /// Key-Value latent cache tensor.
    pub kv_cache: &'a GpuTensor,
    /// B-projection weight tensor.
    pub kv_b_proj: &'a GpuTensor,
    /// Selected token position indices for DSA routing.
    pub selected_positions: &'a GpuTensor,
    /// Output destination tensor.
    pub out: &'a GpuTensor,
    /// Total cached sequence length.
    pub cached_seq_len: usize,
    /// Selected active token count.
    pub selected_count: usize,
}

/// Dispatch `mla_decode_dsa_kernel` (`@binding(4) selected_positions`) synchronously on GPU (`L158.C.2`).
///
/// # Errors
/// Returns [`Error::Compute`] if sequence parameters overflow `u32` or kernel dispatch fails.
pub fn mla_decode_dsa_gpu(kernel: &dyn ComputeKernel, args: &MlaDecodeDsaArgs<'_>) -> Result<()> {
    let params = mla_params_for_seq(args.selected_count.min(args.cached_seq_len))?;
    crate::kernels::dispatch_kernel_sync(
        args.q.device().as_ref(),
        kernel,
        Dispatch::linear(params.num_heads),
        &[
            args.q,
            args.kv_cache,
            args.kv_b_proj,
            args.out,
            args.selected_positions,
        ],
        &params,
    )
}
