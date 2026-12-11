//! Split-K absorbed MLA decode kernels, CPU reference, and recording helpers (`L75.H.4`).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    ComputeDevice,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use super::{
    ID_MLA_DECODE_SPLITK_FP8_BF16, LABEL_NUM_HEADS, LABEL_SEQ_LEN,
    MLA_DECODE_SPLITK_FP8_BF16_ENTRY, MLA_HEAD_PROJ_STRIDE, MLA_INITIAL_MAX_SCORE,
    MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM, MLA_QK_HEAD_DIM_F32,
    MLA_QK_NOPE_DIM, MLA_SOFTMAX_EPSILON, MLA_V_HEAD_DIM, MLA_V_PROJ_OFFSET, MLA_WORKGROUP_SIZE,
    compile_resolved_tpl, compile_wgsl_entry, device_supports_subgroup, mla_dim_u32,
};
use crate::tensor::GpuTensor;

/// Kernel identifier for GPU query weight absorption (`q_absorbed = concat(q_nope @ W_UK, q_rope)`, `L75.H.4`).
pub const ID_MLA_ABSORB_Q: KernelId = KernelId::new("mla_absorb_q");
/// Kernel identifier for Split-K absorbed MLA decode stage 1 (`L75.H.4`).
pub const ID_MLA_DECODE_SPLITK: KernelId = KernelId::new("mla_decode_splitk");
/// Kernel identifier for Split-K absorbed MLA decode stage 2 reduction (`L75.H.4`).
pub const ID_MLA_DECODE_REDUCE: KernelId = KernelId::new("mla_decode_reduce");
/// Number of KV tokens assigned to each Split-K workgroup (`4` `BlockTable` pages/split = 256 tokens).
pub const MLA_SPLITK_TOKENS_PER_SPLIT: usize = 256;
/// High-occupancy token stride per Split-K workgroup (`64` tokens/split -> `32–64` WGs on `2K–4K+` context).
const MLA_SPLITK_HIGH_OCCUPANCY_TOKENS_PER_SPLIT: usize = 64;
/// Maximum number of sequence splits `S` (`clamp(ceil(L / 256), 1, 64)`).
pub const MLA_SPLITK_MAX_SPLITS: usize = 64;

const MLA_ABSORB_Q_ENTRY: &str = "mla_absorb_q_kernel";
pub(super) const MLA_DECODE_SPLITK_ENTRY: &str = "mla_decode_splitk_kernel";
const MLA_DECODE_REDUCE_ENTRY: &str = "mla_decode_reduce_kernel";
const LABEL_NUM_SPLITS: &str = "num_splits";
const ERR_EMPTY_MLA_TEST_MATRIX: &str = "empty mla TEST_MATRIX";

const STD_NUM_HEADS_U32: u32 = 16;
const STD_KV_LORA_RANK_U32: u32 = 512;
const STD_QK_ROPE_DIM_U32: u32 = 64;
const STD_LATENT_CACHE_DIM_U32: u32 = 576;
const STD_TOKENS_PER_SPLIT_U32: u32 = 256;
const STD_V_HEAD_DIM_U32: u32 = 128;
const STD_HEAD_PROJ_STRIDE_U32: u32 = 256;
const STD_V_PROJ_OFFSET_U32: u32 = 128;
const LSE_PAIR_LEN: usize = 2;
const F32_BYTES_U64: u64 = 4;
const SPLITK_LSE_SLOT_BYTES: u64 = (MLA_NUM_HEADS * LSE_PAIR_LEN) as u64 * F32_BYTES_U64;
const SPLITK_LATENT_SLOT_BYTES: u64 = (MLA_NUM_HEADS * MLA_KV_LORA_RANK) as u64 * F32_BYTES_U64;

/// Push constants for `mla_decode_splitk.tmpl.wgsl` (`L75.H.4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct MlaSplitKParams {
    /// Total number of tokens in KV history (`L`).
    pub seq_len: u32,
    /// Number of active splits `S` (or upper split bound under `INDIRECT_POS`).
    pub num_splits: u32,
    /// Attention scale `1 / sqrt(192)`.
    pub scale: f32,
    /// Optional per-split token stride override under `INDIRECT_POS` (`0` uses shader default `256`).
    pub pad0: u32,
}

impl MlaSplitKParams {
    /// High-occupancy token stride per Split-K workgroup (`64` tokens/split -> `32–64` WGs on `2K–4K+` context).
    pub const HIGH_OCCUPANCY_TOKENS_PER_SPLIT: usize = MLA_SPLITK_HIGH_OCCUPANCY_TOKENS_PER_SPLIT;
    /// `u32` representation of [`Self::HIGH_OCCUPANCY_TOKENS_PER_SPLIT`] for push constants (`L188.E`).
    pub const HIGH_OCCUPANCY_TOKENS_PER_SPLIT_U32: u32 = 64;

    /// High-occupancy Split-K workgroup count `clamp(ceil(seq_len / 64), 1, 64)` (`L188.E`).
    #[must_use]
    pub const fn high_occupancy_splits(seq_len: usize) -> usize {
        mla_splitk_high_occupancy_splits(seq_len)
    }
}

/// Push constants for `mla_decode_reduce.tmpl.wgsl` (`L75.H.4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct MlaReduceParams {
    /// Number of active splits `S` (or upper split bound under `INDIRECT_POS`).
    pub num_splits: u32,
    /// Number of attention heads (`16`).
    pub num_heads: u32,
    /// Optional per-split token stride override under `INDIRECT_POS` (`0` uses shader default `256`).
    pub pad0: u32,
    /// Reduction output mode (`0` = dense `W_UV` lowering; `1` = write weighted latent `c_weighted`).
    pub pad1: u32,
}

impl MlaReduceParams {
    /// Standard mode: reduce partials and contract with dense `W_UV` (`kv_b_proj`).
    pub const MODE_DENSE_UV: u32 = 0;
    /// Latent-only mode: write reduced weighted latent `c_weighted[num_heads, KV_LORA_RANK]` (`L188.E`).
    pub const MODE_LATENT_ONLY: u32 = 1;
}

/// Computes `S = clamp(ceil(seq_len / 256), 1, 64)` (`L75.H.4`).
#[must_use]
pub const fn mla_splitk_num_splits(seq_len: usize) -> usize {
    if seq_len == 0 {
        return 1;
    }
    let raw = seq_len.div_ceil(MLA_SPLITK_TOKENS_PER_SPLIT);
    if raw < 1 {
        1
    } else if raw > MLA_SPLITK_MAX_SPLITS {
        MLA_SPLITK_MAX_SPLITS
    } else {
        raw
    }
}

/// Computes high-occupancy Split-K grid size `clamp(ceil(seq_len / 64), 1, 64)` (`L188.E`).
///
/// Used automatically by [`record_mla_decode_splitk`] whenever the caller's `partial_lse` and
/// `partial_latent` buffers have capacity for more splits than [`mla_splitk_num_splits`].
#[must_use]
const fn mla_splitk_high_occupancy_splits(seq_len: usize) -> usize {
    if seq_len == 0 {
        return 1;
    }
    let raw = seq_len.div_ceil(MLA_SPLITK_HIGH_OCCUPANCY_TOKENS_PER_SPLIT);
    if raw < 1 {
        1
    } else if raw > MLA_SPLITK_MAX_SPLITS {
        MLA_SPLITK_MAX_SPLITS
    } else {
        raw
    }
}

/// Pre-projects all 16 query heads `q[16, 192]` with `W_UK[h]` into `q_absorbed[16, 576]` (`512` `qc` + `64` `q_rope`).
pub fn preproject_mla_q_absorbed_cpu(q: &[f32], kv_b_proj: &[f32], out_q_absorbed: &mut [f32]) {
    for h in 0..MLA_NUM_HEADS {
        let q_base = h * MLA_QK_HEAD_DIM;
        let query_unrotated = q.get(q_base..q_base + MLA_QK_NOPE_DIM).unwrap_or(&[]);
        let query_rotary = q
            .get(q_base + MLA_QK_NOPE_DIM..q_base + MLA_QK_HEAD_DIM)
            .unwrap_or(&[]);
        let (k_proj_base, dst_base) = (h * MLA_HEAD_PROJ_STRIDE, h * MLA_LATENT_CACHE_DIM);
        for k in 0..MLA_KV_LORA_RANK {
            let dot: f32 = query_unrotated
                .iter()
                .enumerate()
                .map(|(i, &qv)| {
                    qv * kv_b_proj
                        .get((k_proj_base + i) * MLA_KV_LORA_RANK + k)
                        .copied()
                        .unwrap_or(0.0)
                })
                .sum();
            if let Some(slot) = out_q_absorbed.get_mut(dst_base + k) {
                *slot = dot;
            }
        }
        if let Some(dst) =
            out_q_absorbed.get_mut(dst_base + MLA_KV_LORA_RANK..dst_base + MLA_LATENT_CACHE_DIM)
        {
            for (d, &s) in dst.iter_mut().zip(query_rotary) {
                *d = s;
            }
        }
    }
}

/// Head-cooperative Split-K absorbed MLA decode with pre-projected `q_absorbed[16, 576]` (`L75.H.4`).
pub fn mla_decode_splitk_preprojected_cpu(
    q_absorbed: &[f32],
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    seq_len: usize,
    out: &mut [f32],
) {
    let scale = MLA_QK_HEAD_DIM_F32.powf(-0.5);
    let num_splits = mla_splitk_num_splits(seq_len);
    let tokens_per_split = seq_len
        .div_ceil(num_splits)
        .max(MLA_SPLITK_TOKENS_PER_SPLIT);
    let mut partial_max = vec![MLA_INITIAL_MAX_SCORE; num_splits * MLA_NUM_HEADS];
    let mut partial_sum = vec![0.0f32; num_splits * MLA_NUM_HEADS];
    let mut partial_latent = vec![0.0f32; num_splits * MLA_NUM_HEADS * MLA_KV_LORA_RANK];
    for s in 0..num_splits {
        let split_start = s * tokens_per_split;
        for t in split_start..(split_start + tokens_per_split).min(seq_len) {
            let c_t_full = kv_cache
                .get(t * MLA_LATENT_CACHE_DIM..(t + 1) * MLA_LATENT_CACHE_DIM)
                .unwrap_or(&[]);
            let c_t = c_t_full.get(..MLA_KV_LORA_RANK).unwrap_or(&[]);
            for h in 0..MLA_NUM_HEADS {
                let q_h = q_absorbed
                    .get(h * MLA_LATENT_CACHE_DIM..(h + 1) * MLA_LATENT_CACHE_DIM)
                    .unwrap_or(&[]);
                let dot: f32 = q_h.iter().zip(c_t_full).map(|(&qk, &ck)| qk * ck).sum();
                let score = dot * scale;
                let sh_idx = s * MLA_NUM_HEADS + h;
                let prev_m = partial_max
                    .get(sh_idx)
                    .copied()
                    .unwrap_or(MLA_INITIAL_MAX_SCORE);
                let new_m = prev_m.max(score);
                let (rescale, weight) = ((prev_m - new_m).exp(), (score - new_m).exp());
                if let Some(m_slot) = partial_max.get_mut(sh_idx) {
                    *m_slot = new_m;
                }
                if let Some(s_slot) = partial_sum.get_mut(sh_idx) {
                    *s_slot = *s_slot * rescale + weight;
                }
                if let Some(lat) = partial_latent
                    .get_mut(sh_idx * MLA_KV_LORA_RANK..(sh_idx + 1) * MLA_KV_LORA_RANK)
                {
                    for (acc_k, &ck) in lat.iter_mut().zip(c_t) {
                        *acc_k = *acc_k * rescale + weight * ck;
                    }
                }
            }
        }
    }
    for h in 0..MLA_NUM_HEADS {
        let g_max = (0..num_splits)
            .filter_map(|s| partial_max.get(s * MLA_NUM_HEADS + h).copied())
            .fold(MLA_INITIAL_MAX_SCORE, f32::max);
        let mut g_sum = 0.0f32;
        let mut c_weighted = [0.0f32; MLA_KV_LORA_RANK];
        for s in 0..num_splits {
            let sh = s * MLA_NUM_HEADS + h;
            let ps = partial_sum.get(sh).copied().unwrap_or(0.0);
            if ps > 0.0 {
                let pm = partial_max
                    .get(sh)
                    .copied()
                    .unwrap_or(MLA_INITIAL_MAX_SCORE);
                let rescale = (pm - g_max).exp();
                g_sum += ps * rescale;
                let lat = partial_latent
                    .get(sh * MLA_KV_LORA_RANK..(sh + 1) * MLA_KV_LORA_RANK)
                    .unwrap_or(&[]);
                for (cw, &pl) in c_weighted.iter_mut().zip(lat) {
                    *cw += rescale * pl;
                }
            }
        }
        let inv_denom = 1.0 / (g_sum + MLA_SOFTMAX_EPSILON);
        for cw in &mut c_weighted {
            *cw *= inv_denom;
        }
        let v_proj_base = h * MLA_HEAD_PROJ_STRIDE + MLA_V_PROJ_OFFSET;
        for i in 0..MLA_V_HEAD_DIM {
            let v_row = kv_b_proj
                .get((v_proj_base + i) * MLA_KV_LORA_RANK..(v_proj_base + i + 1) * MLA_KV_LORA_RANK)
                .unwrap_or(&[]);
            let val: f32 = v_row.iter().zip(&c_weighted).map(|(&w, &cw)| w * cw).sum();
            if let Some(out_slot) = out.get_mut(h * MLA_V_HEAD_DIM + i) {
                *out_slot = val;
            }
        }
    }
}

/// Head-cooperative Split-K absorbed MLA decode (`L75.H.4`).
pub fn mla_decode_splitk_cpu(
    q: &[f32],
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    seq_len: usize,
    out: &mut [f32],
) {
    let mut q_absorbed = vec![0.0f32; MLA_NUM_HEADS * MLA_LATENT_CACHE_DIM];
    preproject_mla_q_absorbed_cpu(q, kv_b_proj, &mut q_absorbed);
    mla_decode_splitk_preprojected_cpu(&q_absorbed, kv_cache, kv_b_proj, seq_len, out);
}

pub(super) const fn build_splitk_params(
    subgroup: bool,
    indirect_pos: bool,
) -> crate::shader::mla_decode_splitk::Params {
    crate::shader::mla_decode_splitk::Params::builder()
        .scalar(crate::shader::mla_decode_splitk::Scalar::F32)
        .workgroup_size(MLA_WORKGROUP_SIZE)
        .num_heads(STD_NUM_HEADS_U32)
        .kv_lora_rank(STD_KV_LORA_RANK_U32)
        .qk_rope_dim(STD_QK_ROPE_DIM_U32)
        .latent_cache_dim(STD_LATENT_CACHE_DIM_U32)
        .tokens_per_split(STD_TOKENS_PER_SPLIT_U32)
        .subgroup(subgroup)
        .indirect_pos(indirect_pos)
        .build()
}

/// Compile `(mla_decode_splitk, mla_decode_reduce)` GPU kernels (`L75.H.4`, `L188.E`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader template expansion or pipeline compilation fails.
pub fn compile_mla_decode_splitk_kernels(
    device: &dyn ComputeDevice,
) -> Result<(Arc<dyn ComputeKernel>, Arc<dyn ComputeKernel>)> {
    let subgroup = device_supports_subgroup(device);
    let splitk_tpl = build_splitk_params(subgroup, false).template();
    let splitk_kernel = compile_resolved_tpl(
        device,
        ID_MLA_DECODE_SPLITK,
        MLA_DECODE_SPLITK_ENTRY,
        &splitk_tpl,
    )?;

    let reduce_tpl = crate::shader::mla_decode_reduce::Params::builder()
        .scalar(crate::shader::mla_decode_reduce::Scalar::F32)
        .workgroup_size(MLA_WORKGROUP_SIZE)
        .num_heads(STD_NUM_HEADS_U32)
        .kv_lora_rank(STD_KV_LORA_RANK_U32)
        .v_head_dim(STD_V_HEAD_DIM_U32)
        .head_proj_stride(STD_HEAD_PROJ_STRIDE_U32)
        .v_proj_offset(STD_V_PROJ_OFFSET_U32)
        .tokens_per_split(STD_TOKENS_PER_SPLIT_U32)
        .subgroup(subgroup)
        .indirect_pos(false)
        .build()
        .template();
    let reduce_kernel = compile_resolved_tpl(
        device,
        ID_MLA_DECODE_REDUCE,
        MLA_DECODE_REDUCE_ENTRY,
        &reduce_tpl,
    )?;
    Ok((splitk_kernel, reduce_kernel))
}

/// Compile the GPU query weight absorption kernel `mla_absorb_q_kernel` (`ID_MLA_ABSORB_Q`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader template expansion or pipeline compilation fails.
pub fn compile_mla_absorb_q_kernel(device: &dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>> {
    let params = crate::shader::mla::TEST_MATRIX
        .first()
        .ok_or_else(|| Error::Compute(ERR_EMPTY_MLA_TEST_MATRIX.to_owned()))?;
    let wgsl = params
        .expand()
        .map_err(|e| Error::Compute(format!("expand mla_absorb_q failed: {e}")))?;
    compile_wgsl_entry(device, ID_MLA_ABSORB_Q, MLA_ABSORB_Q_ENTRY, &wgsl)
}

/// Record the two-stage Split-K absorbed MLA decode (`ID_MLA_DECODE_SPLITK` + `ID_MLA_DECODE_REDUCE`).
///
/// # Errors
/// Returns [`Error::Compute`] if sequence parameters overflow `u32` or command recording fails.
pub fn record_mla_decode_splitk(
    cmd: &mut gpu_compute::CommandStream,
    (splitk_kernel, reduce_kernel): (&dyn ComputeKernel, &dyn ComputeKernel),
    q_absorbed: &dyn gpu_compute::Binding,
    kv_cache: &dyn gpu_compute::Binding,
    (partial_lse, partial_latent): (&dyn gpu_compute::Binding, &dyn gpu_compute::Binding),
    (kv_b_proj, out_attn): (&dyn gpu_compute::Binding, &dyn gpu_compute::Binding),
    seq_len: usize,
) -> Result<()> {
    let seq_len_u32 = mla_dim_u32(seq_len, LABEL_SEQ_LEN)?;
    let base_splits = mla_splitk_num_splits(seq_len);
    let max_splits_u64 = u64::try_from(MLA_SPLITK_MAX_SPLITS)
        .map_err(|e| Error::Compute(format!("MLA_SPLITK_MAX_SPLITS overflow: {e}")))?;
    let cap_splits_u64 = partial_lse
        .size_bytes()
        .div_euclid(SPLITK_LSE_SLOT_BYTES)
        .min(
            partial_latent
                .size_bytes()
                .div_euclid(SPLITK_LATENT_SLOT_BYTES),
        )
        .min(max_splits_u64);
    let cap_splits = usize::try_from(cap_splits_u64)
        .map_err(|e| Error::Compute(format!("splitk capacity overflow: {e}")))?;
    let target_splits = mla_splitk_high_occupancy_splits(seq_len);
    let active_splits = if cap_splits >= base_splits {
        target_splits.min(cap_splits).max(base_splits)
    } else {
        base_splits
    };
    let num_splits_u32 = mla_dim_u32(active_splits, LABEL_NUM_SPLITS)?;
    let num_heads_u32 = mla_dim_u32(MLA_NUM_HEADS, LABEL_NUM_HEADS)?;
    let splitk_params = MlaSplitKParams {
        seq_len: seq_len_u32,
        num_splits: num_splits_u32,
        scale: MLA_QK_HEAD_DIM_F32.powf(-0.5),
        pad0: 0,
    };
    cmd.dispatch_with(
        splitk_kernel,
        Dispatch::linear(num_splits_u32),
        &[q_absorbed, kv_cache, partial_lse, partial_latent],
        bytemuck::bytes_of(&splitk_params),
    )
    .map_err(|e| Error::Compute(format!("mla_decode_splitk dispatch failed: {e}")))?;
    cmd.barrier_compute()
        .map_err(|e| Error::Compute(format!("mla_decode_splitk barrier failed: {e}")))?;
    let reduce_params = MlaReduceParams {
        num_splits: num_splits_u32,
        num_heads: num_heads_u32,
        pad0: 0,
        pad1: 0,
    };
    cmd.dispatch_with(
        reduce_kernel,
        Dispatch::linear(num_heads_u32),
        &[partial_lse, partial_latent, kv_b_proj, out_attn],
        bytemuck::bytes_of(&reduce_params),
    )
    .map_err(|e| Error::Compute(format!("mla_decode_reduce dispatch failed: {e}")))
}

/// Compile the indirect-position Split-K stage-2 reduction kernel (`ID_MLA_DECODE_REDUCE`,
/// `INDIRECT_POS = true`) reading active `seq_len` from `step_words[1]` (`L180.C`).
///
/// # Errors
/// Returns [`Error::Compute`] if `dtype` is unsupported or pipeline compilation fails.
pub fn compile_mla_decode_reduce_indirect_kernel(
    device: &dyn ComputeDevice,
    dtype: flm_common::DType,
) -> Result<Arc<dyn ComputeKernel>> {
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::mla_decode_reduce::Scalar::F32,
        flm_common::DType::F16 => crate::shader::mla_decode_reduce::Scalar::F16,
        other => {
            return Err(Error::Compute(format!(
                "MLA indirect reduce supports F32 / F16 activations, not {other:?}"
            )));
        }
    };
    let reduce_tpl = crate::shader::mla_decode_reduce::Params::builder()
        .scalar(scalar)
        .workgroup_size(MLA_WORKGROUP_SIZE)
        .num_heads(STD_NUM_HEADS_U32)
        .kv_lora_rank(STD_KV_LORA_RANK_U32)
        .v_head_dim(STD_V_HEAD_DIM_U32)
        .head_proj_stride(STD_HEAD_PROJ_STRIDE_U32)
        .v_proj_offset(STD_V_PROJ_OFFSET_U32)
        .tokens_per_split(STD_TOKENS_PER_SPLIT_U32)
        .subgroup(device_supports_subgroup(device))
        .indirect_pos(true)
        .build()
        .template();
    compile_resolved_tpl(
        device,
        ID_MLA_DECODE_REDUCE,
        MLA_DECODE_REDUCE_ENTRY,
        &reduce_tpl,
    )
}

/// Execute the two-stage Split-K absorbed MLA decode (`ID_MLA_DECODE_SPLITK` + `ID_MLA_DECODE_REDUCE`).
///
/// # Errors
/// Returns [`Error::Compute`] if buffer allocation, command recording, or GPU submission fails.
pub fn mla_decode_splitk_gpu(
    splitk_kernel: &dyn ComputeKernel,
    reduce_kernel: &dyn ComputeKernel,
    q_absorbed: &GpuTensor,
    kv_cache: &GpuTensor,
    kv_b_proj: &GpuTensor,
    out: &GpuTensor,
    seq_len: usize,
) -> Result<()> {
    let device = q_absorbed.device();
    let num_splits = mla_splitk_num_splits(seq_len);
    let partial_lse = GpuTensor::alloc_f32(
        Arc::clone(device),
        flm_common::Shape::new(&[num_splits, MLA_NUM_HEADS, LSE_PAIR_LEN])?,
    )?;
    let partial_latent = GpuTensor::alloc_f32(
        Arc::clone(device),
        flm_common::Shape::new(&[num_splits, MLA_NUM_HEADS, MLA_KV_LORA_RANK])?,
    )?;
    let mut cmd = gpu_compute::CommandStream::recording(Arc::clone(device))
        .map_err(|e| Error::Compute(format!("CommandStream::recording failed: {e}")))?;
    record_mla_decode_splitk(
        &mut cmd,
        (splitk_kernel, reduce_kernel),
        q_absorbed,
        kv_cache,
        (&partial_lse, &partial_latent),
        (kv_b_proj, out),
        seq_len,
    )?;
    cmd.submit_and_wait()
        .map_err(|e| Error::Compute(format!("submit_and_wait mla_decode_splitk failed: {e}")))
}

/// Compile the vectorized split-precision MLA decode Split-K kernel (`ID_MLA_DECODE_SPLITK_FP8_BF16`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader template expansion or pipeline compilation fails.
pub fn compile_mla_decode_splitk_fp8_bf16_kernel(
    device: &dyn ComputeDevice,
) -> Result<Arc<dyn ComputeKernel>> {
    let subgroup = device_supports_subgroup(device);
    let wgsl = crate::shader::mla_decode_splitk_fp8_bf16::Params::builder()
        .workgroup_size(MLA_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .build()
        .expand()
        .map_err(|e| Error::Compute(format!("expand mla_decode_splitk_fp8_bf16 failed: {e}")))?;
    compile_wgsl_entry(
        device,
        ID_MLA_DECODE_SPLITK_FP8_BF16,
        MLA_DECODE_SPLITK_FP8_BF16_ENTRY,
        &wgsl,
    )
}
