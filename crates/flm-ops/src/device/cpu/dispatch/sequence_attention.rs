//! CPU dispatch for `RoPE`, `KDA` recurrence, `MLA`/`GQA` attention, short convolution, and sampling.

use flm_common::TokenId;
use gpu_compute::{buffer::BufferRef, error::DeviceError};

use super::common::{
    extract_params, get_binding, read_f32_vec, read_u8_vec, read_u32_vec, slice_prefix,
    slice_prefix_mut, write_f32_slice, write_u32_slice,
};
use crate::kernels::{
    attention_gqa::GqaParams,
    conv::{ConvParams, short_conv1d_decode_cpu, short_conv1d_prefill_cpu},
    kda::{
        KdaChunkInputs, KdaGatingCpuInputs, KdaGatingParams, KdaNormQkParams, KdaParams,
        kda_chunk_cpu, kda_gating_cpu, kda_recurrent_cpu,
    },
    mla::{MLA_NUM_HEADS, MLA_V_HEAD_DIM, MlaParams, mla_decode_cpu, mla_prefill_cpu},
    rope::RopeParams,
    sampling::{
        ArgmaxParams, RepetitionParams, argmax_cpu, argmax_masked_cpu, repetition_penalty_cpu,
    },
};

fn dispatch_rope_with_layout(
    bindings: &[BufferRef<'_>],
    params: &[u8],
    layout: crate::kernels::rope::RopeLayout,
) -> Result<(), DeviceError> {
    let p: RopeParams = extract_params(params)?;
    let in_out_ref = get_binding(bindings, 0)?;
    let mut x = read_f32_vec(in_out_ref)?;
    let total_tokens = p.total_tokens as usize;
    let num_heads = p.num_heads as usize;
    let head_dim = p.head_dim as usize;
    let total_elems = total_tokens
        .saturating_mul(num_heads)
        .saturating_mul(head_dim);
    let x_slice = slice_prefix_mut(&mut x, total_elems)?;
    let rot_dim = if p.mrope_section_0 > 0 {
        (p.mrope_section_0 as usize).min(head_dim)
    } else {
        head_dim
    };
    if let Some(freq_ref) = bindings.get(1) {
        let freq_vec = read_f32_vec(freq_ref)?;
        let pairs = rot_dim.div_euclid(2).min(freq_vec.len());
        let inv_freq = slice_prefix(&freq_vec, pairs)?;
        let attention_scaling = if p.attn_factor > 0.0 {
            p.attn_factor
        } else if p.mrope_section_1 != 0 {
            f32::from_bits(p.mrope_section_1)
        } else {
            1.0
        };
        crate::kernels::rope::rope_cpu_table(
            x_slice,
            (total_tokens, num_heads, head_dim),
            p.pos_offset as usize,
            layout,
            crate::kernels::rope::RopeTable {
                inv_freq,
                attention_scaling,
            },
        );
        return write_f32_slice(in_out_ref, &x);
    }
    let custom_freqs = if p.theta > 0.0 || p.mrope_section_0 > 0 {
        let theta = if p.theta > 0.0 {
            f64::from(p.theta)
        } else {
            crate::kernels::rope::ROPE_THETA
        };
        Some(crate::kernels::rope::compute_inv_freq_standard(
            rot_dim, theta,
        ))
    } else {
        None
    };
    crate::kernels::rope::rope_cpu_with_freqs(
        x_slice,
        total_tokens,
        num_heads,
        head_dim,
        p.pos_offset as usize,
        layout,
        custom_freqs.as_deref(),
    );
    write_f32_slice(in_out_ref, &x)
}

pub(super) fn dispatch_rope_interleaved(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    dispatch_rope_with_layout(
        bindings,
        params,
        crate::kernels::rope::RopeLayout::Interleaved,
    )
}

pub(super) fn dispatch_rope_neox(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    dispatch_rope_with_layout(bindings, params, crate::kernels::rope::RopeLayout::NeoX)
}

pub(super) fn dispatch_rope_shift_inplace(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: crate::kernels::rope::RopeShiftInplaceParams = extract_params(params)?;
    let in_out_ref = get_binding(bindings, 0)?;
    let freq_ref = get_binding(bindings, 1)?;
    let mut in_out = read_f32_vec(in_out_ref)?;
    let inv_freqs = read_f32_vec(freq_ref)?;
    crate::kernels::rope::rope_shift_inplace_cpu(&mut in_out, &p, &inv_freqs).map_err(|e| {
        DeviceError::Backend {
            message: e.to_string(),
        }
    })?;
    write_f32_slice(in_out_ref, &in_out)
}

pub(super) fn dispatch_mrope_interleaved(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: RopeParams = extract_params(params)?;
    let in_out_ref = get_binding(bindings, 0)?;
    let pos_ref = get_binding(bindings, 1)?;
    let mut x = read_f32_vec(in_out_ref)?;
    let pos_u32 = read_u32_vec(pos_ref)?;
    let custom_freqs = if p.theta > 0.0 {
        Some(crate::kernels::rope::compute_inv_freq_standard(
            crate::kernels::rope::MROPE_ROTARY_DIM,
            f64::from(p.theta),
        ))
    } else {
        None
    };
    crate::kernels::rope::imrope_yarn_cpu(
        &mut x,
        crate::kernels::rope::RopeLayout::Interleaved,
        &p,
        &pos_u32,
        custom_freqs.as_deref(),
    );
    write_f32_slice(in_out_ref, &x)
}

pub(super) fn dispatch_mrope_neox(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: RopeParams = extract_params(params)?;
    let in_out_ref = get_binding(bindings, 0)?;
    let pos_ref = get_binding(bindings, 1)?;
    let mut x = read_f32_vec(in_out_ref)?;
    let pos_u32 = read_u32_vec(pos_ref)?;
    let custom_freqs = if p.theta > 0.0 {
        Some(crate::kernels::rope::compute_inv_freq_standard(
            crate::kernels::rope::MROPE_ROTARY_DIM,
            f64::from(p.theta),
        ))
    } else {
        None
    };
    crate::kernels::rope::imrope_yarn_cpu(
        &mut x,
        crate::kernels::rope::RopeLayout::NeoX,
        &p,
        &pos_u32,
        custom_freqs.as_deref(),
    );
    write_f32_slice(in_out_ref, &x)
}

pub(super) fn dispatch_mrope_positions(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: crate::kernels::mrope_positions::MropeParams = extract_params(params)?;
    let seg_ref = get_binding(bindings, 0)?;
    let out_ref = get_binding(bindings, 1)?;
    let seg_bytes = read_u8_vec(seg_ref)?;
    let seg_slice: &[crate::kernels::mrope_positions::MropeSegment] =
        bytemuck::cast_slice(&seg_bytes);
    let total_tokens = p.total_tokens as usize;
    let mut out_flat = vec![0u32; total_tokens.saturating_mul(3)];
    let active_segments = seg_slice
        .get(..p.num_segments as usize)
        .unwrap_or(seg_slice);
    crate::kernels::mrope_positions::mrope_positions_flat_cpu(
        active_segments,
        total_tokens,
        &mut out_flat,
    )
    .map_err(|e| DeviceError::Backend {
        message: e.to_string(),
    })?;
    write_u32_slice(out_ref, &out_flat)
}

pub(super) fn dispatch_kda_recurrent(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    if params.len() == size_of::<crate::kernels::kda::KdaChunkwiseWyParams>() {
        return dispatch_kda_chunk(bindings, params);
    }
    let p: KdaParams = extract_params(params)?;
    let (q, k, v) = (
        read_f32_vec(get_binding(bindings, 0)?)?,
        read_f32_vec(get_binding(bindings, 1)?)?,
        read_f32_vec(get_binding(bindings, 2)?)?,
    );
    let (decay, beta) = (
        read_f32_vec(get_binding(bindings, 3)?)?,
        read_f32_vec(get_binding(bindings, 4)?)?,
    );
    let state_ref = get_binding(bindings, 5)?;
    let mut state = read_f32_vec(state_ref)?;
    let mut out = vec![0.0f32; p.num_heads as usize * p.head_dim as usize];
    kda_recurrent_cpu(&q, &k, &v, &decay, &beta, &mut state, &mut out);
    write_f32_slice(state_ref, &state)?;
    write_f32_slice(get_binding(bindings, 6)?, &out)
}

pub(super) fn dispatch_kda_chunk(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let (q, k, v) = (
        read_f32_vec(get_binding(bindings, 0)?)?,
        read_f32_vec(get_binding(bindings, 1)?)?,
        read_f32_vec(get_binding(bindings, 2)?)?,
    );
    let (decay, beta) = (
        read_f32_vec(get_binding(bindings, 3)?)?,
        read_f32_vec(get_binding(bindings, 4)?)?,
    );
    let state_ref = get_binding(bindings, 5)?;
    let out_ref = get_binding(bindings, 6)?;
    let mut state = read_f32_vec(state_ref)?;
    if params.len() == size_of::<crate::kernels::kda::KdaChunkwiseWyParams>() {
        let p: crate::kernels::kda::KdaChunkwiseWyParams = extract_params(params)?;
        let (num_heads, head_dim) = (p.num_heads as usize, p.head_dim as usize);
        let (c_start, c_len) = (p.chunk_start as usize, p.chunk_len as usize);
        let p_stride = num_heads * head_dim;
        let p_range = (c_start * p_stride)..((c_start + c_len) * p_stride);
        let h_range = (c_start * num_heads)..((c_start + c_len) * num_heads);
        let mut out = read_f32_vec(out_ref)?;
        if let (Some(q_s), Some(k_s), Some(v_s), Some(d_s), Some(b_s), Some(out_s)) = (
            q.get(p_range.clone()),
            k.get(p_range.clone()),
            v.get(p_range.clone()),
            decay.get(p_range.clone()),
            beta.get(h_range),
            out.get_mut(p_range),
        ) {
            let mut inputs = KdaChunkInputs {
                q: q_s,
                k: k_s,
                v: v_s,
                decay: d_s,
                beta: b_s,
                state: &mut state,
                seq_len: c_len,
                out: out_s,
            };
            crate::kernels::kda::kda_chunkwise_wy_cpu(&mut inputs, c_len.max(1));
        }
        write_f32_slice(state_ref, &state)?;
        return write_f32_slice(out_ref, &out);
    }
    let p: KdaParams = extract_params(params)?;
    let (seq_len, num_heads, head_dim) = (
        p.seq_len as usize,
        p.num_heads as usize,
        p.head_dim as usize,
    );
    let mut out = vec![0.0f32; seq_len * num_heads * head_dim];
    let mut inputs = KdaChunkInputs {
        q: &q,
        k: &k,
        v: &v,
        decay: &decay,
        beta: &beta,
        state: &mut state,
        seq_len,
        out: &mut out,
    };
    kda_chunk_cpu(&mut inputs);
    write_f32_slice(state_ref, &state)?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_kda_norm_qk(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: KdaNormQkParams = extract_params(params)?;
    let (q_ref, k_ref) = (get_binding(bindings, 0)?, get_binding(bindings, 1)?);
    let (mut q, mut k) = (read_f32_vec(q_ref)?, read_f32_vec(k_ref)?);
    crate::kernels::kda::kda_norm_qk_cpu_mode(
        &mut q,
        &mut k,
        p.num_heads as usize,
        p.head_dim as usize,
        p.scale,
        p.eps,
        p.use_rms_norm != 0,
    );
    write_f32_slice(q_ref, &q)?;
    write_f32_slice(k_ref, &k)
}

/// CPU emulation of `kda_gating`: one token per grid row (`grid.y`), matching the shader's
/// `(head, token)` workgroup layout; `a_log`/`dt_bias` are shared by every token.
pub(super) fn dispatch_kda_gating(
    grid: gpu_compute::Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: KdaGatingParams = extract_params(params)?;
    let (f_raw, b_raw) = (
        read_f32_vec(get_binding(bindings, 0)?)?,
        read_f32_vec(get_binding(bindings, 1)?)?,
    );
    let (a_log, dt_bias) = (
        read_f32_vec(get_binding(bindings, 2)?)?,
        read_f32_vec(get_binding(bindings, 3)?)?,
    );
    let (heads, head_dim) = (p.num_heads as usize, p.head_dim as usize);
    let channels = heads * head_dim;
    let tokens = grid.y.max(1) as usize;
    let compact_f = (p.use_softplus & 2) != 0;
    let softplus = (p.use_softplus & 1) != 0;
    let expanded_f: Vec<f32>;
    let f_full: &[f32] = if compact_f {
        let mut buf = Vec::with_capacity(tokens * channels);
        for &fh in f_raw.iter().take(tokens * heads) {
            buf.extend(core::iter::repeat_n(fh, head_dim));
        }
        expanded_f = buf;
        &expanded_f
    } else {
        &f_raw
    };
    let mut decay = vec![0.0f32; tokens * channels];
    let mut beta = vec![0.0f32; tokens * heads];
    for ((decay_tok, beta_tok), (f_tok, b_tok)) in decay
        .chunks_exact_mut(channels)
        .zip(beta.chunks_exact_mut(heads))
        .zip(f_full.chunks_exact(channels).zip(b_raw.chunks_exact(heads)))
    {
        let mut inputs = KdaGatingCpuInputs {
            f_raw: f_tok,
            b_raw: b_tok,
            a_log: &a_log,
            dt_bias: &dt_bias,
            decay: decay_tok,
            beta: beta_tok,
            num_heads: heads,
            head_dim,
            lower_bound: p.lower_bound,
            use_softplus: softplus,
        };
        kda_gating_cpu(&mut inputs);
    }
    write_f32_slice(get_binding(bindings, 4)?, &decay)?;
    write_f32_slice(get_binding(bindings, 5)?, &beta)
}

pub(super) fn dispatch_kda_prologue_fused(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: crate::kernels::kda::KdaPrologueFusedParams = extract_params(params)?;
    let q_ref = get_binding(bindings, 0)?;
    let k_ref = get_binding(bindings, 3)?;
    let v_ref = get_binding(bindings, 6)?;
    let f_ref = get_binding(bindings, 9)?;
    let b_ref = get_binding(bindings, 10)?;
    let a_ref = get_binding(bindings, 11)?;
    let dt_ref = get_binding(bindings, 12)?;
    let decay_ref = get_binding(bindings, 13)?;
    let beta_ref = get_binding(bindings, 14)?;

    let (mut q_inout, q_weight, mut q_state) = (
        read_f32_vec(q_ref)?,
        read_f32_vec(get_binding(bindings, 1)?)?,
        read_f32_vec(get_binding(bindings, 2)?)?,
    );
    let (mut k_inout, k_weight, mut k_state) = (
        read_f32_vec(k_ref)?,
        read_f32_vec(get_binding(bindings, 4)?)?,
        read_f32_vec(get_binding(bindings, 5)?)?,
    );
    let (mut v_inout, v_weight, mut v_state) = (
        read_f32_vec(v_ref)?,
        read_f32_vec(get_binding(bindings, 7)?)?,
        read_f32_vec(get_binding(bindings, 8)?)?,
    );
    let (f_raw, b_raw, a_log, dt_bias) = (
        read_f32_vec(f_ref)?,
        read_f32_vec(b_ref)?,
        read_f32_vec(a_ref)?,
        read_f32_vec(dt_ref)?,
    );
    let heads = p.num_heads as usize;
    let head_dim = p.head_dim as usize;
    let proj_dim = heads * head_dim;
    let expanded_f: Vec<f32>;
    let f_slice: &[f32] =
        if (p.use_softplus & crate::kernels::kda_fused::KDA_PROLOGUE_COMPACT_F_FLAG) != 0 {
            let mut buf = Vec::with_capacity(proj_dim);
            for &fh in f_raw.iter().take(heads) {
                buf.extend(core::iter::repeat_n(fh, head_dim));
            }
            expanded_f = buf;
            &expanded_f
        } else {
            &f_raw
        };
    let mut expanded_params = p;
    expanded_params.use_softplus &= !crate::kernels::kda_fused::KDA_PROLOGUE_COMPACT_F_FLAG;
    let mut decay = vec![0.0f32; proj_dim];
    let mut beta = vec![0.0f32; heads];
    let mut inputs = crate::kernels::kda::KdaPrologueFusedCpuInputs {
        q_inout: &mut q_inout,
        q_weight: &q_weight,
        q_state: &mut q_state,
        k_inout: &mut k_inout,
        k_weight: &k_weight,
        k_state: &mut k_state,
        v_inout: &mut v_inout,
        v_weight: &v_weight,
        v_state: &mut v_state,
        f_raw: f_slice,
        b_raw: &b_raw,
        a_log: &a_log,
        dt_bias: &dt_bias,
        decay: &mut decay,
        beta: &mut beta,
        params: expanded_params,
    };
    crate::kernels::kda::kda_prologue_fused_cpu(&mut inputs);
    write_f32_slice(q_ref, &q_inout)?;
    write_f32_slice(get_binding(bindings, 2)?, &q_state)?;
    write_f32_slice(k_ref, &k_inout)?;
    write_f32_slice(get_binding(bindings, 5)?, &k_state)?;
    write_f32_slice(v_ref, &v_inout)?;
    write_f32_slice(get_binding(bindings, 8)?, &v_state)?;
    write_f32_slice(decay_ref, &decay)?;
    write_f32_slice(beta_ref, &beta)
}

pub(super) fn dispatch_kda_recurrent_rmsnorm_gated(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: crate::kernels::kda::KdaRecurrentRmsnormGatedParams = extract_params(params)?;
    let (q, k, v) = (
        read_f32_vec(get_binding(bindings, 0)?)?,
        read_f32_vec(get_binding(bindings, 1)?)?,
        read_f32_vec(get_binding(bindings, 2)?)?,
    );
    let (decay, beta) = (
        read_f32_vec(get_binding(bindings, 3)?)?,
        read_f32_vec(get_binding(bindings, 4)?)?,
    );
    let state_ref = get_binding(bindings, 5)?;
    let mut state = read_f32_vec(state_ref)?;
    let norm_weight = read_f32_vec(get_binding(bindings, 6)?)?;
    let gate = read_f32_vec(get_binding(bindings, 7)?)?;
    let out_ref = get_binding(bindings, 8)?;
    let mut out = vec![0.0f32; (p.num_heads as usize) * (p.head_dim as usize)];
    let mut inputs = crate::kernels::kda::KdaRecurrentRmsnormGatedCpuInputs {
        q: &q,
        k: &k,
        v: &v,
        decay: &decay,
        beta: &beta,
        state: &mut state,
        norm_weight: &norm_weight,
        gate: &gate,
        out: &mut out,
        params: p,
    };
    crate::kernels::kda::kda_recurrent_rmsnorm_gated_cpu(&mut inputs);
    write_f32_slice(state_ref, &state)?;
    write_f32_slice(out_ref, &out)
}

fn gather_sparse_kv_cache(kv_cache: &[f32], selected: &[u32], k: usize) -> Option<Vec<f32>> {
    let stride = crate::kernels::mla::MLA_KV_LORA_RANK + crate::kernels::mla::MLA_QK_ROPE_DIM;
    let total_rows = kv_cache.len().checked_div(stride)?;
    if k == 0 || selected.len() < k || total_rows == 0 {
        return None;
    }
    let mut gathered = Vec::with_capacity(k * stride);
    for &pos_u32 in selected.iter().take(k) {
        let idx = (pos_u32 as usize).min(total_rows - 1);
        let row = kv_cache.get(idx * stride..(idx + 1) * stride)?;
        gathered.extend_from_slice(row);
    }
    Some(gathered)
}

pub(super) fn dispatch_mla_decode(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: MlaParams = extract_params(params)?;
    let (q, kv_cache, kv_b_proj) = (
        read_f32_vec(get_binding(bindings, 0)?)?,
        read_f32_vec(get_binding(bindings, 1)?)?,
        read_f32_vec(get_binding(bindings, 2)?)?,
    );
    let gathered_kv = if let Some(pos_ref) = bindings.get(4) {
        let selected = read_u32_vec(pos_ref)?;
        gather_sparse_kv_cache(&kv_cache, &selected, p.seq_len as usize)
    } else {
        None
    };
    let active_len =
        (p.seq_len as usize * crate::kernels::mla::MLA_LATENT_CACHE_DIM).min(kv_cache.len());
    let active_kv = gathered_kv
        .as_deref()
        .unwrap_or_else(|| kv_cache.get(..active_len).unwrap_or(&kv_cache));
    let mut out = vec![0.0f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
    mla_decode_cpu(&q, active_kv, &kv_b_proj, p.seq_len as usize, &mut out);
    write_f32_slice(get_binding(bindings, 3)?, &out)
}

pub(super) fn dispatch_mla_prefill_by_id(
    kernel_id: gpu_compute::kernel::KernelId,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    const BYTES_PER_F32: u64 = 4;
    const HEAD_PROJ_SPLIT_WAYS: usize = 2;
    if kernel_id == crate::kernels::mla::ID_KV_B_PROJ {
        let p: crate::kernels::mla::MlaPrefillAbsorbedParams = extract_params(params)?;
        let kv_cache = read_f32_vec(get_binding(bindings, 1)?)?;
        let kv_b_proj = read_f32_vec(get_binding(bindings, 2)?)?;
        let out_ref = get_binding(bindings, 3)?;
        let out_len =
            usize::try_from(out_ref.len_bytes.div_euclid(BYTES_PER_F32)).map_err(|err| {
                DeviceError::ExecutionFailed {
                    reason: format!("output byte length overflow: {err}"),
                }
            })?;
        let total_seq = p.past_len as usize + p.num_tokens as usize;
        let num_heads = (p.num_heads as usize).max(1);
        let total_expanded_dim =
            out_len
                .checked_div(total_seq)
                .ok_or_else(|| DeviceError::ExecutionFailed {
                    reason: "kv_b_proj zero total_seq".to_owned(),
                })?;
        let kv_lora_rank = kv_b_proj
            .len()
            .checked_div(total_expanded_dim)
            .ok_or_else(|| DeviceError::ExecutionFailed {
                reason: "kv_b_proj zero total_expanded_dim".to_owned(),
            })?;
        let latent_cache_dim =
            kv_cache
                .len()
                .checked_div(total_seq)
                .ok_or_else(|| DeviceError::ExecutionFailed {
                    reason: "kv_b_proj zero total_seq on kv_cache".to_owned(),
                })?;
        let rope_dim = latent_cache_dim.saturating_sub(kv_lora_rank);
        let head_proj_stride = total_expanded_dim.checked_div(num_heads).ok_or_else(|| {
            DeviceError::ExecutionFailed {
                reason: "kv_b_proj zero num_heads".to_owned(),
            }
        })?;
        let nope_dim = head_proj_stride.div_euclid(HEAD_PROJ_SPLIT_WAYS);
        let spec = flm_common::MlaSpec {
            q_lora_rank: 0,
            kv_lora_rank,
            qk_nope_head_dim: nope_dim,
            qk_rope_head_dim: rope_dim,
            v_head_dim: head_proj_stride - nope_dim,
            num_heads: flm_common::HeadCount(num_heads),
        };
        let mut expanded_kv = vec![0.0f32; out_len];
        crate::kernels::mla::kv_b_proj_expand_spec_cpu(
            &spec,
            &kv_cache,
            &kv_b_proj,
            total_seq,
            &mut expanded_kv,
        );
        return write_f32_slice(out_ref, &expanded_kv);
    }
    if kernel_id == crate::kernels::mla::ID_MLA_PREFILL_EXPANDED {
        let p: crate::kernels::mla::MlaPrefillAbsorbedParams = extract_params(params)?;
        let (q, kv_cache, expanded_kv) = (
            read_f32_vec(get_binding(bindings, 0)?)?,
            read_f32_vec(get_binding(bindings, 1)?)?,
            read_f32_vec(get_binding(bindings, 2)?)?,
        );
        let out_ref = get_binding(bindings, 3)?;
        let out_len =
            usize::try_from(out_ref.len_bytes.div_euclid(BYTES_PER_F32)).map_err(|err| {
                DeviceError::ExecutionFailed {
                    reason: format!("output byte length overflow: {err}"),
                }
            })?;
        let past_len = p.past_len as usize;
        let num_tokens = (p.num_tokens as usize).max(1);
        let total_seq = past_len + num_tokens;
        let num_heads = (p.num_heads as usize).max(1);
        let v_head_dim = out_len.checked_div(num_tokens * num_heads).ok_or_else(|| {
            DeviceError::ExecutionFailed {
                reason: "mla_prefill_expanded zero num_tokens*num_heads".to_owned(),
            }
        })?;
        let total_expanded_dim = expanded_kv.len().checked_div(total_seq).ok_or_else(|| {
            DeviceError::ExecutionFailed {
                reason: "mla_prefill_expanded zero total_seq".to_owned(),
            }
        })?;
        let head_proj_stride = total_expanded_dim.checked_div(num_heads).ok_or_else(|| {
            DeviceError::ExecutionFailed {
                reason: "mla_prefill_expanded zero num_heads".to_owned(),
            }
        })?;
        let nope_dim = head_proj_stride.saturating_sub(v_head_dim);
        let qk_head_dim = q.len().checked_div(num_tokens * num_heads).ok_or_else(|| {
            DeviceError::ExecutionFailed {
                reason: "mla_prefill_expanded zero q stride".to_owned(),
            }
        })?;
        let rope_dim = qk_head_dim.saturating_sub(nope_dim);
        let latent_cache_dim =
            kv_cache
                .len()
                .checked_div(total_seq)
                .ok_or_else(|| DeviceError::ExecutionFailed {
                    reason: "mla_prefill_expanded zero kv_cache total_seq".to_owned(),
                })?;
        let kv_lora_rank = latent_cache_dim.saturating_sub(rope_dim);
        let spec = flm_common::MlaSpec {
            q_lora_rank: 0,
            kv_lora_rank,
            qk_nope_head_dim: nope_dim,
            qk_rope_head_dim: rope_dim,
            v_head_dim,
            num_heads: flm_common::HeadCount(num_heads),
        };
        let mut out = vec![0.0f32; out_len];
        crate::kernels::mla::mla_prefill_from_expanded_spec_cpu(
            &spec,
            &q,
            &kv_cache,
            &expanded_kv,
            past_len,
            num_tokens,
            &mut out,
        );
        return write_f32_slice(out_ref, &out);
    }
    dispatch_mla_prefill(bindings, params)
}

pub(super) fn dispatch_mla_prefill(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    if params.len() == size_of::<crate::kernels::mla::MlaPrefillAbsorbedParams>() {
        let p: crate::kernels::mla::MlaPrefillAbsorbedParams = extract_params(params)?;
        let (q, kv_cache, kv_b_proj) = (
            read_f32_vec(get_binding(bindings, 0)?)?,
            read_f32_vec(get_binding(bindings, 1)?)?,
            read_f32_vec(get_binding(bindings, 2)?)?,
        );
        let mut out = vec![0.0f32; p.num_tokens as usize * MLA_NUM_HEADS * MLA_V_HEAD_DIM];
        crate::kernels::mla::mla_prefill_expanded_with_past_cpu(
            &q,
            &kv_cache,
            &kv_b_proj,
            p.past_len as usize,
            p.num_tokens as usize,
            &mut out,
        );
        return write_f32_slice(get_binding(bindings, 3)?, &out);
    }
    let p: MlaParams = extract_params(params)?;
    let (q, kv_cache, kv_b_proj) = (
        read_f32_vec(get_binding(bindings, 0)?)?,
        read_f32_vec(get_binding(bindings, 1)?)?,
        read_f32_vec(get_binding(bindings, 2)?)?,
    );
    let gathered_kv = if let Some(pos_ref) = bindings.get(4) {
        let selected = read_u32_vec(pos_ref)?;
        gather_sparse_kv_cache(&kv_cache, &selected, p.seq_len as usize)
    } else {
        None
    };
    let active_len =
        (p.seq_len as usize * crate::kernels::mla::MLA_LATENT_CACHE_DIM).min(kv_cache.len());
    let active_kv = gathered_kv
        .as_deref()
        .unwrap_or_else(|| kv_cache.get(..active_len).unwrap_or(&kv_cache));
    let q_stride = MLA_NUM_HEADS
        * (crate::kernels::mla::MLA_QK_NOPE_DIM + crate::kernels::mla::MLA_QK_ROPE_DIM);
    let num_q_tokens = q.len().checked_div(q_stride).map_or(1, |n| n.max(1));
    let mut out = vec![0.0f32; num_q_tokens * MLA_NUM_HEADS * MLA_V_HEAD_DIM];
    if num_q_tokens == p.seq_len as usize {
        mla_prefill_cpu(&q, active_kv, &kv_b_proj, p.seq_len as usize, &mut out);
    } else if num_q_tokens == 1 {
        mla_decode_cpu(&q, active_kv, &kv_b_proj, p.seq_len as usize, &mut out);
    }
    write_f32_slice(get_binding(bindings, 3)?, &out)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CpuPackKvParams {
    num_elements: u32,
    out_word_offset: u32,
}

pub(super) fn dispatch_pack_kv(
    bindings: &[BufferRef<'_>],
    params: &[u8],
    is_fp8: bool,
) -> Result<(), DeviceError> {
    let p: CpuPackKvParams = extract_params(params)?;
    let src = read_f32_vec(get_binding(bindings, 0)?)?;
    let dst_ref = get_binding(bindings, 1)?;
    let src_slice = slice_prefix(&src, p.num_elements as usize)?;
    let packed: Vec<u32> = if is_fp8 {
        let words_len = src_slice.len().div_ceil(4);
        let mut words = vec![0u32; words_len];
        for (w_idx, slot) in words.iter_mut().enumerate() {
            let base = w_idx * 4;
            let mut word = 0u32;
            for b in 0..4 {
                let v = src_slice.get(base + b).copied().unwrap_or(0.0);
                let code = u32::from(flm_quant::f32_to_fp8_e4m3(v));
                word |= code << (b * 8);
            }
            *slot = word;
        }
        words
    } else {
        crate::kernels::kv_precision::pack_kv_bf16_words(src_slice)
    };
    let byte_offset = dst_ref
        .offset_bytes
        .checked_add(u64::from(p.out_word_offset) * 4)
        .ok_or_else(|| DeviceError::Backend {
            message: "pack_kv: destination byte offset overflow".to_owned(),
        })?;
    dst_ref
        .buffer
        .write_bytes(byte_offset, bytemuck::cast_slice(&packed))
}

pub(super) fn dispatch_kv_cache_write_f32(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: crate::kernels::kv_precision::KvCacheWriteF32Params = extract_params(params)?;
    let src_a = read_f32_vec(get_binding(bindings, 0)?)?;
    let src_b = read_f32_vec(get_binding(bindings, 1)?)?;
    let dst_ref = get_binding(bindings, 2)?;
    let num_elems = p.num_elements as usize;
    let slice_a = slice_prefix(&src_a, num_elems)?;
    let off_a = dst_ref
        .offset_bytes
        .checked_add(u64::from(p.dst_offset_a) * 4)
        .ok_or_else(|| DeviceError::Backend {
            message: "kv_cache_write_f32: dst_offset_a overflow".to_owned(),
        })?;
    dst_ref
        .buffer
        .write_bytes(off_a, bytemuck::cast_slice(slice_a))?;
    if p.write_second != 0 {
        let slice_b = slice_prefix(&src_b, num_elems)?;
        let off_b = dst_ref
            .offset_bytes
            .checked_add(u64::from(p.dst_offset_b) * 4)
            .ok_or_else(|| DeviceError::Backend {
                message: "kv_cache_write_f32: dst_offset_b overflow".to_owned(),
            })?;
        dst_ref
            .buffer
            .write_bytes(off_b, bytemuck::cast_slice(slice_b))?;
    }
    Ok(())
}

fn eval_gqa_chunk_rows_cpu(
    (q_all, k_all, v_all): (&[f32], &[f32], &[f32]),
    base_params: &GqaParams,
    sinks_slice: Option<&[f32]>,
    (chunk_rows, apply_gate): (usize, bool),
) -> Result<Vec<f32>, DeviceError> {
    let q_dim = (base_params.num_heads as usize) * (base_params.head_dim as usize);
    let kv_dim = (base_params.num_kv_heads as usize) * (base_params.head_dim as usize);
    let q_total = chunk_rows
        .checked_mul(q_dim)
        .ok_or_else(|| DeviceError::Backend {
            message: "gqa_decode_rows: Q chunk overflows usize".to_owned(),
        })?;
    let q_active = slice_prefix(q_all, q_total)?;
    let total_seq = base_params.seq_len as usize;
    let first_seq = total_seq.saturating_sub(chunk_rows).saturating_add(1);
    let mut out = vec![0.0f32; q_total];
    for row in 0..chunk_rows {
        let row_seq = first_seq.saturating_add(row).min(total_seq);
        let row_seq_u32 = u32::try_from(row_seq).map_err(|e| DeviceError::Backend {
            message: format!("gqa_decode_rows: row_seq overflow: {e}"),
        })?;
        let mut row_p = *base_params;
        row_p.seq_len = row_seq_u32;
        let q_row = slice_prefix(q_active.get(row * q_dim..).unwrap_or(&[]), q_dim)?;
        let kv_len = row_seq.saturating_mul(kv_dim);
        let out_row =
            out.get_mut(row * q_dim..(row + 1) * q_dim)
                .ok_or_else(|| DeviceError::Backend {
                    message: "gqa_decode_rows: output slice out of bounds".to_owned(),
                })?;
        crate::kernels::attention_gqa_decode::gqa_decode_rows_cpu_with_sinks(
            q_row,
            crate::kernels::attention_gqa_decode::KvRows::F32(slice_prefix(k_all, kv_len)?),
            crate::kernels::attention_gqa_decode::KvRows::F32(slice_prefix(v_all, kv_len)?),
            &row_p,
            sinks_slice,
            out_row,
        )
        .map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
    }
    if apply_gate && let Some(gate_slice) = q_all.get(q_total..q_total * 2) {
        for (o, &g) in out.iter_mut().zip(gate_slice.iter()) {
            *o *= 1.0 / (1.0 + (-g).exp());
        }
    }
    Ok(out)
}

pub(super) fn dispatch_gqa_decode(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    dispatch_gqa_decode_rows_with_sinks(bindings, params, false, 1)
}

pub(super) fn dispatch_gqa_decode_rows_with_sinks(
    bindings: &[BufferRef<'_>],
    params: &[u8],
    has_sinks: bool,
    chunk_rows: usize,
) -> Result<(), DeviceError> {
    let sinks_vec = if has_sinks {
        Some(read_f32_vec(get_binding(bindings, 4)?)?)
    } else {
        None
    };
    if params.len() == size_of::<crate::kernels::kv_precision::GqaKvQuantParams>() {
        let qp: crate::kernels::kv_precision::GqaKvQuantParams = extract_params(params)?;
        let apply_gate =
            (qp.sliding_window & crate::kernels::attention_gqa::GQA_OUTPUT_GATE_FLAG) != 0;
        let p = GqaParams {
            seq_len: qp.seq_len,
            num_heads: qp.num_heads,
            num_kv_heads: qp.num_kv_heads,
            head_dim: qp.head_dim,
            scale: qp.scale,
            softcap: qp.softcap,
            sliding_window: qp.sliding_window & crate::kernels::attention_gqa::GQA_WINDOW_MASK,
        };
        let q = read_f32_vec(get_binding(bindings, 0)?)?;
        let k_floats = read_f32_vec(get_binding(bindings, 1)?)?;
        let v_floats = read_f32_vec(get_binding(bindings, 2)?)?;
        let k_packed_u32: &[u32] = bytemuck::cast_slice(&k_floats);
        let v_packed_u32: &[u32] = bytemuck::cast_slice(&v_floats);
        let kv_elements = (p.seq_len as usize)
            .checked_mul(p.num_kv_heads as usize)
            .and_then(|n| n.checked_mul(p.head_dim as usize))
            .ok_or_else(|| DeviceError::Backend {
                message: "gqa_decode: KV dimensions overflow usize".to_owned(),
            })?;
        let (k_unpacked, v_unpacked) = match (qp.pad0, qp.pad1) {
            (0, 1) => (
                crate::kernels::kv_precision::unpack_kv_fp8_e4m3_words(
                    k_packed_u32,
                    qp.k_scale,
                    kv_elements,
                ),
                crate::kernels::kv_precision::unpack_kv_fp8_e4m3_words(
                    v_packed_u32,
                    qp.v_scale,
                    kv_elements,
                ),
            ),
            (1, _) => (
                crate::kernels::kv_precision::unpack_kv_q8_0_words(&k_floats, kv_elements),
                crate::kernels::kv_precision::unpack_kv_q8_0_words(&v_floats, kv_elements),
            ),
            (2, 1) => (
                crate::kernels::kv_precision::unpack_kv_iq4_nl_words(k_packed_u32, kv_elements),
                crate::kernels::kv_precision::unpack_kv_iq4_nl_words(v_packed_u32, kv_elements),
            ),
            (2, _) => (
                crate::kernels::kv_precision::unpack_kv_q4_0_words(&k_floats, kv_elements),
                crate::kernels::kv_precision::unpack_kv_q4_0_words(&v_floats, kv_elements),
            ),
            _ => (
                crate::kernels::kv_precision::unpack_kv_bf16_words(k_packed_u32, kv_elements),
                crate::kernels::kv_precision::unpack_kv_bf16_words(v_packed_u32, kv_elements),
            ),
        };
        let sinks_slice = match sinks_vec.as_deref() {
            Some(sinks) => Some(slice_prefix(sinks, p.num_heads as usize)?),
            None => None,
        };
        let out = eval_gqa_chunk_rows_cpu(
            (&q, &k_unpacked, &v_unpacked),
            &p,
            sinks_slice,
            (chunk_rows, apply_gate),
        )?;
        return write_f32_slice(get_binding(bindings, 3)?, &out);
    }
    let mut gqa_params: GqaParams = extract_params(params)?;
    let apply_gate =
        (gqa_params.sliding_window & crate::kernels::attention_gqa::GQA_OUTPUT_GATE_FLAG) != 0;
    gqa_params.sliding_window &= crate::kernels::attention_gqa::GQA_WINDOW_MASK;
    let (q_vec, k_vec, v_vec) = (
        read_f32_vec(get_binding(bindings, 0)?)?,
        read_f32_vec(get_binding(bindings, 1)?)?,
        read_f32_vec(get_binding(bindings, 2)?)?,
    );
    let sinks_slice = match sinks_vec.as_deref() {
        Some(sink_buf) => Some(slice_prefix(sink_buf, gqa_params.num_heads as usize)?),
        None => None,
    };
    let out = eval_gqa_chunk_rows_cpu(
        (&q_vec, &k_vec, &v_vec),
        &gqa_params,
        sinks_slice,
        (chunk_rows, apply_gate),
    )?;
    write_f32_slice(get_binding(bindings, 3)?, &out)
}

pub(super) fn dispatch_gqa_prefill(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    dispatch_gqa_prefill_with_sinks(bindings, params, false)
}

pub(super) fn dispatch_gqa_prefill_with_sinks(
    bindings: &[BufferRef<'_>],
    params: &[u8],
    has_sinks: bool,
) -> Result<(), DeviceError> {
    let mut p: GqaParams = extract_params(params)?;
    let apply_gate = (p.sliding_window & crate::kernels::attention_gqa::GQA_OUTPUT_GATE_FLAG) != 0;
    p.sliding_window &= crate::kernels::attention_gqa::GQA_WINDOW_MASK;
    let (q, k, v) = (
        read_f32_vec(get_binding(bindings, 0)?)?,
        read_f32_vec(get_binding(bindings, 1)?)?,
        read_f32_vec(get_binding(bindings, 2)?)?,
    );
    let sinks_vec = if has_sinks {
        Some(read_f32_vec(get_binding(bindings, 4)?)?)
    } else {
        None
    };
    let sinks_slice = match sinks_vec.as_deref() {
        Some(sinks) => Some(slice_prefix(sinks, p.num_heads as usize)?),
        None => None,
    };
    let out = eval_gqa_chunk_rows_cpu(
        (&q, &k, &v),
        &p,
        sinks_slice,
        (p.seq_len as usize, apply_gate),
    )?;
    write_f32_slice(get_binding(bindings, 3)?, &out)
}

pub(super) fn dispatch_short_conv1d_decode(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: ConvParams = extract_params(params)?;
    let (x, weight) = (
        read_f32_vec(get_binding(bindings, 0)?)?,
        read_f32_vec(get_binding(bindings, 1)?)?,
    );
    let state_ref = get_binding(bindings, 2)?;
    let mut state = read_f32_vec(state_ref)?;
    let mut out = vec![0.0f32; p.channels as usize];
    short_conv1d_decode_cpu(&x, &weight, &mut state, &mut out);
    write_f32_slice(state_ref, &state)?;
    write_f32_slice(get_binding(bindings, 3)?, &out)
}

pub(super) fn dispatch_short_conv1d_prefill(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: ConvParams = extract_params(params)?;
    let (x, weight) = (
        read_f32_vec(get_binding(bindings, 0)?)?,
        read_f32_vec(get_binding(bindings, 1)?)?,
    );
    let state_ref = get_binding(bindings, 2)?;
    let mut state = read_f32_vec(state_ref)?;
    let mut out = vec![0.0f32; p.seq_len as usize * p.channels as usize];
    short_conv1d_prefill_cpu(
        &x,
        &weight,
        &mut state,
        p.seq_len as usize,
        p.channels as usize,
        &mut out,
    );
    write_f32_slice(state_ref, &state)?;
    write_f32_slice(get_binding(bindings, 3)?, &out)
}

pub(super) fn dispatch_argmax(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: ArgmaxParams = extract_params(params)?;
    let logits = read_f32_vec(get_binding(bindings, 0)?)?;
    let logits_slice = slice_prefix(&logits, p.size as usize)?;
    let tok_idx = if bindings.len() > 2 {
        let mask = read_u32_vec(get_binding(bindings, 2)?)?;
        argmax_masked_cpu(logits_slice, &mask)
            .map_err(|err| DeviceError::ExecutionFailed {
                reason: err.to_string(),
            })?
            .get()
    } else {
        argmax_cpu(logits_slice)
            .map_err(|err| DeviceError::ExecutionFailed {
                reason: err.to_string(),
            })?
            .get()
    };
    write_u32_slice(get_binding(bindings, 1)?, &[tok_idx])
}

pub(super) fn dispatch_sample_reduce(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: crate::kernels::sampling::SampleReduceParams = extract_params(params)?;
    let cand_logits = read_f32_vec(get_binding(bindings, 0)?)?;
    let cand_indices = read_u32_vec(get_binding(bindings, 1)?)?;
    let ring_ref = get_binding(bindings, 2)?;
    let state_ref = get_binding(bindings, 3)?;
    let mut ring = read_u32_vec(ring_ref)?;
    let mut state = read_u32_vec(state_ref)?;
    let n = (p.num_candidates as usize).min(cand_logits.len());
    let mut best_val = f32::MIN;
    let mut best_idx = 0xFFFF_FFFFu32;
    for (i, &v) in cand_logits.iter().take(n).enumerate() {
        if v.is_nan() {
            continue;
        }
        let idx = if cand_indices.len() >= n {
            cand_indices.get(i).copied().unwrap_or(0xFFFF_FFFFu32)
        } else {
            u32::try_from(i).unwrap_or(0xFFFF_FFFFu32)
        };
        if v > best_val || (v.to_bits() == best_val.to_bits() && v > f32::MIN && idx < best_idx) {
            best_val = v;
            best_idx = idx;
        }
    }
    if let Some(slot) = ring.get_mut(p.ring_slot as usize) {
        *slot = best_idx;
    }
    if let Some(s0) = state.get_mut(0) {
        *s0 = best_idx;
    }
    if let Some(s1) = state.get_mut(1) {
        *s1 = s1.saturating_add(1);
    }
    write_u32_slice(ring_ref, &ring)?;
    write_u32_slice(state_ref, &state)
}

pub(super) fn dispatch_repetition_penalty(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: RepetitionParams = extract_params(params)?;
    let logits_ref = get_binding(bindings, 0)?;
    let mut logits = read_f32_vec(logits_ref)?;
    let ctx_raw = read_u32_vec(get_binding(bindings, 1)?)?;
    let ctx_slice = slice_prefix(&ctx_raw, p.num_tokens as usize)?;
    let tokens: Vec<TokenId> = ctx_slice.iter().map(|&id| TokenId::new(id)).collect();
    repetition_penalty_cpu(&mut logits, &tokens, p.penalty);
    write_f32_slice(logits_ref, &logits)
}
