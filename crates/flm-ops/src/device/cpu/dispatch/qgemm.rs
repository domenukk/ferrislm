//! CPU dispatch for 4-bit affine quantized GEMV, dequantization, and fused projection kernels.

use gpu_compute::{buffer::BufferRef, error::DeviceError};

use super::common::{
    extract_params, get_binding, read_f32_vec, read_u32_vec, slice_prefix, write_f32_slice,
};
use crate::kernels::{
    gemm::{GemmCpuInputs, GemmParams, gemm_cpu},
    gemv_lora::{GemvLoraParams, gemv_lora_a_cpu, gemv_lora_b_add_cpu},
    qgemm::{
        DequantParams, GatherQmvCpuInputs, GatherQmvParams, QmvBiasCpuInputs, QmvParams,
        RmsnormQmvCpuInputs, RmsnormQmvParams, SwigluDownProjCpuInputs, SwigluDownProjParams,
        dequant_4bit_cpu, embed_lookup_4bit_cpu, gather_qmv_cpu, qmv_bias_cpu, qmv_cpu,
        rmsnorm_qmv_cpu, swiglu_down_proj_cpu,
    },
};

pub(super) fn dispatch_qmv_4bit(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: QmvParams = extract_params(params)?;
    let accumulate = (p.out_features & crate::kernels::qgemm::QMV_ACCUMULATE_OUT_FLAG) != 0;
    let out_feat = (p.out_features & crate::kernels::qgemm::QMV_OUT_FEATURES_MASK) as usize;
    let x_ref = get_binding(bindings, 0)?;
    let w_ref = get_binding(bindings, 1)?;
    let scales_ref = get_binding(bindings, 2)?;
    let biases_ref = get_binding(bindings, 3)?;
    let out_ref = get_binding(bindings, 4)?;
    let x = read_f32_vec(x_ref)?;
    let w_q = read_u32_vec(w_ref)?;
    let scales = read_f32_vec(scales_ref)?;
    let biases = read_f32_vec(biases_ref)?;
    let mut out = vec![0.0f32; out_feat];
    qmv_cpu(
        &x,
        &w_q,
        &scales,
        &biases,
        out_feat,
        p.in_features as usize,
        &mut out,
    )
    .map_err(|e| DeviceError::ExecutionFailed {
        reason: format!("{e}"),
    })?;
    if accumulate {
        let prev = read_f32_vec(out_ref)?;
        for (dst, &src) in out.iter_mut().zip(prev.iter()) {
            *dst += src;
        }
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_qmv_4bit_bias(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: QmvParams = extract_params(params)?;
    let x_ref = get_binding(bindings, 0)?;
    let w_ref = get_binding(bindings, 1)?;
    let scales_ref = get_binding(bindings, 2)?;
    let biases_ref = get_binding(bindings, 3)?;
    let out_ref = get_binding(bindings, 4)?;
    let bias_ref = get_binding(bindings, 5)?;
    let x = read_f32_vec(x_ref)?;
    let w_q = read_u32_vec(w_ref)?;
    let scales = read_f32_vec(scales_ref)?;
    let biases = read_f32_vec(biases_ref)?;
    let proj_bias = read_f32_vec(bias_ref)?;
    let mut out = vec![0.0f32; p.out_features as usize];
    let mut inputs = QmvBiasCpuInputs {
        x: &x,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: &proj_bias,
        out_features: p.out_features as usize,
        in_features: p.in_features as usize,
        out: &mut out,
    };
    qmv_bias_cpu(&mut inputs).map_err(|e| DeviceError::ExecutionFailed {
        reason: format!("{e}"),
    })?;
    write_f32_slice(out_ref, &out)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CpuGatherQmmSmallMSlotPoolParams {
    m_tokens: u32,
    out_features: u32,
    in_features: u32,
    num_unique_experts: u32,
    overflow_slot_idx: u32,
    layer_idx: u32,
    lut_stride: u32,
    slots_per_chunk: u32,
    slot_stride_words: u32,
    proj_w_offset_words: u32,
    proj_s_offset_bytes: u32,
    proj_b_offset_bytes: u32,
    window_base_slot: u32,
    window_slot_count: u32,
    top_k: u32,
    router_tok_stride: u32,
}

fn eval_small_m_slot_pool_cpu(
    bindings: &[BufferRef<'_>],
    p: &CpuGatherQmmSmallMSlotPoolParams,
) -> Result<(), DeviceError> {
    const SLOT_UNMAPPED: u32 = 0xFFFF_FFFF;
    let in_x = read_f32_vec(get_binding(bindings, 0)?)?;
    let unique_slots = read_u32_vec(get_binding(bindings, 1)?)?;
    let token_masks = read_u32_vec(get_binding(bindings, 2)?)?;
    let w_q = read_u32_vec(get_binding(bindings, 3)?)?;
    let scales = read_f32_vec(get_binding(bindings, 4)?)?;
    let biases = read_f32_vec(get_binding(bindings, 5)?)?;
    let out_ref = get_binding(bindings, 6)?;
    let lut = read_u32_vec(get_binding(bindings, 7)?)?;

    let m_count = p.m_tokens as usize;
    let out_feat = p.out_features as usize;
    let in_feat = p.in_features as usize;
    let num_u = p.num_unique_experts as usize;
    let top_k = p.top_k as usize;
    let idx_stride = if p.router_tok_stride > 0 {
        p.router_tok_stride as usize
    } else {
        top_k
    };
    let slot_storage_idx = |flat_idx: usize| -> usize {
        if let (Some(tok_idx), Some(k_idx)) = (
            flat_idx.checked_div_euclid(top_k),
            flat_idx.checked_rem_euclid(top_k),
        ) {
            tok_idx * idx_stride + k_idx
        } else {
            flat_idx
        }
    };
    let device_lut_miss_bit: u32 = 0x8000_0000;
    let words_per_row = in_feat >> 3;
    let groups_per_row = in_feat.div_ceil(crate::kernels::qgemm::QUANT_GROUP_SIZE);
    let out_len = if top_k > 0 {
        num_u * out_feat
    } else {
        m_count * num_u * out_feat
    };

    let mut out = read_f32_vec(out_ref)?;
    if out.len() < out_len {
        out.resize(out_len, 0.0);
    }

    let read_bf16 = |slot_base_word: usize, local_byte: usize| -> f32 {
        let word = w_q
            .get(slot_base_word + (local_byte >> 2))
            .copied()
            .unwrap_or_else(u32::default);
        let shift = (local_byte & 2) * 8;
        let bf16_bits = ((word >> shift) & 0xFFFF) << 16;
        f32::from_bits(bf16_bits)
    };

    for u_idx in 0..num_u {
        let raw_expert_id = unique_slots
            .get(slot_storage_idx(u_idx))
            .copied()
            .unwrap_or_else(u32::default);
        if top_k > 0
            && (0..u_idx).any(|prev| {
                unique_slots.get(slot_storage_idx(prev)).copied() == Some(raw_expert_id)
            })
        {
            continue;
        }
        let mut active_mask = 0u32;
        if top_k > 0 {
            for m in 0..m_count {
                for k in 0..top_k {
                    if unique_slots.get(m * idx_stride + k).copied() == Some(raw_expert_id) {
                        active_mask |= 1u32 << m;
                    }
                }
            }
        } else {
            active_mask = token_masks.get(u_idx).copied().unwrap_or_else(u32::default);
        }

        let lut_entry = if p.lut_stride > 0 {
            let idx = (p.layer_idx as usize) * (p.lut_stride as usize) + (raw_expert_id as usize);
            lut.get(idx).copied().unwrap_or(SLOT_UNMAPPED)
        } else {
            raw_expert_id
        };
        let raw_slot = if p.lut_stride > 0 && (lut_entry & device_lut_miss_bit) != 0 {
            SLOT_UNMAPPED
        } else {
            lut_entry
        };
        let use_chunk_mod =
            p.slots_per_chunk > 0 && p.window_base_slot == 0 && raw_slot >= p.window_slot_count;
        let resolved_slot = if use_chunk_mod && raw_slot != SLOT_UNMAPPED {
            raw_slot % p.slots_per_chunk
        } else {
            raw_slot
        };
        let is_slot_pool = p.slot_stride_words > 0;
        let is_mapped = if is_slot_pool {
            resolved_slot != SLOT_UNMAPPED
                && resolved_slot >= p.window_base_slot
                && resolved_slot < p.window_base_slot + p.window_slot_count
                && (resolved_slot - p.window_base_slot) < p.overflow_slot_idx
        } else {
            resolved_slot != SLOT_UNMAPPED
                && (p.overflow_slot_idx == 0 || resolved_slot <= p.overflow_slot_idx)
        };

        let mut token_vals = vec![0.0f32; m_count];
        for out_row in 0..out_feat {
            token_vals.fill(0.0);
            if is_mapped && active_mask != 0 {
                if is_slot_pool {
                    let local_slot = (resolved_slot - p.window_base_slot) as usize;
                    let slot_base_word = local_slot * (p.slot_stride_words as usize);
                    let base_u32 =
                        slot_base_word + (p.proj_w_offset_words as usize) + out_row * words_per_row;
                    let scale_byte_base =
                        (p.proj_s_offset_bytes as usize) + out_row * groups_per_row * 2;
                    let bias_byte_base =
                        (p.proj_b_offset_bytes as usize) + out_row * groups_per_row * 2;
                    for w_idx in 0..words_per_row {
                        let col_base = w_idx * 8;
                        let g = col_base >> 5;
                        let scale = read_bf16(slot_base_word, scale_byte_base + g * 2);
                        let bias = read_bf16(slot_base_word, bias_byte_base + g * 2);

                        let packed = w_q
                            .get(base_u32 + w_idx)
                            .copied()
                            .unwrap_or_else(u32::default);
                        for nib in 0..8 {
                            let q = f32::from(((packed >> (nib * 4)) & 0xF) as u8);
                            let w_val = q * scale + bias;
                            let col = col_base + nib;
                            for (m, tv) in token_vals.iter_mut().enumerate() {
                                if (active_mask & (1u32 << m)) != 0 {
                                    let x_val = in_x.get(m * in_feat + col).copied().unwrap_or(0.0);
                                    *tv += x_val * w_val;
                                }
                            }
                        }
                    }
                } else {
                    let expert_slot =
                        (resolved_slot.min(p.overflow_slot_idx.max(resolved_slot))) as usize;
                    let weight_row = expert_slot * out_feat + out_row;
                    for w_idx in 0..words_per_row {
                        let col_base = w_idx * 8;
                        let g_idx = weight_row * groups_per_row + (col_base >> 5);
                        let scale = scales.get(g_idx).copied().unwrap_or(0.0);
                        let bias = biases.get(g_idx).copied().unwrap_or(0.0);

                        let packed = w_q
                            .get(weight_row * words_per_row + w_idx)
                            .copied()
                            .unwrap_or_else(u32::default);
                        for nib in 0..8 {
                            let q = f32::from(((packed >> (nib * 4)) & 0xF) as u8);
                            let w_val = q * scale + bias;
                            let col = col_base + nib;
                            for (m, tv) in token_vals.iter_mut().enumerate() {
                                if (active_mask & (1u32 << m)) != 0 {
                                    let x_val = in_x.get(m * in_feat + col).copied().unwrap_or(0.0);
                                    *tv += x_val * w_val;
                                }
                            }
                        }
                    }
                }
            }

            if top_k > 0 {
                for (m, &val) in token_vals.iter().enumerate() {
                    if (active_mask & (1u32 << m)) != 0 || !is_mapped {
                        for k in 0..top_k {
                            let dense_pos = m * top_k + k;
                            if unique_slots.get(m * idx_stride + k).copied() == Some(raw_expert_id)
                                && let Some(dst) = out.get_mut(dense_pos * out_feat + out_row)
                            {
                                *dst = if is_mapped { val } else { 0.0 };
                            }
                        }
                    }
                }
            } else {
                let out_stride = num_u * out_feat;
                for (m, &val) in token_vals.iter().enumerate() {
                    if (active_mask & (1u32 << m)) != 0
                        && let Some(dst) = out.get_mut(m * out_stride + u_idx * out_feat + out_row)
                    {
                        *dst = if is_mapped { val } else { 0.0 };
                    }
                }
            }
        }
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_gather_qmv_4bit(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    if bindings.len() == 8 && params.len() == size_of::<CpuGatherQmmSmallMSlotPoolParams>() {
        let p: CpuGatherQmmSmallMSlotPoolParams = extract_params(params)?;
        return eval_small_m_slot_pool_cpu(bindings, &p);
    }
    let p: GatherQmvParams = extract_params(params)?;
    let x_ref = get_binding(bindings, 0)?;
    let expert_ref = get_binding(bindings, 1)?;
    let w_ref = get_binding(bindings, 2)?;
    let scales_ref = get_binding(bindings, 3)?;
    let biases_ref = get_binding(bindings, 4)?;
    let out_ref = get_binding(bindings, 5)?;
    let x = read_f32_vec(x_ref)?;
    let expert_indices = read_u32_vec(expert_ref)?;
    let w_q = read_u32_vec(w_ref)?;
    let scales = read_f32_vec(scales_ref)?;
    let biases = read_f32_vec(biases_ref)?;
    let top_k = p.top_k as usize;
    let expert_slice = slice_prefix(&expert_indices, top_k)?;
    let mut out = vec![0.0f32; p.out_features as usize * top_k];
    let eff_overflow_slot = if p.overflow_slot_idx > 0 {
        p.overflow_slot_idx
    } else {
        p.num_experts
    };
    if p.slot_stride_words > 0 {
        // SlotPool layout (`SlotPool` allocates `num_slots + 1` slots where `slot_idx == overflow_slot_idx` is the zeroed Trap T8 row).
        let stride_words = p.slot_stride_words as usize;
        let out_feat = p.out_features as usize;
        let in_feat = p.in_features as usize;
        let u32_per_row = in_feat.div_euclid(8);
        let group_words = crate::kernels::qgemm::QUANT_GROUP_SIZE.div_euclid(8);
        let num_groups = in_feat.div_euclid(crate::kernels::qgemm::QUANT_GROUP_SIZE);
        for (k_idx, &raw_expert_id) in expert_slice.iter().enumerate() {
            let slot_idx = raw_expert_id.saturating_sub(p.window_base_slot);
            let safe_slot = slot_idx.min(eff_overflow_slot) as usize;
            let within_window = raw_expert_id >= p.window_base_slot
                && raw_expert_id < p.window_base_slot.saturating_add(p.window_slot_count)
                && slot_idx < eff_overflow_slot;
            let local_slot = if within_window {
                slot_idx as usize
            } else {
                safe_slot
            };
            let slot_base_word = local_slot.saturating_mul(stride_words);
            let out_row_base = k_idx * out_feat;
            for out_row in 0..out_feat {
                if !within_window {
                    // Trap T8: reading from the clamped zeroed overflow slot produces 0.0 safely.
                    let overflow_word_idx =
                        slot_base_word.saturating_add(p.proj_w_offset_words as usize);
                    let overflow_word = match w_q.get(overflow_word_idx) {
                        Some(&val) => val,
                        None => 0,
                    };
                    let [ov_b0, ..] = overflow_word.to_le_bytes();
                    if let Some(slot) = out.get_mut(out_row_base + out_row) {
                        *slot = f32::from(ov_b0) * 0.0;
                    }
                    continue;
                }
                let base_u32 =
                    slot_base_word + (p.proj_w_offset_words as usize) + out_row * u32_per_row;
                let mut row_acc = 0.0f32;
                for g in 0..num_groups {
                    let s_idx = out_row * num_groups + g;
                    let scale = scales.get(s_idx).copied().unwrap_or(0.0);
                    let bias = biases.get(s_idx).copied().unwrap_or(0.0);
                    for w in 0..group_words {
                        let word = match w_q.get(base_u32 + g * group_words + w) {
                            Some(&val) => val,
                            None => 0,
                        };
                        for nib in 0..8 {
                            let [nib_byte, ..] = (word >> (nib * 4)).to_le_bytes();
                            let q = f32::from(nib_byte & 0xF);
                            let col = g * crate::kernels::qgemm::QUANT_GROUP_SIZE + w * 8 + nib;
                            let x_val = x.get(col).copied().unwrap_or(0.0);
                            row_acc += (q * scale + bias) * x_val;
                        }
                    }
                }
                if let Some(slot) = out.get_mut(out_row_base + out_row) {
                    *slot = row_acc;
                }
            }
        }
        return write_f32_slice(out_ref, &out);
    }

    let clamped_indices: Vec<u32> = expert_slice
        .iter()
        .map(|&idx| idx.min(eff_overflow_slot))
        .collect();
    if clamped_indices.iter().any(|&idx| idx >= p.num_experts) {
        // Out-of-range expert indices clamped to Trap T8 overflow slot (`>= num_experts`) evaluate to 0.0 for those rows.
        let out_feat = p.out_features as usize;
        for (k_idx, &safe_slot) in clamped_indices.iter().enumerate() {
            let Some(out_slice) = out.get_mut(k_idx * out_feat..(k_idx + 1) * out_feat) else {
                continue;
            };
            if safe_slot < p.num_experts {
                let single_idx = [safe_slot];
                let mut single_in = GatherQmvCpuInputs {
                    x: &x,
                    expert_indices: &single_idx,
                    w_q: &w_q,
                    scales: &scales,
                    biases: &biases,
                    out_features: out_feat,
                    in_features: p.in_features as usize,
                    out: out_slice,
                };
                gather_qmv_cpu(&mut single_in).map_err(|e| DeviceError::ExecutionFailed {
                    reason: format!("{e}"),
                })?;
            } else {
                out_slice.fill(0.0);
            }
        }
        return write_f32_slice(out_ref, &out);
    }

    let mut inputs = GatherQmvCpuInputs {
        x: &x,
        expert_indices: expert_slice,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        out_features: p.out_features as usize,
        in_features: p.in_features as usize,
        out: &mut out,
    };
    gather_qmv_cpu(&mut inputs).map_err(|e| DeviceError::ExecutionFailed {
        reason: format!("{e}"),
    })?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_dequant_4bit(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: DequantParams = extract_params(params)?;
    let w_ref = get_binding(bindings, 0)?;
    let scales_ref = get_binding(bindings, 1)?;
    let biases_ref = get_binding(bindings, 2)?;
    let out_ref = get_binding(bindings, 3)?;
    let w_q = read_u32_vec(w_ref)?;
    let scales = read_f32_vec(scales_ref)?;
    let biases = read_f32_vec(biases_ref)?;
    let in_feat = p.in_features as usize;
    let total = p.total_elements as usize;
    let rows = if in_feat == 0 {
        0
    } else {
        total.div_euclid(in_feat)
    };
    let mut out = vec![0.0f32; total];
    dequant_4bit_cpu(&w_q, &scales, &biases, rows, in_feat, &mut out).map_err(|e| {
        DeviceError::ExecutionFailed {
            reason: format!("{e}"),
        }
    })?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_embed_lookup_4bit(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: DequantParams = extract_params(params)?;
    let w_ref = get_binding(bindings, 0)?;
    let scales_ref = get_binding(bindings, 1)?;
    let biases_ref = get_binding(bindings, 2)?;
    let out_ref = get_binding(bindings, 3)?;
    let w_q = read_u32_vec(w_ref)?;
    let scales = read_f32_vec(scales_ref)?;
    let biases = read_f32_vec(biases_ref)?;
    let mut out = vec![0.0f32; p.in_features as usize];
    embed_lookup_4bit_cpu(
        &w_q,
        &scales,
        &biases,
        p.total_elements as usize,
        p.in_features as usize,
        &mut out,
    )
    .map_err(|e| DeviceError::ExecutionFailed {
        reason: format!("{e}"),
    })?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_embed_gather_4bit(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: crate::kernels::embed_gather::EmbedGatherParams = extract_params(params)?;
    let tokens_ref = get_binding(bindings, 0)?;
    let positions_ref = get_binding(bindings, 1)?;
    let w_ref = get_binding(bindings, 2)?;
    let scales_ref = get_binding(bindings, 3)?;
    let biases_ref = get_binding(bindings, 4)?;
    let out_ref = get_binding(bindings, 5)?;

    let tokens = read_u32_vec(tokens_ref)?;
    let positions = if p.has_positions != 0 {
        Some(read_u32_vec(positions_ref)?)
    } else {
        None
    };
    let w_q = read_u32_vec(w_ref)?;
    let scales = read_f32_vec(scales_ref)?;
    let biases = read_f32_vec(biases_ref)?;

    let num_tokens = p.num_tokens as usize;
    let hidden_dim = p.hidden_dim as usize;
    let mut out = read_f32_vec(out_ref)?;
    let max_row = match &positions {
        Some(pos) => pos
            .iter()
            .copied()
            .max()
            .map_or(num_tokens, |m| (m as usize).saturating_add(1)),
        None => num_tokens,
    };
    if out.len() < max_row.saturating_mul(hidden_dim) {
        out.resize(max_row.saturating_mul(hidden_dim), 0.0);
    }

    let mut inputs = crate::kernels::embed_gather::EmbedGatherCpuInputs {
        tokens: tokens
            .get(..num_tokens.min(tokens.len()))
            .unwrap_or(&tokens),
        positions: positions.as_deref(),
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        hidden_dim,
        vocab_size: p.vocab_size as usize,
        out: &mut out,
    };
    crate::kernels::embed_gather::embed_gather_4bit_cpu(&mut inputs).map_err(|e| {
        DeviceError::ExecutionFailed {
            reason: format!("{e}"),
        }
    })?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_rmsnorm_qmv(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: RmsnormQmvParams = extract_params(params)?;
    let x_ref = get_binding(bindings, 0)?;
    let norm_weight_ref = get_binding(bindings, 1)?;
    let w_ref = get_binding(bindings, 2)?;
    let scales_ref = get_binding(bindings, 3)?;
    let biases_ref = get_binding(bindings, 4)?;
    let out_ref = get_binding(bindings, 5)?;
    let x = read_f32_vec(x_ref)?;
    let norm_weight = read_f32_vec(norm_weight_ref)?;
    let w_q = read_u32_vec(w_ref)?;
    let scales = read_f32_vec(scales_ref)?;
    let biases = read_f32_vec(biases_ref)?;
    let mut out = vec![0.0f32; p.out_features as usize];
    let mut inputs = RmsnormQmvCpuInputs {
        x: &x,
        norm_weight: &norm_weight,
        eps: p.eps,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        out_features: p.out_features as usize,
        in_features: p.in_features as usize,
        out: &mut out,
    };
    rmsnorm_qmv_cpu(&mut inputs).map_err(|e| DeviceError::ExecutionFailed {
        reason: format!("{e}"),
    })?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_swiglu_down_proj(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: SwigluDownProjParams = extract_params(params)?;
    let accumulate = (p.out_features & crate::kernels::qgemm::SWIGLU_DOWN_ACCUMULATE_OUT_FLAG) != 0;
    let out_feat = (p.out_features & crate::kernels::qgemm::SWIGLU_DOWN_OUT_FEATURES_MASK) as usize;
    let gate_ref = get_binding(bindings, 0)?;
    let up_ref = get_binding(bindings, 1)?;
    let expert_ref = get_binding(bindings, 2)?;
    let w_ref = get_binding(bindings, 3)?;
    let scales_ref = get_binding(bindings, 4)?;
    let biases_ref = get_binding(bindings, 5)?;
    let out_ref = get_binding(bindings, 6)?;
    let mut gate = read_f32_vec(gate_ref)?;
    let mut up = read_f32_vec(up_ref)?;
    if p.swiglu_limit > 0.0 {
        let len = gate.len().min(up.len());
        let mut clamped_g = vec![0.0_f32; len];
        let mut clamped_u = vec![0.0_f32; len];
        crate::kernels::norm_lowrank_gated::clamp_gate_up_cpu(
            slice_prefix(&gate, len)?,
            slice_prefix(&up, len)?,
            p.swiglu_limit,
            &mut clamped_g,
            &mut clamped_u,
        )
        .map_err(|err| DeviceError::ExecutionFailed {
            reason: err.to_string(),
        })?;
        gate = clamped_g;
        up = clamped_u;
    }
    let expert_indices = read_u32_vec(expert_ref)?;
    let w_q = read_u32_vec(w_ref)?;
    let scales = read_f32_vec(scales_ref)?;
    let biases = read_f32_vec(biases_ref)?;
    let k = expert_indices.len().max(1);
    let mut out = vec![0.0f32; out_feat * k];
    let mut inputs = SwigluDownProjCpuInputs {
        gate: &gate,
        up: &up,
        expert_indices: &expert_indices,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        out_features: out_feat,
        in_features: p.in_features as usize,
        out: &mut out,
    };
    swiglu_down_proj_cpu(&mut inputs).map_err(|e| DeviceError::ExecutionFailed {
        reason: format!("{e}"),
    })?;
    if accumulate {
        let prev = read_f32_vec(out_ref)?;
        for (dst, &src) in out.iter_mut().zip(prev.iter()) {
            *dst += src;
        }
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_lora_down_batch(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: crate::kernels::gemv_lora::LoraDownBatchParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let a_ref = get_binding(bindings, 1)?;
    let out_ref = get_binding(bindings, 2)?;
    let in_x = read_f32_vec(in_ref)?;
    let stacked_a = read_f32_vec(a_ref)?;
    let total_rows = p.total_rank_rows as usize;
    let out_offset = p.pad0 as usize;
    let required_len = out_offset.saturating_add(total_rows);
    let mut out_z = read_f32_vec(out_ref)?;
    if out_z.len() < required_len {
        out_z.resize(required_len, 0.0);
    }
    if let Some(out_slice) = out_z.get_mut(out_offset..required_len) {
        crate::kernels::gemv_lora::lora_down_batch_cpu(
            &in_x,
            &stacked_a,
            p.in_features as usize,
            total_rows,
            out_slice,
        );
    }
    write_f32_slice(out_ref, &out_z)
}

pub(super) fn dispatch_qmv_lora_epilogue(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: crate::kernels::gemv_lora::QmvLoraEpilogueParams = extract_params(params)?;
    let x_ref = get_binding(bindings, 0)?;
    let w_ref = get_binding(bindings, 1)?;
    let scales_ref = get_binding(bindings, 2)?;
    let biases_ref = get_binding(bindings, 3)?;
    let out_ref = get_binding(bindings, 4)?;
    let z_ref = get_binding(bindings, 6)?;
    let b_ref = get_binding(bindings, 7)?;
    let x = read_f32_vec(x_ref)?;
    let w_q = read_u32_vec(w_ref)?;
    let scales = read_f32_vec(scales_ref)?;
    let biases = read_f32_vec(biases_ref)?;
    let lora_z = read_f32_vec(z_ref)?;
    let lora_b = read_f32_vec(b_ref)?;
    let mut out = vec![0.0f32; p.out_features as usize];
    let spec = crate::kernels::gemv_lora::Qmv4BitLoraCpuSpec {
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: None,
        lora_z: &lora_z,
        lora_b: &lora_b,
        lora_scale: p.lora_scale,
        lora_offset: p.lora_offset as usize,
        rank: crate::kernels::gemv_lora::DEFAULT_FUSED_LORA_RANK,
        out_features: p.out_features as usize,
        in_features: p.in_features as usize,
        group_size: crate::kernels::qgemm::QUANT_GROUP_SIZE,
    };
    crate::kernels::gemv_lora::qmv_4bit_lora_epilogue_cpu(&x, &spec, &mut out);
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_gemv_lora_a(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: GemvLoraParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let a_ref = get_binding(bindings, 1)?;
    let out_ref = get_binding(bindings, 2)?;
    let in_x = read_f32_vec(in_ref)?;
    let a = read_f32_vec(a_ref)?;
    let mut out_h = vec![0.0f32; p.rank as usize];
    gemv_lora_a_cpu(
        &in_x,
        &a,
        p.rank as usize,
        p.in_features as usize,
        &mut out_h,
    );
    write_f32_slice(out_ref, &out_h)
}

pub(super) fn dispatch_gemv_lora_b_add(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: GemvLoraParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let b_ref = get_binding(bindings, 1)?;
    let out_ref = get_binding(bindings, 2)?;
    let in_h = read_f32_vec(in_ref)?;
    let b = read_f32_vec(b_ref)?;
    let mut out_y = read_f32_vec(out_ref)?;
    gemv_lora_b_add_cpu(
        &in_h,
        &b,
        p.rank as usize,
        p.out_features as usize,
        p.scale,
        &mut out_y,
    );
    write_f32_slice(out_ref, &out_y)
}

pub(super) fn dispatch_gemm_4bit(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let gemm_params: GemmParams = extract_params(params)?;
    let a_ref = get_binding(bindings, 0)?;
    let w_ref = get_binding(bindings, 1)?;
    let scales_ref = get_binding(bindings, 2)?;
    let biases_ref = get_binding(bindings, 3)?;
    let out_ref = get_binding(bindings, 4)?;

    let mat_a = read_f32_vec(a_ref)?;
    let w_q = read_u32_vec(w_ref)?;
    let scales = read_f32_vec(scales_ref)?;
    let biases = read_f32_vec(biases_ref)?;
    let rows_m = gemm_params.m as usize;
    let cols_n = gemm_params.n as usize;
    let inner_k = gemm_params.k as usize;
    let mut out = vec![0.0f32; rows_m * cols_n];

    let mut cpu_inputs = GemmCpuInputs {
        a: &mat_a,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: None,
        m: rows_m,
        n: cols_n,
        k: inner_k,
        out_c: &mut out,
    };
    gemm_cpu(&mut cpu_inputs).map_err(|e| DeviceError::ExecutionFailed {
        reason: format!("{e}"),
    })?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_gemm_4bit_bias(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let gemm_params: GemmParams = extract_params(params)?;
    let a_ref = get_binding(bindings, 0)?;
    let w_ref = get_binding(bindings, 1)?;
    let scales_ref = get_binding(bindings, 2)?;
    let biases_ref = get_binding(bindings, 3)?;
    let out_ref = get_binding(bindings, 4)?;
    let bias_ref = get_binding(bindings, 5)?;

    let mat_a = read_f32_vec(a_ref)?;
    let w_q = read_u32_vec(w_ref)?;
    let scales = read_f32_vec(scales_ref)?;
    let biases = read_f32_vec(biases_ref)?;
    let proj_bias = read_f32_vec(bias_ref)?;
    let rows_m = gemm_params.m as usize;
    let cols_n = gemm_params.n as usize;
    let inner_k = gemm_params.k as usize;
    let mut out = vec![0.0f32; rows_m * cols_n];

    let mut cpu_inputs = GemmCpuInputs {
        a: &mat_a,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: Some(&proj_bias),
        m: rows_m,
        n: cols_n,
        k: inner_k,
        out_c: &mut out,
    };
    gemm_cpu(&mut cpu_inputs).map_err(|e| DeviceError::ExecutionFailed {
        reason: format!("{e}"),
    })?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_quantize_affine4(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: crate::kernels::quantize::QuantizeParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let wq_ref = get_binding(bindings, 1)?;
    let scales_ref = get_binding(bindings, 2)?;
    let biases_ref = get_binding(bindings, 3)?;

    let in_weights = read_f32_vec(in_ref)?;
    let estimator = if p.estimator == 1 {
        flm_quant::Estimator::MseSearch
    } else {
        flm_quant::Estimator::RoundToNearest
    };
    let quantized = crate::kernels::quantize::quantize_affine4_cpu(
        &in_weights,
        p.out_features as usize,
        p.in_features as usize,
        estimator,
    )
    .map_err(|e| DeviceError::ExecutionFailed {
        reason: format!("{e}"),
    })?;
    super::common::write_u32_slice(wq_ref, &quantized.w_q)?;
    write_f32_slice(scales_ref, &quantized.scales)?;
    write_f32_slice(biases_ref, &quantized.biases)
}

#[cfg(test)]
mod tests {
    use gpu_compute::buffer::{BufferDesc, DeviceBuffer};

    use super::*;
    use crate::device::cpu::buffer::CpuBuffer;

    fn make_buf(bytes: &[u8]) -> Result<CpuBuffer, DeviceError> {
        let buf = CpuBuffer::new(&BufferDesc::storage(bytes.len() as u64));
        buf.write_bytes(0, bytes)?;
        Ok(buf)
    }

    #[test]
    fn test_eval_small_m_slot_pool_cpu_mapped_and_unmapped_slots() -> Result<(), DeviceError> {
        let in_feat = 64usize;
        let out_feat = 4usize;
        let m_tokens = 2usize;
        let top_k = 2usize;
        let words_per_row = in_feat >> 3;

        let in_x = vec![1.0f32; m_tokens * in_feat];
        let unique_slots = vec![0u32, 1u32, 2u32, 0u32];
        let token_masks = vec![0u32; 4];
        let w_q = vec![0x1111_1111u32; 3 * out_feat * words_per_row];
        let scales = vec![0.5f32; 3 * out_feat * 2];
        let biases = vec![0.25f32; 3 * out_feat * 2];
        let out_init = vec![0.0f32; m_tokens * top_k * out_feat];
        let lut = vec![0u32, 0xFFFF_FFFFu32, 1u32];

        let b_x = make_buf(bytemuck::cast_slice(&in_x))?;
        let b_slots = make_buf(bytemuck::cast_slice(&unique_slots))?;
        let b_masks = make_buf(bytemuck::cast_slice(&token_masks))?;
        let b_wq = make_buf(bytemuck::cast_slice(&w_q))?;
        let b_scales = make_buf(bytemuck::cast_slice(&scales))?;
        let b_biases = make_buf(bytemuck::cast_slice(&biases))?;
        let buf_output = make_buf(bytemuck::cast_slice(&out_init))?;
        let buf_lookup = make_buf(bytemuck::cast_slice(&lut))?;

        let bindings = [
            BufferRef::entire(&b_x),
            BufferRef::entire(&b_slots),
            BufferRef::entire(&b_masks),
            BufferRef::entire(&b_wq),
            BufferRef::entire(&b_scales),
            BufferRef::entire(&b_biases),
            BufferRef::entire(&buf_output),
            BufferRef::entire(&buf_lookup),
        ];
        let params = CpuGatherQmmSmallMSlotPoolParams {
            m_tokens: 2,
            out_features: 4,
            in_features: 64,
            num_unique_experts: 4,
            overflow_slot_idx: 2,
            layer_idx: 0,
            lut_stride: 3,
            slots_per_chunk: 0,
            slot_stride_words: 0,
            proj_w_offset_words: 0,
            proj_s_offset_bytes: 0,
            proj_b_offset_bytes: 0,
            window_base_slot: 0,
            window_slot_count: 2,
            top_k: 2,
            router_tok_stride: 0,
        };
        eval_small_m_slot_pool_cpu(&bindings, &params)?;

        let out = read_f32_vec(&BufferRef::entire(&buf_output))?;
        let expected_mapped = (1.0f32 * 0.5f32 + 0.25f32) * 64.0f32;
        for &val in &out[0..out_feat] {
            assert!(
                (val - expected_mapped).abs() <= 1e-4,
                "mapped slot 0 mismatch: {val}"
            );
        }
        for &val in &out[out_feat..(2 * out_feat)] {
            assert!(val.abs() <= 1e-6, "unmapped slot 1 must be 0.0, got {val}");
        }
        for &val in &out[(2 * out_feat)..(4 * out_feat)] {
            assert!(
                (val - expected_mapped).abs() <= 1e-4,
                "mapped slot 2/0 mismatch: {val}"
            );
        }
        Ok(())
    }
}
