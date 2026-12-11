//! CPU reference dispatch for arbitrary sub-byte MLX affine kernels (`qmv_affine_bits`,
//! `gather_qmv_affine_bits`, and `swiglu_down_affine_bits`, `Track L201`).

use flm_quant::{
    AffineSubByteBits, affine_bits_words_per_group, bf16_bits_to_f32, f16_bits_to_f32, num_groups,
    packed_affine_bits_row_words, unpack_affine_bits_code,
};
use gpu_compute::{
    buffer::BufferRef,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::{KernelId, KernelSource, KernelSpec},
};

use super::common::{
    extract_params, get_binding, read_f32_vec, read_u32_vec, slice_prefix, slice_prefix_mut,
    write_f32_slice,
};
use crate::kernels::{
    affine_bits::QmvAffineBitsParams,
    norm_lowrank_gated::{LowRankGateWeightLayout, clamped_swiglu_scalar},
};

const HIGH_HALF_SHIFT: u32 = 16;
const LOW_HALF_MASK: u32 = 0xFFFF;
const DECL_BITS: &str = "const BITS: u32 =";
const DECL_GROUP_SIZE: &str = "const GROUP_SIZE: u32 =";
const DECL_SCALES_BF16: &str = "const SCALES_BF16: bool =";
const DECL_TRANSPOSED_DOWN: &str = "const TRANSPOSED_DOWN: bool =";
const DECL_PACKED_BF16: &str = "const PACKED_BF16: bool =";

/// Template specialization metadata retained on [`super::CpuKernel`] for `AffineBits` dispatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AffineBitsCpuSpec {
    /// Sub-byte quantization bit width (`2`, `3`, `5`, or `6`).
    pub bits: AffineSubByteBits,
    /// Quantization group size (`32`, `64`, `128`, with `(group_size * bits) % 32 == 0`).
    pub group_size: usize,
    /// `true` when `scales_u32`/`biases_u32` store `BF16` pairs; `false` for IEEE-754 `F16`.
    pub scales_bf16: bool,
}

fn expand_wgsl_source<'a>(
    id: KernelId,
    source: &'a KernelSource<'a>,
) -> Result<std::borrow::Cow<'a, str>, DeviceError> {
    match source {
        KernelSource::Wgsl {
            template: Some(tpl),
            ..
        } => {
            let expanded = tpl
                .expand_for(wgsl_tmpl::TargetDialect::Vulkan)
                .map_err(|err| DeviceError::CompilationFailed {
                    id,
                    reason: format!("failed to expand WGSL template for CpuDevice: {err}"),
                })?;
            Ok(std::borrow::Cow::Owned(expanded.into_string()))
        }
        KernelSource::Wgsl {
            source: raw,
            template: None,
        } => Ok(std::borrow::Cow::Borrowed(raw)),
        other => Err(DeviceError::CompilationFailed {
            id,
            reason: format!(
                "CpuDevice requires WGSL source/template, got {}",
                other.format_name()
            ),
        }),
    }
}

fn parse_const_rhs<'a>(wgsl: &'a str, prefix: &str) -> Option<&'a str> {
    wgsl.lines().find_map(|line| {
        let rest = line.trim().strip_prefix(prefix)?;
        let val = rest.split(';').next()?.trim();
        (!val.is_empty()).then_some(val)
    })
}

fn parse_const_u32(wgsl: &str, prefix: &str) -> Option<u32> {
    let raw = parse_const_rhs(wgsl, prefix)?;
    let digits = raw.strip_suffix('u').unwrap_or(raw);
    match digits.parse::<u32>() {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::debug!(prefix, raw, error = %err, "failed to parse affine_bits WGSL u32 const");
            None
        }
    }
}

fn parse_const_bool(wgsl: &str, prefix: &str) -> Option<bool> {
    match parse_const_rhs(wgsl, prefix)? {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

pub(crate) fn parse_affine_bits_cpu_spec(
    spec: &KernelSpec<'_>,
) -> Result<AffineBitsCpuSpec, DeviceError> {
    let wgsl = expand_wgsl_source(spec.id, &spec.source)?;
    let bits_raw =
        parse_const_u32(&wgsl, DECL_BITS).ok_or_else(|| DeviceError::CompilationFailed {
            id: spec.id,
            reason: "missing `const BITS: u32` in qmv_affine_bits WGSL source".to_owned(),
        })?;
    let group_raw =
        parse_const_u32(&wgsl, DECL_GROUP_SIZE).ok_or_else(|| DeviceError::CompilationFailed {
            id: spec.id,
            reason: "missing `const GROUP_SIZE: u32` in qmv_affine_bits WGSL source".to_owned(),
        })?;
    let scales_bf16 = parse_const_bool(&wgsl, DECL_SCALES_BF16).ok_or_else(|| {
        DeviceError::CompilationFailed {
            id: spec.id,
            reason: "missing `const SCALES_BF16: bool` in qmv_affine_bits WGSL source".to_owned(),
        }
    })?;
    let bits = AffineSubByteBits::from_bits(bits_raw as usize).ok_or_else(|| {
        DeviceError::CompilationFailed {
            id: spec.id,
            reason: format!("unsupported AffineBits width BITS={bits_raw}"),
        }
    })?;
    let group_size = group_raw as usize;
    if affine_bits_words_per_group(group_size, bits).is_none() {
        return Err(DeviceError::CompilationFailed {
            id: spec.id,
            reason: format!("invalid {bits_raw}-bit GROUP_SIZE={group_size}"),
        });
    }
    Ok(AffineBitsCpuSpec {
        bits,
        group_size,
        scales_bf16,
    })
}

pub(crate) fn parse_lowrank_norm_layout(
    spec: &KernelSpec<'_>,
) -> Result<LowRankGateWeightLayout, DeviceError> {
    let wgsl = expand_wgsl_source(spec.id, &spec.source)?;
    if wgsl.trim().is_empty() {
        return Ok(LowRankGateWeightLayout::RowMajorF32);
    }
    let transposed = parse_const_bool(&wgsl, DECL_TRANSPOSED_DOWN).unwrap_or(false);
    let packed_bf16 = parse_const_bool(&wgsl, DECL_PACKED_BF16).unwrap_or(false);
    match (transposed, packed_bf16) {
        (false, false) => Ok(LowRankGateWeightLayout::RowMajorF32),
        (true, false) => Ok(LowRankGateWeightLayout::TransposedF32),
        (true, true) => Ok(LowRankGateWeightLayout::TransposedBf16x2),
        (false, true) => Err(DeviceError::CompilationFailed {
            id: spec.id,
            reason: "PACKED_BF16 requires TRANSPOSED_DOWN in norm_lowrank_gated".to_owned(),
        }),
    }
}

fn checked_mul_exec(lhs: usize, rhs: usize, label: &str) -> Result<usize, DeviceError> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| DeviceError::ExecutionFailed {
            reason: format!("{label} overflows usize ({lhs} * {rhs})"),
        })
}

fn checked_add_exec(lhs: usize, rhs: usize, label: &str) -> Result<usize, DeviceError> {
    lhs.checked_add(rhs)
        .ok_or_else(|| DeviceError::ExecutionFailed {
            reason: format!("{label} overflows usize ({lhs} + {rhs})"),
        })
}

#[inline]
fn decode_packed_sb(words: &[u32], elem_idx: usize, scales_bf16: bool) -> Result<f32, DeviceError> {
    let word = *words
        .get(elem_idx >> 1)
        .ok_or_else(|| DeviceError::ExecutionFailed {
            reason: format!(
                "affine_bits packed scale/bias index {elem_idx} out of bounds for {} words",
                words.len()
            ),
        })?;
    let shifted = if (elem_idx & 1) != 0 {
        word >> HIGH_HALF_SHIFT
    } else {
        word & LOW_HALF_MASK
    };
    let [lo, hi, ..] = shifted.to_le_bytes();
    let raw = u16::from_le_bytes([lo, hi]);
    Ok(if scales_bf16 {
        bf16_bits_to_f32(raw)
    } else {
        f16_bits_to_f32(raw)
    })
}

fn dot_affine_bits_row(
    spec: AffineBitsCpuSpec,
    w_row: &[u32],
    (scales_u32, biases_u32, row_sb_base): (&[u32], &[u32], usize),
    x_row: &[f32],
    row_groups: usize,
) -> Result<f32, DeviceError> {
    let in_feat = x_row.len();
    let mask = spec.bits.mask_u32();
    let mut row_acc = 0.0_f32;
    for g in 0..row_groups {
        let sb_idx = checked_add_exec(row_sb_base, g, "affine_bits sb_idx")?;
        let scale = decode_packed_sb(scales_u32, sb_idx, spec.scales_bf16)?;
        let bias = decode_packed_sb(biases_u32, sb_idx, spec.scales_bf16)?;
        let g_start = checked_mul_exec(g, spec.group_size, "affine_bits g_start")?;
        let g_end = g_start.saturating_add(spec.group_size).min(in_feat);
        let x_grp = x_row
            .get(g_start..g_end)
            .ok_or_else(|| DeviceError::ExecutionFailed {
                reason: "affine_bits x group slice out of bounds".to_owned(),
            })?;
        let mut q_dot = 0.0_f32;
        let mut x_sum = 0.0_f32;
        for (off, &xv) in x_grp.iter().enumerate() {
            let q = unpack_affine_bits_code(w_row, g_start + off, spec.bits).ok_or_else(|| {
                DeviceError::ExecutionFailed {
                    reason: format!(
                        "affine_bits w_q unpack out of bounds at col {}",
                        g_start + off
                    ),
                }
            })?;
            let [q_u8, ..] = (q & mask).to_le_bytes();
            q_dot += f32::from(q_u8) * xv;
            x_sum += xv;
        }
        row_acc += scale * q_dot + bias * x_sum;
    }
    Ok(row_acc)
}

fn require_spec(
    spec: Option<AffineBitsCpuSpec>,
    label: &str,
) -> Result<AffineBitsCpuSpec, DeviceError> {
    spec.ok_or_else(|| DeviceError::ExecutionFailed {
        reason: format!("{label} kernel missing compiled AffineBitsCpuSpec"),
    })
}

fn row_words_and_groups(
    spec: AffineBitsCpuSpec,
    in_feat: usize,
) -> Result<(usize, usize), DeviceError> {
    let row_words = packed_affine_bits_row_words(in_feat, spec.bits).ok_or_else(|| {
        DeviceError::ExecutionFailed {
            reason: format!(
                "invalid {}-bit in_features={in_feat}: (in_features * bits) % 32 != 0",
                spec.bits.bits()
            ),
        }
    })?;
    let row_groups =
        num_groups(in_feat, spec.group_size).map_err(|err| DeviceError::ExecutionFailed {
            reason: err.to_string(),
        })?;
    Ok((row_words, row_groups))
}

pub(super) fn dispatch_qmv_affine_bits(
    spec_opt: Option<AffineBitsCpuSpec>,
    grid: Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let spec = require_spec(spec_opt, "qmv_affine_bits")?;
    let p: QmvAffineBitsParams = extract_params(params)?;
    let out_feat = p.out_features as usize;
    let in_feat = p.in_features as usize;
    let stride_words = p.stride_words as usize;
    let stride_groups = p.stride_groups as usize;
    let batch_tokens = if p.batch_or_bank_count > 0 {
        (p.batch_or_bank_count as usize).min(grid.y as usize)
    } else {
        grid.y as usize
    };
    if out_feat == 0 || in_feat == 0 || batch_tokens == 0 || grid.x == 0 || grid.z == 0 {
        return Ok(());
    }
    let (row_words, row_groups) = row_words_and_groups(spec, in_feat)?;
    let in_x = read_f32_vec(get_binding(bindings, 0)?)?;
    let w_q = read_u32_vec(get_binding(bindings, 1)?)?;
    let scales_u32 = read_u32_vec(get_binding(bindings, 2)?)?;
    let biases_u32 = read_u32_vec(get_binding(bindings, 3)?)?;
    let out_ref = get_binding(bindings, 4)?;

    let need_x = checked_mul_exec(batch_tokens, in_feat, "qmv_affine_bits in_x")?;
    let need_y = checked_mul_exec(batch_tokens, out_feat, "qmv_affine_bits out_y")?;
    let x_all = slice_prefix(&in_x, need_x)?;
    let mut out = vec![0.0_f32; need_y];

    for (x_tok, y_tok) in x_all
        .chunks_exact(in_feat)
        .zip(out.chunks_exact_mut(out_feat))
    {
        for (row, dst) in y_tok.iter_mut().enumerate() {
            let w_start = checked_mul_exec(row, stride_words, "qmv_affine_bits w_start")?;
            let w_end = checked_add_exec(w_start, row_words, "qmv_affine_bits w_end")?;
            let w_row = w_q
                .get(w_start..w_end)
                .ok_or_else(|| DeviceError::ExecutionFailed {
                    reason: format!(
                        "qmv_affine_bits w_q slice {w_start}..{w_end} exceeds {}",
                        w_q.len()
                    ),
                })?;
            let sb_base = checked_mul_exec(row, stride_groups, "qmv_affine_bits sb_base")?;
            *dst = dot_affine_bits_row(
                spec,
                w_row,
                (&scales_u32, &biases_u32, sb_base),
                x_tok,
                row_groups,
            )?;
        }
    }
    write_f32_slice(out_ref, &out)
}

enum SlotStatus {
    Active(usize),
    Zero,
    Skip,
}

fn classify_moe_slot(slot: usize, expert_indices: &[u32], p: &QmvAffineBitsParams) -> SlotStatus {
    let Some(&exp_idx) = expert_indices.get(slot) else {
        return SlotStatus::Skip;
    };
    let is_dup = slot > 0 && expert_indices.first().copied() == Some(exp_idx);
    let is_oob = exp_idx >= p.overflow_slot_idx;
    if is_dup || is_oob {
        return SlotStatus::Zero;
    }
    if exp_idx < p.expert_offset {
        return SlotStatus::Skip;
    }
    let rel = exp_idx - p.expert_offset;
    if p.batch_or_bank_count != 0 && rel >= p.batch_or_bank_count {
        return SlotStatus::Skip;
    }
    SlotStatus::Active(rel as usize)
}

fn compute_expert_into(
    spec: AffineBitsCpuSpec,
    p: &QmvAffineBitsParams,
    rel_exp: usize,
    (w_q, scales_u32, biases_u32): (&[u32], &[u32], &[u32]),
    (row_words, row_groups): (usize, usize),
    act: &[f32],
    y_slot: &mut [f32],
) -> Result<(), DeviceError> {
    let exp_w_base = checked_mul_exec(rel_exp, p.stride_words as usize, "moe exp_w_base")?;
    let exp_sb_base = checked_mul_exec(rel_exp, p.stride_groups as usize, "moe exp_sb_base")?;
    for (row, dst) in y_slot.iter_mut().enumerate() {
        let rw_off = checked_mul_exec(row, row_words, "moe row_w_off")?;
        let w_start = checked_add_exec(exp_w_base, rw_off, "moe w_start")?;
        let w_end = checked_add_exec(w_start, row_words, "moe w_end")?;
        let w_row = w_q
            .get(w_start..w_end)
            .ok_or_else(|| DeviceError::ExecutionFailed {
                reason: format!(
                    "moe affine_bits w_q {w_start}..{w_end} exceeds {}",
                    w_q.len()
                ),
            })?;
        let rsb_off = checked_mul_exec(row, row_groups, "moe row_sb_off")?;
        let sb_base = checked_add_exec(exp_sb_base, rsb_off, "moe sb_base")?;
        *dst = dot_affine_bits_row(
            spec,
            w_row,
            (scales_u32, biases_u32, sb_base),
            act,
            row_groups,
        )?;
    }
    Ok(())
}

pub(super) fn dispatch_gather_qmv_affine_bits(
    spec_opt: Option<AffineBitsCpuSpec>,
    grid: Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let spec = require_spec(spec_opt, "gather_qmv_affine_bits")?;
    let p: QmvAffineBitsParams = extract_params(params)?;
    let out_feat = p.out_features as usize;
    let in_feat = p.in_features as usize;
    if out_feat == 0 || in_feat == 0 || grid.x == 0 || grid.y == 0 || grid.z == 0 {
        return Ok(());
    }
    let (row_words, row_groups) = row_words_and_groups(spec, in_feat)?;
    let in_x = read_f32_vec(get_binding(bindings, 0)?)?;
    let expert_indices = read_u32_vec(get_binding(bindings, 1)?)?;
    let w_q = read_u32_vec(get_binding(bindings, 2)?)?;
    let scales_u32 = read_u32_vec(get_binding(bindings, 3)?)?;
    let biases_u32 = read_u32_vec(get_binding(bindings, 4)?)?;
    let out_ref = get_binding(bindings, 5)?;

    let num_slots = (grid.y as usize).min(expert_indices.len());
    if num_slots == 0 {
        return Ok(());
    }
    let need_y = checked_mul_exec(num_slots, out_feat, "gather_qmv_affine_bits out_y")?;
    let x_slice = slice_prefix(&in_x, in_feat)?;
    let mut out_full = read_f32_vec(out_ref)?;
    let out_active = slice_prefix_mut(&mut out_full, need_y)?;

    for (slot, y_slot) in out_active.chunks_exact_mut(out_feat).enumerate() {
        match classify_moe_slot(slot, &expert_indices, &p) {
            SlotStatus::Active(rel_exp) => compute_expert_into(
                spec,
                &p,
                rel_exp,
                (&w_q, &scales_u32, &biases_u32),
                (row_words, row_groups),
                x_slice,
                y_slot,
            )?,
            SlotStatus::Zero => y_slot.fill(0.0_f32),
            SlotStatus::Skip => {}
        }
    }
    write_f32_slice(out_ref, slice_prefix(&out_full, need_y)?)
}

pub(super) fn dispatch_swiglu_down_affine_bits(
    spec_opt: Option<AffineBitsCpuSpec>,
    grid: Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let spec = require_spec(spec_opt, "swiglu_down_affine_bits")?;
    let p: QmvAffineBitsParams = extract_params(params)?;
    let out_feat = p.out_features as usize;
    let in_feat = p.in_features as usize;
    if out_feat == 0 || in_feat == 0 || grid.x == 0 || grid.y == 0 || grid.z == 0 {
        return Ok(());
    }
    let (row_words, row_groups) = row_words_and_groups(spec, in_feat)?;
    let in_gate = read_f32_vec(get_binding(bindings, 0)?)?;
    let in_up = read_f32_vec(get_binding(bindings, 1)?)?;
    let expert_indices = read_u32_vec(get_binding(bindings, 2)?)?;
    let w_q = read_u32_vec(get_binding(bindings, 3)?)?;
    let scales_u32 = read_u32_vec(get_binding(bindings, 4)?)?;
    let biases_u32 = read_u32_vec(get_binding(bindings, 5)?)?;
    let out_ref = get_binding(bindings, 6)?;

    let num_slots = (grid.y as usize).min(expert_indices.len());
    if num_slots == 0 {
        return Ok(());
    }
    let need_act = checked_mul_exec(num_slots, in_feat, "swiglu_down_affine_bits act")?;
    let need_y = checked_mul_exec(num_slots, out_feat, "swiglu_down_affine_bits out_y")?;
    let gate_all = slice_prefix(&in_gate, need_act)?;
    let up_all = slice_prefix(&in_up, need_act)?;
    let mut out_full = read_f32_vec(out_ref)?;
    let out_active = slice_prefix_mut(&mut out_full, need_y)?;
    let mut act_buf = vec![0.0_f32; in_feat];

    for (slot, y_slot) in out_active.chunks_exact_mut(out_feat).enumerate() {
        match classify_moe_slot(slot, &expert_indices, &p) {
            SlotStatus::Active(rel_exp) => {
                let act_start = checked_mul_exec(slot, in_feat, "swiglu_down act_start")?;
                let act_end = checked_add_exec(act_start, in_feat, "swiglu_down act_end")?;
                let g_slot = gate_all.get(act_start..act_end).ok_or_else(|| {
                    DeviceError::ExecutionFailed {
                        reason: "swiglu_down gate slot out of bounds".to_owned(),
                    }
                })?;
                let u_slot =
                    up_all
                        .get(act_start..act_end)
                        .ok_or_else(|| DeviceError::ExecutionFailed {
                            reason: "swiglu_down up slot out of bounds".to_owned(),
                        })?;
                for (dst, (&gv, &uv)) in act_buf.iter_mut().zip(g_slot.iter().zip(u_slot.iter())) {
                    *dst = clamped_swiglu_scalar(gv, uv, p.swiglu_limit);
                }
                compute_expert_into(
                    spec,
                    &p,
                    rel_exp,
                    (&w_q, &scales_u32, &biases_u32),
                    (row_words, row_groups),
                    &act_buf,
                    y_slot,
                )?;
            }
            SlotStatus::Zero => y_slot.fill(0.0_f32),
            SlotStatus::Skip => {}
        }
    }
    write_f32_slice(out_ref, slice_prefix(&out_full, need_y)?)
}
