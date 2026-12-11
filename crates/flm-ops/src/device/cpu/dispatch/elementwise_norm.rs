//! CPU dispatch for elementwise activation and normalization kernels.

use gpu_compute::{buffer::BufferRef, error::DeviceError};

use super::common::{
    extract_params, get_binding, read_f32_vec, read_u32_vec, slice_prefix, slice_prefix_mut,
    write_f32_slice, write_u32_slice,
};
use crate::kernels::{
    elementwise::{
        ElementwiseParams, SwigluParams, add_cpu, gelu_erf_cpu, gelu_tanh_cpu, silu_cpu, swiglu_cpu,
    },
    kda::gate_head_cpu,
    norm::{
        NormGatedParams, NormParams, layernorm_cpu, rmsnorm_cpu, rmsnorm_gemma_cpu,
        rmsnorm_inplace_cpu,
    },
};

pub(super) fn dispatch_add(bindings: &[BufferRef<'_>], params: &[u8]) -> Result<(), DeviceError> {
    let p: ElementwiseParams = extract_params(params)?;
    let lhs_ref = get_binding(bindings, 0)?;
    let rhs_ref = get_binding(bindings, 1)?;
    let lhs = read_f32_vec(lhs_ref)?;
    let rhs = read_f32_vec(rhs_ref)?;
    let n = (p.num_elements as usize).min(lhs.len());
    let mut out = vec![0.0f32; n];
    add_cpu(slice_prefix(&lhs, n)?, slice_prefix(&rhs, n)?, &mut out);
    let out_ref = if bindings.len() > 2 {
        get_binding(bindings, 2)?
    } else {
        rhs_ref
    };
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_silu(bindings: &[BufferRef<'_>], params: &[u8]) -> Result<(), DeviceError> {
    let p: ElementwiseParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let out_ref = get_binding(bindings, 1)?;
    let in_a = read_f32_vec(in_ref)?;
    let n = (p.num_elements as usize).min(in_a.len());
    let in_slice = slice_prefix(&in_a, n)?;
    let mut out = vec![0.0f32; n];
    for (src, dst) in in_slice.iter().zip(out.iter_mut()) {
        *dst = silu_cpu(*src);
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_gelu_erf(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: ElementwiseParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let out_ref = get_binding(bindings, 1)?;
    let in_a = read_f32_vec(in_ref)?;
    let n = (p.num_elements as usize).min(in_a.len());
    let in_slice = slice_prefix(&in_a, n)?;
    let mut out = vec![0.0f32; n];
    for (src, dst) in in_slice.iter().zip(out.iter_mut()) {
        *dst = gelu_erf_cpu(*src);
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_gelu_tanh(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: ElementwiseParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let out_ref = get_binding(bindings, 1)?;
    let in_a = read_f32_vec(in_ref)?;
    let n = (p.num_elements as usize).min(in_a.len());
    let in_slice = slice_prefix(&in_a, n)?;
    let mut out = vec![0.0f32; n];
    for (src, dst) in in_slice.iter().zip(out.iter_mut()) {
        *dst = gelu_tanh_cpu(*src);
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_clip_nan_guard(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: ElementwiseParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let out_ref = get_binding(bindings, 1)?;
    let in_a = read_f32_vec(in_ref)?;
    let n = (p.num_elements as usize).min(in_a.len());
    let in_slice = slice_prefix(&in_a, n)?;
    let mut out = in_slice.to_vec();
    let mut fires = 0u32;
    for v in &mut out {
        if v.is_nan() {
            *v = 0.0;
            fires += 1;
        } else if p.alpha > 0.0 {
            if *v > p.alpha {
                *v = p.alpha;
                fires += 1;
            } else if *v < -p.alpha {
                *v = -p.alpha;
                fires += 1;
            }
        }
    }
    write_f32_slice(out_ref, &out)?;
    if bindings.len() > 2 {
        let counter_ref = get_binding(bindings, 2)?;
        let mut cur = read_u32_vec(counter_ref)?;
        if let Some(c) = cur.first_mut() {
            *c = c.saturating_add(fires);
        }
        write_u32_slice(counter_ref, &cur)?;
    }
    Ok(())
}

pub(super) fn dispatch_clip_nan_guard_inplace(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: ElementwiseParams = extract_params(params)?;
    let inout_ref = get_binding(bindings, 0)?;
    let mut inout = read_f32_vec(inout_ref)?;
    let n = (p.num_elements as usize).min(inout.len());
    let mut fires = 0u32;
    for v in slice_prefix_mut(&mut inout, n)? {
        if v.is_nan() {
            *v = 0.0;
            fires += 1;
        } else if p.alpha > 0.0 {
            if *v > p.alpha {
                *v = p.alpha;
                fires += 1;
            } else if *v < -p.alpha {
                *v = -p.alpha;
                fires += 1;
            }
        }
    }
    write_f32_slice(inout_ref, &inout)?;
    if bindings.len() > 1 {
        let counter_ref = get_binding(bindings, 1)?;
        let mut cur = read_u32_vec(counter_ref)?;
        if let Some(c) = cur.first_mut() {
            *c = c.saturating_add(fires);
        }
        write_u32_slice(counter_ref, &cur)?;
    }
    Ok(())
}

pub(super) fn dispatch_swiglu(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: SwigluParams = extract_params(params)?;
    let gate_ref = get_binding(bindings, 0)?;
    let up_ref = get_binding(bindings, 1)?;
    let out_ref = get_binding(bindings, 2)?;
    let gate = read_f32_vec(gate_ref)?;
    let up = read_f32_vec(up_ref)?;
    let n = p.num_elements as usize;
    let gate_slice = slice_prefix(&gate, n)?;
    let up_slice = slice_prefix(&up, n)?;
    if p.mode == 1 {
        let mut out = read_f32_vec(out_ref)?;
        let out_slice = slice_prefix_mut(&mut out, n)?;
        let dot: f32 = gate_slice
            .iter()
            .zip(up_slice.iter())
            .map(|(a, b)| a * b)
            .sum();
        let scale = 1.0 / (1.0 + (-dot).exp());
        for val in out_slice {
            *val *= scale;
        }
        return write_f32_slice(out_ref, &out);
    }
    let mut out = vec![0.0f32; n];
    if p.mode == 2 {
        for ((&g, &u), o) in gate_slice.iter().zip(up_slice.iter()).zip(out.iter_mut()) {
            *o = gelu_tanh_cpu(g) * u;
        }
    } else {
        swiglu_cpu(gate_slice, up_slice, &mut out);
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_rmsnorm(
    grid: gpu_compute::dispatch::Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: NormParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let weight_ref = get_binding(bindings, 1)?;
    let out_ref = get_binding(bindings, 2)?;
    let in_x = read_f32_vec(in_ref)?;
    let weight = read_f32_vec(weight_ref)?;
    let hidden_dim = p.hidden_dim as usize;
    let max_rows = (grid.x as usize)
        .saturating_mul(grid.y.max(1) as usize)
        .saturating_mul(grid.z.max(1) as usize);
    let weight_slice = slice_prefix(&weight, hidden_dim)?;
    let mut out = read_f32_vec(out_ref)?;
    for (x_chunk, out_chunk) in in_x
        .chunks_exact(hidden_dim)
        .zip(out.chunks_exact_mut(hidden_dim))
        .take(max_rows)
    {
        rmsnorm_cpu(x_chunk, weight_slice, p.eps, out_chunk);
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_rmsnorm_inplace(
    grid: gpu_compute::dispatch::Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: NormParams = extract_params(params)?;
    let inout_ref = get_binding(bindings, 0)?;
    let weight_ref = get_binding(bindings, 1)?;
    let mut inout_x = read_f32_vec(inout_ref)?;
    let weight = read_f32_vec(weight_ref)?;
    let hidden_dim = p.hidden_dim as usize;
    let max_rows = (grid.x as usize)
        .saturating_mul(grid.y.max(1) as usize)
        .saturating_mul(grid.z.max(1) as usize);
    let weight_slice = slice_prefix(&weight, hidden_dim)?;
    for x_chunk in inout_x.chunks_exact_mut(hidden_dim).take(max_rows) {
        rmsnorm_inplace_cpu(x_chunk, weight_slice, p.eps);
    }
    write_f32_slice(inout_ref, &inout_x)
}

pub(super) fn dispatch_fused_add_rmsnorm(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: NormParams = extract_params(params)?;
    let residual_ref = get_binding(bindings, 0)?;
    let delta_ref = get_binding(bindings, 1)?;
    let weight_ref = get_binding(bindings, 2)?;
    let out_ref = get_binding(bindings, 3)?;
    let mut residual = read_f32_vec(residual_ref)?;
    let delta = read_f32_vec(delta_ref)?;
    let weight = read_f32_vec(weight_ref)?;
    for (r, &d) in residual.iter_mut().zip(delta.iter()) {
        *r += d;
    }
    write_f32_slice(residual_ref, &residual)?;
    let hidden_dim = p.hidden_dim as usize;
    let weight_slice = slice_prefix(&weight, hidden_dim)?;
    let mut out = vec![0.0f32; residual.len()];
    for (x_chunk, out_chunk) in residual
        .chunks_exact(hidden_dim)
        .zip(out.chunks_exact_mut(hidden_dim))
    {
        rmsnorm_cpu(x_chunk, weight_slice, p.eps, out_chunk);
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_rmsnorm_gemma(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: NormParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let weight_ref = get_binding(bindings, 1)?;
    let out_ref = get_binding(bindings, 2)?;
    let in_x = read_f32_vec(in_ref)?;
    let weight = read_f32_vec(weight_ref)?;
    let hidden_dim = p.hidden_dim as usize;
    let weight_slice = slice_prefix(&weight, hidden_dim)?;
    let mut out = vec![0.0f32; in_x.len()];
    for (x_chunk, out_chunk) in in_x
        .chunks_exact(hidden_dim)
        .zip(out.chunks_exact_mut(hidden_dim))
    {
        rmsnorm_gemma_cpu(x_chunk, weight_slice, p.eps, out_chunk);
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_rmsnorm_gated(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: NormGatedParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let weight_ref = get_binding(bindings, 1)?;
    let gate_ref = get_binding(bindings, 2)?;
    let out_ref = get_binding(bindings, 3)?;
    let in_x = read_f32_vec(in_ref)?;
    let weight = read_f32_vec(weight_ref)?;
    let gate = read_f32_vec(gate_ref)?;
    let hidden_dim = p.hidden_dim as usize;
    let weight_slice = slice_prefix(&weight, hidden_dim)?;
    let mut out = vec![0.0f32; in_x.len()];
    for ((x_chunk, g_chunk), out_chunk) in in_x
        .chunks_exact(hidden_dim)
        .zip(gate.chunks_exact(hidden_dim))
        .zip(out.chunks_exact_mut(hidden_dim))
    {
        crate::kernels::norm::rmsnorm_gated_cpu_mode(
            x_chunk,
            weight_slice,
            g_chunk,
            p.eps,
            p.use_silu != 0,
            out_chunk,
        );
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_layernorm(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: NormParams = extract_params(params)?;
    let in_ref = get_binding(bindings, 0)?;
    let weight_ref = get_binding(bindings, 1)?;
    let bias_ref = get_binding(bindings, 2)?;
    let out_ref = get_binding(bindings, 3)?;
    let in_x = read_f32_vec(in_ref)?;
    let weight = read_f32_vec(weight_ref)?;
    let bias = read_f32_vec(bias_ref)?;
    let hidden_dim = p.hidden_dim as usize;
    let weight_slice = slice_prefix(&weight, hidden_dim)?;
    let bias_slice = slice_prefix(&bias, hidden_dim)?;
    let mut out = vec![0.0f32; in_x.len()];
    for (x_chunk, out_chunk) in in_x
        .chunks_exact(hidden_dim)
        .zip(out.chunks_exact_mut(hidden_dim))
    {
        layernorm_cpu(x_chunk, weight_slice, bias_slice, p.eps, out_chunk);
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_gate_head(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: ElementwiseParams = extract_params(params)?;
    let gate_ref = get_binding(bindings, 0)?;
    let out_ref = get_binding(bindings, 1)?;
    let gate = read_f32_vec(gate_ref)?;
    let mut out = read_f32_vec(out_ref)?;
    let n = (p.num_elements as usize).min(out.len());
    let out_slice = slice_prefix_mut(&mut out, n)?;
    let f32_to_usize = |v: f32| -> usize {
        if v < 1.0 || v.is_nan() {
            return 0;
        }
        let bits = v.to_bits();
        let exp = (bits >> 23) & 0xFF;
        if exp < 127 {
            return 0;
        }
        let mant = ((bits & 0x7F_FFFF) | 0x80_0000) as usize;
        if exp >= 158 {
            usize::MAX
        } else if exp >= 150 {
            mant << (exp - 150)
        } else {
            mant >> (150 - exp)
        }
    };
    if p.alpha < 0.0 {
        let offset = f32_to_usize(-p.alpha);
        if let Some(gate_sub) = gate.get(offset..) {
            gate_head_cpu(gate_sub, out_slice, 1);
        }
    } else {
        gate_head_cpu(&gate, out_slice, f32_to_usize(p.alpha));
    }
    write_f32_slice(out_ref, &out)
}

fn checked_mul_exec(lhs: usize, rhs: usize, label: &str) -> Result<usize, DeviceError> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| DeviceError::ExecutionFailed {
            reason: format!("{label} overflows usize ({lhs} * {rhs})"),
        })
}

pub(super) fn dispatch_norm_lowrank_gated(
    layout: crate::kernels::norm_lowrank_gated::LowRankGateWeightLayout,
    grid: gpu_compute::dispatch::Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    use crate::kernels::norm_lowrank_gated::{
        LowRankGateWeightLayout, LowRankGatedNormParams, rmsnorm_lowrank_gated_cpu_with_layout,
        unpack_lowrank_gate_bf16x2,
    };
    if grid.x == 0 || grid.y == 0 || grid.z == 0 {
        return Ok(());
    }
    let p: LowRankGatedNormParams = extract_params(params)?;
    let in_x = read_f32_vec(get_binding(bindings, 0)?)?;
    let weight = read_f32_vec(get_binding(bindings, 1)?)?;
    let up_ref = get_binding(bindings, 2)?;
    let down_ref = get_binding(bindings, 3)?;
    let out_ref = get_binding(bindings, 4)?;
    let dim = p.hidden_dim as usize;
    let rank = p.rank as usize;
    let num_tokens = grid.x as usize;
    let total = checked_mul_exec(num_tokens, dim, "norm_lowrank_gated total")?;
    let gate_elems = checked_mul_exec(rank, dim, "norm_lowrank_gated gate_elems")?;
    let (gate_up, gate_down, transposed) = match layout {
        LowRankGateWeightLayout::RowMajorF32 => {
            (read_f32_vec(up_ref)?, read_f32_vec(down_ref)?, false)
        }
        LowRankGateWeightLayout::TransposedF32 => {
            (read_f32_vec(up_ref)?, read_f32_vec(down_ref)?, true)
        }
        LowRankGateWeightLayout::TransposedBf16x2 => {
            if !dim.is_multiple_of(2) {
                return Err(DeviceError::ExecutionFailed {
                    reason: format!("TransposedBf16x2 requires even hidden_dim, got {dim}"),
                });
            }
            let half_elems = gate_elems.div_euclid(2);
            let up_words = read_u32_vec(up_ref)?;
            let down_words = read_u32_vec(down_ref)?;
            (
                unpack_lowrank_gate_bf16x2(slice_prefix(&up_words, half_elems)?),
                unpack_lowrank_gate_bf16x2(slice_prefix(&down_words, half_elems)?),
                true,
            )
        }
    };
    let in_slice = slice_prefix(&in_x, total)?;
    let w_slice = slice_prefix(&weight, dim)?;
    let up_slice = slice_prefix(&gate_up, gate_elems)?;
    let down_slice = slice_prefix(&gate_down, gate_elems)?;
    let mut out = vec![0.0_f32; total];
    for (x_tok, y_tok) in in_slice.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        rmsnorm_lowrank_gated_cpu_with_layout(
            x_tok, w_slice, up_slice, down_slice, p, transposed, y_tok,
        )
        .map_err(|err| DeviceError::ExecutionFailed {
            reason: err.to_string(),
        })?;
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_clamped_swiglu(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    use crate::kernels::norm_lowrank_gated::{ClampedSwigluParams, clamped_swiglu_cpu};
    let p: ClampedSwigluParams = extract_params(params)?;
    let n = p.num_elements as usize;
    let in_gate = read_f32_vec(get_binding(bindings, 0)?)?;
    let in_up = read_f32_vec(get_binding(bindings, 1)?)?;
    let out_ref = get_binding(bindings, 2)?;
    let mut out = vec![0.0_f32; n];
    clamped_swiglu_cpu(
        slice_prefix(&in_gate, n)?,
        slice_prefix(&in_up, n)?,
        p.limit,
        &mut out,
    )
    .map_err(|err| DeviceError::ExecutionFailed {
        reason: err.to_string(),
    })?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_clamp_gate_up(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    use crate::kernels::norm_lowrank_gated::{ClampedSwigluParams, clamp_gate_up_cpu};
    let p: ClampedSwigluParams = extract_params(params)?;
    let n = p.num_elements as usize;
    let in_gate = read_f32_vec(get_binding(bindings, 0)?)?;
    let in_up = read_f32_vec(get_binding(bindings, 1)?)?;
    let out_gate_ref = get_binding(bindings, 2)?;
    let out_up_ref = get_binding(bindings, 3)?;
    let mut out_gate = vec![0.0_f32; n];
    let mut out_up = vec![0.0_f32; n];
    clamp_gate_up_cpu(
        slice_prefix(&in_gate, n)?,
        slice_prefix(&in_up, n)?,
        p.limit,
        &mut out_gate,
        &mut out_up,
    )
    .map_err(|err| DeviceError::ExecutionFailed {
        reason: err.to_string(),
    })?;
    write_f32_slice(out_gate_ref, &out_gate)?;
    write_f32_slice(out_up_ref, &out_up)
}

pub(super) fn dispatch_mul_sigmoid(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    use crate::kernels::norm_lowrank_gated::{MulSigmoidParams, mul_sigmoid_cpu};
    let p: MulSigmoidParams = extract_params(params)?;
    let n = p.num_elements as usize;
    let in_x = read_f32_vec(get_binding(bindings, 0)?)?;
    let in_gate = read_f32_vec(get_binding(bindings, 1)?)?;
    let out_ref = get_binding(bindings, 2)?;
    let mut out = vec![0.0_f32; n];
    mul_sigmoid_cpu(
        slice_prefix(&in_x, n)?,
        slice_prefix(&in_gate, n)?,
        p.scale,
        &mut out,
    )
    .map_err(|err| DeviceError::ExecutionFailed {
        reason: err.to_string(),
    })?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_mhc_stream_mix(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    use crate::kernels::norm_lowrank_gated::{
        MHC_MAX_STREAMS, MhcMixMode, MhcStreamMixParams, mhc_coeff_len, mhc_pre_read_cpu,
        mhc_res_post_write_cpu,
    };
    let p: MhcStreamMixParams = extract_params(params)?;
    let dim = p.dim as usize;
    let n_streams = (p.num_streams as usize).min(MHC_MAX_STREAMS);
    if dim == 0 || n_streams == 0 {
        return Ok(());
    }
    let in_streams = read_f32_vec(get_binding(bindings, 0)?)?;
    let in_branch = read_f32_vec(get_binding(bindings, 1)?)?;
    let coeffs = read_f32_vec(get_binding(bindings, 2)?)?;
    let out_ref = get_binding(bindings, 3)?;
    let stream_elems = checked_mul_exec(n_streams, dim, "mhc_stream_mix stream_elems")?;
    let coeff_need = mhc_coeff_len(n_streams).ok_or_else(|| DeviceError::ExecutionFailed {
        reason: "mhc_stream_mix coeff length overflows usize".to_owned(),
    })?;
    let coeff_slice = slice_prefix(&coeffs, coeff_need)?;
    let streams_slice = slice_prefix(&in_streams, stream_elems)?;
    if p.mode == MhcMixMode::PreRead.as_u32() {
        let mut out = vec![0.0_f32; dim];
        let h_pre = slice_prefix(coeff_slice, n_streams)?;
        mhc_pre_read_cpu(streams_slice, h_pre, n_streams, dim, &mut out).map_err(|err| {
            DeviceError::ExecutionFailed {
                reason: err.to_string(),
            }
        })?;
        write_f32_slice(out_ref, &out)
    } else {
        let post_end = checked_mul_exec(n_streams, 2, "mhc_stream_mix post_end")?;
        let h_post =
            coeff_slice
                .get(n_streams..post_end)
                .ok_or_else(|| DeviceError::ExecutionFailed {
                    reason: "mhc_stream_mix h_post slice out of bounds".to_owned(),
                })?;
        let h_res =
            coeff_slice
                .get(post_end..coeff_need)
                .ok_or_else(|| DeviceError::ExecutionFailed {
                    reason: "mhc_stream_mix h_res slice out of bounds".to_owned(),
                })?;
        let mut out = vec![0.0_f32; stream_elems];
        mhc_res_post_write_cpu(
            streams_slice,
            slice_prefix(&in_branch, dim)?,
            h_post,
            h_res,
            n_streams,
            dim,
            &mut out,
        )
        .map_err(|err| DeviceError::ExecutionFailed {
            reason: err.to_string(),
        })?;
        write_f32_slice(out_ref, &out)
    }
}

pub(super) fn dispatch_oai_swiglu(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    use crate::kernels::norm_lowrank_gated::{OaiSwigluParams, oai_swiglu_cpu};
    let p: OaiSwigluParams = extract_params(params)?;
    let n = p.num_elements as usize;
    let in_gate = read_f32_vec(get_binding(bindings, 0)?)?;
    let in_up = read_f32_vec(get_binding(bindings, 1)?)?;
    let out_ref = get_binding(bindings, 2)?;
    let mut out = vec![0.0_f32; n];
    oai_swiglu_cpu(
        slice_prefix(&in_gate, n)?,
        slice_prefix(&in_up, n)?,
        p.alpha,
        p.limit,
        &mut out,
    )
    .map_err(|err| DeviceError::ExecutionFailed {
        reason: err.to_string(),
    })?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_add_routed_expert_bias(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    use crate::kernels::norm_lowrank_gated::{
        AddRoutedExpertBiasParams, add_routed_expert_bias_cpu,
    };
    let p: AddRoutedExpertBiasParams = extract_params(params)?;
    let bias_rows = read_f32_vec(get_binding(bindings, 0)?)?;
    let expert_indices = read_u32_vec(get_binding(bindings, 1)?)?;
    let inout_ref = get_binding(bindings, 2)?;
    let mut inout_y = read_f32_vec(inout_ref)?;
    add_routed_expert_bias_cpu(
        &bias_rows,
        &expert_indices,
        p.out_features as usize,
        p.top_k as usize,
        p.num_experts as usize,
        &mut inout_y,
    )
    .map_err(|err| DeviceError::ExecutionFailed {
        reason: err.to_string(),
    })?;
    write_f32_slice(inout_ref, &inout_y)
}
