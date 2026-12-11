//! Multimodal `M-RoPE` (3D) and `IMROPE` (4D, `YaRN`) kernels and CPU references.

use flm_common::{Error, Result};
use gpu_compute::{dispatch::Dispatch, kernel::ComputeKernel};

use super::{MROPE_ROTARY_DIM, ROPE_THETA, RopeLayout, RopeParams, compute_inv_freq_standard};
use crate::tensor::GpuTensor;

/// Exact CPU reference for interleaved `M-RoPE` 3D coordinate rotation on a tensor slice.
pub fn mrope_interleaved_cpu(
    x: &mut [f32],
    total_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    mrope_positions: &[[u32; 3]],
    mrope_section: [u32; 3],
) {
    mrope_cpu_with_freqs(
        x,
        (total_tokens, num_heads, head_dim),
        RopeLayout::Interleaved,
        mrope_positions,
        mrope_section,
        None,
    );
}

/// Exact CPU reference for `NeoX` `M-RoPE` 3D coordinate rotation on a tensor slice.
pub fn mrope_neox_cpu(
    x: &mut [f32],
    total_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    mrope_positions: &[[u32; 3]],
    mrope_section: [u32; 3],
) {
    mrope_cpu_with_freqs(
        x,
        (total_tokens, num_heads, head_dim),
        RopeLayout::NeoX,
        mrope_positions,
        mrope_section,
        None,
    );
}

const ROPE_THETA_F32: f32 = 6_000_000.0;

#[inline]
fn u32_to_f32(v: u32) -> f32 {
    let hi = match u16::try_from(v.div_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(v.rem_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) * 65_536.0 + f32::from(lo)
}

/// Exact CPU reference for parameterized `M-RoPE` rotation supporting both layouts.
///
/// # Panics
///
/// Panics if `x.len != total_tokens * num_heads * head_dim`, `mrope_positions.len != total_tokens`,
/// or `head_dim < MROPE_ROTARY_DIM`.
pub fn mrope_cpu_with_freqs(
    x: &mut [f32],
    (total_tokens, num_heads, head_dim): (usize, usize, usize),
    layout: RopeLayout,
    mrope_positions: &[[u32; 3]],
    mrope_section: [u32; 3],
    custom_inv_freq: Option<&[f32]>,
) {
    assert_eq!(x.len(), total_tokens * num_heads * head_dim);
    assert_eq!(mrope_positions.len(), total_tokens);
    assert!(head_dim >= MROPE_ROTARY_DIM);

    let default_freqs = if custom_inv_freq.is_none() {
        compute_inv_freq_standard(MROPE_ROTARY_DIM, ROPE_THETA)
    } else {
        Vec::new()
    };
    let freqs = custom_inv_freq.unwrap_or(&default_freqs);
    let half_d = MROPE_ROTARY_DIM.div_euclid(2);
    let mut sin_tab = [0.0f32; MROPE_ROTARY_DIM.div_euclid(2)];
    let mut cos_tab = [1.0f32; MROPE_ROTARY_DIM.div_euclid(2)];

    let s0 = mrope_section[0] as usize;
    let s1 = mrope_section[1] as usize;

    for (tok_slice, &[pos_t_u32, pos_h_u32, pos_w_u32]) in x
        .chunks_exact_mut(num_heads * head_dim)
        .zip(mrope_positions.iter())
    {
        let pos_t = u32_to_f32(pos_t_u32);
        let pos_h = u32_to_f32(pos_h_u32);
        let pos_w = u32_to_f32(pos_w_u32);

        for (i, ((s_out, c_out), &freq)) in
            sin_tab.iter_mut().zip(&mut cos_tab).zip(freqs).enumerate()
        {
            let pos = if i >= s0 + s1 {
                pos_w
            } else if i >= s0 {
                pos_h
            } else {
                pos_t
            };
            let (s, c) = (pos * freq).sin_cos();
            *s_out = s;
            *c_out = c;
        }

        for head_slice in tok_slice.chunks_exact_mut(head_dim) {
            match layout {
                RopeLayout::Interleaved => {
                    let Some(rope_slice) =
                        head_slice.get_mut(head_dim - MROPE_ROTARY_DIM..head_dim)
                    else {
                        continue;
                    };
                    let (chunks8, rem8) = rope_slice.as_chunks_mut::<8>();
                    let (sin4, sin_rem) = sin_tab.as_chunks::<4>();
                    let (cos4, cos_rem) = cos_tab.as_chunks::<4>();
                    for ((pair4, &[s0, s1, s2, s3]), &[c0, c1, c2, c3]) in
                        chunks8.iter_mut().zip(sin4).zip(cos4)
                    {
                        let [v0, v1, v2, v3, v4, v5, v6, v7] = *pair4;
                        pair4[0] = v0 * c0 - v1 * s0;
                        pair4[1] = v0 * s0 + v1 * c0;
                        pair4[2] = v2 * c1 - v3 * s1;
                        pair4[3] = v2 * s1 + v3 * c1;
                        pair4[4] = v4 * c2 - v5 * s2;
                        pair4[5] = v4 * s2 + v5 * c2;
                        pair4[6] = v6 * c3 - v7 * s3;
                        pair4[7] = v6 * s3 + v7 * c3;
                    }
                    let (rem_pairs, _) = rem8.as_chunks_mut::<2>();
                    for ((pair, &s), &c) in rem_pairs.iter_mut().zip(sin_rem).zip(cos_rem) {
                        let [ve, vo] = *pair;
                        pair[0] = ve * c - vo * s;
                        pair[1] = ve * s + vo * c;
                    }
                }
                RopeLayout::NeoX => {
                    let Some(rope_slice) = head_slice.get_mut(..MROPE_ROTARY_DIM) else {
                        continue;
                    };
                    let (x1_slice, x2_slice) = rope_slice.split_at_mut(half_d);
                    let (x1_chunks8, x1_rem) = x1_slice.as_chunks_mut::<8>();
                    let (x2_chunks8, x2_rem) = x2_slice.as_chunks_mut::<8>();
                    let (sin8, sin_rem) = sin_tab.as_chunks::<8>();
                    let (cos8, cos_rem) = cos_tab.as_chunks::<8>();
                    for (((x1, x2), &s), &c) in
                        x1_chunks8.iter_mut().zip(x2_chunks8).zip(sin8).zip(cos8)
                    {
                        let [a0, a1, a2, a3, a4, a5, a6, a7] = *x1;
                        let [b0, b1, b2, b3, b4, b5, b6, b7] = *x2;
                        x1[0] = a0 * c[0] - b0 * s[0];
                        x1[1] = a1 * c[1] - b1 * s[1];
                        x1[2] = a2 * c[2] - b2 * s[2];
                        x1[3] = a3 * c[3] - b3 * s[3];
                        x1[4] = a4 * c[4] - b4 * s[4];
                        x1[5] = a5 * c[5] - b5 * s[5];
                        x1[6] = a6 * c[6] - b6 * s[6];
                        x1[7] = a7 * c[7] - b7 * s[7];

                        x2[0] = a0 * s[0] + b0 * c[0];
                        x2[1] = a1 * s[1] + b1 * c[1];
                        x2[2] = a2 * s[2] + b2 * c[2];
                        x2[3] = a3 * s[3] + b3 * c[3];
                        x2[4] = a4 * s[4] + b4 * c[4];
                        x2[5] = a5 * s[5] + b5 * c[5];
                        x2[6] = a6 * s[6] + b6 * c[6];
                        x2[7] = a7 * s[7] + b7 * c[7];
                    }
                    for (((v1, v2), &s), &c) in
                        x1_rem.iter_mut().zip(x2_rem).zip(sin_rem).zip(cos_rem)
                    {
                        let a = *v1;
                        let b = *v2;
                        *v1 = a * c - b * s;
                        *v2 = a * s + b * c;
                    }
                }
            }
        }
    }
}

/// Dispatch `M-RoPE` interleaved partial rotary kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or dimensions overflow `u32`.
pub fn mrope_interleaved_gpu(
    kernel: &dyn ComputeKernel,
    in_out: &GpuTensor,
    mrope_positions: &GpuTensor,
    total_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    mrope_section: [u32; 3],
) -> Result<()> {
    let params = RopeParams::mrope(
        u32::try_from(total_tokens)
            .map_err(|e| Error::Compute(format!("total_tokens overflow: {e}")))?,
        u32::try_from(num_heads).map_err(|e| Error::Compute(format!("num_heads overflow: {e}")))?,
        u32::try_from(head_dim).map_err(|e| Error::Compute(format!("head_dim overflow: {e}")))?,
        0,
        0.0,
        mrope_section,
    );

    let grid = Dispatch::new(params.total_tokens, params.num_heads, 1);
    crate::kernels::dispatch_kernel_sync(
        in_out.device().as_ref(),
        kernel,
        grid,
        &[in_out, mrope_positions],
        &params,
    )
}

/// Dispatch `M-RoPE` `NeoX` (half-split) partial rotary kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or dimensions overflow `u32`.
pub fn mrope_neox_gpu(
    kernel: &dyn ComputeKernel,
    in_out: &GpuTensor,
    mrope_positions: &GpuTensor,
    total_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    mrope_section: [u32; 3],
) -> Result<()> {
    let params = RopeParams::mrope(
        u32::try_from(total_tokens)
            .map_err(|e| Error::Compute(format!("total_tokens overflow: {e}")))?,
        u32::try_from(num_heads).map_err(|e| Error::Compute(format!("num_heads overflow: {e}")))?,
        u32::try_from(head_dim).map_err(|e| Error::Compute(format!("head_dim overflow: {e}")))?,
        0,
        0.0,
        mrope_section,
    );

    let grid = Dispatch::new(params.total_tokens, params.num_heads, 1);
    crate::kernels::dispatch_kernel_sync(
        in_out.device().as_ref(),
        kernel,
        grid,
        &[in_out, mrope_positions],
        &params,
    )
}

/// Uploads `x` and `mrope_positions` (`[[u32; 3]]`) to `device`, dispatches `mrope_interleaved_gpu`,
/// and writes the rotated activations back into `x`.
///
/// # Errors
/// Returns [`Error`] if dimensions do not match, buffer allocation fails, or GPU dispatch/readback fails.
pub fn mrope_interleaved_gpu_slice(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    kernel: &dyn ComputeKernel,
    x: &mut [f32],
    (total_tokens, num_heads, head_dim): (usize, usize, usize),
    mrope_positions: &[[u32; 3]],
    mrope_section: [u32; 3],
) -> Result<()> {
    if total_tokens == 0 {
        return Ok(());
    }
    let in_out = GpuTensor::from_f32(
        std::sync::Arc::clone(device),
        flm_common::Shape::new(&[total_tokens, num_heads, head_dim])?,
        x,
    )?;
    let pos_flat: &[u32] = bytemuck::cast_slice(mrope_positions);
    let pos_tensor = GpuTensor::from_u32(
        std::sync::Arc::clone(device),
        flm_common::Shape::new(&[total_tokens, 3])?,
        pos_flat,
    )?;
    mrope_interleaved_gpu(
        kernel,
        &in_out,
        &pos_tensor,
        total_tokens,
        num_heads,
        head_dim,
        mrope_section,
    )?;
    let readback = in_out.read_f32()?;
    x.copy_from_slice(&readback);
    Ok(())
}

/// Uploads `x` and `mrope_positions` (`[[u32; 3]]`) to `device`, dispatches `mrope_neox_gpu`,
/// and writes the rotated activations back into `x`.
///
/// # Errors
/// Returns [`Error`] if dimensions do not match, buffer allocation fails, or GPU dispatch/readback fails.
pub fn mrope_neox_gpu_slice(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    kernel: &dyn ComputeKernel,
    x: &mut [f32],
    (total_tokens, num_heads, head_dim): (usize, usize, usize),
    mrope_positions: &[[u32; 3]],
    mrope_section: [u32; 3],
) -> Result<()> {
    if total_tokens == 0 {
        return Ok(());
    }
    let in_out = GpuTensor::from_f32(
        std::sync::Arc::clone(device),
        flm_common::Shape::new(&[total_tokens, num_heads, head_dim])?,
        x,
    )?;
    let pos_flat: &[u32] = bytemuck::cast_slice(mrope_positions);
    let pos_tensor = GpuTensor::from_u32(
        std::sync::Arc::clone(device),
        flm_common::Shape::new(&[total_tokens, 3])?,
        pos_flat,
    )?;
    mrope_neox_gpu(
        kernel,
        &in_out,
        &pos_tensor,
        total_tokens,
        num_heads,
        head_dim,
        mrope_section,
    )?;
    let readback = in_out.read_f32()?;
    x.copy_from_slice(&readback);
    Ok(())
}

/// Exact port of `llama.cpp` `rope_funcs.glsl:17-35` piece-wise linear `corr_dims` ramp (`L110.M.1`).
#[must_use]
pub fn rope_yarn_ramp_cpu(low: f32, high: f32, pair_idx: u32) -> f32 {
    let pair_f = u32_to_f32(pair_idx);
    let y = (pair_f - low) / (high - low).max(0.001);
    1.0 - y.clamp(0.0, 1.0)
}

/// Exact port of `llama.cpp` `rope_funcs.glsl:17-35` `YaRN` frequency scaling + `mscale` (`L110.M.1`).
#[must_use]
pub fn compute_yarn_freq_and_mscale_cpu(
    base_freq: f32,
    pair_idx: u32,
    params: &RopeParams,
) -> (f32, f32) {
    let f_scale = if params.freq_scale > 0.0 {
        params.freq_scale
    } else {
        1.0
    };
    let eff_freq = if params.ext_factor > 0.0 {
        let ramp_mix =
            rope_yarn_ramp_cpu(params.corr_dim_0, params.corr_dim_1, pair_idx) * params.ext_factor;
        (base_freq * f_scale) * (1.0 - ramp_mix) + base_freq * ramp_mix
    } else {
        base_freq * f_scale
    };
    let a_factor = if params.attn_factor > 0.0 {
        params.attn_factor
    } else {
        1.0
    };
    let mscale = if params.freq_scale > 0.0 && (params.freq_scale - 1.0).abs() > f32::EPSILON {
        a_factor * (1.0 + 0.1 * (1.0 / params.freq_scale).ln())
    } else {
        a_factor
    };
    (eff_freq, mscale)
}

/// Exact port of `llama.cpp` `rope_funcs.glsl:142-170` 4D `MROPE` / `IMROPE` (`sector % 3`) coordinate selector (`L110.M.1`).
#[must_use]
pub fn select_mrope_pos_cpu(pair_idx: u32, pos_4d: [u32; 4], params: &RopeParams) -> f32 {
    let [s0, s1, s2, s3] = params.mrope_sections_4d();
    let (pos_t, pos_h, pos_w, pos_e) = (
        u32_to_f32(pos_4d[0]),
        u32_to_f32(pos_4d[1]),
        u32_to_f32(pos_4d[2]),
        u32_to_f32(pos_4d[3]),
    );

    if params.is_imrope != 0 {
        let rem = pair_idx % 3;
        if rem == 1 && pair_idx < 3 * s1 {
            return pos_h;
        }
        if rem == 2 && pair_idx < 3 * s2 {
            return pos_w;
        }
        if rem == 0 && pair_idx < 3 * s0 {
            return pos_t;
        }
        if s3 > 0 && pair_idx >= s0 + s1 + s2 {
            return pos_e;
        }
        return pos_t;
    }

    if s3 > 0 && pair_idx >= s0 + s1 + s2 {
        pos_e
    } else if pair_idx >= s0 + s1 {
        pos_w
    } else if pair_idx >= s0 {
        pos_h
    } else {
        pos_t
    }
}

/// Exact CPU reference for 4D `IMROPE` (`sector % 3`) + `YaRN` `mscale` and `corr_dims` ramp (`L110.M.1`).
///
/// # Panics
///
/// Panics if `x.len()` or `mrope_positions_flat.len()` does not match `params`.
pub fn imrope_yarn_cpu(
    x: &mut [f32],
    layout: RopeLayout,
    params: &RopeParams,
    mrope_positions_flat: &[u32],
    custom_inv_freq: Option<&[f32]>,
) {
    let total_tokens = params.total_tokens as usize;
    let num_heads = params.num_heads as usize;
    let head_dim = params.head_dim as usize;
    let stride = if params.pos_stride >= 3 {
        params.pos_stride as usize
    } else {
        3
    };
    assert_eq!(x.len(), total_tokens * num_heads * head_dim);
    assert!(mrope_positions_flat.len() >= total_tokens * stride);
    assert!(head_dim >= MROPE_ROTARY_DIM);

    let theta_f32 = if params.theta > 0.0 {
        params.theta
    } else {
        ROPE_THETA_F32
    };
    let half_d = MROPE_ROTARY_DIM.div_euclid(2);
    let rotary_dim_f32 = f32::from(match u16::try_from(MROPE_ROTARY_DIM).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 128,
    });
    let default_freqs: Vec<f32> = if custom_inv_freq.is_none() {
        (0..half_d)
            .map(|pair_idx| {
                let two_pair_f32 = f32::from(match u16::try_from(2 * pair_idx).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                });
                let exponent = two_pair_f32 / rotary_dim_f32;
                1.0_f32 / theta_f32.powf(exponent)
            })
            .collect()
    } else {
        Vec::new()
    };
    let freqs = custom_inv_freq.unwrap_or(&default_freqs);

    for (tok_idx, tok_slice) in x.chunks_exact_mut(num_heads * head_dim).enumerate() {
        let base = tok_idx * stride;
        let pos_4d = [
            match mrope_positions_flat.get(base) {
                Some(&val) => val,
                None => 0,
            },
            match mrope_positions_flat.get(base + 1) {
                Some(&val) => val,
                None => 0,
            },
            match mrope_positions_flat.get(base + 2) {
                Some(&val) => val,
                None => 0,
            },
            if stride >= 4 {
                match mrope_positions_flat.get(base + 3) {
                    Some(&val) => val,
                    None => 0,
                }
            } else {
                0
            },
        ];

        for head_slice in tok_slice.chunks_exact_mut(head_dim) {
            for (pair_idx, &base_freq) in freqs.iter().take(half_d).enumerate() {
                let Ok(pair_u32) = u32::try_from(pair_idx) else {
                    continue;
                };
                let pos = select_mrope_pos_cpu(pair_u32, pos_4d, params);
                let (eff_freq, mscale) =
                    compute_yarn_freq_and_mscale_cpu(base_freq, pair_u32, params);
                let angle = pos * eff_freq;
                let cos_val = angle.cos() * mscale;
                let sin_val = angle.sin() * mscale;

                let (idx0, idx1) = match layout {
                    RopeLayout::Interleaved => {
                        let rope_start = head_dim - MROPE_ROTARY_DIM;
                        let idx_even = rope_start + 2 * pair_idx;
                        (idx_even, idx_even + 1)
                    }
                    RopeLayout::NeoX => (pair_idx, half_d + pair_idx),
                };
                let v0 = head_slice.get(idx0).copied().unwrap_or(0.0);
                let v1 = head_slice.get(idx1).copied().unwrap_or(0.0);
                if let Some(slot0) = head_slice.get_mut(idx0) {
                    *slot0 = v0 * cos_val - v1 * sin_val;
                }
                if let Some(slot1) = head_slice.get_mut(idx1) {
                    *slot1 = v0 * sin_val + v1 * cos_val;
                }
            }
        }
    }
}

/// Dispatch 4D `IMROPE` (`sector % 3`) + `YaRN` `mscale` kernel on GPU (`L110.M.1`).
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails.
pub fn imrope_yarn_gpu(
    kernel: &dyn ComputeKernel,
    in_out: &GpuTensor,
    mrope_positions: &GpuTensor,
    params: &RopeParams,
) -> Result<()> {
    let grid = Dispatch::new(params.total_tokens, params.num_heads, 1);
    crate::kernels::dispatch_kernel_sync(
        in_out.device().as_ref(),
        kernel,
        grid,
        &[in_out, mrope_positions],
        params,
    )
}
