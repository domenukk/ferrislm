//! CPU reference dispatch for fused single-token GQA Q/K `RMSNorm` + table `RoPE` + `F32`/`Bf16`
//! KV-cache write (`gqa_qkv_prep_f32`).

use gpu_compute::{buffer::BufferRef, error::DeviceError};

use super::common::{
    extract_params, get_binding, read_f32_vec, read_u32_vec, write_f32_slice, write_u32_slice,
};

const FLAG_HAS_Q_NORM: u32 = 1 << 0;
const FLAG_HAS_K_NORM: u32 = 1 << 1;
const FLAG_IS_NEOX: u32 = 1 << 2;
const FLAG_IS_BF16: u32 = 1 << 3;

const ROPE_INV_HALF_PI: f32 = 6.366_197_5e-1_f32;
const ROPE_HALF_PI_C1: f32 = 1.570_312_5_f32;
const ROPE_HALF_PI_C2: f32 = 4.837_513e-4_f32;
const ROPE_HALF_PI_C3: f32 = 7.549_79e-8_f32;
const ROPE_FREQ_HI_MASK: u32 = 0xffff_f000_u32;
const SIN_C3: f32 = -1.666_666_7e-1_f32;
const SIN_C5: f32 = 8.333_334e-3_f32;
const SIN_C7: f32 = -1.984_127e-4_f32;
const COS_C2: f32 = -0.5_f32;
const COS_C4: f32 = 4.166_666_8e-2_f32;
const COS_C6: f32 = -1.388_888_9e-3_f32;
const COS_C8: f32 = 2.480_158_8e-5_f32;
const TWO_POW_16_F32: f32 = 65_536.0_f32;
const QUADRANT_TOL: f32 = 0.25_f32;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PrepParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos: u32,
    k_cache_offset: u32,
    v_cache_offset: u32,
    flags: u32,
    q_eps: f32,
    k_eps: f32,
    attn_scaling: f32,
    pad: u32,
}

fn u32_to_f32_lossy(val: u32) -> f32 {
    let hi = match u16::try_from(val >> 16).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u16::MAX,
    };
    let lo = match u16::try_from(val & 0xFFFF).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u16::MAX,
    };
    f32::from(hi).mul_add(TWO_POW_16_F32, f32::from(lo))
}

fn rope_sin_cos(freq: f32, pos: f32) -> (f32, f32) {
    let freq_hi = f32::from_bits(freq.to_bits() & ROPE_FREQ_HI_MASK);
    let freq_lo = freq - freq_hi;
    let angle_hi = pos * freq_hi;
    let angle_lo = pos * freq_lo;
    let q_f32 = ((angle_hi + angle_lo) * ROPE_INV_HALF_PI).round();
    let q_mod4 = q_f32.rem_euclid(4.0_f32);
    let r = (((angle_hi - q_f32 * ROPE_HALF_PI_C1) + angle_lo) - q_f32 * ROPE_HALF_PI_C2)
        - q_f32 * ROPE_HALF_PI_C3;
    let r2 = r * r;
    let sin_r = r + r * r2 * (SIN_C3 + r2 * (SIN_C5 + r2 * SIN_C7));
    let cos_r = 1.0_f32 + r2 * (COS_C2 + r2 * (COS_C4 + r2 * (COS_C6 + r2 * COS_C8)));
    if (q_mod4 - 1.0_f32).abs() < QUADRANT_TOL {
        (cos_r, -sin_r)
    } else if (q_mod4 - 2.0_f32).abs() < QUADRANT_TOL {
        (-sin_r, -cos_r)
    } else if (q_mod4 - 3.0_f32).abs() < QUADRANT_TOL {
        (-cos_r, sin_r)
    } else {
        (sin_r, cos_r)
    }
}

fn pack_f32_pair_to_bf16_u32(a: f32, b: f32) -> u32 {
    let lo = u32::from(half::bf16::from_f32(a).to_bits());
    let hi = u32::from(half::bf16::from_f32(b).to_bits());
    lo | (hi << 16)
}

fn resolve_indirect_params(
    mut p: PrepParams,
    step_words: &[u32],
) -> Result<PrepParams, DeviceError> {
    let cur_pos = *step_words.first().ok_or_else(|| DeviceError::Backend {
        message: "gqa_qkv_prep_f32: step_words buffer is empty".to_owned(),
    })?;
    let kv_dim = p.num_kv_heads.saturating_mul(p.head_dim);
    let wpt = if (p.flags & FLAG_IS_BF16) != 0 {
        kv_dim >> 1
    } else {
        kv_dim
    };
    let half_words = p.v_cache_offset.saturating_sub(p.k_cache_offset);
    let Some(cap_tokens) = half_words.checked_div(wpt).filter(|&c| c > 0) else {
        p.pos = cur_pos;
        return Ok(p);
    };
    let slot0 = p.pos % cap_tokens;
    let cur_slot = cur_pos % cap_tokens;
    let key_base = p.k_cache_offset.saturating_sub(slot0.saturating_mul(wpt));
    let val_base = p.v_cache_offset.saturating_sub(slot0.saturating_mul(wpt));
    p.pos = cur_pos;
    p.k_cache_offset = key_base.saturating_add(cur_slot.saturating_mul(wpt));
    p.v_cache_offset = val_base.saturating_add(cur_slot.saturating_mul(wpt));
    Ok(p)
}

fn apply_head_rmsnorm(head: &mut [f32], norm_w: &[f32], eps: f32) {
    let Ok(head_len_u16) = u16::try_from(head.len()) else {
        return;
    };
    if head_len_u16 == 0 {
        return;
    }
    let sq_sum: f32 = head.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0_f32 / (sq_sum / f32::from(head_len_u16) + eps).sqrt();
    for (val, &nw) in head.iter_mut().zip(norm_w.iter()) {
        *val = *val * inv_rms * nw;
    }
}

fn apply_head_rope(
    head: &mut [f32],
    inv_freq: &[f32],
    rotary_dim: usize,
    is_neox: bool,
    pos_f32: f32,
    attn_scaling: f32,
) {
    let head_dim = head.len();
    let clamped_rotary = head_dim.min(rotary_dim);
    let half_rotary = clamped_rotary >> 1;
    let rope_start = if is_neox {
        0
    } else {
        head_dim.saturating_sub(clamped_rotary)
    };
    for (pair_idx, &freq) in inv_freq.iter().enumerate().take(half_rotary) {
        let (idx0, idx1) = if is_neox {
            (rope_start + pair_idx, rope_start + half_rotary + pair_idx)
        } else {
            (
                rope_start + (pair_idx << 1),
                rope_start + (pair_idx << 1) + 1,
            )
        };
        if let (Some(&x0), Some(&x1)) = (head.get(idx0), head.get(idx1)) {
            let (sin_r, cos_r) = rope_sin_cos(freq, pos_f32);
            let cos_val = cos_r * attn_scaling;
            let sin_val = sin_r * attn_scaling;
            if let Some(dst0) = head.get_mut(idx0) {
                *dst0 = x0 * cos_val - x1 * sin_val;
            }
            if let Some(dst1) = head.get_mut(idx1) {
                *dst1 = x0 * sin_val + x1 * cos_val;
            }
        }
    }
}

fn write_kv_slice_into_cache(
    kv_cache: &mut [u32],
    cache_offset: usize,
    values: &[f32],
    is_bf16: bool,
) {
    if is_bf16 {
        let half_len = values.len() >> 1;
        for pair_idx in 0..half_len {
            if let (Some(&a), Some(&b), Some(dst)) = (
                values.get(pair_idx << 1),
                values.get((pair_idx << 1) + 1),
                kv_cache.get_mut(cache_offset + pair_idx),
            ) {
                *dst = pack_f32_pair_to_bf16_u32(a, b);
            }
        }
    } else {
        for (idx, &val) in values.iter().enumerate() {
            if let Some(dst) = kv_cache.get_mut(cache_offset + idx) {
                *dst = val.to_bits();
            }
        }
    }
}

pub(super) fn dispatch_gqa_qkv_prep_f32(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let raw_params: PrepParams = extract_params(params)?;
    let p = if let Some(step_ref) = bindings.get(7) {
        let step_words = read_u32_vec(step_ref)?;
        resolve_indirect_params(raw_params, &step_words)?
    } else {
        raw_params
    };

    let query_ref = get_binding(bindings, 0)?;
    let mut query_buf = read_f32_vec(query_ref)?;
    let mut key_buf = read_f32_vec(get_binding(bindings, 1)?)?;
    let val_buf = read_f32_vec(get_binding(bindings, 2)?)?;
    let query_norm_weights = read_f32_vec(get_binding(bindings, 3)?)?;
    let key_norm_weights = read_f32_vec(get_binding(bindings, 4)?)?;
    let inv_freq = read_f32_vec(get_binding(bindings, 5)?)?;
    let kv_ref = get_binding(bindings, 6)?;
    let mut kv_cache = read_u32_vec(kv_ref)?;

    let head_dim = p.head_dim as usize;
    crate::kernels::attention_gqa::validate_gqa_qkv_prep_head_dim(head_dim).map_err(|err| {
        DeviceError::ExecutionFailed {
            reason: err.to_string(),
        }
    })?;
    let rotary_dim = p.rotary_dim as usize;
    let normalize_queries = (p.flags & FLAG_HAS_Q_NORM) != 0;
    let normalize_keys = (p.flags & FLAG_HAS_K_NORM) != 0;
    let is_neox = (p.flags & FLAG_IS_NEOX) != 0;
    let is_bf16 = (p.flags & FLAG_IS_BF16) != 0;
    let pos_f32 = u32_to_f32_lossy(p.pos);

    for head_idx in 0..(p.num_heads as usize) {
        let start = head_idx.saturating_mul(head_dim);
        if let Some(head) = query_buf.get_mut(start..start.saturating_add(head_dim)) {
            if normalize_queries {
                apply_head_rmsnorm(head, &query_norm_weights, p.q_eps);
            }
            apply_head_rope(
                head,
                &inv_freq,
                rotary_dim,
                is_neox,
                pos_f32,
                p.attn_scaling,
            );
        }
    }

    let kv_dim = (p.num_kv_heads as usize).saturating_mul(head_dim);
    for kv_head_idx in 0..(p.num_kv_heads as usize) {
        let start = kv_head_idx.saturating_mul(head_dim);
        if let Some(head) = key_buf.get_mut(start..start.saturating_add(head_dim)) {
            if normalize_keys {
                apply_head_rmsnorm(head, &key_norm_weights, p.k_eps);
            }
            apply_head_rope(
                head,
                &inv_freq,
                rotary_dim,
                is_neox,
                pos_f32,
                p.attn_scaling,
            );
        }
    }

    if let Some(active_keys) = key_buf.get(..kv_dim) {
        write_kv_slice_into_cache(
            &mut kv_cache,
            p.k_cache_offset as usize,
            active_keys,
            is_bf16,
        );
    }
    if let Some(active_vals) = val_buf.get(..kv_dim) {
        write_kv_slice_into_cache(
            &mut kv_cache,
            p.v_cache_offset as usize,
            active_vals,
            is_bf16,
        );
    }

    write_f32_slice(query_ref, &query_buf)?;
    write_u32_slice(kv_ref, &kv_cache)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use gpu_compute::{CommandStream, ComputeDevice, Dispatch, TypedBuffer};

    use super::{FLAG_HAS_K_NORM, FLAG_HAS_Q_NORM, FLAG_IS_NEOX, PrepParams};
    use crate::{CpuDevice, kernels::attention_gqa::compile_gqa_qkv_prep_indirect_kernel};

    #[test]
    fn cpu_device_executes_indirect_gqa_qkv_prep_f32() {
        let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
        let kernel = compile_gqa_qkv_prep_indirect_kernel(dev.as_ref()).expect("compile qkv prep");
        let q_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &[1.0, 2.0, 3.0, 4.0])
            .expect("alloc q_buf");
        let k_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &[0.5, -0.5, 1.5, -1.5])
            .expect("alloc k_buf");
        let v_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &[7.0, 8.0, 9.0, 10.0])
            .expect("alloc v_buf");
        let q_norm = TypedBuffer::<f32>::storage_from(dev.as_ref(), &[1.0, 1.0, 1.0, 1.0])
            .expect("alloc q_norm");
        let k_norm = TypedBuffer::<f32>::storage_from(dev.as_ref(), &[1.0, 1.0, 1.0, 1.0])
            .expect("alloc k_norm");
        let inv_freq =
            TypedBuffer::<f32>::storage_from(dev.as_ref(), &[1.0, 0.1]).expect("alloc inv_freq");
        let kv_cache = TypedBuffer::<u32>::storage(dev.as_ref(), 16).expect("alloc kv_cache");
        let step_words =
            TypedBuffer::<u32>::storage_from(dev.as_ref(), &[1, 2, 0, 0]).expect("alloc step");

        let params = PrepParams {
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 4,
            rotary_dim: 4,
            pos: 0,
            k_cache_offset: 0,
            v_cache_offset: 8,
            flags: FLAG_HAS_Q_NORM | FLAG_HAS_K_NORM | FLAG_IS_NEOX,
            q_eps: 1e-6,
            k_eps: 1e-6,
            attn_scaling: 1.0,
            pad: 0,
        };
        let mut cmd = CommandStream::recording(Arc::clone(&dev)).expect("record stream");
        cmd.dispatch_with(
            kernel.as_ref(),
            Dispatch::linear(3),
            &[
                &q_buf,
                &k_buf,
                &v_buf,
                &q_norm,
                &k_norm,
                &inv_freq,
                &kv_cache,
                &step_words,
            ],
            bytemuck::bytes_of(&params),
        )
        .expect("dispatch indirect gqa_qkv_prep_f32");
        cmd.submit_and_wait()
            .expect("submit indirect gqa_qkv_prep_f32");

        let mut q_out = [0.0_f32; 4];
        q_buf.read_into(&mut q_out).expect("read q_out");
        assert!(q_out.iter().all(|x| x.is_finite()));
        assert!(
            q_out
                .iter()
                .zip([1.0_f32, 2.0, 3.0, 4.0])
                .any(|(&a, b)| (a - b).abs() > 1e-3)
        );

        let mut kv_words = [0_u32; 16];
        kv_cache.read_into(&mut kv_words).expect("read kv_cache");
        // step_words[0] == 1 advances slot 0 -> slot 1 (`wpt = 4`), so V lands at `8 + 4 = 12..16`.
        let expected_v_bits = [
            7.0_f32.to_bits(),
            8.0_f32.to_bits(),
            9.0_f32.to_bits(),
            10.0_f32.to_bits(),
        ];
        assert_eq!(&kv_words[12..16], &expected_v_bits);
    }
}
