/*! ---
name: rope_core
description: "Shared rotary frequency & pair rotation helper included by rope.tmpl.wgsl and rope_shift_inplace.tmpl.wgsl (L110.L.1)."
types:
  - Scalar = enum(f32, f16)
--- */

const ROPE_INV_HALF_PI: f32 = 6.366197466850e-01f;
const ROPE_HALF_PI_C1: f32 = 1.570312500000e+00f;
const ROPE_HALF_PI_C2: f32 = 4.837512969971e-04f;
const ROPE_HALF_PI_C3: f32 = 7.549789954896e-08f;
const ROPE_FREQ_HI_MASK: u32 = 0xfffff000u;

fn apply_rotary_pair_scalar(v0: Scalar, v1: Scalar, cos_val: Scalar, sin_val: Scalar) -> vec2<Scalar> {
    return vec2<Scalar>(
        v0 * cos_val - v1 * sin_val,
        v0 * sin_val + v1 * cos_val,
    );
}

fn eval_rope_inv_freq(theta_val: f32, pair_idx: u32, active_rotary: u32) -> f32 {
    let exponent = f32(2u * pair_idx) / f32(active_rotary);
    return 1.0f / pow(theta_val, exponent);
}

// Cody-Waite range-reduced sin/cos of `pos * freq`, returning `vec2<f32>(sin, cos)` with full f32 accuracy.
fn rope_sin_cos(freq: f32, pos: f32) -> vec2<f32> {
    let freq_hi = bitcast<f32>(bitcast<u32>(freq) & ROPE_FREQ_HI_MASK);
    let freq_lo = freq - freq_hi;
    let angle_hi = pos * freq_hi;
    let angle_lo = pos * freq_lo;
    let q_f32 = round((angle_hi + angle_lo) * ROPE_INV_HALF_PI);
    let q_int = i32(q_f32) & 3;
    let r = (((angle_hi - q_f32 * ROPE_HALF_PI_C1) + angle_lo) - q_f32 * ROPE_HALF_PI_C2) - q_f32 * ROPE_HALF_PI_C3;
    let r2 = r * r;
    let sin_r = r + r * r2 * (-1.6666667163e-01f + r2 * (8.3333337680e-03f + r2 * (-1.9841270114e-04f)));
    let cos_r = 1.0f + r2 * (-0.5f + r2 * (4.1666667908e-02f + r2 * (-1.3888889225e-03f + r2 * 2.4801587642e-05f)));
    if (q_int == 1) {
        return vec2<f32>(cos_r, -sin_r);
    }
    if (q_int == 2) {
        return vec2<f32>(-sin_r, -cos_r);
    }
    if (q_int == 3) {
        return vec2<f32>(-cos_r, sin_r);
    }
    return vec2<f32>(sin_r, cos_r);
}
