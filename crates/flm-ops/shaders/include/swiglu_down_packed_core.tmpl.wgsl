/*! ---
name: swiglu_down_packed_core
description: "Shared 1/2/4-row-per-cluster/warp SwiGLU / GeGLU + 4-bit down-projection contraction core with 128-bit vec4<u32> weight loads, hoisted bf16 packed_sb, and optional residual accumulate + Trap T1 clip guard."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SG16 = bool
  - USE_GEGLU = bool := false
  - CLAMP_SWIGLU = bool := false
--- */

//!if CLAMP_SWIGLU
//!include "./swiglu_clamp.tmpl.wgsl"
//!endif

const SDP_ROW_LANES: u32 = WORKGROUP_SIZE >> 2u;
const SDP_TANH_CLAMP: f32 = 10.0;

fn sdp_gate_act4(v: vec4<Scalar>) -> vec4<f32> {
    let vf = vec4<f32>(f32(v.x), f32(v.y), f32(v.z), f32(v.w));
//!if USE_GEGLU
    let inner = vec4<f32>(SQRT_2_OVER_PI) * (vf + vec4<f32>(GELU_TANH_COEFF) * vf * vf * vf);
    let cx = clamp(inner, vec4<f32>(-SDP_TANH_CLAMP), vec4<f32>(SDP_TANH_CLAMP));
    return vf / (vec4<f32>(1.0) + exp(vec4<f32>(-2.0) * cx));
//!else
    return vf / (vec4<f32>(1.0) + exp(-vf));
//!endif
}

fn sdp_act8(v_idx: u32) -> Act8 {
    let g0 = gate[v_idx];
    let u0 = up[v_idx];
    let g1 = gate[v_idx + 1u];
    let u1 = up[v_idx + 1u];
//!if CLAMP_SWIGLU
    let lim = params.swiglu_limit;
    let lo_f = clamped_swiglu_eval_vec4(
        vec4<f32>(f32(g0.x), f32(g0.y), f32(g0.z), f32(g0.w)),
        vec4<f32>(f32(u0.x), f32(u0.y), f32(u0.z), f32(u0.w)),
        lim,
    );
    let hi_f = clamped_swiglu_eval_vec4(
        vec4<f32>(f32(g1.x), f32(g1.y), f32(g1.z), f32(g1.w)),
        vec4<f32>(f32(u1.x), f32(u1.y), f32(u1.z), f32(u1.w)),
        lim,
    );
//!else
    let lo_f = sdp_gate_act4(g0) * vec4<f32>(f32(u0.x), f32(u0.y), f32(u0.z), f32(u0.w));
    let hi_f = sdp_gate_act4(g1) * vec4<f32>(f32(u1.x), f32(u1.y), f32(u1.z), f32(u1.w));
//!endif
    return Act8(
        vec4<Scalar>(Scalar(lo_f.x), Scalar(lo_f.y), Scalar(lo_f.z), Scalar(lo_f.w)),
        vec4<Scalar>(Scalar(hi_f.x), Scalar(hi_f.y), Scalar(hi_f.z), Scalar(hi_f.w)),
    );
}

fn sdp_reduce_row(val: f32) -> f32 {
    var s = val;
//!if !SG16
    // 32-lane butterfly works identically on Wave32 (sg_size == 32) and Wave64 (sg_size == 64),
    // keeping each 32-lane row cluster isolated on variable-width AMD RDNA / Adreno wgpu pipelines.
    s += subgroupShuffleXor(s, 16u);
//!endif
    s += subgroupShuffleXor(s, 8u);
    s += subgroupShuffleXor(s, 4u);
    s += subgroupShuffleXor(s, 2u);
    s += subgroupShuffleXor(s, 1u);
    return s;
}

fn sdp_row_word(row_u32: u32, row_sb: u32, w_idx: u32, g: u32, act: Act8, x_sum: Scalar) -> f32 {
    let sb = packed_sb[row_sb + g];
    let scale = bitcast<f32>(sb << 16u);
    let bias = bitcast<f32>(sb & 0xFFFF0000u);
    return scale * f32(q4_word_q_dot(w_q[row_u32 + w_idx], act)) + bias * f32(x_sum);
}

fn sdp_load_w4(base: u32) -> vec4<u32> {
    return vec4<u32>(
        w_q[base],
        w_q[base + 1u],
        w_q[base + 2u],
        w_q[base + 3u],
    );
}

fn sdp_dot_w4(w4: vec4<u32>, a0: Act8, a1: Act8, a2: Act8, a3: Act8) -> f32 {
    return (f32(q4_word_q_dot(w4.x, a0)) + f32(q4_word_q_dot(w4.y, a1)))
        + (f32(q4_word_q_dot(w4.z, a2)) + f32(q4_word_q_dot(w4.w, a3)));
}

fn sdp_row_w4(
    row_u32: u32,
    row_sb: u32,
    w_base: u32,
    g: u32,
    a0: Act8,
    a1: Act8,
    a2: Act8,
    a3: Act8,
    x_sum4: f32,
) -> f32 {
    let sb = packed_sb[row_sb + g];
    let scale = bitcast<f32>(sb << 16u);
    let bias = bitcast<f32>(sb & 0xFFFF0000u);
    let w4 = sdp_load_w4(row_u32 + w_base);
    return scale * sdp_dot_w4(w4, a0, a1, a2, a3) + bias * x_sum4;
}

fn sdp_write_row(row: u32, acc: f32) {
    let has_clip = (params.flags & 1u) != 0u;
    let accumulate = (params.flags & 2u) != 0u;
    var y = acc;
    if (accumulate) {
        y = f32(out_y[row]) + acc;
    }
    if (has_clip) {
        let a = params.clip_alpha;
        let is_bad = (y != y) || ((y - y) != 0.0);
        let exceeds = is_bad || (abs(y) > a);
        if (exceeds) {
            atomicAdd(&fire_counter, 1u);
        }
        y = select(clamp(y, -a, a), 0.0, is_bad);
    }
    out_y[row] = Scalar(y);
}

fn execute_swiglu_down_packed(lid: vec3<u32>, wid: vec3<u32>, nwg: vec3<u32>) {
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let in_feat = params.in_features;
    var rows_per_unit = 1u;
    if (out_feat >= 1024u && in_feat >= 512u) {
        rows_per_unit = 4u;
    } else if (out_feat > 768u) {
        rows_per_unit = 2u;
    }
    let tid = lid.x;
    let unit_id = tid / SDP_ROW_LANES;
    let lane = tid & (SDP_ROW_LANES - 1u);
    let wg_linear = wid.x + wid.y * nwg.x;
    let row0 = (wg_linear * 4u + unit_id) * rows_per_unit;

    let valid0 = row0 < out_feat;
    let valid1 = (rows_per_unit >= 2u) && (row0 + 1u < out_feat);
    let valid2 = (rows_per_unit == 4u) && (row0 + 2u < out_feat);
    let valid3 = (rows_per_unit == 4u) && (row0 + 3u < out_feat);

    let u32_per_row = in_feat >> 3u;
    let num_groups = in_feat >> 6u;
    let row0_u32 = row0 * u32_per_row;
    let row0_sb = row0 * num_groups;

    var acc0 = 0.0f;
    var acc1 = 0.0f;
    var acc2 = 0.0f;
    var acc3 = 0.0f;

//!if SG16
    // ARM Mali Valhall (SG16, 16-lane warps, 64-byte cache line = 16 u32s, 32-reg full-occupancy
    // cliff): keep strictly ONE Act8 (8 regs) live at a time so Valhall never spills.
    let active_words = num_groups << 3u;
    if (valid0) {
        for (var w_idx = lane; w_idx < active_words; w_idx += SDP_ROW_LANES) {
            let g = w_idx >> 3u;
            let act = sdp_act8(w_idx << 1u);
            let x_sum = q4_x_sum(act);
            acc0 += sdp_row_word(row0_u32, row0_sb, w_idx, g, act, x_sum);
            if (valid1) {
                acc1 += sdp_row_word(
                    row0_u32 + u32_per_row,
                    row0_sb + num_groups,
                    w_idx,
                    g,
                    act,
                    x_sum,
                );
            }
            if (valid2) {
                acc2 += sdp_row_word(
                    row0_u32 + 2u * u32_per_row,
                    row0_sb + 2u * num_groups,
                    w_idx,
                    g,
                    act,
                    x_sum,
                );
            }
            if (valid3) {
                acc3 += sdp_row_word(
                    row0_u32 + 3u * u32_per_row,
                    row0_sb + 3u * num_groups,
                    w_idx,
                    g,
                    act,
                    x_sum,
                );
            }
        }
    }
//!else
    let total_v4 = num_groups << 1u;
    if (valid0) {
        if (num_groups >= SDP_ROW_LANES) {
            // Hoist packed_sb fetch + bf16x2 bitcast once per full 8-word (gs = 64) group across
            // two 128-bit vec4<u32> halves, keeping activation registers bounded at 4 Act8s.
            for (var g = lane; g < num_groups; g += SDP_ROW_LANES) {
                let sb0 = packed_sb[row0_sb + g];
                let s0 = bitcast<f32>(sb0 << 16u);
                let b0 = bitcast<f32>(sb0 & 0xFFFF0000u);
                var s1 = 0.0f;
                var b1 = 0.0f;
                if (valid1) {
                    let sb1 = packed_sb[row0_sb + num_groups + g];
                    s1 = bitcast<f32>(sb1 << 16u);
                    b1 = bitcast<f32>(sb1 & 0xFFFF0000u);
                }
                var s2 = 0.0f;
                var b2 = 0.0f;
                if (valid2) {
                    let sb2 = packed_sb[row0_sb + 2u * num_groups + g];
                    s2 = bitcast<f32>(sb2 << 16u);
                    b2 = bitcast<f32>(sb2 & 0xFFFF0000u);
                }
                var s3 = 0.0f;
                var b3 = 0.0f;
                if (valid3) {
                    let sb3 = packed_sb[row0_sb + 3u * num_groups + g];
                    s3 = bitcast<f32>(sb3 << 16u);
                    b3 = bitcast<f32>(sb3 & 0xFFFF0000u);
                }

                let w_lo = g << 3u;
                let v_lo = w_lo << 1u;
                let a0 = sdp_act8(v_lo);
                let a1 = sdp_act8(v_lo + 2u);
                let a2 = sdp_act8(v_lo + 4u);
                let a3 = sdp_act8(v_lo + 6u);
                let x_lo = (f32(q4_x_sum(a0)) + f32(q4_x_sum(a1)))
                    + (f32(q4_x_sum(a2)) + f32(q4_x_sum(a3)));
                var q0 = sdp_dot_w4(sdp_load_w4(row0_u32 + w_lo), a0, a1, a2, a3);
                var q1 = 0.0f;
                var q2 = 0.0f;
                var q3 = 0.0f;
                if (valid1) {
                    q1 = sdp_dot_w4(sdp_load_w4(row0_u32 + u32_per_row + w_lo), a0, a1, a2, a3);
                }
                if (valid2) {
                    q2 = sdp_dot_w4(sdp_load_w4(row0_u32 + 2u * u32_per_row + w_lo), a0, a1, a2, a3);
                }
                if (valid3) {
                    q3 = sdp_dot_w4(sdp_load_w4(row0_u32 + 3u * u32_per_row + w_lo), a0, a1, a2, a3);
                }

                let w_hi = w_lo + 4u;
                let v_hi = w_hi << 1u;
                let a4 = sdp_act8(v_hi);
                let a5 = sdp_act8(v_hi + 2u);
                let a6 = sdp_act8(v_hi + 4u);
                let a7 = sdp_act8(v_hi + 6u);
                let x_hi = (f32(q4_x_sum(a4)) + f32(q4_x_sum(a5)))
                    + (f32(q4_x_sum(a6)) + f32(q4_x_sum(a7)));
                let x_sum8 = x_lo + x_hi;
                q0 += sdp_dot_w4(sdp_load_w4(row0_u32 + w_hi), a4, a5, a6, a7);
                acc0 += s0 * q0 + b0 * x_sum8;
                if (valid1) {
                    q1 += sdp_dot_w4(sdp_load_w4(row0_u32 + u32_per_row + w_hi), a4, a5, a6, a7);
                    acc1 += s1 * q1 + b1 * x_sum8;
                }
                if (valid2) {
                    q2 += sdp_dot_w4(sdp_load_w4(row0_u32 + 2u * u32_per_row + w_hi), a4, a5, a6, a7);
                    acc2 += s2 * q2 + b2 * x_sum8;
                }
                if (valid3) {
                    q3 += sdp_dot_w4(sdp_load_w4(row0_u32 + 3u * u32_per_row + w_hi), a4, a5, a6, a7);
                    acc3 += s3 * q3 + b3 * x_sum8;
                }
            }
        } else {
            for (var v4_idx = lane; v4_idx < total_v4; v4_idx += SDP_ROW_LANES) {
                let g = v4_idx >> 1u;
                let w_base = v4_idx << 2u;
                let v_base = w_base << 1u;
                let a0 = sdp_act8(v_base);
                let a1 = sdp_act8(v_base + 2u);
                let a2 = sdp_act8(v_base + 4u);
                let a3 = sdp_act8(v_base + 6u);
                let x_sum4 = (f32(q4_x_sum(a0)) + f32(q4_x_sum(a1)))
                    + (f32(q4_x_sum(a2)) + f32(q4_x_sum(a3)));
                acc0 += sdp_row_w4(row0_u32, row0_sb, w_base, g, a0, a1, a2, a3, x_sum4);
                if (valid1) {
                    acc1 += sdp_row_w4(
                        row0_u32 + u32_per_row,
                        row0_sb + num_groups,
                        w_base,
                        g,
                        a0,
                        a1,
                        a2,
                        a3,
                        x_sum4,
                    );
                }
                if (valid2) {
                    acc2 += sdp_row_w4(
                        row0_u32 + 2u * u32_per_row,
                        row0_sb + 2u * num_groups,
                        w_base,
                        g,
                        a0,
                        a1,
                        a2,
                        a3,
                        x_sum4,
                    );
                }
                if (valid3) {
                    acc3 += sdp_row_w4(
                        row0_u32 + 3u * u32_per_row,
                        row0_sb + 3u * num_groups,
                        w_base,
                        g,
                        a0,
                        a1,
                        a2,
                        a3,
                        x_sum4,
                    );
                }
            }
        }
    }
//!endif

    let sum0 = sdp_reduce_row(acc0);
    let sum1 = sdp_reduce_row(acc1);
    let sum2 = sdp_reduce_row(acc2);
    let sum3 = sdp_reduce_row(acc3);

    if (lane == 0u) {
        if (valid0) {
            sdp_write_row(row0, sum0);
        }
        if (valid1) {
            sdp_write_row(row0 + 1u, sum1);
        }
        if (valid2) {
            sdp_write_row(row0 + 2u, sum2);
        }
        if (valid3) {
            sdp_write_row(row0 + 3u, sum3);
        }
    }
}
