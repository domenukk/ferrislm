/*! ---
name: qmv_packed_core
description: "Shared 1/2/4-row-per-cluster/warp single-token Q4 GEMV contraction core with bf16 packed_sb for qmv_packed and rmsnorm_qmv_packed."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SG16 = bool
  - REG_CACHE = bool
  - LORA = bool
--- */

const QP_ROW_LANES: u32 = WORKGROUP_SIZE >> 2u;

fn qp_reduce_row(val: f32) -> f32 {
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

fn qp_rows_per_unit(out_feat: u32) -> u32 {
    if (out_feat >= 4096u) {
        return 4u;
    }
    if (out_feat >= 896u) {
        return 2u;
    }
    return 1u;
}

fn qp_row_word(row_u32: u32, row_sb: u32, w_idx: u32, g: u32, act: Act8, x_sum: Scalar) -> f32 {
    let sb = packed_sb[row_sb + g];
    let scale = bitcast<f32>(sb << 16u);
    let bias = bitcast<f32>(sb & 0xFFFF0000u);
    return scale * f32(q4_word_q_dot(w_q[row_u32 + w_idx], act)) + bias * f32(x_sum);
}

fn qp_load_w4(base: u32) -> vec4<u32> {
    return vec4<u32>(
        w_q[base],
        w_q[base + 1u],
        w_q[base + 2u],
        w_q[base + 3u],
    );
}

//!if !SG16
/// SG32 nibble unpack + FP32 contraction: unpacks 8 LSB-first nibbles as `vec4<Scalar>` (native
/// half4 on `Scalar = f16`) and accumulates dot products + activation sums strictly in `f32` so
/// large hidden states never hit IEEE-754 binary16's `65504` ceiling while keeping error `< 1e-4`.
fn qp_word_q_dot_f32(packed: u32, x: Act8) -> f32 {
    let q_lo = vec4<Scalar>(
        Scalar(packed & 0xFu),
        Scalar((packed >> 4u) & 0xFu),
        Scalar((packed >> 8u) & 0xFu),
        Scalar((packed >> 12u) & 0xFu),
    );
    let q_hi = vec4<Scalar>(
        Scalar((packed >> 16u) & 0xFu),
        Scalar((packed >> 20u) & 0xFu),
        Scalar((packed >> 24u) & 0xFu),
        Scalar((packed >> 28u) & 0xFu),
    );
    return dot(vec4<f32>(q_lo), vec4<f32>(x.lo)) + dot(vec4<f32>(q_hi), vec4<f32>(x.hi));
}

fn qp_x_sum_f32(x: Act8) -> f32 {
    let s = vec4<f32>(x.lo) + vec4<f32>(x.hi);
    return (s.x + s.y) + (s.z + s.w);
}

fn qp_dot_w4(w4: vec4<u32>, a0: Act8, a1: Act8, a2: Act8, a3: Act8) -> f32 {
    return (qp_word_q_dot_f32(w4.x, a0) + qp_word_q_dot_f32(w4.y, a1))
        + (qp_word_q_dot_f32(w4.z, a2) + qp_word_q_dot_f32(w4.w, a3));
}

fn qp_row_w4(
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
    let sb = unpack_bf16x2_f32(packed_sb[row_sb + g]);
    let w4 = qp_load_w4(row_u32 + w_base);
    return fma(sb.x, qp_dot_w4(w4, a0, a1, a2, a3), sb.y * x_sum4);
}
//!endif

fn qp_store_out(row: u32, val: f32, accumulate: bool) {
//!if LORA
    let final_val = lora_epilogue(row, val);
//!else
    let final_val = val;
//!endif
    if (accumulate) {
        out_y[row] = Scalar(f32(out_y[row]) + final_val);
    } else {
        out_y[row] = Scalar(final_val);
    }
}

fn execute_qmv_packed(wid: vec3<u32>, lid: vec3<u32>) {
    let wg_linear = wid.x + wid.y * 65535u;
    let tid = lid.x;
    let unit_id = tid / QP_ROW_LANES;
    let lane = tid & (QP_ROW_LANES - 1u);
    let in_feat = params.in_features;
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let accumulate = (params.out_features & 0x80000000u) != 0u;

    let num_groups = in_feat >> 6u;
    let u32_per_row = in_feat >> 3u;

    let rows_per_unit = qp_rows_per_unit(out_feat);
    let row0 = (wg_linear * 4u + unit_id) * rows_per_unit;
    let valid0 = row0 < out_feat;
    let valid1 = (rows_per_unit >= 2u) && ((row0 + 1u) < out_feat);
    let valid2 = (rows_per_unit == 4u) && ((row0 + 2u) < out_feat);
    let valid3 = (rows_per_unit == 4u) && ((row0 + 3u) < out_feat);

    var acc0 = 0.0f;
    var acc1 = 0.0f;
    var acc2 = 0.0f;
    var acc3 = 0.0f;

//!if SG16
    // ARM Mali Valhall (SG16, 16-lane warps, 64-byte cache line = 16 u32s, 32-reg full-occupancy
    // cliff): keep strictly ONE Act8 (8 regs) live at a time and walk consecutive u32 words across
    // the 16 lanes so every warp issues 1 coalesced 64-byte load with zero register spill (L188.K).
    let active_words = num_groups << 3u;
    if (valid0) {
        let row0_u32 = row0 * u32_per_row;
        let row0_sb = row0 * num_groups;
        for (var w_idx = lane; w_idx < active_words; w_idx += QP_ROW_LANES) {
            let g = w_idx >> 3u;
            let act = qp_load_act8(w_idx << 1u);
            let x_sum = q4_x_sum(act);
            acc0 += qp_row_word(row0_u32, row0_sb, w_idx, g, act, x_sum);
            if (valid1) {
                acc1 += qp_row_word(row0_u32 + u32_per_row, row0_sb + num_groups, w_idx, g, act, x_sum);
            }
            if (valid2) {
                acc2 += qp_row_word(row0_u32 + 2u * u32_per_row, row0_sb + 2u * num_groups, w_idx, g, act, x_sum);
            }
            if (valid3) {
                acc3 += qp_row_word(row0_u32 + 3u * u32_per_row, row0_sb + 3u * num_groups, w_idx, g, act, x_sum);
            }
        }
    }
//!else
    let total_v4 = num_groups << 1u;
//!if REG_CACHE
    // For in_features <= 1024 on 32-lane units, total_v4 <= 32 == QP_ROW_LANES: each lane owns
    // one 4-word (32-weight) chunk, keeping activations + x_sum4 in registers across 1/2/4 rows
    // (including large lm_head projections) with 128-bit coalesced weight loads and 4x hoisted sb.
    if (valid0 && lane < total_v4) {
        let g = lane >> 1u;
        let w_base = lane << 2u;
        let v_base = w_base << 1u;
        let a0 = qp_load_act8(v_base);
        let a1 = qp_load_act8(v_base + 2u);
        let a2 = qp_load_act8(v_base + 4u);
        let a3 = qp_load_act8(v_base + 6u);
        let x_sum4 = (qp_x_sum_f32(a0) + qp_x_sum_f32(a1))
            + (qp_x_sum_f32(a2) + qp_x_sum_f32(a3));

        let row0_u32 = row0 * u32_per_row;
        let row0_sb = row0 * num_groups;
        acc0 = qp_row_w4(row0_u32, row0_sb, w_base, g, a0, a1, a2, a3, x_sum4);
        if (valid1) {
            acc1 = qp_row_w4(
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
            acc2 = qp_row_w4(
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
            acc3 = qp_row_w4(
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
//!else
    if (valid0) {
        let row0_u32 = row0 * u32_per_row;
        let row0_sb = row0 * num_groups;
        if (num_groups >= QP_ROW_LANES) {
            // Hoist packed_sb fetch + bf16x2 bitcast once per full 8-word (gs = 64) group across
            // two 128-bit vec4<u32> halves, keeping activation registers bounded at 4 Act8s.
            for (var g = lane; g < num_groups; g += QP_ROW_LANES) {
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
                let a0 = qp_load_act8(v_lo);
                let a1 = qp_load_act8(v_lo + 2u);
                let a2 = qp_load_act8(v_lo + 4u);
                let a3 = qp_load_act8(v_lo + 6u);
                let x_lo = (qp_x_sum_f32(a0) + qp_x_sum_f32(a1))
                    + (qp_x_sum_f32(a2) + qp_x_sum_f32(a3));
                var q0 = qp_dot_w4(qp_load_w4(row0_u32 + w_lo), a0, a1, a2, a3);
                var q1 = 0.0f;
                var q2 = 0.0f;
                var q3 = 0.0f;
                if (valid1) {
                    q1 = qp_dot_w4(qp_load_w4(row0_u32 + u32_per_row + w_lo), a0, a1, a2, a3);
                }
                if (valid2) {
                    q2 = qp_dot_w4(qp_load_w4(row0_u32 + 2u * u32_per_row + w_lo), a0, a1, a2, a3);
                }
                if (valid3) {
                    q3 = qp_dot_w4(qp_load_w4(row0_u32 + 3u * u32_per_row + w_lo), a0, a1, a2, a3);
                }

                let w_hi = w_lo + 4u;
                let v_hi = w_hi << 1u;
                let a4 = qp_load_act8(v_hi);
                let a5 = qp_load_act8(v_hi + 2u);
                let a6 = qp_load_act8(v_hi + 4u);
                let a7 = qp_load_act8(v_hi + 6u);
                let x_hi = (qp_x_sum_f32(a4) + qp_x_sum_f32(a5))
                    + (qp_x_sum_f32(a6) + qp_x_sum_f32(a7));
                let x_sum8 = x_lo + x_hi;
                q0 += qp_dot_w4(qp_load_w4(row0_u32 + w_hi), a4, a5, a6, a7);
                acc0 = fma(s0, q0, fma(b0, x_sum8, acc0));
                if (valid1) {
                    q1 += qp_dot_w4(qp_load_w4(row0_u32 + u32_per_row + w_hi), a4, a5, a6, a7);
                    acc1 = fma(s1, q1, fma(b1, x_sum8, acc1));
                }
                if (valid2) {
                    q2 += qp_dot_w4(qp_load_w4(row0_u32 + 2u * u32_per_row + w_hi), a4, a5, a6, a7);
                    acc2 = fma(s2, q2, fma(b2, x_sum8, acc2));
                }
                if (valid3) {
                    q3 += qp_dot_w4(qp_load_w4(row0_u32 + 3u * u32_per_row + w_hi), a4, a5, a6, a7);
                    acc3 = fma(s3, q3, fma(b3, x_sum8, acc3));
                }
            }
        } else {
            for (var v4_idx = lane; v4_idx < total_v4; v4_idx += QP_ROW_LANES) {
                let g = v4_idx >> 1u;
                let w_base = v4_idx << 2u;
                let v_base = w_base << 1u;
                let a0 = qp_load_act8(v_base);
                let a1 = qp_load_act8(v_base + 2u);
                let a2 = qp_load_act8(v_base + 4u);
                let a3 = qp_load_act8(v_base + 6u);
                let x_sum4 = (qp_x_sum_f32(a0) + qp_x_sum_f32(a1))
                    + (qp_x_sum_f32(a2) + qp_x_sum_f32(a3));
                acc0 += qp_row_w4(row0_u32, row0_sb, w_base, g, a0, a1, a2, a3, x_sum4);
                if (valid1) {
                    acc1 += qp_row_w4(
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
                    acc2 += qp_row_w4(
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
                    acc3 += qp_row_w4(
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
//!endif

    acc0 = qp_reduce_row(acc0);
    acc1 = qp_reduce_row(acc1);
    acc2 = qp_reduce_row(acc2);
    acc3 = qp_reduce_row(acc3);

    if (lane == 0u) {
        if (valid0) {
            qp_store_out(row0, acc0, accumulate);
        }
        if (valid1) {
            qp_store_out(row0 + 1u, acc1, accumulate);
        }
        if (valid2) {
            qp_store_out(row0 + 2u, acc2, accumulate);
        }
        if (valid3) {
            qp_store_out(row0 + 3u, acc3, accumulate);
        }
    }
}
