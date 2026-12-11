/*! ---
name: kda_recurrent_256
description: "Shared 256-lane (8-warp sg32 / 16-cluster sg16) KDA recurrent delta rule + gated RMSNorm tail for head_dim == 128."
types:
  - Scalar = enum(f32, f16)
params:
  - FROM_SHARED = bool
--- */

fn kda_sum16_f32(v: f32, sg_width: u32) -> f32 {
    if (sg_width == 16u) {
        return subgroupAdd(v);
    }
    var s = v;
    s += subgroupShuffleXor(s, 8u);
    s += subgroupShuffleXor(s, 4u);
    s += subgroupShuffleXor(s, 2u);
    s += subgroupShuffleXor(s, 1u);
    return s;
}

fn load_state_f32x4(cell: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(state_s[cell]),
        f32(state_s[cell + 1u]),
        f32(state_s[cell + 2u]),
        f32(state_s[cell + 3u]),
    );
}

fn store_state_f32x4(cell: u32, val: vec4<f32>) {
    state_s[cell] = Scalar(val.x);
    state_s[cell + 1u] = Scalar(val.y);
    state_s[cell + 2u] = Scalar(val.z);
    state_s[cell + 3u] = Scalar(val.w);
}

fn execute_kda_recurrent_256(
    head: u32,
    active_head: bool,
    tid: u32,
    sg_lane: u32,
    sg_width: u32,
    force_sg16: bool,
    o_norm_eps: f32,
    use_silu_gate: bool,
//!if FROM_SHARED
    g_base: u32,
//!endif
) {
    let warp = tid >> 5u;
    let base_idx = head * 128u;
    let use_sg32 = (sg_width == 32u) && !force_sg16;
    let use_sg16 = (sg_width == 16u)
        || (force_sg16 && sg_width >= 16u && (sg_width & 15u) == 0u);

    if (use_sg32) {
        let col = sg_lane * 4u;
//!if FROM_SHARED
        let d4 = vec4<f32>(sh_decay[col], sh_decay[col + 1u], sh_decay[col + 2u], sh_decay[col + 3u]);
        let k4 = vec4<f32>(sh_k[col], sh_k[col + 1u], sh_k[col + 2u], sh_k[col + 3u]);
        let q4 = vec4<f32>(sh_q[col], sh_q[col + 1u], sh_q[col + 2u], sh_q[col + 3u]);
        let beta_head = sh_beta;
//!else
        var d4 = vec4<f32>(0.0f);
        var k4 = vec4<f32>(0.0f);
        var q4 = vec4<f32>(0.0f);
        var beta_head = 0.0f;
        if (active_head) {
            let base_col = base_idx + col;
            d4 = vec4<f32>(
                f32(decay[base_col]),
                f32(decay[base_col + 1u]),
                f32(decay[base_col + 2u]),
                f32(decay[base_col + 3u]),
            );
            k4 = vec4<f32>(
                f32(in_k[base_col]),
                f32(in_k[base_col + 1u]),
                f32(in_k[base_col + 2u]),
                f32(in_k[base_col + 3u]),
            );
            q4 = vec4<f32>(
                f32(in_q[base_col]),
                f32(in_q[base_col + 1u]),
                f32(in_q[base_col + 2u]),
                f32(in_q[base_col + 3u]),
            );
            beta_head = subgroupBroadcastFirst(f32(beta[head]));
        }
//!endif
        for (var base_r = 0u; base_r < 128u; base_r += 32u) {
            let r0 = base_r + warp;
            let r1 = r0 + 8u;
            let r2 = r0 + 16u;
            let r3 = r0 + 24u;
            var s0_dec = vec4<f32>(0.0f);
            var s1_dec = vec4<f32>(0.0f);
            var s2_dec = vec4<f32>(0.0f);
            var s3_dec = vec4<f32>(0.0f);
            let cell0 = (base_idx + r0) * 128u + col;
            let cell1 = (base_idx + r1) * 128u + col;
            let cell2 = (base_idx + r2) * 128u + col;
            let cell3 = (base_idx + r3) * 128u + col;
            if (active_head) {
                s0_dec = load_state_f32x4(cell0) * d4;
                s1_dec = load_state_f32x4(cell1) * d4;
                s2_dec = load_state_f32x4(cell2) * d4;
                s3_dec = load_state_f32x4(cell3) * d4;
            }
            let pk0 = s0_dec * k4;
            let pk1 = s1_dec * k4;
            let pk2 = s2_dec * k4;
            let pk3 = s3_dec * k4;
            let ret_v0 = subgroupAdd(pk0.x + pk0.y + pk0.z + pk0.w);
            let ret_v1 = subgroupAdd(pk1.x + pk1.y + pk1.z + pk1.w);
            let ret_v2 = subgroupAdd(pk2.x + pk2.y + pk2.z + pk2.w);
            let ret_v3 = subgroupAdd(pk3.x + pk3.y + pk3.z + pk3.w);
            var q0_part = 0.0f;
            var q1_part = 0.0f;
            var q2_part = 0.0f;
            var q3_part = 0.0f;
            if (active_head) {
//!if FROM_SHARED
                let v0 = sh_v[r0];
                let v1 = sh_v[r1];
                let v2 = sh_v[r2];
                let v3 = sh_v[r3];
                let err0 = (v0 - ret_v0) * beta_head;
                let err1 = (v1 - ret_v1) * beta_head;
                let err2 = (v2 - ret_v2) * beta_head;
                let err3 = (v3 - ret_v3) * beta_head;
//!else
                var v0 = 0.0f;
                var v1 = 0.0f;
                var v2 = 0.0f;
                var v3 = 0.0f;
                if (sg_lane == 0u) {
                    v0 = f32(in_v[base_idx + r0]);
                    v1 = f32(in_v[base_idx + r1]);
                    v2 = f32(in_v[base_idx + r2]);
                    v3 = f32(in_v[base_idx + r3]);
                }
                let err0 = (subgroupBroadcastFirst(v0) - ret_v0) * beta_head;
                let err1 = (subgroupBroadcastFirst(v1) - ret_v1) * beta_head;
                let err2 = (subgroupBroadcastFirst(v2) - ret_v2) * beta_head;
                let err3 = (subgroupBroadcastFirst(v3) - ret_v3) * beta_head;
//!endif
                let s0_new = s0_dec + vec4<f32>(err0) * k4;
                let s1_new = s1_dec + vec4<f32>(err1) * k4;
                let s2_new = s2_dec + vec4<f32>(err2) * k4;
                let s3_new = s3_dec + vec4<f32>(err3) * k4;
                store_state_f32x4(cell0, s0_new);
                store_state_f32x4(cell1, s1_new);
                store_state_f32x4(cell2, s2_new);
                store_state_f32x4(cell3, s3_new);
                let pq0 = s0_new * q4;
                let pq1 = s1_new * q4;
                let pq2 = s2_new * q4;
                let pq3 = s3_new * q4;
                q0_part = pq0.x + pq0.y + pq0.z + pq0.w;
                q1_part = pq1.x + pq1.y + pq1.z + pq1.w;
                q2_part = pq2.x + pq2.y + pq2.z + pq2.w;
                q3_part = pq3.x + pq3.y + pq3.z + pq3.w;
            }
            let proj0 = subgroupAdd(q0_part);
            let proj1 = subgroupAdd(q1_part);
            let proj2 = subgroupAdd(q2_part);
            let proj3 = subgroupAdd(q3_part);
            if (active_head && sg_lane == 0u) {
                sh_proj[r0] = proj0;
                sh_proj[r1] = proj1;
                sh_proj[r2] = proj2;
                sh_proj[r3] = proj3;
            }
        }
    } else if (use_sg16) {
        let cluster16 = tid >> 4u;
        let lane16 = tid & 15u;
        let col_a = lane16 * 4u;
        let col_b = col_a + 64u;
//!if FROM_SHARED
        let d4_a = vec4<f32>(sh_decay[col_a], sh_decay[col_a + 1u], sh_decay[col_a + 2u], sh_decay[col_a + 3u]);
        let d4_b = vec4<f32>(sh_decay[col_b], sh_decay[col_b + 1u], sh_decay[col_b + 2u], sh_decay[col_b + 3u]);
        let k4_a = vec4<f32>(sh_k[col_a], sh_k[col_a + 1u], sh_k[col_a + 2u], sh_k[col_a + 3u]);
        let k4_b = vec4<f32>(sh_k[col_b], sh_k[col_b + 1u], sh_k[col_b + 2u], sh_k[col_b + 3u]);
        let q4_a = vec4<f32>(sh_q[col_a], sh_q[col_a + 1u], sh_q[col_a + 2u], sh_q[col_a + 3u]);
        let q4_b = vec4<f32>(sh_q[col_b], sh_q[col_b + 1u], sh_q[col_b + 2u], sh_q[col_b + 3u]);
        let beta_head = sh_beta;
//!else
        var d4_a = vec4<f32>(0.0f);
        var d4_b = vec4<f32>(0.0f);
        var k4_a = vec4<f32>(0.0f);
        var k4_b = vec4<f32>(0.0f);
        var q4_a = vec4<f32>(0.0f);
        var q4_b = vec4<f32>(0.0f);
        var beta_head = 0.0f;
        if (active_head) {
            let base_a = base_idx + col_a;
            let base_b = base_idx + col_b;
            d4_a = vec4<f32>(f32(decay[base_a]), f32(decay[base_a + 1u]), f32(decay[base_a + 2u]), f32(decay[base_a + 3u]));
            d4_b = vec4<f32>(f32(decay[base_b]), f32(decay[base_b + 1u]), f32(decay[base_b + 2u]), f32(decay[base_b + 3u]));
            k4_a = vec4<f32>(f32(in_k[base_a]), f32(in_k[base_a + 1u]), f32(in_k[base_a + 2u]), f32(in_k[base_a + 3u]));
            k4_b = vec4<f32>(f32(in_k[base_b]), f32(in_k[base_b + 1u]), f32(in_k[base_b + 2u]), f32(in_k[base_b + 3u]));
            q4_a = vec4<f32>(f32(in_q[base_a]), f32(in_q[base_a + 1u]), f32(in_q[base_a + 2u]), f32(in_q[base_a + 3u]));
            q4_b = vec4<f32>(f32(in_q[base_b]), f32(in_q[base_b + 1u]), f32(in_q[base_b + 2u]), f32(in_q[base_b + 3u]));
            beta_head = f32(beta[head]);
        }
//!endif
        for (var base_r = 0u; base_r < 128u; base_r += 32u) {
            let r0 = base_r + cluster16;
            let r1 = r0 + 16u;
            let row0_base = (base_idx + r0) * 128u;
            let row1_base = (base_idx + r1) * 128u;
            var s0_a = vec4<f32>(0.0f);
            var s0_b = vec4<f32>(0.0f);
            var s1_a = vec4<f32>(0.0f);
            var s1_b = vec4<f32>(0.0f);
            if (active_head) {
                s0_a = load_state_f32x4(row0_base + col_a) * d4_a;
                s0_b = load_state_f32x4(row0_base + col_b) * d4_b;
                s1_a = load_state_f32x4(row1_base + col_a) * d4_a;
                s1_b = load_state_f32x4(row1_base + col_b) * d4_b;
            }
            let pk0_a = s0_a * k4_a;
            let pk0_b = s0_b * k4_b;
            let pk1_a = s1_a * k4_a;
            let pk1_b = s1_b * k4_b;
            let ret_v0 = kda_sum16_f32(
                (pk0_a.x + pk0_a.y + pk0_a.z + pk0_a.w) + (pk0_b.x + pk0_b.y + pk0_b.z + pk0_b.w),
                sg_width,
            );
            let ret_v1 = kda_sum16_f32(
                (pk1_a.x + pk1_a.y + pk1_a.z + pk1_a.w) + (pk1_b.x + pk1_b.y + pk1_b.z + pk1_b.w),
                sg_width,
            );
            var q0_part = 0.0f;
            var q1_part = 0.0f;
            if (active_head) {
//!if FROM_SHARED
                let err0 = (sh_v[r0] - ret_v0) * beta_head;
                let err1 = (sh_v[r1] - ret_v1) * beta_head;
//!else
                let err0 = (f32(in_v[base_idx + r0]) - ret_v0) * beta_head;
                let err1 = (f32(in_v[base_idx + r1]) - ret_v1) * beta_head;
//!endif
                let s0_new_a = s0_a + vec4<f32>(err0) * k4_a;
                let s0_new_b = s0_b + vec4<f32>(err0) * k4_b;
                let s1_new_a = s1_a + vec4<f32>(err1) * k4_a;
                let s1_new_b = s1_b + vec4<f32>(err1) * k4_b;
                store_state_f32x4(row0_base + col_a, s0_new_a);
                store_state_f32x4(row0_base + col_b, s0_new_b);
                store_state_f32x4(row1_base + col_a, s1_new_a);
                store_state_f32x4(row1_base + col_b, s1_new_b);
                let pq0_a = s0_new_a * q4_a;
                let pq0_b = s0_new_b * q4_b;
                let pq1_a = s1_new_a * q4_a;
                let pq1_b = s1_new_b * q4_b;
                q0_part = (pq0_a.x + pq0_a.y + pq0_a.z + pq0_a.w)
                    + (pq0_b.x + pq0_b.y + pq0_b.z + pq0_b.w);
                q1_part = (pq1_a.x + pq1_a.y + pq1_a.z + pq1_a.w)
                    + (pq1_b.x + pq1_b.y + pq1_b.z + pq1_b.w);
            }
            let proj0 = kda_sum16_f32(q0_part, sg_width);
            let proj1 = kda_sum16_f32(q1_part, sg_width);
            if (active_head && lane16 == 0u) {
                sh_proj[r0] = proj0;
                sh_proj[r1] = proj1;
            }
        }
    } else {
//!if !FROM_SHARED
        if (tid < 128u) {
            if (active_head) {
                sh_decay[tid] = f32(decay[base_idx + tid]);
                sh_k[tid] = f32(in_k[base_idx + tid]);
                sh_q[tid] = f32(in_q[base_idx + tid]);
            } else {
                sh_decay[tid] = 0.0f;
                sh_k[tid] = 0.0f;
                sh_q[tid] = 0.0f;
            }
        }
        workgroupBarrier();
//!endif
        if (active_head && tid < 128u) {
            let mat_base = (base_idx + tid) * 128u;
            var ret_v = 0.0f;
            for (var c = 0u; c < 128u; c += 4u) {
                let s4 = load_state_f32x4(mat_base + c);
                let d4 = vec4<f32>(sh_decay[c], sh_decay[c + 1u], sh_decay[c + 2u], sh_decay[c + 3u]);
                let k4 = vec4<f32>(sh_k[c], sh_k[c + 1u], sh_k[c + 2u], sh_k[c + 3u]);
                let p4 = (s4 * d4) * k4;
                ret_v = (((ret_v + p4.x) + p4.y) + p4.z) + p4.w;
            }
//!if FROM_SHARED
            let err = (sh_v[tid] - ret_v) * sh_beta;
//!else
            let err = (f32(in_v[base_idx + tid]) - ret_v) * f32(beta[head]);
//!endif
            let dv4 = vec4<f32>(err);
            var pout = 0.0f;
            for (var c = 0u; c < 128u; c += 4u) {
                let cell = mat_base + c;
                let s4 = load_state_f32x4(cell);
                let d4 = vec4<f32>(sh_decay[c], sh_decay[c + 1u], sh_decay[c + 2u], sh_decay[c + 3u]);
                let k4 = vec4<f32>(sh_k[c], sh_k[c + 1u], sh_k[c + 2u], sh_k[c + 3u]);
                let q4 = vec4<f32>(sh_q[c], sh_q[c + 1u], sh_q[c + 2u], sh_q[c + 3u]);
                let snew = s4 * d4 + dv4 * k4;
                store_state_f32x4(cell, snew);
                let pq = snew * q4;
                pout = (((pout + pq.x) + pq.y) + pq.z) + pq.w;
            }
            sh_proj[tid] = pout;
        }
    }
    workgroupBarrier();

    let p_val = select(0.0f, sh_proj[min(tid, 127u)], active_head && tid < 128u);
    if (use_sg32) {
        let p_sg = subgroupAdd(p_val * p_val);
        if (sg_lane == 0u && warp < 4u) {
            sh_q_warp[warp] = p_sg;
        }
        workgroupBarrier();
    } else if (use_sg16) {
        let cluster16 = tid >> 4u;
        let lane16 = tid & 15u;
        let p_sg = kda_sum16_f32(p_val * p_val, sg_width);
        if (lane16 == 0u && cluster16 < 8u) {
            sh_q_warp[cluster16] = p_sg;
        }
        workgroupBarrier();
    } else {
        if (tid < 128u) {
            sh_q_warp[tid] = p_val * p_val;
        }
        workgroupBarrier();
        for (var stride = 64u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                sh_q_warp[tid] += sh_q_warp[tid + stride];
            }
            workgroupBarrier();
        }
    }

    if (active_head && tid < 128u) {
        var sum_sq = sh_q_warp[0u];
        if (use_sg32) {
            sum_sq = (((sh_q_warp[0u] + sh_q_warp[1u]) + sh_q_warp[2u]) + sh_q_warp[3u]);
        } else if (use_sg16) {
            sum_sq = ((sh_q_warp[0u] + sh_q_warp[1u]) + (sh_q_warp[2u] + sh_q_warp[3u]))
                + ((sh_q_warp[4u] + sh_q_warp[5u]) + (sh_q_warp[6u] + sh_q_warp[7u]));
        }
        let rsqrt_val = inverseSqrt(sum_sq / 128.0f + o_norm_eps);
        let out_pos = base_idx + tid;
        let normed = p_val * rsqrt_val * f32(norm_weight[tid]);
//!if FROM_SHARED
        let gate = f32(in_proj_out[g_base + out_pos]);
//!else
        let gate = f32(in_gate[out_pos]);
//!endif
        let sig = sigmoid_f32(gate);
        let gate_act = select(sig, gate * sig, use_silu_gate);
        out_y[out_pos] = Scalar(normed * gate_act);
    }
}
