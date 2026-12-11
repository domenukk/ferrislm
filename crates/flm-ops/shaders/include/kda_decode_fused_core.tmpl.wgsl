/*! ---
name: kda_decode_fused_core
description: "Shared 8-warp (256-lane, 4x row-unrolled) single-token KDA recurrent delta rule + gated RMSNorm core, with optional fused short_conv1d + Q/K norm + decay/beta gating prologue."
types:
  - Scalar = enum(f32, f16)
params:
  - FUSED_PROLOGUE = bool
--- */

//!include "./common.tmpl.wgsl" with Scalar = Scalar
//!include "./kda_state_vec4.tmpl.wgsl" with Scalar = f32

fn sum16_f32(v: f32, sg_width: u32) -> f32 {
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

fn sum32_f32(v: f32, sg_width: u32) -> f32 {
    if (sg_width == 32u) {
        return subgroupAdd(v);
    }
    var s = v;
    s += subgroupShuffleXor(s, 16u);
    s += subgroupShuffleXor(s, 8u);
    s += subgroupShuffleXor(s, 4u);
    s += subgroupShuffleXor(s, 2u);
    s += subgroupShuffleXor(s, 1u);
    return s;
}

//!if FUSED_PROLOGUE
var<workgroup> sh_q: array<f32, 128>;
var<workgroup> sh_k: array<f32, 128>;
var<workgroup> sh_v: array<f32, 128>;
var<workgroup> sh_decay: array<f32, 128>;
var<workgroup> sh_proj: array<f32, 128>;
var<workgroup> sh_q_warp: array<f32, 128>;
var<workgroup> sh_k_warp: array<f32, 128>;
var<workgroup> sh_beta: f32;

fn run_kda_decode_fused_body(
    lid: vec3<u32>,
    wid: vec3<u32>,
    sg_lane: u32,
    sg_width: u32,
) {
    let head = wid.x;
    let active_head = head < params.num_heads;
    let tid = lid.x;
    let warp = tid >> 5u;
    let proj = params.num_heads * 128u;
    let base_idx = head * 128u;

    var q_conv_val = 0.0f;
    var k_conv_val = 0.0f;
    var q_sq = 0.0f;
    var k_sq = 0.0f;

    if (active_head && tid < 128u) {
        let c = base_idx + tid;
        let s_base = c * 3u;
        let w_base = c * 4u;

        let q_s0 = f32(q_state[s_base]);
        let q_s1 = f32(q_state[s_base + 1u]);
        let q_s2 = f32(q_state[s_base + 2u]);
        let q_cur = f32(in_proj_out[c]);
        q_conv_val = silu_f32(
            q_s0 * f32(q_weight[w_base])
                + q_s1 * f32(q_weight[w_base + 1u])
                + q_s2 * f32(q_weight[w_base + 2u])
                + q_cur * f32(q_weight[w_base + 3u])
        );
        sh_q[tid] = q_conv_val;
        q_state[s_base] = Scalar(q_s1);
        q_state[s_base + 1u] = Scalar(q_s2);
        q_state[s_base + 2u] = Scalar(q_cur);

        let k_s0 = f32(k_state[s_base]);
        let k_s1 = f32(k_state[s_base + 1u]);
        let k_s2 = f32(k_state[s_base + 2u]);
        let k_cur = f32(in_proj_out[proj + c]);
        k_conv_val = silu_f32(
            k_s0 * f32(k_weight[w_base])
                + k_s1 * f32(k_weight[w_base + 1u])
                + k_s2 * f32(k_weight[w_base + 2u])
                + k_cur * f32(k_weight[w_base + 3u])
        );
        sh_k[tid] = k_conv_val;
        k_state[s_base] = Scalar(k_s1);
        k_state[s_base + 1u] = Scalar(k_s2);
        k_state[s_base + 2u] = Scalar(k_cur);

        let v_s0 = f32(v_state[s_base]);
        let v_s1 = f32(v_state[s_base + 1u]);
        let v_s2 = f32(v_state[s_base + 2u]);
        let v_cur = f32(in_proj_out[2u * proj + c]);
        // Store sh_v[tid] before shifting v_state: SPIRV-Cross otherwise sinks the
        // single-use v_state[s_base..+1] SSA loads past the v_state stores on MoltenVK.
        sh_v[tid] = silu_f32(
            v_s0 * f32(v_weight[w_base])
                + v_s1 * f32(v_weight[w_base + 1u])
                + v_s2 * f32(v_weight[w_base + 2u])
                + v_cur * f32(v_weight[w_base + 3u])
        );
        v_state[s_base] = Scalar(v_s1);
        v_state[s_base + 1u] = Scalar(v_s2);
        v_state[s_base + 2u] = Scalar(v_cur);

        q_sq = q_conv_val * q_conv_val;
        k_sq = k_conv_val * k_conv_val;

        let compact_f = (params.flags & 8u) != 0u;
        let f_idx = select(3u * proj + c, 4u * proj + head, compact_f);
        let a = exp(a_log[head]);
        let g_pre = f32(in_proj_out[f_idx]) + dt_bias[c];
        var g_log: f32;
        if ((params.flags & 2u) != 0u) {
            let sp = select(log(1.0f + exp(g_pre)), g_pre, g_pre > 20.0f);
            g_log = -a * sp;
        } else {
            let sig = 1.0f / (1.0f + exp(-a * g_pre));
            g_log = params.lower_bound * sig;
        }
        sh_decay[tid] = exp(g_log);

        if (tid == 0u) {
            let b_idx = select(
                5u * proj + head,
                4u * proj + params.num_heads + head,
                compact_f,
            );
            sh_beta = sigmoid_f32(f32(in_proj_out[b_idx]));
        }
    }

    if (tid < 128u) {
        sh_q_warp[tid] = q_sq;
        sh_k_warp[tid] = k_sq;
    }
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            sh_q_warp[tid] += sh_q_warp[tid + stride];
            sh_k_warp[tid] += sh_k_warp[tid + stride];
        }
        workgroupBarrier();
    }
    let total_q = sh_q_warp[0u];
    let total_k = sh_k_warp[0u];

    if (active_head && tid < 128u) {
        var q_scale: f32;
        var k_scale: f32;
        if ((params.flags & 1u) != 0u) {
            let dim_f32 = f32(params.head_dim);
            let q_rms = sqrt(total_q / dim_f32 + params.qk_eps);
            let k_rms = sqrt(total_k / dim_f32 + params.qk_eps);
            q_scale = (params.scale * params.scale) / q_rms;
            k_scale = params.scale / k_rms;
        } else {
            q_scale = params.scale / (sqrt(total_q) + params.qk_eps);
            k_scale = 1.0f / (sqrt(total_k) + params.qk_eps);
        }
        sh_q[tid] = sh_q[tid] * q_scale;
        sh_k[tid] = sh_k[tid] * k_scale;
    }
    workgroupBarrier();

    let force_sg16 = (params.flags & 16u) != 0u;
    let use_sg32 = ((sg_width == 32u) || (sg_width == 64u)) && !force_sg16;
    let use_sg16 = (sg_width == 16u)
        || (force_sg16 && sg_width >= 16u && (sg_width & 15u) == 0u);

    if (use_sg32) {
        let c32_lane = sg_lane & 31u;
        let c32_warp = select(warp, ((tid >> 6u) << 1u) + (sg_lane >> 5u), sg_width == 64u);
        let col = c32_lane * 4u;
        let d4 = vec4<f32>(
            sh_decay[col],
            sh_decay[col + 1u],
            sh_decay[col + 2u],
            sh_decay[col + 3u],
        );
        let k4 = vec4<f32>(
            sh_k[col],
            sh_k[col + 1u],
            sh_k[col + 2u],
            sh_k[col + 3u],
        );
        let q4 = vec4<f32>(
            sh_q[col],
            sh_q[col + 1u],
            sh_q[col + 2u],
            sh_q[col + 3u],
        );
        let beta_head = sh_beta;
        for (var base_r = 0u; base_r < 128u; base_r += 32u) {
            let r0 = base_r + c32_warp;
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
                s0_dec = load_state_vec4(cell0) * d4;
                s1_dec = load_state_vec4(cell1) * d4;
                s2_dec = load_state_vec4(cell2) * d4;
                s3_dec = load_state_vec4(cell3) * d4;
            }
            let pk0 = s0_dec * k4;
            let pk1 = s1_dec * k4;
            let pk2 = s2_dec * k4;
            let pk3 = s3_dec * k4;
            let ret_v0 = sum32_f32(pk0.x + pk0.y + pk0.z + pk0.w, sg_width);
            let ret_v1 = sum32_f32(pk1.x + pk1.y + pk1.z + pk1.w, sg_width);
            let ret_v2 = sum32_f32(pk2.x + pk2.y + pk2.z + pk2.w, sg_width);
            let ret_v3 = sum32_f32(pk3.x + pk3.y + pk3.z + pk3.w, sg_width);
            if (active_head) {
                let err0 = (sh_v[r0] - ret_v0) * beta_head;
                let err1 = (sh_v[r1] - ret_v1) * beta_head;
                let err2 = (sh_v[r2] - ret_v2) * beta_head;
                let err3 = (sh_v[r3] - ret_v3) * beta_head;
                let s0_new = s0_dec + vec4<f32>(err0) * k4;
                let s1_new = s1_dec + vec4<f32>(err1) * k4;
                let s2_new = s2_dec + vec4<f32>(err2) * k4;
                let s3_new = s3_dec + vec4<f32>(err3) * k4;
                store_state_vec4(cell0, s0_new);
                store_state_vec4(cell1, s1_new);
                store_state_vec4(cell2, s2_new);
                store_state_vec4(cell3, s3_new);
                s0_dec = s0_new * q4;
                s1_dec = s1_new * q4;
                s2_dec = s2_new * q4;
                s3_dec = s3_new * q4;
            } else {
                s0_dec = vec4<f32>(0.0f);
                s1_dec = vec4<f32>(0.0f);
                s2_dec = vec4<f32>(0.0f);
                s3_dec = vec4<f32>(0.0f);
            }
            let proj0 = sum32_f32(s0_dec.x + s0_dec.y + s0_dec.z + s0_dec.w, sg_width);
            let proj1 = sum32_f32(s1_dec.x + s1_dec.y + s1_dec.z + s1_dec.w, sg_width);
            let proj2 = sum32_f32(s2_dec.x + s2_dec.y + s2_dec.z + s2_dec.w, sg_width);
            let proj3 = sum32_f32(s3_dec.x + s3_dec.y + s3_dec.z + s3_dec.w, sg_width);
            if (active_head && c32_lane == 0u) {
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
        let d4_a = vec4<f32>(
            sh_decay[col_a],
            sh_decay[col_a + 1u],
            sh_decay[col_a + 2u],
            sh_decay[col_a + 3u],
        );
        let d4_b = vec4<f32>(
            sh_decay[col_b],
            sh_decay[col_b + 1u],
            sh_decay[col_b + 2u],
            sh_decay[col_b + 3u],
        );
        let k4_a = vec4<f32>(
            sh_k[col_a],
            sh_k[col_a + 1u],
            sh_k[col_a + 2u],
            sh_k[col_a + 3u],
        );
        let k4_b = vec4<f32>(
            sh_k[col_b],
            sh_k[col_b + 1u],
            sh_k[col_b + 2u],
            sh_k[col_b + 3u],
        );
        let q4_a = vec4<f32>(
            sh_q[col_a],
            sh_q[col_a + 1u],
            sh_q[col_a + 2u],
            sh_q[col_a + 3u],
        );
        let q4_b = vec4<f32>(
            sh_q[col_b],
            sh_q[col_b + 1u],
            sh_q[col_b + 2u],
            sh_q[col_b + 3u],
        );
        let beta_head = sh_beta;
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
                s0_a = load_state_vec4(row0_base + col_a) * d4_a;
                s0_b = load_state_vec4(row0_base + col_b) * d4_b;
                s1_a = load_state_vec4(row1_base + col_a) * d4_a;
                s1_b = load_state_vec4(row1_base + col_b) * d4_b;
            }
            let pk0_a = s0_a * k4_a;
            let pk0_b = s0_b * k4_b;
            let pk1_a = s1_a * k4_a;
            let pk1_b = s1_b * k4_b;
            let ret_v0 = sum16_f32(
                (pk0_a.x + pk0_a.y + pk0_a.z + pk0_a.w) + (pk0_b.x + pk0_b.y + pk0_b.z + pk0_b.w),
                sg_width,
            );
            let ret_v1 = sum16_f32(
                (pk1_a.x + pk1_a.y + pk1_a.z + pk1_a.w) + (pk1_b.x + pk1_b.y + pk1_b.z + pk1_b.w),
                sg_width,
            );
            var q0_part = 0.0f;
            var q1_part = 0.0f;
            if (active_head) {
                let err0 = (sh_v[r0] - ret_v0) * beta_head;
                let err1 = (sh_v[r1] - ret_v1) * beta_head;
                let s0_new_a = s0_a + vec4<f32>(err0) * k4_a;
                let s0_new_b = s0_b + vec4<f32>(err0) * k4_b;
                let s1_new_a = s1_a + vec4<f32>(err1) * k4_a;
                let s1_new_b = s1_b + vec4<f32>(err1) * k4_b;
                store_state_vec4(row0_base + col_a, s0_new_a);
                store_state_vec4(row0_base + col_b, s0_new_b);
                store_state_vec4(row1_base + col_a, s1_new_a);
                store_state_vec4(row1_base + col_b, s1_new_b);
                let pq0_a = s0_new_a * q4_a;
                let pq0_b = s0_new_b * q4_b;
                let pq1_a = s1_new_a * q4_a;
                let pq1_b = s1_new_b * q4_b;
                q0_part = (pq0_a.x + pq0_a.y + pq0_a.z + pq0_a.w)
                    + (pq0_b.x + pq0_b.y + pq0_b.z + pq0_b.w);
                q1_part = (pq1_a.x + pq1_a.y + pq1_a.z + pq1_a.w)
                    + (pq1_b.x + pq1_b.y + pq1_b.z + pq1_b.w);
            }
            let proj0 = sum16_f32(q0_part, sg_width);
            let proj1 = sum16_f32(q1_part, sg_width);
            if (active_head && lane16 == 0u) {
                sh_proj[r0] = proj0;
                sh_proj[r1] = proj1;
            }
        }
    } else if (active_head && tid < 128u) {
        let mat_base = (base_idx + tid) * 128u;
        var ret_v = 0.0f;
        for (var c = 0u; c < 128u; c += 4u) {
            let s4 = load_state_vec4(mat_base + c);
            let d4 = vec4<f32>(sh_decay[c], sh_decay[c + 1u], sh_decay[c + 2u], sh_decay[c + 3u]);
            let k4 = vec4<f32>(sh_k[c], sh_k[c + 1u], sh_k[c + 2u], sh_k[c + 3u]);
            let p4 = (s4 * d4) * k4;
            ret_v = (((ret_v + p4.x) + p4.y) + p4.z) + p4.w;
        }
        let err = (sh_v[tid] - ret_v) * sh_beta;
        let dv4 = vec4<f32>(err);
        var pout = 0.0f;
        for (var c = 0u; c < 128u; c += 4u) {
            let cell = mat_base + c;
            let s4 = load_state_vec4(cell);
            let d4 = vec4<f32>(sh_decay[c], sh_decay[c + 1u], sh_decay[c + 2u], sh_decay[c + 3u]);
            let k4 = vec4<f32>(sh_k[c], sh_k[c + 1u], sh_k[c + 2u], sh_k[c + 3u]);
            let q4 = vec4<f32>(sh_q[c], sh_q[c + 1u], sh_q[c + 2u], sh_q[c + 3u]);
            let snew = s4 * d4 + dv4 * k4;
            store_state_vec4(cell, snew);
            let pq = snew * q4;
            pout = (((pout + pq.x) + pq.y) + pq.z) + pq.w;
        }
        sh_proj[tid] = pout;
    }
    workgroupBarrier();

    let p_val = select(0.0f, sh_proj[min(tid, 127u)], active_head && tid < 128u);
    if (use_sg32) {
        let c32_lane = sg_lane & 31u;
        let c32_warp = select(warp, ((tid >> 6u) << 1u) + (sg_lane >> 5u), sg_width == 64u);
        let p_sg = sum32_f32(p_val * p_val, sg_width);
        if (c32_lane == 0u && c32_warp < 4u) {
            sh_q_warp[c32_warp] = p_sg;
        }
        workgroupBarrier();
    } else if (use_sg16) {
        let cluster16 = tid >> 4u;
        let lane16 = tid & 15u;
        let p_sg = sum16_f32(p_val * p_val, sg_width);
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
        let rsqrt_val = inverseSqrt(sum_sq / 128.0f + params.o_norm_eps);
        let out_pos = base_idx + tid;
        let normed = p_val * rsqrt_val * f32(norm_weight[tid]);
        let g_base = select(4u * proj, 3u * proj, (params.flags & 8u) != 0u);
        let gate = f32(in_proj_out[g_base + out_pos]);
        let sig = sigmoid_f32(gate);
        let gate_act = select(sig, gate * sig, (params.flags & 4u) != 0u);
        out_y[out_pos] = Scalar(normed * gate_act);
    }
}
//!else
var<workgroup> sh_proj: array<f32, 128>;
var<workgroup> sh_warp: array<f32, 128>;
var<workgroup> sh_decay: array<f32, 128>;
var<workgroup> sh_k: array<f32, 128>;
var<workgroup> sh_q: array<f32, 128>;

fn run_kda_decode_fused_body(
    lid: vec3<u32>,
    wid: vec3<u32>,
    sg_lane: u32,
    sg_width: u32,
) {
    let head = wid.x;
    let active_head = head < params.num_heads;
    let tid = lid.x;
    let warp = tid >> 5u;
    let base_idx = head * 128u;

    let force_sg16 = (params.use_silu & 2u) != 0u;
    let use_sg32 = ((sg_width == 32u) || (sg_width == 64u)) && !force_sg16;
    let use_sg16 = (sg_width == 16u)
        || (force_sg16 && sg_width >= 16u && (sg_width & 15u) == 0u);

    if (use_sg32) {
        let c32_lane = sg_lane & 31u;
        let c32_warp = select(warp, ((tid >> 6u) << 1u) + (sg_lane >> 5u), sg_width == 64u);
        let col = c32_lane * 4u;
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
        for (var base_r = 0u; base_r < 128u; base_r += 32u) {
            let r0 = base_r + c32_warp;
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
                s0_dec = load_state_vec4(cell0) * d4;
                s1_dec = load_state_vec4(cell1) * d4;
                s2_dec = load_state_vec4(cell2) * d4;
                s3_dec = load_state_vec4(cell3) * d4;
            }
            let pk0 = s0_dec * k4;
            let pk1 = s1_dec * k4;
            let pk2 = s2_dec * k4;
            let pk3 = s3_dec * k4;
            let ret_v0 = sum32_f32(pk0.x + pk0.y + pk0.z + pk0.w, sg_width);
            let ret_v1 = sum32_f32(pk1.x + pk1.y + pk1.z + pk1.w, sg_width);
            let ret_v2 = sum32_f32(pk2.x + pk2.y + pk2.z + pk2.w, sg_width);
            let ret_v3 = sum32_f32(pk3.x + pk3.y + pk3.z + pk3.w, sg_width);
            var q0_part = 0.0f;
            var q1_part = 0.0f;
            var q2_part = 0.0f;
            var q3_part = 0.0f;
            if (active_head) {
                let v0 = f32(in_v[base_idx + r0]);
                let v1 = f32(in_v[base_idx + r1]);
                let v2 = f32(in_v[base_idx + r2]);
                let v3 = f32(in_v[base_idx + r3]);
                let err0 = (v0 - ret_v0) * beta_head;
                let err1 = (v1 - ret_v1) * beta_head;
                let err2 = (v2 - ret_v2) * beta_head;
                let err3 = (v3 - ret_v3) * beta_head;
                let s0_new = s0_dec + vec4<f32>(err0) * k4;
                let s1_new = s1_dec + vec4<f32>(err1) * k4;
                let s2_new = s2_dec + vec4<f32>(err2) * k4;
                let s3_new = s3_dec + vec4<f32>(err3) * k4;
                store_state_vec4(cell0, s0_new);
                store_state_vec4(cell1, s1_new);
                store_state_vec4(cell2, s2_new);
                store_state_vec4(cell3, s3_new);
                let pq0 = s0_new * q4;
                let pq1 = s1_new * q4;
                let pq2 = s2_new * q4;
                let pq3 = s3_new * q4;
                q0_part = pq0.x + pq0.y + pq0.z + pq0.w;
                q1_part = pq1.x + pq1.y + pq1.z + pq1.w;
                q2_part = pq2.x + pq2.y + pq2.z + pq2.w;
                q3_part = pq3.x + pq3.y + pq3.z + pq3.w;
            }
            let proj0 = sum32_f32(q0_part, sg_width);
            let proj1 = sum32_f32(q1_part, sg_width);
            let proj2 = sum32_f32(q2_part, sg_width);
            let proj3 = sum32_f32(q3_part, sg_width);
            if (active_head && c32_lane == 0u) {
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
            d4_a = vec4<f32>(
                f32(decay[base_a]),
                f32(decay[base_a + 1u]),
                f32(decay[base_a + 2u]),
                f32(decay[base_a + 3u]),
            );
            d4_b = vec4<f32>(
                f32(decay[base_b]),
                f32(decay[base_b + 1u]),
                f32(decay[base_b + 2u]),
                f32(decay[base_b + 3u]),
            );
            k4_a = vec4<f32>(
                f32(in_k[base_a]),
                f32(in_k[base_a + 1u]),
                f32(in_k[base_a + 2u]),
                f32(in_k[base_a + 3u]),
            );
            k4_b = vec4<f32>(
                f32(in_k[base_b]),
                f32(in_k[base_b + 1u]),
                f32(in_k[base_b + 2u]),
                f32(in_k[base_b + 3u]),
            );
            q4_a = vec4<f32>(
                f32(in_q[base_a]),
                f32(in_q[base_a + 1u]),
                f32(in_q[base_a + 2u]),
                f32(in_q[base_a + 3u]),
            );
            q4_b = vec4<f32>(
                f32(in_q[base_b]),
                f32(in_q[base_b + 1u]),
                f32(in_q[base_b + 2u]),
                f32(in_q[base_b + 3u]),
            );
            beta_head = f32(beta[head]);
        }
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
                s0_a = load_state_vec4(row0_base + col_a) * d4_a;
                s0_b = load_state_vec4(row0_base + col_b) * d4_b;
                s1_a = load_state_vec4(row1_base + col_a) * d4_a;
                s1_b = load_state_vec4(row1_base + col_b) * d4_b;
            }
            let pk0_a = s0_a * k4_a;
            let pk0_b = s0_b * k4_b;
            let pk1_a = s1_a * k4_a;
            let pk1_b = s1_b * k4_b;
            let ret_v0 = sum16_f32(
                (pk0_a.x + pk0_a.y + pk0_a.z + pk0_a.w) + (pk0_b.x + pk0_b.y + pk0_b.z + pk0_b.w),
                sg_width,
            );
            let ret_v1 = sum16_f32(
                (pk1_a.x + pk1_a.y + pk1_a.z + pk1_a.w) + (pk1_b.x + pk1_b.y + pk1_b.z + pk1_b.w),
                sg_width,
            );
            var q0_part = 0.0f;
            var q1_part = 0.0f;
            if (active_head) {
                let err0 = (f32(in_v[base_idx + r0]) - ret_v0) * beta_head;
                let err1 = (f32(in_v[base_idx + r1]) - ret_v1) * beta_head;
                let s0_new_a = s0_a + vec4<f32>(err0) * k4_a;
                let s0_new_b = s0_b + vec4<f32>(err0) * k4_b;
                let s1_new_a = s1_a + vec4<f32>(err1) * k4_a;
                let s1_new_b = s1_b + vec4<f32>(err1) * k4_b;
                store_state_vec4(row0_base + col_a, s0_new_a);
                store_state_vec4(row0_base + col_b, s0_new_b);
                store_state_vec4(row1_base + col_a, s1_new_a);
                store_state_vec4(row1_base + col_b, s1_new_b);
                let pq0_a = s0_new_a * q4_a;
                let pq0_b = s0_new_b * q4_b;
                let pq1_a = s1_new_a * q4_a;
                let pq1_b = s1_new_b * q4_b;
                q0_part = (pq0_a.x + pq0_a.y + pq0_a.z + pq0_a.w)
                    + (pq0_b.x + pq0_b.y + pq0_b.z + pq0_b.w);
                q1_part = (pq1_a.x + pq1_a.y + pq1_a.z + pq1_a.w)
                    + (pq1_b.x + pq1_b.y + pq1_b.z + pq1_b.w);
            }
            let proj0 = sum16_f32(q0_part, sg_width);
            let proj1 = sum16_f32(q1_part, sg_width);
            if (active_head && lane16 == 0u) {
                sh_proj[r0] = proj0;
                sh_proj[r1] = proj1;
            }
        }
    } else {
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
        if (active_head && tid < 128u) {
            let mat_base = (base_idx + tid) * 128u;
            var ret_v = 0.0f;
            for (var c = 0u; c < 128u; c += 4u) {
                let s4 = load_state_vec4(mat_base + c);
                let d4 = vec4<f32>(sh_decay[c], sh_decay[c + 1u], sh_decay[c + 2u], sh_decay[c + 3u]);
                let k4 = vec4<f32>(sh_k[c], sh_k[c + 1u], sh_k[c + 2u], sh_k[c + 3u]);
                let p4 = (s4 * d4) * k4;
                ret_v = (((ret_v + p4.x) + p4.y) + p4.z) + p4.w;
            }
            let err = (f32(in_v[base_idx + tid]) - ret_v) * f32(beta[head]);
            let dv4 = vec4<f32>(err);
            var pout = 0.0f;
            for (var c = 0u; c < 128u; c += 4u) {
                let cell = mat_base + c;
                let s4 = load_state_vec4(cell);
                let d4 = vec4<f32>(sh_decay[c], sh_decay[c + 1u], sh_decay[c + 2u], sh_decay[c + 3u]);
                let k4 = vec4<f32>(sh_k[c], sh_k[c + 1u], sh_k[c + 2u], sh_k[c + 3u]);
                let q4 = vec4<f32>(sh_q[c], sh_q[c + 1u], sh_q[c + 2u], sh_q[c + 3u]);
                let snew = s4 * d4 + dv4 * k4;
                store_state_vec4(cell, snew);
                let pq = snew * q4;
                pout = (((pout + pq.x) + pq.y) + pq.z) + pq.w;
            }
            sh_proj[tid] = pout;
        }
    }
    workgroupBarrier();

    let p_val = select(0.0f, sh_proj[min(tid, 127u)], active_head && tid < 128u);
    if (use_sg32) {
        let c32_lane = sg_lane & 31u;
        let c32_warp = select(warp, ((tid >> 6u) << 1u) + (sg_lane >> 5u), sg_width == 64u);
        let p_sg = sum32_f32(p_val * p_val, sg_width);
        if (c32_lane == 0u && c32_warp < 4u) {
            sh_warp[c32_warp] = p_sg;
        }
        workgroupBarrier();
    } else if (use_sg16) {
        let cluster16 = tid >> 4u;
        let lane16 = tid & 15u;
        let p_sg = sum16_f32(p_val * p_val, sg_width);
        if (lane16 == 0u && cluster16 < 8u) {
            sh_warp[cluster16] = p_sg;
        }
        workgroupBarrier();
    } else {
        if (tid < 128u) {
            sh_warp[tid] = p_val * p_val;
        }
        workgroupBarrier();
        for (var stride = 64u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                sh_warp[tid] += sh_warp[tid + stride];
            }
            workgroupBarrier();
        }
    }

    if (active_head && tid < 128u) {
        var sum_sq = sh_warp[0u];
        if (use_sg32) {
            sum_sq = (((sh_warp[0u] + sh_warp[1u]) + sh_warp[2u]) + sh_warp[3u]);
        } else if (use_sg16) {
            sum_sq = ((sh_warp[0u] + sh_warp[1u]) + (sh_warp[2u] + sh_warp[3u]))
                + ((sh_warp[4u] + sh_warp[5u]) + (sh_warp[6u] + sh_warp[7u]));
        }
        let rsqrt_val = inverseSqrt(sum_sq / 128.0f + params.eps);
        let out_pos = base_idx + tid;
        let normed = p_val * rsqrt_val * f32(norm_weight[tid]);
        let gate = f32(in_gate[out_pos]);
        let sig = sigmoid_f32(gate);
        let gate_act = select(sig, gate * sig, (params.use_silu & 1u) != 0u);
        out_y[out_pos] = Scalar(normed * gate_act);
    }
}
//!endif
