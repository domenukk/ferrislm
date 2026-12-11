/*! ---
name: backward_wave2
description: "Wave 2 training backward kernels (attention_gqa_backward, attention_mla_backward in latent space without expanded keys, kda_chunk_backward, short_conv1d_backward, router_topk_backward)"
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = f32

struct Wave2BackwardParams {
    seq_len: u32,
    num_heads: u32,
    aux_dim0: u32,
    aux_dim1: u32,
    scale: f32,
    softcap: f32,
    flags: u32,
    sliding_window: u32,
}

var<push_constant> params: Wave2BackwardParams;

@group(0) @binding(0) var<storage, read> buf_in0: array<f32>;
@group(0) @binding(1) var<storage, read> buf_in1: array<f32>;
@group(0) @binding(2) var<storage, read> buf_in2: array<f32>;
@group(0) @binding(3) var<storage, read> buf_in3: array<f32>;
@group(0) @binding(4) var<storage, read> buf_u32: array<u32>;
@group(0) @binding(5) var<storage, read_write> buf_out0: array<f32>;
@group(0) @binding(6) var<storage, read_write> buf_out1: array<f32>;
@group(0) @binding(7) var<storage, read_write> buf_out2: array<f32>;

fn apply_softcap_and_grad(raw_score: f32, softcap: f32) -> vec2<f32> {
    if (softcap > 0.0f) {
        let u = raw_score / softcap;
        let t = tanh(u);
        return vec2<f32>(softcap * t, 1.0f - t * t);
    }
    return vec2<f32>(raw_score, 1.0f);
}

// 1a. GQA Backward Query + dScores (`attention_gqa_backward_q_kernel`):
// One thread per `(t, h_q)` where `idx = t * num_q_heads + h_q`.
// Computes `d_raw_score[t, h_q, s]` into `buf_out1` (`[seq_len * num_q_heads * seq_len]`)
// and `dQ[t, h_q, d]` into `buf_out0` (`[seq_len * num_q_heads * head_dim]`).
// `buf_in0 = q`, `buf_in1 = k`, `buf_in2 = v`, `buf_in3 = d_out`.
// `params.seq_len = L`, `params.num_heads = H_q`, `params.aux_dim0 = H_kv`, `params.aux_dim1 = head_dim`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn attention_gqa_backward_q_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let idx = gid.x;
    let seq_len = params.seq_len;
    let num_q_heads = params.num_heads;
    let num_kv_heads = max(params.aux_dim0, 1u);
    let head_dim = params.aux_dim1;
    let total_qh = seq_len * num_q_heads;

    if (idx >= total_qh) {
        return;
    }

    let t = idx / num_q_heads;
    let h_q = idx % num_q_heads;
    let group_size = num_q_heads / num_kv_heads;
    let h_kv = h_q / group_size;
    let q_base = (t * num_q_heads + h_q) * head_dim;

    var min_s: u32 = 0u;
    if (params.sliding_window > 0u && (t + 1u) > params.sliding_window) {
        min_s = (t + 1u) - params.sliding_window;
    }

    var max_score: f32 = -1.0e30f;
    for (var s: u32 = min_s; s <= t; s = s + 1u) {
        let kv_base = (s * num_kv_heads + h_kv) * head_dim;
        var dot: f32 = 0.0f;
        for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
            dot = dot + buf_in0[q_base + d] * buf_in1[kv_base + d];
        }
        let sc = apply_softcap_and_grad(dot * params.scale, params.softcap).x;
        if (sc > max_score) {
            max_score = sc;
        }
    }

    var sum_exp: f32 = 0.0f;
    for (var s: u32 = min_s; s <= t; s = s + 1u) {
        let kv_base = (s * num_kv_heads + h_kv) * head_dim;
        var dot: f32 = 0.0f;
        for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
            dot = dot + buf_in0[q_base + d] * buf_in1[kv_base + d];
        }
        let sc = apply_softcap_and_grad(dot * params.scale, params.softcap).x;
        let e = exp(sc - max_score);
        buf_out1[idx * seq_len + s] = e;
        sum_exp = sum_exp + e;
    }

    let inv_sum = 1.0f / (sum_exp + 1.0e-20f);
    var sum_p_dp: f32 = 0.0f;
    for (var s: u32 = min_s; s <= t; s = s + 1u) {
        let p = buf_out1[idx * seq_len + s] * inv_sum;
        buf_out1[idx * seq_len + s] = p;
        let kv_base = (s * num_kv_heads + h_kv) * head_dim;
        var dp: f32 = 0.0f;
        for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
            dp = dp + buf_in3[q_base + d] * buf_in2[kv_base + d];
        }
        sum_p_dp = sum_p_dp + p * dp;
    }

    for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
        buf_out0[q_base + d] = 0.0f;
    }

    for (var s: u32 = 0u; s < seq_len; s = s + 1u) {
        if (s < min_s || s > t) {
            buf_out1[idx * seq_len + s] = 0.0f;
            continue;
        }
        let p = buf_out1[idx * seq_len + s];
        let kv_base = (s * num_kv_heads + h_kv) * head_dim;
        var dot: f32 = 0.0f;
        var dp: f32 = 0.0f;
        for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
            dot = dot + buf_in0[q_base + d] * buf_in1[kv_base + d];
            dp = dp + buf_in3[q_base + d] * buf_in2[kv_base + d];
        }
        let d_cap = apply_softcap_and_grad(dot * params.scale, params.softcap).y;
        let dz = p * (dp - sum_p_dp) * d_cap * params.scale;
        // Pack both `dz` (in `buf_out1`) and `p` (in `buf_out2`) for KV backward reduction
        buf_out1[idx * seq_len + s] = dz;
        buf_out2[idx * seq_len + s] = p;

        for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
            buf_out0[q_base + d] = buf_out0[q_base + d] + dz * buf_in1[kv_base + d];
        }
    }
}

// 1b. GQA Backward KV reduction (`attention_gqa_backward_kv_kernel`):
// One thread per `(s, h_kv)` where `idx = s * num_kv_heads + h_kv`.
// Accumulates `dK[s, h_kv, d]` into `buf_out0` and `dV[s, h_kv, d]` into `buf_out1`.
// `buf_in0 = q`, `buf_in1 = dz [seq_len * H_q * seq_len]`, `buf_in2 = p [seq_len * H_q * seq_len]`, `buf_in3 = d_out`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn attention_gqa_backward_kv_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let idx = gid.x;
    let seq_len = params.seq_len;
    let num_q_heads = params.num_heads;
    let num_kv_heads = max(params.aux_dim0, 1u);
    let head_dim = params.aux_dim1;
    let total_kvh = seq_len * num_kv_heads;

    if (idx >= total_kvh) {
        return;
    }

    let s = idx / num_kv_heads;
    let h_kv = idx % num_kv_heads;
    let group_size = num_q_heads / num_kv_heads;
    let kv_base = idx * head_dim;

    for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
        var dk_acc: f32 = 0.0f;
        var dv_acc: f32 = 0.0f;
        for (var t: u32 = s; t < seq_len; t = t + 1u) {
            for (var g: u32 = 0u; g < group_size; g = g + 1u) {
                let h_q = h_kv * group_size + g;
                let qh_idx = t * num_q_heads + h_q;
                let score_idx = qh_idx * seq_len + s;
                let dz = buf_in1[score_idx];
                let p = buf_in2[score_idx];
                let q_base = qh_idx * head_dim;
                dk_acc = dk_acc + dz * buf_in0[q_base + d];
                dv_acc = dv_acc + p * buf_in3[q_base + d];
            }
        }
        buf_out0[kv_base + d] = dk_acc;
        buf_out1[kv_base + d] = dv_acc;
    }
}

// 2a. MLA Latent-Space Backward Query + dScores (`attention_mla_backward_q_kernel`):
// Operates strictly in the compressed latent space (`kv_lora_rank` + `rope_dim`);
// expanded keys `[num_heads, seq_len, head_dim]` are NEVER materialized.
// `buf_in0 = q_latent [L, H, R_c]`, `buf_in1 = q_pe [L, H, R_pe]`,
// `buf_in2 = c_kv [L, R_c]`, `buf_in3 = k_pe [L, R_pe]`.
// `buf_out0` holds `do_latent [L, H, R_c]` on entry and receives `dq_latent [L, H, R_c]` on exit;
// `buf_out1` receives `dq_pe [L, H, R_pe]`;
// `buf_out2` (`[2 * L * H * L]`) stores `dz` in `[0 .. L*H*L]` and `p` in `[L*H*L .. 2*L*H*L]`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn attention_mla_backward_q_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let idx = gid.x;
    let seq_len = params.seq_len;
    let num_heads = params.num_heads;
    let kv_lora_rank = params.aux_dim0;
    let rope_dim = params.aux_dim1;
    let total_qh = seq_len * num_heads;

    if (idx >= total_qh) {
        return;
    }

    let t = idx / num_heads;
    let ql_base = idx * kv_lora_rank;
    let qpe_base = idx * rope_dim;
    let total_scores = total_qh * seq_len;

    var max_score: f32 = -1.0e30f;
    for (var s: u32 = 0u; s <= t; s = s + 1u) {
        let c_base = s * kv_lora_rank;
        let kpe_base = s * rope_dim;
        var dot: f32 = 0.0f;
        for (var r: u32 = 0u; r < kv_lora_rank; r = r + 1u) {
            dot = dot + buf_in0[ql_base + r] * buf_in2[c_base + r];
        }
        for (var d: u32 = 0u; d < rope_dim; d = d + 1u) {
            dot = dot + buf_in1[qpe_base + d] * buf_in3[kpe_base + d];
        }
        let sc = dot * params.scale;
        if (sc > max_score) {
            max_score = sc;
        }
    }

    var sum_exp: f32 = 0.0f;
    for (var s: u32 = 0u; s <= t; s = s + 1u) {
        let c_base = s * kv_lora_rank;
        let kpe_base = s * rope_dim;
        var dot: f32 = 0.0f;
        for (var r: u32 = 0u; r < kv_lora_rank; r = r + 1u) {
            dot = dot + buf_in0[ql_base + r] * buf_in2[c_base + r];
        }
        for (var d: u32 = 0u; d < rope_dim; d = d + 1u) {
            dot = dot + buf_in1[qpe_base + d] * buf_in3[kpe_base + d];
        }
        let e = exp(dot * params.scale - max_score);
        buf_out2[total_scores + idx * seq_len + s] = e;
        sum_exp = sum_exp + e;
    }

    let inv_sum = 1.0f / (sum_exp + 1.0e-20f);
    var sum_p_dp: f32 = 0.0f;
    for (var s: u32 = 0u; s <= t; s = s + 1u) {
        let p = buf_out2[total_scores + idx * seq_len + s] * inv_sum;
        buf_out2[total_scores + idx * seq_len + s] = p;
        let c_base = s * kv_lora_rank;
        var dp: f32 = 0.0f;
        for (var r: u32 = 0u; r < kv_lora_rank; r = r + 1u) {
            dp = dp + buf_out0[ql_base + r] * buf_in2[c_base + r];
        }
        sum_p_dp = sum_p_dp + p * dp;
    }

    for (var s: u32 = 0u; s < seq_len; s = s + 1u) {
        if (s > t) {
            buf_out2[idx * seq_len + s] = 0.0f;
            buf_out2[total_scores + idx * seq_len + s] = 0.0f;
            continue;
        }
        let p = buf_out2[total_scores + idx * seq_len + s];
        let c_base = s * kv_lora_rank;
        var dp: f32 = 0.0f;
        for (var r: u32 = 0u; r < kv_lora_rank; r = r + 1u) {
            dp = dp + buf_out0[ql_base + r] * buf_in2[c_base + r];
        }
        buf_out2[idx * seq_len + s] = p * (dp - sum_p_dp) * params.scale;
    }

    for (var r: u32 = 0u; r < kv_lora_rank; r = r + 1u) {
        var dql_acc: f32 = 0.0f;
        for (var s: u32 = 0u; s <= t; s = s + 1u) {
            let dz = buf_out2[idx * seq_len + s];
            dql_acc = dql_acc + dz * buf_in2[s * kv_lora_rank + r];
        }
        buf_out0[ql_base + r] = dql_acc;
    }

    for (var d: u32 = 0u; d < rope_dim; d = d + 1u) {
        var dqpe_acc: f32 = 0.0f;
        for (var s: u32 = 0u; s <= t; s = s + 1u) {
            let dz = buf_out2[idx * seq_len + s];
            dqpe_acc = dqpe_acc + dz * buf_in3[s * rope_dim + d];
        }
        buf_out1[qpe_base + d] = dqpe_acc;
    }
}

// 2b. MLA Latent-Space Backward KV reduction (`attention_mla_backward_kv_kernel`):
// One thread per token `s in 0..seq_len`.
// Accumulates shared `dc_kv[s, r]` (`buf_out0`) and `dk_pe[s, d]` (`buf_out1`) across all heads.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn attention_mla_backward_kv_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let s = gid.x;
    let seq_len = params.seq_len;
    let num_heads = params.num_heads;
    let kv_lora_rank = params.aux_dim0;
    let rope_dim = params.aux_dim1;
    let total_scores = seq_len * num_heads * seq_len;

    if (s >= seq_len) {
        return;
    }

    let c_base = s * kv_lora_rank;
    let kpe_base = s * rope_dim;

    for (var r: u32 = 0u; r < kv_lora_rank; r = r + 1u) {
        var dc_acc: f32 = 0.0f;
        for (var t: u32 = s; t < seq_len; t = t + 1u) {
            for (var h: u32 = 0u; h < num_heads; h = h + 1u) {
                let qh_idx = t * num_heads + h;
                let score_idx = qh_idx * seq_len + s;
                let dz = buf_in2[score_idx];
                let p = buf_in2[total_scores + score_idx];
                let ql_base = qh_idx * kv_lora_rank;
                dc_acc = dc_acc + dz * buf_in0[ql_base + r] + p * buf_in3[ql_base + r];
            }
        }
        buf_out0[c_base + r] = dc_acc;
    }

    for (var d: u32 = 0u; d < rope_dim; d = d + 1u) {
        var dkpe_acc: f32 = 0.0f;
        for (var t: u32 = s; t < seq_len; t = t + 1u) {
            for (var h: u32 = 0u; h < num_heads; h = h + 1u) {
                let qh_idx = t * num_heads + h;
                let score_idx = qh_idx * seq_len + s;
                let dz = buf_in2[score_idx];
                let qpe_base = qh_idx * rope_dim;
                dkpe_acc = dkpe_acc + dz * buf_in1[qpe_base + d];
            }
        }
        buf_out1[kpe_base + d] = dkpe_acc;
    }
}

// 3. Causal Depthwise ShortConv1d Backward (`short_conv1d_backward_kernel`):
// One thread per channel `c in 0..channels`.
// `params.seq_len = L`, `params.num_heads = channels`.
// `buf_in0 = x [L, C]`, `buf_in1 = init_state [C, 3]`, `buf_in2 = weight [C, 4]`, `buf_in3 = bias [C]`,
// `buf_out0` holds `dy [L, C]` on entry and receives `dx [L, C]` on exit;
// `buf_out1` receives `dw [C, 4]`;
// `buf_out2` receives `db [C]` in `[0..C]` and `d_init_state [C, 3]` in `[C .. 4*C]`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn short_conv1d_backward_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let c = gid.x;
    let seq_len = params.seq_len;
    let channels = params.num_heads;
    if (c >= channels) {
        return;
    }

    let w_base = c * 4u;
    let s_base = c * 3u;
    let w0 = buf_in2[w_base + 0u];
    let w1 = buf_in2[w_base + 1u];
    let w2 = buf_in2[w_base + 2u];
    let w3 = buf_in2[w_base + 3u];
    let bias_c = buf_in3[c];

    var dw0: f32 = 0.0f;
    var dw1: f32 = 0.0f;
    var dw2: f32 = 0.0f;
    var dw3: f32 = 0.0f;
    var db: f32 = 0.0f;

    var ds0: f32 = 0.0f;
    var ds1: f32 = 0.0f;
    var ds2: f32 = 0.0f;

    // First pass: replace `buf_out0[t * C + c]` (`dy`) with pre-activation gradient `du`
    // and accumulate `dw`, `db`, `d_init_state`.
    for (var t: u32 = 0u; t < seq_len; t = t + 1u) {
        var xm3: f32 = 0.0f;
        var xm2: f32 = 0.0f;
        var xm1: f32 = 0.0f;
        if (t == 0u) {
            xm3 = buf_in1[s_base + 0u];
            xm2 = buf_in1[s_base + 1u];
            xm1 = buf_in1[s_base + 2u];
        } else if (t == 1u) {
            xm3 = buf_in1[s_base + 1u];
            xm2 = buf_in1[s_base + 2u];
            xm1 = buf_in0[0u * channels + c];
        } else if (t == 2u) {
            xm3 = buf_in1[s_base + 2u];
            xm2 = buf_in0[0u * channels + c];
            xm1 = buf_in0[1u * channels + c];
        } else {
            xm3 = buf_in0[(t - 3u) * channels + c];
            xm2 = buf_in0[(t - 2u) * channels + c];
            xm1 = buf_in0[(t - 1u) * channels + c];
        }
        let x0 = buf_in0[t * channels + c];
        let u_val = bias_c + w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0;
        let dy_val = buf_out0[t * channels + c];
        let du = dy_val * dsilu_f32(u_val);
        buf_out0[t * channels + c] = du;

        db = db + du;
        dw0 = dw0 + du * xm3;
        dw1 = dw1 + du * xm2;
        dw2 = dw2 + du * xm1;
        dw3 = dw3 + du * x0;

        if (t == 0u) {
            ds0 = ds0 + du * w0;
            ds1 = ds1 + du * w1;
            ds2 = ds2 + du * w2;
        } else if (t == 1u) {
            ds1 = ds1 + du * w0;
            ds2 = ds2 + du * w1;
        } else if (t == 2u) {
            ds2 = ds2 + du * w0;
        }
    }

    buf_out1[w_base + 0u] = dw0;
    buf_out1[w_base + 1u] = dw1;
    buf_out1[w_base + 2u] = dw2;
    buf_out1[w_base + 3u] = dw3;

    buf_out2[c] = db;
    buf_out2[channels + s_base + 0u] = ds0;
    buf_out2[channels + s_base + 1u] = ds1;
    buf_out2[channels + s_base + 2u] = ds2;

    // Second pass (reverse order so reading `du` at `t + k` precedes overwriting `dx` at `t`):
    for (var rev: u32 = 0u; rev < seq_len; rev = rev + 1u) {
        let t = (seq_len - 1u) - rev;
        var dx_val: f32 = buf_out0[t * channels + c] * w3;
        if (t + 1u < seq_len) {
            dx_val = dx_val + buf_out0[(t + 1u) * channels + c] * w2;
        }
        if (t + 2u < seq_len) {
            dx_val = dx_val + buf_out0[(t + 2u) * channels + c] * w1;
        }
        if (t + 3u < seq_len) {
            dx_val = dx_val + buf_out0[(t + 3u) * channels + c] * w0;
        }
        // Store temporarily into `buf_out2[4 * channels + t * channels + c]`
        buf_out2[4u * channels + t * channels + c] = dx_val;
    }

    for (var t: u32 = 0u; t < seq_len; t = t + 1u) {
        buf_out0[t * channels + c] = buf_out2[4u * channels + t * channels + c];
    }
}

// 4. MoE Top-K Router Backward (`router_topk_backward_kernel`):
// One thread per token `t in 0..seq_len`.
// `params.seq_len = L`, `params.num_heads = num_experts`, `params.aux_dim0 = top_k`, `params.aux_dim1 = hidden_dim`.
// `params.flags`: 0u = normalized softmax over selected top-k, 1u = scaled sigmoid (`params.scale = routed_scaling`).
// `buf_in0 = router_logits [L, E]`, `buf_in1 = expert_outputs [L, top_k, D]`, `buf_in2 = dy [L, D]`,
// `buf_u32 = selected_indices [L, top_k]`, `buf_out0 = d_router_logits [L, E]`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn router_topk_backward_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let t = gid.x;
    let seq_len = params.seq_len;
    let num_experts = params.num_heads;
    let top_k = params.aux_dim0;
    let hidden_dim = params.aux_dim1;

    if (t >= seq_len) {
        return;
    }

    let logit_base = t * num_experts;
    for (var e: u32 = 0u; e < num_experts; e = e + 1u) {
        buf_out0[logit_base + e] = 0.0f;
    }

    let sel_base = t * top_k;
    let dy_base = t * hidden_dim;

    if (params.flags == 1u) {
        // Sigmoid top-k gate backward: w_m = scale * sigmoid(z_{I_m})
        for (var m: u32 = 0u; m < top_k; m = m + 1u) {
            let exp_idx = buf_u32[sel_base + m];
            let exp_out_base = (t * top_k + m) * hidden_dim;
            var dw: f32 = 0.0f;
            for (var d: u32 = 0u; d < hidden_dim; d = d + 1u) {
                dw = dw + buf_in2[dy_base + d] * buf_in1[exp_out_base + d];
            }
            let z = buf_in0[logit_base + exp_idx];
            let sig = sigmoid_f32(z);
            buf_out0[logit_base + exp_idx] = dw * params.scale * sig * (1.0f - sig);
        }
        return;
    }

    // Normalized softmax over selected top-k logits
    var max_z: f32 = -1.0e30f;
    for (var m: u32 = 0u; m < top_k; m = m + 1u) {
        let exp_idx = buf_u32[sel_base + m];
        let z = buf_in0[logit_base + exp_idx];
        if (z > max_z) {
            max_z = z;
        }
    }

    var sum_exp: f32 = 0.0f;
    for (var m: u32 = 0u; m < top_k; m = m + 1u) {
        let exp_idx = buf_u32[sel_base + m];
        sum_exp = sum_exp + exp(buf_in0[logit_base + exp_idx] - max_z);
    }
    let inv_sum = 1.0f / (sum_exp + 1.0e-20f);

    var sum_w_dw: f32 = 0.0f;
    for (var m: u32 = 0u; m < top_k; m = m + 1u) {
        let exp_idx = buf_u32[sel_base + m];
        let w_m = exp(buf_in0[logit_base + exp_idx] - max_z) * inv_sum;
        let exp_out_base = (t * top_k + m) * hidden_dim;
        var dw: f32 = 0.0f;
        for (var d: u32 = 0u; d < hidden_dim; d = d + 1u) {
            dw = dw + buf_in2[dy_base + d] * buf_in1[exp_out_base + d];
        }
        sum_w_dw = sum_w_dw + w_m * dw;
    }

    for (var m: u32 = 0u; m < top_k; m = m + 1u) {
        let exp_idx = buf_u32[sel_base + m];
        let w_m = exp(buf_in0[logit_base + exp_idx] - max_z) * inv_sum;
        let exp_out_base = (t * top_k + m) * hidden_dim;
        var dw: f32 = 0.0f;
        for (var d: u32 = 0u; d < hidden_dim; d = d + 1u) {
            dw = dw + buf_in2[dy_base + d] * buf_in1[exp_out_base + d];
        }
        buf_out0[logit_base + exp_idx] = params.scale * w_m * (dw - sum_w_dw);
    }
}

// 5a. KDA Recurrent Chunk Backward Per-(Head, Row) Adjoint Scan (`kda_chunk_backward_row_kernel`):
// Since each row `i in 0..D` of the KDA state `S_{t, h, i, 0..D}` evolves independently,
// one thread per `(h, i)` (`idx = h * D + i`) reconstructs the trajectory and runs the reverse
// adjoint recurrence from `t = L - 1` down to `0`.
// `params.seq_len = L`, `params.num_heads = H`, `params.aux_dim0 = D`.
// `buf_in0 = q [L, H, D]`, `buf_in1 = k [L, H, D]`, `buf_in2 = v [L, H, D]`,
// `buf_in3 = packed [decay (L*H*D) | beta (L*H) | init_state (H*D*D)]`,
// `buf_out0 = d_out [L, H, D]` on entry -> `dv [L, H, D]` on exit,
// `buf_out1 = d_init_state [H, D, D]`,
// `buf_out2 = row_partial_grads`:
//   - `[0 .. L*H*D*D]`: `dq_row[(t*H + h)*D*D + i*D + j]`
//   - `[L*H*D*D .. 2*L*H*D*D]`: `dk_row[(t*H + h)*D*D + i*D + j]`
//   - `[2*L*H*D*D .. 3*L*H*D*D]`: `dalpha_row[(t*H + h)*D*D + i*D + j]`
//   - `[3*L*H*D*D .. 3*L*H*D*D + L*H*D]`: `dbeta_row[(t*H + h)*D + i]`
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn kda_chunk_backward_row_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let idx = gid.x;
    let seq_len = params.seq_len;
    let num_heads = params.num_heads;
    let d = params.aux_dim0;
    let total_rows = num_heads * d;

    if (idx >= total_rows) {
        return;
    }

    let h = idx / d;
    let row_i = idx % d;
    let lhd = seq_len * num_heads * d;
    let lhdd = lhd * d;
    let beta_offset = lhd;
    let init_state_offset = lhd + seq_len * num_heads;
    let state_row_base = (h * d + row_i) * d;

    var ds_row: array<f32, 128>;
    for (var j: u32 = 0u; j < d; j = j + 1u) {
        ds_row[j] = 0.0f;
    }

    for (var rev: u32 = 0u; rev < seq_len; rev = rev + 1u) {
        let t = (seq_len - 1u) - rev;

        // Reconstruct S_{t-1, h, row_i, 0..D} by running forward from init_state up to t - 1
        var s_prev: array<f32, 128>;
        for (var j: u32 = 0u; j < d; j = j + 1u) {
            s_prev[j] = buf_in3[init_state_offset + state_row_base + j];
        }
        for (var step: u32 = 0u; step < t; step = step + 1u) {
            let step_hd_base = (step * num_heads + h) * d;
            let step_beta = buf_in3[beta_offset + step * num_heads + h];
            var kv_mem_step: f32 = 0.0f;
            for (var j: u32 = 0u; j < d; j = j + 1u) {
                let dec = buf_in3[step_hd_base + j];
                s_prev[j] = s_prev[j] * dec;
                kv_mem_step = kv_mem_step + s_prev[j] * buf_in1[step_hd_base + j];
            }
            let v_step = buf_in2[step_hd_base + row_i];
            let delta_step = step_beta * (v_step - kv_mem_step);
            for (var j: u32 = 0u; j < d; j = j + 1u) {
                s_prev[j] = s_prev[j] + delta_step * buf_in1[step_hd_base + j];
            }
        }

        // Step t forward quantities for row_i
        let hd_base = (t * num_heads + h) * d;
        let beta_t = buf_in3[beta_offset + t * num_heads + h];
        var s_tilde: array<f32, 128>;
        var kv_mem: f32 = 0.0f;
        for (var j: u32 = 0u; j < d; j = j + 1u) {
            let dec = buf_in3[hd_base + j];
            let st = s_prev[j] * dec;
            s_tilde[j] = st;
            kv_mem = kv_mem + st * buf_in1[hd_base + j];
        }
        let v_val = buf_in2[hd_base + row_i];
        let diff_v = v_val - kv_mem;
        let delta = beta_t * diff_v;

        let do_val = buf_out0[hd_base + row_i];
        let row_part_base = (t * num_heads + h) * d * d + row_i * d;

        var d_delta: f32 = 0.0f;
        for (var j: u32 = 0u; j < d; j = j + 1u) {
            let s_curr_j = s_tilde[j] + delta * buf_in1[hd_base + j];
            buf_out2[row_part_base + j] = do_val * s_curr_j;
            ds_row[j] = ds_row[j] + do_val * buf_in0[hd_base + j];
            d_delta = d_delta + ds_row[j] * buf_in1[hd_base + j];
        }

        let dv_val = d_delta * beta_t;
        let d_beta_i = d_delta * diff_v;
        let d_kv_mem = -d_delta * beta_t;
        buf_out0[hd_base + row_i] = dv_val;
        buf_out2[3u * lhdd + (t * num_heads + h) * d + row_i] = d_beta_i;

        for (var j: u32 = 0u; j < d; j = j + 1u) {
            let k_j = buf_in1[hd_base + j];
            let ds_tilde_j = ds_row[j] + d_kv_mem * k_j;
            let dk_ij = ds_row[j] * delta + d_kv_mem * s_tilde[j];
            let dalpha_ij = ds_tilde_j * s_prev[j];
            buf_out2[lhdd + row_part_base + j] = dk_ij;
            buf_out2[2u * lhdd + row_part_base + j] = dalpha_ij;
            ds_row[j] = ds_tilde_j * buf_in3[hd_base + j];
        }
    }

    for (var j: u32 = 0u; j < d; j = j + 1u) {
        buf_out1[state_row_base + j] = ds_row[j];
    }
}

// 5b. KDA Recurrent Chunk Backward Row Reduction (`kda_chunk_backward_reduce_kernel`):
// One thread per `(t, h)` (`idx = t * num_heads + h`) reducing row partials over `row_i in 0..D`
// into `dq [L, H, D]` (`buf_out0`), `dk [L, H, D]` (`buf_out1`), and `[d_alpha (L*H*D) | d_beta (L*H)]` (`buf_out2`).
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn kda_chunk_backward_reduce_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let idx = gid.x;
    let seq_len = params.seq_len;
    let num_heads = params.num_heads;
    let d = params.aux_dim0;
    let total_th = seq_len * num_heads;

    if (idx >= total_th) {
        return;
    }

    let lhd = total_th * d;
    let lhdd = lhd * d;
    let hd_base = idx * d;
    let part_base = idx * d * d;

    for (var j: u32 = 0u; j < d; j = j + 1u) {
        var dq_acc: f32 = 0.0f;
        var dk_acc: f32 = 0.0f;
        var da_acc: f32 = 0.0f;
        for (var i: u32 = 0u; i < d; i = i + 1u) {
            let off = part_base + i * d + j;
            dq_acc = dq_acc + buf_in0[off];
            dk_acc = dk_acc + buf_in0[lhdd + off];
            da_acc = da_acc + buf_in0[2u * lhdd + off];
        }
        buf_out0[hd_base + j] = dq_acc;
        buf_out1[hd_base + j] = dk_acc;
        buf_out2[hd_base + j] = da_acc;
    }

    var db_acc: f32 = 0.0f;
    for (var i: u32 = 0u; i < d; i = i + 1u) {
        db_acc = db_acc + buf_in0[3u * lhdd + hd_base + i];
    }
    buf_out2[lhd + idx] = db_acc;
}

