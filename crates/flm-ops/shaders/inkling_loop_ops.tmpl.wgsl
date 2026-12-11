/*! ---
name: inkling_loop_ops
description: "Core WGSL compute kernels for inkling2_loop looped zero-RoPE MoE with dense 0..N-1 per-layout bindings: multi-row F32 GEMV, batched RMSNorm (weighted or parameter-free), AttnRes depth-wise mix_states, rank-64 cross-pass gated control, static/dynamic causal short-conv ring update, scaled per-head L2 clip + tau, deterministic sigmoid+bias top-K router, standalone SiTU, MoE weighted combine, sigmoid gate mul, and logit softcap (Track L200)."
params:
  - WORKGROUP_SIZE = u32
  - LAYOUT = u32
  - SUBGROUP = bool
test-matrix:
  - { WORKGROUP_SIZE: 64, LAYOUT: 0, SUBGROUP: false }
  - { WORKGROUP_SIZE: 64, LAYOUT: 0, SUBGROUP: true }
  - { WORKGROUP_SIZE: 64, LAYOUT: 1, SUBGROUP: false }
  - { WORKGROUP_SIZE: 64, LAYOUT: 1, SUBGROUP: true }
  - { WORKGROUP_SIZE: 64, LAYOUT: 2, SUBGROUP: false }
  - { WORKGROUP_SIZE: 64, LAYOUT: 3, SUBGROUP: false }
  - { WORKGROUP_SIZE: 64, LAYOUT: 4, SUBGROUP: false }
  - { WORKGROUP_SIZE: 64, LAYOUT: 5, SUBGROUP: false }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

/// 32-byte (2 x 16-byte WebGPU uniform aligned) push constants matching `InklingOpParams`.
struct InklingOpParams {
    u0: u32,
    u1: u32,
    u2: u32,
    u3: u32,
    u4: u32,
    f0: f32,
    f1: f32,
    f2: f32,
}

var<push_constant> params: InklingOpParams;

const TANH_CLAMP: f32 = 20.0;
const SIGMOID_CLAMP: f32 = 80.0;

fn stable_sigmoid_f32(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-clamp(x, -SIGMOID_CLAMP, SIGMOID_CLAMP)));
}

fn softcap_f32(x: f32, cap: f32) -> f32 {
    return select(x, cap * tanh(clamp(x / cap, -TANH_CLAMP, TANH_CLAMP)), cap > 0.0);
}

//!if LAYOUT == 0
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = f32, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

@group(0) @binding(0) var<storage, read> in_a: array<f32>;
@group(0) @binding(1) var<storage, read> in_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_a: array<f32>;

const F32_GEMV_ROWS_PER_WG: u32 = 4u;
const MAX_MIX_STATES: u32 = 64u;
const MIX_NEG_INF: f32 = -3.4028234e38;
const SOFTMAX_DENOM_MIN: f32 = 1.0e-30;

var<workgroup> sh_mix_scores: array<f32, MAX_MIX_STATES>;
var<workgroup> sh_mix_weights: array<f32, MAX_MIX_STATES>;

/// Multi-row (`4` rows/WG) F32 GEMV: `out_a[out_offset + r] = dot(in_b[r, ..], in_a[in_offset..]) * f0`.
/// Params: `u0 = out_features`, `u1 = in_features`, `u2 = in_offset`, `u3 = out_offset`, `f0 = scale`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_f32_gemv_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let out_features = params.u0;
    let in_features = params.u1;
    let in_offset = params.u2;
    let out_offset = params.u3;
    let base_row = wid.x * F32_GEMV_ROWS_PER_WG;
    if (base_row >= out_features) {
        return;
    }

    var acc: array<f32, 4>;
    acc[0] = 0.0;
    acc[1] = 0.0;
    acc[2] = 0.0;
    acc[3] = 0.0;

    let vec_cols = in_features & ~3u;
    var col = tid * 4u;
    while (col < vec_cols) {
        let x0 = in_a[in_offset + col];
        let x1 = in_a[in_offset + col + 1u];
        let x2 = in_a[in_offset + col + 2u];
        let x3 = in_a[in_offset + col + 3u];
        for (var r: u32 = 0u; r < F32_GEMV_ROWS_PER_WG; r = r + 1u) {
            let row = base_row + r;
            if (row < out_features) {
                let wb = row * in_features + col;
                var a = acc[r];
                a = fma(in_b[wb], x0, a);
                a = fma(in_b[wb + 1u], x1, a);
                a = fma(in_b[wb + 2u], x2, a);
                a = fma(in_b[wb + 3u], x3, a);
                acc[r] = a;
            }
        }
        col = col + WORKGROUP_SIZE * 4u;
    }
    var tail = vec_cols + tid;
    while (tail < in_features) {
        let xv = in_a[in_offset + tail];
        for (var r: u32 = 0u; r < F32_GEMV_ROWS_PER_WG; r = r + 1u) {
            let row = base_row + r;
            if (row < out_features) {
                acc[r] = fma(in_b[row * in_features + tail], xv, acc[r]);
            }
        }
        tail = tail + WORKGROUP_SIZE;
    }

    for (var r: u32 = 0u; r < F32_GEMV_ROWS_PER_WG; r = r + 1u) {
//!if SUBGROUP
        let total = wg_reduce_sum_f32(acc[r], tid, lane_id, sg_size);
//!else
        let total = wg_reduce_sum_f32(acc[r], tid);
//!endif
        let row = base_row + r;
        if (tid == 0u && row < out_features) {
            out_a[out_offset + row] = total * params.f0;
        }
    }
}

/// Batched RMSNorm across `n_rows` vectors of width `dim` (with optional gamma `in_b`).
/// Params: `u0 = n_rows`, `u1 = dim`, `u2 = use_weight (0|1)`, `u3 = in_offset`, `u4 = out_offset`, `f0 = eps`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_rmsnorm_rows_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let row = wid.x;
    let n_rows = params.u0;
    let dim = params.u1;
    let use_weight = params.u2 != 0u;
    if (row >= n_rows || dim == 0u) {
        return;
    }
    let src_base = params.u3 + row * dim;
    let dst_base = params.u4 + row * dim;

    var sum_sq: f32 = 0.0;
    var i = tid;
    while (i < dim) {
        let v = in_a[src_base + i];
        sum_sq = fma(v, v, sum_sq);
        i = i + WORKGROUP_SIZE;
    }
//!if SUBGROUP
    let total_sq = wg_reduce_sum_f32(sum_sq, tid, lane_id, sg_size);
//!else
    let total_sq = wg_reduce_sum_f32(sum_sq, tid);
//!endif
    let inv_rms = inverseSqrt(total_sq / f32(dim) + params.f0);

    var j = tid;
    while (j < dim) {
        let scaled = in_a[src_base + j] * inv_rms;
        let w_val = in_b[select(0u, j, use_weight)];
        out_a[dst_base + j] = select(scaled, scaled * w_val, use_weight);
        j = j + WORKGROUP_SIZE;
    }
}

/// Depth-wise `AttnRes` softmax mix over pre-normalized `in_a[n_states, H]` with `in_b[n_queries, H]`.
/// Params: `u0 = n_queries`, `u1 = n_states (<= 64)`, `u2 = hidden_size`, `f0 = inv_sqrt_h`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_mix_states_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let q_idx = wid.x;
    let n_queries = params.u0;
    let n_states = min(params.u1, MAX_MIX_STATES);
    let h = params.u2;
    if (q_idx >= n_queries || n_states == 0u || h == 0u) {
        return;
    }
    let q_base = q_idx * h;

    for (var s: u32 = 0u; s < n_states; s = s + 1u) {
        let s_base = s * h;
        var dot: f32 = 0.0;
        var d = tid;
        while (d < h) {
            dot = fma(in_b[q_base + d], in_a[s_base + d], dot);
            d = d + WORKGROUP_SIZE;
        }
//!if SUBGROUP
        let total = wg_reduce_sum_f32(dot, tid, lane_id, sg_size);
//!else
        let total = wg_reduce_sum_f32(dot, tid);
//!endif
        if (tid == 0u) {
            sh_mix_scores[s] = total * params.f0;
        }
    }
    workgroupBarrier();

    if (tid == 0u) {
        var max_s = MIX_NEG_INF;
        for (var s: u32 = 0u; s < n_states; s = s + 1u) {
            max_s = max(max_s, sh_mix_scores[s]);
        }
        var denom: f32 = 0.0;
        for (var s: u32 = 0u; s < n_states; s = s + 1u) {
            let ew = exp(sh_mix_scores[s] - max_s);
            sh_mix_weights[s] = ew;
            denom = denom + ew;
        }
        let inv_denom = 1.0 / max(denom, SOFTMAX_DENOM_MIN);
        for (var s: u32 = 0u; s < n_states; s = s + 1u) {
            sh_mix_weights[s] = sh_mix_weights[s] * inv_denom;
        }
    }
    workgroupBarrier();

    let out_base = q_idx * h;
    var d = tid;
    while (d < h) {
        var sum: f32 = 0.0;
        for (var s: u32 = 0u; s < n_states; s = s + 1u) {
            sum = fma(sh_mix_weights[s], in_a[s * h + d], sum);
        }
        out_a[out_base + d] = sum;
        d = d + WORKGROUP_SIZE;
    }
}

/// Deterministic weighted MoE combine: `out_a[h] = sum_{k=0..top_k} in_b[k] * in_a[k * hidden + h]`.
/// Params: `u0 = hidden_size`, `u1 = top_k`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_moe_combine_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let h = gid.x;
    let hidden = params.u0;
    if (h >= hidden) {
        return;
    }
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < params.u1; k = k + 1u) {
        acc = fma(in_b[k], in_a[k * hidden + h], acc);
    }
    out_a[h] = acc;
}
//!endif

//!if LAYOUT == 1
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = f32, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

@group(0) @binding(0) var<storage, read> in_a: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_a: array<f32>;

/// Per-head optional scale multiplication + L2 norm clip + global `tau` multiplier (in-place on `out_a`).
/// Bindings: `in_a = optional scale[n_heads * head_dim]`, `out_a = tensor[n_heads * head_dim]`.
/// Params: `u0 = n_heads`, `u1 = head_dim`, `u2 = has_scale (0|1)`, `f0 = threshold (<= 0 disables)`, `f1 = tau`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_qk_clip_scale_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let h = wid.x;
    let n_heads = params.u0;
    let head_dim = params.u1;
    let has_scale = params.u2 != 0u;
    if (h >= n_heads || head_dim == 0u) {
        return;
    }
    let base = h * head_dim;

    var sum_sq: f32 = 0.0;
    var i = tid;
    while (i < head_dim) {
        var v = out_a[base + i];
        if (has_scale) {
            v = v * in_a[base + i];
            out_a[base + i] = v;
        }
        sum_sq = fma(v, v, sum_sq);
        i = i + WORKGROUP_SIZE;
    }
//!if SUBGROUP
    let total_sq = wg_reduce_sum_f32(sum_sq, tid, lane_id, sg_size);
//!else
    let total_sq = wg_reduce_sum_f32(sum_sq, tid);
//!endif
    let norm = sqrt(total_sq);
    let threshold = params.f0;
    let clip_mult = select(1.0, threshold / norm, threshold > 0.0 && norm > threshold);
    let total_mult = clip_mult * params.f1;

    if (total_mult != 1.0) {
        var j = tid;
        while (j < head_dim) {
            out_a[base + j] = out_a[base + j] * total_mult;
            j = j + WORKGROUP_SIZE;
        }
    }
}

/// Standalone `SiTU` over fused `[top_k, 2 * inter]` gate+up outputs into `[top_k, inter]` (for K-quant layers).
/// Bindings: `in_a = gate_up[top_k * 2 * inter]`, `out_a = act[top_k * inter]`.
/// Params: `u0 = top_k`, `u1 = inter`, `f0 = gate_softcap`, `f1 = up_softcap`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_situ_act_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let idx = gid.x;
    let total = params.u0 * params.u1;
    if (idx >= total || params.u1 == 0u) {
        return;
    }
    let k = idx / params.u1;
    let c = idx % params.u1;
    let gu_base = k * (params.u1 * 2u);
    let g = in_a[gu_base + c];
    let u = in_a[gu_base + params.u1 + c];
    let g_sig = stable_sigmoid_f32(g);
    let g_cap = softcap_f32(g, params.f0);
    let u_cap = softcap_f32(u, params.f1);
    out_a[idx] = (g_cap * g_sig) * u_cap;
}

/// Elementwise attention output gating: `out_a[i] *= sigmoid(in_a[i])`.
/// Params: `u0 = len`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_sigmoid_gate_mul_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let i = gid.x;
    if (i >= params.u0) {
        return;
    }
    out_a[i] = out_a[i] * stable_sigmoid_f32(in_a[i]);
}
//!endif

//!if LAYOUT == 2
@group(0) @binding(0) var<storage, read_write> out_a: array<f32>;

/// In-place final logit softcapping: `out_a[i] = cap * tanh(out_a[i] / cap)`.
/// Params: `u0 = len`, `f0 = cap`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_logit_softcap_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let i = gid.x;
    if (i >= params.u0) {
        return;
    }
    out_a[i] = softcap_f32(out_a[i], params.f0);
}
//!endif

//!if LAYOUT == 3
@group(0) @binding(0) var<storage, read> in_a: array<f32>;
@group(0) @binding(1) var<storage, read> in_b: array<f32>;
@group(0) @binding(2) var<storage, read> in_c: array<f32>;
@group(0) @binding(3) var<storage, read> in_d: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_a: array<f32>;

/// Cross-pass gated control combine: `out_a[i] = (x[i] - tanh(forget[i]) * x[i]) + tanh(gain[i]) * msg[i]`.
/// Bindings: `in_a = x`, `in_b = msg`, `in_c = gain`, `in_d = forget`, `out_a = out`.
/// Params: `u0 = hidden_size`, `u1 = x_offset`, `u2 = msg_offset`, `u3 = out_offset`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_ctrl_apply_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let i = gid.x;
    if (i >= params.u0) {
        return;
    }
    let xv = in_a[params.u1 + i];
    let mv = in_b[params.u2 + i];
    let gv = tanh(clamp(in_c[i], -TANH_CLAMP, TANH_CLAMP));
    let fv = tanh(clamp(in_d[i], -TANH_CLAMP, TANH_CLAMP));
    out_a[params.u3 + i] = (xv - fv * xv) + gv * mv;
}
//!endif

//!if LAYOUT == 4
@group(0) @binding(0) var<storage, read> in_a: array<f32>;
@group(0) @binding(1) var<storage, read> in_b: array<f32>;
@group(0) @binding(2) var<storage, read> in_c: array<f32>;
@group(0) @binding(3) var<storage, read> in_d: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_a: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_b: array<f32>;

/// Causal depthwise short-convolution ring step with optional dynamic per-head taps & residual add.
/// Bindings: `in_a = cur`, `in_b = static_weight[channels, n_conv]`, `in_c = dyn_taps[kv_heads, n_conv]`,
/// `in_d = residual[channels]`, `out_a = out[channels]`, `out_b = ring[(n_conv - 1) * channels]` (updated in place).
/// Params: `u0 = channels`, `u1 = n_conv`, `u2 = write_slot`, `u3 = head_dim (0 => no dynamic)`,
/// `u4 = has_residual (0|1)`, `f0 = inv_scale`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_sconv_step_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let ch = gid.x;
    let channels = params.u0;
    let n_conv = params.u1;
    if (ch >= channels || n_conv < 2u) {
        return;
    }
    let history_len = n_conv - 1u;
    let write_slot = params.u2 % history_len;
    let cv = in_a[ch];
    let w_base = ch * n_conv;

    var acc = cv * in_b[w_base + history_len];
    for (var age: u32 = 0u; age < history_len; age = age + 1u) {
        let slot = (write_slot + age) % history_len;
        let pv = out_b[slot * channels + ch];
        acc = fma(pv, in_b[w_base + age], acc);
    }

    let head_dim = params.u3;
    if (head_dim > 0u) {
        let h = ch / head_dim;
        let dyn_base = h * n_conv;
        for (var lag: u32 = 0u; lag < n_conv; lag = lag + 1u) {
            let x_idx = history_len - lag;
            var fv = cv;
            if (x_idx < history_len) {
                let slot = (write_slot + x_idx) % history_len;
                fv = out_b[slot * channels + ch];
            }
            acc = fma(fv, in_c[dyn_base + lag], acc);
        }
    }

    var y = (cv + acc) * params.f0;
    if (params.u4 != 0u) {
        y = y + in_d[ch];
    }
    out_a[ch] = y;
    out_b[write_slot * channels + ch] = cv;
}
//!endif

//!if LAYOUT == 5
@group(0) @binding(0) var<storage, read> in_a: array<f32>;
@group(0) @binding(1) var<storage, read> in_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_a: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_u32: array<u32>;

const MAX_ROUTER_EXPERTS: u32 = 512u;
const ROUTER_NEG_INF: f32 = -3.4028234e38;
const ROUTER_DENOM_EPS: f32 = 1.0e-20;

var<workgroup> sh_scores: array<f32, MAX_ROUTER_EXPERTS>;
var<workgroup> sh_sigs: array<f32, MAX_ROUTER_EXPERTS>;

/// Deterministic sigmoid + bias top-K MoE router (`n_experts <= 512`).
/// Bindings: `in_a = logits[n_experts]`, `in_b = exp_probs_b[n_experts]`,
/// `out_a = weights[top_k]`, `out_u32 = indices[top_k]`.
/// Params: `u0 = n_experts`, `u1 = top_k`, `f0 = route_scale`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_router_sigmoid_topk_kernel(
    @builtin(local_invocation_index) tid: u32,
) {
    let n_experts = min(params.u0, MAX_ROUTER_EXPERTS);
    let top_k = min(params.u1, n_experts);

    var e = tid;
    while (e < n_experts) {
        let sig = stable_sigmoid_f32(in_a[e]);
        sh_sigs[e] = sig;
        sh_scores[e] = sig + in_b[e];
        e = e + WORKGROUP_SIZE;
    }
    workgroupBarrier();

    if (tid == 0u) {
        var sum_sel: f32 = 0.0;
        for (var k: u32 = 0u; k < top_k; k = k + 1u) {
            var best_idx: u32 = 0u;
            var best_score = ROUTER_NEG_INF;
            for (var i: u32 = 0u; i < n_experts; i = i + 1u) {
                let sc = sh_scores[i];
                if (sc > best_score) {
                    best_score = sc;
                    best_idx = i;
                }
            }
            out_u32[k] = best_idx;
            let sel_sig = sh_sigs[best_idx];
            out_a[k] = sel_sig;
            sum_sel = sum_sel + sel_sig;
            sh_scores[best_idx] = ROUTER_NEG_INF;
        }
        let scale = params.f0 / (sum_sel + ROUTER_DENOM_EPS);
        for (var k: u32 = 0u; k < top_k; k = k + 1u) {
            out_a[k] = out_a[k] * scale;
        }
    }
}
//!endif
