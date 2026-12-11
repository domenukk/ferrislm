/*! ---
name: kda_gating
description: "KDA safe gating kernel for ferrisLM Computes decay = exp(lower_bound * sigmoid(exp(a_log) * (f_raw + dt_bias))) and beta = sigmoid(b_raw)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128 }
  - { Scalar: f16, WORKGROUP_SIZE: 128 }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/kda_core.tmpl.wgsl" with Scalar = Scalar

struct KdaGatingParams {
    num_heads: u32,
    head_dim: u32,
    lower_bound: f32,
    use_softplus: u32,
}

var<push_constant> params: KdaGatingParams;

@group(0) @binding(0) var<storage, read> f_raw: array<Scalar>;
@group(0) @binding(1) var<storage, read> b_raw: array<Scalar>;
@group(0) @binding(2) var<storage, read> a_log: array<Scalar>;
@group(0) @binding(3) var<storage, read> dt_bias: array<Scalar>;
@group(0) @binding(4) var<storage, read_write> decay: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> beta: array<Scalar>;

// One workgroup per (head = wid.x, token = wid.y). `f_raw`/`decay` are `[tokens, num_heads, head_dim]`
// and `b_raw`/`beta` are `[tokens, num_heads]`; `a_log` and `dt_bias` are per-layer constants shared
// by every token. A single-token decode dispatch has `wid.y == 0`.
@compute @workgroup_size(WORKGROUP_SIZE)
fn kda_gating_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let head = wid.x;
    if (head >= params.num_heads) {
        return;
    }
    let token = wid.y;

    let d = lid.x;
    if (d < params.head_dim) {
        let channel = head * params.head_dim + d;
        let idx = token * params.num_heads * params.head_dim + channel;
        let compact_f = (params.use_softplus & 2u) != 0u;
        let f_idx = select(idx, token * params.num_heads + head, compact_f);
        let softplus_mode = params.use_softplus & 1u;
        decay[idx] = eval_kda_gate_decay(
            a_log[head],
            f_raw[f_idx],
            dt_bias[channel],
            params.lower_bound,
            softplus_mode,
        );
    }

    if (d == 0u) {
        let beta_idx = token * params.num_heads + head;
        beta[beta_idx] = sigmoid(b_raw[beta_idx]);
    }
}
