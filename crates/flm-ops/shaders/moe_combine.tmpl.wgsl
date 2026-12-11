/*! ---
name: moe_combine
description: "Weighted scatter-add of expert outputs for ferrisLM MoE Computes out[token, dim] = (use_shared_gate ? out[token, dim] * sigmoid(dot(in_x, shared_gate_w)) : out[token, dim]) + sum_k weights[token, k] * expert_outputs[token, k, dim]"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256 }
  - { Scalar: f16, WORKGROUP_SIZE: 256 }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = false

struct MoeCombineParams {
    total_tokens: u32,
    top_k: u32,
    hidden_dim: u32,
    add_to_output: u32,
    use_shared_gate: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

var<push_constant> params: MoeCombineParams;

@group(0) @binding(0) var<storage, read> expert_outputs: array<Scalar>; // [total_tokens, top_k, hidden_dim]
@group(0) @binding(1) var<storage, read> weights: array<Scalar>;        // [total_tokens, top_k]
@group(0) @binding(2) var<storage, read_write> out_y: array<Scalar>;    // [total_tokens, hidden_dim]
@group(0) @binding(3) var<storage, read> in_x: array<Scalar>;           // [total_tokens, hidden_dim]
@group(0) @binding(4) var<storage, read> shared_gate_w: array<Scalar>;  // [hidden_dim]

//!include "./include/moe_combine_core.tmpl.wgsl" with Scalar = Scalar

@compute @workgroup_size(WORKGROUP_SIZE)
fn moe_combine_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let flat_idx = gid.x;
    let hidden_dim = params.hidden_dim;
    let token_idx = flat_idx / hidden_dim;

    var shared_gate_scale = Scalar(0.0);
    if (params.use_shared_gate != 0u) {
        var partial = 0.0f;
        let base_x = token_idx * hidden_dim;
        for (var i = tid; i < hidden_dim; i += WORKGROUP_SIZE) {
            partial += f32(in_x[base_x + i]) * f32(shared_gate_w[i]);
        }
        let total_dot = wg_reduce_sum_f32(partial, tid);
        shared_gate_scale = sigmoid(Scalar(total_dot));
    }

    let total_elements = params.total_tokens * hidden_dim;
    if (flat_idx >= total_elements) {
        return;
    }

    let dim_idx = flat_idx % hidden_dim;
    let acc = moe_weighted_expert_sum(token_idx, dim_idx, params.top_k, hidden_dim, params.pad0, params.pad1, params.pad2);

    if (params.add_to_output != 0u) {
        if (params.use_shared_gate != 0u) {
            out_y[flat_idx] = out_y[flat_idx] * shared_gate_scale + acc;
        } else {
            out_y[flat_idx] += acc;
        }
    } else {
        out_y[flat_idx] = acc;
    }
}
