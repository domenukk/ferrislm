/*! ---
name: sort_by_expert
description: "Gather-sort and scatter-unsort for MoE dispatch grouping"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256 }
  - { Scalar: f16, WORKGROUP_SIZE: 256 }
--- */

struct SortParams {
    total_tokens: u32,
    hidden_dim: u32,
}

var<push_constant> params: SortParams;

// gather_sort_kernel:
// in_x: [total_tokens, hidden_dim]
// order: [total_tokens]  (order[i] is the source token index)
// out_x: [total_tokens, hidden_dim]
@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> order: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_x: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn gather_sort_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_idx = gid.x;
    let total_elements = params.total_tokens * params.hidden_dim;
    if (flat_idx >= total_elements) {
        return;
    }

    let out_token_idx = flat_idx / params.hidden_dim;
    let dim_idx = flat_idx % params.hidden_dim;

    let in_token_idx = order[out_token_idx];
    out_x[flat_idx] = in_x[in_token_idx * params.hidden_dim + dim_idx];
}

// scatter_unsort_kernel:
// in_x: [total_tokens, hidden_dim]
// order: [total_tokens]  (inv_order: out_x[i] = in_x[inv_order[i]])
// out_x: [total_tokens, hidden_dim]
@compute @workgroup_size(WORKGROUP_SIZE)
fn scatter_unsort_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_idx = gid.x;
    let total_elements = params.total_tokens * params.hidden_dim;
    if (flat_idx >= total_elements) {
        return;
    }

    let out_token_idx = flat_idx / params.hidden_dim;
    let dim_idx = flat_idx % params.hidden_dim;

    let in_token_idx = order[out_token_idx];
    out_x[flat_idx] = in_x[in_token_idx * params.hidden_dim + dim_idx];
}
